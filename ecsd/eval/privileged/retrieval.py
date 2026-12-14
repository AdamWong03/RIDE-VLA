"""Closed-vocabulary text probe. Match raw strings to training commands before joining evaluation labels."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

from ecsd.eval.privileged.language import words
from ecsd.eval.privileged.manifest import read, write_csv
from ecsd.eval.privileged.stats import load_csv, rounded

BANK = Path("data/paraphrases_libero_v1.json")
INSTRUCTION = (
    "Given a robot instruction, retrieve the command that specifies the same task, objects and spatial relations."
)
STOP = frozenset(
    [
        "a",
        "an",
        "the",
        "of",
        "on",
        "in",
        "to",
        "and",
        "for",
        "can",
        "please",
        "could",
        "will",
        "would",
        "you",
        "just",
        "is",
        "has",
        "before",
        "do",
        "me",
        "from",
        "i",
    ]
)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def routed(root, rows, catalog):
    guesses = {r["query_sha256"]: r["prediction"] for r in load_csv(root / "gte_text.csv")}
    return [dict(row, retrieved=guesses[digest(catalog[row["uid"]]["prompt"])]) for row in rows]


def effective(row, view):
    """A cache hit requires an identical string at the same episode, policy and noise keys."""
    return "c" if view == "retrieved" and row["retrieved"] == row["canonical"] else view


def jaccard(queries, candidates):
    def tokens(t):
        return set(words(t).split()) - STOP

    a = [tokens(t) for t in queries]
    b = [tokens(t) for t in candidates]
    return np.array([[len(x & y) / max(len(x | y), 1) for y in b] for x in a])


def fm_text(args):
    import torch
    from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks

    from ecsd.eval.privileged.policy import Frozen
    from ecsd.flow import backend

    policy = Frozen("fm30", args.root / "load.lock", args.docs / "weights.json")
    model = policy.model
    gemma = model.paligemma_with_expert

    def embed(texts):
        tokens, valid = policy.inputs.prompt(texts, policy.device)
        features = gemma.embed_language_tokens(tokens)
        features = features * math.sqrt(features.shape[-1])
        mask = model._prepare_attention_masks_4d(make_att_2d_masks(valid, torch.zeros_like(valid)))
        if backend(model) == "sdpa":
            mask = mask.to(features.dtype)
        outputs, _ = gemma.forward(
            attention_mask=mask,
            position_ids=torch.cumsum(valid, dim=1) - 1,
            past_key_values=None,
            inputs_embeds=[features, None],
            use_cache=False,
        )
        x = outputs[0].float().masked_fill(~valid[..., None], 0.0)
        return x.sum(dim=1) / valid.sum(dim=1, keepdim=True)

    return embed


def gte_text(args):
    """Use built-in Qwen2 with an explicit bidirectional mask and stream one local shard at a time."""
    import torch
    from safetensors import safe_open
    from transformers import Qwen2Config, Qwen2Model, Qwen2TokenizerFast
    from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding

    from ecsd.eval.privileged.weights import sha

    folder = args.gte
    config = Qwen2Config.from_pretrained(folder, local_files_only=True)
    if config.is_causal or config.use_sliding_window:
        raise ValueError("Expected the bidirectional GTE model")
    config._attn_implementation = "sdpa"
    tokenizer = Qwen2TokenizerFast.from_pretrained(folder, local_files_only=True, padding_side="right")
    # This checkpoint's custom tokenizer appends EOS. The built-in Qwen2 tokenizer
    # ignores add_eos_token, so request plain tokens and supply the terminator once.
    if not json.loads((folder / "tokenizer_config.json").read_text())["add_eos_token"]:
        raise ValueError("Expected GTE's EOS pooling contract")
    with torch.device("meta"):
        model = Qwen2Model(config)
    model.bfloat16().to_empty(device="cuda").eval().requires_grad_(False)
    if list(dict(model.named_buffers())) != ["rotary_emb.inv_freq"]:
        raise ValueError("Unexpected buffers in the local Transformers version")
    model.rotary_emb = Qwen2RotaryEmbedding(config, device="cuda")
    remaining = dict(model.named_parameters())
    files = [
        folder / name for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json")
    ]
    hashes = {p.name: sha(p) for p in files}
    for path in sorted(folder.glob("model-*.safetensors")):
        print("reading", path.name, flush=True)
        with safe_open(path, framework="pt", device="cpu") as f:
            for key in sorted(f.keys()):
                if key != "lm_head.weight":
                    target = remaining.pop(key.removeprefix("model."))
                    weight = f.get_tensor(key)
                    if target.shape != weight.shape:
                        raise ValueError(key)
                    target.copy_(weight)
                    del weight
        hashes[path.name] = sha(path)
    if remaining:
        raise ValueError("Missing parameters")
    path = args.docs / "gte.json"
    if path.exists() and json.loads(path.read_text()) != hashes:
        raise ValueError("Text model has changed")
    path.write_text(json.dumps(hashes, indent=2, sort_keys=True) + "\n")

    def embed(texts):
        batch = tokenizer(
            [t + tokenizer.eos_token for t in texts],
            add_special_tokens=False,
            padding=True,
            truncation=False,
            return_tensors="pt",
        ).to("cuda")
        lengths = batch.attention_mask.sum(-1)
        last = torch.arange(len(texts), device="cuda"), lengths - 1
        if not (batch.input_ids[last] == tokenizer.eos_token_id).all():
            raise ValueError("Missing terminal EOS")
        valid = batch.attention_mask[:, None, None, :].bool()
        # Qwen2's standard 2D mask is causal. GTE's shipped encoder uses full attention.
        bias = torch.zeros(valid.shape, device="cuda", dtype=torch.bfloat16)
        bias.masked_fill_(~valid, torch.finfo(bias.dtype).min)
        x = model(input_ids=batch.input_ids, attention_mask={"full_attention": bias}, use_cache=False)
        return x.last_hidden_state[last].float()

    return embed


def gte_fixture(readme):
    """Read just the literals from the checkpoint card's two-query numerical example."""
    block = readme.split("# Each query must come with a one-sentence instruction that describes the task")[-1]
    task = re.search(r"task = '([^']+)'", block)[1]
    queries = re.findall(r"get_detailed_instruct\(task, '([^']+)'\)", block.split("documents = ")[0])
    docs = ast.literal_eval(block.split("documents = ")[1].split("input_texts =")[0].strip())
    if len(queries) != 2 or len(docs) != 2:
        raise ValueError("GTE reference example missing")
    return [f"Instruct: {task}\nQuery: {q}" for q in queries] + docs


def cosine(args, queries, candidates):
    import torch

    def features(texts):
        pieces = []
        for i in range(0, len(texts), 32):
            x = torch.nn.functional.normalize(embed(texts[i : i + 32]), dim=-1)
            pieces.append(x.cpu())
        return torch.cat(pieces)

    with torch.inference_mode():
        embed = gte_text(args) if args.method == "gte" else fm_text(args)
        if args.method == "gte":
            x = features(gte_fixture((args.gte / "README.md").read_text()))
            matrix = (100 * x[:2] @ x[2:].T).numpy()
            print("GTE reference scores", matrix.tolist(), flush=True)
            if not np.allclose(matrix, [[70.0067, 8.1849], [14.6242, 77.7141]], atol=2):
                raise ValueError("GTE reference scores disagree")
            queries = [f"Instruct: {INSTRUCTION}\nQuery: {q}" for q in queries]
        bank = features(candidates)
        if not torch.isfinite(bank).all() or (features(candidates[:1])[0] @ bank[0]).item() < 0.999:
            raise ValueError("Unstable text representation")
        return (features(queries) @ bank.T).numpy()


def rank(texts, bank, score):
    """No episode identifiers or label metadata are provided to the scorer."""
    queries = sorted(set(texts))
    commands = sorted(bank)
    candidates = [t for c in commands for t in (c, *bank[c])]
    starts = np.cumsum([0] + [1 + len(bank[c]) for c in commands[:-1]])
    similarities = score(queries, candidates)
    if similarities.shape != (len(queries), len(candidates)) or not np.isfinite(similarities).all():
        raise ValueError("Invalid similarity matrix")
    best = np.maximum.reduceat(similarities, starts, axis=1)
    rows = []
    for q, values in zip(queries, best, strict=True):
        first, second = np.argsort(-values, kind="stable")[:2]
        rows.append(
            {
                "query_sha256": digest(q),
                "prediction": commands[first],
                "runner_up": commands[second],
                "similarity": values[first],
                "margin": values[first] - values[second],
            }
        )
    return rounded(rows)


def score_predictions(args, catalog):
    source = json.loads((args.root / "catalog.json").read_text())
    canonical = {
        (r["suite"], r["task"]): source[r["uid"]]["prompt"].partition(" view ")[0]
        for r in read(args.docs / "manifest.csv")
    }
    split = {r["uid"]: r["split"] for r in read(args.docs / "language.csv")}
    methods = ("jaccard", "fm30", "gte")
    guesses = {method: {r["query_sha256"]: r for r in load_csv(args.root / f"{method}_text.csv")} for method in methods}
    output = []
    for uid, record in sorted(catalog.items()):
        key = digest(record["prompt"])
        task = record["bddl"].partition("_language_")[0]
        label = canonical[uid.rsplit("-", 1)[0], task]
        row = {"uid": uid, "query_sha256": key, "split": split.get(uid, "rest"), "canonical": label}
        for method in methods:
            result = guesses[method][key]
            row[method] = result["prediction"]
            row[method + "_margin"] = result["margin"]
        output.append(row)
    if len(output) != 1537:
        raise ValueError("Incomplete registry")
    for s in ("primary", "reserve", "rest", "all"):
        sample = [r for r in output if s == "all" or r["split"] == s]
        print(s, len(sample), Counter({k: sum(r[k] == r["canonical"] for r in sample) for k in methods}))
    write_csv(args.docs / "retrieval.csv", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--docs", type=Path, required=True)
    parser.add_argument("--method", choices=("jaccard", "fm30", "gte", "score"), required=True)
    parser.add_argument("--gte", type=Path)
    args = parser.parse_args()
    catalog = json.loads((args.root / "language_catalog.json").read_text())
    if args.method == "score":
        score_predictions(args, catalog)
        return
    bank = json.loads(BANK.read_text())
    if Counter(map(len, bank.values())) != {4: 35, 3: 5}:
        raise ValueError("Wrong paraphrase bank")
    print("bank sha256", hashlib.sha256(BANK.read_bytes()).hexdigest())
    scores = jaccard if args.method == "jaccard" else lambda a, b: cosine(args, a, b)
    rows = rank([x["prompt"] for x in catalog.values()], bank, scores)
    write_csv(args.root / f"{args.method}_text.csv", rows)
    print(len(rows), "distinct prompts")


if __name__ == "__main__":
    main()
