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

from aefd.eval.privileged.language import words
from aefd.eval.privileged.manifest import TEXT_VIEWS, read, write_csv
from aefd.eval.privileged.stats import load_csv, rounded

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


def routed(root, rows, catalog, *, choice=False):
    scores = {r["query_sha256"]: r for r in load_csv(root / "gte_text.csv")}
    if choice:
        judgments = {r["query_sha256"]: r["prediction"] for r in load_csv(root / "choice_text.csv")}
    results = []
    for row in rows:
        key = digest(catalog[row["uid"]]["prompt"])
        top = scores[key]["prediction"]
        result = dict(row, retrieved=top)
        if choice:
            other = scores[key]["runner_up"]
            chosen = judgments[key]
            if top == other or chosen not in (top, other):
                raise ValueError("Invalid two-way prediction")
            result.update(choice=chosen, other=other if chosen == top else top)
        results.append(result)
    return results


def effective(row, view):
    """A cache hit requires an identical string at the same episode, policy and noise keys."""
    if view in TEXT_VIEWS and row[view] == row["canonical"]:
        return "c"
    if view in {"choice", "other"} and row[view] == row["retrieved"]:
        return "retrieved"
    return view


def jaccard(queries, candidates):
    def tokens(t):
        return set(words(t).split()) - STOP

    a = [tokens(t) for t in queries]
    b = [tokens(t) for t in candidates]
    return np.array([[len(x & y) / max(len(x | y), 1) for y in b] for x in a])


def fm_text(args):
    import torch
    from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks

    from aefd.eval.privileged.policy import Frozen
    from aefd.flow import backend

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


def qwen(folder, pins, *, bidirectional):
    """Use built-in Transformers and stream one local shard at a time."""
    import torch
    from safetensors import safe_open
    from transformers import Qwen2Config, Qwen2Model, Qwen2TokenizerFast
    from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding

    from aefd.eval.privileged.weights import sha

    config = Qwen2Config.from_pretrained(folder, local_files_only=True)
    if bool(getattr(config, "is_causal", True)) == bidirectional or config.use_sliding_window:
        raise ValueError("Unexpected attention config")
    config._attn_implementation = "sdpa"
    tokenizer = Qwen2TokenizerFast.from_pretrained(folder, local_files_only=True, padding_side="right")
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
    if pins.exists():
        if json.loads(pins.read_text()) != hashes:
            raise ValueError("Text model has changed")
    else:
        pins.write_text(json.dumps(hashes, indent=2, sort_keys=True) + "\n")
    return model, tokenizer


def gte_text(args):
    import torch

    # This checkpoint's custom tokenizer appends EOS. The built-in Qwen2 tokenizer
    # ignores add_eos_token, so request plain tokens and supply the terminator once.
    if not json.loads((args.gte / "tokenizer_config.json").read_text())["add_eos_token"]:
        raise ValueError("Expected GTE's EOS pooling contract")
    model, tokenizer = qwen(args.gte, args.docs / "gte.json", bidirectional=True)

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


def decide(first, second, ab, ba):
    """Express both binary log odds in the same order. Positive favors the first command."""
    margin = 0.5 * (ab - ba)
    if not np.isfinite(margin):
        raise ValueError("Invalid log odds")
    return {"prediction": first if margin >= 0 else second, "margin": margin, "ab": ab, "ba": ba}


def choose(args, texts, ranking=None):
    import torch
    from safetensors import safe_open

    def question(tokenizer, request, a, b):
        return tokenizer.apply_chat_template(
            [
                {
                    "role": "system",
                    "content": "Identify which of two robot commands means the same thing as the request. "
                    "Preserve the requested action, objects, attributes, spatial relations and destination. "
                    "Ignore conversational context. Reply with just A or B.",
                },
                {"role": "user", "content": f"Request: {request}\nA: {a}\nB: {b}"},
            ],
            add_generation_prompt=True,
            tokenize=False,
        )

    def score(batch):
        tokens = tokenizer(batch, add_special_tokens=False, padding=True, return_tensors="pt").to("cuda")
        x = model(input_ids=tokens.input_ids, attention_mask=tokens.attention_mask, use_cache=False)
        last = x.last_hidden_state[torch.arange(len(batch), device="cuda"), tokens.attention_mask.sum(-1) - 1]
        logits = last.float() @ head.T
        return (logits[:, 0] - logits[:, 1]).cpu().tolist()

    if ranking is None:
        ranking = load_csv(args.root / "gte_text.csv")
    guesses = {r["query_sha256"]: r for r in ranking}
    results = []
    with torch.inference_mode():
        model, tokenizer = qwen(args.judge, args.docs / "judge.json", bidirectional=False)
        query_ids = [tokenizer.encode(c, add_special_tokens=False) for c in ("A", "B")]
        if [len(v) for v in query_ids] != [1, 1]:
            raise ValueError("Expected one token per label")
        filename = json.loads((args.judge / "model.safetensors.index.json").read_text())["weight_map"]["lm_head.weight"]
        with safe_open(args.judge / filename, framework="pt", device="cpu") as f:
            head = f.get_tensor("lm_head.weight")[[x[0] for x in query_ids]].float().to("cuda")
        prompts = sorted(set(texts))
        for i in range(0, len(prompts), 8):
            batch, keys = [], []
            for text in prompts[i : i + 8]:
                key = digest(text)
                first, second = guesses[key]["prediction"], guesses[key]["runner_up"]
                keys.append((key, first, second))
                batch.extend([question(tokenizer, text, first, second), question(tokenizer, text, second, first)])
            scores = score(batch)
            for (key, first, second), ab, ba in zip(keys, scores[::2], scores[1::2], strict=True):
                results.append({"query_sha256": key, **decide(first, second, ab, ba)})
            if i % 200 == 0:
                print(len(results), "text pairs", flush=True)
    return rounded(results)


def score_predictions(args, catalog):
    source = json.loads((args.root / "catalog.json").read_text())
    canonical = {
        (r["suite"], r["task"]): source[r["uid"]]["prompt"].partition(" view ")[0]
        for r in read(args.docs / "manifest.csv")
    }
    split = {r["uid"]: r["split"] for r in read(args.docs / "language.csv")}
    methods = ("jaccard", "fm30", "gte", "choice")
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
        row["second"] = guesses["gte"][key]["runner_up"]
        row["ab"] = guesses["choice"][key]["ab"]
        row["ba"] = guesses["choice"][key]["ba"]
        if row["choice"] not in (row["gte"], row["second"]):
            raise ValueError("Unexpected selection")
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
    parser.add_argument("--method", choices=("jaccard", "fm30", "gte", "choice", "score"), required=True)
    parser.add_argument("--gte", type=Path)
    parser.add_argument("--judge", type=Path)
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
    texts = [x["prompt"] for x in catalog.values()]
    rows = choose(args, texts) if args.method == "choice" else rank(texts, bank, scores)
    write_csv(args.root / f"{args.method}_text.csv", rows)
    print(len(rows), "distinct prompts")


if __name__ == "__main__":
    main()
