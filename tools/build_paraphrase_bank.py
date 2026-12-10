#!/usr/bin/env python3
"""Build the verified paraphrase bank that `ecsd.train --paraphrase-file` reads.

**Format.** Flat ``{canonical instruction: [paraphrase, ...]}``, which is exactly what
:func:`ecsd.train.load_paraphrases` accepts. Provenance goes to a sidecar ``<out>.meta.json``
instead of into the bank, because the loader takes the file literally and a wrapper key would be
read as a task. The old `RIDE_VLA/data/processed_instructions.json` on the other branches is the
legacy **string-only** bank (40 tasks, 400 candidates, no verification); it is not what this
produces and it is the file whose candidates a `verified_only` loader rejected wholesale.

**Why the bank is an input and not part of the recipe.** A paraphrase is a perturbation of the
*instruction* in a same-state pair: the physical state must stay the same, so the language may vary
only where the task does not. Whether a given rewrite preserves that is a judgement about English,
not something the trainer can check at run time, so the bank is curated here, once, and reviewed.

**How the rewrite rules are used.** They are *reference* for the generation call, not a filter
that decides what may be said. A real annotator writes "grab the bowl off the stove" where the
canonical says "pick up the black bowl on the stove", and a rule that demands the same preposition
multiset throws that away. So the checks are two tiers:

1. **Hard guard** — only what can never be equivalent: the colour set, the numeric set, negation,
   and narrowing words ("only one"). These are cheap, unambiguous, and a model can wave them
   through by accident.
2. **Soft notes** — the location-preposition classes and the quantifier class. A difference here is
   *recorded*, not fatal: the candidate goes to adjudication with the note attached, and the note is
   written into the sidecar next to the verdict so a reviewer can see what was traded.

Then the model decides, and variety is the point: generation runs at temperature 1.0 with a rotating
style hint and persona per attempt, because the first full run at 0.9 returned the same sentence
over and over (235 of 288 rejections were exact repeats).

**Disjointness from the test set.** `--avoid` takes a file of sentences (one per line) that a
paraphrase must not reproduce; for LIBERO-Plus that is every ``(:language ...)`` string in its bddl
files, which is what "strictly disjoint from LIBERO-Plus test instructions" means operationally.

**What this is not.** An LLM adjudicator is weaker than a human reviewer; the sidecar records the
model, the endpoint and the per-candidate reasons so a reviewer can re-derive every decision. Read
the output before publishing it.

Usage::

    export LLM_API_KEY=sk-...
    python tools/build_paraphrase_bank.py --tasks-from "$ECSD_PAIRS" \
        --avoid /tmp/libero_plus_language.txt --out data/paraphrases_libero_v1.json
    python tools/build_paraphrase_bank.py --tasks-from "$ECSD_PAIRS" --limit 2   # smoke

The output is resumable: a task already present with enough accepted rewrites is skipped, so a
rate-limited or interrupted run continues where it stopped.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import UTC, datetime
from difflib import SequenceMatcher
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from ecsd.data.pairs import COLOR_TERMS  # noqa: E402  the same colour set the augmenter protects

#: A backstop only; semantic equivalence is the adjudicator's job. Each pair must be on the same
#: side in both sentences.
SPATIAL_CONTRASTS = (
    ("left", "right"),
    ("above", "below"),
    ("front", "behind"),
    ("before", "after"),
    ("clockwise", "counterclockwise"),
    ("open", "closed"),
)

#: Location prepositions, grouped into the classes a paraphrase may swap freely. "in"/"into" and
#: "on"/"onto" are the same destination; "on" and "next to" are not, which is the distinction this
#: check exists to protect. Longest surface form wins, so "in front of" is not read as "in".
PREPOSITION_CLASSES = {
    "in front of": "front", "in the front of": "front",
    "behind": "behind", "at the back of": "behind", "in the back of": "behind",
    "next to": "beside", "beside": "beside", "alongside": "beside", "near": "beside",
    "between": "between", "among": "between", "amid": "between", "amongst": "between",
    "in the middle of": "middle", "in the center of": "middle", "in the centre of": "middle",
    "to the right of": "right", "on the right of": "right", "right of": "right",
    "to the left of": "left", "on the left of": "left", "left of": "left",
    "on top of": "on", "on": "on", "onto": "on", "upon": "on", "atop": "on",
    "inside": "in", "inside of": "in", "in": "in", "into": "in", "within": "in",
    "from": "in",  # "pick the bowl up from the drawer" and "in the drawer" name the same place
    "outside": "outside", "outside of": "outside",
    "above": "above", "over": "above", "below": "below", "under": "below",
    "underneath": "below", "beneath": "below",
}

#: Phrasal verbs whose particle is a preposition word. "turn on the stove and put the moka pot on
#: it" has two "on"s in one sentence but only one location, so the particle is removed from both
#: sides before the location classes are counted.
PHRASAL_VERBS = ("turn on", "turn off", "switch on", "switch off", "fire up", "light up")

#: Quantity words. Interchangeable with each other ("both moka pots" / "the two moka pots"), but a
#: rewrite may not narrow the task: "only one of them" is a different task.
QUANTIFIERS = frozenset({"both", "two", "2", "each", "all"})
LIMITING_WORDS = ("only", "solely", "single", "one)", "one of")

#: Rotated per attempt so successive draws differ in voice as well as in wording.
PERSONAS = (
    "You are a robotics data annotator",
    "You are an editor rewriting a line in a manual",
    "You are a home-robot user giving an instruction",
    "You are paraphrasing for someone who has never seen this task",
)

#: One hint per attempt. Without it the model returns the same sentence over and over: 235 of 288
#: rejections in the first full run were exact repeats of an earlier candidate for the same task.
STYLE_HINTS = (
    "plain imperative",
    "polite question starting with 'Could you'",
    "polite question starting with 'Would you'",
    "use a synonym for the action verb (grab, take, lift, place, set, drop)",
    "name the destination before the object ('Into the basket, put ...')",
    "describe where the object is first ('The bowl on the plate: pick it up and ...')",
    "start with 'Go ahead and'",
    "one short sentence, no lead-in",
    "use 'please' at the end",
    "say 'I need you to' first",
    "use 'then' to join the two actions",
    "use 'and' to join the two actions",
)

GENERATE_PROMPT = """{persona}. You are writing an alternative phrasing for a robot benchmark: a
sentence a real person could say to a robot arm that means exactly the same thing as the task.

What must survive (this is the meaning, not the wording):
- the meaning must be identical: same objects, same colours, same counts, same spatial relations,
  same destination, same final state
- the wording MUST differ from the input; do not repeat the input sentence
- one sentence, no explanation, no numbering, no quotes
- vary the shape: sometimes imperative, sometimes a polite question; a synonym for the action verb
  is welcome
- adding "please" in front of the unchanged sentence does NOT count as a rewrite

Anything else is fair game, and range matters more than polish. A person might say it short or
wordy, formal or casual, imperative or as a question, from the object's side, from the machine's
side, with the destination first, with a clunky but faithful rephrasing. Punctuation and casing do
not matter. Do not normalise towards the input: if your sentence starts to look like the task, write
it differently.

Task: {instruction}
Style: {style}
Rewrite:"""

VERIFY_PROMPT = """You check whether two robot-task instructions ask for the same thing.

They are equivalent only if ALL of these match:
- the same objects, nothing added and nothing dropped
- the same colours and other attributes
- the same counts
- the same spatial relations ("on the ramekin" is not "next to the ramekin")
- the same destination and the same final state
- the same number of separate actions, in the same order

Original: {original}
Candidate: {candidate}

Answer with JSON only, no prose:
{{"equivalent": true or false, "reason": "<one short sentence>"}}"""


# -- text ---------------------------------------------------------------
def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z]+|\d+(?:\.\d+)?", text.lower())


def norm(text: str) -> str:
    """Case, punctuation and whitespace folded away, for equality checks only."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", text.lower())).strip()


def preposition_classes(text: str) -> Counter:
    """Count the location phrases by class, longest surface form first, particles removed."""
    lowered = " " + norm(text) + " "
    for phrasal in PHRASAL_VERBS:
        lowered = lowered.replace(" " + phrasal + " ", " ")
    found: Counter = Counter()
    for surface in sorted(PREPOSITION_CLASSES, key=len, reverse=True):
        pattern = " " + surface + " "
        while pattern in lowered:
            found[PREPOSITION_CLASSES[surface]] += 1
            lowered = lowered.replace(pattern, " ", 1)
    return found


def hard_guard(original: str, rewrite: str) -> str | None:
    """Rejection reason for a rewrite that cannot mean the same thing, else None.

    Deliberately small. Only invariants that no faithful paraphrase may touch: an introduced or
    dropped colour, a change of count, a flipped negation, an added narrowing word.
    """
    a, b = set(tokens(original)), set(tokens(rewrite))
    if (a & COLOR_TERMS) != (b & COLOR_TERMS):
        return f"colour set {sorted(a & COLOR_TERMS)} -> {sorted(b & COLOR_TERMS)}"
    numbers = lambda s: set(re.findall(r"\b\d+(?:\.\d+)?\b", s))  # noqa: E731
    if numbers(original) != numbers(rewrite):
        return "number set changed"
    if bool("not" in a) != bool("not" in b):
        return "negation changed"
    added_limits = [w for w in LIMITING_WORDS if w in norm(rewrite) and w not in norm(original)]
    if added_limits:
        # "both X and Y" -> "X and Y" keeps the task; "both X and Y" -> "only one of them" does not.
        return f"narrowing words added: {added_limits}"
    return None


def soft_notes(original: str, rewrite: str) -> list[str]:
    """Differences worth recording but not worth rejecting on their own.

    A location class that moved ("on the ramekin" vs "next to the ramekin") is the dangerous kind of
    drift, so it is surfaced to the adjudicator and to the sidecar rather than dropped silently --
    but it is not fatal, because "in the drawer" and "from the drawer" are the same place and a rule
    that cannot tell them apart deletes good sentences.
    """
    notes = []
    pa, pb = preposition_classes(original), preposition_classes(rewrite)
    if pa != pb:
        notes.append(f"locations {dict(pa)} -> {dict(pb)}")
    a, b = set(tokens(original)), set(tokens(rewrite))
    if bool(a & QUANTIFIERS) != bool(b & QUANTIFIERS):
        notes.append(f"quantifier {sorted(a & QUANTIFIERS)} -> {sorted(b & QUANTIFIERS)}")
    for lhs, rhs in SPATIAL_CONTRASTS:
        if bool(lhs in a) != bool(rhs in a) and bool(lhs in b) == bool(rhs in b):
            continue
        if bool(lhs in a) != bool(lhs in b) and bool(rhs in b) != bool(rhs in a):
            notes.append(f"spatial {lhs}/{rhs}")
    return notes


def clean(text: str) -> str:
    """Strip what models add despite being told not to."""
    first = text.strip().splitlines()[0] if text.strip() else ""
    first = re.sub(r"^(rewrite|answer|sentence|task)\s*[:\-]\s*", "", first, flags=re.I)
    return first.strip().strip('"').strip("'").rstrip(".").strip()


# -- the model ----------------------------------------------------------
def chat(base_url: str, api_key: str, model: str, prompt: str, *, max_tokens: int,
         temperature: float, thinking: bool, timeout: float = 240.0) -> str:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.load(response)
    message = payload["choices"][0]["message"]
    content = (message.get("content") or "").strip()
    if not content:
        raise RuntimeError(
            f"empty content (reasoning={len(message.get('reasoning_content') or '')} chars)")
    return content


def adjudicate(base_url: str, api_key: str, model: str, original: str,
               candidate: str) -> tuple[bool, str]:
    raw = chat(base_url, api_key, model,
               VERIFY_PROMPT.format(original=original, candidate=candidate),
               max_tokens=2048, temperature=0.0, thinking=True)
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        return False, f"unparseable verdict: {raw[:160]!r}"
    try:
        verdict = json.loads(match.group(0))
    except json.JSONDecodeError:
        return False, f"bad JSON verdict: {match.group(0)[:160]!r}"
    return bool(verdict.get("equivalent")), str(verdict.get("reason", ""))[:240]


# -- inputs -------------------------------------------------------------
def tasks_from_pairs(pairs: Path) -> list[str]:
    """The canonical instructions the pair cache actually serves, in first-seen order.

    Reading the cache rather than the benchmark source is deliberate: the bank is keyed by
    ``episode.task``, so the keys must be that string byte for byte, not the benchmark's.
    """
    import numpy as np

    files = sorted(glob.glob(str(pairs / "*_pairs_v*" / "part*of*" / "*.npz")))
    if not files:
        files = sorted(glob.glob(str(pairs / "part*of*" / "*.npz")))
    if not files:
        raise SystemExit(f"no .npz under {pairs}")
    seen: dict[str, None] = {}
    for path in files:
        with np.load(path, allow_pickle=False) as handle:
            if "task" in handle.files:
                seen.setdefault(str(handle["task"]), None)
    return list(seen)


def load_avoid(path: Path | None) -> set[str]:
    if path is None or not path.is_file():
        return set()
    return {norm(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


# -- prune --------------------------------------------------------------
def prune(args) -> int:
    """Keep a set that is faithful *and* not five copies of one sentence.

    Generated paraphrases cluster: "put it into the basket", "put it into the basket, please" and
    "place it into the basket" are three draws of one phrasing, and a language perturbation sampled
    from them is not three times as surprising. Kept order is by distance from the canonical
    sentence, so the survivors are the ones that actually move away from the input.
    """
    bank = {str(k): [str(x) for x in v] for k, v in
            json.loads(args.out.read_text(encoding="utf-8")).items()}
    dropped = 0
    for instruction, options in list(bank.items()):
        ranked = sorted(options, key=lambda t: SequenceMatcher(
            None, norm(instruction), norm(t)).ratio())
        keep: list[str] = []
        for text in ranked:
            if all(SequenceMatcher(None, norm(text), norm(other)).ratio() <= args.prune
                   for other in keep):
                keep.append(text)
        keep.sort(key=lambda t: options.index(t))
        dropped += len(options) - len(keep)
        bank[instruction] = keep
        if len(keep) < len(options):
            print(f"  {len(options)} -> {len(keep)}: {instruction[:64]}")
    args.out.write_text(json.dumps(bank, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"pruned {dropped} near-duplicate(s); {sum(len(v) for v in bank.values())} left")
    return 0


# -- main ---------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks-from", type=Path, required=True,
                        help="pair cache (ECSD_PAIRS) or a JSON list of canonical instructions")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "data/paraphrases_libero_v1.json")
    parser.add_argument("--avoid", type=Path, default=None,
                        help="sentences a paraphrase must not reproduce (LIBERO-Plus languages)")
    parser.add_argument("--base-url", default=os.environ.get("LLM_BASE_URL", "http://127.0.0.1:8084/v1"))
    parser.add_argument("--api-key", default=os.environ.get("LLM_API_KEY", ""))
    parser.add_argument("--model", default=os.environ.get("LLM_MODEL", "llab-rl/DeepSeek-V4.1-Flash"))
    parser.add_argument("--per-task", type=int, default=8, help="candidates to request per task")
    parser.add_argument("--keep", type=int, default=4, help="accepted rewrites to keep per task")
    parser.add_argument("--limit", type=int, default=0, help="only the first N tasks (smoke)")
    parser.add_argument("--sleep", type=float, default=0.0, help="pause between calls, seconds")
    parser.add_argument("--max-similarity", type=float, default=0.90,
                        help="reject a rewrite this close to the input")
    parser.add_argument("--gen-thinking", action=argparse.BooleanOptionalAction, default=False,
                        help="enable thinking for the generation calls (slower, no clear gain)")
    parser.add_argument("--prune", type=float, default=0.0, metavar="SIM",
                        help="offline: drop near-duplicates within a task above this similarity "
                             "(no model calls; 0.92 is a reasonable value)")
    args = parser.parse_args(argv)

    if args.prune:
        return prune(args)

    if not args.api_key:
        print("Set LLM_API_KEY (or pass --api-key).", file=sys.stderr)
        return 3

    if args.tasks_from.suffix == ".json":
        tasks = [str(t) for t in json.loads(args.tasks_from.read_text(encoding="utf-8"))]
    else:
        tasks = tasks_from_pairs(args.tasks_from)
    if args.limit:
        tasks = tasks[: args.limit]
    print(f"{len(tasks)} canonical instruction(s) from {args.tasks_from}", flush=True)

    avoid = load_avoid(args.avoid)
    print(f"{len(avoid)} sentence(s) to avoid" if avoid else "no avoid list", flush=True)

    bank: dict[str, list[str]] = {}
    meta_path = args.out.with_suffix(".meta.json")
    meta: dict = {"version": 1, "review": "llm", "model": args.model,
                  "endpoint": args.base_url, "generated": None, "tasks": {}}
    if args.out.is_file():
        bank = {str(k): [str(x) for x in v] for k, v in
                json.loads(args.out.read_text(encoding="utf-8")).items()}
    if meta_path.is_file():
        meta.update(json.loads(meta_path.read_text(encoding="utf-8")))

    def flush() -> None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(bank, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        meta["generated"] = datetime.now(UTC).isoformat(timespec="seconds")
        meta["tasks_count"] = len(bank)
        meta["paraphrases_count"] = sum(len(v) for v in bank.values())
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    for index, instruction in enumerate(tasks, 1):
        if len(bank.get(instruction, [])) >= args.keep:
            print(f"[{index}/{len(tasks)}] skip ({len(bank[instruction])} kept): {instruction[:64]}")
            continue
        print(f"[{index}/{len(tasks)}] {instruction[:72]}", flush=True)
        wanted = norm(instruction)
        candidates: list[str] = []
        notes: list[list[str]] = []
        seen = {wanted}
        rejected: list[dict] = []
        for attempt in range(args.per_task):
            try:
                raw = chat(args.base_url, args.api_key, args.model,
                           GENERATE_PROMPT.format(
                               persona=PERSONAS[attempt % len(PERSONAS)],
                               instruction=instruction,
                               style=STYLE_HINTS[attempt % len(STYLE_HINTS)]),
                           max_tokens=4096, temperature=1.0, thinking=args.gen_thinking)
            except (urllib.error.URLError, RuntimeError, KeyError) as exc:
                print(f"    generate failed: {type(exc).__name__}: {exc}", file=sys.stderr)
                continue
            if args.sleep:
                time.sleep(args.sleep)
            text = clean(raw)
            if not text:
                continue
            folded = norm(text)
            if folded in seen:
                rejected.append({"text": text, "stage": "duplicate"})
                continue
            seen.add(folded)
            reason = hard_guard(instruction, text)
            if reason:
                rejected.append({"text": text, "stage": "hard-guard", "reason": reason})
                print(f"    hard guard: {reason} | {text[:72]}")
                continue
            similarity = SequenceMatcher(None, wanted, folded).ratio()
            if similarity > args.max_similarity:
                rejected.append({"text": text, "stage": "similarity", "reason": f"{similarity:.2f}"})
                print(f"    too close ({similarity:.2f}): {text[:72]}")
                continue
            twin = max((SequenceMatcher(None, norm(t), folded).ratio() for t in candidates), default=0.0)
            if twin > args.max_similarity:
                # "Place both moka pots onto the stove" and "Please place both moka pots onto the
                # stove" are two draws of one sentence; spending a slot on the second buys no
                # language diversity, which is the only thing this bank exists to provide.
                rejected.append({"text": text, "stage": "near-duplicate", "reason": f"{twin:.2f}"})
                print(f"    near-duplicate of a kept candidate ({twin:.2f}): {text[:64]}")
                continue
            if folded in avoid:
                rejected.append({"text": text, "stage": "avoid", "reason": "LIBERO-Plus sentence"})
                print(f"    avoid-list hit: {text[:72]}")
                continue
            candidates.append(text)
            notes.append(soft_notes(instruction, text))

        accepted = list(bank.get(instruction, []))
        verdicts: list[dict] = meta["tasks"].get(instruction, {}).get("verdicts", [])
        for text, note in zip(candidates, notes, strict=False):
            if len(accepted) >= args.keep:
                break
            try:
                ok, reason = adjudicate(args.base_url, args.api_key, args.model, instruction, text)
            except (urllib.error.URLError, RuntimeError, KeyError) as exc:
                print(f"    verify failed: {type(exc).__name__}: {exc}", file=sys.stderr)
                continue
            if args.sleep:
                time.sleep(args.sleep)
            verdicts.append({"text": text, "equivalent": ok, "reason": reason, "notes": note})
            print(f"    {'OK ' if ok else 'NO '} {text[:76]}")
            if ok:
                accepted.append(text)
        if accepted:
            bank[instruction] = accepted
        meta["tasks"][instruction] = {
            "kept": len(accepted),
            "candidates": len(candidates),
            "rejected": rejected,
            "verdicts": verdicts,
        }
        print(f"    -> {len(accepted)} kept of {len(candidates)} guarded candidates", flush=True)
        flush()

    flush()
    empty = [t for t in tasks if not bank.get(t)]
    missing = [t for t in tasks if len(bank.get(t, [])) < args.keep]
    print(f"\n{len(bank)} task(s), {sum(len(v) for v in bank.values())} paraphrase(s) -> {args.out}")
    if missing:
        print(f"top-up available: {len(missing)} task(s) below {args.keep} (re-run to continue)",
              file=sys.stderr)
    if empty:
        print(f"INCOMPLETE: {len(empty)} task(s) accepted nothing", file=sys.stderr)
        for task in empty[:5]:
            print(f"  - {task}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
