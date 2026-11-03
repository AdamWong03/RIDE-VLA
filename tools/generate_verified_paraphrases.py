#!/usr/bin/env python3
"""Build a *verified* paraphrase bank from the legacy string-only one, using a local LLM.

Why this exists: ``RIDE_VLA/data/processed_instructions.json`` is a dict of
``instruction -> [strings]``. ``VerifiedParaphraseBank`` refuses string-only candidates,
so with ``verified_only: true`` it accepted **0 of 400**, and every language draw in the
30k ECSD runs silently became an identity pair (``fallback/no_verified_paraphrase`` =
54,071 / 120,000 = 45%). The language axis was never trained, and nothing in the log said
so. This tool produces the format the loader accepts, with ``"verified": true`` set only
on candidates that pass two independent checks.

Two checks, both required:

1. **Deterministic guard** (``_guard_rewrite``, already in the sampler): colour set,
   numeric set, and the spatial-contrast pairs must be identical.
2. **LLM adjudication**: the model is shown the original and the candidate and asked
   whether a robot would have to do exactly the same thing. Thinking is left ON for this
   call -- the judgement is the whole product.

**What this is not.** An LLM adjudicator is weaker than a human reviewer, and the file
records that so nobody can mistake it for one: ``verifier`` names the model, and
``review`` says ``llm``. If a task's rewrites end up in a paper, spot-check them by hand.

Usage:
    export LLM_API_KEY=sk-...
    python tools/generate_verified_paraphrases.py --per-task 6
    python tools/generate_verified_paraphrases.py --limit 3      # smoke

The output is resumable: tasks already present are skipped, so a rate-limited run can be
restarted until it finishes.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from difflib import SequenceMatcher

from ride_vla.frameworks.ride_perturbation import _guard_rewrite  # noqa: E402

GENERATE_PROMPT = """Rewrite the task below as a DIFFERENT sentence that a person could say to a robot arm.

Rules:
- the meaning must be identical: same objects, same colours, same counts, same spatial
  relations, same destination
- the wording MUST differ from the input; do not repeat the input sentence
- one sentence, no explanation, no numbering
- vary the shape: sometimes imperative, sometimes a polite question, sometimes with the
  destination mentioned first; use a synonym for the action verb
- adding "please" in front of the unchanged sentence does NOT count as a rewrite

Acceptable changes: reorder the clauses; "pick up" -> "grab"/"take"; "put X on Y" ->
"place X onto Y"; add a short polite lead-in ("Could you ...", "Please ...").
Unacceptable changes: "on the ramekin" -> "next to the ramekin"; "black bowl" -> "bowl";
dropping the destination; adding a second object.

Task: {instruction}
Rewrite:"""

VERIFY_PROMPT = """You check whether two robot-task instructions ask for the same thing.

They are equivalent only if ALL of these match:
- the same objects (nothing added, nothing dropped)
- the same colours and other attributes
- the same counts
- the same spatial relations ("on the ramekin" is not "next to the ramekin")
- the same destination and the same final state

Original: {original}
Candidate: {candidate}

Answer with JSON only, no prose:
{{"equivalent": true or false, "reason": "<one short sentence>"}}"""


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
        raise RuntimeError(f"empty content (reasoning={len(message.get('reasoning_content') or '')})")
    return content


def clean(text: str) -> str:
    """Strip the decorations models add despite being told not to."""
    text = text.strip().splitlines()[0] if text.strip() else ""
    text = re.sub(r"^(rewrite|answer|sentence)\s*[:\-]\s*", "", text, flags=re.I)
    return text.strip().strip('"').strip("'").rstrip(".").strip()


def adjudicate(base_url: str, api_key: str, model: str, original: str, candidate: str) -> tuple[bool, str]:
    raw = chat(base_url, api_key, model,
               VERIFY_PROMPT.format(original=original, candidate=candidate),
               max_tokens=1200, temperature=0.0, thinking=True)
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        return False, f"unparseable verdict: {raw[:120]!r}"
    try:
        verdict = json.loads(match.group(0))
    except json.JSONDecodeError:
        return False, f"bad JSON verdict: {match.group(0)[:120]!r}"
    return bool(verdict.get("equivalent")), str(verdict.get("reason", ""))[:200]


def load_legacy(path: Path) -> dict[str, list[str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    entries = data.get("entries", data)
    if not isinstance(entries, dict):
        raise ValueError(f"{path}: expected a mapping of instruction -> [candidates]")
    return {str(k).strip(): v for k, v in entries.items() if isinstance(k, str)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bank", type=Path, default=REPO_ROOT / "RIDE_VLA/data/processed_instructions.json")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "RIDE_VLA/data/processed_instructions_verified.json")
    parser.add_argument("--base-url", default=os.environ.get("LLM_BASE_URL", "http://127.0.0.1:8084/v1"))
    parser.add_argument("--api-key", default=os.environ.get("LLM_API_KEY", ""))
    parser.add_argument("--model", default=os.environ.get("LLM_MODEL", "luban/Qwen3.8-27B"))
    parser.add_argument("--per-task", type=int, default=6, help="candidates to request per task")
    parser.add_argument("--keep", type=int, default=4, help="accepted rewrites to keep per task")
    parser.add_argument("--limit", type=int, default=0, help="only the first N tasks (smoke)")
    parser.add_argument("--sleep", type=float, default=0.0, help="pause between calls, seconds")
    parser.add_argument("--max-similarity", type=float, default=0.93,
                        help="reject a rewrite this close to the input (e.g. a bare 'Please ' prefix)")
    args = parser.parse_args(argv)

    if not args.api_key:
        print("Set LLM_API_KEY (or pass --api-key).", file=sys.stderr)
        return 3

    legacy = load_legacy(args.bank)
    existing = {}
    if args.out.is_file():
        existing = json.loads(args.out.read_text(encoding="utf-8")).get("entries", {})
    tasks = list(legacy)
    if args.limit:
        tasks = tasks[: args.limit]

    accepted_total = 0
    for index, instruction in enumerate(tasks, 1):
        if existing.get(instruction):
            print(f"[{index}/{len(tasks)}] skip (already {len(existing[instruction])}): {instruction[:60]}")
            continue
        print(f"[{index}/{len(tasks)}] {instruction[:70]}", flush=True)
        candidates: list[str] = []
        seen = {instruction.lower()}
        echoes = 0
        for _ in range(args.per_task):
            try:
                text = clean(chat(args.base_url, args.api_key, args.model,
                                  GENERATE_PROMPT.format(instruction=instruction),
                                  max_tokens=1200, temperature=0.85, thinking=True))
            except (urllib.error.URLError, RuntimeError, KeyError) as exc:
                print(f"    generate failed: {type(exc).__name__}: {exc}", file=sys.stderr)
                continue
            if args.sleep:
                time.sleep(args.sleep)
            if not text:
                continue
            if text.lower() in seen:
                echoes += 1
                continue
            seen.add(text.lower())
            if not _guard_rewrite(instruction, text):
                print(f"    guard rejected: {text[:80]}")
                continue
            similarity = SequenceMatcher(None, instruction.lower(), text.lower()).ratio()
            if similarity > args.max_similarity:
                print(f"    too close to the input ({similarity:.2f}): {text[:80]}")
                continue
            candidates.append(text)

        approved = []
        for text in candidates:
            if len(approved) >= args.keep:
                break
            try:
                ok, reason = adjudicate(args.base_url, args.api_key, args.model, instruction, text)
            except (urllib.error.URLError, RuntimeError, KeyError) as exc:
                print(f"    verify failed: {type(exc).__name__}: {exc}", file=sys.stderr)
                continue
            if args.sleep:
                time.sleep(args.sleep)
            print(f"    {'OK  ' if ok else 'NO  '} {text[:80]}")
            if ok:
                approved.append({"text": text, "verified": True, "verifier": args.model,
                                 "verifier_reason": reason})
        if approved:
            existing[instruction] = approved
            accepted_total += len(approved)
        if not candidates:
            print(f"    -> 0 candidates generated ({echoes} echo(es) of the input, "
                  f"{args.per_task} requested): the model is not paraphrasing", file=sys.stderr)
        print(f"    -> {len(approved)} accepted of {len(candidates)} generated")

        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({
            "version": 1,
            "review": "llm",
            "verifier": args.model,
            "verifier_endpoint": args.base_url,
            "review_note": (
                "Candidates passed a deterministic attribute/spatial guard and an LLM "
                "adjudication. This is NOT a human review: spot-check before publishing."
            ),
            "entries": existing,
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    total = sum(len(v) for v in existing.values())
    print(f"\n{len(existing)} tasks, {total} verified rewrites -> {args.out}")
    if len(existing) < len(legacy):
        print(f"INCOMPLETE: {len(legacy) - len(existing)} task(s) have no accepted rewrite. "
              "Re-run to continue, or those tasks keep falling back to the original text.",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
