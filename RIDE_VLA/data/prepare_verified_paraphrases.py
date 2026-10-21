#!/usr/bin/env python3
"""Convert a legacy paraphrase-bank JSON to a *manual review template*.

This script deliberately NEVER auto-approves candidates. A reviewer must set
"verified": true for semantically equivalent rewrites before training.

Usage:
    python RIDE_VLA/data/prepare_verified_paraphrases.py \
        path/to/processed_instructions.json \
        RIDE_VLA/data/processed_instructions_verified.json
"""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    with args.source.open(encoding="utf-8") as stream:
        data = json.load(stream)
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON mapping from original instruction to paraphrases")
    entries = data.get("entries", data)
    if not isinstance(entries, dict):
        raise ValueError("Unexpected 'entries' format")
    converted = {}
    for original, values in entries.items():
        if not isinstance(original, str):
            continue
        if isinstance(values, dict):
            values = values.get("paraphrases", values.get("candidates", []))
        if not isinstance(values, list):
            continue
        candidates = []
        for value in values:
            text = value if isinstance(value, str) else value.get("text") if isinstance(value, dict) else None
            if not isinstance(text, str) or not text.strip() or text.strip() == original.strip():
                continue
            candidates.append({"text": text, "verified": False})
        converted[original] = candidates
    output = {"version": 1, "review_note": "Manual semantic review required: set verified=true only for task-equivalent rewrites.",
              "entries": converted}
    if args.destination.exists():
        raise FileExistsError(f"Refusing to overwrite: {args.destination}")
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    with args.destination.open("w", encoding="utf-8") as stream:
        json.dump(output, stream, ensure_ascii=False, indent=2)
    print(f"Wrote {len(converted)} instruction entries to {args.destination}. No candidates were auto-verified.")


if __name__ == "__main__":
    main()
