"""Re-encode an episode cache in place-compatible form, without re-running any rollout.

Raw frames cost 114 MB per episode (133 frames x two 224 px cameras x three image sets). A
training process that picks a random episode per sample then re-reads ~114 MB over the
filesystem almost every step -- measured 333 ms per substituted sample on a 9.4 GB cache,
against 1.3 ms when the working set was small. JPEG at quality 95 makes the same episode
~8 MB, which fits the page cache, and decodes only the frames a sample uses.

So this tool exists: it re-encodes an existing cache instead of asking for another 8-GPU
generation run. No simulator, no GPU.

    python tools/compress_episode_cache.py \
        --in  /nfs/.../outputs/state_cache_v1 \
        --out /nfs/.../outputs/state_cache_v1_jpeg \
        --verify

Then point training at `--out` (or `--replace` to swap directories once verified).
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from ride_vla.data.episode_cache import read_episode, write_episode  # noqa: E402


class _Demo:
    """What `write_episode` needs, built from a decoded episode."""

    __slots__ = ("proprio", "actions", "images", "perturbed_variants", "suite", "task",
                 "source", "seed")


def _decode_all(episode) -> _Demo:
    import numpy as np

    demo = _Demo()
    demo.proprio = episode.proprio
    demo.actions = episode.actions
    demo.suite, demo.task, demo.source, demo.seed = (
        episode.suite, episode.task, episode.source, episode.seed,
    )
    demo.images = {
        key: np.stack([np.asarray(source.frame(index)) for index in range(source.length)])
        for key, source in episode.images.items()
    }
    demo.perturbed_variants = [
        {"images": {
            key: np.stack([np.asarray(source.frame(index)) for index in range(source.length)])
            for key, source in variant["images"].items()},
         "perturbation": variant["perturbation"]}
        for variant in episode.variants
    ]
    return demo


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--in", dest="source", required=True, help="existing cache root")
    parser.add_argument("--out", dest="target", required=True, help="where to write the result")
    parser.add_argument("--quality", type=int, default=95, help="JPEG quality (default 95)")
    parser.add_argument("--verify", action="store_true",
                        help="decode one frame per episode and compare against the source")
    parser.add_argument("--replace", action="store_true",
                        help="after the pass, move --in aside and rename --out into its place")
    parser.add_argument("--limit", type=int, default=0, help="stop after N episodes (debug)")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    import numpy as np

    args = parse_args(argv)
    source, target = Path(args.source), Path(args.target)
    if not source.is_dir():
        raise SystemExit(f"no such cache: {source}")
    if source.resolve() == target.resolve():
        raise SystemExit("--out must differ from --in (the tool rewrites, it does not edit)")
    episodes = sorted(source.rglob("*.npz"))
    if not episodes:
        raise SystemExit(f"no .npz under {source}")
    if args.limit:
        episodes = episodes[: args.limit]

    before = after = 0
    written = 0
    worst = 0.0
    for position, path in enumerate(episodes, 1):
        relative = path.relative_to(source).parent
        episode = read_episode(path)
        demo = _decode_all(episode)
        (target / relative).mkdir(parents=True, exist_ok=True)
        new_path = write_episode(target / relative, demo, int(path.stem.rsplit("__", 1)[-1]),
                                 quality=args.quality)
        before += path.stat().st_size
        after += new_path.stat().st_size
        written += 1
        if args.verify and episode.images:
            key = next(iter(episode.images))
            index = episode.images[key].length // 2
            rebuilt = read_episode(new_path)
            got = np.asarray(rebuilt.images[key].frame(index)).astype(int)
            want = np.asarray(episode.images[key].frame(index)).astype(int)
            worst = max(worst, float(np.abs(got - want).mean()))
        print(f"[{position}/{len(episodes)}] {relative.as_posix() or '.'}/{path.name} "
              f"{path.stat().st_size / 2**20:.0f} -> {new_path.stat().st_size / 2**20:.1f} MiB",
              flush=True)

    # Manifests are small and describe the generation, not the encoding: copy them through so
    # the cache still says where it came from.
    for manifest in source.rglob("manifest.json"):
        destination = target / manifest.relative_to(source)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(manifest, destination)

    ratio = (before / after) if after else 0.0
    print(f"\n{written} episode(s): {before / 2**30:.2f} GiB -> {after / 2**30:.2f} GiB "
          f"({ratio:.1f}x smaller)")
    if args.verify:
        print(f"verify: worst per-episode frame MAE against the source = {worst:.2f} (0-255)")

    if args.replace:
        aside = source.with_name(source.name + ".raw")
        if aside.exists():
            raise SystemExit(f"refusing to overwrite {aside}; move it away first")
        source.rename(aside)
        target.rename(source)
        print(f"replaced {source} (raw copy kept at {aside})")
    else:
        print(f"next: point training at --state-cache {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
