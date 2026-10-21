#!/usr/bin/env python3
"""Create an independent RIDE-VLA working tree from a checked-out local StarVLA.

Copies Git-tracked files, keeps source untouched, adds RIDE-VLA overlay.
Fails closed on symlinks and obviously private/binary assets. Review output
before any remote push: no static scanner can promise a secret-free repository.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

PROTECTED_SEGMENTS = {
    '.git', '.venv', 'venv', '__pycache__', '.pytest_cache', 'wandb',
    'checkpoints', 'checkpoint', 'outputs', 'output', 'logs', 'datasets',
    'dataset', '.ssh', '.config', '.cache', '.huggingface',
}
PROTECTED_NAMES = {'credentials.json', 'secrets.json', '.env', '.netrc', 'id_rsa', 'id_ed25519'}
BLOCKED_SUFFIXES = {'.pt', '.pth', '.ckpt', '.safetensors', '.bin', '.pem', '.key', '.p12',
                    '.pfx', '.npy', '.npz', '.parquet', '.arrow', '.zip', '.tar', '.h5'}


def safe_regular_file(rel: Path) -> bool:
    if rel.is_absolute() or '..' in rel.parts:
        return False
    if any(p in PROTECTED_SEGMENTS for p in rel.parts):
        return False
    if any(p.startswith('.env') for p in rel.parts):
        return False
    if rel.name in PROTECTED_NAMES or rel.suffix.lower() in BLOCKED_SUFFIXES:
        return False
    if rel.name.startswith('processed_instructions') and rel.suffix == '.json':
        return False
    return True


def tracked_files(src: Path) -> list[Path]:
    proc = subprocess.run(['git', '-C', str(src), 'ls-files', '-z'],
                          capture_output=True, check=True)
    return [Path(p.decode('utf-8')) for p in proc.stdout.split(b'\0') if p]


def copy_one(src: Path, dst: Path, rel: Path) -> bool:
    if not safe_regular_file(rel):
        return False
    target = src / rel
    if target.is_symlink() or not target.is_file() or target.stat().st_size > 5_000_000:
        return False
    dest = dst / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(target, dest)
    return True


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--destination', type=Path, required=True)
    a = p.parse_args()
    src = a.source.expanduser().resolve()
    dst = a.destination.expanduser().resolve()
    overlay = Path(__file__).resolve().parent.parent
    if not (src / 'starVLA/model').is_dir():
        p.error(f'Not a StarVLA checkout: {src}')
    if dst.exists():
        p.error(f'Destination already exists; refusing overwrite: {dst}')
    if dst == src or src in dst.parents or dst in src.parents:
        p.error('Destination must be outside source and its ancestors.')
    files = tracked_files(src)
    dst.mkdir(parents=True)
    count = 0
    for rel in files:
        count += copy_one(src, dst, rel)
    # Commonly user-owned RIDE scripts may be untracked in StarVLA.
    for area in ('train', 'eval'):
        sub = src / 'RIDE_VLA' / area
        if sub.exists():
            for path in sub.glob('*.sh'):
                rel = path.relative_to(src)
                if rel not in files:
                    count += copy_one(src, dst, rel)
    # Overlay our targeted files without copying git metadata, cached data or patches.
    targets = [
        'starVLA/model/framework/intent_vla.py',
        'starVLA/model/framework/ecsd_core.py',
        'starVLA/model/framework/ride_perturbation.py',
    ]
    for rel in targets:
        fp = overlay / rel
        if not fp.is_file():
            p.error(f'Missing overlay file: {fp}')
        dest = dst / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(fp, dest)
    for directory in ('RIDE_VLA/config', 'RIDE_VLA/tests', 'RIDE_VLA/data', 'docs'):
        srcdir = overlay / directory
        if not srcdir.is_dir():
            continue
        for path in srcdir.rglob('*'):
            if path.is_file() and not path.is_symlink() and safe_regular_file(path.relative_to(overlay)):
                dest = dst / path.relative_to(overlay)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, dest)
    for name in ('README.md', 'NOTICE.md'):
        shutil.copy2(overlay / name, dst / name)
    # Preserve the local checkout's license; it is the source of upstream terms.
    if not (dst / 'LICENSE').exists():
        shutil.copy2(overlay / 'LICENSE', dst / 'LICENSE')
    # Retain upstream ignore patterns and append RIDE-specific safety exclusions.
    existing_ignore = (dst / '.gitignore').read_text() if (dst / '.gitignore').exists() else ''
    (dst / '.gitignore').write_text(existing_ignore + '\n# RIDE-VLA additions\n' + (overlay / '.gitignore').read_text())
    # Leave helper available in produced repo for provenance but do not publish credentials.
    (dst / 'tools').mkdir(exist_ok=True)
    for helper in ('build_from_local_starvla.py', 'publish_private.sh'):
        shutil.copy2(overlay / 'tools' / helper, dst / 'tools' / helper)
    print(f'Created {dst} from {count} eligible tracked/local StarVLA files.')
    print('Review git status and source files for personal paths/secrets before publishing.')
    print('This operation does not initialize Git or create any remote repository.')


if __name__ == '__main__':
    main()
