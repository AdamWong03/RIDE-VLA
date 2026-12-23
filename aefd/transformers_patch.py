"""Serve OpenPI's pinned Transformers replacements without copying files into site-packages."""

from __future__ import annotations

import importlib.abc
import importlib.util
import sys
from pathlib import Path

PATCH_ROOT = (
    Path(__file__).resolve().parents[1]
    / "third_party"
    / "openpi"
    / "src"
    / "openpi"
    / "models_pytorch"
    / "transformers_replace"
)
_FILES = {
    "transformers.models.gemma.configuration_gemma": "models/gemma/configuration_gemma.py",
    "transformers.models.gemma.modeling_gemma": "models/gemma/modeling_gemma.py",
    "transformers.models.paligemma.modeling_paligemma": "models/paligemma/modeling_paligemma.py",
    "transformers.models.siglip.modeling_siglip": "models/siglip/modeling_siglip.py",
    "transformers.models.siglip.check": "models/siglip/check.py",
}


class _PatchFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        relative = _FILES.get(fullname)
        if relative is None:
            return None
        source = PATCH_ROOT / relative
        if not source.is_file():
            raise RuntimeError(f"OpenPI Transformers replacement is missing: {source}")
        return importlib.util.spec_from_file_location(fullname, source)


def install() -> None:
    if not any(isinstance(finder, _PatchFinder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _PatchFinder())
