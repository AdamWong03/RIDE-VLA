"""Devices the training-side tests run on.

The box this project is developed on has two cards, and the trainer's arithmetic is bf16 on the
GPU. A test that only ever runs on the CPU cannot see a tensor created on the wrong device, a
shadow copy left in float32 on the host, or a bf16 cast that silently upcasts. So the torch tests
take a ``device`` parameter and run on every device this machine has: the CPU is still there
because that is where a data-only checkout will run them.
"""

from __future__ import annotations

import torch

import aefd  # noqa: F401  (installs OpenPI Transformers replacements)

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])

