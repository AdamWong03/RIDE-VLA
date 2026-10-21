"""Static preflight for the RIDE-VLA trainer integration.

Checks that the differentiable total loss is backpropagated and that EMA is
called exactly once per optimizer step, guarded by the accumulation boundary.
This is not a substitute for a real forward/backward smoke test.
"""
import pathlib
import sys

DEFAULT = pathlib.Path(__file__).resolve().parents[2] / "ride_vla/trainer.py"
path = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else DEFAULT)
text = path.read_text(encoding="utf-8")
lines = text.splitlines()

problems = []
if "accelerator.backward(total_loss)" not in text:
    problems.append('must call accelerator.backward(total_loss); "action_loss" is the detached logging term')
if "output_dict.get(\"loss\"" not in text:
    problems.append("must use output_dict['loss'] (differentiable total), not the detached action_loss")

sync_at = next((i for i, line in enumerate(lines) if "sync_gradients" in line), None)
ema_at = next((i for i, line in enumerate(lines) if "update_ema()" in line), None)
if sync_at is None or ema_at is None:
    problems.append("must call model.update_ema() under accelerator.sync_gradients")
elif ema_at < sync_at:
    problems.append("update_ema() must run after the sync_gradients check (once per optimizer step)")

print(f"Trainer: {path}")
print(f"sync_gradients line: {sync_at + 1 if sync_at is not None else None}")
print(f"update_ema line: {ema_at + 1 if ema_at is not None else None}")

if problems:
    for problem in problems:
        print(f"NOT READY: {problem}")
    sys.exit(1)

print("PRELIMINARY PASS: inspect the actual control flow and run a real training smoke test.")
