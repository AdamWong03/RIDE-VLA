"""On-policy self-distillation for flow-matching VLAs (pi0.5 on openpi). Method: docs/OPSD.md.

Module layout, split by the environment each part runs in:

* numpy only (imported by the LIBERO actors, which run in LIBERO's own environment):
  ``store``, ``reference``, ``libero_env``, ``collect``, ``rescue_probe``, ``check_restore``
* openpi + torch (the policy server and the trainer):
  ``flow``, ``inputs``, ``data``, ``train``, ``serve``, ``prepare_demos``
"""

#: The image slot that carries the privileged reference frame. LIBERO has two cameras, so
#: openpi feeds pi0.5 a zero image here with its mask off. The student keeps it off; the
#: teacher turns it on. No new parameters, and the student's input is exactly the official one.
REFERENCE_SLOT = "right_wrist_0_rgb"
