# ECSD local integration checklist

- Source based on `IntentVLA` user snapshot and the publicly documented GR00T DiT interface; local source may differ.
- Training config snippets must be merged under existing `framework` keys.
- Verify required action tokens were added to tokenizer and action-query positions are contiguous.
- Verify VLM image tokens expand as expected and the additional Visual-Action Memory is consumed by DiT.
- Verify teacher and student flow trajectories share `time`, `noise`, `action`, `state` tensors.
- Verify student VLM, memory and action expert receive gradients; teacher receives none.
- Trainer must backpropagate total `loss` and update EMA only after successful optimizer update.
- No DeepSpeed ZeRO-3 EMA support in this prototype.
- Real GPU forward/backward and rollout evaluations are required before claims of model validity.

The full final `intent_vla.py` is included for users of the supplied snapshot; do not overwrite a different local version blindly. Historical integration patches remain available in the earlier ECSD delivery package.
