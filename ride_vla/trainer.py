"""StarVLA trainer with RIDE-VLA loss/EMA integration.

The upstream trainer backpropagates ``output_dict["action_loss"]``. IntentVLA
returns the differentiable total in ``output_dict["loss"]`` (the ``action_loss``
entry is the detached student term used for logging), and EMA must run once per
successful optimizer step — after ``optimizer.step()`` and after the
gradient-accumulation guard, never per microbatch.
"""

import torch

from starVLA.training.train_starvla import VLATrainer


class RideVLATrainer(VLATrainer):
    def _train_step(self, batch_vla, batch_vlm=None):
        with self.accelerator.accumulate(self.model):
            self.optimizer.zero_grad()

            with torch.autocast("cuda", dtype=torch.bfloat16):
                output_dict = self.model.forward(batch_vla)
                total_loss = output_dict.get("loss", output_dict["action_loss"])

            self.accelerator.backward(total_loss)

            if self.config.trainer.gradient_clipping is not None:
                self.accelerator.clip_grad_norm_(self.model.parameters(), self.config.trainer.gradient_clipping)

            self.optimizer.step()
            if self.accelerator.sync_gradients:
                self.lr_scheduler.step()
                model = self.accelerator.unwrap_model(self.model)
                if hasattr(model, "update_ema"):
                    model.update_ema()

        metrics = {"action_dit_loss": float(output_dict["action_loss"])}
        for key in ("loss", "distill_loss", "action_loss_teacher", "output_consistency_loss", "distill_gate_rate", "goal_loss", "goal_consistency_loss", "grfd_ema_step"):
            if key in output_dict:
                metrics[key] = float(output_dict[key])
        return metrics
