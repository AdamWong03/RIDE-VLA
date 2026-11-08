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
        # `distill_ramp` is the warmup coefficient (it used to be mislabelled
        # `distill_gate_rate`, which read as a per-sample gate rate and was never one);
        # `visual_mass_*` / `evidence_norm_*` only exist for the visual-attention locus,
        # where they are the only way to see the student stop using the images.
        #
        # `paired_flow_sd` reports its own set. `flow_gap` and `clean_is_better_frac` are
        # the two that decide whether the consistency term is doing anything: with a
        # stop-gradient target the perturbed branch's stationary point is
        # (u + w*v_clean)/(1+w), so the term only helps while the clean branch is the more
        # accurate one, and a `flow_gap` that collapses to the bf16 floor early makes the
        # "paired FM vs +SD" ablation unreadable unless it is logged alongside.
        for key in (
            "loss", "distill_loss", "action_loss_teacher", "output_consistency_loss",
            "distill_ramp", "visual_mass_student", "visual_mass_teacher", "visual_mass_ratio",
            "evidence_norm_student", "evidence_norm_teacher",
            "fm_clean", "fm_perturbed", "flow_gap", "clean_is_better_frac",
            "distill_weight", "distill_grad_ratio", "perturb_effective_rate",
            "perturb_language_rate",
            "generated_sample_share", "generated_demo_success_rate",
            "generated_requested_share", "generated_substitute_ms", "generated_parked",
            "generated_render_pairs",
            "goal_loss", "goal_consistency_loss", "grfd_ema_step",
            "fm_demo", "rollout_loss", "trust_frac", "teacher_label_gap", "clean_view_frac",
        ):
            if key in output_dict:
                metrics[key] = float(output_dict[key])
        return metrics
