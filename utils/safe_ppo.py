"""Numerically guarded PPO update used by FLARE training.

The bundled rsl_rl version only evaluates desired_kl when its adaptive schedule
is enabled, and that schedule can increase the learning rate by orders of
magnitude.  This module retains a fixed/decaying learning-rate ceiling, stops an
update when the rollout policy has moved too far, and folds the short-lived
teacher loss into PPO's own optimizer so checkpointed optimizer state remains
coherent.
"""

import math
import types

import torch
from torch import nn


def _as_action_tensor(value, reference, name):
    tensor = torch.as_tensor(value, device=reference.device, dtype=reference.dtype)
    if tensor.ndim == 0:
        tensor = tensor.repeat(reference.numel())
    if tensor.shape != reference.shape:
        raise ValueError(f"{name} must have {reference.numel()} action entries")
    return tensor


def install_safe_ppo_update(runner, train_cfg, teacher_action_fn=None):
    """Replace ``runner.alg.update`` with a KL-guarded compatible update."""
    algorithm = runner.alg
    runner_cfg = train_cfg["runner"]
    initial_teacher_coefficient = float(
        runner_cfg.get("teacher_aux_coefficient", 0.0)
    )
    teacher_decay_iterations = max(
        int(runner_cfg.get("teacher_aux_decay_iterations", 1)), 1
    )
    teacher_weights = _as_action_tensor(
        runner_cfg.get("teacher_action_loss_weights", 1.0),
        algorithm.actor_critic.std.detach(),
        "teacher_action_loss_weights",
    )
    minimum_std = _as_action_tensor(
        runner_cfg.get("min_action_noise_std", 0.0),
        algorithm.actor_critic.std.detach(),
        "min_action_noise_std",
    )
    maximum_std = _as_action_tensor(
        runner_cfg.get("max_action_noise_std", float("inf")),
        algorithm.actor_critic.std.detach(),
        "max_action_noise_std",
    )
    desired_kl = float(train_cfg["algorithm"].get("desired_kl", 0.0) or 0.0)
    kl_stop_multiplier = float(
        runner_cfg.get("kl_stop_multiplier", 2.0)
    )
    kl_lr_decay = float(runner_cfg.get("kl_learning_rate_decay", 0.7))
    initial_learning_rate = float(
        train_cfg["algorithm"].get(
            "learning_rate", getattr(algorithm, "learning_rate", 1e-3)
        )
    )
    final_learning_rate = float(
        runner_cfg.get("learning_rate_final", initial_learning_rate)
    )
    if not 0.0 < final_learning_rate <= initial_learning_rate:
        raise ValueError(
            "runner.learning_rate_final must be positive and no greater than "
            "algorithm.learning_rate"
        )
    learning_rate_decay_iterations = max(
        int(
            runner_cfg.get(
                "learning_rate_decay_iterations",
                runner_cfg.get("max_iterations", 1),
            )
        ),
        1,
    )
    algorithm.safe_update_count = int(getattr(algorithm, "safe_update_count", 0))
    algorithm.safe_learning_rate_ceiling = float(
        getattr(algorithm, "safe_learning_rate_ceiling", initial_learning_rate)
    )
    algorithm.last_update_metrics = {}
    algorithm.teacher_action_fn = teacher_action_fn

    def safe_update(self):
        iteration = int(
            getattr(self, "training_iteration", self.safe_update_count)
        )
        learning_rate_progress = min(
            max(iteration / learning_rate_decay_iterations, 0.0), 1.0
        )
        scheduled_learning_rate = final_learning_rate + 0.5 * (
            initial_learning_rate - final_learning_rate
        ) * (1.0 + math.cos(math.pi * learning_rate_progress))
        # Extending max_iterations on resume must never rewind the cosine and
        # raise LR again. Both the previous applied LR and this ceiling are
        # checkpointed by ManagedOnPolicyRunner.
        self.safe_learning_rate_ceiling = min(
            float(self.safe_learning_rate_ceiling),
            float(getattr(self, "learning_rate", initial_learning_rate)),
            scheduled_learning_rate,
        )
        self.learning_rate = max(
            min(scheduled_learning_rate, self.safe_learning_rate_ceiling), 1e-6
        )
        for parameter_group in self.optimizer.param_groups:
            parameter_group["lr"] = self.learning_rate
        teacher_progress = min(iteration / teacher_decay_iterations, 1.0)
        teacher_coefficient = initial_teacher_coefficient * 0.5 * (
            1.0 + math.cos(math.pi * teacher_progress)
        )
        if self.teacher_action_fn is None:
            teacher_coefficient = 0.0

        storage = self.storage
        with torch.no_grad():
            returns = storage.returns.detach()
            values = storage.values.detach()
            return_variance = torch.var(returns)
            explained_variance = (
                1.0 - torch.var(returns - values) / (return_variance + 1e-8)
            ).item()

        if self.actor_critic.is_recurrent:
            generator = storage.reccurent_mini_batch_generator(
                self.num_mini_batches, self.num_learning_epochs
            )
        else:
            generator = storage.mini_batch_generator(
                self.num_mini_batches, self.num_learning_epochs
            )

        value_loss_sum = 0.0
        surrogate_loss_sum = 0.0
        teacher_loss_sum = 0.0
        kl_sum = 0.0
        clip_fraction_sum = 0.0
        entropy_sum = 0.0
        grad_norm_sum = 0.0
        mean_saturation_sum = 0.0
        updates = 0
        stopped_for_kl = False

        for batch in generator:
            (
                obs_batch,
                critic_obs_batch,
                actions_batch,
                target_values_batch,
                advantages_batch,
                returns_batch,
                old_actions_log_prob_batch,
                old_mu_batch,
                old_sigma_batch,
                hid_states_batch,
                masks_batch,
            ) = batch

            self.actor_critic.act(
                obs_batch, masks=masks_batch, hidden_states=hid_states_batch[0]
            )
            actions_log_prob_batch = self.actor_critic.get_actions_log_prob(
                actions_batch
            )
            value_batch = self.actor_critic.evaluate(
                critic_obs_batch,
                masks=masks_batch,
                hidden_states=hid_states_batch[1],
            )
            mu_batch = self.actor_critic.action_mean
            sigma_batch = self.actor_critic.action_std
            entropy_batch = self.actor_critic.entropy

            with torch.no_grad():
                approximate_kl = torch.sum(
                    torch.log(sigma_batch / old_sigma_batch + 1e-5)
                    + (
                        torch.square(old_sigma_batch)
                        + torch.square(old_mu_batch - mu_batch)
                    )
                    / (2.0 * torch.square(sigma_batch))
                    - 0.5,
                    dim=-1,
                ).mean()
            if (
                updates > 0
                and desired_kl > 0.0
                and approximate_kl.item() > desired_kl * kl_stop_multiplier
            ):
                stopped_for_kl = True
                self.learning_rate = max(
                    float(self.learning_rate) * kl_lr_decay, 1e-6
                )
                self.safe_learning_rate_ceiling = min(
                    float(getattr(self, "safe_learning_rate_ceiling", float("inf"))),
                    self.learning_rate,
                )
                for parameter_group in self.optimizer.param_groups:
                    parameter_group["lr"] = self.learning_rate
                break

            ratio = torch.exp(
                actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch)
            )
            surrogate = -torch.squeeze(advantages_batch) * ratio
            surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            if self.use_clipped_value_loss:
                value_clipped = target_values_batch + (
                    value_batch - target_values_batch
                ).clamp(-self.clip_param, self.clip_param)
                value_losses = torch.square(value_batch - returns_batch)
                value_losses_clipped = torch.square(value_clipped - returns_batch)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = torch.square(returns_batch - value_batch).mean()

            teacher_loss = torch.zeros((), device=obs_batch.device)
            if teacher_coefficient > 0.0:
                with torch.no_grad():
                    teacher_action = self.teacher_action_fn(obs_batch)
                weighted_error = torch.square(mu_batch - teacher_action) * teacher_weights
                teacher_loss = weighted_error.sum(dim=1).mean() / torch.clamp(
                    teacher_weights.sum(), min=1e-6
                )

            loss = (
                surrogate_loss
                + self.value_loss_coef * value_loss
                - self.entropy_coef * entropy_batch.mean()
                + teacher_coefficient * teacher_loss
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite PPO loss; refusing to corrupt policy")

            self.optimizer.zero_grad()
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(
                self.actor_critic.parameters(), self.max_grad_norm
            )
            if not torch.isfinite(torch.as_tensor(grad_norm)):
                self.optimizer.zero_grad()
                raise FloatingPointError(
                    "non-finite PPO gradient; refusing to corrupt policy"
                )
            self.optimizer.step()
            # The bundled ActorCritic directly parameterizes Normal.std. Keep
            # it valid between minibatches, not merely after the whole update.
            with torch.no_grad():
                self.actor_critic.std.clamp_(minimum_std, maximum_std)

            value_loss_sum += value_loss.item()
            surrogate_loss_sum += surrogate_loss.item()
            teacher_loss_sum += teacher_loss.item()
            kl_sum += approximate_kl.item()
            clip_fraction_sum += torch.mean(
                (torch.abs(ratio - 1.0) > self.clip_param).float()
            ).item()
            entropy_sum += entropy_batch.mean().item()
            grad_norm_sum += float(grad_norm)
            mean_saturation_sum += torch.mean((torch.abs(mu_batch) > 1.0).float()).item()
            updates += 1

        with torch.no_grad():
            self.actor_critic.std.clamp_(minimum_std, maximum_std)
        storage.clear()
        self.safe_update_count = iteration + 1
        denominator = max(updates, 1)
        self.last_update_metrics = {
            "approx_kl": kl_sum / denominator,
            "clip_fraction": clip_fraction_sum / denominator,
            "entropy": entropy_sum / denominator,
            "grad_norm": grad_norm_sum / denominator,
            "teacher_loss": teacher_loss_sum / denominator,
            "teacher_coefficient": teacher_coefficient,
            "explained_variance": explained_variance,
            "mean_action_saturation": mean_saturation_sum / denominator,
            "kl_early_stop": float(stopped_for_kl),
            "ppo_minibatch_updates": float(updates),
            "learning_rate": float(self.learning_rate),
        }
        return value_loss_sum / denominator, surrogate_loss_sum / denominator

    algorithm.update = types.MethodType(safe_update, algorithm)
    return algorithm
