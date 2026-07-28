import types
import unittest

import torch
from rsl_rl.algorithms import PPO
from rsl_rl.modules import ActorCritic

from utils.safe_ppo import install_safe_ppo_update


def test_safe_ppo_uses_shared_teacher_optimizer_and_per_action_noise_bounds():
    torch.manual_seed(5)
    actor_critic = ActorCritic(
        3,
        4,
        2,
        actor_hidden_dims=[16, 16],
        critic_hidden_dims=[16, 16],
        activation="tanh",
        init_noise_std=0.2,
    )
    algorithm = PPO(
        actor_critic,
        num_learning_epochs=2,
        num_mini_batches=2,
        gamma=0.99,
        lam=0.95,
        learning_rate=1e-3,
        desired_kl=1.0,
        schedule="fixed",
        device="cpu",
    )
    algorithm.init_storage(4, 8, [3], [4], [2])
    runner = types.SimpleNamespace(alg=algorithm)
    train_cfg = {
        "algorithm": {"desired_kl": 1.0},
        "runner": {
            "teacher_aux_coefficient": 0.1,
            "teacher_aux_decay_iterations": 10,
            "teacher_action_loss_weights": [1.0, 0.5],
            "min_action_noise_std": [0.01, 0.02],
            "max_action_noise_std": [0.05, 0.06],
        },
    }
    install_safe_ppo_update(
        runner,
        train_cfg,
        teacher_action_fn=lambda observation: torch.zeros(
            (observation.shape[0], 2), device=observation.device
        ),
    )
    algorithm.training_iteration = 0

    for _ in range(8):
        observations = torch.randn(4, 3)
        critic_observations = torch.randn(4, 4)
        algorithm.act(observations, critic_observations)
        algorithm.process_env_step(
            torch.randn(4), torch.zeros(4, dtype=torch.bool), {}
        )
    algorithm.compute_returns(torch.randn(4, 4))
    value_loss, surrogate_loss = algorithm.update()

    assert torch.isfinite(torch.tensor([value_loss, surrogate_loss])).all()
    assert torch.all(actor_critic.std >= torch.tensor([0.01, 0.02]))
    assert torch.all(actor_critic.std <= torch.tensor([0.05, 0.06]))
    metrics = algorithm.last_update_metrics
    assert metrics["teacher_coefficient"] == 0.1
    assert metrics["ppo_minibatch_updates"] > 0
    assert all(
        key in metrics
        for key in (
            "approx_kl",
            "clip_fraction",
            "grad_norm",
            "explained_variance",
            "mean_action_saturation",
        )
    )

    # Simulate resuming an already-decayed policy with a larger total training
    # target. The scheduler is never allowed to raise the applied LR again.
    algorithm.learning_rate = 5e-5
    algorithm.safe_learning_rate_ceiling = 5e-5
    algorithm.training_iteration = 1
    for parameter_group in algorithm.optimizer.param_groups:
        parameter_group["lr"] = 5e-5
    for _ in range(8):
        observations = torch.randn(4, 3)
        critic_observations = torch.randn(4, 4)
        algorithm.act(observations, critic_observations)
        algorithm.process_env_step(
            torch.randn(4), torch.zeros(4, dtype=torch.bool), {}
        )
    algorithm.compute_returns(torch.randn(4, 4))
    algorithm.update()
    assert algorithm.learning_rate <= 5e-5
    assert algorithm.last_update_metrics["learning_rate"] <= 5e-5


def load_tests(_loader, _tests, _pattern):
    suite = unittest.TestSuite()
    for name, value in sorted(globals().items()):
        if name.startswith("test_") and callable(value):
            suite.addTest(unittest.FunctionTestCase(value, description=name))
    return suite


if __name__ == "__main__":
    unittest.main()
