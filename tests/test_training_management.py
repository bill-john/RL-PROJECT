import os
import random
import tempfile
import unittest

import numpy as np
import torch

from utils.managed_runner import ManagedOnPolicyRunner
from utils.performance_curriculum import (
    PerformanceCurriculum,
    weighted_episode_metrics,
)
from waypoint_passing_train import (
    _apply_generalization_expansion,
    _apply_inertia_finetune,
    _apply_integrated_inertia_course,
)


GOOD_FRONTIER = {
    "frontier_tracking_position_rmse_m": 0.20,
    "frontier_settled_waypoints": 0.50,
    "frontier_termination_rate": 0.0,
}
BAD_FRONTIER = {
    "frontier_tracking_position_rmse_m": 1.10,
    "frontier_settled_waypoints": 0.0,
    "frontier_termination_rate": 0.20,
}


def _explicit_config():
    return {
        "enabled": True,
        "window_episodes": 10,
        "minimum_episodes": 10,
        "consecutive_passes": 2,
        "stages": [
            {
                "name": "nominal",
                "factors": {"command": 0.0, "domain": 0.0},
                "criteria": {
                    "rmse": {"max": 0.4},
                    "waypoints": {"min": 0.2},
                },
            },
            {
                "name": "command",
                "factors": {"command": 1.0, "domain": 0.0},
                "criteria": {
                    "rmse": {"max": 0.5},
                    "waypoints": {"min": 0.1},
                },
            },
        ],
    }


def _adaptive_config():
    return {
        "enabled": True,
        "mode": "performance",
        "stage_order": ["command"],
        "initial_factors": {"command": 0.0},
        "minimum_iterations_before_advance": 3,
        "episodes_per_evaluation": 10,
        "consecutive_passes": 2,
        "factor_step": 0.5,
        "grace_evaluations_after_change": 1,
        "advance_thresholds": {
            "max_tracking_rmse_m": 0.4,
            "min_settled_waypoints": 0.2,
            "max_termination_rate": 0.03,
        },
        "rollback_thresholds": {
            "max_tracking_rmse_m": 0.85,
            "min_settled_waypoints": 0.01,
            "max_termination_rate": 0.10,
            "consecutive_failures": 3,
            "factor_step": 0.5,
        },
    }


class PerformanceCurriculumTests(unittest.TestCase):
    def test_wide_generalization_is_appended_after_inertia(self):
        env_cfg = {
            "policy_schema_version": 4,
            "curriculum": {
                "stage_order": ["command", "inertia"],
                "initial_factors": {"command": 0.0, "inertia": 0.0},
                "factor_step": 0.5,
                "advance_thresholds": {
                    "max_tracking_rmse_m": 0.65,
                    "min_settled_waypoints": 3.0,
                    "max_termination_rate": 0.03,
                },
            },
            "domain_randomization": {"enabled": True},
        }
        train_cfg = {"runner": {"max_iterations": 1600}}

        _apply_generalization_expansion(env_cfg, train_cfg)
        curriculum = PerformanceCurriculum(env_cfg["curriculum"])

        self.assertEqual(curriculum.stages[-1].name, "generalization_1.00")
        self.assertEqual(
            env_cfg["domain_randomization"]["cable_length_range"], [0.20, 1.50]
        )
        self.assertEqual(
            env_cfg["domain_randomization"]["motor_kv_range"], [960.0, 2550.0]
        )
        self.assertEqual(train_cfg["runner"]["max_iterations"], 2400)

    def test_integrated_inertia_is_appended_after_mass_change(self):
        env_cfg = {
            "policy_schema_version": 4,
            "curriculum": {
                "stage_order": ["command", "mass_change"],
                "initial_factors": {"command": 0.0, "mass_change": 0.0},
                "factor_step": 0.5,
                "advance_thresholds": {
                    "max_tracking_rmse_m": 0.65,
                    "min_settled_waypoints": 3.0,
                    "max_termination_rate": 0.03,
                },
            },
            "domain_randomization": {"enabled": True},
        }
        train_cfg = {
            "runner": {
                "max_iterations": 1200,
                "checkpoint_score": {"target_rmse_m": 0.60},
            }
        }
        old_names = [
            stage.name
            for stage in PerformanceCurriculum(env_cfg["curriculum"]).stages
        ]

        _apply_integrated_inertia_course(env_cfg, train_cfg)
        curriculum = PerformanceCurriculum(env_cfg["curriculum"])

        self.assertEqual(
            [stage.name for stage in curriculum.stages[: len(old_names)]],
            old_names,
        )
        self.assertEqual(
            [stage.name for stage in curriculum.stages[len(old_names) :]],
            ["inertia_0.50", "inertia_1.00"],
        )
        self.assertEqual(
            env_cfg["domain_randomization"]["vehicle_inertia_scale_range"],
            [0.75, 1.30],
        )
        self.assertEqual(train_cfg["runner"]["max_iterations"], 1600)
        self.assertEqual(
            train_cfg["runner"]["checkpoint_score"]["target_rmse_m"], 0.65
        )

    def test_non_strict_resume_only_allows_an_unchanged_stage_prefix(self):
        original = PerformanceCurriculum(_adaptive_config())
        state = original.state_dict()

        appended_config = _adaptive_config()
        appended_config["stage_order"] = ["command", "inertia"]
        appended_config["initial_factors"]["inertia"] = 0.0
        appended = PerformanceCurriculum(appended_config)
        appended.load_state_dict(state, strict=False)

        changed_config = _adaptive_config()
        changed_config["stage_order"] = ["mass_change", "inertia"]
        changed_config["initial_factors"] = {
            "mass_change": 0.0,
            "inertia": 0.0,
        }
        with self.assertRaisesRegex(ValueError, "only permits stages appended"):
            PerformanceCurriculum(changed_config).load_state_dict(
                state, strict=False
            )

    def test_inertia_finetune_keeps_old_domains_full_and_uses_065_best_gate(self):
        env_cfg = {
            "policy_schema_version": 4,
            "curriculum": {},
            "domain_randomization": {"enabled": True},
        }
        train_cfg = {
            "algorithm": {"learning_rate": 2.0e-4},
            "runner": {"teacher_aux_coefficient": 0.2},
        }
        _apply_inertia_finetune(env_cfg, train_cfg)
        curriculum = PerformanceCurriculum(env_cfg["curriculum"])

        self.assertEqual(len(curriculum.stages), 6)
        self.assertEqual(
            [stage.factors["inertia"] for stage in curriculum.stages],
            [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        )
        self.assertTrue(
            all(
                min(
                    value
                    for name, value in stage.factors.items()
                    if name != "inertia"
                )
                == 1.0
                for stage in curriculum.stages
            )
        )
        self.assertEqual(
            env_cfg["domain_randomization"]["vehicle_inertia_scale_range"],
            [0.75, 1.30],
        )
        self.assertEqual(
            train_cfg["runner"]["training_management"][
                "best_checkpoint_max_score"
            ],
            0.65,
        )
        self.assertEqual(
            train_cfg["runner"]["checkpoint_score"]["target_rmse_m"], 0.65
        )

    def test_command_scaled_rmse_gate_tracks_task_extent(self):
        config = _adaptive_config()
        config["factor_step"] = 0.5
        config["advance_thresholds"]["max_tracking_rmse_m"] = 0.65
        config["advance_thresholds"]["min_settled_waypoints"] = 3.0
        config["command_rmse_threshold_schedule"] = {
            "intercept_m": 0.25,
            "slope_m": 0.40,
            "minimum_m": 0.25,
            "maximum_m": 0.65,
        }
        curriculum = PerformanceCurriculum(config)

        def maximum_rmse(stage):
            return next(
                criterion.threshold
                for criterion in stage.criteria
                if criterion.metric == "frontier_tracking_position_rmse_m"
            )

        self.assertAlmostEqual(maximum_rmse(curriculum.stages[0]), 0.25)
        self.assertAlmostEqual(maximum_rmse(curriculum.stages[1]), 0.45)
        self.assertAlmostEqual(maximum_rmse(curriculum.stages[2]), 0.65)
        waypoint_gate = next(
            criterion
            for criterion in curriculum.stages[2].criteria
            if criterion.metric == "frontier_settled_waypoints"
        )
        self.assertEqual(waypoint_gate.threshold, 3.0)

    def test_episode_batches_are_weighted_by_episode_count(self):
        metrics, count = weighted_episode_metrics(
            [
                {"episode_count": 9, "rmse": 0.2, "waypoints": 0.5},
                {"episode_count": 1, "rmse": 0.8, "waypoints": 0.0},
            ]
        )
        self.assertEqual(count, 10)
        self.assertAlmostEqual(metrics["rmse"], 0.26)
        self.assertAlmostEqual(metrics["waypoints"], 0.45)

    def test_weighted_window_trims_partial_old_batch(self):
        curriculum = PerformanceCurriculum(_explicit_config())
        curriculum.update({"rmse": 0.2, "waypoints": 0.5}, 9, iteration=1)
        curriculum.update({"rmse": 0.8, "waypoints": 0.0}, 1, iteration=2)
        self.assertAlmostEqual(curriculum.rolling_metrics()["rmse"], 0.26)
        curriculum.update({"rmse": 0.3, "waypoints": 0.4}, 5, iteration=3)
        # The oldest sample is retained with weight four: (4*.2 + 1*.8 + 5*.3)/10.
        self.assertAlmostEqual(curriculum.rolling_metrics()["rmse"], 0.31)

    def test_state_restore_preserves_pending_consecutive_pass(self):
        curriculum = PerformanceCurriculum(_explicit_config())
        first = curriculum.update(
            {"rmse": 0.2, "waypoints": 0.5}, 10, iteration=1
        )
        self.assertTrue(first.evaluated)
        self.assertEqual(first.pass_streak, 1)

        restored = PerformanceCurriculum(_explicit_config())
        restored.load_state_dict(curriculum.state_dict())
        second = restored.update(
            {"rmse": 0.2, "waypoints": 0.5}, 10, iteration=2
        )
        self.assertTrue(second.advanced)
        self.assertEqual(second.stage_name, "command")
        self.assertEqual(restored.factors["command"], 1.0)

    def test_explicit_gate_migration_resets_only_current_stage_evidence(self):
        curriculum = PerformanceCurriculum(_adaptive_config())
        curriculum.update(GOOD_FRONTIER, 10, iteration=1)
        curriculum.update(GOOD_FRONTIER, 0, iteration=2)
        curriculum.update(GOOD_FRONTIER, 0, iteration=3)
        total_episodes = curriculum.total_episode_count
        transitions = list(curriculum.transitions)
        stage_index = curriculum.stage_index

        curriculum.reset_current_stage_evidence(next_iteration=250)

        self.assertEqual(curriculum.stage_index, stage_index)
        self.assertEqual(curriculum.total_episode_count, total_episodes)
        self.assertEqual(curriculum.transitions, transitions)
        self.assertEqual(curriculum.stage_episode_count, 0.0)
        self.assertEqual(curriculum.window_episode_count, 0.0)
        self.assertEqual(curriculum.pass_streak, 0)
        self.assertEqual(curriculum.failure_streak, 0)
        self.assertEqual(curriculum.stage_started_iteration, 250)
        self.assertEqual(curriculum.last_iteration, 249)

    def test_project_schema_has_global_handoff_gate_grace_and_rollback(self):
        curriculum = PerformanceCurriculum(_adaptive_config())
        self.assertEqual([stage.name for stage in curriculum.stages], [
            "command_0.00",
            "command_0.50",
            "command_1.00",
        ])

        # Enough episodes exist at iteration one, but the one-time teacher
        # handoff gate prevents an early difficulty change.
        early = curriculum.update(GOOD_FRONTIER, 10, iteration=1)
        self.assertFalse(early.evaluated)
        curriculum.update(GOOD_FRONTIER, 0, iteration=2)
        first_pass = curriculum.update(GOOD_FRONTIER, 0, iteration=3)
        self.assertTrue(first_pass.evaluated)
        self.assertEqual(first_pass.pass_streak, 1)
        advanced = curriculum.update(GOOD_FRONTIER, 10, iteration=4)
        self.assertTrue(advanced.advanced)
        self.assertEqual(curriculum.factors["command"], 0.5)

        # The first complete evaluation after a factor change is grace-only.
        grace = curriculum.update(GOOD_FRONTIER, 10, iteration=5)
        self.assertTrue(grace.evaluated)
        self.assertFalse(grace.passed)
        self.assertEqual(grace.pass_streak, 0)

        # Three independent severe evaluations trigger exactly one factor step
        # of rollback.  No wall-clock/iteration schedule is involved.
        curriculum.update(BAD_FRONTIER, 10, iteration=6)
        curriculum.update(BAD_FRONTIER, 10, iteration=7)
        rollback = curriculum.update(BAD_FRONTIER, 10, iteration=8)
        self.assertTrue(rollback.rolled_back)
        self.assertEqual(curriculum.stage_index, 0)
        self.assertEqual(curriculum.factors["command"], 0.0)

    def test_final_stage_can_be_certified(self):
        curriculum = PerformanceCurriculum(_adaptive_config())
        # Restore directly at the final stage to isolate certification behavior.
        state = curriculum.state_dict()
        state["stage_index"] = len(curriculum.stages) - 1
        state["stage_started_iteration"] = 1
        curriculum.load_state_dict(state)
        first = curriculum.update(GOOD_FRONTIER, 10, iteration=1)
        self.assertEqual(first.pass_streak, 0)  # grace evaluation
        second = curriculum.update(GOOD_FRONTIER, 10, iteration=2)
        self.assertEqual(second.pass_streak, 1)
        final = curriculum.update(GOOD_FRONTIER, 10, iteration=3)
        self.assertTrue(final.newly_completed)
        self.assertTrue(final.completed)
        self.assertTrue(curriculum.completed)


class _FakeActorCritic(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(1, 1)
        self.std = torch.nn.Parameter(torch.tensor([0.1]))


class _FakeAlgorithm:
    def __init__(self):
        self.actor_critic = _FakeActorCritic()
        self.optimizer = torch.optim.SGD(self.actor_critic.parameters(), lr=0.01)
        self.learning_rate = 0.01
        self.last_update_metrics = {"approx_kl": 0.001}
        self.training_iteration = -1

    def act(self, obs, _critic_obs):
        return torch.zeros((obs.shape[0], 1))

    def process_env_step(self, _rewards, _dones, _infos):
        return None

    def compute_returns(self, _critic_obs):
        return None

    def update(self):
        return 0.25, -0.01


class _FakeEnv:
    def __init__(self):
        self.num_envs = 2
        self.total_control_steps = 123
        self.obs = torch.zeros((2, 1))

    def get_observations(self):
        return self.obs

    def get_privileged_observations(self):
        return None

    def step(self, _actions):
        self.total_control_steps += 1
        rmse = float(getattr(self, "rmse", 0.2))
        infos = {
            "episode": {
                "episode_count": 2,
                "tracking_position_rmse_m": rmse,
                "rmse": rmse,
                "waypoints": 0.5,
            }
        }
        return self.obs, None, torch.ones(2), torch.ones(2), infos


class _Writer:
    def add_scalar(self, *_args, **_kwargs):
        return None

    def flush(self):
        return None


def _bare_runner(log_dir, curriculum=None):
    runner = ManagedOnPolicyRunner.__new__(ManagedOnPolicyRunner)
    runner.alg = _FakeAlgorithm()
    runner.env = _FakeEnv()
    runner.device = "cpu"
    runner.log_dir = log_dir
    runner.writer = _Writer()
    runner.num_steps_per_env = 1
    runner.save_interval = 1
    runner.current_learning_iteration = 5
    runner.tot_timesteps = 20
    runner.tot_time = 1.5
    runner.performance_curriculum = curriculum
    runner.best_metric = "rmse"
    runner.best_mode = "min"
    runner.best_min_delta = 0.0
    runner.best_scores = {}
    runner.global_best_stage = -1
    runner.global_best_score = None
    runner.checkpoint_score_cfg = {}
    runner.acceptance_streak = 0
    runner.accepted_iteration = None
    runner.save_initial_checkpoint = True
    runner._last_curriculum_decision = None
    runner._management_log_path = os.path.join(log_dir, "training_management.jsonl")
    runner._session_time = 0.0
    runner._session_iterations = 0
    runner._learning_target_iteration = 5
    return runner


class ManagedRunnerTests(unittest.TestCase):
    def test_best_checkpoint_respects_configured_maximum_score(self):
        config = {
            "enabled": True,
            "window_episodes": 2,
            "minimum_episodes": 2,
            "consecutive_passes": 1,
            "stages": [
                {
                    "name": "inertia",
                    "factors": {"inertia": 1.0},
                    "criteria": {"rmse": {"max": 0.8}},
                }
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            runner = _bare_runner(directory, PerformanceCurriculum(config))
            runner.best_max_score = 0.65
            runner.env.rmse = 0.70
            runner.learn(1)
            self.assertFalse(os.path.exists(os.path.join(directory, "model_best.pt")))

    def test_checkpoint_restores_iteration_rng_env_steps_and_curriculum(self):
        with tempfile.TemporaryDirectory() as directory:
            curriculum = PerformanceCurriculum(_explicit_config())
            curriculum.update({"rmse": 0.2, "waypoints": 0.5}, 10, iteration=1)
            runner = _bare_runner(directory, curriculum)
            runner.current_learning_iteration = 7
            runner.env.total_control_steps = 456

            random.seed(17)
            np.random.seed(18)
            torch.manual_seed(19)
            path = os.path.join(directory, "resume.pt")
            runner.save(path, infos={"note": "kept"})
            inference_load = torch.load(
                path, map_location="cpu", weights_only=True
            )
            self.assertIn("model_state_dict", inference_load)
            expected = (random.random(), np.random.rand(), torch.rand(1))

            random.seed(1)
            np.random.seed(1)
            torch.manual_seed(1)
            runner.current_learning_iteration = 0
            runner.env.total_control_steps = 0
            runner.performance_curriculum = PerformanceCurriculum(_explicit_config())
            infos = runner.load(path)

            self.assertEqual(infos["note"], "kept")
            self.assertEqual(runner.current_learning_iteration, 7)
            self.assertEqual(runner.env.total_control_steps, 456)
            self.assertEqual(runner.performance_curriculum.pass_streak, 1)
            self.assertAlmostEqual(random.random(), expected[0])
            self.assertAlmostEqual(np.random.rand(), expected[1])
            self.assertTrue(torch.equal(torch.rand(1), expected[2]))

    def test_learning_checkpoint_names_and_iters_are_completed_updates(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = _bare_runner(directory)
            runner.learn(2)

            self.assertEqual(runner.current_learning_iteration, 7)
            self.assertEqual(runner.alg.training_iteration, 6)
            for iteration in (6, 7):
                path = os.path.join(directory, f"model_{iteration}.pt")
                self.assertTrue(os.path.exists(path))
                checkpoint = torch.load(path, map_location="cpu", weights_only=False)
                self.assertEqual(checkpoint["iter"], iteration)
                self.assertIn("managed_runner_state", checkpoint)

    def test_best_checkpoint_is_the_policy_that_generated_gate_metrics(self):
        config = {
            "enabled": True,
            "window_episodes": 2,
            "minimum_episodes": 2,
            "consecutive_passes": 1,
            "stages": [
                {
                    "name": "certify",
                    "factors": {"command": 1.0},
                    "criteria": {"rmse": {"max": 0.4}},
                }
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            runner = _bare_runner(directory, PerformanceCurriculum(config))
            before = runner.alg.actor_critic.linear.weight.detach().clone()

            def mutating_update():
                with torch.no_grad():
                    runner.alg.actor_critic.linear.weight.add_(1.0)
                return 0.25, -0.01

            runner.alg.update = mutating_update
            runner.learn(1)
            best = torch.load(
                os.path.join(directory, "model_best.pt"),
                map_location="cpu",
                weights_only=False,
            )
            self.assertTrue(
                torch.equal(best["model_state_dict"]["linear.weight"], before)
            )
            self.assertFalse(
                torch.equal(runner.alg.actor_critic.linear.weight, before)
            )


if __name__ == "__main__":
    unittest.main()
