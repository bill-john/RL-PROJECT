"""A resumable rsl_rl runner with performance-gated curriculum support.

The rsl_rl revision used by this project writes a checkpoint after an update
while storing the *pre-update* iteration in that checkpoint.  It also averages
already-averaged vector-environment episode summaries without accounting for
how many environments ended.  ``ManagedOnPolicyRunner`` keeps the familiar
rsl_rl interface while fixing those two semantics and persisting all training
management state needed for a reproducible statistical continuation at a clean
episode boundary. Genesis physics state itself is intentionally restarted by
the training entry point rather than serialized.
"""

from __future__ import annotations

from collections import deque
import json
import math
import os
import random
import re
import statistics
import time
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

try:
    import numpy as np
except ImportError:  # pragma: no cover - numpy is present in the training env
    np = None

import torch
from torch.utils.tensorboard import SummaryWriter

from rsl_rl.runners import OnPolicyRunner

from utils.performance_curriculum import (
    CurriculumDecision,
    PerformanceCurriculum,
    weighted_episode_metrics,
)


MANAGED_STATE_KEY = "managed_runner"
MANAGED_STATE_VERSION = 1


def capture_rng_state() -> Dict[str, Any]:
    """Capture Python, NumPy, torch CPU, and every initialized CUDA RNG."""

    state: Dict[str, Any] = {
        "python": random.getstate(),
        "torch_cpu": torch.get_rng_state(),
    }
    if np is not None:
        numpy_state = np.random.get_state()
        # Lists/primitives keep the complete checkpoint compatible with
        # torch.load(weights_only=True), which the evaluator and ROS node use.
        # Storing NumPy's ndarray directly would make an otherwise safe actor
        # checkpoint impossible to load for inference.
        state["numpy"] = {
            "bit_generator": numpy_state[0],
            "keys": numpy_state[1].tolist(),
            "position": int(numpy_state[2]),
            "has_gauss": int(numpy_state[3]),
            "cached_gaussian": float(numpy_state[4]),
        }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: Mapping[str, Any]) -> None:
    """Restore RNG state captured by :func:`capture_rng_state`."""

    if "python" in state:
        random.setstate(state["python"])
    if np is not None and "numpy" in state:
        numpy_state = state["numpy"]
        if isinstance(numpy_state, Mapping):
            numpy_state = (
                numpy_state["bit_generator"],
                np.asarray(numpy_state["keys"], dtype=np.uint32),
                int(numpy_state["position"]),
                int(numpy_state["has_gauss"]),
                float(numpy_state["cached_gaussian"]),
            )
        np.random.set_state(numpy_state)
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"].cpu())
    if torch.cuda.is_available() and "torch_cuda" in state:
        cuda_states = [item.cpu() for item in state["torch_cuda"]]
        # A checkpoint can be moved to a machine with fewer GPUs.  Restore the
        # matching devices rather than rejecting an otherwise usable resume.
        for device_index, cuda_state in enumerate(cuda_states[: torch.cuda.device_count()]):
            torch.cuda.set_rng_state(cuda_state, device=device_index)


def _torch_load(path: str, map_location: Any) -> Mapping[str, Any]:
    """Load trusted local training state across torch 2.4/2.6 defaults."""

    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # torch versions before weights_only was accepted
        return torch.load(path, map_location=map_location)


def _scalar(value: Any) -> Optional[float]:
    if hasattr(value, "item"):
        try:
            value = value.item()
        except (TypeError, ValueError, RuntimeError):
            return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _snapshot_episode_info(info: Mapping[str, Any], episode_count: int) -> Dict[str, Any]:
    """Detach one episode summary from the mutable env ``extras`` dictionary."""

    snapshot: Dict[str, Any] = {}
    for name, value in info.items():
        scalar = _scalar(value)
        if scalar is not None:
            snapshot[str(name)] = scalar
    snapshot.setdefault("episode_count", float(max(episode_count, 1)))
    return snapshot


def _slug(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", value).strip("_")
    return cleaned or "stage"


class ManagedOnPolicyRunner(OnPolicyRunner):
    """Drop-in legacy ``OnPolicyRunner`` with durable training management.

    Parameters are identical to rsl_rl's runner, with one optional argument:
    ``performance_curriculum`` may be a controller instance, a configuration
    mapping, or ``None``.  When omitted, ``train_cfg['performance_curriculum']``
    and then ``train_cfg['runner']['performance_curriculum']`` are consulted.
    """

    def __init__(
        self,
        env: Any,
        train_cfg: Mapping[str, Any],
        log_dir: Optional[str] = None,
        device: str = "cpu",
        performance_curriculum: Optional[Any] = None,
    ) -> None:
        super().__init__(env, train_cfg, log_dir, device)

        if performance_curriculum is None:
            performance_curriculum = train_cfg.get("performance_curriculum")
        if performance_curriculum is None:
            performance_curriculum = self.cfg.get("performance_curriculum")
        if isinstance(performance_curriculum, Mapping):
            performance_curriculum = PerformanceCurriculum(performance_curriculum)
        if performance_curriculum is not None and not isinstance(
            performance_curriculum, PerformanceCurriculum
        ):
            raise TypeError(
                "performance_curriculum must be a mapping, "
                "PerformanceCurriculum, or None"
            )
        self.performance_curriculum = performance_curriculum

        management_cfg = dict(train_cfg.get("training_management", {}))
        management_cfg.update(self.cfg.get("training_management", {}))
        curriculum_cfg = (
            dict(performance_curriculum.config)
            if performance_curriculum is not None
            else {}
        )
        self.best_metric = str(
            management_cfg.get(
                "best_checkpoint_metric",
                curriculum_cfg.get(
                    "best_checkpoint_metric",
                    "frontier_tracking_position_rmse_m",
                ),
            )
        )
        default_mode = "min" if "error" in self.best_metric or "rmse" in self.best_metric else "max"
        self.best_mode = str(
            management_cfg.get(
                "best_checkpoint_mode",
                curriculum_cfg.get("best_checkpoint_mode", default_mode),
            )
        ).lower()
        if self.best_mode not in ("min", "max"):
            raise ValueError("best_checkpoint_mode must be 'min' or 'max'")
        self.best_min_delta = float(management_cfg.get("best_checkpoint_min_delta", 0.0))
        best_max_score = management_cfg.get("best_checkpoint_max_score")
        self.best_max_score = (
            None if best_max_score is None else float(best_max_score)
        )
        self.checkpoint_score_cfg = dict(self.cfg.get("checkpoint_score", {}))
        self.acceptance_streak = 0
        self.accepted_iteration: Optional[int] = None
        self.save_initial_checkpoint = bool(
            management_cfg.get("save_initial_checkpoint", True)
        )
        self.best_scores: Dict[int, float] = {}
        self.global_best_stage = -1
        self.global_best_score: Optional[float] = None
        self._last_curriculum_decision: Optional[CurriculumDecision] = None
        self._management_log_path = (
            os.path.join(log_dir, "training_management.jsonl") if log_dir else None
        )
        self._session_time = 0.0
        self._session_iterations = 0
        self._learning_target_iteration = self.current_learning_iteration
        self._apply_curriculum_to_env()

    # ------------------------------------------------------------------
    # Curriculum/environment contract
    # ------------------------------------------------------------------
    def _apply_curriculum_to_env(self) -> None:
        controller = self.performance_curriculum
        if controller is None:
            return
        factors = controller.factors
        state = {
            "stage_index": controller.stage_index,
            "stage_name": controller.current_stage.name,
            "factors": factors,
        }

        setter = getattr(self.env, "set_performance_curriculum", None)
        if callable(setter):
            setter(state)
        else:
            # This attribute is the minimal integration contract.  The current
            # HoverEnv can read it in _curriculum_factor(schedule), while other
            # environments may opt into the setter above.
            self.env.performance_curriculum_state = state
            factor_setter = getattr(self.env, "set_curriculum_factors", None)
            if callable(factor_setter):
                factor_setter(factors)
        # Always expose the attributes for diagnostics and simple mock envs.
        self.env.performance_curriculum_factors = dict(factors)
        self.env.performance_curriculum_stage_index = controller.stage_index
        self.env.performance_curriculum_stage_name = controller.current_stage.name

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------
    def _managed_state(self) -> Dict[str, Any]:
        environment_state = None
        get_environment_state = getattr(self.env, "get_training_state", None)
        if callable(get_environment_state):
            environment_state = get_environment_state()
        algorithm_state = {}
        for name in (
            "learning_rate",
            "safe_learning_rate_ceiling",
            "safe_update_count",
            "training_iteration",
        ):
            value = getattr(self.alg, name, None)
            scalar = _scalar(value)
            if scalar is not None:
                algorithm_state[name] = scalar
        return {
            "version": MANAGED_STATE_VERSION,
            "rng": capture_rng_state(),
            "env_total_control_steps": int(
                getattr(self.env, "total_control_steps", 0)
            ),
            "environment_state": environment_state,
            "algorithm_state": algorithm_state,
            "curriculum": (
                self.performance_curriculum.state_dict()
                if self.performance_curriculum is not None
                else None
            ),
            "best_scores": dict(self.best_scores),
            "global_best_stage": self.global_best_stage,
            "global_best_score": self.global_best_score,
            "acceptance_streak": self.acceptance_streak,
            "accepted_iteration": self.accepted_iteration,
            "tot_timesteps": self.tot_timesteps,
            "tot_time": self.tot_time,
        }

    def save(self, path: str, infos: Optional[Any] = None) -> None:
        """Atomically save a checkpoint whose ``iter`` means completed updates."""

        if infos is None:
            checkpoint_infos: Dict[str, Any] = {}
        elif isinstance(infos, Mapping):
            checkpoint_infos = dict(infos)
        else:
            checkpoint_infos = {"user_infos": infos}
        managed_state = self._managed_state()
        checkpoint_infos[MANAGED_STATE_KEY] = managed_state
        payload = {
            "model_state_dict": self.alg.actor_critic.state_dict(),
            "optimizer_state_dict": self.alg.optimizer.state_dict(),
            "iter": int(self.current_learning_iteration),
            "infos": checkpoint_infos,
            # A top-level copy makes the resume contract discoverable without
            # knowing the legacy rsl_rl ``infos`` convention.
            "managed_runner_state": managed_state,
        }
        directory = os.path.dirname(os.path.abspath(path))
        os.makedirs(directory, exist_ok=True)
        temporary_path = f"{path}.tmp-{os.getpid()}"
        torch.save(payload, temporary_path)
        os.replace(temporary_path, path)

    def load(
        self,
        path: str,
        load_optimizer: bool = True,
        *,
        restore_rng: bool = True,
        restore_env_steps: bool = True,
        strict_curriculum: bool = True,
        require_managed: bool = False,
    ) -> Any:
        """Load model, optimizer, curriculum, counters, environment and RNG state."""

        loaded = _torch_load(path, self.device)
        self.alg.actor_critic.load_state_dict(loaded["model_state_dict"])
        if load_optimizer and "optimizer_state_dict" in loaded:
            self.alg.optimizer.load_state_dict(loaded["optimizer_state_dict"])
        self.current_learning_iteration = int(loaded.get("iter", 0))

        infos = loaded.get("infos")
        managed_state = loaded.get("managed_runner_state")
        if managed_state is None and isinstance(infos, Mapping):
            managed_state = infos.get(MANAGED_STATE_KEY)
        if require_managed and not isinstance(managed_state, Mapping):
            raise ValueError(
                "checkpoint predates managed training state and cannot safely "
                "resume optimizer/curriculum progress; start a new schema-v3 run"
            )
        if isinstance(managed_state, Mapping):
            version = int(managed_state.get("version", 0))
            if version != MANAGED_STATE_VERSION:
                raise ValueError(
                    f"unsupported managed runner state version {version}; "
                    f"expected {MANAGED_STATE_VERSION}"
                )
            curriculum_state = managed_state.get("curriculum")
            if curriculum_state is not None:
                if self.performance_curriculum is None:
                    raise ValueError(
                        "checkpoint contains curriculum state but the runner has no "
                        "performance curriculum configuration"
                    )
                self.performance_curriculum.load_state_dict(
                    curriculum_state, strict=strict_curriculum
                )
            self.best_scores = {
                int(stage): float(score)
                for stage, score in managed_state.get("best_scores", {}).items()
            }
            self.global_best_stage = int(managed_state.get("global_best_stage", -1))
            score = managed_state.get("global_best_score")
            self.global_best_score = None if score is None else float(score)
            self.acceptance_streak = int(
                managed_state.get("acceptance_streak", 0)
            )
            self.accepted_iteration = managed_state.get("accepted_iteration")
            self.tot_timesteps = int(managed_state.get("tot_timesteps", 0))
            self.tot_time = float(managed_state.get("tot_time", 0.0))

            for name, value in managed_state.get("algorithm_state", {}).items():
                if name in ("safe_update_count", "training_iteration"):
                    value = int(value)
                else:
                    value = float(value)
                setattr(self.alg, name, value)
            if "learning_rate" in managed_state.get("algorithm_state", {}):
                for parameter_group in self.alg.optimizer.param_groups:
                    parameter_group["lr"] = float(self.alg.learning_rate)

            if restore_env_steps and hasattr(self.env, "total_control_steps"):
                self.env.total_control_steps = int(
                    managed_state.get("env_total_control_steps", 0)
                )
            environment_state = managed_state.get("environment_state")
            set_environment_state = getattr(self.env, "set_training_state", None)
            if environment_state is not None and callable(set_environment_state):
                set_environment_state(environment_state)
            self._apply_curriculum_to_env()
            # Restore RNG last: model/environment state loading is allowed to
            # allocate or sample internally without shifting the continuation.
            if restore_rng and isinstance(managed_state.get("rng"), Mapping):
                restore_rng_state(managed_state["rng"])
        return infos

    def load_for_finetune(self, path: str, load_optimizer: bool = True) -> Any:
        """Load compatible policy progress but start fresh curriculum evidence."""

        loaded = _torch_load(path, self.device)
        self.alg.actor_critic.load_state_dict(loaded["model_state_dict"])
        configured_learning_rate = float(self.alg.learning_rate)
        if load_optimizer and "optimizer_state_dict" in loaded:
            self.alg.optimizer.load_state_dict(loaded["optimizer_state_dict"])
        self.current_learning_iteration = int(loaded.get("iter", 0))
        managed_state = loaded.get("managed_runner_state")
        if not isinstance(managed_state, Mapping):
            raise ValueError("inertia fine-tuning requires a managed checkpoint")
        if int(managed_state.get("version", 0)) != MANAGED_STATE_VERSION:
            raise ValueError("unsupported managed checkpoint version")
        algorithm_state = managed_state.get("algorithm_state", {})
        for name in ("safe_update_count", "training_iteration"):
            if name in algorithm_state:
                setattr(self.alg, name, int(algorithm_state[name]))
        self.alg.learning_rate = configured_learning_rate
        for parameter_group in self.alg.optimizer.param_groups:
            parameter_group["lr"] = configured_learning_rate
        self.best_scores = {}
        self.global_best_stage = -1
        self.global_best_score = None
        self.acceptance_streak = 0
        self.accepted_iteration = None
        self.tot_timesteps = 0
        self.tot_time = 0.0
        self._last_curriculum_decision = None
        self._apply_curriculum_to_env()
        return loaded.get("infos")

    # ------------------------------------------------------------------
    # Metrics, best/stage checkpoints, and logs
    # ------------------------------------------------------------------
    def _score_is_better(self, score: float, previous: Optional[float]) -> bool:
        if previous is None:
            return True
        if self.best_mode == "min":
            return score < previous - self.best_min_delta
        return score > previous + self.best_min_delta

    def _record_management_event(self, record: Mapping[str, Any]) -> None:
        if self._management_log_path is None:
            return
        with open(self._management_log_path, "a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")

    def _update_acceptance(
        self, decision: CurriculumDecision, iteration: int
    ) -> bool:
        """Apply the optional full-domain deployment checkpoint contract."""

        if not self.checkpoint_score_cfg or not decision.evaluated:
            return False
        evaluated_factors = self.performance_curriculum.stages[
            decision.evaluated_stage_index
        ].factors
        minimum_factor = float(
            self.checkpoint_score_cfg.get("min_curriculum_factor", 1.0)
        )
        full_enough = bool(evaluated_factors) and min(
            evaluated_factors.values()
        ) >= minimum_factor
        rmse = decision.metrics.get("frontier_tracking_position_rmse_m")
        waypoints = decision.metrics.get("frontier_settled_waypoints")
        termination = decision.metrics.get("frontier_termination_rate")
        yaw_error = decision.metrics.get("frontier_mean_yaw_error_deg")
        yaw_target = self.checkpoint_score_cfg.get("target_yaw_error_deg")
        accepted = (
            full_enough
            and rmse is not None
            and waypoints is not None
            and termination is not None
            and rmse
            <= float(self.checkpoint_score_cfg.get("target_rmse_m", float("inf")))
            and waypoints
            >= float(
                self.checkpoint_score_cfg.get(
                    "target_settled_waypoints", float("-inf")
                )
            )
            and termination
            <= float(
                self.checkpoint_score_cfg.get(
                    "max_termination_rate", float("inf")
                )
            )
            and (
                yaw_target is None
                or (
                    yaw_error is not None
                    and yaw_error <= float(yaw_target)
                )
            )
        )
        self.acceptance_streak = self.acceptance_streak + 1 if accepted else 0
        required = max(
            int(self.checkpoint_score_cfg.get("consecutive_accepts", 1)), 1
        )
        newly_accepted = (
            accepted
            and self.acceptance_streak >= required
            and self.accepted_iteration is None
        )
        if newly_accepted:
            self.accepted_iteration = iteration
        return newly_accepted

    def _manage_curriculum_and_checkpoints(
        self,
        iteration: int,
        episode_infos: Iterable[Mapping[str, Any]],
    ) -> Tuple[Dict[str, float], float, Optional[CurriculumDecision]]:
        episode_infos = list(episode_infos)
        metrics, episode_count = weighted_episode_metrics(episode_infos)
        has_frontier_counts = any(
            "frontier_episode_count" in info for info in episode_infos
        )
        if has_frontier_counts:
            frontier_metrics, frontier_episode_count = weighted_episode_metrics(
                episode_infos, count_key="frontier_episode_count"
            )
        else:
            frontier_metrics, frontier_episode_count = {}, 0.0
        # Only frontier_* diagnostics use the frontier denominator.  Replay
        # profiles remain visible in TensorBoard but cannot make a difficult
        # curriculum frontier look artificially easy.
        metrics.update(
            {
                name: value
                for name, value in frontier_metrics.items()
                if name.startswith("frontier_")
            }
        )
        if not has_frontier_counts:
            for generic_name in (
                "tracking_position_rmse_m",
                "settled_waypoints",
                "termination_rate",
            ):
                if generic_name in metrics:
                    metrics["frontier_" + generic_name] = metrics[generic_name]
            frontier_episode_count = episode_count
        metrics["frontier_episode_count"] = frontier_episode_count
        gate_episode_count = (
            frontier_episode_count if has_frontier_counts else episode_count
        )
        decision = None
        if self.performance_curriculum is not None:
            decision = self.performance_curriculum.update(
                metrics, gate_episode_count, iteration=iteration
            )
            self._last_curriculum_decision = decision

            score = decision.metrics.get(self.best_metric)
            ready_for_best = (
                score is not None
                and decision.evaluated
                and decision.passed
                and (
                    getattr(self, "best_max_score", None) is None
                    or float(score) < self.best_max_score
                )
            )
            if ready_for_best and self._score_is_better(
                float(score), self.best_scores.get(decision.evaluated_stage_index)
            ):
                score = float(score)
                self.best_scores[decision.evaluated_stage_index] = score
                promote_global = (
                    decision.evaluated_stage_index > self.global_best_stage
                    or (
                        decision.evaluated_stage_index == self.global_best_stage
                        and self._score_is_better(score, self.global_best_score)
                    )
                )
                if promote_global:
                    self.global_best_stage = decision.evaluated_stage_index
                    self.global_best_score = score
                if self.log_dir is not None:
                    self.save(
                        os.path.join(
                            self.log_dir,
                            f"model_best_stage_{decision.evaluated_stage_index:02d}.pt",
                        )
                    )
                    if promote_global:
                        self.save(os.path.join(self.log_dir, "model_best.pt"))

            if decision.advanced or decision.rolled_back:
                self._apply_curriculum_to_env()
                if self.log_dir is not None:
                    transition_kind = (
                        "complete" if decision.advanced else "rollback"
                    )
                    stage_path = os.path.join(
                        self.log_dir,
                        "model_stage_"
                        f"{decision.evaluated_stage_index:02d}_"
                        f"{_slug(decision.evaluated_stage_name)}_"
                        f"{transition_kind}_{iteration}.pt",
                    )
                    self.save(stage_path)
                verb = "advanced" if decision.advanced else "rolled back"
                print(
                    f"performance curriculum {verb}: "
                    f"{decision.evaluated_stage_name} -> {decision.stage_name} "
                    f"at completed iteration {iteration}"
                )
            if decision.newly_completed and self.log_dir is not None:
                self.save(
                    os.path.join(
                        self.log_dir, f"model_curriculum_complete_{iteration}.pt"
                    )
                )
            if self._update_acceptance(decision, iteration) and self.log_dir is not None:
                self.save(os.path.join(self.log_dir, "model_accepted.pt"))
                self.save(
                    os.path.join(
                        self.log_dir, f"model_accepted_{iteration}.pt"
                    )
                )
                print(
                    "full-domain checkpoint acceptance criteria satisfied "
                    f"at completed iteration {iteration}"
                )

        record: Dict[str, Any] = {
            "iteration": iteration,
            "env_total_control_steps": int(
                getattr(self.env, "total_control_steps", 0)
            ),
            "episode_count": episode_count,
            "frontier_episode_count": gate_episode_count,
            "episode_metrics": metrics,
            "ppo_update": {
                str(name): scalar
                for name, value in getattr(
                    self.alg, "last_update_metrics", {}
                ).items()
                if (scalar := _scalar(value)) is not None
            },
        }
        # Episode metrics describe the rollout policy at ``iteration``. The
        # update that follows has not run yet, so any existing diagnostics are
        # explicitly from the preceding PPO update.
        record["previous_ppo_update"] = record.pop("ppo_update")
        if decision is not None:
            record["curriculum"] = decision.as_dict()
            record["checkpoint_acceptance_streak"] = self.acceptance_streak
            record["accepted_iteration"] = self.accepted_iteration
        self._record_management_event(record)
        return metrics, episode_count, decision

    def _log_iteration(
        self,
        *,
        iteration: int,
        collection_time: float,
        learn_time: float,
        mean_value_loss: float,
        mean_surrogate_loss: float,
        episode_metrics: Mapping[str, float],
        episode_count: float,
        rewbuffer: deque,
        lenbuffer: deque,
        decision: Optional[CurriculumDecision],
    ) -> None:
        iteration_time = collection_time + learn_time
        step_count = self.num_steps_per_env * self.env.num_envs
        fps = int(step_count / max(iteration_time, 1e-12))
        mean_std = float(self.alg.actor_critic.std.mean().item())

        if self.writer is not None:
            self.writer.add_scalar("Loss/value_function", mean_value_loss, iteration)
            self.writer.add_scalar("Loss/surrogate", mean_surrogate_loss, iteration)
            self.writer.add_scalar("Loss/learning_rate", self.alg.learning_rate, iteration)
            self.writer.add_scalar("Policy/mean_noise_std", mean_std, iteration)
            self.writer.add_scalar("Perf/total_fps", fps, iteration)
            self.writer.add_scalar("Perf/collection time", collection_time, iteration)
            self.writer.add_scalar("Perf/learning_time", learn_time, iteration)
            self.writer.add_scalar("Episode/episode_count", episode_count, iteration)
            for metric, value in episode_metrics.items():
                self.writer.add_scalar("Episode/" + metric, value, iteration)
            for metric, raw_value in getattr(
                self.alg, "last_update_metrics", {}
            ).items():
                value = _scalar(raw_value)
                if value is not None:
                    self.writer.add_scalar("PPO/" + str(metric), value, iteration)
            if rewbuffer:
                self.writer.add_scalar(
                    "Train/mean_reward", statistics.mean(rewbuffer), iteration
                )
                self.writer.add_scalar(
                    "Train/mean_episode_length", statistics.mean(lenbuffer), iteration
                )
            if decision is not None:
                self.writer.add_scalar(
                    "Curriculum/stage_index", decision.stage_index, iteration
                )
                self.writer.add_scalar(
                    "Curriculum/stage_episode_count",
                    decision.stage_episode_count,
                    iteration,
                )
                self.writer.add_scalar(
                    "Curriculum/pass_streak", decision.pass_streak, iteration
                )
                self.writer.add_scalar(
                    "Curriculum/failure_streak", decision.failure_streak, iteration
                )
                self.writer.add_scalar(
                    "Curriculum/completed", float(decision.completed), iteration
                )
                self.writer.add_scalar(
                    "Curriculum/checkpoint_acceptance_streak",
                    self.acceptance_streak,
                    iteration,
                )
                for factor_name, factor in decision.factors.items():
                    self.writer.add_scalar(
                        "Curriculum/factor_" + factor_name, factor, iteration
                    )

        remaining = max(self._learning_target_iteration - iteration, 0)
        eta = self._session_time / max(self._session_iterations, 1) * remaining
        lines = [
            "#" * 80,
            f" Learning iteration {iteration}/{self._learning_target_iteration} ".center(80),
            "",
            f"{'Computation:':>35} {fps} steps/s "
            f"(collection: {collection_time:.3f}s, learning {learn_time:.3f}s)",
            f"{'Value function loss:':>35} {mean_value_loss:.4f}",
            f"{'Surrogate loss:':>35} {mean_surrogate_loss:.4f}",
            f"{'Mean action noise std:':>35} {mean_std:.2f}",
        ]
        if rewbuffer:
            lines.extend(
                (
                    f"{'Mean reward:':>35} {statistics.mean(rewbuffer):.2f}",
                    f"{'Mean episode length:':>35} {statistics.mean(lenbuffer):.2f}",
                )
            )
        for metric, value in episode_metrics.items():
            lines.append(f"{('Mean episode ' + metric + ':'):>35} {value:.4f}")
        if decision is not None:
            lines.extend(
                (
                    f"{'Curriculum stage:':>35} "
                    f"{decision.stage_index}:{decision.stage_name}",
                    f"{'Curriculum episode window:':>35} "
                    f"{decision.window_episode_count:.0f}",
                    f"{'Curriculum pass streak:':>35} {decision.pass_streak}",
                    f"{'Curriculum failure streak:':>35} {decision.failure_streak}",
                )
            )
        lines.extend(
            (
                "-" * 80,
                f"{'Total timesteps:':>35} {self.tot_timesteps}",
                f"{'Iteration time:':>35} {iteration_time:.2f}s",
                f"{'Total time:':>35} {self.tot_time:.2f}s",
                f"{'ETA:':>35} {eta:.1f}s",
            )
        )
        print("\n".join(lines))

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        """Train for ``num_learning_iterations`` additional PPO updates."""

        num_learning_iterations = int(num_learning_iterations)
        if num_learning_iterations < 0:
            raise ValueError("num_learning_iterations cannot be negative")
        if self.log_dir is not None and self.writer is None:
            self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf,
                high=int(self.env.max_episode_length),
            )

        initial_iteration = int(self.current_learning_iteration)
        self._learning_target_iteration = initial_iteration + num_learning_iterations
        self._session_time = 0.0
        self._session_iterations = 0
        if (
            initial_iteration == 0
            and self.save_initial_checkpoint
            and self.log_dir is not None
            and not os.path.exists(os.path.join(self.log_dir, "model_0.pt"))
        ):
            self.save(os.path.join(self.log_dir, "model_0.pt"))

        obs = self.env.get_observations()
        privileged_obs = self.env.get_privileged_observations()
        critic_obs = privileged_obs if privileged_obs is not None else obs
        obs, critic_obs = obs.to(self.device), critic_obs.to(self.device)
        self.alg.actor_critic.train()

        rewbuffer = deque(maxlen=100)
        lenbuffer = deque(maxlen=100)
        cur_reward_sum = torch.zeros(
            self.env.num_envs, dtype=torch.float, device=self.device
        )
        cur_episode_length = torch.zeros(
            self.env.num_envs, dtype=torch.float, device=self.device
        )

        for update_index in range(initial_iteration, self._learning_target_iteration):
            episode_infos = []
            rollout_start = time.time()
            with torch.inference_mode():
                for _ in range(self.num_steps_per_env):
                    actions = self.alg.act(obs, critic_obs)
                    obs, privileged_obs, rewards, dones, infos = self.env.step(actions)
                    critic_obs = privileged_obs if privileged_obs is not None else obs
                    obs = obs.to(self.device)
                    critic_obs = critic_obs.to(self.device)
                    rewards = rewards.to(self.device)
                    dones = dones.to(self.device)
                    self.alg.process_env_step(rewards, dones, infos)

                    done_ids = (dones.reshape(-1) > 0).nonzero(
                        as_tuple=False
                    ).flatten()
                    if isinstance(infos, Mapping) and "episode" in infos:
                        episode_infos.append(
                            _snapshot_episode_info(
                                infos["episode"], int(done_ids.numel())
                            )
                        )
                    cur_reward_sum += rewards.reshape(-1)
                    cur_episode_length += 1
                    if done_ids.numel() > 0:
                        rewbuffer.extend(
                            cur_reward_sum[done_ids].detach().cpu().tolist()
                        )
                        lenbuffer.extend(
                            cur_episode_length[done_ids].detach().cpu().tolist()
                        )
                        cur_reward_sum[done_ids] = 0
                        cur_episode_length[done_ids] = 0

                collection_time = time.time() - rollout_start
                self.alg.compute_returns(critic_obs)

            # The just-collected episodes were generated by the policy with
            # exactly ``update_index`` completed updates. Gate curriculum and
            # save best/accepted checkpoints *before* changing those weights;
            # otherwise the saved candidate has never produced its claimed
            # validation metrics.
            episode_metrics, episode_count, decision = (
                self._manage_curriculum_and_checkpoints(
                    update_index, episode_infos
                )
            )

            learn_start = time.time()
            # Safe PPO uses this absolute, zero-based update index for teacher
            # decay and diagnostics.  Setting it explicitly also makes resume
            # independent of an uncheckpointed closure counter.
            self.alg.training_iteration = update_index
            mean_value_loss, mean_surrogate_loss = self.alg.update()
            learn_time = time.time() - learn_start
            completed_iteration = update_index + 1
            # From this point onward every checkpoint represents exactly this
            # many completed optimizer updates.
            self.current_learning_iteration = completed_iteration
            iteration_time = collection_time + learn_time
            self.tot_timesteps += self.num_steps_per_env * self.env.num_envs
            self.tot_time += iteration_time
            self._session_time += iteration_time
            self._session_iterations += 1

            if self.log_dir is not None:
                self._log_iteration(
                    iteration=completed_iteration,
                    collection_time=collection_time,
                    learn_time=learn_time,
                    mean_value_loss=float(mean_value_loss),
                    mean_surrogate_loss=float(mean_surrogate_loss),
                    episode_metrics=episode_metrics,
                    episode_count=episode_count,
                    rewbuffer=rewbuffer,
                    lenbuffer=lenbuffer,
                    decision=decision,
                )
            if (
                self.log_dir is not None
                and self.save_interval > 0
                and completed_iteration % self.save_interval == 0
            ):
                self.save(
                    os.path.join(
                        self.log_dir, f"model_{completed_iteration}.pt"
                    )
                )

        if self.log_dir is not None:
            final_path = os.path.join(
                self.log_dir, f"model_{self.current_learning_iteration}.pt"
            )
            if not (
                self.save_interval > 0
                and self.current_learning_iteration % self.save_interval == 0
                and os.path.exists(final_path)
            ):
                self.save(final_path)
            if self.writer is not None:
                self.writer.flush()
