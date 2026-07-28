"""Performance-gated, serial curriculum management.

The controller in this module deliberately has no dependency on torch, Genesis,
or rsl_rl.  It consumes episode-level scalar summaries and exposes the factors
that an environment should apply.  Keeping this state machine independent makes
it possible to unit test curriculum transitions and to restore them before a
simulator is constructed.

Episode summaries emitted by vector environments are commonly already averaged
over the environments that ended on a particular control step.  Treating every
such summary equally biases short batches.  :func:`weighted_episode_metrics`
therefore uses an explicit ``episode_count`` for every summary.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Any, Deque, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


STATE_VERSION = 1


def _finite_float(value: Any) -> Optional[float]:
    """Convert scalar-like values to finite floats without importing torch."""

    if isinstance(value, bool):
        return float(value)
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


def weighted_episode_metrics(
    episode_infos: Iterable[Mapping[str, Any]],
    *,
    count_key: str = "episode_count",
) -> Tuple[Dict[str, float], float]:
    """Return episode-count-weighted means and the total number of episodes.

    Each input mapping represents the mean metrics for one or more completed
    episodes.  Missing/non-finite metrics are ignored independently, so a
    diagnostic that is absent from one batch does not discard other metrics.
    A missing ``count_key`` is treated as one episode for compatibility with
    older environments.
    """

    numerators: Dict[str, float] = {}
    denominators: Dict[str, float] = {}
    total_episodes = 0.0

    for info in episode_infos:
        count = _finite_float(info.get(count_key, 1.0))
        if count is None or count <= 0.0:
            continue
        total_episodes += count
        for name, raw_value in info.items():
            if name == count_key:
                continue
            value = _finite_float(raw_value)
            if value is None:
                continue
            numerators[name] = numerators.get(name, 0.0) + count * value
            denominators[name] = denominators.get(name, 0.0) + count

    means = {
        name: numerator / denominators[name]
        for name, numerator in numerators.items()
        if denominators[name] > 0.0
    }
    return means, total_episodes


@dataclass(frozen=True)
class MetricCriterion:
    """One inclusive threshold applied to a rolling episode metric."""

    metric: str
    operator: str
    threshold: float

    def passes(self, metrics: Mapping[str, float]) -> bool:
        value = metrics.get(self.metric)
        if value is None or not math.isfinite(float(value)):
            return False
        if self.operator == "<=":
            return float(value) <= self.threshold
        if self.operator == ">=":
            return float(value) >= self.threshold
        if self.operator == "<":
            return float(value) < self.threshold
        if self.operator == ">":
            return float(value) > self.threshold
        raise ValueError(f"unsupported criterion operator: {self.operator!r}")


@dataclass(frozen=True)
class CurriculumStage:
    """Configuration for one serial curriculum stage."""

    name: str
    factors: Mapping[str, float]
    criteria: Tuple[MetricCriterion, ...] = field(default_factory=tuple)
    rollback_criteria: Tuple[MetricCriterion, ...] = field(default_factory=tuple)
    minimum_episodes: float = 0.0
    window_episodes: float = 1.0
    minimum_window_episodes: float = 1.0
    evaluation_episodes: float = 1.0
    consecutive_passes: int = 1
    consecutive_failures: int = 1
    grace_evaluations: int = 0
    minimum_iterations: int = 0


@dataclass(frozen=True)
class CurriculumDecision:
    """Result of incorporating one iteration of episode statistics."""

    evaluated_stage_index: int
    evaluated_stage_name: str
    stage_index: int
    stage_name: str
    advanced: bool
    rolled_back: bool
    passed: bool
    evaluated: bool
    completed: bool
    newly_completed: bool
    pass_streak: int
    failure_streak: int
    episode_count: float
    stage_episode_count: float
    window_episode_count: float
    metrics: Mapping[str, float]
    factors: Mapping[str, float]

    def as_dict(self) -> Dict[str, Any]:
        return {
            "evaluated_stage_index": self.evaluated_stage_index,
            "evaluated_stage_name": self.evaluated_stage_name,
            "stage_index": self.stage_index,
            "stage_name": self.stage_name,
            "advanced": self.advanced,
            "rolled_back": self.rolled_back,
            "passed": self.passed,
            "evaluated": self.evaluated,
            "completed": self.completed,
            "newly_completed": self.newly_completed,
            "pass_streak": self.pass_streak,
            "failure_streak": self.failure_streak,
            "episode_count": self.episode_count,
            "stage_episode_count": self.stage_episode_count,
            "window_episode_count": self.window_episode_count,
            "metrics": dict(self.metrics),
            "factors": dict(self.factors),
        }


@dataclass
class _WeightedSample:
    metrics: Dict[str, float]
    episode_count: float


def _parse_criteria(raw: Any) -> Tuple[MetricCriterion, ...]:
    if raw is None:
        return ()

    criteria: List[MetricCriterion] = []
    if isinstance(raw, Mapping):
        for metric, specification in raw.items():
            if isinstance(specification, Mapping):
                if "min" in specification:
                    criteria.append(
                        MetricCriterion(str(metric), ">=", float(specification["min"]))
                    )
                if "max" in specification:
                    criteria.append(
                        MetricCriterion(str(metric), "<=", float(specification["max"]))
                    )
                if "operator" in specification or "op" in specification:
                    operator = specification.get("operator", specification.get("op"))
                    threshold = specification.get("threshold", specification.get("value"))
                    if threshold is None:
                        raise ValueError(f"criterion {metric!r} is missing a threshold")
                    criteria.append(
                        MetricCriterion(str(metric), str(operator), float(threshold))
                    )
                if not any(
                    key in specification for key in ("min", "max", "operator", "op")
                ):
                    raise ValueError(f"criterion {metric!r} has no min/max/operator")
            else:
                raise ValueError(
                    f"criterion {metric!r} must declare min/max; got {specification!r}"
                )
        return tuple(criteria)

    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise TypeError("criteria must be a mapping or a sequence")
    for specification in raw:
        if not isinstance(specification, Mapping):
            raise TypeError("each criterion must be a mapping")
        metric = specification.get("metric")
        operator = specification.get("operator", specification.get("op"))
        threshold = specification.get("threshold", specification.get("value"))
        if metric is None or operator is None or threshold is None:
            raise ValueError("list criteria require metric, operator, and threshold")
        criteria.append(MetricCriterion(str(metric), str(operator), float(threshold)))
    return tuple(criteria)


def _threshold_config_to_criteria(
    thresholds: Mapping[str, Any], *, frontier: bool = True
) -> Dict[str, Dict[str, float]]:
    """Translate compact ``max_foo``/``min_foo`` environment thresholds."""

    aliases = {
        "tracking_rmse_m": "tracking_position_rmse_m",
        "settled_waypoints": "settled_waypoints",
        "termination_rate": "termination_rate",
    }
    parsed: Dict[str, Dict[str, float]] = {}
    for raw_name, raw_value in thresholds.items():
        name = str(raw_name)
        if name.startswith("max_"):
            bound = "max"
            name = name[4:]
        elif name.startswith("min_"):
            bound = "min"
            name = name[4:]
        else:
            raise ValueError(
                f"compact threshold {raw_name!r} must start with max_ or min_"
            )
        name = aliases.get(name, name)
        if frontier and not name.startswith("frontier_"):
            name = "frontier_" + name
        parsed.setdefault(name, {})[bound] = float(raw_value)
    return parsed


def _expand_factor_stages(config: Mapping[str, Any]) -> Dict[str, Any]:
    """Expand HoverEnv's stage_order/factor_step schema into fixed stages."""

    if "stages" in config:
        return dict(config)
    raw_order = config.get("stage_order")
    if not isinstance(raw_order, Sequence) or isinstance(raw_order, (str, bytes)):
        return dict(config)
    order = [str(item) for item in raw_order]
    if not order:
        raise ValueError("stage_order cannot be empty")
    initial = config.get("initial_factors", {})
    if not isinstance(initial, Mapping):
        raise TypeError("initial_factors must be a mapping")
    factors = {name: float(initial.get(name, 0.0)) for name in order}
    raw_step = config.get("factor_step", 1.0)
    step_by_factor = (
        {str(name): float(value) for name, value in raw_step.items()}
        if isinstance(raw_step, Mapping)
        else {name: float(raw_step) for name in order}
    )
    advance_cfg = dict(config.get("advance_thresholds", {}))
    rmse_schedule = config.get("command_rmse_threshold_schedule")
    if rmse_schedule is not None and not isinstance(rmse_schedule, Mapping):
        raise TypeError("command_rmse_threshold_schedule must be a mapping")

    def advance_criteria(current_factors: Mapping[str, float]) -> Dict[str, Any]:
        thresholds = dict(advance_cfg)
        if rmse_schedule is not None:
            intercept = float(rmse_schedule.get("intercept_m", 0.25))
            slope = float(rmse_schedule.get("slope_m", 0.40))
            minimum = float(rmse_schedule.get("minimum_m", intercept))
            maximum = float(
                rmse_schedule.get(
                    "maximum_m", thresholds.get("max_tracking_rmse_m", 0.65)
                )
            )
            if not all(
                math.isfinite(value)
                for value in (intercept, slope, minimum, maximum)
            ) or minimum <= 0.0 or maximum < minimum:
                raise ValueError(
                    "command RMSE schedule must be finite with 0 < minimum <= maximum"
                )
            command_factor = float(current_factors.get("command", 1.0))
            thresholds["max_tracking_rmse_m"] = min(
                max(intercept + slope * command_factor, minimum), maximum
            )
        return _threshold_config_to_criteria(thresholds, frontier=True)
    rollback_cfg = dict(config.get("rollback_thresholds", {}))
    consecutive_failures = int(rollback_cfg.pop("consecutive_failures", 1))
    # rollback factor_step describes the size of a backward transition.  The
    # expanded state machine already has exactly that spacing, so it is not a
    # metric threshold.
    rollback_cfg.pop("factor_step", None)
    rollback = _threshold_config_to_criteria(rollback_cfg, frontier=True)
    evaluation_episodes = float(config.get("episodes_per_evaluation", 256.0))
    consecutive_passes = int(config.get("consecutive_passes", 1))
    grace = int(config.get("grace_evaluations_after_change", 0))
    first_gate_iteration = int(config.get("minimum_iterations_before_advance", 0))

    stages: List[Dict[str, Any]] = [
        {
            "name": f"{order[0]}_{factors[order[0]]:.2f}",
            "factors": dict(factors),
            "criteria": advance_criteria(factors),
            "rollback_criteria": rollback,
            "minimum_episodes": evaluation_episodes,
            "window_episodes": evaluation_episodes,
            "minimum_window_episodes": evaluation_episodes,
            "evaluation_episodes": evaluation_episodes,
            "consecutive_passes": consecutive_passes,
            "consecutive_failures": consecutive_failures,
            "grace_evaluations": 0,
            # This is a one-time teacher handoff gate, not a dwell applied to
            # every subsequent factor increment.
            "minimum_iterations": first_gate_iteration,
        }
    ]
    for factor_name in order:
        if factor_name not in step_by_factor:
            raise ValueError(f"factor_step is missing {factor_name!r}")
        step = step_by_factor[factor_name]
        if not 0.0 < step <= 1.0:
            raise ValueError(f"factor step for {factor_name!r} must lie in (0, 1]")
        while factors[factor_name] < 1.0 - 1e-12:
            factors[factor_name] = min(factors[factor_name] + step, 1.0)
            stages.append(
                {
                    "name": f"{factor_name}_{factors[factor_name]:.2f}",
                    "factors": dict(factors),
                    "criteria": advance_criteria(factors),
                    "rollback_criteria": rollback,
                    "minimum_episodes": evaluation_episodes,
                    "window_episodes": evaluation_episodes,
                    "minimum_window_episodes": evaluation_episodes,
                    "evaluation_episodes": evaluation_episodes,
                    "consecutive_passes": consecutive_passes,
                    "consecutive_failures": consecutive_failures,
                    "grace_evaluations": grace,
                    "minimum_iterations": 0,
                }
            )

    expanded = dict(config)
    expanded["stages"] = stages
    expanded.setdefault("window_episodes", evaluation_episodes)
    expanded.setdefault("minimum_episodes", evaluation_episodes)
    expanded.setdefault("evaluation_episodes", evaluation_episodes)
    return expanded


def _parse_stages(config: Mapping[str, Any]) -> Tuple[CurriculumStage, ...]:
    raw_stages = config.get("stages")
    if not isinstance(raw_stages, Sequence) or isinstance(raw_stages, (str, bytes)):
        raise ValueError("performance curriculum requires a non-empty stages list")
    if not raw_stages:
        raise ValueError("performance curriculum requires at least one stage")

    default_window = float(config.get("window_episodes", 512.0))
    default_minimum = float(config.get("minimum_episodes", default_window))
    default_consecutive = int(config.get("consecutive_passes", 3))
    default_minimum_iterations = int(config.get("minimum_iterations", 0))
    stages: List[CurriculumStage] = []

    for index, raw_stage in enumerate(raw_stages):
        if not isinstance(raw_stage, Mapping):
            raise TypeError(f"stage {index} must be a mapping")
        name = str(raw_stage.get("name", f"stage_{index:02d}"))
        raw_factors = raw_stage.get("factors", {})
        if not isinstance(raw_factors, Mapping):
            raise TypeError(f"stage {name!r} factors must be a mapping")
        factors = {str(key): float(value) for key, value in raw_factors.items()}
        for factor_name, factor in factors.items():
            if not math.isfinite(factor):
                raise ValueError(f"stage {name!r} factor {factor_name!r} is not finite")
            if not 0.0 <= factor <= 1.0:
                raise ValueError(
                    f"stage {name!r} factor {factor_name!r} must lie in [0, 1]"
                )

        minimum_episodes = float(raw_stage.get("minimum_episodes", default_minimum))
        window_episodes = float(raw_stage.get("window_episodes", default_window))
        minimum_window = float(
            raw_stage.get(
                "minimum_window_episodes",
                min(window_episodes, minimum_episodes),
            )
        )
        evaluation_episodes = float(
            raw_stage.get(
                "evaluation_episodes",
                config.get("evaluation_episodes", window_episodes),
            )
        )
        consecutive = int(raw_stage.get("consecutive_passes", default_consecutive))
        consecutive_failures = int(raw_stage.get("consecutive_failures", 1))
        grace_evaluations = int(raw_stage.get("grace_evaluations", 0))
        minimum_iterations = int(
            raw_stage.get("minimum_iterations", default_minimum_iterations)
        )
        if minimum_episodes < 0.0:
            raise ValueError(f"stage {name!r} minimum_episodes cannot be negative")
        if window_episodes <= 0.0:
            raise ValueError(f"stage {name!r} window_episodes must be positive")
        if not 0.0 < minimum_window <= window_episodes:
            raise ValueError(
                f"stage {name!r} minimum_window_episodes must lie in (0, window]"
            )
        if evaluation_episodes <= 0.0:
            raise ValueError(f"stage {name!r} evaluation_episodes must be positive")
        if consecutive <= 0:
            raise ValueError(f"stage {name!r} consecutive_passes must be positive")
        if consecutive_failures <= 0:
            raise ValueError(f"stage {name!r} consecutive_failures must be positive")
        if grace_evaluations < 0:
            raise ValueError(f"stage {name!r} grace_evaluations cannot be negative")
        if minimum_iterations < 0:
            raise ValueError(f"stage {name!r} minimum_iterations cannot be negative")

        criteria = _parse_criteria(
            raw_stage.get("criteria", raw_stage.get("thresholds"))
        )
        rollback_criteria = _parse_criteria(raw_stage.get("rollback_criteria"))
        if index < len(raw_stages) - 1 and not criteria:
            raise ValueError(f"non-final stage {name!r} requires promotion criteria")
        stages.append(
            CurriculumStage(
                name=name,
                factors=factors,
                criteria=criteria,
                rollback_criteria=rollback_criteria,
                minimum_episodes=minimum_episodes,
                window_episodes=window_episodes,
                minimum_window_episodes=minimum_window,
                evaluation_episodes=evaluation_episodes,
                consecutive_passes=consecutive,
                consecutive_failures=consecutive_failures,
                grace_evaluations=grace_evaluations,
                minimum_iterations=minimum_iterations,
            )
        )
    return tuple(stages)


class PerformanceCurriculum:
    """A checkpointable sequential curriculum driven by rolling performance.

    ``update`` should be called once per learning iteration with metrics already
    averaged across that iteration and the number of episodes represented by
    those metrics.  Use :meth:`update_from_episode_infos` when raw vector-env
    summaries are available.
    """

    def __init__(self, config: Mapping[str, Any]):
        self.config = _expand_factor_stages(config)
        self.enabled = bool(config.get("enabled", True)) and str(
            config.get("mode", "performance")
        ).lower() == "performance"
        self.stages = _parse_stages(self.config)
        self.stage_index = 0
        self.stage_episode_count = 0.0
        self.total_episode_count = 0.0
        self.pass_streak = 0
        self.failure_streak = 0
        self.evaluations_in_stage = 0
        self.episodes_since_evaluation = 0.0
        self.completed = False
        self.completion_iteration: Optional[int] = None
        self.stage_started_iteration: Optional[int] = None
        self.last_iteration: Optional[int] = None
        self.transitions: List[Dict[str, Any]] = []
        self._window: Deque[_WeightedSample] = deque()
        self._window_episode_count = 0.0

    @property
    def current_stage(self) -> CurriculumStage:
        return self.stages[self.stage_index]

    @property
    def factors(self) -> Dict[str, float]:
        return dict(self.current_stage.factors)

    @property
    def is_final_stage(self) -> bool:
        return self.stage_index == len(self.stages) - 1

    @property
    def window_episode_count(self) -> float:
        return self._window_episode_count

    def _append_sample(self, metrics: Mapping[str, Any], episode_count: float) -> None:
        cleaned = {
            str(name): value
            for name, raw_value in metrics.items()
            if (value := _finite_float(raw_value)) is not None
        }
        capacity = self.current_stage.window_episodes
        sample_count = min(float(episode_count), capacity)
        self._window.append(_WeightedSample(cleaned, sample_count))
        self._window_episode_count += sample_count

        excess = self._window_episode_count - capacity
        while excess > 1e-12 and self._window:
            oldest = self._window[0]
            if oldest.episode_count <= excess + 1e-12:
                removed = self._window.popleft().episode_count
                self._window_episode_count -= removed
                excess -= removed
            else:
                oldest.episode_count -= excess
                self._window_episode_count -= excess
                excess = 0.0

    def rolling_metrics(self) -> Dict[str, float]:
        numerators: Dict[str, float] = {}
        denominators: Dict[str, float] = {}
        for sample in self._window:
            for metric, value in sample.metrics.items():
                numerators[metric] = (
                    numerators.get(metric, 0.0) + sample.episode_count * value
                )
                denominators[metric] = (
                    denominators.get(metric, 0.0) + sample.episode_count
                )
        return {
            metric: numerator / denominators[metric]
            for metric, numerator in numerators.items()
            if denominators[metric] > 0.0
        }

    def update_from_episode_infos(
        self,
        episode_infos: Iterable[Mapping[str, Any]],
        *,
        iteration: Optional[int] = None,
        count_key: str = "episode_count",
    ) -> CurriculumDecision:
        metrics, episode_count = weighted_episode_metrics(
            episode_infos, count_key=count_key
        )
        return self.update(metrics, episode_count, iteration=iteration)

    def update(
        self,
        metrics: Mapping[str, Any],
        episode_count: float,
        *,
        iteration: Optional[int] = None,
    ) -> CurriculumDecision:
        count = _finite_float(episode_count)
        if count is None or count < 0.0:
            raise ValueError("episode_count must be a finite non-negative number")
        if iteration is not None:
            iteration = int(iteration)
            if self.last_iteration is not None and iteration < self.last_iteration:
                raise ValueError("curriculum iterations must be monotonically increasing")
            self.last_iteration = iteration
            if self.stage_started_iteration is None:
                self.stage_started_iteration = iteration

        evaluated_index = self.stage_index
        evaluated_stage = self.current_stage
        if count > 0.0:
            self.stage_episode_count += count
            self.total_episode_count += count
            self.episodes_since_evaluation += count
            self._append_sample(metrics, count)
        rolling = self.rolling_metrics()

        iterations_in_stage = 0
        if iteration is not None and self.stage_started_iteration is not None:
            iterations_in_stage = iteration - self.stage_started_iteration + 1
        due_for_evaluation = (
            self.episodes_since_evaluation >= evaluated_stage.evaluation_episodes
        )
        evaluated = (
            self.enabled
            and due_for_evaluation
            and self.stage_episode_count >= evaluated_stage.minimum_episodes
            and self.window_episode_count >= evaluated_stage.minimum_window_episodes
            and iterations_in_stage >= evaluated_stage.minimum_iterations
        )
        passed = False
        severe_failure = False
        if evaluated:
            self.episodes_since_evaluation %= evaluated_stage.evaluation_episodes
            self.evaluations_in_stage += 1
            in_grace = self.evaluations_in_stage <= evaluated_stage.grace_evaluations
            if not in_grace:
                passed = bool(
                    evaluated_stage.criteria
                    and all(
                        criterion.passes(rolling)
                        for criterion in evaluated_stage.criteria
                    )
                )
                severe_failure = bool(
                    evaluated_stage.rollback_criteria
                    and not all(
                        criterion.passes(rolling)
                        for criterion in evaluated_stage.rollback_criteria
                    )
                )
                self.pass_streak = self.pass_streak + 1 if passed else 0
                self.failure_streak = (
                    self.failure_streak + 1 if severe_failure else 0
                )
            else:
                self.pass_streak = 0
                self.failure_streak = 0

        advanced = bool(
            evaluated
            and not self.is_final_stage
            and self.pass_streak >= evaluated_stage.consecutive_passes
        )
        rolled_back = bool(
            evaluated
            and not advanced
            and self.stage_index > 0
            and self.failure_streak >= evaluated_stage.consecutive_failures
        )
        newly_completed = bool(
            evaluated
            and self.is_final_stage
            and not self.completed
            and self.pass_streak >= evaluated_stage.consecutive_passes
        )
        if newly_completed:
            self.completed = True
            self.completion_iteration = iteration
        evaluated_stage_episode_count = self.stage_episode_count
        evaluated_window_episode_count = self.window_episode_count
        evaluated_pass_streak = self.pass_streak
        evaluated_failure_streak = self.failure_streak

        if advanced or rolled_back:
            self.stage_index += 1 if advanced else -1
            transition = {
                "iteration": iteration,
                "kind": "advance" if advanced else "rollback",
                "from_stage_index": evaluated_index,
                "from_stage_name": evaluated_stage.name,
                "to_stage_index": self.stage_index,
                "to_stage_name": self.current_stage.name,
                "stage_episode_count": evaluated_stage_episode_count,
                "metrics": dict(rolling),
            }
            self.transitions.append(transition)
            self.stage_episode_count = 0.0
            self.pass_streak = 0
            self.failure_streak = 0
            self.evaluations_in_stage = 0
            self.episodes_since_evaluation = 0.0
            self.completed = False
            self.completion_iteration = None
            self.stage_started_iteration = None if iteration is None else iteration + 1
            self._window.clear()
            self._window_episode_count = 0.0

        return CurriculumDecision(
            evaluated_stage_index=evaluated_index,
            evaluated_stage_name=evaluated_stage.name,
            stage_index=self.stage_index,
            stage_name=self.current_stage.name,
            advanced=advanced,
            rolled_back=rolled_back,
            passed=passed,
            evaluated=evaluated,
            completed=self.completed,
            newly_completed=newly_completed,
            pass_streak=evaluated_pass_streak,
            failure_streak=evaluated_failure_streak,
            episode_count=count,
            stage_episode_count=evaluated_stage_episode_count,
            window_episode_count=evaluated_window_episode_count,
            metrics=rolling,
            factors=self.factors,
        )

    def state_dict(self) -> Dict[str, Any]:
        return {
            "version": STATE_VERSION,
            "stage_names": [stage.name for stage in self.stages],
            "stage_index": self.stage_index,
            "stage_episode_count": self.stage_episode_count,
            "total_episode_count": self.total_episode_count,
            "pass_streak": self.pass_streak,
            "failure_streak": self.failure_streak,
            "evaluations_in_stage": self.evaluations_in_stage,
            "episodes_since_evaluation": self.episodes_since_evaluation,
            "completed": self.completed,
            "completion_iteration": self.completion_iteration,
            "stage_started_iteration": self.stage_started_iteration,
            "last_iteration": self.last_iteration,
            "transitions": [dict(transition) for transition in self.transitions],
            "window": [
                {
                    "metrics": dict(sample.metrics),
                    "episode_count": sample.episode_count,
                }
                for sample in self._window
            ],
        }

    def reset_current_stage_evidence(self, *, next_iteration: int) -> None:
        """Discard obsolete gate evidence while preserving learned progress.

        This is intentionally separate from ``load_state_dict`` and is used
        only by an explicit curriculum migration. Network, optimizer, RNG,
        completed stage transitions, factor position and total episode count
        remain untouched.
        """
        next_iteration = int(next_iteration)
        self.stage_episode_count = 0.0
        self.pass_streak = 0
        self.failure_streak = 0
        self.evaluations_in_stage = 0
        self.episodes_since_evaluation = 0.0
        self.completed = False
        self.completion_iteration = None
        self.stage_started_iteration = next_iteration
        self.last_iteration = next_iteration - 1
        self._window.clear()
        self._window_episode_count = 0.0

    def load_state_dict(self, state: Mapping[str, Any], *, strict: bool = True) -> None:
        version = int(state.get("version", 0))
        if version != STATE_VERSION:
            raise ValueError(
                f"unsupported performance curriculum state version {version}; "
                f"expected {STATE_VERSION}"
            )
        saved_names = list(state.get("stage_names", ()))
        current_names = [stage.name for stage in self.stages]
        if strict and saved_names != current_names:
            raise ValueError(
                "curriculum stage configuration changed across resume: "
                f"checkpoint={saved_names!r}, current={current_names!r}"
            )
        if not strict and saved_names != current_names[: len(saved_names)]:
            raise ValueError(
                "non-strict curriculum resume only permits stages appended to "
                "the unchanged saved curriculum: "
                f"checkpoint={saved_names!r}, current={current_names!r}"
            )

        stage_index = int(state["stage_index"])
        if not 0 <= stage_index < len(self.stages):
            raise ValueError(f"invalid restored stage index {stage_index}")
        self.stage_index = stage_index
        self.stage_episode_count = float(state.get("stage_episode_count", 0.0))
        self.total_episode_count = float(state.get("total_episode_count", 0.0))
        self.pass_streak = int(state.get("pass_streak", 0))
        self.failure_streak = int(state.get("failure_streak", 0))
        self.evaluations_in_stage = int(state.get("evaluations_in_stage", 0))
        self.episodes_since_evaluation = float(
            state.get("episodes_since_evaluation", 0.0)
        )
        self.completed = bool(state.get("completed", False))
        self.completion_iteration = state.get("completion_iteration")
        self.stage_started_iteration = state.get("stage_started_iteration")
        self.last_iteration = state.get("last_iteration")
        self.transitions = [dict(item) for item in state.get("transitions", ())]
        self._window.clear()
        self._window_episode_count = 0.0
        for item in state.get("window", ()):
            count = float(item["episode_count"])
            if count <= 0.0:
                continue
            self._window.append(
                _WeightedSample(
                    {
                        str(name): float(value)
                        for name, value in item.get("metrics", {}).items()
                    },
                    count,
                )
            )
            self._window_episode_count += count

        # Older/corrupt checkpoints must not be allowed to grow the restored
        # window beyond the current configuration.
        excess = self._window_episode_count - self.current_stage.window_episodes
        while excess > 1e-12 and self._window:
            oldest = self._window[0]
            if oldest.episode_count <= excess + 1e-12:
                removed = self._window.popleft().episode_count
                self._window_episode_count -= removed
                excess -= removed
            else:
                oldest.episode_count -= excess
                self._window_episode_count -= excess
                excess = 0.0

    def status(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "stage_index": self.stage_index,
            "stage_name": self.current_stage.name,
            "is_final_stage": self.is_final_stage,
            "factors": self.factors,
            "stage_episode_count": self.stage_episode_count,
            "total_episode_count": self.total_episode_count,
            "window_episode_count": self.window_episode_count,
            "pass_streak": self.pass_streak,
            "failure_streak": self.failure_streak,
            "evaluations_in_stage": self.evaluations_in_stage,
            "episodes_since_evaluation": self.episodes_since_evaluation,
            "completed": self.completed,
            "completion_iteration": self.completion_iteration,
            "rolling_metrics": self.rolling_metrics(),
        }
