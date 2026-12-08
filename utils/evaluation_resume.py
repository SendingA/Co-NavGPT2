"""Exact episode-progress checkpoints for resumable benchmark evaluation."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from copy import copy
from itertools import tee
import json
import math
from pathlib import Path
import random
from typing import Dict, Optional


@dataclass(frozen=True)
class MetricResumeState:
    episodes_completed: int
    episodes_planned: int
    metric_sums: Dict[str, float]
    precision: str
    metric_contract: Optional[str] = None
    last_episode_id: Optional[str] = None
    last_scene_id: Optional[str] = None


def _metric_map(values, *, label: str) -> Dict[str, float]:
    if not isinstance(values, dict):
        raise ValueError(f"{label} must be a JSON object")
    result = {}
    for key, value in values.items():
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError(f"{label}[{key!r}] must be finite")
        result[str(key)] = numeric
    return result


def load_metric_resume(path) -> MetricResumeState:
    """Load an exact state or migrate a legacy rounded aggregate."""
    resume_path = Path(path)
    with resume_path.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)

    completed = int(payload.get("episodes_completed", 0))
    planned = int(payload.get("episodes_planned", 0))
    if completed <= 0:
        raise ValueError("resume state must contain completed episodes")
    if planned <= 0 or completed > planned:
        raise ValueError("resume episode counts are inconsistent")

    if "metric_sums" in payload:
        sums = _metric_map(payload["metric_sums"], label="metric_sums")
        precision = str(payload.get("precision", "exact"))
    elif "metrics" in payload:
        averages = _metric_map(payload["metrics"], label="metrics")
        sums = {
            name: value * completed
            for name, value in averages.items()
        }
        precision = "legacy_3_decimal_average"
    else:
        raise ValueError(
            "resume state needs metric_sums or legacy aggregate metrics"
        )

    return MetricResumeState(
        episodes_completed=completed,
        episodes_planned=planned,
        metric_sums=sums,
        precision=precision,
        metric_contract=(
            None
            if payload.get("metric_contract") is None
            else str(payload["metric_contract"])
        ),
        last_episode_id=(
            None
            if payload.get("last_episode_id") is None
            else str(payload["last_episode_id"])
        ),
        last_scene_id=(
            None
            if payload.get("last_scene_id") is None
            else str(payload["last_scene_id"])
        ),
    )


def write_metric_resume(
    path,
    *,
    episodes_completed: int,
    episodes_planned: int,
    metric_sums,
    precision: str,
    metric_contract: Optional[str] = None,
    last_episode_id,
    last_scene_id,
) -> None:
    """Atomically persist exact cumulative sums after one episode."""
    completed = int(episodes_completed)
    planned = int(episodes_planned)
    sums = _metric_map(dict(metric_sums), label="metric_sums")
    if completed <= 0 or planned <= 0 or completed > planned:
        raise ValueError("resume episode counts are inconsistent")
    averages = {
        name: value / completed
        for name, value in sums.items()
    }
    payload = {
        "schema_version": 1,
        "episodes_completed": completed,
        "episodes_planned": planned,
        "metric_sums": sums,
        "metrics": averages,
        "precision": str(precision),
        "metric_contract": (
            None if metric_contract is None else str(metric_contract)
        ),
        "last_episode_id": (
            None if last_episode_id is None else str(last_episode_id)
        ),
        "last_scene_id": (
            None if last_scene_id is None else str(last_scene_id)
        ),
        "updated_at": datetime.now().astimezone().isoformat(
            timespec="seconds"
        ),
    }

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(output_path)


def advance_episode_iterator(env, episodes_completed: int):
    """Leave Habitat's current episode at the first unfinished episode."""
    last_completed = None
    for _ in range(int(episodes_completed)):
        last_completed = env.current_episode
        env.current_episode = next(env.episode_iterator)
    return last_completed


def episode_identity(episode):
    """Habitat episode_ids are only unique *within* their scene."""
    return (str(episode.scene_id), str(episode.episode_id))


def _checkpoint_prefix(path, state):
    rows, used = [], set()
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            if len(rows) == state.episodes_completed:
                break  # append-before-checkpoint may leave an uncommitted tail
            r = json.loads(line)
            i = len(rows) + 1
            scene, ep = r.get("scene_id"), r.get("episode_id")
            steps = r.get("metrics", {}).get("num_steps")
            if (r.get("episode_number") != i or not scene or ep is None or
                    isinstance(steps, bool) or not isinstance(steps, (float, int))
                    or not math.isfinite(steps) or steps < 0 or int(steps) != steps):
                raise ValueError(f"invalid checkpointed episode/steps at record {i}")
            key = (str(scene), str(ep))
            if key in used:
                raise ValueError(f"duplicate checkpointed scene/episode at record {i}: {key}")
            used.add(key)
            rows.append((key, int(steps)))
    if len(rows) != state.episodes_completed or not rows:
        raise ValueError("checkpointed episode metrics are missing or incomplete")
    scene, ep = rows[-1][0]
    if ((state.last_scene_id is not None and state.last_scene_id != scene) or
            (state.last_episode_id is not None and state.last_episode_id != ep)):
        raise ValueError("checkpoint last scene/episode disagrees with episode metrics")
    return rows, used


def _peek_habitat(it):
    """Dry-run one Habitat 0.3 scene rotation without consuming queue or RNG."""
    trial = copy(it)
    it._iterator, trial._iterator = tee(it._iterator)
    rng = random.getstate()
    try:
        return episode_identity(next(trial))
    finally:
        random.setstate(rng)


def restore_keyed_episode_iterator(env, path, state):
    """Replay genuine step counts and verify every archived scene/episode.

    Habitat 0.3 draws the scene-step threshold from the *process-wide*
    Python RNG, which other benchmark components also use during an episode.
    Legacy checkpoints do not save RNG state. For an observed key, if the
    normal draw disagrees, accept only the other *legal* rotate/stay branch
    of Habitat's own iterator yielding that exact key. Never seek by episode
    ID, delete inconvenient rows, or assume a different planner's suffix.
    Unobserved future switches use the normal Habitat policy, not a claimed
    reconstruction of historical policy/agent RNG.
    """
    rows, seen = _checkpoint_prefix(path, state)
    it = env.episode_iterator
    varying = getattr(it, "max_scene_repetition_steps", -1) > 0
    corrected = 0
    previous = None
    for i, (key, steps) in enumerate(rows):
        if i and varying and _peek_habitat(it) != key:
            count, threshold = it._step_count, it._max_rep_step
            base, variance = it.max_scene_repetition_steps, it.step_repetition_range
            lower, upper = int(base * (1-variance)), int(base * (1+variance))
            if count >= threshold:
                # Historical evidence says "stay": retain a valid conditional
                # threshold, not just count+1 (which would bias the first
                # unrecorded scene switch). Do not draw from agent/global RNG.
                lo, hi = max(lower, count + 1), upper
            else:
                # Historical evidence says "rotate now"; Habitat redraws its
                # next native threshold immediately when this switch occurs.
                lo, hi = max(lower, count), min(upper, count)
            if lo > hi:
                raise ValueError(f"no legal Habitat step rotation gives archived record {i+1}: {key}")
            conditional_rng = random.Random(0)
            conditional_rng.setstate(random.getstate())
            it._max_rep_step = conditional_rng.randint(lo, hi)
            if _peek_habitat(it) != key:
                raise ValueError(f"Habitat scene rotation cannot reproduce archived record {i+1}: {key}")
            corrected += 1
        if i:
            env.current_episode = next(it)
        previous = env.current_episode
        if episode_identity(previous) != key:
            raise ValueError(f"resume scene/episode mismatch at record {i+1}: expected {key}, got {episode_identity(previous)}")
        for _ in range(steps):
            it.step_taken()
    env.current_episode = next(it)
    if episode_identity(env.current_episode) in seen:
        raise ValueError("first unfinished episode duplicates a checkpointed key")
    return previous, seen, corrected


__all__ = [
    "MetricResumeState",
    "advance_episode_iterator",
    "episode_identity",
    "restore_keyed_episode_iterator",
    "load_metric_resume",
    "write_metric_resume",
]
