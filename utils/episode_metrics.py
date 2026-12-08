"""Compact resumable per-episode metric records for paired diagnostics."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping


def _atomic_write_records(path: Path, records) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    text = "".join(
        json.dumps(record, sort_keys=True) + "\n" for record in records
    )
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def prepare_episode_metrics(path, *, episodes_completed: int) -> None:
    """Keep only checkpointed records before a fresh launch or resume."""

    output_path = Path(path)
    completed = max(0, int(episodes_completed))
    retained = {}
    if completed and output_path.is_file():
        for line_number, line in enumerate(
            output_path.read_text(encoding="utf-8").splitlines(),
            start=1,
        ):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                episode_number = int(record["episode_number"])
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ValueError(
                    f"invalid episode metric record at line {line_number}"
                ) from exc
            if 1 <= episode_number <= completed:
                retained[episode_number] = record
    _atomic_write_records(
        output_path,
        [retained[index] for index in sorted(retained)],
    )


def append_episode_metric(path, record: Mapping[str, object]) -> None:
    """Append one JSON record after validating its checkpoint key."""

    payload = dict(record)
    episode_number = int(payload.get("episode_number", 0))
    if episode_number <= 0:
        raise ValueError("episode_number must be positive")
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, sort_keys=True) + "\n")
        stream.flush()


__all__ = ["append_episode_metric", "prepare_episode_metrics"]
