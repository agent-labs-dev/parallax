"""The append-only trial journal. Consumers score only the last attempt for each key."""

from pathlib import Path

from parallax.models import TrialResult

RESULTS = "results.jsonl"


def read_results(path: Path, *, required: bool = False) -> list[TrialResult]:
    """Read every attempt, including superseded trials."""
    if not path.is_file():
        if required:
            raise FileNotFoundError(f"{path}: expected a trial journal")
        return []
    rows: list[TrialResult] = []
    with path.open(encoding="utf-8") as stream:
        for n, line in enumerate(stream, 1):
            if line.strip():
                try:
                    rows.append(TrialResult.model_validate_json(line))
                except ValueError as exc:
                    if not required:
                        raise
                    raise ValueError(f"{path}:{n}: {exc}") from exc
    return rows


def latest_results(path: Path, *, required: bool = False) -> list[TrialResult]:
    """Select the final recorded attempt per key, retaining first-seen order."""
    return list({r.key: r for r in read_results(path, required=required)}.values())


def attempts_recorded(path: Path) -> dict[str, int]:
    """Per resume key, the attempt number its next attempt takes: one past the highest recorded."""
    found: dict[str, int] = {}
    for row in read_results(path):
        found[row.key] = max(found.get(row.key, 0), row.attempt + 1)
    return found
