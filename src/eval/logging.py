"""Standardized JSONL schema and I/O helpers for experiment results."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Union

RESULT_FIELDS: tuple[str, ...] = (
    "example_id",
    "model",
    "vision_encoder",
    "attack",
    "eps",
    "steps",
    "defense",
    "defense_params",
    "adaptive",
    "prediction",
    "vqa_acc",
    "target_hit",
    "latency_ms",
    "seed",
)

# Optional fields: may be absent from a JSONL row (older runs) and default to None.
# ``target`` is the attacker's target string for targeted attacks. The aggregator
# uses it to exclude examples whose clean prediction already equals the target.
OPTIONAL_RESULT_FIELDS: tuple[str, ...] = ("target",)


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def _require_bool(value: Any, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{field_name} must be a boolean")
    return value


def _require_int(value: Any, field_name: str, *, min_value: Optional[int] = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer")
    if min_value is not None and value < min_value:
        raise ValueError(f"{field_name} must be >= {min_value}")
    return value


def _require_finite_float(
    value: Any,
    field_name: str,
    *,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field_name} must be finite")
    if min_value is not None and result < min_value:
        raise ValueError(f"{field_name} must be >= {min_value}")
    if max_value is not None and result > max_value:
        raise ValueError(f"{field_name} must be <= {max_value}")
    return result


@dataclass(frozen=True)
class ResultRow:
    """Single per-example experiment result matching the agreed JSONL schema."""

    example_id: str
    model: str
    vision_encoder: str
    attack: str
    eps: float
    steps: int
    defense: str
    defense_params: dict[str, Any]
    adaptive: bool
    prediction: str
    vqa_acc: float
    target_hit: Optional[bool]
    latency_ms: float
    seed: int
    target: Optional[str] = None

    def __post_init__(self) -> None:
        if isinstance(self.example_id, int) and not isinstance(self.example_id, bool):
            object.__setattr__(self, "example_id", str(self.example_id))
        else:
            _require_non_empty_str(self.example_id, "example_id")

        _require_non_empty_str(self.model, "model")
        if not isinstance(self.vision_encoder, str):
            raise ValueError("vision_encoder must be a string")
        _require_non_empty_str(self.attack, "attack")
        object.__setattr__(self, "eps", _require_finite_float(self.eps, "eps", min_value=0.0))
        _require_int(self.steps, "steps", min_value=0)
        _require_non_empty_str(self.defense, "defense")

        if not isinstance(self.defense_params, Mapping):
            raise ValueError("defense_params must be a JSON object/dict")
        object.__setattr__(self, "defense_params", dict(self.defense_params))

        _require_bool(self.adaptive, "adaptive")
        if not isinstance(self.prediction, str):
            raise ValueError("prediction must be a string")
        object.__setattr__(
            self,
            "vqa_acc",
            _require_finite_float(self.vqa_acc, "vqa_acc", min_value=0.0, max_value=1.0),
        )
        if self.target_hit is not None:
            _require_bool(self.target_hit, "target_hit")
        object.__setattr__(
            self,
            "latency_ms",
            _require_finite_float(self.latency_ms, "latency_ms", min_value=0.0),
        )
        _require_int(self.seed, "seed")
        if self.target is not None:
            _require_non_empty_str(self.target, "target")

    def to_dict(self) -> dict[str, Any]:
        """Serialize row to an ordered dictionary matching ``RESULT_FIELDS``."""
        return {
            "example_id": self.example_id,
            "model": self.model,
            "vision_encoder": self.vision_encoder,
            "attack": self.attack,
            "eps": self.eps,
            "steps": self.steps,
            "defense": self.defense,
            "defense_params": self.defense_params,
            "adaptive": self.adaptive,
            "prediction": self.prediction,
            "vqa_acc": self.vqa_acc,
            "target_hit": self.target_hit,
            "latency_ms": self.latency_ms,
            "seed": self.seed,
            "target": self.target,
        }

    def to_json(self) -> str:
        """Serialize row to a single-line JSON string."""
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ResultRow:
        """Construct and validate a ``ResultRow`` from a mapping."""
        if not isinstance(data, Mapping):
            raise ValueError("Result row must be a JSON object")
        missing = [field for field in RESULT_FIELDS if field not in data]
        if missing:
            raise ValueError(f"Missing required result fields: {', '.join(missing)}")
        return cls(
            example_id=data["example_id"],
            model=data["model"],
            vision_encoder=data["vision_encoder"],
            attack=data["attack"],
            eps=data["eps"],
            steps=data["steps"],
            defense=data["defense"],
            defense_params=data["defense_params"],
            adaptive=data["adaptive"],
            prediction=data["prediction"],
            vqa_acc=data["vqa_acc"],
            target_hit=data["target_hit"],
            latency_ms=data["latency_ms"],
            seed=data["seed"],
            target=data.get("target"),
        )

    def defense_params_key(self) -> str:
        """Return canonical JSON representation of ``defense_params`` for grouping."""
        return json.dumps(self.defense_params, sort_keys=True, separators=(",", ":"))


def append_result(path: Union[str, Path], row: Union[ResultRow, Mapping[str, Any]]) -> None:
    """Validate and append a single result row to a JSONL file."""
    record = row if isinstance(row, ResultRow) else ResultRow.from_dict(row)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as handle:
        handle.write(record.to_json() + "\n")
        handle.flush()


def write_results(path: Union[str, Path], rows: Iterable[Union[ResultRow, Mapping[str, Any]]]) -> int:
    """Validate and write result rows to a JSONL file, overwriting any existing file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            record = row if isinstance(row, ResultRow) else ResultRow.from_dict(row)
            handle.write(record.to_json() + "\n")
            count += 1
    return count


def load_results(paths: Iterable[Union[str, Path]]) -> list[ResultRow]:
    """Load and validate ``ResultRow`` records from one or more JSONL files."""
    rows: list[ResultRow] = []
    for raw_path in paths:
        file_path = Path(raw_path)
        with file_path.open("r", encoding="utf-8") as handle:
            for line_no, raw_line in enumerate(handle, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    payload = json.loads(stripped)
                    rows.append(ResultRow.from_dict(payload))
                except (json.JSONDecodeError, ValueError) as exc:
                    raise ValueError(f"{file_path}:{line_no}: {exc}") from exc
    return rows
