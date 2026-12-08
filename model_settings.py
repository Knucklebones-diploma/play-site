from collections.abc import Mapping
from dataclasses import dataclass
import math
import os
from pathlib import Path
from typing import Self

from opponent_ids import OpponentId


def _configured_path(environ: Mapping[str, str], key: str) -> Path | None:
    path = environ.get(key, "").strip()
    if not path:
        return None
    configured = Path(path).expanduser()
    return Path(__file__).resolve().parent / configured


@dataclass(frozen=True)
class ModelSettings:
    model_paths: Mapping[OpponentId, Path]
    ttl_seconds: float
    optimal_values_path: Path | None = None

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> Self:
        environ = os.environ if environ is None else environ
        model_paths = {}
        for opponent in (OpponentId.REINFORCE_V1, OpponentId.REINFORCE_V2):
            path = _configured_path(environ, f"{opponent.name}_MODEL_PATH")
            if path is not None:
                model_paths[opponent] = path

        ttl_key = "NPZ_MODEL_CACHE_TTL_SECONDS"
        try:
            ttl_seconds = float(environ.get(ttl_key, "300"))
        except ValueError as error:
            raise ValueError(f"{ttl_key} must be a finite positive number of seconds") from error
        if not math.isfinite(ttl_seconds) or ttl_seconds <= 0:
            raise ValueError(f"{ttl_key} must be a finite positive number of seconds")
        return cls(
            model_paths=model_paths,
            ttl_seconds=ttl_seconds,
            optimal_values_path=_configured_path(environ, "OPTIMAL_VALUES_PATH"),
        )
