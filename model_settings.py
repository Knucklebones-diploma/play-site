from collections.abc import Mapping
from dataclasses import dataclass
import math
import os
from pathlib import Path
from typing import Self

from knuclebones_core import Config

from model_cache import ModelKey
from opponent_ids import OpponentId


@dataclass(frozen=True)
class ModelSettings:
    model_paths: Mapping[ModelKey, Path]
    ttl_seconds: float

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> Self:
        environ = os.environ if environ is None else environ
        model_paths = {}
        path = environ.get("REINFORCE_V1_MODEL_PATH", "").strip()
        if path:
            configured_path = Path(path).expanduser()
            if not configured_path.is_absolute():
                configured_path = Path(__file__).resolve().parent / configured_path
            model_paths[(OpponentId.REINFORCE_V1, Config(3, 3, 6))] = configured_path

        ttl_key = "NPZ_MODEL_CACHE_TTL_SECONDS"
        try:
            ttl_seconds = float(environ.get(ttl_key, "300"))
        except ValueError as error:
            raise ValueError(f"{ttl_key} must be a finite positive number of seconds") from error
        if not math.isfinite(ttl_seconds) or ttl_seconds <= 0:
            raise ValueError(f"{ttl_key} must be a finite positive number of seconds")
        return cls(model_paths=model_paths, ttl_seconds=ttl_seconds)
