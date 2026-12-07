"""Lazy storage for server-configured NPZ models."""

from asyncio import Lock
from collections.abc import Callable, Mapping
from dataclasses import asdict
import math
from pathlib import Path
from zipfile import BadZipFile

from aiocache import SimpleMemoryCache
from knuclebones_core import Config
from starlette.concurrency import run_in_threadpool

from numpy_model import NumpyV1Model
from opponent_ids import OpponentId


ModelKey = tuple[OpponentId, Config]


class ModelUnavailableError(RuntimeError):
    pass


class NpzModelCache:
    def __init__(
        self, model_paths: Mapping[ModelKey, Path], *, ttl: float = 300,
        loader: Callable[[Path], NumpyV1Model] | None = None,
    ):
        if not math.isfinite(ttl) or ttl <= 0:
            raise ValueError("Model cache TTL must be finite and positive")
        self._paths = {key: Path(path) for key, path in model_paths.items()}
        self._cache = SimpleMemoryCache(ttl=ttl, timeout=None)
        self._loader = NumpyV1Model.from_npz if loader is None else loader
        self._locks = {key: Lock() for key in self._paths}

    def is_configured(self, key: ModelKey) -> bool:
        # Listing opponents must not inspect archives or extend their idle TTL.
        return key in self._paths

    async def get(self, key: ModelKey) -> NumpyV1Model:
        if not self.is_configured(key):
            raise ModelUnavailableError("REINFORCE V1 is not configured for this field")
        async with self._locks[key]:
            model = await self._cache.get(key)
            if model is None:
                try:
                    model = await run_in_threadpool(self._loader, self._paths[key])
                except (OSError, ValueError, TypeError, EOFError, BadZipFile) as error:
                    raise ModelUnavailableError("REINFORCE V1 model could not be loaded") from error
                if dict(model.game_config) != asdict(key[1]):
                    raise ModelUnavailableError("REINFORCE V1 model does not match the field configuration")
            # Setting the entry restarts aiocache's expiry timer on every use.
            await self._cache.set(key, model)
            return model

    async def close(self) -> None:
        # Deleting individual keys cancels their pending timers in aiocache 0.12.3.
        for key in self._paths:
            await self._cache.delete(key)
        await self._cache.close()
