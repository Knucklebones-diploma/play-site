"""Lazy storage for server-configured NPZ models."""

from asyncio import Lock
from collections.abc import Callable, Mapping
from dataclasses import asdict
import math
from pathlib import Path
from zipfile import BadZipFile
from zlib import error as ZlibError

from aiocache import SimpleMemoryCache
from knuclebones_ai_play import NumpyV1Model, NumpyV2Model
from knuclebones_core import Config
from starlette.concurrency import run_in_threadpool

from opponent_ids import OpponentId


LOAD_ERRORS = (OSError, ValueError, TypeError, EOFError, BadZipFile, ZlibError)
NPZ_MODEL_TYPES = {
    OpponentId.REINFORCE_V1: NumpyV1Model,
    OpponentId.REINFORCE_V2: NumpyV2Model,
}

NpzModel = NumpyV1Model | NumpyV2Model


class ModelUnavailableError(RuntimeError):
    pass


class UnsupportedModelConfigError(ValueError):
    pass


class NpzModelCache:
    def __init__(
        self, model_paths: Mapping[OpponentId, Path], *, ttl: float = 300,
        loader: Callable[[Path], NpzModel] | None = None,
    ):
        if not math.isfinite(ttl) or ttl <= 0:
            raise ValueError("Model cache TTL must be finite and positive")
        self._paths = {key: Path(path) for key, path in model_paths.items()}
        self._cache = SimpleMemoryCache(ttl=ttl, timeout=None)
        self._loader = loader
        self._locks = {key: Lock() for key in self._paths}

    async def supports(self, opponent: OpponentId, config: Config) -> bool:
        model_type = NPZ_MODEL_TYPES.get(opponent)
        if opponent not in self._paths or model_type is None:
            return False
        config_dict = asdict(config)
        # A cache read never renews the TTL. Use the loaded version until it expires.
        model = await self._cache.get(opponent)
        if model is not None:
            return model.supports_config(config_dict)
        try:
            metadata = await run_in_threadpool(model_type.read_metadata, self._paths[opponent])
        except LOAD_ERRORS as error:
            title = opponent.name.replace("_", " ")
            raise ModelUnavailableError(f"{title} model could not be loaded") from error
        return config_dict in metadata["supported_configs"]

    async def get(self, opponent: OpponentId, config: Config) -> NpzModel:
        title = opponent.name.replace("_", " ")
        loader = self._loader
        model_type = NPZ_MODEL_TYPES.get(opponent)
        if loader is None and model_type is not None:
            loader = model_type.from_npz
        if opponent not in self._paths or loader is None:
            raise ModelUnavailableError(f"{title} is not configured")
        async with self._locks[opponent]:
            model = await self._cache.get(opponent)
            if model is None:
                try:
                    model = await run_in_threadpool(loader, self._paths[opponent])
                except LOAD_ERRORS as error:
                    raise ModelUnavailableError(f"{title} model could not be loaded") from error
            # The archive may have been replaced since the metadata check.
            if not model.supports_config(asdict(config)):
                raise UnsupportedModelConfigError(f"{title} model does not support this field configuration")
            # Setting the entry restarts aiocache's expiry timer on every use.
            await self._cache.set(opponent, model)
            return model

    async def close(self) -> None:
        # Deleting individual keys cancels their pending timers in aiocache 0.12.3.
        for key in self._paths:
            await self._cache.delete(key)
        await self._cache.close()
