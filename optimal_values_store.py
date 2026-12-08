from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import logging
import math
from os import scandir
from pathlib import Path
import re
from threading import Condition, Event, Timer
from time import monotonic

from knuclebones_core import Config
from knuclebones_utils import PositionValues, open_values, read_values_metadata
from starlette.concurrency import run_in_threadpool

from model_cache import ModelUnavailableError, UnsupportedModelConfigError


logger = logging.getLogger(__name__)
_MODEL_FILENAME = re.compile(r"graph-([1-9][0-9]*)x([1-9][0-9]*)-d([1-6])\.values\.bin")


def _discover_model_paths(directory: Path) -> dict[Config, Path]:
    paths: dict[Config, Path] = {}
    with scandir(directory) as entries:
        for entry in entries:
            match = _MODEL_FILENAME.fullmatch(entry.name)
            if match is None or not entry.is_file():
                continue
            columns, rows, dice_sides = map(int, match.groups())
            paths[Config(columns, rows, dice_sides)] = directory / entry.name
    return paths


@dataclass
class _OpenTable:
    values: PositionValues
    mapping: ExitStack
    users: int = 0
    idle_until: float = 0.0
    timer: Timer | None = None


class _TableSource:
    def __init__(self, path: Path):
        self.path = path
        self.idle = Condition()
        self.cached: _OpenTable | None = None


class OptimalValuesStore:
    """Index available tables at startup and close opened tables after idle time."""

    def __init__(self, path: Path | None, *, ttl_seconds: float = 180):
        if not math.isfinite(ttl_seconds) or ttl_seconds <= 0:
            raise ValueError("Optimal model TTL must be finite and positive")
        self._ttl = ttl_seconds
        self._sources: dict[Config, _TableSource] = {}
        self._single_file: _TableSource | None = None
        self._closed = Event()
        if path is None:
            return
        try:
            self._sources = {
                config: _TableSource(file_path) for config, file_path in _discover_model_paths(path).items()
            }
        except NotADirectoryError:
            self._single_file = _TableSource(path)
        except FileNotFoundError:
            # Preserve retries for a separately configured file that has yet to be copied.
            if path.suffix == ".bin":
                self._single_file = _TableSource(path)
        except OSError as error:
            logger.warning("Could not scan optimal model directory %s: %s", path, error)

    async def supports(self, config: Config) -> bool:
        if self._single_file is None:
            return config in self._sources
        cached = self._single_file.cached
        if cached is not None:
            return cached.values.config == config
        try:
            metadata = await run_in_threadpool(read_values_metadata, self._single_file.path)
        except (OSError, ValueError) as error:
            raise ModelUnavailableError("Optimal position values could not be loaded") from error
        return metadata.config == config

    @contextmanager
    def use(self, config: Config) -> Iterator[PositionValues]:
        source = self._sources.get(config, self._single_file)
        if source is None:
            raise UnsupportedModelConfigError("Optimal position values do not support this field configuration")
        with source.idle:
            if self._closed.is_set():
                raise ModelUnavailableError("Optimal position values store is closed")
            cached = source.cached
            if cached is not None and cached.users == 0 and cached.idle_until <= monotonic():
                self._evict(source, cached)
                cached = None
            if cached is None:
                cached = self._open(source.path, config)
                source.cached = cached
            if cached.values.config != config:
                raise UnsupportedModelConfigError("Optimal position values do not support this field configuration")
            cached.users += 1
        try:
            yield cached.values
        finally:
            with source.idle:
                cached.users -= 1
                if cached.users == 0:
                    cached.idle_until = monotonic() + self._ttl
                    source.idle.notify_all()
                    if cached.timer is None and not self._closed.is_set():
                        self._schedule_expiry(source, cached, self._ttl)

    @staticmethod
    def _open(path: Path, config: Config) -> _OpenTable:
        with ExitStack() as mapping:
            try:
                values = mapping.enter_context(open_values(path))
            except (OSError, ValueError) as error:
                raise ModelUnavailableError("Optimal position values could not be loaded") from error
            if values.config != config:
                raise ModelUnavailableError("Optimal position values do not match the requested field configuration")
            return _OpenTable(values, mapping.pop_all())

    def _schedule_expiry(self, source: _TableSource, cached: _OpenTable, delay: float) -> None:
        timer = Timer(delay, self._expire, args=(source, cached))
        timer.daemon = True
        timer.start()
        cached.timer = timer

    def _expire(self, source: _TableSource, cached: _OpenTable) -> None:
        with source.idle:
            if source.cached is not cached or self._closed.is_set():
                return
            cached.timer = None
            if cached.users:
                return
            # A move may have extended the deadline while this timer was pending.
            remaining = cached.idle_until - monotonic()
            if remaining > 0:
                self._schedule_expiry(source, cached, remaining)
            else:
                self._evict(source, cached)

    @staticmethod
    def _evict(source: _TableSource, cached: _OpenTable) -> None:
        if cached.timer is not None:
            cached.timer.cancel()
            cached.timer = None
        source.cached = None
        cached.mapping.close()

    def close(self) -> None:
        self._closed.set()
        sources = list(self._sources.values())
        if self._single_file is not None:
            sources.append(self._single_file)
        with ExitStack() as cleanup:
            for source in sources:
                cleanup.callback(self._close_source, source)

    def _close_source(self, source: _TableSource) -> None:
        with source.idle:
            source.idle.wait_for(lambda: source.cached is None or source.cached.users == 0)
            if source.cached is not None:
                self._evict(source, source.cached)
