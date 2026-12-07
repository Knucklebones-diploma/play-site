import asyncio
from pathlib import Path
from threading import Event
from unittest.mock import Mock
import weakref

from knuclebones_ai_play import NumpyV1Model, NumpyV2Model
from knuclebones_core import Config
import pytest

from model_cache import ModelUnavailableError, NpzModelCache, UnsupportedModelConfigError
from opponent_ids import OpponentId


CONFIG = Config(3, 3, 6)
RECTANGLE = Config(2, 3, 2)
KEY = OpponentId.REINFORCE_V1


def test_support_checks_read_metadata_without_loading_model(npz_factory):
    async def run():
        loader = Mock()
        cache = NpzModelCache({KEY: npz_factory((CONFIG, RECTANGLE))}, loader=loader)
        try:
            assert await cache.supports(KEY, CONFIG)
            assert await cache.supports(KEY, RECTANGLE)
            assert not await cache.supports(KEY, Config(2, 2, 6))
            assert not await cache.supports(OpponentId.RANDOM_MOVER, CONFIG)
            loader.assert_not_called()
        finally:
            await cache.close()

    asyncio.run(run())


def test_hits_renew_timer_and_shutdown_cancels_it(model_factory, monkeypatch):
    async def run():
        ttl = 300
        loop = asyncio.get_running_loop()
        original = loop.call_later
        timers = []

        def call_later(delay, callback, *args, **kwargs):
            handle = original(delay, callback, *args, **kwargs)
            if delay == ttl:
                timers.append(handle)
            return handle

        monkeypatch.setattr(loop, "call_later", call_later)
        loader = Mock(side_effect=lambda _: model_factory((CONFIG, RECTANGLE)))
        cache = NpzModelCache({KEY: Path("model.npz")}, ttl=ttl, loader=loader)
        try:
            model = await cache.get(KEY, CONFIG)
            assert await cache.supports(KEY, RECTANGLE)
            assert await cache.get(KEY, RECTANGLE) is model
            loader.assert_called_once()
            first, renewed = timers
            assert first.cancelled()
            assert not renewed.cancelled()
        finally:
            await cache.close()
        assert renewed.cancelled()

    asyncio.run(run())


def test_idle_timer_releases_model_without_requests_and_next_access_reloads(model_factory):
    async def run():
        loader = Mock(side_effect=lambda _: model_factory())
        cache = NpzModelCache({KEY: Path("model.npz")}, ttl=0.02, loader=loader)
        expired = asyncio.Event()
        try:
            model = await cache.get(KEY, CONFIG)
            reference = weakref.ref(model, lambda _: expired.set())
            del model
            await asyncio.wait_for(expired.wait(), timeout=5)
            assert reference() is None
            loader.assert_called_once()
            assert isinstance(await cache.get(KEY, CONFIG), NumpyV1Model)
            assert loader.call_count == 2
        finally:
            await cache.close()

    asyncio.run(run())


def test_models_on_same_field_have_distinct_keys(npz_factory, v2_npz_factory):
    async def run():
        v2_key = OpponentId.REINFORCE_V2
        cache = NpzModelCache({KEY: npz_factory(), v2_key: v2_npz_factory((CONFIG, RECTANGLE))})
        try:
            first = await cache.get(KEY, CONFIG)
            second = await cache.get(v2_key, CONFIG)
            assert isinstance(first, NumpyV1Model)
            assert isinstance(second, NumpyV2Model)
            assert not await cache.supports(KEY, RECTANGLE)
            assert await cache.supports(v2_key, RECTANGLE)
            assert await cache.get(KEY, CONFIG) is first
            assert await cache.get(v2_key, RECTANGLE) is second
        finally:
            await cache.close()

    asyncio.run(run())


def test_concurrent_first_requests_load_once(model_factory):
    started, release = Event(), Event()
    calls = []

    def load(path):
        calls.append(path)
        started.set()
        assert release.wait(5), "Test did not release the loader"
        return model_factory((CONFIG, RECTANGLE))

    async def run():
        cache = NpzModelCache({KEY: Path("model.npz")}, loader=load)
        try:
            requests = [asyncio.create_task(cache.get(KEY, config)) for config in (CONFIG, RECTANGLE) * 4]
            try:
                assert await asyncio.to_thread(started.wait, 5)
            finally:
                release.set()
            return await asyncio.gather(*requests)
        finally:
            await cache.close()

    models = asyncio.run(run())
    assert len(calls) == 1
    assert all(model is models[0] for model in models)


def test_missing_configuration_and_load_errors_are_not_cached(tmp_path, npz_factory):
    async def run():
        with pytest.raises(ModelUnavailableError, match="not configured"):
            await NpzModelCache({}).get(KEY, CONFIG)
        path = tmp_path / "later.npz"
        cache = NpzModelCache({KEY: path})
        try:
            with pytest.raises(ModelUnavailableError, match="could not be loaded"):
                await cache.get(KEY, CONFIG)
            path.write_bytes(b"broken archive")
            with pytest.raises(ModelUnavailableError, match="could not be loaded"):
                await cache.get(KEY, CONFIG)
            path.write_bytes(npz_factory((RECTANGLE,)).read_bytes())
            with pytest.raises(UnsupportedModelConfigError, match="does not support"):
                await cache.get(KEY, CONFIG)
            path.write_bytes(npz_factory().read_bytes())
            assert isinstance(await cache.get(KEY, CONFIG), NumpyV1Model)
        finally:
            await cache.close()

    asyncio.run(run())


@pytest.mark.parametrize("ttl", [0, -1, float("nan"), float("inf")])
def test_invalid_ttl_is_rejected(ttl):
    with pytest.raises(ValueError, match="TTL"):
        NpzModelCache({}, ttl=ttl)
