from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import gc
from itertools import product
import os
from pathlib import Path
import subprocess
import sys
from threading import Event
from unittest.mock import Mock
import weakref

from aiocache import SimpleMemoryCache
from fastapi.testclient import TestClient
from knuclebones_ai_play import NumpyV1Model, NumpyV2Model
from knuclebones_core import Config
import numpy as np
import pytest

import main
from opponent_ids import OpponentId


CONFIG = {"field_columns": 3, "field_rows": 3, "dice_sides": 6}
RECTANGLE = Config(field_columns=2, field_rows=3, dice_sides=2)
EMPTY = "***.***.***"
WEB_CONFIGS = tuple(
    Config(columns, rows, sides)
    for columns, rows, sides in product(range(1, 4), range(1, 4), range(2, 7))
    if (columns, rows) != (1, 1)
)


def move_params(**kwargs):
    return {**CONFIG, "dice": 6, "field1": EMPTY, "field2": EMPTY, "model": int(OpponentId.REINFORCE_V1), **kwargs}


@pytest.fixture(autouse=True)
def isolated_model_environment(monkeypatch):
    for name in (
        "REINFORCE_V1_MODEL_PATH", "REINFORCE_V2_MODEL_PATH", "NPZ_MODEL_CACHE_TTL_SECONDS", "OPTIMAL_VALUES_PATH",
    ):
        monkeypatch.delenv(name, raising=False)


def test_npz_opponents_are_hidden_when_unconfigured_and_other_modes_work(monkeypatch):
    loader = Mock(side_effect=AssertionError("No archive should be read"))
    monkeypatch.setattr(NumpyV1Model, "from_npz", loader)
    monkeypatch.setattr(NumpyV2Model, "from_npz", loader)
    field = asdict(RECTANGLE)
    params = move_params(**field, dice=2, field1="***.***", field2="***.***")
    with TestClient(main.app) as client:
        options = client.get("/get_field_opponents", params=field)
        assert options.status_code == 200
        assert options.json() == {
            "algorithms": [
                {"interface_title": "Крайний левый столбец", "value": 1},
                {"interface_title": "Крайний правый столбец", "value": 2},
                {"interface_title": "Случайный ход", "value": 3},
                {"interface_title": "Жадный алгоритм", "value": 6},
            ],
            "ai": [],
        }
        assert client.get("/make_ai_move", params=params).status_code == 400
        assert client.get("/make_ai_move", params={**params, "model": 5}).status_code == 400
        for opponent in (1, 2, 3):
            assert client.get("/make_ai_move", params={**params, "model": opponent}).status_code == 200
    loader.assert_not_called()


@pytest.mark.parametrize(
    "config",
    WEB_CONFIGS,
    ids=lambda config: f"{config.field_columns}x{config.field_rows}-d{config.dice_sides}",
)
def test_all_opponents_are_available_on_every_web_config(config, npz_factory, v2_npz_factory, monkeypatch):
    monkeypatch.setenv("REINFORCE_V1_MODEL_PATH", str(npz_factory(WEB_CONFIGS)))
    monkeypatch.setenv("REINFORCE_V2_MODEL_PATH", str(v2_npz_factory(WEB_CONFIGS)))
    field = asdict(config)
    dice = config.dice_sides
    empty_columns = ["*" * config.field_rows] * config.field_columns
    empty_field = ".".join(empty_columns)
    played_column = f"{dice}{'*' * (config.field_rows - 1)}"
    legal_fields = [
        ".".join(empty_columns[:column] + [played_column] + empty_columns[column + 1:])
        for column in range(config.field_columns)
    ]

    with TestClient(main.app) as client:
        options = client.get("/get_field_opponents", params=field)
        assert options.status_code == 200, options.text
        assert [option["value"] for option in options.json()["algorithms"]] == [1, 2, 3, 6]
        assert [option["value"] for option in options.json()["ai"]] == [4, 5]
        for opponent in (option["value"] for group in options.json().values() for option in group):
            response = client.get(
                "/make_ai_move",
                params=move_params(**field, dice=dice, field1=empty_field, field2=empty_field, model=opponent),
            )
            assert response.status_code == 200, (opponent, response.text)
            own, other = response.json()["fields"]
            assert own in legal_fields
            assert other == empty_field


def test_startup_listing_and_non_v1_moves_do_not_load_weights(npz_factory, monkeypatch):
    path = npz_factory()
    monkeypatch.setenv("REINFORCE_V1_MODEL_PATH", str(path))
    loader = Mock(side_effect=AssertionError("Weights should not be loaded"))
    metadata_reader = Mock(wraps=NumpyV1Model.read_metadata)
    monkeypatch.setattr(NumpyV1Model, "from_npz", loader)
    monkeypatch.setattr(NumpyV1Model, "read_metadata", metadata_reader)
    with TestClient(main.app) as client:
        for opponent in (1, 2, 3):
            assert client.get("/make_ai_move", params=move_params(model=opponent)).status_code == 200
        metadata_reader.assert_not_called()
        for _ in range(3):
            options = client.get("/get_field_opponents", params=CONFIG).json()
            assert [option["value"] for option in options["ai"]] == [4]
        metadata_reader.assert_called_with(path)
    loader.assert_not_called()


def test_square_and_rectangular_d2_moves_share_one_load_and_keep_response_contract(npz_factory, monkeypatch):
    path = npz_factory((Config(**CONFIG), RECTANGLE), preferred_column=1)
    monkeypatch.setenv("REINFORCE_V1_MODEL_PATH", str(path))
    loader = Mock(wraps=NumpyV1Model.from_npz)
    monkeypatch.setattr(NumpyV1Model, "from_npz", loader)
    with TestClient(main.app) as client:
        for _ in range(3):
            response = client.get("/make_ai_move", params=move_params())
            assert response.status_code == 200, response.text
            assert response.json() == {
                "fields": ["***.6**.***", EMPTY],
                "scores": [[0, 6, 0], [0, 0, 0]],
                "available_moves": [0, 1, 2],
                "winner": None,
            }
        field = asdict(RECTANGLE)
        options = client.get("/get_field_opponents", params=field).json()
        assert options["ai"] == [{"interface_title": "Нейросеть, версия 1", "value": 4}]
        response = client.get("/make_ai_move", params=move_params(**field, dice=2, field1="1**.111", field2="2**.***"))
        assert response.status_code == 200, response.text
        assert response.json() == {
            "fields": ["12*.111", "***.***"],
            "scores": [[3, 9], [0, 0]],
            "available_moves": [0, 1],
            "winner": None,
        }
        loader.assert_called_once_with(path)


def test_both_model_opponents_are_listed_and_play_on_supported_fields(npz_factory, v2_npz_factory, monkeypatch):
    monkeypatch.setenv("REINFORCE_V1_MODEL_PATH", str(npz_factory(preferred_column=1)))
    v2_path = v2_npz_factory((Config(**CONFIG), RECTANGLE))
    monkeypatch.setenv("REINFORCE_V2_MODEL_PATH", str(v2_path))
    loader = Mock(wraps=NumpyV2Model.from_npz)
    monkeypatch.setattr(NumpyV2Model, "from_npz", loader)

    with TestClient(main.app) as client:
        options = client.get("/get_field_opponents", params=CONFIG).json()
        assert options["ai"] == [
            {"interface_title": "Нейросеть, версия 1", "value": 4},
            {"interface_title": "Нейросеть, версия 2", "value": 5},
        ]
        loader.assert_not_called()
        v1_move = client.get("/make_ai_move", params=move_params())
        assert v1_move.status_code == 200, v1_move.text
        assert v1_move.json()["fields"] == ["***.6**.***", EMPTY]
        loader.assert_not_called()

        v2_move = client.get("/make_ai_move", params=move_params(model=5, field1="111.***.111"))
        assert v2_move.status_code == 200, v2_move.text
        assert v2_move.json() == {
            "fields": ["111.6**.111", EMPTY],
            "scores": [[9, 6, 9], [0, 0, 0]],
            "available_moves": [0, 1, 2],
            "winner": None,
        }
        rectangle = asdict(RECTANGLE)
        options = client.get("/get_field_opponents", params=rectangle).json()
        assert options["ai"] == [{"interface_title": "Нейросеть, версия 2", "value": 5}]
        params = move_params(**rectangle, dice=2, field1="1**.111", field2="2**.***")
        assert client.get("/make_ai_move", params=params).status_code == 400
        v2_move = client.get("/make_ai_move", params={**params, "model": 5})
        assert v2_move.status_code == 200, v2_move.text
        assert v2_move.json()["fields"] == ["12*.111", "***.***"]
        loader.assert_called_once_with(v2_path)


def test_only_moves_using_each_model_refresh_its_idle_ttl(npz_factory, v2_npz_factory, monkeypatch):
    monkeypatch.setenv("REINFORCE_V1_MODEL_PATH", str(npz_factory()))
    monkeypatch.setenv("REINFORCE_V2_MODEL_PATH", str(v2_npz_factory()))
    original_set = SimpleMemoryCache.set
    writes = []

    async def set_model(cache, key, model):
        writes.append(key)
        return await original_set(cache, key, model)

    monkeypatch.setattr(SimpleMemoryCache, "set", set_model)
    v1, v2 = OpponentId.REINFORCE_V1, OpponentId.REINFORCE_V2
    with TestClient(main.app) as client:
        assert client.get("/make_ai_move", params=move_params()).status_code == 200
        assert client.get("/make_ai_move", params=move_params(model=5)).status_code == 200
        assert writes == [v1, v2]
        assert client.get("/get_field_opponents", params=CONFIG).status_code == 200
        assert client.get("/make_ai_move", params=move_params(model=1)).status_code == 200
        assert client.get("/make_ai_move", params=move_params(field1="111.111.111")).status_code == 200
        assert writes == [v1, v2]
        assert client.get("/make_ai_move", params=move_params()).status_code == 200
        assert writes == [v1, v2, v1]


def test_unsupported_model_config_and_invalid_requests_do_not_load_model(npz_factory, monkeypatch):
    monkeypatch.setenv("REINFORCE_V1_MODEL_PATH", str(npz_factory()))
    loader = Mock(side_effect=AssertionError("Request must fail before loading"))
    monkeypatch.setattr(NumpyV1Model, "from_npz", loader)
    with TestClient(main.app) as client:
        field = {"field_columns": 2, "field_rows": 2, "dice_sides": 6}
        options = client.get("/get_field_opponents", params=field).json()
        assert all(option["value"] != 4 for option in options["ai"])
        assert client.get("/make_ai_move", params=move_params(**field, field1="**.**", field2="**.**")).status_code == 400
        assert client.get("/make_ai_move", params=move_params(model=999)).status_code == 400
        for invalid in ({"dice": 0}, {"dice": 7}, {"field1": "invalid"}):
            assert client.get("/make_ai_move", params=move_params(**invalid)).status_code == 422
    loader.assert_not_called()


def test_finished_game_needs_no_weights(npz_factory, monkeypatch):
    monkeypatch.setenv("REINFORCE_V1_MODEL_PATH", str(npz_factory()))
    loader = Mock(side_effect=AssertionError("Finished game must not load weights"))
    monkeypatch.setattr(NumpyV1Model, "from_npz", loader)
    with TestClient(main.app) as client:
        response = client.get("/make_ai_move", params=move_params(field1="111.111.111"))
        assert response.status_code == 200
        assert response.json()["winner"] is not None
        assert response.json()["fields"] == ["111.111.111", EMPTY]
    loader.assert_not_called()


@pytest.mark.parametrize("problem", ["missing", "corrupt"])
def test_unavailable_archives_return_503_without_breaking_other_opponents(tmp_path, npz_factory, monkeypatch, problem):
    path = tmp_path / "unavailable.npz"
    if problem == "corrupt":
        path.write_bytes(b"broken archive")
    monkeypatch.setenv("REINFORCE_V1_MODEL_PATH", str(path))
    with TestClient(main.app) as client:
        assert client.get("/get_field_opponents", params=CONFIG).json()["ai"] == []
        assert client.get("/make_ai_move", params=move_params()).status_code == 503
        path.write_bytes(npz_factory().read_bytes())
        assert [item["value"] for item in client.get("/get_field_opponents", params=CONFIG).json()["ai"]] == [4]
        assert client.get("/make_ai_move", params=move_params()).status_code == 200
        assert client.get("/make_ai_move", params=move_params(model=1)).status_code == 200


def test_v2_model_path_can_be_fixed_after_wrong_archive(tmp_path, npz_factory, v2_npz_factory, monkeypatch):
    path = tmp_path / "v2.npz"
    path.write_bytes(npz_factory().read_bytes())
    monkeypatch.setenv("REINFORCE_V2_MODEL_PATH", str(path))
    with TestClient(main.app) as client:
        assert client.get("/get_field_opponents", params=CONFIG).json()["ai"] == []
        wrong_archive = client.get("/make_ai_move", params=move_params(model=5))
        assert wrong_archive.status_code == 503
        assert wrong_archive.json()["detail"] == "REINFORCE V2 model could not be loaded"
        path.write_bytes(v2_npz_factory().read_bytes())
        assert [item["value"] for item in client.get("/get_field_opponents", params=CONFIG).json()["ai"]] == [5]
        assert client.get("/make_ai_move", params=move_params(model=5)).status_code == 200
        params = move_params(**asdict(RECTANGLE), dice=2, field1="***.***", field2="***.***", model=5)
        assert client.get("/make_ai_move", params=params).status_code == 400


@pytest.mark.parametrize(("opponent", "factory"), [
    (OpponentId.REINFORCE_V1, "npz_factory"),
    (OpponentId.REINFORCE_V2, "v2_npz_factory"),
])
def test_valid_metadata_still_lists_model_when_weights_fail_to_load(opponent, factory, request, monkeypatch):
    path = request.getfixturevalue(factory)()
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    arrays["weight_0"] = np.zeros((1, 1), dtype=np.float32)
    np.savez_compressed(path, **arrays)
    monkeypatch.setenv(f"{opponent.name}_MODEL_PATH", str(path))
    with TestClient(main.app) as client:
        options = client.get("/get_field_opponents", params=CONFIG).json()
        assert [option["value"] for option in options["ai"]] == [opponent]
        assert client.get("/make_ai_move", params=move_params(model=int(opponent))).status_code == 503


def test_parallel_first_http_moves_load_once_and_do_not_block_listing(npz_factory, monkeypatch):
    path = npz_factory(preferred_column=0)
    monkeypatch.setenv("REINFORCE_V1_MODEL_PATH", str(path))
    original = NumpyV1Model.from_npz
    started, release = Event(), Event()
    calls = []

    def load(path):
        calls.append(path)
        started.set()
        assert release.wait(5), "The event loop was blocked during model loading"
        return original(path)

    monkeypatch.setattr(NumpyV1Model, "from_npz", load)
    with TestClient(main.app) as client, ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(client.get, "/make_ai_move", params=move_params()) for _ in range(6)]
        try:
            assert started.wait(5)
            assert client.get("/get_field_opponents", params=CONFIG).status_code == 200
            assert client.get("/make_ai_move", params=move_params(model=2)).status_code == 200
        finally:
            release.set()
        responses = [future.result(timeout=10) for future in futures]
    assert all(response.status_code == 200 for response in responses)
    assert len(calls) == 1


def test_lifespan_shutdown_releases_cache(npz_factory, monkeypatch):
    monkeypatch.setenv("REINFORCE_V1_MODEL_PATH", str(npz_factory()))
    original = NumpyV1Model.from_npz
    loaded = []

    def load(path):
        model = original(path)
        loaded.append(weakref.ref(model))
        return model

    monkeypatch.setattr(NumpyV1Model, "from_npz", load)
    with TestClient(main.app) as client:
        assert client.get("/make_ai_move", params=move_params()).status_code == 200
        reference, = loaded
        assert reference() is not None
    gc.collect()
    assert reference() is None
    assert not hasattr(main.app.state, "model_cache")


def test_server_inference_does_not_import_training_or_heavy_frameworks(npz_factory):
    path = npz_factory(preferred_column=0)
    root = Path(__file__).resolve().parents[1]
    script = """
import importlib.abc
import sys

class BlockTrainingDependencies(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'tensorflow', 'icecream', 'ai_models'}:
            raise ImportError('Unexpected training dependency: ' + fullname)

sys.meta_path.insert(0, BlockTrainingDependencies())
from fastapi.testclient import TestClient
from main import app
with TestClient(app) as client:
    response = client.get('/make_ai_move', params={
        'field_columns': 3, 'field_rows': 3, 'dice_sides': 6,
        'dice': 6, 'field1': '***.***.***', 'field2': '***.***.***', 'model': 4,
    })
    assert response.status_code == 200, response.text
assert not {'torch', 'tensorflow', 'icecream', 'ai_models'} & sys.modules.keys()
print('NPZ server inference without training dependencies: OK')
"""
    result = subprocess.run(
        [sys.executable, "-c", script], cwd=root, capture_output=True, text=True, timeout=30,
        env={**os.environ, "REINFORCE_V1_MODEL_PATH": str(path)},
    )
    assert result.returncode == 0, result.stderr
    assert "inference without training dependencies: OK" in result.stdout
