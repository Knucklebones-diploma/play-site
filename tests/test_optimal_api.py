from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict
from functools import partial
from struct import pack
from threading import Event
from unittest.mock import Mock

from fastapi.testclient import TestClient
from knuclebones_core import Config, PlayerField
from knuclebones_utils import open_values
from knuclebones_utils.position_values import pack_values_header
from knucklebones_hash_utils import PositionIndex
import pytest

import main
import optimal_values_store
from opponent_ids import OpponentId


CONFIG = Config(2, 2, 2)
OTHER_CONFIG = Config(1, 2, 6)
FIELD = asdict(CONFIG)
MOVE = {**FIELD, "dice": 1, "field1": "2*.**", "field2": "1*.11", "model": OpponentId.OPTIMAL}
OTHER_MOVE = {**MOVE, **asdict(OTHER_CONFIG), "field1": "**", "field2": "**"}


@pytest.fixture
def table_bytes():
    index = PositionIndex(CONFIG)
    values = [0.0] * index.count
    for mover, opponent, value in [("**.11", "21.**", 11 / 48), ("1*.**", "2*.1*", -3 / 32)]:
        position = index.index_of(PlayerField.from_str(mover, CONFIG), PlayerField.from_str(opponent, CONFIG))
        assert position is not None
        values[position] = value
    return pack_values_header(CONFIG, index.count, 4) + pack(f"<{index.count}f", *values)


@pytest.fixture
def model_files(tmp_path, table_bytes):
    path = tmp_path / "graph-2x2-d2.values.bin"
    path.write_bytes(table_bytes)
    other_path = tmp_path / "graph-1x2-d6.values.bin"
    count = PositionIndex(OTHER_CONFIG).count
    other_path.write_bytes(pack_values_header(OTHER_CONFIG, count, 4) + bytes(count * 4))
    return path, other_path


@pytest.fixture
def track_tables(monkeypatch):
    events = []
    closed = Event()

    @contextmanager
    def track_open(table_path):
        events.append(("open", table_path))
        with open_values(table_path) as values:
            yield values
        events.append(("close", table_path))
        closed.set()

    monkeypatch.setattr(optimal_values_store, "open_values", track_open)
    return events, closed


@pytest.fixture
def advance_model_clock(monkeypatch):
    now = 0
    pending = []

    def make_timer(delay, callback, *, args):
        timer = Mock()
        timer.start.side_effect = lambda: pending.append((now + delay, timer, callback, args))
        return timer

    def advance(seconds):
        nonlocal now
        now += seconds
        for scheduled in pending[:]:
            deadline, timer, callback, args = scheduled
            if deadline <= now:
                pending.remove(scheduled)
                if not timer.cancel.called:
                    callback(*args)

    monkeypatch.setattr(optimal_values_store, "monotonic", lambda: now)
    monkeypatch.setattr(optimal_values_store, "Timer", make_timer)
    return advance


def test_optimal_directory_lists_configurations_and_opens_each_table_on_demand(
    tmp_path, model_files, track_tables, monkeypatch,
):
    path, other_path = model_files
    events, _ = track_tables
    (tmp_path / "graph-2x2-d6.values.bin").mkdir()
    monkeypatch.setenv("OPTIMAL_VALUES_PATH", str(tmp_path))

    def unexpected_metadata_read(table_path):
        pytest.fail(f"Read metadata for a directory model: {table_path}")

    monkeypatch.setattr(optimal_values_store, "read_values_metadata", unexpected_metadata_read)
    with TestClient(main.app) as client:
        expected_option = {"interface_title": "Оптимальный игрок", "value": OpponentId.OPTIMAL}
        for field in (FIELD, asdict(OTHER_CONFIG)):
            options = client.get("/get_field_opponents", params=field).json()["algorithms"]
            assert options[-1] == expected_option
        for unsupported in (Config(2, 2, 6), Config(2, 1, 6)):
            options = client.get("/get_field_opponents", params=asdict(unsupported)).json()["algorithms"]
            assert expected_option not in options
        assert client.get("/make_ai_move", params={**MOVE, "dice_sides": 6}).status_code == 400
        assert client.get("/make_ai_move", params={**MOVE, "field1": "11.11"}).status_code == 200
        assert events == []

        for _ in range(2):
            response = client.get("/make_ai_move", params=MOVE)
            assert response.status_code == 200, response.text
            assert response.json()["fields"] == ["2*.1*", "1*.**"]
        terminal = client.get("/make_ai_move", params={**MOVE, "field1": "11.2*", "field2": "**.11"})
        assert terminal.json()["fields"] == ["11.21", "**.**"]
        assert terminal.json()["winner"] == "FirstPlayer"

        unreachable = client.get("/make_ai_move", params={**MOVE, "field1": "**.**", "field2": "11.**"})
        assert unreachable.status_code == 422
        assert events == [("open", path)]

        response = client.get("/make_ai_move", params=OTHER_MOVE)
        assert response.status_code == 200, response.text
        assert events == [("open", path), ("open", other_path)]

    assert sorted(events[2:]) == [("close", other_path), ("close", path)]


def test_idle_table_expires_without_requests_and_reopens_on_next_move(model_files, track_tables, monkeypatch):
    path, _ = model_files
    events, closed = track_tables
    monkeypatch.setenv("OPTIMAL_VALUES_PATH", str(path.parent))
    monkeypatch.setattr(
        main, "OptimalValuesStore", partial(optimal_values_store.OptimalValuesStore, ttl_seconds=0.02),
    )
    with TestClient(main.app) as client:
        assert client.get("/make_ai_move", params=MOVE).status_code == 200
        assert closed.wait(5), "The idle table was not closed by its timer"
        assert events == [("open", path), ("close", path)]

        options = client.get("/get_field_opponents", params=FIELD).json()["algorithms"]
        assert any(item["value"] == OpponentId.OPTIMAL for item in options)
        assert client.get("/make_ai_move", params=MOVE).status_code == 200
        assert events[2] == ("open", path)

    assert events == [("open", path), ("close", path), ("open", path), ("close", path)]


def test_only_moves_using_each_table_extend_its_idle_ttl(
    model_files, track_tables, advance_model_clock, monkeypatch,
):
    path, other_path = model_files
    events, _ = track_tables
    monkeypatch.setenv("OPTIMAL_VALUES_PATH", str(path.parent))
    with TestClient(main.app) as client:
        assert client.get("/make_ai_move", params=MOVE).status_code == 200
        advance_model_clock(60)
        assert client.get("/make_ai_move", params=OTHER_MOVE).status_code == 200
        advance_model_clock(60)
        assert client.get("/make_ai_move", params=MOVE).status_code == 200
        assert events == [("open", path), ("open", other_path)]

        advance_model_clock(119)
        assert client.get("/get_field_opponents", params=asdict(OTHER_CONFIG)).status_code == 200
        assert client.get("/make_ai_move", params={**MOVE, "field1": "11.11"}).status_code == 200
        assert len(events) == 2

        advance_model_clock(1)
        assert events[-1] == ("close", other_path)
        advance_model_clock(59)
        assert len(events) == 3
        advance_model_clock(1)
        assert events[2:] == [("close", other_path), ("close", path)]


def test_concurrent_users_share_one_table_and_idle_time_starts_after_the_last_user(
    model_files, track_tables, advance_model_clock,
):
    path, _ = model_files
    events, _ = track_tables
    store = optimal_values_store.OptimalValuesStore(path.parent)
    entered = [Event(), Event()]
    release = [Event(), Event()]

    def use_table(user):
        with store.use(CONFIG) as values:
            entered[user].set()
            assert release[user].wait(5), "Test did not release the table"
            return values

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            first, second = (pool.submit(use_table, user) for user in range(2))
            try:
                assert all(event.wait(5) for event in entered)
                release[0].set()
                first_values = first.result(timeout=5)
                advance_model_clock(180)
                assert events == [("open", path)]
            finally:
                for event in release:
                    event.set()
            assert second.result(timeout=5) is first_values

        advance_model_clock(179)
        with store.use(CONFIG) as values:
            assert values is first_values
            advance_model_clock(1)
            assert events == [("open", path)]

        advance_model_clock(179)
        assert events == [("open", path)]
        advance_model_clock(1)
        assert events == [("open", path), ("close", path)]
    finally:
        store.close()


def test_directory_registration_does_not_validate_contents_until_first_move(tmp_path, table_bytes, monkeypatch):
    path = tmp_path / "graph-2x2-d6.values.bin"
    path.write_bytes(b"no header")
    monkeypatch.setenv("OPTIMAL_VALUES_PATH", str(tmp_path))
    field = {**FIELD, "dice_sides": 6}
    move = {**MOVE, **field}
    with TestClient(main.app) as client:
        options = client.get("/get_field_opponents", params=field).json()["algorithms"]
        assert any(item["value"] == OpponentId.OPTIMAL for item in options)
        assert client.get("/make_ai_move", params=move).status_code == 503
        path.write_bytes(table_bytes)  # Valid table for d2, but named as d6.
        response = client.get("/make_ai_move", params=move)
        assert response.status_code == 503
        assert "do not match" in response.json()["detail"]


def test_optimal_directory_is_indexed_at_startup(tmp_path, table_bytes, monkeypatch):
    directory = tmp_path / "optimal_models"
    monkeypatch.setenv("OPTIMAL_VALUES_PATH", str(directory))
    with TestClient(main.app) as client:
        directory.mkdir()
        (directory / "graph-2x2-d2.values.bin").write_bytes(table_bytes)
        assert client.get("/make_ai_move", params=MOVE).status_code == 400

    with TestClient(main.app) as client:
        assert client.get("/make_ai_move", params=MOVE).status_code == 200


def test_optimal_file_can_be_repaired_after_loading_fails(tmp_path, table_bytes, monkeypatch):
    path = tmp_path / "broken.values.bin"
    monkeypatch.setenv("OPTIMAL_VALUES_PATH", str(path))
    with TestClient(main.app) as client:
        assert client.get("/make_ai_move", params=MOVE).status_code == 503
        path.write_bytes(table_bytes[:-1])
        assert client.get("/make_ai_move", params=MOVE).status_code == 503
        options = client.get("/get_field_opponents", params=FIELD).json()["algorithms"]
        assert all(item["value"] != OpponentId.OPTIMAL for item in options)
        assert client.get("/make_ai_move", params={**MOVE, "model": OpponentId.GREEDY_MOVER}).status_code == 200
        path.write_bytes(table_bytes)
        assert client.get("/make_ai_move", params=MOVE).status_code == 200
