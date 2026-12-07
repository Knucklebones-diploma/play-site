from pathlib import Path

from knuclebones_core import Config
import pytest

from model_settings import ModelSettings
from opponent_ids import OpponentId


MODEL_KEY = (OpponentId.REINFORCE_V1, Config(3, 3, 6))


def test_default_settings_disable_model_and_supply_ttl():
    settings = ModelSettings.from_env({})
    assert settings.model_paths == {}
    assert settings.ttl_seconds == 300


def test_paths_are_relative_to_server_not_current_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    settings = ModelSettings.from_env({"REINFORCE_V1_MODEL_PATH": "models/v1.npz"})
    assert settings.model_paths == {
        MODEL_KEY: Path(__file__).resolve().parents[1] / "models/v1.npz",
    }
    assert ModelSettings.from_env({"REINFORCE_V1_MODEL_PATH": "   "}).model_paths == {}


def test_settings_can_override_path_and_ttl(tmp_path):
    path = tmp_path / "missing.npz"
    settings = ModelSettings.from_env({
        "REINFORCE_V1_MODEL_PATH": str(path),
        "NPZ_MODEL_CACHE_TTL_SECONDS": "20",
    })
    assert settings.model_paths == {MODEL_KEY: path}
    assert not path.exists()
    assert settings.ttl_seconds == 20


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "abc"])
def test_bad_ttl_settings_are_rejected(value):
    key = "NPZ_MODEL_CACHE_TTL_SECONDS"
    with pytest.raises(ValueError, match=key):
        ModelSettings.from_env({key: value})
