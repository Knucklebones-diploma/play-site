from dataclasses import asdict
import json

from knuclebones_ai_play import NumpyV1Model
from knuclebones_core import Config
import numpy as np
import pytest


@pytest.fixture
def model_factory():
    def make(supported_configs=(Config(3, 3, 6),), *, preferred_column=None):
        model_config = {"max_field_columns": 3, "max_field_rows": 3, "max_dice_sides": 6}
        weights = {
            "weight_0": np.zeros((128, 147), dtype=np.float32),
            "bias_0": np.zeros(128, dtype=np.float32),
            "weight_1": np.zeros((128, 128), dtype=np.float32),
            "bias_1": np.zeros(128, dtype=np.float32),
            "weight_2": np.zeros((3, 128), dtype=np.float32),
            "bias_2": np.zeros(3, dtype=np.float32),
        }
        if preferred_column is not None:
            weights["bias_2"][preferred_column] = 1000
        return NumpyV1Model(model_config, [asdict(config) for config in supported_configs], weights)
    return make


@pytest.fixture
def npz_factory(tmp_path, model_factory):
    counter = 0

    def write(supported_configs=(Config(3, 3, 6),), *, preferred_column=None):
        nonlocal counter
        counter += 1
        model = model_factory(supported_configs, preferred_column=preferred_column)
        path = tmp_path / f"model-{counter}.npz"
        np.savez_compressed(path, metadata=np.asarray(json.dumps(model.metadata)), **model.weights)
        return path
    return write
