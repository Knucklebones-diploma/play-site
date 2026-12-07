from dataclasses import asdict
import json

from knuclebones_core import Config
import numpy as np
import pytest

from numpy_model import NumpyV1Model


@pytest.fixture
def model_factory():
    def make(config=Config(3, 3, 6), *, preferred_column=None):
        state_size = 2 * config.field_columns * config.field_rows * (config.dice_sides + 1) + config.dice_sides
        action_count = config.field_columns * config.field_rows
        weights = {
            "weight_0": np.zeros((128, state_size), dtype=np.float32),
            "bias_0": np.zeros(128, dtype=np.float32),
            "weight_1": np.zeros((128, 128), dtype=np.float32),
            "bias_1": np.zeros(128, dtype=np.float32),
            "weight_2": np.zeros((action_count, 128), dtype=np.float32),
            "bias_2": np.zeros(action_count, dtype=np.float32),
        }
        if preferred_column is not None:
            weights["bias_2"][preferred_column] = 1000
        return NumpyV1Model(asdict(config), weights)
    return make


@pytest.fixture
def npz_factory(tmp_path, model_factory):
    counter = 0

    def write(config=Config(3, 3, 6), *, preferred_column=None):
        nonlocal counter
        counter += 1
        model = model_factory(config, preferred_column=preferred_column)
        path = tmp_path / f"model-{counter}.npz"
        np.savez_compressed(path, metadata=np.asarray(json.dumps(model.metadata)), **model.weights)
        return path
    return write
