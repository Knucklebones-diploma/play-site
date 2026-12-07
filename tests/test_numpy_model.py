import json
from dataclasses import asdict
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from knuclebones_core import Config

from numpy_model import NumpyV1Model, WEIGHT_NAMES


CONFIG = asdict(Config(field_columns=3, field_rows=3, dice_sides=6))


@pytest.fixture
def weights():
    rng = np.random.default_rng(12)
    shapes = {
        "weight_0": (128, 132), "bias_0": (128,),
        "weight_1": (128, 128), "bias_1": (128,),
        "weight_2": (9, 128), "bias_2": (9,),
    }
    return {key: rng.normal(0, 0.1, shape).astype(np.float32) for key, shape in shapes.items()}


@pytest.fixture
def archive(tmp_path, weights):
    path = tmp_path / "model.npz"
    model = NumpyV1Model(CONFIG, weights)
    np.savez_compressed(path, metadata=np.asarray(json.dumps(model.metadata)), **weights)
    return path


def test_load_preserves_all_outputs_and_copies_read_only_arrays(archive, weights):
    model = NumpyV1Model.from_npz(archive)
    assert model.state_size == 132
    assert model.action_count == 9
    assert dict(model.game_config) == CONFIG
    for key in WEIGHT_NAMES:
        np.testing.assert_array_equal(model.weights[key], weights[key])
        assert not model.weights[key].flags.writeable
    with pytest.raises(ValueError):
        model.weights["bias_2"][0] = 1
    archive.unlink()
    assert model.logits(np.zeros(132, dtype=np.float32)).shape == (9,)


@pytest.mark.parametrize("dice_roll", range(1, 7))
def test_encoding_keeps_row_order_own_field_first_and_empty_value(weights, dice_roll: int):
    model = NumpyV1Model(CONFIG, weights)
    own = [[6, 1, 0], [2, 0, 0], [0, 0, 0]]
    opponent = [[3, 2, 5], [0, 2, 0], [0, 0, 0]]
    expected = []
    for board in (own, opponent):
        for row in board:
            for value in row:
                expected.extend(float(index == value) for index in range(7))
    expected.extend(float(index == dice_roll) for index in range(1, 7))
    encoded = model.encode_position(own, opponent, dice_roll)
    assert encoded.dtype == np.float32
    np.testing.assert_array_equal(encoded, expected)
    assert not np.array_equal(encoded, model.encode_position(opponent, own, dice_roll))


@pytest.mark.parametrize("board", [[], [[0] * 3] * 2, [[7] * 3] * 3, [[-1] * 3] * 3,
                                  [[0.0] * 3] * 3, [[True] * 3] * 3, [[0], [0, 0]]])
def test_encoder_rejects_bad_fields(weights, board):
    with pytest.raises(ValueError):
        NumpyV1Model(CONFIG, weights).encode_position(board, [[0] * 3] * 3, 1)


@pytest.mark.parametrize("dice_roll", [0, 7, -1, True, 1.0, None])
def test_encoder_rejects_bad_dice(weights, dice_roll):
    with pytest.raises(ValueError, match="dice_roll"):
        NumpyV1Model(CONFIG, weights).encode_position([[0] * 3] * 3, [[0] * 3] * 3, dice_roll)


@pytest.mark.parametrize("actions", [[], [-1], [3], [8], [0, 0], [True], [True, 0], [1.0], [[0]], [None], None, 0])
def test_action_masks_only_accept_distinct_column_indices(weights, actions):
    with pytest.raises(ValueError, match="valid_actions"):
        NumpyV1Model(CONFIG, weights).action_probabilities(np.zeros(132), actions)


def test_probabilities_mask_extra_outputs_and_have_stable_softmax(weights):
    for value in weights.values():
        value.fill(0)
    weights["bias_2"][:] = np.array([3e38, -3e38, 0, 3e38, 3e38, 3e38, 3e38, 3e38, 3e38], dtype=np.float32)
    model = NumpyV1Model(CONFIG, weights)
    np.testing.assert_array_equal(model.action_probabilities(np.zeros(132), [0, 1, 2]), [1] + [0] * 8)
    np.testing.assert_array_equal(model.action_probabilities(np.zeros(132), [1]), [0, 1] + [0] * 7)
    assert np.isfinite(model.action_probabilities(np.zeros(132), [1, 2])).all()


def test_local_rng_reproducibility_and_no_weight_changes(archive):
    first = NumpyV1Model.from_npz(archive, rng=np.random.default_rng(23))
    second = NumpyV1Model.from_npz(archive, rng=np.random.default_rng(23))
    before = {key: value.copy() for key, value in first.weights.items()}
    global_rng = np.random.get_state()
    boards = [[0] * 3] * 3
    actions = [first.get_action(boards, boards, 6, [0, 2]) for _ in range(40)]
    assert actions == [second.get_action(boards, boards, 6, [0, 2]) for _ in range(40)]
    assert set(actions) <= {0, 2}
    for key in before:
        np.testing.assert_array_equal(before[key], first.weights[key])
    after_rng = np.random.get_state()
    assert global_rng[0] == after_rng[0] and global_rng[2:] == after_rng[2:]
    np.testing.assert_array_equal(global_rng[1], after_rng[1])


def test_external_generator_and_batch_forward(weights):
    model = NumpyV1Model(CONFIG, weights)
    states = np.random.default_rng(3).normal(size=(2, 132)).astype(np.float32)
    np.testing.assert_allclose(model.logits(states), np.stack([model.logits(state) for state in states]), rtol=1e-5, atol=1e-6)
    with pytest.raises(ValueError, match="not a batch"):
        model.action_probabilities(states, [0, 1])
    board = [[0] * 3] * 3
    assert model.get_action(board, board, 1, [2], rng=np.random.default_rng(1)) == 2
    with pytest.raises(TypeError, match="Generator"):
        model.get_action(board, board, 1, [0], rng=1)
    with pytest.raises(TypeError, match="Generator"):
        NumpyV1Model(CONFIG, weights, rng=1)


def test_known_linear_layers_relu_and_probabilities(weights):
    for value in weights.values():
        value.fill(0)
    weights["weight_0"][0, :2] = [1, -2]
    weights["weight_0"][1, 2] = 3
    weights["bias_0"][:2] = [0.5, -1]
    weights["weight_1"][0, :2] = [2, -1]
    weights["weight_1"][1, :2] = [3, 0.5]
    weights["bias_1"][:2] = [0.25, -1]
    weights["weight_2"][0, 1] = 2
    weights["weight_2"][1, :2] = [4, -1]
    weights["weight_2"][2, 1] = 1
    weights["bias_2"][:3] = [0.1, 1, 0.2]
    model = NumpyV1Model(CONFIG, weights)
    states = np.zeros((2, 132), dtype=np.float32)
    states[0, :3] = [2, 1, 1]
    states[1, :3] = [-1, 2, 0]
    expected = np.zeros((2, 9), dtype=np.float32)
    expected[0, :3] = [3.1, -0.5, 1.7]
    expected[1, :3] = [0.1, 2, 0.2]
    np.testing.assert_allclose(model.logits(states), expected, rtol=1e-6, atol=1e-6)
    probabilities = np.zeros(9)
    probabilities[0] = 1 / (1 + np.exp(-1.4))
    probabilities[2] = 1 - probabilities[0]
    np.testing.assert_allclose(model.action_probabilities(states[0], [0, 2]), probabilities, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("state", [[], np.zeros(131), np.zeros((1, 1, 132)), np.full(132, np.nan),
                                  np.full(132, np.inf), np.full(132, 1e300), np.zeros(132, dtype=complex),
                                  np.zeros(132, dtype=bool), ["0"] * 132])
def test_forward_rejects_invalid_or_overflowing_inputs(weights, state):
    with pytest.raises(ValueError):
        NumpyV1Model(CONFIG, weights).logits(state)


@pytest.mark.parametrize("key,value", [
    ("format_version", 2), ("format_version", True), ("model_kind", "reinforce_v2"),
    ("encoding", "sorted_columns"), ("activation", "tanh"), ("dtype", "float64"),
    ("weight_layout", "in_out"), ("state_size", 131), ("state_size", True), ("action_count", 3),
    ("game_config", {**CONFIG, "dice_sides": 7}), ("game_config", {**CONFIG, "field_rows": True}),
    ("game_config", {"field_rows": 3}), ("game_config", None),
])
def test_npz_rejects_invalid_metadata(tmp_path, weights, key, value):
    metadata = NumpyV1Model(CONFIG, weights).metadata
    metadata[key] = value
    path = tmp_path / "invalid.npz"
    np.savez_compressed(path, metadata=np.asarray(json.dumps(metadata)), **weights)
    with pytest.raises(ValueError):
        NumpyV1Model.from_npz(path)


@pytest.mark.parametrize("problem", ["missing", "extra", "float64", "nan", "inf", "shape", "actions", "object"])
def test_npz_rejects_bad_arrays(tmp_path, weights, problem):
    metadata = NumpyV1Model(CONFIG, weights).metadata
    if problem == "missing":
        del weights["bias_0"]
    elif problem == "extra":
        weights["unexpected"] = np.zeros(1, dtype=np.float32)
    elif problem == "float64":
        weights["bias_0"] = weights["bias_0"].astype(np.float64)
    elif problem in {"nan", "inf"}:
        weights["bias_0"][0] = float(problem)
    elif problem == "shape":
        weights["weight_0"] = weights["weight_0"][:, :-1]
    elif problem == "actions":
        weights["weight_2"] = weights["weight_2"][:2]
        weights["bias_2"] = weights["bias_2"][:2]
    else:
        weights["bias_0"] = np.array([{}], dtype=object)
    path = tmp_path / "invalid.npz"
    np.savez_compressed(path, metadata=np.asarray(json.dumps(metadata)), **weights)
    with pytest.raises(ValueError):
        NumpyV1Model.from_npz(path)


@pytest.mark.parametrize("metadata", [np.array({"format_version": 1}, dtype=object),
                                      np.array("not json"), np.array(b"{}"), np.array(["{}"]),
                                      np.array("[]")])
def test_npz_rejects_pickled_or_malformed_metadata(tmp_path, weights, metadata):
    path = tmp_path / "invalid.npz"
    np.savez_compressed(path, metadata=metadata, **weights)
    with pytest.raises(ValueError):
        NumpyV1Model.from_npz(path)


def test_loader_rejects_single_array_disguised_as_npz(tmp_path):
    path = tmp_path / "invalid.npz"
    with path.open("wb") as output:
        np.save(output, np.zeros(3))
    with pytest.raises(ValueError, match="NPZ archive"):
        NumpyV1Model.from_npz(path)


def test_runtime_file_works_without_torch_tensorflow_or_core(archive):
    module = Path(__file__).resolve().parents[1] / "numpy_model.py"
    script = """
import importlib.abc
import importlib.util
import sys

class BlockHeavyDependencies(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'tensorflow', 'knuclebones_core', 'icecream'}:
            raise ImportError('Runtime attempted a forbidden dependency: ' + fullname)

sys.meta_path.insert(0, BlockHeavyDependencies())
spec = importlib.util.spec_from_file_location('standalone_v1', sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
model = module.NumpyV1Model.from_npz(sys.argv[2])
board = [[0] * 3] * 3
assert model.get_action(board, board, 6, [1]) == 1
assert not {'torch', 'tensorflow', 'knuclebones_core', 'icecream'} & sys.modules.keys()
print('NumPy-only inference OK')
"""
    result = subprocess.run([sys.executable, "-I", "-c", script, str(module), str(archive)], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert "NumPy-only inference OK" in result.stdout
