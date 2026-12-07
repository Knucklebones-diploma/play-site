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
RECTANGLE = asdict(Config(field_columns=2, field_rows=1, dice_sides=2))
MODEL_CONFIG = {"max_field_columns": 3, "max_field_rows": 3, "max_dice_sides": 6}
STATE_SIZE = 147
ACTION_COUNT = 3
METADATA = {
    "format_version": 2,
    "model_kind": "reinforce_v1",
    "encoding": "row_major_one_hot_with_masks_v2",
    "activation": "relu",
    "weight_layout": "out_in",
    "dtype": "float32",
    "model_config": MODEL_CONFIG,
    "supported_configs": [CONFIG, RECTANGLE],
    "state_size": STATE_SIZE,
    "action_count": ACTION_COUNT,
}


def make_model(weights, **kwargs):
    return NumpyV1Model(MODEL_CONFIG, [CONFIG, RECTANGLE], weights, **kwargs)


@pytest.fixture
def weights():
    rng = np.random.default_rng(12)
    shapes = {
        "weight_0": (128, STATE_SIZE), "bias_0": (128,),
        "weight_1": (128, 128), "bias_1": (128,),
        "weight_2": (ACTION_COUNT, 128), "bias_2": (ACTION_COUNT,),
    }
    return {key: rng.normal(0, 0.1, shape).astype(np.float32) for key, shape in shapes.items()}


@pytest.fixture
def archive(tmp_path, weights):
    path = tmp_path / "model.npz"
    np.savez_compressed(path, metadata=np.asarray(json.dumps(METADATA)), **weights)
    return path


def test_load_preserves_metadata_and_copies_read_only_arrays(archive, weights):
    model = NumpyV1Model.from_npz(archive)
    assert model.state_size == STATE_SIZE
    assert model.action_count == ACTION_COUNT
    assert model.metadata == METADATA
    assert model.supports_config(CONFIG)
    assert model.supports_config(RECTANGLE)
    assert not model.supports_config({**RECTANGLE, "field_rows": True})
    for key in WEIGHT_NAMES:
        np.testing.assert_array_equal(model.weights[key], weights[key])
        assert not model.weights[key].flags.writeable
    with pytest.raises(ValueError):
        model.weights["bias_2"][0] = 1
    archive.unlink()
    assert model.logits(np.zeros(STATE_SIZE, dtype=np.float32)).shape == (ACTION_COUNT,)


def test_load_derives_dimensions_from_rectangular_maxima_and_d2(tmp_path):
    path = tmp_path / "rectangular.npz"
    metadata = {
        **METADATA,
        "model_config": {"max_field_columns": 4, "max_field_rows": 2, "max_dice_sides": 2},
        "supported_configs": [RECTANGLE],
        "state_size": 60,
        "action_count": 4,
    }
    shapes = {
        "weight_0": (128, 60), "bias_0": (128,),
        "weight_1": (128, 128), "bias_1": (128,),
        "weight_2": (4, 128), "bias_2": (4,),
    }
    np.savez_compressed(path, metadata=np.asarray(json.dumps(metadata)),
                        **{key: np.zeros(shape, dtype=np.float32) for key, shape in shapes.items()})
    model = NumpyV1Model.from_npz(path)
    state = model.encode_position([[0, 1]], [[2, 0]], np.uint64(2), [0], config=RECTANGLE)
    assert state.shape == (60,)
    np.testing.assert_array_equal(np.flatnonzero(state), [0, 4, 26, 27, 49, 50, 58, 59])
    np.testing.assert_array_equal(model.action_probabilities(state, [0], config=RECTANGLE), [1, 0, 0, 0])


@pytest.mark.parametrize("dice_roll", range(1, 7))
def test_encoding_keeps_row_order_own_field_first_and_empty_value(weights, dice_roll: int):
    model = make_model(weights)
    own = [[6, 1, 0], [2, 0, 0], [0, 0, 0]]
    opponent = [[3, 2, 5], [0, 2, 0], [0, 0, 0]]
    expected = []
    for board in (own, opponent):
        for row in board:
            for value in row:
                expected.extend(float(index == value) for index in range(7))
    expected.extend(float(index == dice_roll) for index in range(1, 7))
    expected.extend([0, 0, 1, 0, 0, 0, 1, 0, 0])  # row 0, col 2 and row 2, col 0
    expected.extend([1] * 6)
    encoded = model.encode_position(own, opponent, dice_roll, [0, 2], config=CONFIG)
    assert encoded.dtype == np.float32
    np.testing.assert_array_equal(encoded, expected)
    assert not np.array_equal(encoded, model.encode_position(opponent, own, dice_roll, [0, 2], config=CONFIG))


def test_rectangular_d2_encoding_pads_cells_and_dice_and_uses_provided_moves(weights):
    model = make_model(weights)
    own, opponent = [[2, 0]], [[0, 1]]
    encoded = model.encode_position(own, opponent, 2, [1], config=RECTANGLE)
    np.testing.assert_array_equal(np.flatnonzero(encoded[:63]), [2, 7])
    np.testing.assert_array_equal(np.flatnonzero(encoded[63:126]), [0, 8])
    np.testing.assert_array_equal(encoded[126:132], [0, 1, 0, 0, 0, 0])
    np.testing.assert_array_equal(encoded[132:141], [0, 1, 0, 0, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(encoded[141:], [1, 1, 0, 0, 0, 0])
    no_moves = model.encode_position(own, opponent, 2, [], config=RECTANGLE)
    assert not no_moves[132:141].any()
    with pytest.raises(ValueError, match="not supported"):
        model.encode_position(own, opponent, 2, [1], config={**RECTANGLE, "dice_sides": 3})
    with pytest.raises(ValueError, match="dice_roll"):
        model.encode_position(own, opponent, 3, [1], config=RECTANGLE)
    with pytest.raises(ValueError, match="Fields"):
        model.encode_position([[3, 0]], opponent, 2, [1], config=RECTANGLE)
    with pytest.raises(ValueError, match="full columns"):
        model.get_action(own, opponent, 2, [0, 1], config=RECTANGLE)
    with pytest.raises(ValueError, match="valid_actions"):
        model.get_action(own, opponent, 2, [2], config=RECTANGLE)


@pytest.mark.parametrize("board", [[], [[0] * 3] * 2, [[7] * 3] * 3, [[-1] * 3] * 3,
                                  [[0.0] * 3] * 3, [[True] * 3] * 3, [[0], [0, 0]]])
def test_encoder_rejects_bad_fields(weights, board):
    with pytest.raises(ValueError):
        make_model(weights).encode_position(board, [[0] * 3] * 3, 1, [0], config=CONFIG)


@pytest.mark.parametrize("dice_roll", [0, 7, -1, True, 1.0, None])
def test_encoder_rejects_bad_dice(weights, dice_roll):
    with pytest.raises(ValueError, match="dice_roll"):
        make_model(weights).encode_position([[0] * 3] * 3, [[0] * 3] * 3, dice_roll, [0], config=CONFIG)


@pytest.mark.parametrize("actions", [[], [-1], [3], [8], [0, 0], [True], [True, 0], [1.0], [[0]], [None], None, 0])
def test_action_masks_only_accept_distinct_column_indices(weights, actions):
    with pytest.raises(ValueError, match="valid_actions"):
        make_model(weights).action_probabilities(np.zeros(STATE_SIZE), actions, config=CONFIG)


def test_probabilities_mask_invalid_and_padded_columns_with_stable_softmax(weights):
    for value in weights.values():
        value.fill(0)
    weights["bias_2"][:] = np.array([3e38, -3e38, 0], dtype=np.float32)
    model = make_model(weights)
    state = np.zeros(STATE_SIZE)
    np.testing.assert_array_equal(model.action_probabilities(state, [0, 1, 2], config=CONFIG), [1, 0, 0])
    np.testing.assert_array_equal(model.action_probabilities(state, [1], config=RECTANGLE), [0, 1, 0])
    assert np.isfinite(model.action_probabilities(state, [1, 2], config=CONFIG)).all()


def test_local_rng_reproducibility_and_no_weight_changes(archive):
    first = NumpyV1Model.from_npz(archive, rng=np.random.default_rng(23))
    second = NumpyV1Model.from_npz(archive, rng=np.random.default_rng(23))
    before = {key: value.copy() for key, value in first.weights.items()}
    global_rng = np.random.get_state()
    boards = [[0] * 3] * 3
    actions = [first.get_action(boards, boards, 6, [0, 2], config=CONFIG) for _ in range(40)]
    assert actions == [second.get_action(boards, boards, 6, [0, 2], config=CONFIG) for _ in range(40)]
    assert set(actions) <= {0, 2}
    for key in before:
        np.testing.assert_array_equal(before[key], first.weights[key])
    after_rng = np.random.get_state()
    assert global_rng[0] == after_rng[0] and global_rng[2:] == after_rng[2:]
    np.testing.assert_array_equal(global_rng[1], after_rng[1])


def test_external_generator_and_batch_forward(weights):
    model = make_model(weights)
    states = np.random.default_rng(3).normal(size=(2, STATE_SIZE)).astype(np.float32)
    np.testing.assert_allclose(model.logits(states), np.stack([model.logits(state) for state in states]), rtol=1e-5, atol=1e-6)
    with pytest.raises(ValueError, match="not a batch"):
        model.action_probabilities(states, [0, 1], config=CONFIG)
    board = [[0] * 3] * 3
    assert model.get_action(board, board, 1, [2], config=CONFIG, rng=np.random.default_rng(1)) == 2
    with pytest.raises(TypeError, match="Generator"):
        model.get_action(board, board, 1, [0], config=CONFIG, rng=1)
    with pytest.raises(TypeError, match="Generator"):
        make_model(weights, rng=1)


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
    model = make_model(weights)
    states = np.zeros((2, STATE_SIZE), dtype=np.float32)
    states[0, :3] = [2, 1, 1]
    states[1, :3] = [-1, 2, 0]
    expected = np.zeros((2, ACTION_COUNT), dtype=np.float32)
    expected[0, :3] = [3.1, -0.5, 1.7]
    expected[1, :3] = [0.1, 2, 0.2]
    np.testing.assert_allclose(model.logits(states), expected, rtol=1e-6, atol=1e-6)
    probabilities = np.zeros(ACTION_COUNT)
    probabilities[0] = 1 / (1 + np.exp(-1.4))
    probabilities[2] = 1 - probabilities[0]
    np.testing.assert_allclose(
        model.action_probabilities(states[0], [0, 2], config=CONFIG), probabilities, rtol=1e-6, atol=1e-6,
    )


@pytest.mark.parametrize("state", [[], np.zeros(STATE_SIZE - 1), np.zeros((1, 1, STATE_SIZE)), np.full(STATE_SIZE, np.nan),
                                  np.full(STATE_SIZE, np.inf), np.full(STATE_SIZE, 1e300),
                                  np.zeros(STATE_SIZE, dtype=complex), np.zeros(STATE_SIZE, dtype=bool),
                                  ["0"] * STATE_SIZE])
def test_forward_rejects_invalid_or_overflowing_inputs(weights, state):
    with pytest.raises(ValueError):
        make_model(weights).logits(state)


@pytest.mark.parametrize("key,value", [
    ("format_version", 3), ("format_version", 2.0), ("format_version", True), ("model_kind", "reinforce_v2"),
    ("encoding", "sorted_columns"), ("activation", "tanh"), ("dtype", "float64"),
    ("weight_layout", "in_out"), ("state_size", STATE_SIZE - 1), ("state_size", True), ("action_count", 4),
    ("model_config", {**MODEL_CONFIG, "max_dice_sides": 7}), ("model_config", {**MODEL_CONFIG, "max_field_rows": True}),
    ("model_config", {**MODEL_CONFIG, "max_field_columns": 0}), ("model_config", None),
    ("supported_configs", []), ("supported_configs", CONFIG), ("supported_configs", [CONFIG, CONFIG]),
    ("supported_configs", [{**RECTANGLE, "field_columns": 1}]), ("supported_configs", [{**RECTANGLE, "dice_sides": 1}]),
    ("supported_configs", [{**CONFIG, "field_columns": 4}]), ("supported_configs", [{**CONFIG, "field_rows": 4}]),
    ("supported_configs", [{**CONFIG, "dice_sides": 7}]), ("supported_configs", [{**CONFIG, "field_rows": 0}]),
    ("supported_configs", [{**CONFIG, "field_columns": True}]), ("unknown", "value"),
])
def test_npz_rejects_invalid_metadata(tmp_path, weights, key, value):
    metadata = {**METADATA, key: value}
    path = tmp_path / "invalid.npz"
    np.savez_compressed(path, metadata=np.asarray(json.dumps(metadata)), **weights)
    with pytest.raises(ValueError):
        NumpyV1Model.from_npz(path)
    with pytest.raises(ValueError):
        NumpyV1Model.read_metadata(path)


@pytest.mark.parametrize("problem", ["missing", "extra", "float64", "nan", "inf", "shape",
                                    "too_few_actions", "too_many_actions", "object"])
def test_npz_rejects_bad_arrays(tmp_path, weights, problem):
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
    elif problem == "too_few_actions":
        weights["weight_2"] = weights["weight_2"][:2]
        weights["bias_2"] = weights["bias_2"][:2]
    elif problem == "too_many_actions":
        weights["weight_2"] = np.zeros((4, 128), dtype=np.float32)
        weights["bias_2"] = np.zeros(4, dtype=np.float32)
    else:
        weights["bias_0"] = np.array([{}], dtype=object)
    path = tmp_path / "invalid.npz"
    np.savez_compressed(path, metadata=np.asarray(json.dumps(METADATA)), **weights)
    with pytest.raises(ValueError):
        NumpyV1Model.from_npz(path)


def test_metadata_read_does_not_read_weight_arrays(tmp_path, weights):
    path = tmp_path / "metadata.npz"
    weights["weight_0"] = np.asarray([{}], dtype=object)
    np.savez_compressed(path, metadata=np.asarray(json.dumps(METADATA)), **weights)
    assert NumpyV1Model.read_metadata(path) == METADATA
    with pytest.raises(ValueError, match="Object arrays"):
        NumpyV1Model.from_npz(path)


@pytest.mark.parametrize("metadata", [np.array({"format_version": 2}, dtype=object),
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
board = [[2, 0]]
config = {'field_columns': 2, 'field_rows': 1, 'dice_sides': 2}
assert model.get_action(board, board, 2, [1], config=config) == 1
assert not {'torch', 'tensorflow', 'knuclebones_core', 'icecream'} & sys.modules.keys()
print('NumPy-only inference OK')
"""
    result = subprocess.run([sys.executable, "-I", "-c", script, str(module), str(archive)], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert "NumPy-only inference OK" in result.stdout
