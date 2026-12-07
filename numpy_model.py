"""Standalone REINFORCE V1 inference. Requires only NumPy and the standard library."""

from collections.abc import Mapping, Sequence
import json
from pathlib import Path
from types import MappingProxyType
from typing import Self

import numpy as np


FORMAT_VERSION = 1
LAYER_INDICES = (0, 2, 4)
WEIGHT_NAMES = tuple(f"{kind}_{layer}" for layer in range(3) for kind in ("weight", "bias"))
FORMAT_METADATA = {
    "format_version": FORMAT_VERSION,
    "model_kind": "reinforce_v1",
    "encoding": "row_major_one_hot_v1",
    "activation": "relu",
    "weight_layout": "out_in",
    "dtype": "float32",
}


class NumpyV1Model:
    def __init__(
        self,
        game_config: Mapping[str, int],
        weights: Mapping[str, np.ndarray],
        *,
        rng: np.random.Generator | None = None,
    ):
        fields = {"field_columns", "field_rows", "dice_sides"}
        if (not isinstance(game_config, Mapping) or set(game_config) != fields
                or any(type(value) is not int or value <= 0 for value in game_config.values())
                or game_config["dice_sides"] > 6):
            raise ValueError("game_config must contain positive integer field_columns, field_rows and dice_sides <= 6")
        self.game_config = MappingProxyType(dict(game_config))
        self.state_size = (2 * game_config["field_columns"] * game_config["field_rows"]
                           * (game_config["dice_sides"] + 1) + game_config["dice_sides"])
        if not isinstance(weights, Mapping) or set(weights) != set(WEIGHT_NAMES):
            raise ValueError("Expected exactly three weight/bias pairs")
        if any(not isinstance(value, np.ndarray) or value.dtype != np.dtype("float32")
               or not np.isfinite(value).all() for value in weights.values()):
            raise ValueError("Weights must be finite float32 arrays")
        output_weight = weights["weight_2"]
        if output_weight.ndim != 2 or output_weight.shape[0] < game_config["field_columns"]:
            raise ValueError("Invalid action count")
        self.action_count = output_weight.shape[0]
        shapes = {
            "weight_0": (128, self.state_size), "bias_0": (128,),
            "weight_1": (128, 128), "bias_1": (128,),
            "weight_2": (self.action_count, 128), "bias_2": (self.action_count,),
        }
        if any(weights[key].shape != shape for key, shape in shapes.items()):
            raise ValueError("Weight dimensions do not match game_config or the V1 architecture")
        arrays = {key: np.array(value, copy=True, order="C") for key, value in weights.items()}
        for value in arrays.values():
            value.flags.writeable = False
        self.weights = MappingProxyType(arrays)
        if rng is not None and not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a numpy.random.Generator")
        self._rng = rng if rng is not None else np.random.default_rng()

    @property
    def metadata(self) -> dict:
        return {
            **FORMAT_METADATA,
            "game_config": dict(self.game_config),
            "state_size": self.state_size,
            "action_count": self.action_count,
        }

    @classmethod
    def from_npz(cls, path: str | Path, *, rng: np.random.Generator | None = None) -> Self:
        archive = np.load(path, allow_pickle=False)
        if not hasattr(archive, "files"):
            raise ValueError("Expected a V1 NPZ archive, not a single array")
        with archive:
            if set(archive.files) != {*WEIGHT_NAMES, "metadata"} or len(archive.files) != len(WEIGHT_NAMES) + 1:
                raise ValueError("Invalid V1 NPZ entries")
            encoded = archive["metadata"]
            if encoded.shape != () or encoded.dtype.kind != "U":
                raise ValueError("NPZ metadata must be a Unicode JSON scalar, without pickle")
            try:
                metadata = json.loads(encoded.item())
            except (ValueError, TypeError) as error:
                raise ValueError("Invalid V1 NPZ metadata JSON") from error
            if (not isinstance(metadata, dict)
                    or type(metadata.get("format_version")) is not int
                    or any(metadata.get(key) != value for key, value in FORMAT_METADATA.items())):
                raise ValueError("Unsupported V1 NPZ format or encoding")
            model = cls(metadata.get("game_config"), {key: archive[key] for key in WEIGHT_NAMES}, rng=rng)
        if any(type(metadata.get(key)) is not int or metadata[key] != getattr(model, key)
               for key in ("state_size", "action_count")):
            raise ValueError("NPZ metadata dimensions do not match weights")
        return model

    def encode_position(self, own, opponent, dice_roll: int) -> np.ndarray:
        config = self.game_config
        if (isinstance(dice_roll, (bool, np.bool_)) or not isinstance(dice_roll, (int, np.integer))
                or not 1 <= dice_roll <= config["dice_sides"]):
            raise ValueError("dice_roll must be an integer between 1 and dice_sides")
        fields = []
        for matrix in (own, opponent):
            board = np.asarray(matrix)
            if (board.shape != (config["field_rows"], config["field_columns"])
                    or board.dtype.kind not in "iu"
                    or np.any(board < 0) or np.any(board > config["dice_sides"])):
                raise ValueError("Fields must be integer row-major matrices with values from 0 to dice_sides")
            fields.append(np.eye(config["dice_sides"] + 1, dtype=np.float32)[board].reshape(-1))
        dice = np.eye(config["dice_sides"], dtype=np.float32)[dice_roll - 1]
        return np.concatenate((*fields, dice))

    def logits(self, state) -> np.ndarray:
        value = np.asarray(state)
        if (value.ndim not in (1, 2) or value.shape[-1] != self.state_size
                or value.dtype.kind not in "fiu" or not np.isfinite(value).all()):
            raise ValueError(f"Expected finite numeric state with shape ({self.state_size},) or (batch, {self.state_size})")
        with np.errstate(over="ignore", invalid="ignore"):
            value = value.astype(np.float32, copy=False)
            for layer in range(3):
                value = value @ self.weights[f"weight_{layer}"].T + self.weights[f"bias_{layer}"]
                if layer < 2:
                    value = np.maximum(value, 0)
        if not np.isfinite(value).all():
            raise ValueError("Inference produced non-finite logits")
        return value

    def action_probabilities(self, state, valid_actions: Sequence[int]) -> np.ndarray:
        actions = np.asarray(valid_actions)
        if (actions.ndim != 1 or actions.size == 0 or actions.dtype.kind not in "iu"
                or np.any(actions < 0) or np.any(actions >= self.game_config["field_columns"])
                or np.unique(actions).size != actions.size):
            raise ValueError("valid_actions must contain distinct available column indices")
        if any(isinstance(action, (bool, np.bool_)) for action in valid_actions):
            raise ValueError("valid_actions must contain integer column indices, not booleans")
        logits = self.logits(state)
        if logits.ndim != 1:
            raise ValueError("Action selection expects one position, not a batch")
        legal = logits[actions].astype(np.float64)
        probabilities = np.exp(legal - legal.max())
        probabilities /= probabilities.sum()
        result = np.zeros(self.action_count, dtype=np.float64)
        result[actions] = probabilities
        return result

    def get_action(
        self, own, opponent, dice_roll: int, valid_actions: Sequence[int],
        *, rng: np.random.Generator | None = None,
    ) -> int:
        generator = self._rng if rng is None else rng
        if not isinstance(generator, np.random.Generator):
            raise TypeError("rng must be a numpy.random.Generator")
        probabilities = self.action_probabilities(self.encode_position(own, opponent, dice_roll), valid_actions)
        return int(generator.choice(self.action_count, p=probabilities))
