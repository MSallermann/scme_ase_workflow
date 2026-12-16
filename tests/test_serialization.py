"""Exercise serialization of values exposed by different pyscme builds."""

import json
from enum import Enum
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workflow" / "scripts"))
from scme_settings import json_dumps, json_value


class _Backend(Enum):
    CUTOFF = "cutoff"


class Tensor33:
    def __getitem__(self, indices):
        i, j = indices
        return i * 10 + j + 0.5


class TensorField1:
    """A property-shaped field, as exposed by the cluster's binding build."""

    shape = (2, 1)

    def __getitem__(self, indices):
        if len(indices) == 1:
            return [float(indices[0])]
        i, j = indices
        return float(i + j)


def test_json_value_handles_binding_variants_and_numpy_values():
    value = {
        "enum": _Backend.CUTOFF,
        "path": Path("results/state.traj"),
        "field": TensorField1(),
        "tensor": Tensor33(),
        "array": np.array([np.int64(2), np.float32(3.5)]),
        "nonfinite": np.float64(np.inf),
    }

    converted = json_value(value)
    assert converted == {
        "enum": "CUTOFF",
        "path": "results/state.traj",
        "field": [[0.0], [1.0]],
        "tensor": [
            [0.5, 1.5, 2.5],
            [10.5, 11.5, 12.5],
            [20.5, 21.5, 22.5],
        ],
        "array": [2, 3.5],
        "nonfinite": "inf",
    }
    assert json.loads(json_dumps(value)) == converted
