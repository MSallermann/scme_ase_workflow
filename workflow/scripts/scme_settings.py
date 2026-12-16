"""Load force-field settings and record the effective SCME configuration."""

import hashlib
import json
import math
from pathlib import Path
import tomllib
from collections.abc import Mapping
from enum import Enum

import numpy as np
import pyscme


def load_parameters(path, overrides):
    """Merge section overrides into TOML parameters; retain the exact source."""
    source = Path(path).read_bytes()
    parameters = tomllib.loads(source.decode())
    for section, values in overrides.items():
        parameters.setdefault(section, {}).update(values)
    return parameters, dict(
        path=str(path), sha256=hashlib.sha256(source).hexdigest(), text=source.decode()
    )


def apply_parameters(potential, parameters):
    """Apply exposed SCME settings, converting enum names and tensor arrays."""
    targets = {
        name: getattr(potential, name + "_params")
        for name in ("dispersion", "repulsion", "electrostatic")
    }
    targets["potential"] = potential
    for section, values in parameters.items():
        target = targets[section]
        for name, value in values.items():
            current = getattr(target, name)
            if isinstance(value, str) and hasattr(type(current), "__members__"):
                value = type(current).__members__[value]
            elif isinstance(current, float) and isinstance(value, str):
                value = float(value)
            elif hasattr(current, "__array__") or hasattr(current, "__buffer__"):
                value = np.asarray(value, dtype=float)
            # Assign directly: invalid/unsupported options must fail, not be ignored.
            setattr(target, name, value)


def _shape(value):
    """Return a binding shape regardless of whether it is a method or property."""
    shape = getattr(value, "shape", None)
    if callable(shape):
        shape = shape()
    if shape is None:
        return None
    try:
        return tuple(int(dimension) for dimension in shape)
    except TypeError:
        return (int(shape),)


def _indexed(value, indices):
    """Index extension tensors across list- and tuple-indexing bindings."""
    candidates = [indices, tuple(indices), list(indices)]
    if len(indices) == 1:
        candidates.append(indices[0])
    error = None
    for candidate in candidates:
        try:
            return value[candidate]
        except (IndexError, TypeError, ValueError) as exc:
            error = exc
    raise error


def _tensor_items(value, dimensions, prefix=()):
    if len(prefix) == len(dimensions):
        return json_value(_indexed(value, prefix))
    return [
        _tensor_items(value, dimensions, prefix + (index,))
        for index in range(dimensions[len(prefix)])
    ]


def json_value(value):
    """Convert workflow values into strict, portable JSON-compatible values.

    The pyscme bindings have shipped both method- and property-based ``shape``
    accessors, and not every build exposes the NumPy buffer protocol.  Keep the
    conversion here deliberately independent of either binding detail.
    """
    if isinstance(value, Mapping):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [json_value(item) for item in value]
    if isinstance(value, Enum) or hasattr(type(value), "__members__"):
        return value.name
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())

    tensor_name = type(value).__name__
    if tensor_name.startswith("TensorField"):
        dimensions = _shape(value)
        if dimensions is not None:
            # A field's first index selects one tensor; the remaining shape
            # describes that tensor and is serialized by the recursive call.
            return [
                json_value(_indexed(value, (index,))) for index in range(dimensions[0])
            ]
        try:
            return [json_value(value[index]) for index in range(len(value))]
        except (TypeError, AttributeError):
            pass
    if tensor_name.startswith("Tensor") and tensor_name[6:].isdigit():
        dimensions = tuple(int(dimension) for dimension in tensor_name[6:])
        return _tensor_items(value, dimensions)

    if hasattr(value, "__array__") or hasattr(value, "__buffer__"):
        return json_value(np.asarray(value).tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def json_dumps(value, **kwargs):
    """Serialize a workflow value after conversion, rejecting NaN and infinity."""
    return json.dumps(json_value(value), allow_nan=False, **kwargs)


def snapshot(calculator, requested):
    """Record actual defaults, reference tensors, overrides, and build identity."""
    p = calculator.scme
    result = {}
    for section in ("dispersion", "repulsion", "electrostatic"):
        params = getattr(p, section + "_params")
        result[section] = {
            name: getattr(params, name)
            for name, descriptor in vars(type(params)).items()
            if isinstance(descriptor, property)
        }
    names = {name for name in dir(p) if name.endswith("_reference")}
    names.update(
        ("dms", "qms", "virial_formulation", "verlet_skin_depth", "atom_masses", "pbc")
    )
    names.update(requested.get("potential", {}))
    result["potential"] = {name: getattr(p, name) for name in sorted(names)}
    core = Path(pyscme.pyscmecore.__file__)
    result["implementation"] = dict(
        version=pyscme.version.report(),
        extension=str(core),
        extension_sha256=hashlib.sha256(core.read_bytes()).hexdigest(),
        unit_length_A=calculator.unit_length,
        unit_energy_eV=calculator.unit_energy,
    )
    return json_value(result)
