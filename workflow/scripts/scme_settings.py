"""Load force-field settings and record the effective SCME configuration."""

import hashlib
import math
from pathlib import Path
import tomllib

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


def json_value(value):
    """Encode enums, tensors, and infinity in portable JSON (inf becomes 'inf')."""
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if hasattr(type(value), "__members__"):
        return value.name
    # TensorField bindings do not expose the NumPy buffer protocol in every
    # pyscme/libewald build.  Convert them through their indexed interface so
    # metadata remains portable across those builds as well.
    tensor_name = type(value).__name__
    if tensor_name.startswith("TensorField"):
        shape = getattr(value, "shape", None)
        if callable(shape):
            return [json_value(value[index]) for index in range(int(shape()[0]))]
    if tensor_name.startswith("Tensor") and tensor_name[6:].isdigit():
        dimensions = tuple(int(dimension) for dimension in tensor_name[6:])

        def tensor_items(prefix, dimension):
            if dimension == len(dimensions):
                return float(value[prefix])
            return [
                tensor_items(prefix + [index], dimension + 1)
                for index in range(dimensions[dimension])
            ]

        return tensor_items([], 0)
    if hasattr(value, "__array__") or hasattr(value, "__buffer__"):
        return json_value(np.asarray(value).tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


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
