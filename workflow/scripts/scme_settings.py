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
