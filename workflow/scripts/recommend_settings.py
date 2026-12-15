"""Recommend faster electrostatic settings from an equilibrated water state."""

import copy
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pyscme
from ase.calculators.calculator import all_changes
from ase.io import read


def _parameters_with_candidate(base, cutoff_parameter, cutoff, pme_settings):
    """Apply one candidate without modifying the resolved baseline settings."""
    parameters = copy.deepcopy(base)
    electrostatic = parameters.setdefault("electrostatic", {})
    electrostatic.update(pme_settings)
    # Apply the cutoff last so a candidate cannot accidentally use a value from
    # a reciprocal-space settings dictionary.
    electrostatic[cutoff_parameter] = cutoff
    return parameters


def _evaluate(atoms, model, parameters, repeats, snapshot):
    """Measure one force evaluation and return median timing and observables."""
    from water_md import make_calculator

    candidate = atoms.copy()
    calculator = make_calculator(
        candidate, {"model": model, "scme_parameters": parameters}
    )
    # Warm the Python extension and allocator before recording timings. Each
    # timed call explicitly invalidates the calculation, matching an MD step.
    calculator.calculate(
        candidate, properties=["energy", "forces"], system_changes=all_changes
    )
    timings = []
    for _ in range(repeats):
        start = perf_counter()
        calculator.calculate(
            candidate, properties=["energy", "forces"], system_changes=all_changes
        )
        timings.append(perf_counter() - start)
    electrostatic = calculator.scme.electrostatic_params
    return {
        "energy_eV": float(calculator.results["energy"]),
        "energy_electrostatic_eV": float(calculator.energy_electrostatic),
        "forces": np.asarray(calculator.results["forces"], dtype=float).copy(),
        "effective": snapshot(calculator, parameters),
        "real_space_cutoff_bohr": float(electrostatic.pair_cutoff(1, 1)),
        "pme_grid": [int(value) for value in electrostatic.pme_grid],
        "ewald_alpha_inv_bohr": float(electrostatic.ewald_alpha),
        "ewald_reciprocal_cutoff_inv_bohr": float(
            electrostatic.ewald_reciprocal_cutoff
        ),
        "pme_interpolation_order": getattr(
            electrostatic, "pme_interpolation_order", None
        ),
        "walltime_seconds": timings,
        "walltime_median_seconds": float(np.median(timings)),
    }


def _row(label, candidate, baseline, n_waters, overrides, is_baseline=False):
    force_delta = candidate["forces"] - baseline["forces"]
    molecule_delta = force_delta.reshape(n_waters, 3, 3)
    molecule_norms = np.linalg.norm(molecule_delta, axis=(1, 2))
    baseline_time = baseline["walltime_median_seconds"]
    energy_error = (
        abs(candidate["energy_eV"] - baseline["energy_eV"]) * 1000.0 / n_waters
    )
    force_error = float(np.sqrt(np.mean(molecule_norms**2)) * 1000.0)
    return {
        "label": label,
        "is_baseline": is_baseline,
        "pme_grid": json.dumps(candidate["pme_grid"], separators=(",", ":")),
        "ewald_alpha_inv_bohr": candidate["ewald_alpha_inv_bohr"],
        "ewald_reciprocal_cutoff_inv_bohr": candidate[
            "ewald_reciprocal_cutoff_inv_bohr"
        ],
        "pme_interpolation_order": candidate["pme_interpolation_order"],
        "real_space_cutoff_bohr": candidate["real_space_cutoff_bohr"],
        "energy_eV": candidate["energy_eV"],
        "energy_electrostatic_eV": candidate["energy_electrostatic_eV"],
        "energy_error_meV_per_water": energy_error,
        # A water's force error is the RMS norm of its nine Cartesian force
        # components, reported per water in meV/A.
        "force_rms_meV_A_per_water": force_error,
        "force_mean_meV_A_per_water": float(np.mean(molecule_norms) * 1000.0),
        "force_max_meV_A_per_water": float(np.max(molecule_norms) * 1000.0),
        "walltime_median_seconds": candidate["walltime_median_seconds"],
        "walltime_min_seconds": float(np.min(candidate["walltime_seconds"])),
        "walltime_max_seconds": float(np.max(candidate["walltime_seconds"])),
        "speedup_vs_current": baseline_time / candidate["walltime_median_seconds"],
        "electrostatic_overrides": json.dumps(overrides, sort_keys=True),
    }


def _write_table(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(
    input_state, settings_file, output_table, output_recommendation, threads, snapshot
):
    from scme_settings import json_value

    settings = json.loads(Path(settings_file).read_text())
    calibration = settings.get("calibration", {})
    model = settings["model"]
    atoms = read(input_state)
    if len(atoms) % 3:
        raise ValueError("Settings calibration requires OHH-ordered water molecules")
    n_waters = len(atoms) // 3

    repeats = int(calibration.get("timing_repeats", 3))
    if repeats < 1:
        raise ValueError("calibration.timing_repeats must be positive")
    cutoff_parameter = calibration.get("real_space_cutoff_parameter", "rc")
    cutoffs = calibration.get("real_space_cutoffs_bohr", [])
    if not cutoffs:
        raise ValueError("calibration.real_space_cutoffs_bohr must not be empty")
    pme_settings_list = calibration.get("pme_settings", [{}])
    if not pme_settings_list:
        raise ValueError("calibration.pme_settings must not be empty")

    energy_tolerance = float(calibration.get("energy_tolerance_meV_per_water", 0.1))
    force_tolerance = float(calibration.get("force_tolerance_meV_A_per_water", 0.5))
    pyscme.set_num_threads(threads)

    # The final equilibrated state is the accuracy baseline. This preserves the
    # exact box, molecular geometry, and SCME controls used by the simulation.
    baseline_parameters = copy.deepcopy(settings["scme_parameters"])
    baseline = _evaluate(atoms, model, baseline_parameters, repeats, snapshot)
    rows = [
        _row(
            "current",
            baseline,
            baseline,
            n_waters,
            {},
            is_baseline=True,
        )
    ]
    candidates = {}
    for pme_index, configured in enumerate(pme_settings_list):
        if not isinstance(configured, dict):
            raise ValueError("Each calibration.pme_settings entry must be a mapping")
        pme_settings = {
            key: value for key, value in configured.items() if key != "label"
        }
        pme_label = configured.get("label", f"candidate_{pme_index}")
        for cutoff in cutoffs:
            cutoff = float(cutoff)
            overrides = dict(pme_settings)
            overrides[cutoff_parameter] = cutoff
            label = f"{pme_label}_rc_{cutoff:g}"
            candidate_parameters = _parameters_with_candidate(
                baseline_parameters, cutoff_parameter, cutoff, pme_settings
            )
            candidate = _evaluate(atoms, model, candidate_parameters, repeats, snapshot)
            candidates[label] = {
                "parameters": candidate_parameters,
                "observables": candidate,
                "overrides": overrides,
            }
            rows.append(_row(label, candidate, baseline, n_waters, overrides))

    eligible = [
        row
        for row in rows[1:]
        if row["energy_error_meV_per_water"] <= energy_tolerance
        and row["force_rms_meV_A_per_water"] <= force_tolerance
    ]
    fastest = min(
        eligible, key=lambda row: row["walltime_median_seconds"], default=None
    )
    if fastest is None:
        status = "no_acceptable_candidate"
    elif fastest["walltime_median_seconds"] < baseline["walltime_median_seconds"]:
        status = "found"
    else:
        status = "no_faster_candidate"

    selected = None
    if fastest is not None:
        selected = candidates[fastest["label"]]
    recommendation = {
        "status": status,
        "sample": settings.get("sample"),
        "stage": "equilibration",
        "threads": threads,
        "n_atoms": len(atoms),
        "n_waters": n_waters,
        "criteria": {
            "energy_tolerance_meV_per_water": energy_tolerance,
            "force_tolerance_meV_A_per_water": force_tolerance,
            "timing_repeats": repeats,
        },
        "baseline": rows[0],
        "recommended": fastest,
        "recommended_scme_parameters": (
            selected["parameters"] if selected is not None else None
        ),
        "recommended_electrostatic_overrides": (
            {"electrostatic": selected["overrides"]} if selected is not None else None
        ),
        "candidate_count": len(rows) - 1,
    }
    _write_table(output_table, rows)
    path = Path(output_recommendation)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_value(recommendation), indent=2, allow_nan=False))


if __name__ == "__main__":
    import sys

    from snakemake.script import snakemake

    sys.path.insert(0, str(Path(snakemake.input.helper).parent))
    sys.path.insert(0, str(Path(snakemake.input.parameter_helper).parent))
    from scme_settings import snapshot

    main(
        snakemake.input.state,
        snakemake.input.settings,
        snakemake.output.table,
        snakemake.output.recommendation,
        snakemake.threads,
        snapshot,
    )
