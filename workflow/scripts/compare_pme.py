"""Compare PME settings with a tighter single-frame PME reference."""

import copy
import csv
import json
from pathlib import Path
import sys

import numpy as np
import pyscme
from ase.io import read


def _parameters_with_electrostatic(base, overrides):
    parameters = copy.deepcopy(base)
    parameters.setdefault("electrostatic", {}).update(overrides)
    return parameters


def _evaluate(atoms, model, parameters, threads, snapshot):
    from water_md import make_calculator

    candidate = atoms.copy()
    calculator = make_calculator(
        candidate, {"model": model, "scme_parameters": parameters}
    )
    electrostatic = calculator.scme.electrostatic_params
    energy = float(candidate.get_potential_energy())
    forces = np.asarray(candidate.get_forces(), dtype=float)
    effective = snapshot(calculator, parameters)
    return {
        "energy_eV": energy,
        "energy_electrostatic_eV": float(calculator.energy_electrostatic),
        "forces": forces,
        "effective": effective,
        "real_space_cutoff_bohr": float(electrostatic.pair_cutoff(1, 1)),
        "pme_grid": [int(value) for value in electrostatic.pme_grid],
        "ewald_alpha_inv_bohr": float(electrostatic.ewald_alpha),
        "ewald_reciprocal_cutoff_inv_bohr": float(
            electrostatic.ewald_reciprocal_cutoff
        ),
        "pme_interpolation_order": getattr(
            electrostatic, "pme_interpolation_order", None
        ),
    }


def _error_row(label, candidate, reference, n_waters):
    force_delta = candidate["forces"] - reference["forces"]
    molecule_delta = force_delta.reshape(n_waters, 3, 3)
    molecule_norms = np.linalg.norm(molecule_delta, axis=(1, 2))
    return {
        "label": label,
        "pme_grid": json.dumps(candidate["pme_grid"], separators=(",", ":")),
        "ewald_alpha_inv_bohr": candidate["ewald_alpha_inv_bohr"],
        "ewald_reciprocal_cutoff_inv_bohr": candidate[
            "ewald_reciprocal_cutoff_inv_bohr"
        ],
        "pme_interpolation_order": candidate["pme_interpolation_order"],
        "real_space_cutoff_bohr": candidate["real_space_cutoff_bohr"],
        "energy_eV": candidate["energy_eV"],
        "energy_electrostatic_eV": candidate["energy_electrostatic_eV"],
        "energy_delta_meV_per_water": (
            candidate["energy_eV"] - reference["energy_eV"]
        )
        * 1000.0
        / n_waters,
        "energy_error_meV_per_water": abs(
            candidate["energy_eV"] - reference["energy_eV"]
        )
        * 1000.0
        / n_waters,
        # A water's force error is the RMS norm of its nine Cartesian force
        # components. The units are meV/A per water; force necessarily retains
        # the inverse-length factor even when it is averaged per molecule.
        "force_rms_meV_A_per_water": float(
            np.sqrt(np.mean(molecule_norms**2)) * 1000.0
        ),
        "force_mean_meV_A_per_water": float(np.mean(molecule_norms) * 1000.0),
        "force_max_meV_A_per_water": float(np.max(molecule_norms) * 1000.0),
    }


def _write_table(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(waterbox, output_table, output_metadata, settings, threads, mode, snapshot):
    from scme_settings import json_value, load_parameters

    scan = settings["pme_scan"]
    model = settings["model"]
    atoms = read(waterbox)
    if len(atoms) % 3:
        raise ValueError("The PME accuracy target requires OHH-ordered water molecules")
    n_waters = len(atoms) // 3

    base_parameters, source = load_parameters(
        settings["scme_parameters_file"], settings["scme_parameters"]
    )
    requested_parameters = copy.deepcopy(base_parameters)
    requested_backend = requested_parameters.get("electrostatic", {}).get(
        "backend", "cutoff"
    )
    # This target measures the current PME controls even when the main
    # simulation defaults still select the direct cutoff backend.
    base_parameters.setdefault("electrostatic", {})["backend"] = "particle_mesh"
    reference_parameters = _parameters_with_electrostatic(
        base_parameters, {"backend": "particle_mesh", **scan["reference"]}
    )

    pyscme.set_num_threads(threads)
    reference = _evaluate(atoms, model, reference_parameters, threads, snapshot)
    current = _evaluate(atoms, model, base_parameters, threads, snapshot)
    rows = [_error_row("current", current, reference, n_waters)]

    if mode == "scan":
        cutoff_parameter = scan.get("real_space_cutoff_parameter", "rc_dip_dip")
        for pme_index, pme_overrides in enumerate(scan["pme_settings"]):
            for cutoff in scan["real_space_cutoffs_bohr"]:
                overrides = {
                    "backend": "particle_mesh",
                    **pme_overrides,
                    cutoff_parameter: cutoff,
                }
                candidate_parameters = _parameters_with_electrostatic(
                    base_parameters, overrides
                )
                candidate = _evaluate(
                    atoms,
                    model,
                    candidate_parameters,
                    threads,
                    snapshot,
                )
                rows.append(
                    _error_row(
                        f"scan_{pme_index}_rc_{cutoff:g}",
                        candidate,
                        reference,
                        n_waters,
                    )
                )

    _write_table(output_table, rows)
    metadata = {
        "waterbox": str(waterbox),
        "model": model,
        "threads": threads,
        "n_atoms": len(atoms),
        "n_waters": n_waters,
        "mode": mode,
        "parameter_source": source,
        "requested_backend": requested_backend,
        "requested_parameters": requested_parameters,
        "base_parameters": base_parameters,
        "reference_parameters": reference_parameters,
        "reference_effective_scme_parameters": reference["effective"],
        "reference_energy_eV": reference["energy_eV"],
        "reference_energy_electrostatic_eV": reference["energy_electrostatic_eV"],
        "scan_settings": scan,
    }
    Path(output_metadata).parent.mkdir(parents=True, exist_ok=True)
    Path(output_metadata).write_text(
        json.dumps(json_value(metadata), indent=2)
    )


if __name__ == "__main__":
    from snakemake.script import snakemake

    sys.path.insert(0, str(Path(snakemake.input.helper).parent))
    sys.path.insert(0, str(Path(snakemake.input.parameter_helper).parent))
    from scme_settings import snapshot

    main(
        snakemake.input.waterbox,
        snakemake.output.table,
        snakemake.output.metadata,
        dict(snakemake.params.settings),
        snakemake.threads,
        snakemake.params.mode,
        snapshot,
    )
