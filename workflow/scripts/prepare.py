"""Resolve one sample into a reusable initial state and explicit settings."""

import json
from pathlib import Path

import numpy as np
from ase.io import read, write
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary


def main(input_xyz, output_state, output_settings, settings):
    from simulation_types import Model, Ensemble
    from water_md import constrain_water, scale_molecular_box
    from scme_settings import load_parameters, json_value

    settings["scme_parameters"], settings["scme_parameter_source"] = load_parameters(
        settings["scme_parameters_file"], settings.get("scme_parameters", {})
    )

    model = Model(settings["model"])
    Ensemble(settings["ensemble"])
    atoms = read(input_xyz)
    if settings.get("box_lengths") is not None:
        atoms.set_cell(settings["box_lengths"])
    if atoms.cell.rank != 3:
        raise ValueError("Supply an input cell or box_lengths in samples.json")
    if not np.array_equal(atoms.numbers, np.tile([8, 1, 1], len(atoms) // 3)):
        raise ValueError("Input atoms must be ordered in OHH triples")
    atoms.set_pbc(True)
    atoms.set_constraint()
    scale_molecular_box(atoms, settings.get("box_scale", 1.0))
    if model is Model.RIGID:
        constrain_water(atoms)
    # Initialize once. Equilibration and production retain the resulting state.
    MaxwellBoltzmannDistribution(
        atoms,
        temperature_K=settings["temperature_K"],
        rng=np.random.default_rng(settings["seed"]),
    )
    Stationary(atoms)
    Path(output_state).parent.mkdir(parents=True, exist_ok=True)
    write(output_state, atoms)
    Path(output_settings).write_text(
        json.dumps(json_value(settings), indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    import sys
    from snakemake.script import snakemake

    sys.path.insert(0, str(Path(snakemake.input.helper).parent))
    sys.path.insert(0, str(Path(snakemake.input.types).parent))
    main(
        snakemake.input.xyz,
        snakemake.output.state,
        snakemake.output.settings,
        dict(snakemake.params.settings),
    )
