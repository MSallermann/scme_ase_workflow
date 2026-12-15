"""Run one equilibration or production stage, retaining cell and momenta."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pyscme
from ase import units
from ase.io import read, write, Trajectory
from ase.md.langevin import Langevin
from ase.md.nptberendsen import NPTBerendsen
from ase.md.verlet import VelocityVerlet
from ase_extras.property_writer import PropertyWriter


def main(input_state, settings_file, outputs, logfile, stage, threads):
    from simulation_types import Model, Ensemble
    from scme_settings import snapshot, json_value
    import ase
    from water_md import MolecularNPTBerendsen, density, make_calculator, pressure

    settings = json.loads(Path(settings_file).read_text())
    model = Model(settings["model"])
    ensemble = Ensemble(settings["ensemble"])
    atoms = read(input_state)
    rigid = model is Model.RIGID
    pyscme.set_num_threads(threads)
    make_calculator(atoms, settings)
    Path(outputs["state"]).parent.mkdir(parents=True, exist_ok=True)
    dt = settings["timestep_fs"] * units.fs
    common = dict(timestep=dt, logfile=logfile, loginterval=settings["sample_interval"])
    if ensemble is Ensemble.NVT:
        dynamics = Langevin(
            atoms,
            temperature_K=settings["temperature_K"],
            friction=1 / (settings["thermostat_time_fs"] * units.fs),
            fixcm=False,
            rng=np.random.default_rng(
                np.random.SeedSequence([settings["seed"], stage == "production"])
            ),
            **common,
        )
    elif ensemble is Ensemble.NPT:
        integrator = MolecularNPTBerendsen if rigid else NPTBerendsen
        dynamics = integrator(
            atoms,
            temperature_K=settings["temperature_K"],
            pressure_au=settings["pressure_bar"] * 1e5 * units.Pascal,
            taut=settings["thermostat_time_fs"] * units.fs,
            taup=settings["barostat_time_fs"] * units.fs,
            compressibility_au=settings["compressibility_per_bar"]
            / (1e5 * units.Pascal),
            fixcm=False,
            **common,
        )
    elif ensemble is Ensemble.NVE:
        dynamics = VelocityVerlet(atoms, **common)
    else:
        raise ValueError(f"No integrator implemented for {ensemble}")

    steps = round(settings[stage + "_ps"] * 1000 / settings["timestep_fs"])
    resolved = dict(
        settings,
        stage=stage,
        steps=steps,
        threads=threads,
        integrator=type(dynamics).__name__,
        integrator_parameters=dynamics.todict(),
        fixcm=False,
        rng_seed_sequence=[settings["seed"], int(stage == "production")],
        effective_scme_parameters=snapshot(atoms.calc, settings["scme_parameters"]),
        initial_cell_A=atoms.cell.array.tolist(),
        ase_masses_amu=atoms.get_masses().tolist(),
        constraints=[constraint.todict() for constraint in atoms.constraints],
        software=dict(ase=ase.__version__, numpy=np.__version__),
    )
    # Save the resolved configuration before integrating, alongside a restart state.
    Path(outputs["settings"]).write_text(
        json.dumps(json_value(resolved), indent=2, allow_nan=False)
    )
    write(outputs["initial_state"], atoms)
    writer = PropertyWriter(
        atoms=atoms,
        dyn=dynamics,
        file=outputs["properties"],
        properties=[
            "nsteps",
            "temperature",
            "potential_energy",
            "kinetic_energy",
            "total_energy",
        ],
        callback_properties=[
            # SCME already stores these whole-box contributions in eV after each
            # force calculation; reuse them without another SCF calculation.
            (
                "energy_electrostatic",
                lambda a, d: a.calc.results["energy_electrostatic"],
            ),
            ("energy_dispersion", lambda a, d: a.calc.results["energy_dispersion"]),
            ("energy_core", lambda a, d: a.calc.results["energy_core"]),
            ("energy_monomer", lambda a, d: a.calc.results["energy_monomer"]),
            ("time_ps", lambda a, d: d.nsteps * settings["timestep_fs"] / 1000),
            ("volume_A3", lambda a, d: a.get_volume()),
            ("density_g_cm3", lambda a, d: density(a)),
            ("pressure_bar", lambda a, d: pressure(a, rigid)),
        ],
    )
    writer.rethrow = True
    dynamics.attach(writer.log, interval=settings["sample_interval"])
    start = perf_counter()
    try:
        with Trajectory(outputs["trajectory"], "w", atoms) as trajectory:
            dynamics.attach(trajectory.write, interval=settings["trajectory_interval"])
            dynamics.run(steps)
        write(outputs["state"], atoms)
        metadata = dict(
            resolved,
            elapsed_seconds=perf_counter() - start,
            final_density_g_cm3=density(atoms),
            final_pressure_bar=pressure(atoms, rigid),
        )
        Path(outputs["metadata"]).write_text(
            json.dumps(json_value(metadata), indent=2, allow_nan=False)
        )
    finally:
        dynamics.close()


if __name__ == "__main__":
    import sys
    from snakemake.script import snakemake

    sys.path.insert(0, str(Path(snakemake.input.helper).parent))
    sys.path.insert(0, str(Path(snakemake.input.types).parent))
    main(
        snakemake.input.state,
        snakemake.input.settings,
        dict(snakemake.output.items()),
        str(snakemake.log[0]),
        snakemake.params.stage,
        snakemake.threads,
    )
