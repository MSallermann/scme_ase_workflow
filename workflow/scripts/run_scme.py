"""Run one equilibration or production stage, retaining cell and momenta."""

import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pyscme
from ase import units
from ase.calculators.calculator import all_changes
from ase.io import read, write, Trajectory
from ase.md.langevin import Langevin
from ase.md.verlet import VelocityVerlet
from ase_extras.property_writer import PropertyWriter


def _quick_thread_scan(atoms, settings, allocation_threads, make_calculator):
    """Time one warmed force evaluation per thread count and return the fastest one."""
    if allocation_threads < 1:
        raise ValueError("The thread allocation must be positive")

    timings = []
    for thread_count in range(1, allocation_threads + 1):
        candidate = atoms.copy()
        pyscme.set_num_threads(thread_count)
        calculator = make_calculator(candidate, settings)
        try:
            calculator.calculate(
                candidate,
                properties=["energy", "forces"],
                system_changes=all_changes,
            )
            start = perf_counter()
            calculator.calculate(
                candidate,
                properties=["energy", "forces"],
                system_changes=all_changes,
            )
            timings.append((thread_count, perf_counter() - start))
        finally:
            del calculator, candidate
            gc.collect()

    selected_threads, _ = min(timings, key=lambda row: (row[1], row[0]))
    return selected_threads, timings


def _write_thread_scan(path, allocation_threads, selected_threads, timings):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "SCME thread scan",
        f"allocation_threads: {allocation_threads}",
        "threads seconds_per_force",
    ]
    lines.extend(f"{threads:7d} {seconds:.9g}" for threads, seconds in timings)
    lines.append(f"selected_threads: {selected_threads}")
    path.write_text("\n".join(lines) + "\n")


def _run_thread_scan(
    atoms, settings, allocation_threads, make_calculator, benchmark_report
):
    selected_threads, timings = _quick_thread_scan(
        atoms, settings, allocation_threads, make_calculator
    )
    _write_thread_scan(
        benchmark_report, allocation_threads, selected_threads, timings
    )
    return {
        "allocation_threads": allocation_threads,
        "selected_threads": selected_threads,
        "seconds_per_force": {
            str(threads): seconds for threads, seconds in timings
        },
        "report": str(benchmark_report),
    }


def main(
    input_state,
    settings_file,
    outputs,
    logfile,
    stage,
    allocation_threads,
    benchmark_report,
):
    from simulation_types import Model, Ensemble
    from scme_settings import json_dumps, snapshot
    import ase
    from water_md import (
        IntervalNPTBerendsen,
        MolecularNPTBerendsen,
        density,
        make_calculator,
        pressure,
    )

    settings = json.loads(Path(settings_file).read_text())
    model = Model(settings["model"])
    ensemble = Ensemble(settings["ensemble"])
    atoms = read(input_state)
    rigid = model is Model.RIGID

    thread_scan = _run_thread_scan(
        atoms, settings, allocation_threads, make_calculator, benchmark_report
    )
    selected_threads = thread_scan["selected_threads"]

    pyscme.set_num_threads(selected_threads)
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
        integrator = MolecularNPTBerendsen if rigid else IntervalNPTBerendsen
        dynamics = integrator(
            atoms,
            temperature_K=settings["temperature_K"],
            pressure_au=settings["pressure_bar"] * 1e5 * units.Pascal,
            taut=settings["thermostat_time_fs"] * units.fs,
            taup=settings["barostat_time_fs"] * units.fs,
            barostat_interval=settings.get("barostat_interval", 1),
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
        threads=selected_threads,
        thread_allocation=allocation_threads,
        thread_scan=thread_scan,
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
    Path(outputs["settings"]).write_text(json_dumps(resolved, indent=2))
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
        Path(outputs["metadata"]).write_text(json_dumps(metadata, indent=2))
    finally:
        dynamics.close()


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(snakemake.input.helper).parent))
    sys.path.insert(0, str(Path(snakemake.input.types).parent))
    main(
        snakemake.input.state,
        snakemake.input.settings,
        dict(snakemake.output.items()),
        str(snakemake.log[0]),
        snakemake.params.stage,
        snakemake.threads,
        snakemake.params.benchmark_report,
    )
