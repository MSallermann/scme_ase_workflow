"""Exercise the complete water workflow on short, isolated simulations."""

import json
from pathlib import Path
import shutil
import subprocess

from ase.io import read
import numpy as np
import polars as pl
import pytest
import yaml


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    root = Path(__file__).resolve().parents[1]
    work = tmp_path_factory.mktemp("water_workflow")
    for directory in ("workflow", "resources"):
        shutil.copytree(root / directory, work / directory)
    shutil.copyfile(root / "scme_parameters.toml", work / "scme_parameters.toml")
    config = yaml.safe_load((root / "config.yml").read_text())
    config.update(
        samples_file="samples.json",
        results_folder="results",
        threads=1,
        timestep_fs=0.5,
        barostat_interval=2,
        equilibration_ps=0.002,
        production_ps=0.002,
        sample_interval=1,
        trajectory_interval=1,
        block_size=2,
        box_scale=1.02,
        water_boxes={
            "smoke": dict(
                monomer_xyz="resources/water.xyz",
                n_molecules=8,
                box_lengths=[9.0, 9.0, 9.0],
                tolerance_A=2.0,
                seed=12345,
            )
        },
    )
    samples = {
        f"{model}_{ensemble}": dict(
            input_xyz="results/waterboxes/smoke/water.xyz",
            model=model,
            ensemble=ensemble,
        )
        for model in ("rigid", "flexible")
        for ensemble in ("NVE", "NVT", "NPT")
    }
    samples["flexible_NVE"]["scme_parameters"] = {
        "electrostatic": {
            "backend": "particle_mesh",
            "pme_grid": [8, 8, 8],
            "ewald_reciprocal_cutoff": 1.0,
        }
    }
    samples["rigid_NVE"]["scme_parameters"] = {
        "potential": {"static_dipole_moment_reference": [0.0, 0.0, 0.7]},
        "electrostatic": {"rc": 16.0},
    }
    (work / "config.yml").write_text(yaml.safe_dump(config))
    (work / "samples.json").write_text(json.dumps(samples))
    command = ["snakemake", "--cores", "1", "--local-cores", "1"]
    run = subprocess.run(command, cwd=work, capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    return work / "results"


@pytest.mark.parametrize("model", ["rigid", "flexible"])
@pytest.mark.parametrize("ensemble", ["NVE", "NVT", "NPT"])
def test_simulation_and_analysis(results, model, ensemble):
    sample = f"{model}_{ensemble}"
    initial = read(results / "prepared" / sample / "state.traj")
    np.testing.assert_allclose(initial.cell.lengths(), np.full(3, 9.0 * 1.02))
    for stage in ("equilibration", "production"):
        directory = results / stage / sample
        frames = read(directory / "trajectory.traj", index=":")
        final = read(directory / "state.traj")
        for key in ("positions", "momenta"):
            np.testing.assert_allclose(frames[0].arrays[key], initial.arrays[key])
            np.testing.assert_allclose(frames[-1].arrays[key], final.arrays[key])
        np.testing.assert_allclose(frames[0].cell, initial.cell)
        if ensemble != "NPT":
            np.testing.assert_allclose(final.cell, initial.cell)
        if model == "rigid":
            for i in range(0, len(final), 3):
                for a, b in ((0, 1), (0, 2), (1, 2)):
                    np.testing.assert_allclose(
                        final.get_distance(i + a, i + b, mic=True),
                        initial.get_distance(i + a, i + b, mic=True),
                        atol=1e-10,
                    )
        data = pl.read_csv(directory / "properties.csv")
        assert np.isfinite(data.to_numpy()).all()
        assert data["nsteps"].to_list() == [0, 1, 2, 3, 4]
        np.testing.assert_allclose(
            data["total_energy"], data["potential_energy"] + data["kinetic_energy"]
        )
        metadata = json.loads((directory / "metadata.json").read_text())
        assert metadata["steps"] == 4 and metadata["threads"] == 1
        assert metadata["thread_allocation"] == 1
        assert (
            f"selected_threads: {metadata['threads']}"
            in (results / "thread_benchmark" / f"{sample}.txt").read_text()
        )
        resolved = json.loads((directory / "settings.json").read_text())
        effective = resolved["effective_scme_parameters"]
        assert effective["potential"]["dms"] == (model == "flexible")
        expected_backend = "particle_mesh" if sample == "flexible_NVE" else "cutoff"
        assert effective["electrostatic"]["backend"] == expected_backend
        assert effective["electrostatic"]["external_permittivity"] == "inf"
        if sample == "rigid_NVE":
            assert effective["electrostatic"]["rc"] == 16.0
            assert effective["potential"]["static_dipole_moment_reference"] == [
                0.0,
                0.0,
                0.7,
            ]
        assert resolved["scme_parameter_source"]["text"]
        assert effective["implementation"]["extension_sha256"]
        assert metadata["effective_scme_parameters"] == effective
        if ensemble == "NPT":
            assert metadata["integrator_parameters"]["barostat_interval"] == 2
        initial = final
    summary = json.loads((results / "analysis" / sample / "summary.json").read_text())
    assert summary["n_samples"] == 4 and summary["n_blocks"] == 2
    np.testing.assert_allclose(
        summary["potential_energy_mean"], data["potential_energy"][1:].mean()
    )
    assert (results / "analysis" / sample / "diagnostics.png").stat().st_size > 0
    assert pl.read_csv(results / "summary.csv").height == 6
