"""Check pressure blocks independently of SCME force accuracy."""

import sys
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.md.nptberendsen import NPTBerendsen

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workflow" / "scripts"))
from water_md import IntervalNPTBerendsen, MolecularNPTBerendsen


class CountingCalculator(Calculator):
    implemented_properties = ["energy", "forces", "stress"]

    def __init__(self):
        super().__init__()
        self.calls = 0
        self.cell_changes = 0
        self.previous_cell = None

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        self.calls += 1
        if self.previous_cell is not None:
            self.cell_changes += not np.array_equal(self.previous_cell, atoms.cell)
        self.previous_cell = atoms.cell.copy()
        super().calculate(atoms, properties, system_changes)
        self.results = dict(
            energy=0.0,
            forces=np.zeros((len(atoms), 3)),
            stress=np.array([-0.01] * 3 + [0.0] * 3),
        )


def make_atoms():
    atoms = Atoms(
        "OHH", positions=[[2, 2, 2], [3, 2, 2], [2, 3, 2]], cell=[10, 10, 10], pbc=True
    )
    atoms.set_momenta([[0.1, 0.2, 0.1], [-0.1, 0.1, 0.2], [0.2, -0.1, 0.1]])
    atoms.calc = CountingCalculator()
    return atoms


def dynamics(atoms, integrator=IntervalNPTBerendsen, **kwargs):
    return integrator(
        atoms,
        timestep=0.01,
        temperature_K=300,
        taut=1.0,
        taup=10.0,
        pressure_au=0.001,
        compressibility_au=0.1,
        fixcm=False,
        **kwargs
    )


def test_interval_one_matches_ase():
    reference, blocked = make_atoms(), make_atoms()
    dynamics(reference, NPTBerendsen).run(5)
    dynamics(blocked).run(5)
    np.testing.assert_allclose(blocked.cell, reference.cell, rtol=1e-14)
    np.testing.assert_allclose(blocked.positions, reference.positions, rtol=1e-14)
    np.testing.assert_allclose(
        blocked.get_momenta(), reference.get_momenta(), rtol=1e-14
    )


@pytest.mark.parametrize("interval, calls, changes", [(1, 81, 40), (20, 43, 2)])
def test_blocks_reduce_calculator_calls(interval, calls, changes):
    atoms = make_atoms()
    runner = dynamics(atoms, barostat_interval=interval)
    runner.run(13)
    runner.run(27)
    assert atoms.calc.calls == calls
    assert atoms.calc.cell_changes == changes
    assert runner.todict()["barostat_interval"] == interval


@pytest.mark.parametrize("integrator", [IntervalNPTBerendsen, MolecularNPTBerendsen])
def test_averaged_pressure_and_block_duration(integrator):
    atoms = make_atoms()
    atoms.set_momenta(np.zeros((3, 3)))
    initial_positions = atoms.positions.copy()
    initial_cell = atoms.cell.copy()
    runner = dynamics(atoms, integrator, barostat_interval=2)
    runner.scale_positions_and_cell()
    np.testing.assert_array_equal(atoms.cell, initial_cell)
    atoms.calc.results["stress"] = np.array([-0.03] * 3 + [0.0] * 3)
    runner.scale_positions_and_cell()
    expected_scale = 1 + 2 * runner.dt / runner.taup * runner.compressibility / 3 * (
        0.02 - runner.pressure
    )
    np.testing.assert_allclose(atoms.cell, expected_scale * initial_cell, rtol=1e-14)
    if integrator is MolecularNPTBerendsen:
        np.testing.assert_allclose(
            atoms.positions - atoms.positions[0],
            initial_positions - initial_positions[0],
            atol=1e-14,
        )
    assert runner._pressure_samples == 0


@pytest.mark.parametrize("interval", [0, -1, 1.5])
def test_invalid_interval(interval):
    with pytest.raises(ValueError, match="positive integer"):
        dynamics(make_atoms(), barostat_interval=interval)
