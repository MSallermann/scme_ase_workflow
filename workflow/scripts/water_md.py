"""SCME setup, pressure estimators, and rigid-water pressure coupling."""

import numpy as np
import pyscme
from ase import units
from ase.constraints import FixBondLengths
from ase.geometry import find_mic
from ase.md.nptberendsen import NPTBerendsen
from ase.md.verlet import VelocityVerlet
from pyscme.parameters import parameter_H2O
from pyscme.scme_calculator import SCMECalculator
from simulation_types import Model


def whole_molecules(atoms):
    """Return contiguous OHH molecules, including those crossing a cell face."""
    positions = atoms.positions.reshape(-1, 3, 3).copy()
    offsets = positions - positions[:, :1]
    offsets = find_mic(offsets.reshape(-1, 3), atoms.cell, atoms.pbc)[0]
    return positions[:, :1] + offsets.reshape(-1, 3, 3)


def scale_molecular_box(atoms, factor):
    """Scale cell lengths and water COMs in place, preserving internal geometry.

    The positive, dimensionless factor changes the volume by factor**3.
    OHH molecules are made whole before scaling; momenta are unchanged.
    """
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError("box_scale must be finite and positive")
    positions = whole_molecules(atoms)
    masses = atoms.get_masses().reshape(-1, 3)
    centers = np.einsum("ma,mai->mi", masses, positions) / masses.sum(axis=1)[:, None]
    # Translate whole molecules instead of stretching bonds with scale_atoms=True.
    positions += ((factor - 1) * centers)[:, None, :]
    atoms.set_cell(factor * atoms.cell, scale_atoms=False)
    atoms.set_positions(positions.reshape(-1, 3), apply_constraint=False)


def constrain_water(atoms):
    """Fix both OH distances and the HH distance at their input values."""
    pairs = [
        (i + a, i + b)
        for i in range(0, len(atoms), 3)
        for a, b in [(0, 1), (0, 2), (1, 2)]
    ]
    atoms.set_constraint(FixBondLengths(pairs))


def make_calculator(atoms, settings):
    """Use packaged fixed moments/polarizabilities and optional DMS/QMS."""
    from scme_settings import apply_parameters

    rigid = Model(settings["model"]) is Model.RIGID
    calculator = SCMECalculator(atoms=atoms)
    parameter_H2O.Assign_parameters_H2O(calculator.scme)
    calculator.scme.dms = not rigid
    calculator.scme.qms = not rigid
    calculator.scme.virial_formulation = (
        pyscme.VirialFormulation.molecular if rigid else pyscme.VirialFormulation.atomic
    )
    # Apply overrides after the packaged references and model defaults.
    apply_parameters(calculator.scme, settings["scme_parameters"])
    return calculator


def density(atoms):
    """Return density in g/cm^3."""
    return atoms.get_masses().sum() * 1.66053906660 / atoms.get_volume()


def stress(atoms, rigid):
    """Return total stress in eV/angstrom^3 with a consistent kinetic term."""
    result = atoms.get_stress(voigt=False, include_ideal_gas=not rigid)
    if rigid:
        momenta = atoms.get_momenta().reshape(-1, 3, 3).sum(axis=1)
        masses = atoms.get_masses().reshape(-1, 3).sum(axis=1)
        # Molecular virial pairs with COM translation, excluding rotation.
        result -= (
            np.einsum("mi,mj,m->ij", momenta, momenta, 1 / masses) / atoms.get_volume()
        )
    return result


def pressure(atoms, rigid):
    """Return pressure including kinetic stress, in bar."""
    return -np.trace(stress(atoms, rigid)) / (3 * 1e5 * units.Pascal)


class IntervalNPTBerendsen(NPTBerendsen):
    """Average pressure over fixed time blocks before Berendsen coupling.

    The coupling timestep is the block duration; thermostat and atomic motion
    retain the MD timestep. This remains a weak-coupling, not exact-NPT, method.
    """

    molecular = False

    def __init__(self, *args, barostat_interval=1, **kwargs):
        if not isinstance(barostat_interval, int) or barostat_interval < 1:
            raise ValueError("barostat_interval must be a positive integer")
        self.barostat_interval = barostat_interval
        self._pressure_sum = 0.0
        self._pressure_samples = 0
        super().__init__(*args, **kwargs)

    def todict(self):
        result = super().todict()
        result["barostat_interval"] = self.barostat_interval
        return result

    def scale_positions_and_cell(self):
        self._pressure_sum -= np.trace(stress(self.atoms, self.molecular)) / 3
        self._pressure_samples += 1
        if self._pressure_samples < self.barostat_interval:
            return
        mean_pressure = self._pressure_sum / self._pressure_samples
        scale = (
            1
            - self.barostat_interval
            * self.dt
            / self.taup
            * self.compressibility
            / 3
            * (self.pressure - mean_pressure)
        )
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(
                "Invalid Berendsen cell scale; reduce the coupling interval"
            )
        if self.molecular:
            scale_molecular_box(self.atoms, scale)
        else:
            self.atoms.set_cell(scale * self.atoms.cell, scale_atoms=True)
        self._pressure_sum = 0.0
        self._pressure_samples = 0


class MolecularNPTBerendsen(IntervalNPTBerendsen):
    """Berendsen coupling of rigid molecular centers, with RATTLE integration."""

    molecular = True

    def step(self, forces=None):
        self.scale_velocities()
        self.scale_positions_and_cell()
        # Use the constraint-corrected displacements in the RATTLE momentum update.
        return VelocityVerlet.step(self)
