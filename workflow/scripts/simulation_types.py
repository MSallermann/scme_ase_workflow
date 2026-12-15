"""Allowed water models and thermodynamic ensembles for the workflow."""

from enum import Enum


class Model(str, Enum):
    """SCME water model, retaining its configuration-file spelling."""

    RIGID = "rigid"
    FLEXIBLE = "flexible"


class Ensemble(str, Enum):
    """Thermodynamic ensemble supported by the simulation runner."""

    NVE = "NVE"
    NVT = "NVT"
    NPT = "NPT"
