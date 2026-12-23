"""Periodic box for the OpenMM system.

Sources, in the order ``auto`` tries them: the suite's ``moleditpy_cell``
molecule property, the CIF Viewer panel's lattice, then a box around the
molecule with padding.  ``lengths`` and ``none`` are explicit user choices.

PDB CRYST1 records describe the cell by lengths and angles, and OpenMM builds
the box vectors in the standard orientation (a along x, b in the xy plane).
Coordinates are therefore re-expressed in that orientation through fractional
coordinates, which is a rigid rotation for a right-handed lattice.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from .cell_model import (
    OCCUPANCY_PROPERTY,
    SITE_LABEL_PROPERTY,
    cell_from_viewer_structure,
    cell_vectors,
    lattice_parameters,
    molecule_cell_from_property,
    structure_warnings,
)

CELL_PROPERTY = "moleditpy_cell"


#: Shown when the box is that of a crystal the CIF Viewer could not expand.
INCOMPLETE_CRYSTAL = (
    "The CIF Viewer holds only the asymmetric unit of this crystal. If the atoms were taken "
    "from it, atoms are missing from the cell."
)


@dataclass
class CellSpec:
    lattice: np.ndarray  # rows are cell vectors, Angstrom
    origin: np.ndarray
    pbc: tuple[bool, bool, bool] = (True, True, True)
    source: str = ""
    incomplete: bool = False  # the CIF Viewer lacks part of the crystal


@dataclass
class Box:
    coords: np.ndarray  # Angstrom, in the box frame
    lengths: tuple[float, float, float] | None = None
    angles: tuple[float, float, float] | None = None
    source: str = "none"
    notes: list[str] = field(default_factory=list)
    fitted: bool = False  # drawn around the molecule, so nothing can cross a face

    @property
    def periodic(self) -> bool:
        return self.lengths is not None

    def describe(self) -> str:
        if not self.periodic:
            return "No periodic box (non-periodic system)."
        a, b, c = self.lengths
        al, be, ga = self.angles
        text = f"{a:.3f} x {b:.3f} x {c:.3f} A"
        if max(abs(al - 90), abs(be - 90), abs(ga - 90)) > 1e-3:
            text += f", angles {al:.2f} / {be:.2f} / {ga:.2f} deg"
        return f"{text} (from {self.source})"


def parse_cell_json(text: str, source: str = CELL_PROPERTY) -> CellSpec:
    """Parse the suite's cell JSON; raises ValueError when unusable."""
    try:
        data = json.loads(text)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{source} is not valid JSON: {exc}") from None
    if not isinstance(data, dict):
        raise ValueError(f"{source} must be a JSON object")  # noqa: TRY004 - callers expect ValueError
    version = data.get("version", 1)
    if type(version) is not int or version != 1:
        raise ValueError(
            f"{source}: unsupported cell record version {version!r}; this plugin reads version 1"
        )
    try:
        lattice = np.asarray(data.get("lattice"), dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{source} has no 3x3 lattice") from exc
    if lattice.shape != (3, 3) or not np.all(np.isfinite(lattice)):
        raise ValueError(f"{source} has no 3x3 lattice")
    if abs(float(np.linalg.det(lattice))) < 1e-6:
        raise ValueError(f"{source}: the cell has no volume")
    try:
        origin = np.asarray(data.get("origin", [0.0, 0.0, 0.0]), dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{source}: 'origin' must be three numbers") from exc
    if origin.shape != (3,) or not np.all(np.isfinite(origin)):
        raise ValueError(f"{source}: 'origin' must be three numbers")
    pbc = data.get("pbc", [True, True, True])
    if (
        not isinstance(pbc, (list, tuple))
        or len(pbc) != 3
        or not all(isinstance(v, bool) for v in pbc)
    ):
        raise ValueError(f"{source}: 'pbc' must be three booleans")
    return CellSpec(lattice, origin, tuple(pbc), source)


def cell_from_molecule(mol) -> CellSpec | None:
    """The ``moleditpy_cell`` property of an RDKit molecule, or None."""
    if mol is None:
        return None
    try:
        if not mol.HasProp(CELL_PROPERTY):
            return None
        return parse_cell_json(mol.GetProp(CELL_PROPERTY), "the molecule's moleditpy_cell")
    except ValueError:
        raise
    except Exception:  # noqa: BLE001 - pragma: no cover - non-RDKit objects
        return None


def crystal_warnings(mol, record="") -> list[str]:
    """Warnings a crystal shown by another generator brought along; ``record`` is the kept cell."""
    try:
        if mol.HasProp(CELL_PROPERTY):
            record = mol.GetProp(CELL_PROPERTY)
        if not record:
            return []
        notes = json.loads(record)
        if not (notes.get("incomplete") or notes.get("vacancies")) and not any(
            atom.HasProp(OCCUPANCY_PROPERTY) or atom.HasProp(SITE_LABEL_PROPERTY)
            for atom in mol.GetAtoms()
        ):
            return []  # not worth building a cell of a large MD system
        # The shared reader takes fully periodic records only; a slab lacks its atoms as well.
        mol = type(mol)(mol)
        mol.SetProp(CELL_PROPERTY, json.dumps({**notes, "pbc": [True, True, True]}))
        cell = molecule_cell_from_property(mol)
        return [] if cell is None else structure_warnings(cell)
    except (AttributeError, TypeError, ValueError):
        return []  # an unusable record is reported where the box is read


def viewer_shows_part(structure) -> bool:
    """True when the CIF Viewer holds only the asymmetric unit of a crystal."""
    if not getattr(structure, "is_asymmetric_unit_only", False):
        return False
    try:
        return bool(cell_from_viewer_structure(structure, expand_asymmetric=False).incomplete)
    except (AttributeError, TypeError, ValueError):
        return False


def cell_from_viewer(widget) -> CellSpec | None:
    """Lattice of the structure shown in the CIF Viewer panel, or None."""
    structure = getattr(widget, "structure", None) if widget is not None else None
    lattice = getattr(structure, "lattice", None)
    if lattice is None:
        return None
    lattice = np.asarray(lattice, dtype=float)
    if lattice.shape != (3, 3):
        return None
    return CellSpec(
        lattice,
        np.zeros(3),
        (True, True, True),
        "the CIF Viewer panel",
        viewer_shows_part(structure),
    )


def cell_to_json(lattice, origin=(0.0, 0.0, 0.0), pbc=(True, True, True)) -> str:
    return json.dumps(
        {
            "version": 1,
            "lattice": [[float(v) for v in row] for row in np.asarray(lattice, dtype=float)],
            "origin": [float(v) for v in origin],
            "pbc": [bool(p) for p in pbc],
        }
    )


def box_from_cell(coords: np.ndarray, spec: CellSpec) -> Box:
    lattice = np.asarray(spec.lattice, dtype=float)
    det = float(np.linalg.det(lattice))
    if abs(det) < 1e-9:
        raise ValueError(f"The cell from {spec.source} has zero volume.")
    if det < 0:
        raise ValueError(
            f"The cell from {spec.source} is left-handed; OpenMM needs a right-handed "
            "cell. Swap two cell vectors in the builder."
        )
    lengths, angles = lattice_parameters(lattice)
    standard = cell_vectors(lengths, angles)
    fractional = (np.asarray(coords, dtype=float) - spec.origin) @ np.linalg.inv(lattice)
    rotated_coords = fractional @ standard
    # Enforce OpenMM reduced periodic box vector conditions:
    # a_x >= 2|b_x|, a_x >= 2|c_x|, b_y >= 2|c_y| via unimodular lattice reduction.
    a_v, b_v, c_v = standard[0].copy(), standard[1].copy(), standard[2].copy()
    c_v = c_v - round(c_v[1] / b_v[1]) * b_v if b_v[1] else c_v
    c_v = c_v - round(c_v[0] / a_v[0]) * a_v if a_v[0] else c_v
    b_v = b_v - round(b_v[0] / a_v[0]) * a_v if a_v[0] else b_v
    reduced = np.vstack([a_v, b_v, c_v])
    reduced_applied = not np.allclose(reduced, standard, atol=1e-6)
    if reduced_applied:
        lengths, angles = lattice_parameters(reduced)
    box = Box(rotated_coords, tuple(lengths), tuple(angles), spec.source)
    if spec.incomplete:
        box.notes.append(INCOMPLETE_CRYSTAL)
    if not all(spec.pbc):
        box.notes.append(
            f"The cell from {spec.source} is not periodic along every axis; OpenMM is "
            "periodic in all three directions or none, so the cell is used as fully periodic."
        )
    if not np.allclose(standard, lattice, atol=1e-6):
        box.notes.append(
            "The cell was rotated into OpenMM's orientation (a along x, b in the xy plane); "
            "coordinates were rotated with it."
        )
    if reduced_applied:
        box.notes.append(
            "The triclinic cell was reduced to OpenMM's reduced box vector form."
        )
    return box


def box_from_padding(coords: np.ndarray, padding: float) -> Box:
    coords = np.asarray(coords, dtype=float)
    if len(coords) == 0:
        raise ValueError("The molecule has no atoms.")
    low, high = coords.min(axis=0), coords.max(axis=0)
    lengths = np.maximum(high - low + 2.0 * float(padding), 1.0)
    shifted = coords - low + float(padding)
    return Box(
        shifted,
        tuple(float(v) for v in lengths),
        (90.0, 90.0, 90.0),
        f"the molecule's extent plus {float(padding):g} A padding",
        fitted=True,
    )


def make_whole(box: Box, bonds: Sequence[tuple[int, int]]) -> tuple[int, int]:
    """Move atoms by whole cell vectors so that every bond is as short as it can be.

    Changes ``box.coords``; returns the number of molecules that were cut and the number
    left alone because they are bonded to their own periodic image.
    """
    lattice = cell_vectors(box.lengths, box.angles)
    fractional = box.coords @ np.linalg.inv(lattice)
    neighbours: dict[int, list[tuple[int, tuple[int, ...]]]] = {}
    for i, j in bonds:
        step = tuple(int(v) for v in np.rint(fractional[i] - fractional[j]))
        neighbours.setdefault(i, []).append((j, step))
        neighbours.setdefault(j, []).append((i, tuple(-v for v in step)))
    shifts: dict[int, tuple[int, ...]] = {}
    whole = endless = 0
    for start in neighbours:
        if start in shifts:
            continue
        shifts[start] = (0, 0, 0)
        members, consistent = [start], True
        for atom in members:
            for other, step in neighbours[atom]:
                shift = tuple(a + b for a, b in zip(shifts[atom], step))
                if other not in shifts:
                    shifts[other] = shift
                    members.append(other)
                elif shifts[other] != shift:
                    consistent = False
        if not consistent:
            endless += 1
        elif any(any(shifts[atom]) for atom in members):
            whole += 1
            for atom in members:
                box.coords[atom] = box.coords[atom] + np.asarray(shifts[atom], dtype=float) @ lattice
    return whole, endless


def box_from_lengths(coords: np.ndarray, lengths: Sequence[float]) -> Box:
    coords = np.asarray(coords, dtype=float)
    lengths = tuple(float(v) for v in lengths)
    if min(lengths) <= 0:
        raise ValueError("Box lengths must be positive.")
    centre = (coords.min(axis=0) + coords.max(axis=0)) / 2.0 if len(coords) else np.zeros(3)
    shifted = coords - centre + np.asarray(lengths) / 2.0
    box = Box(shifted, lengths, (90.0, 90.0, 90.0), "the box lengths entered in the dialog")
    extent = coords.max(axis=0) - coords.min(axis=0) if len(coords) else np.zeros(3)
    if np.any(extent > np.asarray(lengths)):
        box.notes.append("The molecule is larger than the box along at least one axis.")
    return box


def resolve_box(
    coords, mode: str, molecule_cell=None, viewer_cell=None, padding: float = 10.0, lengths=(30.0, 30.0, 30.0)
) -> Box:
    """Pick the box for ``mode`` in ``auto``/``molecule``/``cif``/``padding``/``lengths``/``none``."""
    coords = np.asarray(coords, dtype=float).reshape(-1, 3)
    if mode == "none":
        return Box(coords.copy(), source="none")
    if mode == "padding":
        return box_from_padding(coords, padding)
    if mode == "lengths":
        return box_from_lengths(coords, lengths)
    if mode in ("auto", "molecule") and molecule_cell is not None:
        return box_from_cell(coords, molecule_cell)
    if mode == "molecule":
        raise ValueError("The current molecule has no moleditpy_cell property.")
    if mode in ("auto", "cif") and viewer_cell is not None:
        return box_from_cell(coords, viewer_cell)
    if mode == "cif":
        raise ValueError("The CIF Viewer panel is not open or holds no structure.")
    box = box_from_padding(coords, padding)
    box.notes.append("No cell was found on the molecule or in the CIF Viewer; a padded box is used.")
    return box
