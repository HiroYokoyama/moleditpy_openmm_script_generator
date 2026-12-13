"""Regression tests for scientific, ffxml/cell, and lifecycle audit fixes (v0.2.2)."""

import numpy as np
import pytest
from helpers import document, example, formaldehyde

from openmm_script_generator import (
    cell,
    ffxml,
    generator,
    mdff,
    options,
    pdb_writer,
    system_model,
)


def test_assign_atom_names_no_infinite_loop_for_large_two_letter_element_residue():
    """2-letter elements >= 100 atoms (e.g., 150 Si) must get unique <=4-char names."""
    atoms = [
        mdff.MdffAtom(name="Si", element="Si", type="Si", charge=0.0, mass=28.085, sigma=0.3, epsilon=0.5)
        for _ in range(150)
    ]
    mt = mdff.MdffMoleculeType(name="SILICA", atoms=atoms, bonds=[], angles=[], torsions=[])
    names = ffxml.assign_atom_names(mt)
    assert len(names) == 150
    assert len(set(names)) == 150
    assert all(1 <= len(n) <= 4 for n in names)

    sys_names = system_model._element_names(list(range(150)), ["Si"] * 150)
    assert len(set(sys_names)) == 150
    assert all(1 <= len(n) <= 4 for n in sys_names)


def test_triclinic_cell_is_reduced_to_openmm_form():
    """box_from_cell must satisfy a_x >= 2|b_x|, a_x >= 2|c_x|, b_y >= 2|c_y|."""
    # Skewed monoclinic cell: a=10, b=10, c=15, beta=115 deg -> 2|c_x| = 12.68 > a_x = 10
    lat = cell.cell_vectors((10.0, 10.0, 15.0), (90.0, 115.0, 90.0))
    spec = cell.CellSpec(lattice=lat, origin=np.zeros(3), pbc=(True, True, True), source="test")
    box = cell.box_from_cell(np.array([[1.0, 1.0, 1.0]]), spec)
    vecs = cell.cell_vectors(box.lengths, box.angles)
    ax, by = vecs[0, 0], vecs[1, 1]
    bx, cx, cy = vecs[1, 0], vecs[2, 0], vecs[2, 1]
    assert ax >= 2.0 * abs(bx) - 1e-6
    assert ax >= 2.0 * abs(cx) - 1e-6
    assert by >= 2.0 * abs(cy) - 1e-6


def test_asymmetric_bonds_under_automorphism_become_extra_terms():
    t = formaldehyde()
    # Make C-H1 and C-H2 bonds have different lengths/force constants
    t["bonds"][1]["r0"] = 0.105
    t["bonds"][2]["r0"] = 0.115
    doc = mdff.parse_mdff(document([t]))
    res = ffxml.build_ffxml(doc)
    bond_extras = [e for e in res.extras["FORM"] if e["kind"] == "bond"]
    assert len(bond_extras) == 2


def test_bonded_constraints_and_settles_are_preserved():
    t = formaldehyde()
    t["constraints"] = [{"i": 0, "j": 1, "r0": 0.12}]
    doc = mdff.parse_mdff(document([t]))
    res = ffxml.build_ffxml(doc)
    assert any(e["kind"] == "constraint" for e in res.extras["FORM"])


def test_pdb_preserves_insertion_code():
    infos = [
        system_model.ResidueInfo(name="CA", resname="SER", resnum=100, chain="A", icode="A"),
        system_model.ResidueInfo(name="CA", resname="SER", resnum=100, chain="A", icode="B"),
    ]
    sys_model = system_model.build_system(["C", "C"], [], residue_info=infos)
    assert len(sys_model.residues) == 2
    assert [r.icode for r in sys_model.residues] == ["A", "B"]
    pdb = pdb_writer.write_pdb(sys_model, ["C", "C"], np.array([[0, 0, 0], [3, 0, 0]]))
    atom_lines = [line for line in pdb.splitlines() if line.startswith("ATOM")]
    assert atom_lines[0][26] == "A"
    assert atom_lines[1][26] == "B"


def test_opls_combination_rule_3_emits_geometric_lj_and_rule_1_is_rejected():
    raw = example("ethanol.mdff.json")
    raw["combination_rule"] = 3
    doc = mdff.parse_mdff(raw)
    data = generator.MoleculeData(
        ["C", "C", "O"] + ["H"] * 6,
        np.zeros((9, 3)),
        [(0, 1), (1, 2), (0, 3), (0, 4), (0, 5), (1, 6), (1, 7), (2, 8)],
    )
    settings = options.get_default_settings()
    settings.update(box_mode="lengths", box_a=30.0, box_b=30.0, box_c=30.0, protein_ff="none", water_model="none")
    out = generator.generate(data, options.normalize_settings(settings), "0.2.2", doc)
    assert out.ok, out.errors
    script = out.files[out.script_name]
    assert "'combination_rule': 3" in script
    assert "apply_geometric_lj" in script
    assert "topology.setPeriodicBoxVectors(state.getPeriodicBoxVectors())" in script

    raw["combination_rule"] = 1
    doc1 = mdff.parse_mdff(raw)
    out1 = generator.generate(data, options.normalize_settings(settings), "0.2.2", doc1)
    assert not out1.ok and any("Combination rule 1" in e for e in out1.errors)


def test_cutoff_validation_respects_nonperiodic_and_strict_inequality():
    data = generator.MoleculeData(["O", "H", "H"], np.array([[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]]), [(0, 1), (0, 2)])
    s = options.get_default_settings()
    s.update(box_mode="lengths", box_a=20.0, box_b=20.0, box_c=20.0, cutoff=1.0, nonbonded_method="PME")
    out_eq = generator.generate(data, options.normalize_settings(s), "0.2.2")
    assert not out_eq.ok and any("strictly less" in e for e in out_eq.errors)

    s.update(box_a=15.0, box_b=15.0, box_c=15.0, nonbonded_method="CutoffNonPeriodic")
    out_np = generator.generate(data, options.normalize_settings(s), "0.2.2")
    assert out_np.ok, out_np.errors


def test_mdff_domain_validation():
    t = formaldehyde()
    t["torsions"] = [{"i": 0, "j": 1, "k_atom": 2, "l": 3, "periodicity": 0, "phase": 0.0, "k": 1.0}]
    with pytest.raises(mdff.MdffError, match="periodicity"):
        mdff.parse_mdff(document([t]))
