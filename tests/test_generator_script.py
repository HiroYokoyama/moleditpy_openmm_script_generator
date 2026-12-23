"""End-to-end generation; runs the scripts under OpenMM when one is available.

Set ``OPENMM_PYTHON`` to an interpreter with OpenMM to run the OpenMM tier
when the test interpreter has none.
"""

import importlib.util
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from helpers import example

from openmm_script_generator import mdff, options
from openmm_script_generator.cell import CellSpec, cell_vectors
from openmm_script_generator.generator import MoleculeData, generate

ELEMENTS = ["C", "C", "O"] + ["H"] * 6 + ["O", "H", "H"] * 4 + ["Na", "Cl"]
BONDS = (
    [(0, 1), (1, 2), (0, 3), (0, 4), (0, 5), (1, 6), (1, 7), (2, 8)]
    + [(9 + 3 * w, 10 + 3 * w) for w in range(4)]
    + [(9 + 3 * w, 11 + 3 * w) for w in range(4)]
)


def _coords():
    base = np.array(
        [
            [0, 0, 0],
            [1.52, 0, 0],
            [2.0, 1.35, 0],
            [-0.4, 1.0, 0],
            [-0.4, -0.5, 0.9],
            [-0.4, -0.5, -0.9],
            [1.9, -0.5, 0.9],
            [1.9, -0.5, -0.9],
            [2.9, 1.3, 0],
        ],
        dtype=float,
    )
    waters = []
    for w in range(4):
        o = np.array([6.0 + 3.0 * w, 0, 0])
        waters += [o, o + [0.96, 0, 0], o + [-0.24, 0.93, 0]]
    return np.vstack([base, waters, [[0, 6, 0], [0, -6, 0]]])


def _data():
    return MoleculeData(list(ELEMENTS), _coords(), list(BONDS), title="test")


def _settings(**changes):
    settings = options.get_default_settings()
    settings.update(box_mode="lengths", box_a=30.0, box_b=30.0, box_c=30.0)
    settings.update(changes)
    return options.normalize_settings(settings)


def _doc():
    return mdff.parse_mdff(example("ethanol_water_nacl.mdff.json"))


def test_generated_files_and_config():
    result = generate(_data(), _settings(barostat=True, xyz=True), "0.1.0", _doc())
    assert result.ok, result.errors
    assert list(result.files) == ["run_system.py", "system_mdff.xml", "system.pdb"]
    script = result.files["run_system.py"]
    compile(script, "run_system.py", "exec")
    namespace = {}
    exec(  # noqa: S102 - the CONFIG block of the generated script
        compile(script.split("HERE = ")[0], "cfg", "exec"),
        namespace,
    )
    config = namespace["CONFIG"]
    assert config["templates"] == {"ETOH": "MDFF_ETOH", "HOH": "MDFF_SOL", "NA": "MDFF_NA", "CL": "MDFF_CL"}
    assert config["forcefield_files"] == ["amber14-all.xml", "amber14/tip3p.xml"]
    assert config["barostat"] is True and config["reporters"]["xyz"] == "system_traj.xyz"
    assert "CRYST1   30.000   30.000   30.000" in result.files["system.pdb"]
    assert "23 atoms in 7 residues (7 from mdff)" in result.summary[0]


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"cutoff": 2.0}, "half the smallest box width"),
        ({"protein_ff": "charmm36"}, "cannot combine"),
    ],
)
def test_blocking_errors(changes, message):
    result = generate(_data(), _settings(**changes), "0.1.0", _doc())
    assert any(message in e for e in result.errors)


def test_mismatched_mdff_and_missing_water_model_are_errors():
    data = _data()
    data.elements[0] = "N"
    assert any("moleditpy-mdff" in e for e in generate(data, _settings(), "0.1.0", _doc()).errors)
    result = generate(_data(), _settings(water_model="none"), "0.1.0")
    assert any("water model" in e for e in result.errors)


def test_mdff_without_a_system_list_is_not_ignored():
    raw = example("ethanol_water_nacl.mdff.json")
    raw["system"] = []
    result = generate(_data(), _settings(), "0.1.0", mdff.parse_mdff(raw))
    assert any('no "system" section' in e for e in result.errors)


def _ff14sb_doc(names):
    raw = example("ethanol_water_nacl.mdff.json")
    for mol_type in raw["molecule_types"]:
        if mol_type["name"] in names:
            mol_type["force_field"] = mdff.FF14SB_LABEL
    return mdff.parse_mdff(raw)


def test_ff14sb_types_are_left_to_amber14():
    """Force Field Builder's ff14SB protein is amber14-all.xml, so it is not converted."""
    doc = _ff14sb_doc({"ETOH"})
    rest, names = mdff.without_ff14sb(doc)
    assert names == ["ETOH"] and [e.type for e in rest.system] == ["SOL", "NA", "CL"]
    assert len(doc.system) == 4  # the parsed document is not changed
    result = generate(_data(), _settings(), "0.1.0", doc)
    assert result.ok, result.errors
    script = result.files["run_system.py"]
    namespace = {}
    exec(compile(script.split("HERE = ")[0], "cfg", "exec"), namespace)  # noqa: S102
    assert "ETOH" not in namespace["CONFIG"]["templates"]
    assert "ETOH: Amber ff14SB, assigned by amber14-all.xml" in " ".join(result.summary)
    # with every type left to amber14 no XML is written
    result = generate(_data(), _settings(), "0.1.0", _ff14sb_doc({"ETOH", "SOL", "NA", "CL"}))
    assert "system_mdff.xml" not in result.files


def test_ff14sb_types_need_amber14():
    result = generate(_data(), _settings(protein_ff="charmm36"), "0.1.0", _ff14sb_doc({"ETOH"}))
    assert any("Choose the amber14 protein force field" in e for e in result.errors)


def test_without_mdff_small_molecules_are_reported_and_sdf_written_for_openmmforcefields():
    result = generate(_data(), _settings(), "0.1.0")
    assert result.ok and any("No parameters for residue(s) L01" in w for w in result.warnings)
    data = _data()
    data.sdf_for_atoms = lambda atoms: f"{len(atoms)} atoms\n$$$$\n"
    result = generate(data, _settings(small_molecule_generator="smirnoff"), "0.1.0")
    assert result.files["system_L01.sdf"] == "9 atoms\n$$$$\n"
    assert "openmmforcefields (smirnoff) for: L01" in result.summary[-1]


def _pdb_coords(result):
    lines = [x for x in result.files["system.pdb"].splitlines() if x.startswith(("ATOM", "HETATM"))]
    return np.array([[float(x[30:38]), float(x[38:46]), float(x[46:54])] for x in lines])


def _config(result):
    namespace = {}
    text = result.files["run_system.py"].split("HERE = ")[0]
    exec(compile(text, "cfg", "exec"), namespace)  # noqa: S102
    return namespace["CONFIG"]


@pytest.mark.parametrize("method", ["NoCutoff", "CutoffNonPeriodic"])
def test_barostat_is_left_out_with_a_non_periodic_method(method):
    result = generate(_data(), _settings(barostat=True, nonbonded_method=method), "0.1.0", _doc())
    assert result.ok and _config(result)["barostat"] is False
    assert any("barostat cannot be used" in w for w in result.warnings)


def _water_data():
    data = _data()
    return MoleculeData(data.elements[9:], data.coords[9:], [(i - 9, j - 9) for i, j in BONDS[8:]])


def test_charmm36_limits():
    charmm = {"protein_ff": "charmm36"}
    result = generate(_water_data(), _settings(**charmm), "0.1.0")
    assert result.ok and _config(result)["dispersion_correction"] is False
    assert any("without a long-range dispersion" in line for line in result.summary)
    result = generate(_water_data(), _settings(nonbonded_method="LJPME", **charmm), "0.1.0")
    assert any("LJ-PME" in e for e in result.errors)
    raw = example("ethanol_water_nacl.mdff.json")
    raw.update(fudge_lj=1.0, fudge_qq=1.0)  # the 1-4 scales of CHARMM
    result = generate(_data(), _settings(**charmm), "0.1.0", mdff.parse_mdff(raw))
    assert len(result.errors) == 1 and "no Lennard-Jones types" in result.errors[0]


def test_ljpme_with_geometric_mixing_and_kept_constraints_are_reported():
    raw = example("ethanol_water_nacl.mdff.json")
    raw["combination_rule"] = 3
    raw["molecule_types"][0]["constraints"] = [{"i": 0, "j": 3, "r0": 0.109}]
    settings = _settings(nonbonded_method="LJPME", constraints="None")
    result = generate(_data(), settings, "0.1.0", mdff.parse_mdff(raw))
    assert any("plain cutoff" in w for w in result.warnings)
    assert not any("cannot be expressed" in w for w in result.warnings)
    assert any("Constraints of the moleditpy-mdff file are kept" in line for line in result.summary)


class _Residue:
    def __init__(self, name, atoms=()):
        self.name, self.id, self._atoms = name, "1", atoms

    def atoms(self):
        return self._atoms


class _Topology:
    def __init__(self, names, atoms=()):
        self._residues = [_Residue(name, atoms) for name in names]

    def residues(self):
        return self._residues

    def getNumAtoms(self):
        return 0


def _script_namespace(result):
    namespace = {"__name__": "script", "__file__": "run_system.py"}
    exec(compile(result.files["run_system.py"], "run_system.py", "exec"), namespace)  # noqa: S102
    return namespace


def test_small_molecule_generator_comes_before_added_hydrogens():
    data = _data()
    data.sdf_for_atoms = lambda atoms: "$$$$\n"
    settings = _settings(add_hydrogens=True, small_molecule_generator="smirnoff", water_model="tip4pew")
    script = _script_namespace(generate(data, settings, "0.1.0"))
    script["CONFIG"]["templates"] = {"HOH": "MDFF_SOL"}
    calls = []

    class Stop(Exception):
        pass

    class Modeller:
        def __init__(self, topology, positions):
            self.topology, self.positions = topology, positions

        def addHydrogens(self, forcefield=None, pH=7.0, residueTemplates=None):
            calls.append(("hydrogens", list(residueTemplates.values())))

        def addExtraParticles(self, forcefield, residueTemplates=None):
            calls.append(("particles", list(residueTemplates.values())))

        def delete(self, residues):
            raise Stop

    pdb = SimpleNamespace(topology=_Topology(["L01", "HOH"]), positions=[])
    app = SimpleNamespace(PDBFile=lambda path: pdb, Modeller=Modeller)
    script["import_openmm"] = lambda: (SimpleNamespace(__version__="0"), app, None)
    script["load_bond_definitions"] = lambda app: None
    script["build_forcefield"] = lambda app: None
    script["add_small_molecule_generator"] = lambda ff, needed: calls.append(("generator", sorted(needed)))
    with pytest.raises(Stop):
        script["main"]([])
    assert calls == [("generator", ["L01"]), ("hydrogens", ["MDFF_SOL"]), ("particles", ["MDFF_SOL"])]


def test_old_openmm_without_pinned_templates_is_called_without_them():
    script = _script_namespace(generate(_data(), _settings(), "0.1.0", _doc()))
    seen = []
    script["call_modeller"](lambda forcefield: seen.append(forcefield), _Topology(["HOH"]), forcefield=1)
    assert seen == [1]

    def broken(forcefield):
        raise ValueError("Multiple matching templates")

    with pytest.raises(SystemExit):
        script["call_modeller"](broken, _Topology(["HOH"]), forcefield=1)


def test_constraints_are_read_once():
    script = _script_namespace(generate(_data(), _settings(), "0.1.0", _doc()))
    term = {"kind": "constraint", "atoms": ["A", "B"], "length": 0.1}
    script["CONFIG"]["extra_terms"] = {f"R{k}": [term, term] for k in range(20)}

    class System:
        def __init__(self):
            self.reads = 0
            self.pairs = [(0, 1)]

        def getNumConstraints(self):
            return len(self.pairs)

        def getConstraintParameters(self, index):
            self.reads += 1
            return (*self.pairs[index], 0.1)

        def addConstraint(self, i, j, length):
            self.pairs = [*self.pairs, (i, j)]

    topology = _Topology([])
    topology._residues = [
        _Residue(f"R{k}", [SimpleNamespace(name=n, index=2 * k + m) for m, n in enumerate("AB")])
        for k in range(20)
    ]
    system = System()
    assert script["add_extra_terms"](None, None, system, topology) == 40
    assert system.reads == 1 and system.pairs == [(2 * k, 2 * k + 1) for k in range(20)]


def test_molecules_cut_at_the_box_faces_are_made_whole():
    lattice = cell_vectors((30.0, 30.0, 30.0), (90.0, 90.0, 110.0))
    spec = CellSpec(lattice, np.zeros(3))
    data = _data()
    whole = generate(data, _settings(box_mode="auto"), "0.1.0", _doc(), spec)
    assert not any("made whole" in line for line in whole.summary)
    data.coords = ((data.coords @ np.linalg.inv(lattice)) % 1.0) @ lattice  # wrapped by atom
    result = generate(data, _settings(box_mode="auto"), "0.1.0", _doc(), spec)
    coords = _pdb_coords(result)
    for i, j in BONDS:
        assert np.linalg.norm(coords[i] - coords[j]) < 1.7
    assert any("made whole" in line for line in result.summary)


def test_molecule_bonded_to_its_own_image_is_reported():
    data = MoleculeData(["C"] * 3, np.array([[0.0, 0, 0], [10.0, 0, 0], [20.0, 0, 0]]), [(0, 1), (1, 2), (2, 0)])
    result = generate(data, _settings(), "0.1.0")
    assert any("own periodic image" in w for w in result.warnings)


def test_non_periodic_falls_back_to_nocutoff_and_drops_the_barostat():
    result = generate(_data(), _settings(box_mode="none", barostat=True), "0.1.0", _doc())
    assert result.ok
    namespace = {}
    exec(  # noqa: S102 - the CONFIG block of the generated script
        compile(result.files["run_system.py"].split("HERE = ")[0], "cfg", "exec"),
        namespace,
    )
    assert namespace["CONFIG"]["nonbonded_method"] == "NoCutoff"
    assert namespace["CONFIG"]["barostat"] is False
    assert any("barostat" in w for w in result.warnings)
    assert "CRYST1" not in result.files["system.pdb"]


def test_empty_molecule():
    result = generate(MoleculeData([], np.zeros((0, 3))), _settings(), "0.1.0")
    assert result.errors == ["No molecule is loaded."]


def test_presets_and_settings_store(tmp_path):
    settings = options.apply_preset(options.get_default_settings(), "NPT with HMR, 4 fs")
    assert settings["timestep"] == 4.0 and settings["hydrogen_mass"] == 1.5
    with pytest.raises(KeyError):
        options.apply_preset(settings, "nope")
    path = str(tmp_path / "settings.json")
    options.save_store(path, {"last": {"steps": 5}, "presets": {"mine": {"steps": 7}}})
    store = options.load_store(path)
    assert options.apply_preset(settings, "mine", store["presets"])["steps"] == 7
    assert options.normalize_settings({"steps": "12", "water_model": "nope"})["steps"] == 12
    assert options.normalize_settings({"water_model": "nope"})["water_model"] == "tip3p"
    assert options.forcefield_files({"protein_ff": "charmm36", "water_model": "tip3p"}) == [
        "charmm36.xml",
        "charmm36/water.xml",
    ]
    assert options.forcefield_files({"protein_ff": "none", "water_model": "opc"}) == ["opc.xml"]


# -- OpenMM tier -------------------------------------------------------------------


def _openmm_python():
    explicit = os.environ.get("OPENMM_PYTHON")
    if explicit:
        return explicit
    if importlib.util.find_spec("openmm") is not None:
        return sys.executable
    return None


OPENMM_PYTHON = _openmm_python()
needs_openmm = pytest.mark.skipif(OPENMM_PYTHON is None, reason="OpenMM is not available")


def _write(result, folder):
    for name, text in result.files.items():
        (folder / name).write_text(text, encoding="utf-8", newline="\n")


@needs_openmm
@pytest.mark.parametrize(
    "changes",
    [
        {},
        {"protein_ff": "none", "water_model": "none", "barostat": True},
    ],
)
def test_check_runs_in_openmm(tmp_path, changes):
    result = generate(_data(), _settings(**changes), "0.1.0", _doc())
    _write(result, tmp_path)
    run = subprocess.run(
        [OPENMM_PYTHON, str(tmp_path / result.script_name), "--check", "--platform", "Reference"],
        capture_output=True,
        check=False,
        text=True,
        timeout=300,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert "CHECK OK" in run.stdout


@needs_openmm
def test_short_run_writes_reporters(tmp_path):
    settings = _settings(
        steps=20, report_interval=10, trajectory_interval=10, xyz=True, minimize_max_iterations=50
    )
    result = generate(_data(), settings, "0.1.0", _doc())
    _write(result, tmp_path)
    run = subprocess.run(
        [OPENMM_PYTHON, str(tmp_path / result.script_name), "--platform", "Reference"],
        capture_output=True,
        check=False,
        text=True,
        timeout=600,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    for name in ("system_traj.dcd", "system_traj.xyz", "system_state.csv", "system_final.pdb", "system.chk"):
        assert (tmp_path / name).exists(), name
    xyz = (tmp_path / "system_traj.xyz").read_text().splitlines()
    assert xyz[0] == "23" and xyz[1].startswith('Lattice="')


@needs_openmm
def test_unparameterised_molecule_is_explained(tmp_path):
    result = generate(_data(), _settings(), "0.1.0")
    _write(result, tmp_path)
    run = subprocess.run(
        [OPENMM_PYTHON, str(tmp_path / result.script_name), "--check"],
        capture_output=True,
        check=False,
        text=True,
        timeout=300,
    )
    assert run.returncode == 2 and "No force field parameters for: L01" in run.stderr
