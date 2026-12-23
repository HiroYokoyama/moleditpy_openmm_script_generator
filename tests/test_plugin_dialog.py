"""Plugin entry point and dialog (real PySide6 offscreen, RDKit)."""

import json
import os
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6.QtWidgets")
Chem = pytest.importorskip("rdkit.Chem")
from helpers import EXAMPLES
from rdkit.Chem import AllChem

import openmm_script_generator as plugin


def _ethanol(cell=True):
    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    AllChem.EmbedMolecule(mol, randomSeed=3)
    if cell:
        mol.SetProp(
            "moleditpy_cell",
            json.dumps(
                {
                    "lattice": [[30, 0, 0], [0, 30, 0], [0, 0, 30]],
                    "origin": [-15, -15, -15],
                    "pbc": [True] * 3,
                }
            ),
        )
    return mol


class FakeContext:
    def __init__(self, mol=None):
        self.current_molecule = mol
        self.actions = []
        self.handlers = {}
        self.windows = {}
        self.modified = 0

    def add_export_action(self, label, callback):
        self.actions.append((label, callback))

    def register_save_handler(self, cb):
        self.handlers["save"] = cb

    def register_load_handler(self, cb):
        self.handlers["load"] = cb

    def register_document_reset_handler(self, cb):
        self.handlers["reset"] = cb

    def get_main_window(self):
        return None

    def register_window(self, key, window):
        self.windows[key] = window

    def get_window(self, key):
        return self.windows.get(key)

    def mark_project_modified(self):
        self.modified += 1


def test_metadata():
    assert plugin.PLUGIN_VERSION == "0.2.5"
    assert plugin.PLUGIN_AUTHOR == "HiroYokoyama"
    assert plugin.PLUGIN_LICENSE == "LGPL-3.0-or-later"
    assert plugin.PLUGIN_SUPPORTED_MOLEDITPY_VERSION == ">=5.0.0, <6.0.0"
    assert plugin.PLUGIN_DEPENDENCIES == []
    assert not hasattr(plugin, "run")


def test_initialize_save_load_and_cell_memory(qapp):
    mol = _ethanol()
    ctx = FakeContext(mol)
    plugin.initialize(ctx)
    assert ctx.actions[0][0] == "OpenMM Script..."
    state = ctx.handlers["save"]()
    assert state["cell"]["n_atoms"] == 9 and "settings" not in state  # dialog never opened
    # A reload (the host drops the property) restores it once the event loop turns.
    ctx.current_molecule = _ethanol(cell=False)
    ctx.handlers["load"]({"cell": state["cell"], "settings": {"steps": 1234}})
    assert plugin.current_settings["steps"] == 1234
    plugin._restore_cell_on_molecule()
    assert ctx.current_molecule.HasProp("moleditpy_cell")
    ctx.handlers["reset"]()
    assert plugin._remembered_cell == {} and plugin.current_settings == {}


def test_loaded_settings_are_saved_again_without_opening_the_dialog():
    ctx = FakeContext(_ethanol(cell=False))
    plugin.initialize(ctx)
    ctx.handlers["load"]({"settings": {"steps": 1234}})
    assert ctx.handlers["save"]()["settings"]["steps"] == 1234
    ctx.handlers["reset"]()
    assert ctx.handlers["save"]() == {}


def test_removed_cell_does_not_come_back():
    """From MoleditPy 5.4 a missing cell was removed; older hosts lose it on their own."""
    ctx = FakeContext(_ethanol())
    plugin.initialize(ctx)
    ctx.handlers["save"]()
    ctx.current_molecule = _ethanol(cell=False)
    ctx.moleditpy_version = "5.3.2"
    assert ctx.handlers["save"]()["cell"]["n_atoms"] == 9
    ctx.moleditpy_version = "5.4.0"
    assert ctx.handlers["save"]() == {}
    assert plugin._remembered_cell_for(9) is None
    ctx.handlers["reset"]()


def test_loaded_cell_waits_for_the_molecule(qapp):
    from rdkit import Chem

    ctx = FakeContext(_ethanol())
    ctx.moleditpy_version = "5.4.0"
    plugin.initialize(ctx)
    state = ctx.handlers["save"]()
    ctx.current_molecule = Chem.MolFromSmiles("CC")  # the molecule of the previous project
    ctx.handlers["load"](state)
    plugin._remember_cell(ctx.current_molecule)
    ctx.current_molecule = _ethanol(cell=False)
    plugin._restore_cell_on_molecule()
    assert ctx.current_molecule.HasProp("moleditpy_cell")
    ctx.handlers["reset"]()


def test_dialog_preview_presets_and_save(qapp, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog, QMessageBox

    from openmm_script_generator.main_dialog import OpenMMScriptDialog

    mol = _ethanol()
    settings = {}
    store = str(tmp_path / "settings.json")
    marks = []
    dlg = OpenMMScriptDialog(
        persistent_settings=settings,
        get_molecule=lambda: mol,
        store_path=store,
        version="0.1.0",
        mark_modified=lambda: marks.append(1),
    )
    assert "1 unparameterised" in dlg.messages.toPlainText()
    dlg.mdff_edit.setText(os.path.join(EXAMPLES, "ethanol.mdff.json"))
    dlg.update_preview()
    assert "1 from mdff" in dlg.messages.toPlainText()
    assert "MDFF_ETOH" in dlg.xml_view.toPlainText()
    assert "CRYST1   30.000" in dlg.pdb_view.toPlainText()
    assert dlg.save_button.isEnabled() and marks
    assert settings["mdff_path"].endswith("ethanol.mdff.json")

    dlg.preset_combo.setCurrentText("Solvated NPT, 300 K, 1 bar")
    dlg.apply_selected_preset()
    assert dlg.read_settings()["barostat"] is True
    monkeypatch.setattr(
        "openmm_script_generator.main_dialog.QInputDialog.getText", lambda *a, **k: ("mine", True)
    )
    dlg.save_preset()
    with open(store, encoding="utf-8") as handle:
        assert "mine" in json.load(handle)["presets"]
    dlg.preset_combo.setCurrentText("mine (user)")
    dlg.delete_preset()
    with open(store, encoding="utf-8") as handle:
        assert "mine" not in json.load(handle)["presets"]

    dlg.widgets["protein_ff"].setCurrentIndex(dlg.widgets["protein_ff"].findData("charmm36"))
    dlg.update_preview()
    assert "cannot combine" in dlg.messages.toPlainText() and not dlg.save_button.isEnabled()
    dlg.widgets["protein_ff"].setCurrentIndex(dlg.widgets["protein_ff"].findData("amber14"))
    dlg.update_preview()

    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: str(tmp_path))
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    dlg.save_files()
    assert (tmp_path / "run_system.py").exists() and (tmp_path / "system_mdff.xml").exists()
    dlg.close()


def test_dialog_without_molecule(qapp, tmp_path):
    from openmm_script_generator.main_dialog import OpenMMScriptDialog

    dlg = OpenMMScriptDialog(get_molecule=lambda: None, store_path=str(tmp_path / "s.json"))
    assert "No molecule" in dlg.messages.toPlainText()
    assert not dlg.save_button.isEnabled()
    dlg.mdff_edit.setText(str(tmp_path / "missing.mdff.json"))
    dlg.close()


def test_open_dialog_is_a_singleton(qapp, monkeypatch, tmp_path):
    monkeypatch.setattr(plugin, "SETTINGS_FILE", str(tmp_path / "settings.json"))
    ctx = FakeContext(_ethanol())
    plugin.initialize(ctx)
    plugin._open_dialog(None)
    first = ctx.windows[plugin.WINDOW_ID]
    plugin._open_dialog(None)
    assert ctx.windows[plugin.WINDOW_ID] is first
    assert "settings" in ctx.handlers["save"]()
    first.close()


def test_reset_clears_the_preview_of_an_open_dialog(qapp, monkeypatch, tmp_path):
    monkeypatch.setattr(plugin, "SETTINGS_FILE", str(tmp_path / "settings.json"))
    ctx = FakeContext(_ethanol())
    plugin.initialize(ctx)
    plugin._open_dialog(None)
    dlg = ctx.windows[plugin.WINDOW_ID]
    assert "HETATM" in dlg.pdb_view.toPlainText()
    ctx.current_molecule = None
    ctx.handlers["reset"]()
    assert "HETATM" not in dlg.pdb_view.toPlainText()
    assert "No molecule" in dlg.messages.toPlainText()
    dlg.close()


def test_molecule_data_extracts_residue_info_and_sdf():
    from openmm_script_generator.molecule import molecule_data

    mol = Chem.MolFromPDBBlock(
        "HETATM    1  O   HOH A   1       0.000   0.000   0.000  1.00  0.00           O\n"
        "HETATM    2  C1  LIG A   2       3.000   0.000   0.000  1.00  0.00           C\n"
        "HETATM    3  O1  LIG A   2       4.400   0.000   0.000  1.00  0.00           O\n"
        "CONECT    2    3\nEND\n",
        removeHs=False,
    )
    data = molecule_data(mol)
    assert data.residue_info[0].resname == "HOH" and data.residue_info[1].name == "C1"
    assert data.fragment_labels[1] == data.fragment_labels[2]
    block = data.sdf_for_atoms([1, 2])
    assert block.rstrip().endswith("$$$$") and "V2000" in block
    with pytest.raises(ValueError, match="3D"):
        molecule_data(Chem.MolFromSmiles("C"))


def _assert_tabs_scroll_and_ignore_the_wheel(dlg):
    """Long settings tabs scroll (the dialog fits a laptop screen) and an unfocused
    field does not change when the wheel scrolls over it."""
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtWidgets import (
        QAbstractSpinBox,
        QApplication,
        QDoubleSpinBox,
        QScrollArea,
        QSpinBox,
    )

    assert dlg.minimumSizeHint().height() < 600
    pages = [a.widget() for a in dlg.findChildren(QScrollArea) if a.widget() is not None]
    assert len(pages) >= 3
    spins = [
        s
        for page in pages
        for s in page.findChildren(QAbstractSpinBox)
        if isinstance(s, (QSpinBox, QDoubleSpinBox))
        and s.isEnabled()
        and s.value() < s.maximum()
    ]
    spin = spins[0]
    assert spin.focusPolicy() == Qt.FocusPolicy.StrongFocus
    before = spin.value()
    event = QWheelEvent(
        QPointF(5, 5),
        QPointF(5, 5),
        QPoint(0, 0),
        QPoint(0, 120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(spin, event)
    assert spin.value() == before


def test_settings_tabs_scroll_and_ignore_the_wheel(qapp, tmp_path):
    from openmm_script_generator.main_dialog import OpenMMScriptDialog

    dlg = OpenMMScriptDialog(get_molecule=lambda: None, store_path=str(tmp_path / "s.json"))
    _assert_tabs_scroll_and_ignore_the_wheel(dlg)
    dlg.close()


def _asymmetric_structure():
    """What the CIF Viewer holds of a CIF it could not expand."""
    atom = SimpleNamespace(label="Na1", element="Na", fract=(0.0, 0.0, 0.0), occupancy=1.0)
    return SimpleNamespace(
        name="nacl", lattice=[[28.0, 0, 0], [0, 28.0, 0], [0, 0, 28.0]], atoms=(atom,),
        cell_lengths=(28.0, 28.0, 28.0), cell_angles=(90.0, 90.0, 90.0),
        space_group="F m -3 m", is_asymmetric_unit_only=True,
    )


def _shift_first_atom(mol, dx):
    conformer = mol.GetConformer()
    x, y, z = conformer.GetAtomPosition(0)
    conformer.SetAtomPosition(0, (x + dx, y, z))


def _first_x(pdb):
    line = next(x for x in pdb.splitlines() if x.startswith(("ATOM", "HETATM")))
    return float(line[30:38])


def test_saved_files_hold_the_molecule_as_it_is_now(qapp, tmp_path, monkeypatch):
    from openmm_script_generator import main_dialog

    mol = _ethanol()
    dlg = main_dialog.OpenMMScriptDialog(
        get_molecule=lambda: mol, store_path=str(tmp_path / "s.json")
    )
    before = _first_x(dlg.pdb_view.toPlainText())
    _shift_first_atom(mol, 0.5)
    monkeypatch.setattr(
        main_dialog.QFileDialog, "getExistingDirectory", lambda *a, **k: str(tmp_path)
    )
    monkeypatch.setattr(main_dialog.QMessageBox, "information", lambda *a, **k: None)
    dlg.save_files()
    saved = (tmp_path / "system.pdb").read_text(encoding="utf-8")
    assert _first_x(saved) == pytest.approx(before + 0.5, abs=2e-3)
    dlg.close()


def test_returning_to_the_dialog_reads_the_edited_molecule(qapp, tmp_path, monkeypatch):
    from PySide6.QtCore import QEvent

    from openmm_script_generator.main_dialog import OpenMMScriptDialog

    mol = _ethanol()
    dlg = OpenMMScriptDialog(get_molecule=lambda: mol, store_path=str(tmp_path / "s.json"))
    before = _first_x(dlg.pdb_view.toPlainText())
    dlg.show()
    monkeypatch.setattr(dlg, "isActiveWindow", lambda: True)
    shown = dlg._result
    qapp.sendEvent(dlg, QEvent(QEvent.Type.ActivationChange))
    assert dlg._result is shown
    _shift_first_atom(mol, 0.5)
    qapp.sendEvent(dlg, QEvent(QEvent.Type.ActivationChange))
    assert _first_x(dlg.pdb_view.toPlainText()) == pytest.approx(before + 0.5, abs=2e-3)
    dlg.close()


def test_box_of_an_unexpanded_crystal_is_warned_about(qapp, tmp_path):
    from openmm_script_generator.main_dialog import OpenMMScriptDialog

    holder = SimpleNamespace(structure=_asymmetric_structure())
    dlg = OpenMMScriptDialog(
        get_molecule=lambda: _ethanol(cell=False),
        get_cif_viewer=lambda: holder,
        store_path=str(tmp_path / "s.json"),
    )
    assert "only the asymmetric unit" in dlg.messages.toPlainText()
    holder.structure.is_asymmetric_unit_only = False
    dlg.update_preview()
    assert "only the asymmetric unit" not in dlg.messages.toPlainText()
    dlg.close()


def test_warning_of_a_previewed_crystal_is_shown(qapp, tmp_path):
    from openmm_script_generator import cell_preview
    from openmm_script_generator.cell_model import cell_from_viewer_structure
    from openmm_script_generator.main_dialog import OpenMMScriptDialog

    cell = cell_from_viewer_structure(_asymmetric_structure(), expand_asymmetric=False)
    mol = cell_preview.build_molecule(cell)
    record = mol.GetProp("moleditpy_cell")
    dlg = OpenMMScriptDialog(
        get_molecule=lambda: mol,
        get_remembered_cell=lambda n: record,
        store_path=str(tmp_path / "s.json"),
    )
    assert "asymmetric unit" in dlg.messages.toPlainText()
    mol.ClearProp("moleditpy_cell")  # as an undo does
    dlg.update_preview()
    assert "asymmetric unit" in dlg.messages.toPlainText()
    dlg.close()


def test_slab_of_an_incomplete_crystal_is_warned_about():
    from openmm_script_generator import cell as cells

    mol = Chem.AddHs(Chem.MolFromSmiles("O"))
    AllChem.EmbedMolecule(mol, randomSeed=1)
    record = {"lattice": [[9, 0, 0], [0, 9, 0], [0, 0, 30]], "pbc": [True, True, False]}
    assert cells.crystal_warnings(mol, json.dumps(record)) == []
    warnings = cells.crystal_warnings(mol, json.dumps({**record, "incomplete": True}))
    assert "asymmetric unit" in warnings[0]
