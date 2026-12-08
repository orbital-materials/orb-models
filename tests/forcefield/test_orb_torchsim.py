import pytest

pytest.importorskip("torch_sim", reason="torch_sim is required for these tests")

import torch
import torch_sim as ts
from ase.build import bulk, fcc111, molecule
from torch_sim.models.interface import validate_model_outputs
from torch_sim.testing import (
    CONSISTENCY_SIMSTATES,
    SIMSTATE_GENERATORS,
    assert_model_calculator_consistency,
)

from orb_models.forcefield.forcefield_adapter import ForcefieldAtomsAdapter
from orb_models.forcefield.inference.calculator import ORBCalculator
from orb_models.forcefield.inference.orb_torchsim import OrbTorchSimModel

DEVICE = torch.device("cpu")
DTYPE = torch.float64


# Use the TorchSim consistency check harness for external models
@pytest.mark.parametrize("sim_state_name", CONSISTENCY_SIMSTATES)
@pytest.mark.parametrize(
    "edge_method",
    ["knn_scipy", "knn_alchemi"],
)
def test_orb_torchsim_consistency(sim_state_name, edge_method, conservative_regressor):
    adapter = ForcefieldAtomsAdapter(6.0, 120)
    calculator = ORBCalculator(
        model=conservative_regressor,
        atoms_adapter=adapter,
        edge_method=edge_method,
    )
    sim_model = OrbTorchSimModel(conservative_regressor, adapter, edge_method=edge_method)

    sim_state = SIMSTATE_GENERATORS[sim_state_name](DEVICE, DTYPE)
    assert_model_calculator_consistency(sim_model, calculator, sim_state)


def test_orb_torchsim_validate_outputs(conservative_regressor):
    adapter = ForcefieldAtomsAdapter(6.0, 120)
    sim_model = OrbTorchSimModel(conservative_regressor, adapter, dtype=DTYPE)
    validate_model_outputs(sim_model, device=DEVICE, dtype=DTYPE)


def test_conservative_stress_disabled(conservative_regressor, mptraj_10_systems_db):
    conservative_regressor.disable_stress()
    atoms_list = [mptraj_10_systems_db.get_atoms(1)]
    adapter = ForcefieldAtomsAdapter(6.0, 120)
    sim_state = ts.io.atoms_to_state(atoms_list, "cpu", torch.get_default_dtype())
    sim_model = OrbTorchSimModel(conservative_regressor, adapter)
    results = sim_model(sim_state)
    assert "stress" not in results
    assert "forces" in results


def test_conservative_stress_enabled(conservative_regressor, mptraj_10_systems_db):
    conservative_regressor.disable_stress()
    conservative_regressor.enable_stress()
    atoms_list = [mptraj_10_systems_db.get_atoms(1)]
    adapter = ForcefieldAtomsAdapter(6.0, 120)
    sim_state = ts.io.atoms_to_state(atoms_list, "cpu", torch.get_default_dtype())
    sim_model = OrbTorchSimModel(conservative_regressor, adapter)
    results = sim_model(sim_state)
    assert "stress" in results
    assert "forces" in results


def test_direct_stress_disabled(direct_regressor, mptraj_10_systems_db):
    direct_regressor.disable_stress()
    atoms_list = [mptraj_10_systems_db.get_atoms(1)]
    adapter = ForcefieldAtomsAdapter(6.0, 120)
    sim_state = ts.io.atoms_to_state(atoms_list, "cpu", torch.get_default_dtype())
    sim_model = OrbTorchSimModel(direct_regressor, adapter)
    results = sim_model(sim_state)
    assert "stress" not in results
    assert "forces" in results


def test_direct_stress_enabled(direct_regressor, mptraj_10_systems_db):
    direct_regressor.disable_stress()
    direct_regressor.enable_stress()
    atoms_list = [mptraj_10_systems_db.get_atoms(1)]
    adapter = ForcefieldAtomsAdapter(6.0, 120)
    sim_state = ts.io.atoms_to_state(atoms_list, "cpu", torch.get_default_dtype())
    sim_model = OrbTorchSimModel(direct_regressor, adapter)
    results = sim_model(sim_state)
    assert "stress" in results
    assert "forces" in results


@pytest.mark.parametrize("edge_method", ["knn_scipy", "knn_alchemi"])
def test_orb_torchsim_mixed_pbc_batch(edge_method, direct_regressor):
    """Each system of a bulk + slab + molecule batch matches its single-system result."""
    # 2 A of vacuum keeps the slab's z images within the 6 A radius, so the slab
    # result depends on whether its z axis is treated as periodic
    slab = fcc111("Cu", size=(2, 2, 3), vacuum=2.0)  # pbc (T, T, F)
    # straddle the top of the cell, so wrapping along z would split the slab
    slab.positions[:, 2] += 5.0
    systems = [
        bulk("Cu", "fcc", a=3.6, cubic=True),
        slab,
        molecule("H2O"),  # pbc (F, F, F)
    ]
    if ts.io.atoms_to_state(systems[:1], DEVICE, DTYPE).pbc.ndim == 1:
        pytest.skip("installed torch-sim has no per-system pbc")
    adapter = ForcefieldAtomsAdapter(6.0, 120)
    sim_model = OrbTorchSimModel(direct_regressor, adapter, edge_method=edge_method, dtype=DTYPE)
    batched = sim_model(ts.io.atoms_to_state(systems, DEVICE, DTYPE))

    atom_offset = 0
    for sys_idx, atoms in enumerate(systems):
        single = sim_model(ts.io.atoms_to_state([atoms], DEVICE, DTYPE))
        n_atoms = len(atoms)
        torch.testing.assert_close(single["energy"], batched["energy"][sys_idx : sys_idx + 1])
        torch.testing.assert_close(
            single["forces"], batched["forces"][atom_offset : atom_offset + n_atoms]
        )
        atom_offset += n_atoms

    # batch and single runs agree even if pbc is ignored, so also compare the slab and
    # molecule with fully periodic copies whose vacuum puts all images out of range
    for sys_idx, axis in [(1, 2), (2, (0, 1, 2))]:
        reference = systems[sys_idx].copy()
        reference.center(vacuum=10.0, axis=axis)
        reference.pbc = True
        out = sim_model(ts.io.atoms_to_state([reference], DEVICE, DTYPE))
        torch.testing.assert_close(out["energy"], batched["energy"][sys_idx : sys_idx + 1])
