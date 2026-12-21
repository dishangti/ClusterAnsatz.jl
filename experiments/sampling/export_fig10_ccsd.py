"""Recompute the Figure 10 CCSD references using the archived trajectory integrals."""

from pathlib import Path
from types import SimpleNamespace
import argparse
import sys

import h5py
import numpy as np
from pyscf import lib

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/evolution"))
from export_ccsd import (
    decode_h5_text, metadata_molecule, physicists_eris, reference_energy, make_solver,
)


def exact_real(array):
    if np.iscomplexobj(array) and np.all(array.imag == 0):
        return array.real
    return array


def solve(source, output):
    with h5py.File(source, "r") as f:
        name = decode_h5_text(f["name"][()])
        nocc, nmo = int(f["ne"][()]), int(f["nmo"][()])
        enuc = float(f["e_nuc"][()])
        h, g = (exact_real(f[key][()]) for key in ("h_mo", "g_mo"))
        args = SimpleNamespace(
            verbose=0, max_memory_mb=2000, max_cycle=int(f["ccsd_max_cycle"][()]),
            conv_tol=float(f["ccsd_conv_tol"][()]),
            conv_tol_normt=float(f["ccsd_conv_tol_normt"][()]),
            diis_space=int(f["ccsd_diis_space"][()]),
        )
        mol = metadata_molecule(name, nmo, nocc)
        hf_energy = reference_energy(h, g, nocc, enuc)
        eris, fock = physicists_eris(mol, h, g, nocc, np.zeros(nmo))
        energies = np.diag(fock).real.copy()
        eris.mo_energy = energies
        solver = make_solver(mol, nmo, nocc, energies, hf_energy, args)
        solver.get_e_hf = lambda mo_coeff=None: hf_energy
        if name == "H2O":
            correlation, t1, t2 = solver.kernel(eris=eris)
        else:
            _, mp2_t1, mp2_t2 = solver.init_amps(eris)
            correlation, t1, t2 = solver.kernel(t1=mp2_t1, t2=mp2_t2, eris=eris)
        if not solver.converged:
            raise RuntimeError(f"{name}: CCSD failed to converge")
        energy = hf_energy + correlation
        np.testing.assert_allclose(energy, f["ccsd_total_energy"][()], rtol=0, atol=1e-8)
        for key, array in (("t1", t1), ("t2", t2)):
            np.testing.assert_allclose(array, f[key][()], rtol=0, atol=1e-7)
        with h5py.File(output / source.name, "w") as out:
            for key in ("name", "ne", "nmo", "e_nuc", "h_mo", "g_mo"):
                f.copy(key, out)
            out["t1"], out["t2"], out["ccsd_total_energy"] = t1, t2, energy
        print(name, energy)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "build/sampling/fig10/amplitudes")
    output = parser.parse_args().output_dir
    inputs = ROOT / "data/sampling"
    if output.resolve() == inputs.resolve():
        parser.error("Choose a separate directory for recomputed amplitudes")
    output.mkdir(parents=True, exist_ok=True)
    lib.num_threads(1)
    for source in sorted(inputs.glob("fig10_ccsd_*.h5")):
        solve(source, output)
