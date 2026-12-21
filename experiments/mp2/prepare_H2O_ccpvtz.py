from pyscf import gto, scf, lib, mp, df
import numpy as np
import h5py
import os
from pyscf.ao2mo import nrr_outcore

mol = gto.M(
    atom  = 'O 0 0 0; H 0 0.757 0.586; H 0 -0.757 0.586',
    basis = 'ccpvtz',
    charge = 0,
    unit  = 'Angstrom',
    spin   = 0,
)

mf_exact = scf.GHF(mol)
ehf_exact = mf_exact.kernel()
if not mf_exact.converged:
    raise RuntimeError("GHF did not converge")

mymp2_exact = mp.MP2(mf_exact)
emp2_exact, t2_exact = mymp2_exact.kernel()

mo_coeff = mf_exact.mo_coeff
nmo = mo_coeff.shape[1]
nao = mol.nao_nr()

eri_mo_ref_flat = nrr_outcore.full_iofree(
    mol, mo_coeff, 
    dataname='eri_mo', intor='int2e_sph', motype='ghf', aosym='s1'
)
g_mo = eri_mo_ref_flat.reshape(nmo, nmo, nmo, nmo)

# The reference in Figs. 2 and 7 must include the full integrals, as for LiH.
nocc = mol.nelectron
eps = mf_exact.mo_energy
eia = eps[:nocc, None] - eps[None, nocc:]
ovov = g_mo[:nocc, nocc:, :nocc, nocc:].transpose(0, 2, 1, 3)
t2_full = (ovov - ovov.swapaxes(2, 3)) / (eia[:, None, :, None] + eia[None, :, None, :])
ref_error = np.linalg.norm(t2_exact - t2_full) / np.linalg.norm(t2_exact)
if not ref_error < 1e-10:
    raise ValueError(f"MP2 reference differs from full-integral amplitudes by {ref_error:.3e}")

mydf = df.DF(mol, auxbasis="ccpvtz-ri")
mydf.build()

cderi_packed = np.asarray(mydf._cderi)
cderi_ao = lib.unpack_tril(cderi_packed)

mo_coeff_alpha = mo_coeff[:nao, :] 
mo_coeff_beta  = mo_coeff[nao:, :]

cderi_mo_alpha = np.einsum('Puv, ui, vj -> Pij', cderi_ao, mo_coeff_alpha, mo_coeff_alpha, optimize=True)
cderi_mo_beta  = np.einsum('Puv, ui, vj -> Pij', cderi_ao, mo_coeff_beta, mo_coeff_beta, optimize=True)

cderi_mo = cderi_mo_alpha + cderi_mo_beta
eri_df = np.einsum('Pij,Pkl->ijkl', cderi_mo, cderi_mo, optimize=True)

h_ao_spin = mf_exact.get_hcore()
h_mo = mo_coeff.conj().T @ h_ao_spin @ mo_coeff

print("\n--- Tensor Shapes ---")
print(f"Packed AO tensor shape (naux, nao*(nao+1)/2): {cderi_packed.shape}")
print(f"Unpacked AO tensor shape (naux, nao, nao): {cderi_ao.shape}")
print(f"GHF MO coefficient matrix shape (2*nao, nmo): {mo_coeff.shape}")
print(f"Transformed MO tensor shape (naux, nmo, nmo): {cderi_mo.shape}")

print("\n--- Density Fitting Error on Exact MO Basis ---")
print(f"Relative error:     {np.linalg.norm(eri_df - g_mo) / np.linalg.norm(g_mo):.4e}")
print(f"Max absolute error: {np.max(np.abs(eri_df - g_mo)):.4e}")
print(f"Max relative error: {np.max(np.abs(eri_df - g_mo)) / np.max(np.abs(g_mo)):.4e}")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
default_dir = os.path.abspath(os.path.join(BASE_DIR, "..", "..", "build", "inputs"))
output_dir = os.environ.get("MP2_H5_DIR", default_dir)
os.makedirs(output_dir, exist_ok=True)
file_path = os.path.join(output_dir, "H2O_ccpvtz_DF.h5")

with h5py.File(file_path, 'w') as f:
    f.attrs["reference"] = "GHF / full-integral MP2"
    f.attrs["reference_relative_error"] = ref_error
    f["name"] = "H2O"
    f["ne"] = mol.nelectron
    f["df"] = cderi_mo
    f["mo_energy"] = mf_exact.mo_energy
    f["g_mo"] = g_mo
    f["h_mo"] = h_mo
    f["t2"] = t2_exact
    f["e_nuc"] = mol.energy_nuc()
