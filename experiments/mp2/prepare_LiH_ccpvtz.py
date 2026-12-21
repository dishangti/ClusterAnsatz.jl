from pyscf import gto, scf, lib, mp, df
import numpy as np
import h5py
import os
from pyscf.ao2mo import nrr_outcore

mol = gto.M(
    atom  = 'Li 0 0 0; H 0 0 1.595',
    basis = 'ccpvtz',
    charge = 0,
    unit  = 'Angstrom',
    spin   = 0,  # 2S = N_alpha - N_beta
)

mf_exact = scf.GHF(mol)
ehf_exact = mf_exact.kernel()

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
file_path = os.path.join(output_dir, "LiH_ccpvtz_DF.h5")

with h5py.File(file_path, 'w') as f:
    f["name"] = "LiH"
    f["ne"] = mol.nelectron
    f["df"] = cderi_mo
    f["mo_energy"] = mf_exact.mo_energy
    f["g_mo"] = g_mo
    f["h_mo"] = h_mo
    f["t2"] = t2_exact
    f["e_nuc"] = mol.energy_nuc()
