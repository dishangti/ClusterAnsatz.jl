#!/usr/bin/env python3
"""Solve conventional GCCSD in the exact orbital basis of ``*_DF.h5``.

The low-rank/subsampling experiments use the full ``h_mo`` and ``g_mo``
arrays stored in ``data/inputs/<molecule>_DF.h5``.  Re-running GHF and reading
CCSD amplitudes from an independently generated file is not sufficient for a
CI-state comparison: phases and rotations in degenerate orbital subspaces can
change.  This script instead constructs PySCF's GCCSD ERIs directly from the
stored MO integrals and binds the output amplitudes to the input file SHA-256.

Before starting GCCSD, the ERI convention is checked independently: the MP2
T2 amplitudes produced by ``GCCSD.init_amps`` (using the stored orbital-energy
denominators) must reproduce the T2 tensor already present in the DF file.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import platform
import sys
from pathlib import Path

import h5py
import numpy as np
import pyscf
from pyscf import gto, scf
from pyscf.cc import gccsd


SYSTEMS = {
    "LiH": {
        "atom": "Li 0 0 0; H 0 0 1.595",
        "basis": "sto-3g",
        "unit": "Angstrom",
    },
    "H2O": {
        "atom": "O 0 0 0; H 0 0.757 0.586; H 0 -0.757 0.586",
        "basis": "sto-3g",
        "unit": "Angstrom",
    },
    "H4": {
        # H4 geometry with theta = linspace(0, pi/2, 15)[2] = pi/14.
        "atom": None,
        "basis": "6-31g",
        "unit": "Bohr",
    },
}


def h4_atom_string() -> str:
    radius = 2.0
    theta = np.pi / 14.0
    vertical = radius * np.cos(theta)
    horizontal = radius * np.sin(theta)
    return (
        f"H 0 0 0; H 0 {radius:.17g} 0; "
        f"H {vertical:.17g} {-horizontal:.17g} 0; "
        f"H {vertical:.17g} {radius + horizontal:.17g} 0"
    )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(array: np.ndarray) -> str:
    """Informational content digest with dtype and shape included."""
    contiguous = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(contiguous.dtype.str.encode("ascii"))
    digest.update(np.asarray(contiguous.shape, dtype="<i8").tobytes())
    digest.update(contiguous.view(np.uint8).tobytes())
    return digest.hexdigest()


def decode_h5_text(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.bytes_):
        return bytes(value).decode("utf-8")
    return str(value)


def physicists_eris(
    mol: gto.Mole,
    h_mo: np.ndarray,
    g_mo: np.ndarray,
    nocc: int,
    denominator_energies: np.ndarray,
) -> tuple[gccsd._PhysicistsERIs, np.ndarray]:
    """Build the same antisymmetrized ERIs as PySCF ``gccsd.ao2mo``.

    ``g_mo`` is in chemists' notation, exactly as written by the DF generator.
    The transpose/antisymmetrization below is copied from PySCF's
    ``gccsd._make_eris_incore`` convention.
    """
    nmo = h_mo.shape[0]
    eri = g_mo.transpose(0, 2, 1, 3) - g_mo.transpose(0, 2, 3, 1)
    fock = h_mo + np.einsum(
        "piqi->pq", eri[:, :nocc, :, :nocc], optimize=True
    )

    eris = gccsd._PhysicistsERIs(mol)
    eris.mol = mol
    eris.mo_coeff = np.eye(nmo, dtype=h_mo.dtype)
    eris.nocc = nocc
    eris.orbspin = None
    eris.fock = np.asarray(fock)
    eris.mo_energy = np.asarray(denominator_energies, dtype=float)
    eris.oooo = eri[:nocc, :nocc, :nocc, :nocc].copy()
    eris.ooov = eri[:nocc, :nocc, :nocc, nocc:].copy()
    eris.oovv = eri[:nocc, :nocc, nocc:, nocc:].copy()
    eris.ovov = eri[:nocc, nocc:, :nocc, nocc:].copy()
    eris.ovvo = eri[:nocc, nocc:, nocc:, :nocc].copy()
    eris.ovvv = eri[:nocc, nocc:, nocc:, nocc:].copy()
    eris.vvvv = eri[nocc:, nocc:, nocc:, nocc:].copy()
    return eris, fock


def reference_energy(
    h_mo: np.ndarray,
    g_mo: np.ndarray,
    nocc: int,
    nuclear_energy: float,
) -> float:
    occupied = slice(0, nocc)
    coulomb = np.einsum(
        "iijj->", g_mo[occupied, occupied, occupied, occupied], optimize=True
    )
    exchange = np.einsum(
        "ijji->", g_mo[occupied, occupied, occupied, occupied], optimize=True
    )
    electronic = np.trace(h_mo[occupied, occupied]) + 0.5 * (coulomb - exchange)
    return float(np.real(electronic) + nuclear_energy)


def metadata_molecule(molecule: str, nmo: int, nelectron: int) -> gto.Mole:
    config = SYSTEMS[molecule]
    atom = h4_atom_string() if molecule == "H4" else config["atom"]
    mol = gto.M(
        atom=atom,
        basis=config["basis"],
        unit=config["unit"],
        charge=0,
        spin=0,
        verbose=0,
    )
    if 2 * mol.nao_nr() != nmo:
        raise ValueError(
            f"Geometry/basis gives {2 * mol.nao_nr()} spin orbitals, "
            f"but the DF file contains {nmo}"
        )
    if mol.nelectron != nelectron:
        raise ValueError(
            f"Geometry/basis gives {mol.nelectron} electrons, "
            f"but the DF file contains {nelectron}"
        )
    return mol


def make_solver(
    mol: gto.Mole,
    nmo: int,
    nocc: int,
    orbital_energies: np.ndarray,
    hf_total_energy: float,
    args: argparse.Namespace,
) -> gccsd.GCCSD:
    mean_field = scf.GHF(mol)
    mean_field.mo_coeff = np.eye(nmo)
    mean_field.mo_occ = np.concatenate(
        (np.ones(nocc, dtype=float), np.zeros(nmo - nocc, dtype=float))
    )
    mean_field.mo_energy = np.asarray(orbital_energies, dtype=float)
    mean_field.e_tot = hf_total_energy
    mean_field.converged = True
    mean_field.chkfile = None

    solver = gccsd.GCCSD(mean_field)
    solver.verbose = args.verbose
    solver.max_memory = args.max_memory_mb
    solver.max_cycle = args.max_cycle
    solver.conv_tol = args.conv_tol
    solver.conv_tol_normt = args.conv_tol_normt
    solver.diis_space = args.diis_space
    solver.diis_file = None
    return solver


def solve(args: argparse.Namespace) -> None:
    root = Path(__file__).resolve().parents[2]
    source_path = (
        Path(args.input).expanduser().resolve()
        if args.input
        else root / "data/inputs" / f"{args.molecule}_DF.h5"
    )
    output_path = (
        Path(args.output).expanduser().resolve()
        if args.output
        else root / "build/evolution/ccsd" / f"{args.molecule}_CCSD.h5"
    )
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    if output_path.exists() and not args.force:
        raise FileExistsError(f"Refusing to overwrite {output_path}; pass --force")

    with h5py.File(source_path, "r") as source:
        required = ("name", "ne", "h_mo", "g_mo", "mo_energy", "t2", "e_nuc")
        missing = [key for key in required if key not in source]
        if missing:
            raise KeyError(f"{source_path} lacks required datasets: {missing}")
        stored_name = decode_h5_text(source["name"][()])
        nocc = int(source["ne"][()])
        h_mo = np.asarray(source["h_mo"][()])
        g_mo = np.asarray(source["g_mo"][()])
        orbital_energies = np.asarray(source["mo_energy"][()], dtype=float)
        stored_mp2_t2 = np.asarray(source["t2"][()])
        nuclear_energy = float(np.real(source["e_nuc"][()]))

    if stored_name != args.molecule:
        raise ValueError(
            f"{source_path} identifies {stored_name}, expected {args.molecule}"
        )
    nmo = h_mo.shape[0]
    expected_t2_shape = (nocc, nocc, nmo - nocc, nmo - nocc)
    if h_mo.shape != (nmo, nmo) or g_mo.shape != (nmo,) * 4:
        raise ValueError("Inconsistent h_mo/g_mo dimensions")
    if orbital_energies.shape != (nmo,):
        raise ValueError("Inconsistent mo_energy dimensions")
    if stored_mp2_t2.shape != expected_t2_shape:
        raise ValueError(
            f"Stored MP2 T2 shape is {stored_mp2_t2.shape}, "
            f"expected {expected_t2_shape}"
        )

    mol = metadata_molecule(args.molecule, nmo, nocc)
    hf_total_energy = reference_energy(h_mo, g_mo, nocc, nuclear_energy)

    # First use the exact denominators from the stored MP2 calculation.  This
    # isolates the ERI indexing/conjugation convention from tiny residual
    # non-diagonality in the recomputed SCF Fock matrix.
    mp2_eris, fock = physicists_eris(
        mol, h_mo, g_mo, nocc, orbital_energies
    )
    check_solver = make_solver(
        mol, nmo, nocc, orbital_energies, hf_total_energy, args
    )
    mp2_correlation_energy, _, reconstructed_mp2_t2 = check_solver.init_amps(
        mp2_eris
    )
    mp2_delta = reconstructed_mp2_t2 - stored_mp2_t2
    mp2_t2_abs_error = float(np.linalg.norm(mp2_delta))
    mp2_t2_relative_error = mp2_t2_abs_error / max(
        float(np.linalg.norm(stored_mp2_t2)), np.finfo(float).tiny
    )
    mp2_t2_max_abs_error = float(np.max(np.abs(mp2_delta)))
    mp2_convention_check_passed = bool(
        np.allclose(
            reconstructed_mp2_t2,
            stored_mp2_t2,
            rtol=args.mp2_t2_rtol,
            atol=args.mp2_t2_atol,
        )
    )
    if not mp2_convention_check_passed:
        raise RuntimeError(
            "ERI convention check failed: GCCSD.init_amps did not reproduce "
            f"the stored MP2 T2 (relative={mp2_t2_relative_error:.3e}, "
            f"max_abs={mp2_t2_max_abs_error:.3e})"
        )

    # PySCF GCCSD recomputes the Fock matrix from the reference density and
    # uses its diagonal for denominators.  The expression above is exactly
    # that MO-basis contraction for the stored spin-orbital integrals.
    off_diagonal_fock = fock - np.diag(np.diag(fock))
    fock_off_diagonal_norm = float(np.linalg.norm(off_diagonal_fock))
    fock_orbital_energy_max_error = float(
        np.max(np.abs(np.diag(fock).real - orbital_energies))
    )
    if fock_off_diagonal_norm > args.fock_offdiag_tol:
        raise RuntimeError(
            f"Reconstructed Fock off-diagonal norm {fock_off_diagonal_norm:.3e} "
            f"exceeds {args.fock_offdiag_tol:.3e}"
        )
    if fock_orbital_energy_max_error > args.fock_diagonal_tol:
        raise RuntimeError(
            "Reconstructed Fock diagonal disagrees with stored mo_energy: "
            f"{fock_orbital_energy_max_error:.3e} > "
            f"{args.fock_diagonal_tol:.3e}"
        )

    ccsd_eris, _ = physicists_eris(
        mol, h_mo, g_mo, nocc, np.diag(fock).real
    )
    solver = make_solver(
        mol, nmo, nocc, np.diag(fock).real, hf_total_energy, args
    )
    correlation_energy, t1, t2 = solver.kernel(eris=ccsd_eris)
    if not solver.converged:
        raise RuntimeError(
            f"PySCF GCCSD did not converge in {solver.cycles} iterations"
        )
    ccsd_total_energy = float(hf_total_energy + correlation_energy)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(
        f".{output_path.name}.tmp-{os.getpid()}"
    )
    if temporary_path.exists():
        temporary_path.unlink()
    try:
        with h5py.File(temporary_path, "w") as output:
            output["name"] = args.molecule
            output["ne"] = nocc
            output["nmo"] = nmo
            output["e_nuc"] = nuclear_energy
            output["t1"] = t1
            output["t2"] = t2
            output["hf_total_energy"] = hf_total_energy
            output["mp2_correlation_energy"] = mp2_correlation_energy
            output["ccsd_correlation_energy"] = correlation_energy
            output["ccsd_total_energy"] = ccsd_total_energy
            output["pyscf_converged"] = solver.converged
            output["pyscf_cycles"] = solver.cycles
            output["pyscf_version"] = pyscf.__version__
            output["python_version"] = platform.python_version()
            output["source_df_path"] = str(source_path)
            output["source_df_sha256"] = file_sha256(source_path)
            output["source_h_mo_sha256"] = array_sha256(h_mo)
            output["source_g_mo_sha256"] = array_sha256(g_mo)
            output["source_mo_energy_sha256"] = array_sha256(orbital_energies)
            output["generator_path"] = str(Path(__file__).resolve())
            output["generator_sha256"] = file_sha256(Path(__file__).resolve())
            output["mp2_convention_check_passed"] = mp2_convention_check_passed
            output["mp2_t2_relative_error"] = mp2_t2_relative_error
            output["mp2_t2_max_abs_error"] = mp2_t2_max_abs_error
            output["mp2_t2_rtol"] = args.mp2_t2_rtol
            output["mp2_t2_atol"] = args.mp2_t2_atol
            output["fock_off_diagonal_norm"] = fock_off_diagonal_norm
            output["fock_orbital_energy_max_error"] = (
                fock_orbital_energy_max_error
            )
            output["ccsd_conv_tol"] = args.conv_tol
            output["ccsd_conv_tol_normt"] = args.conv_tol_normt
            output["ccsd_max_cycle"] = args.max_cycle
            output["ccsd_diis_space"] = args.diis_space
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()

    print(f"Wrote matched GCCSD amplitudes: {output_path}")
    print(f"source DF SHA-256: {file_sha256(source_path)}")
    print(
        "MP2 convention check: "
        f"relative={mp2_t2_relative_error:.3e}, "
        f"max_abs={mp2_t2_max_abs_error:.3e}"
    )
    print(
        f"GCCSD converged in {solver.cycles} cycles; "
        f"total energy={ccsd_total_energy:.15f} Ha"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("molecule", choices=tuple(SYSTEMS))
    parser.add_argument("--input", help="Override the source *_DF.h5 path")
    parser.add_argument("--output", help="Override the matched-amplitude H5 path")
    parser.add_argument("--force", action="store_true", help="Replace an existing output")
    parser.add_argument("--max-cycle", type=int, default=200)
    parser.add_argument("--conv-tol", type=float, default=1.0e-12)
    parser.add_argument("--conv-tol-normt", type=float, default=1.0e-10)
    parser.add_argument("--diis-space", type=int, default=8)
    parser.add_argument("--max-memory-mb", type=float, default=4000.0)
    parser.add_argument("--verbose", type=int, default=4)
    parser.add_argument("--mp2-t2-rtol", type=float, default=5.0e-12)
    parser.add_argument("--mp2-t2-atol", type=float, default=5.0e-13)
    parser.add_argument("--fock-offdiag-tol", type=float, default=1.0e-4)
    parser.add_argument("--fock-diagonal-tol", type=float, default=1.0e-5)
    args = parser.parse_args()
    if args.max_cycle < 1 or args.diis_space < 1 or args.max_memory_mb <= 0:
        parser.error("iteration, DIIS, and memory limits must be positive")
    return args


if __name__ == "__main__":
    solve(parse_args())
