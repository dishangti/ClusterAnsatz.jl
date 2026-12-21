# Evaluate the appendix state metric on the CCSD and FCI states of Figs. 5 and 6.
include(joinpath(@__DIR__, "export_baseline.jl"))

function matched_l2(path)
    row = only(CSV.File(path))
    # Distributed tables store paths relative to the repository root.
    # Freshly exported tables may point to absolute paths outside the repository.
    amplitude_path = joinpath(EVOLUTION_ROOT, String(row.MatchedAmplitudePath))
    fci_path = joinpath(EVOLUTION_ROOT, String(row.FCIStatePath))
    baseline_file_sha256(amplitude_path) == row.MatchedAmplitudeSHA256 ||
        error("CCSD amplitudes changed for $(row.Molecule)")
    baseline_file_sha256(fci_path) == row.FCIStateSHA256 ||
        error("FCI state changed for $(row.Molecule)")

    name, ne, nmo, _, t1, t2 = read_CCSD(amplitude_path)
    string(name) == row.Molecule || error("Molecule mismatch in $path")
    ref = last(ClusterAnsatz.init!(ne, nmo - ne))
    ground = JLD2.load(fci_path, "ground_state")
    sector = electron_sector_indices(ground, ne)
    ccsd = build_expT_state_dense_sector(ref, sector, t1, t2)

    cache = CIRMSERankCache(ground; max_excite=Int(row.StateErrorMaxExcite))
    per_rank = ClusterAnsatz.CI_RMSE_per_excite(cache, ccsd)
    isapprox(per_rank, row.CI_RMSE_per_excite; atol=1e-12, rtol=0) ||
        error("Cannot reproduce the main-text CCSD state error for $name")
    idx = cache.reference_index
    target = ground ./ ground[idx]
    return (; Molecule=string(name), CI_RMSE_per_excite=per_rank,
            TargetIntermediateNorm=norm(target),
            GlobalL2Absolute=norm(ccsd ./ ccsd[idx] - target))
end

CSV.write(stdout, map(matched_l2, ARGS))
