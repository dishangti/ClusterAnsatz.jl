# Shared names for the rank-normalized and unweighted evolution drivers.
function trace_stem(
    mode,
    molecule,
    rank;
    enable_subsampling=false,
    sample_ratio=1.0,
    sampling_seed=DEFAULT_SEED,
    sampling_strategy="resampled",
    parameterization="lowrank",
    full_fit_regime="controlled",
    objective_mode="normed",
)
    objective_mode in ("normed", "absolute") ||
        error("Unknown objective mode $objective_mode")
    mode in ("HF", "DF") || error("Unknown initialization mode $mode")
    prefix = "$(molecule)_$(mode)_$(objective_mode)"
    # The summary for an unsampled run covers all requested ranks.
    isnothing(rank) && return prefix
    enable_subsampling || return "$(prefix)_r$(rank)"
    parameterization in ("lowrank", "direct") ||
        error("Unknown parameterization $parameterization")
    model = parameterization == "direct" ? "direct" : "r$(rank)"
    regime = full_fit_regime == "legacy_one_shot" ? "_legacy" : ""
    return "$(prefix)_$(model)_q$(ratio_tag(sample_ratio))_seed$(sampling_seed)_$(sampling_strategy)$(regime)"
end
