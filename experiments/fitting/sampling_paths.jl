using SHA, TOML

# Use the archived table names for the paper settings. Other runs keep their
# complete parameters alongside the results so changes in any option are safe.
function sampling_output(script, args)
    stem = splitext(basename(script))[1]
    q = args["sample_ratios"][3]
    paper = Dict{String,Any}(
        "N_occ" => 5, "N_vir" => 8, "n_trials" => 20, "rand_seed" => 42,
        "eps_min" => 0.0, "eps_max" => 1.0, "eps_step" => 0.1,
        "scaling" => false, "sample_ratios" => [1.0, 1.0, q, q],
    )
    if endswith(stem, "_resampled")
        merge!(paper, Dict(
            "loss_weights" => ones(4), "learn_rate" => 0.1, "decay_iter" => 10,
            "stopping_tol" => 1e-8, "inner_iter" => 20, "max_iter" => 2000,
            "decay_rate" => 0.004,
        ))
        if stem == "fig08_resampled"
            merge!(paper, Dict{String,Any}(
                "inner_iter" => 10, "max_iter" => 8000, "decay_rate" => 0.006,
                "trial_offset" => 0, "sample_seed" => -1,
            ))
        end
    end

    output = get(ENV, "FITTING_OUTPUT_DIR", joinpath(ROOT, "build", "fitting"))
    if !isequal(args, paper)
        config = sprint(io -> TOML.print(io, args; sorted=true))
        output = joinpath(output, "custom", bytes2hex(sha256(config))[1:16])
        mkpath(output)
        write(joinpath(output, "parameters.toml"), config)
    else
        mkpath(output)
    end
    return joinpath(output, "$(stem)_q$(q).csv")
end
