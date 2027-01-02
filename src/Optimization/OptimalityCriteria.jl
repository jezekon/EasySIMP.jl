"""
OptimalityCriteria.jl

Implementation of Optimality Criteria method for SIMP topology optimization.
Based on Sigmund (2001) 99-line topology optimization code.
"""

using Statistics: median

export optimality_criteria_update, check_sensitivity_health

"""
    check_sensitivity_health(sensitivities)

Check if sensitivities are in a reasonable range for OC algorithm.
Uses relative thresholds (median-based) instead of absolute values.
Warns user only if problems are detected. The sign is not checked: with a body force
many sensitivities are positive (see `calculate_sensitivities!`).
"""
function check_sensitivity_health(sensitivities::Vector{Float64})
    abs_sens = abs.(sensitivities)
    med = median(abs_sens)
    largest = maximum(abs_sens)

    if largest == 0.0
        @warn "All sensitivities are zero."
        return false
    end

    range_ratio = largest / med
    if range_ratio > 1e8
        @warn "Sensitivity range too large (max/median: $(range_ratio)). Check problem scaling."
        return false
    end

    return true
end

"""
    optimality_criteria_update(densities, sensitivities, volume_sensitivities,
                              target_volume_fraction, total_volume, element_volumes,
                              move_limit, damping; use_density_filter=false,
                              solid_elements=Int[])

Update design variables using the Optimality Criteria method.

# Arguments
- `densities`: Current density distribution
- `sensitivities`: Sensitivity of objective function w.r.t. design densities
- `volume_sensitivities`: Sensitivity of volume constraint w.r.t. design densities
  (chain-rule transformed for density filter, raw V_i/V_total for sensitivity filter)
- `target_volume_fraction`: Target volume fraction
- `total_volume`: Total volume of the design domain
- `element_volumes`: Volume of each element
- `move_limit`: Maximum change in density per iteration (default: 0.2), a number or one
  value per element
- `damping`: Damping coefficient (default: 0.5)
- `use_density_filter`: Whether the densities are filtered by the density filter. The target
  volume then belongs to the filtered densities (default: false)
- `solid_elements`: Numbers of the elements that keep the density 1 (default: none). Their
  volume counts in the target volume

# Returns
- `(new_densities, lagrange_multiplier)`: Updated densities and final λ

# Method
Uses Sigmund's OC formula:
x_new = max(x_min, max(x - move, min(1, min(x + move, x * sqrt(-dc/λ)))))

where λ is found by bisection to satisfy the volume constraint. The bisection stops when the
error of the volume is less than 1e-9 of the total volume.

With the density filter, the volume of the filtered densities is a linear function of the design
densities, and `volume_sensitivities` are its derivatives. One scalar product therefore gives the
volume in each step of the bisection, without the filter.
"""
function optimality_criteria_update(
    densities::Vector{Float64},
    sensitivities::Vector{Float64},
    volume_sensitivities::Vector{Float64},
    target_volume_fraction::Float64,
    total_volume::Float64,
    element_volumes::Vector{Float64},
    move_limit::Union{Float64,AbstractVector{Float64}} = 0.2,
    damping::Float64 = 0.5;
    use_density_filter::Bool = false,
    solid_elements::Vector{Int} = Int[],
)
    # Check sensitivity health (warns only if problems detected)
    check_sensitivity_health(sensitivities)

    n_elements = length(densities)
    target_volume = target_volume_fraction * total_volume
    x_min = 1e-3

    # Largest ratio -dc/dx / (dV/dx). An element with dV/dx = 0 has no effect on the volume.
    largest_ratio = 0.0
    for i = 1:n_elements
        if volume_sensitivities[i] > 0.0
            largest_ratio = max(largest_ratio, -sensitivities[i] / volume_sensitivities[i])
        end
    end

    # Bisection algorithm to find Lagrange multiplier. The bounds and the tolerance come from
    # the model, so the result does not depend on its units. At λ_high every element is at its
    # lower limit. Without a negative sensitivity λ_high is eps(), because λ must not be zero.
    λ_low = 0.0
    λ_high = max(largest_ratio / x_min^(1 / damping), eps())
    tolerance = 1e-9 * total_volume

    # Limit of the steps. λ_high grows as 1000^(1 / damping), so a small damping needs more
    # steps: fewer than 100 for the damping 0.5, about 260 for 0.05 and 400 for 0.03. If the
    # target volume cannot be reached, λ is halved in every step. After 1000 steps, λ dV/dx
    # could be zero and the densities NaN, so the limit is not higher.
    max_iter = 400

    new_densities = copy(densities)

    # Volume of the physical densities = volume_weights · design densities + constant_volume.
    # With the density filter, the derivatives leave out the solid elements, whose physical
    # density is always 1. Their volume is the constant part.
    if use_density_filter
        volume_weights = total_volume .* volume_sensitivities
        constant_volume = sum(element_volumes[solid_elements])
    else
        volume_weights = element_volumes
        constant_volume = 0.0
    end

    λ_mid = NaN
    for iter = 1:max_iter
        λ_mid = 0.5 * (λ_low + λ_high)

        # Update densities using Sigmund's OC formula
        for i = 1:n_elements
            # Optimality ratio: Be = -dc/dx / (λ * dV/dx). Design-dependent loads can make
            # dc/dx positive; such cells are only reduced (Be = 0), never grown.
            Be = max(0.0, -sensitivities[i]) / (λ_mid * volume_sensitivities[i])

            # Update with damping
            optimality_ratio = densities[i] * (Be^damping)

            # Apply move limits and bounds
            m = move_limit isa Float64 ? move_limit : move_limit[i]
            new_densities[i] = max(
                x_min,
                max(densities[i] - m, min(1.0, min(densities[i] + m, optimality_ratio))),
            )
        end

        # The solid elements keep the density 1 (passive elements, Andreassen et al. 2011,
        # Sect. 5.3). Their value from the formula is not used.
        new_densities[solid_elements] .= 1.0

        # Check volume constraint on physical densities
        current_volume = dot(new_densities, volume_weights) + constant_volume
        volume_error = current_volume - target_volume

        if abs(volume_error) < tolerance
            break
        end

        # Update λ bounds for bisection
        if volume_error > 0
            λ_low = λ_mid  # Too much material, increase λ
        else
            λ_high = λ_mid  # Too little material, decrease λ
        end

        # Check for convergence failure
        if iter == max_iter
            @warn "OC bisection did not converge within $max_iter iterations. Volume error: $volume_error"
        end
    end

    return new_densities, λ_mid
end

