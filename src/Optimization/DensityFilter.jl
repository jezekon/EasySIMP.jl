"""
DensityFilter.jl - Density filtering for SIMP topology optimization

Implements the density filter and its chain rule transformation for
converting sensitivities between physical and design variable spaces.
"""

using LinearAlgebra

export apply_density_filter_cached!, apply_density_filter_chain_rule_cached!

# =============================================================================
# DENSITY FILTER (CACHED)
# =============================================================================

"""
    apply_density_filter_cached!(filtered_densities, cache, densities; solid_elements=Int[])

Apply density filter using pre-computed neighbors. Replaces each element density
with a volume-weighted average over neighbors within the filter radius. The solid elements
get the density 1 instead of the average.

Formula: ρ̃_e = Σ H_ei V_i ρ_i / Σ H_ei V_i
where H_ei = max(0, R - ||x_e - x_i||)

# Arguments
- `filtered_densities`: Output vector (modified in-place)
- `cache`: Pre-computed FilterCache
- `densities`: Current density distribution (design variables)
- `solid_elements`: Numbers of the elements with the physical density 1 (default: none)

# Returns
- `filtered_densities` (modified in-place)
"""
function apply_density_filter_cached!(
    filtered_densities::Vector{Float64},
    cache::FilterCache,
    densities::Vector{Float64};
    solid_elements::Vector{Int} = Int[],
)
    n_cells = length(densities)
    cell_centers = cache.cell_centers
    filter_radius = cache.filter_radius
    element_volumes = cache.element_volumes

    @inbounds for i = 1:n_cells
        numerator = 0.0
        denominator = 0.0
        center_i = cell_centers[i]

        for j in cache.neighbor_lists[i]
            distance = norm(cell_centers[j] - center_i)
            weight = max(0.0, filter_radius - distance)

            if weight > 0.0
                wv = weight * element_volumes[j]
                numerator += wv * densities[j]
                denominator += wv
            end
        end

        # The denominator is zero only for the filter radius 0. It has the unit length⁴, so it
        # must not be compared with a small number.
        filtered_densities[i] = denominator > 0.0 ? numerator / denominator : densities[i]
    end

    # The solid elements get the density 1 instead of the average
    filtered_densities[solid_elements] .= 1.0

    return filtered_densities
end

"""
    apply_density_filter_chain_rule_cached!(filtered_sens, cache, sensitivities;
                                            solid_elements=Int[])

Apply chain rule for density filter to transform sensitivities from
filtered (physical) space back to design variable space.

Formula: ∂f/∂ρ_e = Σ_{i∈N_e} (H_ie V_e / Σ_j H_ij V_j) * ∂f/∂ρ̃_i

Uses the transpose of the density filter operator. The physical density of a solid element
is 1 for every design, so the sum leaves out the solid elements i. With the filter radius 0,
the filter keeps every density, so the sensitivities pass through unchanged.

# Arguments
- `filtered_sens`: Output vector (modified in-place)
- `cache`: Pre-computed FilterCache
- `sensitivities`: Sensitivities w.r.t. filtered densities (∂f/∂ρ̃)
- `solid_elements`: Numbers of the elements with the physical density 1 (default: none)

# Returns
- `filtered_sens` (modified in-place)
"""
function apply_density_filter_chain_rule_cached!(
    filtered_sens::Vector{Float64},
    cache::FilterCache,
    sensitivities::Vector{Float64};
    solid_elements::Vector{Int} = Int[],
)
    n_cells = length(sensitivities)
    cell_centers = cache.cell_centers
    filter_radius = cache.filter_radius
    element_volumes = cache.element_volumes

    fill!(filtered_sens, 0.0)

    # Mark the solid elements. Their physical density does not depend on the design.
    is_solid = falses(n_cells)
    is_solid[solid_elements] .= true

    # Transpose operation: for each element i, distribute its sensitivity
    # contribution to all its neighbors e. A solid element i has no contribution.
    @inbounds for i = 1:n_cells
        is_solid[i] && continue
        center_i = cell_centers[i]

        # Compute denominator for element i: Σ_j H_ij V_j
        denominator_i = 0.0
        for j in cache.neighbor_lists[i]
            distance = norm(cell_centers[j] - center_i)
            weight = max(0.0, filter_radius - distance)
            if weight > 0.0
                denominator_i += weight * element_volumes[j]
            end
        end

        if denominator_i > 0.0
            for e in cache.neighbor_lists[i]
                distance = norm(cell_centers[e] - center_i)
                weight = max(0.0, filter_radius - distance)
                if weight > 0.0
                    filtered_sens[e] +=
                        (weight * element_volumes[e] / denominator_i) * sensitivities[i]
                end
            end
        else
            # Filter radius 0: the filter keeps the density of i, so its sensitivity passes
            # through unchanged
            filtered_sens[i] += sensitivities[i]
        end
    end

    return filtered_sens
end
