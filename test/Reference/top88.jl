# Reference for the whole optimization: the algorithm of top88.m in Julia.
#
# top88.m (Andreassen et al. 2011, doi:10.1007/s00158-010-0594-7) optimizes one half of the MBB
# beam in 2D. It has square elements with four nodes in plane stress, a sensitivity filter or
# a density filter, and the optimality criteria. This file repeats its steps without Ferrite
# and without EasySIMP, so it cannot repeat an error of the package.
#
#            F = 1
#            ↓
#          o ┌──────────────────────┐
#          o │                      │  n_y elements of the size 1
#          o └──────────────────────┘
#          ↑       n_x elements     o ← u_y = 0 in the lower right corner
#          u_x = 0 on the left side (symmetry)

using LinearAlgebra
using SparseArrays

"""
    square_stiffness(ν)

Stiffness matrix of the element with four nodes on the unit square, in plane stress and with
Young's modulus 1. It is the integral of Bᵀ D B, computed exactly by 2 × 2 Gauss points.

# Arguments
- `ν`: Poisson's ratio

# Returns
- 8 × 8 matrix for u_x and u_y of the nodes (0, 0), (1, 0), (1, 1), (0, 1), in this order
"""
function square_stiffness(ν)
    # Stress from strain in plane stress
    D = [1 ν 0; ν 1 0; 0 0 (1-ν)/2] / (1 - ν^2)

    # Sum over the Gauss points, each with the weight 1/4
    stiffness = zeros(8, 8)
    gauss_points = (0.5 - 0.5 / sqrt(3), 0.5 + 0.5 / sqrt(3))
    for x in gauss_points, y in gauss_points
        # Derivatives of the shape functions (1-x)(1-y), x(1-y), xy, (1-x)y
        dN_dx = [-(1 - y), 1 - y, y, -y]
        dN_dy = [-(1 - x), -x, x, 1 - x]

        # Matrix B: strains ε_x, ε_y, γ_xy from the displacements
        B = zeros(3, 8)
        B[1, 1:2:end] = dN_dx
        B[2, 2:2:end] = dN_dy
        B[3, 1:2:end] = dN_dy
        B[3, 2:2:end] = dN_dx
        stiffness += B' * D * B / 4
    end
    return stiffness
end

"""
    top88(n_x, n_y, volume_fraction, filter_radius, filter_type;
          lower_limit = 0.0, bisection_steps = nothing)

Optimize the half MBB beam as top88.m does, with E0 = 1, Emin = 1e-9, ν = 0.3, the penalization 3
and the move limit 0.2.
1. Number the degrees of freedom and set the load and the supports.
2. Compute the filter weights H = max(0, filter_radius - distance of the element centers).
3. Solve K u = f for the physical densities and save the compliance fᵀu.
4. Compute the sensitivities of the compliance and of the volume, and filter them.
5. Update the densities by the optimality criteria. Bisection finds the Lagrange multiplier λ.
6. Repeat the steps 3 to 5 until no density changes by more than 0.01.

# Arguments
- `n_x`, `n_y`: Number of elements along x and y
- `volume_fraction`: Target volume fraction, also the density at the start
- `filter_radius`: Filter radius, in element sizes
- `filter_type`: `:sensitivity` or `:density` (`ft = 1` or `ft = 2` in top88.m)
- `lower_limit`: Lower limit of the densities. In top88.m it is 0
- `bisection_steps`: Number of steps of the bisection, 100 steps are exact up to the round-off
  error. The default `nothing` is the rule of top88.m: the bisection stops when the interval
  of λ is below 1e-3 of the sum of its bounds

# Returns
- `compliance`: Compliance of each iteration
- `densities`: Physical densities of the last design, numbered along x first
"""
function top88(
    n_x,
    n_y,
    volume_fraction,
    filter_radius,
    filter_type;
    lower_limit = 0.0,
    bisection_steps = nothing,
)
    E0, Emin, ν, p, move_limit = 1.0, 1e-9, 0.3, 3, 0.2
    n_elements = n_x * n_y
    n_dofs = 2 * (n_x + 1) * (n_y + 1)

    # 1. Degrees of freedom of each element. The node n has u_x at 2n - 1 and u_y at 2n.
    node(i, j) = (j - 1) * (n_x + 1) + i
    element_dofs = zeros(Int, 8, n_elements)
    for j = 1:n_y, i = 1:n_x
        nodes = [node(i, j), node(i + 1, j), node(i + 1, j + 1), node(i, j + 1)]
        element_dofs[1:2:end, (j-1)*n_x+i] = 2 .* nodes .- 1
        element_dofs[2:2:end, (j-1)*n_x+i] = 2 .* nodes
    end

    # Load in the upper left corner, supports on the left side and in the lower right corner
    f = zeros(n_dofs)
    f[2*node(1, n_y + 1)] = -1.0
    fixed_dofs = [[2 * node(1, j) - 1 for j = 1:(n_y+1)]; 2 * node(n_x + 1, 1)]
    free_dofs = setdiff(1:n_dofs, fixed_dofs)

    # 2. Filter weights of all pairs of elements
    centers = [(i, j) for j = 1:n_y for i = 1:n_x]
    weight(a, b) = max(0.0, filter_radius - hypot(a[1] - b[1], a[2] - b[2]))
    H = sparse([weight(a, b) for a in centers, b in centers])
    weight_sums = vec(sum(H; dims = 2))

    # Stiffness matrix for Young's modulus 1, positions of its values in the matrix K
    stiffness = square_stiffness(ν)
    rows = vec(repeat(element_dofs; outer = (8, 1)))
    columns = vec(repeat(element_dofs; inner = (8, 1)))

    densities = fill(volume_fraction, n_elements)
    physical_densities = copy(densities)
    u = zeros(n_dofs)
    compliance = Float64[]
    change = 1.0
    while change > 0.01
        # 3. Displacements and compliance
        E = Emin .+ physical_densities .^ p .* (E0 - Emin)
        K = sparse(rows, columns, vec(vec(stiffness) * E'), n_dofs, n_dofs)
        u[free_dofs] = cholesky(Symmetric(K[free_dofs, free_dofs])) \ f[free_dofs]
        push!(compliance, dot(f, u))

        # 4. Sensitivities of the compliance and of the volume
        unit_energies = [dot(u[dofs], stiffness, u[dofs]) for dofs in eachcol(element_dofs)]
        dc = -p .* physical_densities .^ (p - 1) .* (E0 - Emin) .* unit_energies
        dv = ones(n_elements)
        if filter_type == :sensitivity
            dc = H * (densities .* dc) ./ weight_sums ./ max.(1e-3, densities)
        else
            dc = H * (dc ./ weight_sums)
            dv = H * (dv ./ weight_sums)
        end

        # 5. Optimality criteria: bisection between the bounds of λ
        λ_low, λ_high = 0.0, 1e9
        lower = max.(lower_limit, densities .- move_limit)
        upper = min.(1.0, densities .+ move_limit)
        new_densities = densities
        step = 0
        while bisection_steps === nothing ?
              (λ_high - λ_low) / (λ_low + λ_high) > 1e-3 :
              step < bisection_steps
            step += 1
            λ = (λ_low + λ_high) / 2
            new_densities = clamp.(densities .* sqrt.(-dc ./ dv ./ λ), lower, upper)
            physical_densities =
                filter_type == :sensitivity ? new_densities : H * new_densities ./ weight_sums
            if sum(physical_densities) > volume_fraction * n_elements
                λ_low = λ
            else
                λ_high = λ
            end
        end

        # 6. Largest change of a density
        change = maximum(abs, new_densities .- densities)
        densities = new_densities
    end

    return (; compliance, densities = physical_densities)
end
