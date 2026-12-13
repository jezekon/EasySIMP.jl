# Comparison of EasySIMP with other codes:
#   - top88.jl: the whole optimization in 2D, the algorithm of top88.m
#   - gridap_values.toml: one finite element analysis in 3D, computed in Gridap

using TOML

include("top88.jl")
include("models.jl")

"""
    optimize_half_mbb_beam(n_x, n_y, volume_fraction, filter_radius, filter_type)

The beam of `top88` in EasySIMP: one layer of cubes with u_z = 0 in all nodes. This is plane
strain, but top88 has plane stress with E and ν. The stiffness in the plane is the same with
Young's modulus E (1 + 2ν) / (1 + ν)² and Poisson's ratio ν / (1 + ν).

# Arguments
- The same as in `top88`

# Returns
- `OptimizationResult`. The compliance of `top88` is 2 × the energy
"""
function optimize_half_mbb_beam(n_x, n_y, volume_fraction, filter_radius, filter_type)
    return redirect_stdout(devnull) do
        # Mesh, numbered along x first as in top88
        upper_corner = Vec((Float64(n_x), Float64(n_y), 1.0))
        grid = generate_grid(Hexahedron, (n_x, n_y, 1), Vec((0.0, 0.0, 0.0)), upper_corner)
        dh, cellvalues = setup_problem(grid)

        # Symmetry on the left side, support in the lower right corner, u_z = 0 everywhere
        left_side = select_nodes(grid, x -> x[1] < 1e-6)
        lower_right_corner = select_nodes(grid, x -> x[1] > n_x - 1e-6 && x[2] < 1e-6)
        supports = [
            create_constraint_handler(dh, left_side, [1]),
            create_constraint_handler(dh, lower_right_corner, [2]),
            create_constraint_handler(dh, 1:getnnodes(grid), [3]),
        ]

        # Force 1 in the upper left corner
        upper_left_corner = select_nodes(grid, x -> x[1] < 1e-6 && x[2] > n_y - 1e-6)
        load = PointLoad(dh, collect(upper_left_corner), [0.0, -1.0, 0.0])

        # Material of plane strain for E = 1, Emin = 1e-9 and ν = 0.3 in plane stress
        ν = 0.3
        E_factor = (1 + 2ν) / (1 + ν)^2
        parameters = OptimizationParameters(
            E0 = E_factor,
            Emin = 1e-9 * E_factor,
            ν = ν / (1 + ν),
            volume_fraction = volume_fraction,
            max_iterations = 500,
            filter_radius = filter_radius,
            filter_type = filter_type,
        )
        return simp_optimize(grid, dh, cellvalues, [load], supports, parameters)
    end
end

"""
    analyze_in_easysimp(model)

Analysis of one model of `reference_models` by the functions that `simp_optimize` calls in
each iteration.

# Arguments
- `model`: One of `reference_models()`

# Returns
- `compliance`: Work of the loads, 2 × the energy
- `sensitivities`: Derivative of the compliance by the density of each element
- `von_mises`: Von Mises stress of each element, from its average stress
"""
function analyze_in_easysimp(model)
    (; grid, E0, ν, rho_lin, densities, body_force) = model
    Emin, p = 1e-9 * E0, 3.0
    dh, cellvalues = setup_problem(grid)
    material_model = create_simp_material_model(E0, ν, Emin, p; rho_lin = rho_lin)

    # Tractions and supports
    f_loads = zeros(ndofs(dh))
    for (region, force) in model.tractions
        load = SurfaceTractionLoad(dh, grid, select_nodes(grid, region), force)
        apply_load_condition!(f_loads, load)
    end
    supports = [
        create_constraint_handler(dh, select_nodes(grid, region), directions) for
        (region, directions) in model.supports
    ]

    # Displacements
    u = zeros(ndofs(dh))
    n_basefuncs = getnbasefunctions(cellvalues)
    energy = EasySIMP.Optimization.solve_equilibrium!(
        u,
        allocate_matrix(dh),
        zeros(ndofs(dh)),
        dh,
        cellvalues,
        material_model,
        densities,
        initialize_element_cache(dh, cellvalues, material_model, getncells(grid)),
        zeros(n_basefuncs, n_basefuncs),
        zeros(n_basefuncs),
        f_loads,
        supports,
        (body_force, 1.0),
    )

    # Sensitivities and stresses
    sensitivities = calculate_sensitivities(
        grid,
        dh,
        cellvalues,
        densities,
        u,
        E0,
        Emin,
        ν,
        p;
        unit_body_forces = calculate_unit_body_force_vectors(dh, cellvalues, body_force),
        rho_lin = rho_lin,
    )
    stresses, _, _ = calculate_stresses_simp(u, dh, cellvalues, material_model, densities)
    von_mises = map(1:getncells(grid)) do e
        return calculate_von_mises_stress(sum(stresses[e]) / length(stresses[e]))
    end
    return (; compliance = 2 * energy, sensitivities, von_mises)
end

@testset "Reference: top88.m" begin
    # Half MBB beam with 60 × 20 elements, from the uniform start to the end.
    #
    # First top88.jl itself is checked against the original code. Fig. 3 of Andreassen et al.
    # (2011) gives the compliance 216.81 with the sensitivity filter and 233.71 with the
    # density filter. The numbers of the iterations 1 to 4 and 144 are the output of top88.m
    # with the density filter, published in https://github.com/MultiSimOLab/HyperShape.jl
    # (validation/data/top88).
    #
    # EasySIMP differs from top88.m in two details: the lower limit of the densities is 1e-3
    # instead of 0, and the bisection is more accurate. With these two details top88.jl is the
    # same algorithm, so every iteration has the same compliance. The differences are below
    # 1e-8, because the bisection of EasySIMP allows the error 1e-9 of the volume.
    original_history =
        [1007.0221007209086, 579.22630637517716, 420.1237963451245, 359.00181634544037]
    for (filter_type, published) in ((:sensitivity, 216.81), (:density, 233.71))
        original = top88(60, 20, 0.5, 2.4, filter_type)
        @test round(last(original.compliance); digits = 2) == published
        if filter_type == :density
            @test length(original.compliance) == 144
            @test isapprox(original.compliance[1:4], original_history; rtol = 1e-9)
            @test isapprox(last(original.compliance), 233.71457280692098; rtol = 1e-9)
        end

        reference =
            top88(60, 20, 0.5, 2.4, filter_type; lower_limit = 1e-3, bisection_steps = 100)
        result = optimize_half_mbb_beam(60, 20, 0.5, 2.4, filter_type)
        @test result.converged
        @test result.iterations == length(reference.compliance)
        @test all(isapprox.(2 .* result.energy_history, reference.compliance; rtol = 1e-6))
        @test maximum(abs, result.densities .- reference.densities) < 1e-6
    end
end

@testset "Reference: Gridap" begin
    # One analysis of the two models of models.jl: hexahedra and tetrahedra, tractions, body
    # force, symmetry plane, densities from 0.05 to 0.95. EasySIMP and Gridap use the same
    # linear elements and the same Gauss points, so the results differ only by the round-off
    # error, about 1e-12 of the largest value. The sensitivities and the stresses are compared
    # in the 40 saved elements. These include the element with the largest sensitivity.
    reference_values = TOML.parsefile(joinpath(@__DIR__, "gridap_values.toml"))
    for model in redirect_stdout(reference_models, devnull)
        reference = reference_values[model.name]
        result = redirect_stdout(() -> analyze_in_easysimp(model), devnull)
        @test isapprox(result.compliance, reference["compliance"]; rtol = 1e-10)
        for name in ("sensitivities", "von_mises")
            expected = reference[name]
            computed = getproperty(result, Symbol(name))[reference["elements"]]
            @test maximum(abs, computed .- expected) < 1e-10 * maximum(abs, expected)
        end
    end
end
