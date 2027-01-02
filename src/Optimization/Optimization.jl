module Optimization

using Ferrite
using SparseArrays
using LinearAlgebra
using Printf
using Dates
using ..FiniteElementAnalysis
using ..Utils
using ..PostProcessing

# Export main functions
export simp_optimize, OptimizationParameters, OptimizationResult

# Export filter cache
export FilterCache, create_filter_cache

# Include submodules
include("FilterCommon.jl")
include("SensitivityFilter.jl")
include("DensityFilter.jl")
include("OptimalityCriteria.jl")
include("SensitivityAnalysis.jl")
include("OptimizationLogger.jl")
include("LinearSolver.jl")

# =============================================================================
# OPTIMIZATION PARAMETERS
# =============================================================================

"""
    OptimizationParameters(; E0 = 1.0, volume_fraction = 0.5, filter_radius = 1.5, ...)

Parameters for SIMP topology optimization. Every field is a keyword argument of the
constructor. The default value is in parentheses.

The package has no units of its own. All inputs must be in one consistent system, for example
N, mm, MPa and t, where the energy is in N·mm.

# Fields
Material:
- `E0` (1.0): Young's modulus of the solid material
- `Emin` (1e-9): Young's modulus of the void elements, in the units of `E0`. It must be much
  smaller than `E0`, for example 1e-9 · `E0`
- `ν` (0.3): Poisson's ratio
- `p` (3.0): SIMP penalization power
- `rho_lin` (0.0): Stiffness interpolation is linear below this density, 0 gives plain SIMP.
  Use about 0.1 with body forces (Bruyneel & Duysinx 2005), see `simp_interpolation`

Optimization:
- `volume_fraction` (0.5): Target volume divided by the volume of the mesh
- `max_iterations` (200): Maximum number of iterations
- `tolerance` (0.01): The run converges when no density changes by this value or more in one
  iteration
- `move_limit` (0.2): Maximum change of a density in one iteration
- `damping` (0.5): Damping exponent of the optimality criteria (OC) update
- `adaptive_move` (false): Per-element move limits, adapted like the asymptotes of MMA (Svanberg
  1987): ×0.7 when the change of ρ_e reverses its sign, ×1.2 (up to `move_limit`) when it
  keeps it, floor 1e-3. Stops the period-two oscillation of OC under design-dependent body
  forces. With `false`, `move_limit` is fixed

Filter:
- `filter_type` (:sensitivity): `:sensitivity` or `:density`
- `filter_radius` (1.5): Filter radius as a multiple of the mean element size. 0 turns the
  filter off

Computation:
- `use_cache` (true): Store the stiffness matrix of every element for the whole run. The assembly
  of the stiffness matrix then only scales the stored matrices. The sensitivity analysis does not
  use them
- `solver` (:cholesky): Solver of K u = f in every iteration, `:cholesky` or `:cholesky_metis`.
  Both are the sparse Cholesky factorization of CHOLMOD, and their results agree up to round-off
  error. `:cholesky` orders the unknowns by AMD. With `:cholesky_metis`, CHOLMOD also tries the
  order of METIS, takes the better one and keeps it for the whole run. This saves time and memory
  on fine meshes

Files written during the run:
- `export_path` (""): Directory for the files. It gets `optimization_progress.csv` with one line
  per iteration and `optimization_summary.txt`. With the empty default, no files are written
- `export_interval` (0): Write a VTU file every N iterations, 0 writes none. Needs `export_path`
- `tolerance_checkpoints` (Float64[]): Write a VTU file when the largest change of a density first
  falls below each of these values. The name has the value in percent: `final_results_05tol.vtu`
  for 0.05, `final_results_0_5tol.vtu` for 0.005. Needs `export_path`
- `task_name` ("SIMP_Optimization"): Name of the run in the summary file
"""
mutable struct OptimizationParameters
    # Material properties
    E0::Float64
    Emin::Float64
    ν::Float64
    p::Float64
    rho_lin::Float64

    # Optimization settings
    volume_fraction::Float64
    max_iterations::Int
    tolerance::Float64

    # Filter settings
    filter_radius::Float64
    filter_type::Symbol  # :sensitivity or :density

    # OC parameters
    move_limit::Float64
    damping::Float64
    adaptive_move::Bool

    # Performance
    use_cache::Bool
    solver::Symbol  # :cholesky or :cholesky_metis

    # Intermediate export settings
    export_interval::Int
    export_path::String

    # Task name for logging
    task_name::String

    # Tolerance checkpoints for multi-tolerance export
    tolerance_checkpoints::Vector{Float64}

    function OptimizationParameters(;
        E0 = 1.0,
        Emin = 1e-9,
        ν = 0.3,
        p = 3.0,
        volume_fraction = 0.5,
        max_iterations = 200,
        tolerance = 0.01,
        filter_radius = 1.5,
        filter_type = :sensitivity,
        move_limit = 0.2,
        damping = 0.5,
        adaptive_move = false,
        use_cache = true,
        solver = :cholesky,
        export_interval = 0,
        export_path = "",
        task_name = "SIMP_Optimization",
        tolerance_checkpoints = Float64[],
        rho_lin = 0.0,
    )
        new(
            E0,
            Emin,
            ν,
            p,
            rho_lin,
            volume_fraction,
            max_iterations,
            tolerance,
            filter_radius,
            filter_type,
            move_limit,
            damping,
            adaptive_move,
            use_cache,
            solver,
            export_interval,
            export_path,
            task_name,
            tolerance_checkpoints,
        )
    end
end

# =============================================================================
# OPTIMIZATION RESULT
# =============================================================================

"""
    OptimizationResult

Results from SIMP topology optimization.

# Fields
- `densities`: Final density of each element. With the density filter, these are the filtered
  (physical) densities
- `displacements`: Final displacement vector, in the dof numbering of the DofHandler
- `stresses`: Stress field (Dict of stress tensors)
- `energy`: Final strain energy U = ½ uᵀ K u. It is half of the compliance c = uᵀ K u that top88
  prints
- `volume`: Final volume
- `iterations`: Number of iterations performed
- `converged`: Whether optimization converged
- `energy_history`: Strain energy at each iteration
- `volume_history`: Volume at each iteration
- `problem`: The inputs of the run that the result files keep, see
  `?EasySIMP.PostProcessing.ProblemData`
"""
struct OptimizationResult
    densities::Vector{Float64}
    displacements::Vector{Float64}
    stresses::Dict
    energy::Float64
    volume::Float64
    iterations::Int
    converged::Bool
    energy_history::Vector{Float64}
    volume_history::Vector{Float64}
    problem::ProblemData
end

# =============================================================================
# MAIN OPTIMIZATION FUNCTION
# =============================================================================

"""
    simp_optimize(grid, dh, cellvalues, loads, boundary_conditions, params, acceleration_data=nothing;
                  solid_elements=Int[], solid_nodes=Int[])

Run SIMP topology optimization with memory-optimized implementation. It minimizes the strain
energy U = ½ uᵀ K u for the given volume fraction.

The supports must prevent every rigid body motion of the mesh (3 translations and 3 rotations).
Otherwise the stiffness matrix is singular. The run then usually stops with a `PosDefException`, or
it gives a warning about the residual. The displacements of such a run are wrong.

# Arguments
- `grid`: Ferrite Grid object
- `dh`: DofHandler
- `cellvalues`: CellValues for interpolation
- `loads`: Vector of load conditions (PointLoad, SurfaceTractionLoad); they do not depend
  on the design and are assembled once
- `boundary_conditions`: Vector of ConstraintHandlers (see `create_constraint_handler`)
- `params`: OptimizationParameters
- `acceleration_data`: Optional tuple (acceleration_vector, density) for body forces; the
  body force density · ρ_e · acceleration acts on every cell and changes with the design
- `solid_elements`: Numbers of the elements that keep the density 1 during the whole run,
  for example the surroundings of a bolt (see `select_elements`). Their volume counts in
  the volume fraction. Default: none
- `solid_nodes`: Numbers of the nodes in the region of the solid elements (see `select_nodes`
  with the condition of `select_elements`). They do not change the optimization. The result
  files hold them, because a shape optimization keeps nodes and not elements. A node without a
  solid element is left out. Default: none

# Returns
- `OptimizationResult` with the final design and the history, for example `results.densities`,
  `results.energy` and `results.converged`. See `?EasySIMP.OptimizationResult`
"""
function simp_optimize(
    grid::Grid,
    dh::DofHandler,
    cellvalues,
    loads,
    boundary_conditions,
    params::OptimizationParameters,
    acceleration_data = nothing;
    solid_elements = Int[],
    solid_nodes = Int[],
)
    print_info("Starting SIMP topology optimization")

    # Create volume quadrature and calculate element volumes
    volume_cellvalues = create_volume_quadrature(grid)
    element_volumes = calculate_element_volumes(grid, volume_cellvalues)
    total_volume = sum(element_volumes)

    # Check the filter type, the solver and the solid elements. The logger below overwrites the
    # progress file of an earlier run, so a wrong input gives its error before that.
    check_filter_type(params.filter_type)
    linear_solver = LinearSolver(params.solver)
    solid_elements =
        check_solid_elements(solid_elements, element_volumes, params.volume_fraction)
    solid_nodes = check_solid_nodes(solid_nodes, solid_elements, grid)

    # The inputs of the run for the result files
    body_force = acceleration_data === nothing ? zeros(3) :
        Float64.(collect(acceleration_data[1]) .* acceleration_data[2])
    problem = ProblemData(
        collect(loads),
        collect(boundary_conditions),
        params.E0,
        params.ν,
        params.filter_radius * estimate_element_size(grid),
        body_force,
        solid_elements,
        solid_nodes,
    )

    # Initialize logger
    logger = nothing
    if !isempty(params.export_path)
        logger = OptimizationLogger(params.export_path, params.task_name)
    end

    # Body-force vectors for unit element density: f_e = ρ_e g_e enters the sensitivity
    unit_body_forces = nothing
    if acceleration_data !== nothing
        acceleration_vector, base_density = acceleration_data
        print_info("Variable density acceleration enabled: $(acceleration_vector)")
        unit_body_forces =
            calculate_unit_body_force_vectors(dh, cellvalues, acceleration_vector .* base_density)
    end

    # =========================================================================
    # PRE-ALLOCATIONS (ONCE BEFORE LOOP)
    # =========================================================================
    n_cells = getncells(grid)
    n_dofs = ndofs(dh)
    n_basefuncs = getnbasefunctions(cellvalues)

    # Global matrices - allocated ONCE, reused every iteration
    K = allocate_matrix(dh)
    f = zeros(n_dofs)
    u = zeros(n_dofs)

    # Load vector of the design-independent loads, assembled ONCE
    f_loads = zeros(n_dofs)
    for load in loads
        apply_load_condition!(f_loads, load)
    end

    # Sensitivity vectors - allocated ONCE
    sensitivities = zeros(n_cells)
    filtered_sensitivities = zeros(n_cells)
    filtered_volume_sensitivities = zeros(n_cells)

    # Assembly buffer for in-place operations
    ke_buffer = zeros(n_basefuncs, n_basefuncs)
    fe_buffer = zeros(n_basefuncs)

    # Initialize densities: the target volume fraction, and 1 in the solid elements
    densities = fill(params.volume_fraction, n_cells)
    densities[solid_elements] .= 1.0
    old_densities = zeros(n_cells)
    filtered_densities = zeros(n_cells)
    use_density_filter = params.filter_type == :density

    # Create material model
    material_model =
        create_simp_material_model(params.E0, params.ν, params.Emin, params.p; rho_lin = params.rho_lin)

    print_data("Total mesh volume: $total_volume")

    # Print the number of the solid elements and their part of the mesh volume
    if !isempty(solid_elements)
        solid_fraction = sum(element_volumes[solid_elements]) / total_volume
        print_data("Solid elements: $(length(solid_elements)), volume fraction $solid_fraction")
    end

    # Create FilterCache - KD-tree built ONCE
    filter_cache = create_filter_cache(grid, params.filter_radius, element_volumes)
    print_filter_info(grid, params.filter_radius)

    # Volume sensitivities: chain-rule transform once (geometry-only, constant across iterations)
    volume_sens_physical = element_volumes ./ total_volume
    if use_density_filter
        apply_density_filter_chain_rule_cached!(
            filtered_volume_sensitivities, filter_cache, volume_sens_physical;
            solid_elements = solid_elements)
    else
        copyto!(filtered_volume_sensitivities, volume_sens_physical)
    end

    # Create element stiffness cache if enabled
    cache =
        params.use_cache ?
        initialize_element_cache(dh, cellvalues, material_model, n_cells) : nothing

    # Move limits per element (constant unless params.adaptive_move)
    move_limits = fill(params.move_limit, n_cells)
    previous_change = zeros(n_cells)

    # History tracking
    energy_history = Float64[]
    volume_history = Float64[]

    # Tolerance checkpoint tracking
    checkpoint_triggered = falses(length(params.tolerance_checkpoints))
    if !isempty(params.tolerance_checkpoints)
        print_info("Tolerance checkpoints enabled: $(params.tolerance_checkpoints)")
    end

    # =========================================================================
    # MAIN OPTIMIZATION LOOP
    # =========================================================================
    converged = false
    iteration = 0

    for iter = 1:params.max_iterations
        iteration = iter
        copyto!(old_densities, densities)

        # Density filter: compute physical densities before assembly
        if use_density_filter
            apply_density_filter_cached!(
                filtered_densities,
                filter_cache,
                densities;
                solid_elements = solid_elements,
            )
            physical_densities = filtered_densities
        else
            physical_densities = densities
        end

        # Finite element analysis (K, f and u are reused)
        energy = solve_equilibrium!(
            u,
            K,
            f,
            dh,
            cellvalues,
            material_model,
            physical_densities,
            cache,
            ke_buffer,
            fe_buffer,
            f_loads,
            boundary_conditions,
            acceleration_data;
            linear_solver = linear_solver,
        )

        # Calculate volume
        current_volume = dot(physical_densities, element_volumes)
        current_volume_fraction = current_volume / total_volume

        push!(energy_history, energy)
        push!(volume_history, current_volume)

        # Sensitivity analysis (reuse sensitivities vector)
        calculate_sensitivities!(
            sensitivities,
            grid,
            dh,
            cellvalues,
            physical_densities,
            u,
            params.E0,
            params.Emin,
            params.ν,
            params.p;
            unit_body_forces = unit_body_forces,
            rho_lin = params.rho_lin,
        )

        # Filter sensitivities
        if use_density_filter
            # Chain rule: transform sensitivities from physical to design space
            apply_density_filter_chain_rule_cached!(
                filtered_sensitivities,
                filter_cache,
                sensitivities;
                solid_elements = solid_elements,
            )
        else
            # Sigmund's sensitivity filter
            apply_sensitivity_filter_cached!(
                filtered_sensitivities,
                filter_cache,
                densities,
                sensitivities,
            )
        end

        # Update densities using OC
        densities, lagrange_multiplier = optimality_criteria_update(
            densities,
            filtered_sensitivities,
            filtered_volume_sensitivities,
            params.volume_fraction,
            total_volume,
            element_volumes,
            params.adaptive_move ? move_limits : params.move_limit,
            params.damping;
            use_density_filter = use_density_filter,
            solid_elements = solid_elements,
        )

        # Check convergence
        change = maximum(abs.(densities - old_densities))

        # Adapt the move limits: shrink where the change reverses its sign (oscillation)
        if params.adaptive_move
            @inbounds for i = 1:n_cells
                d = densities[i] - old_densities[i]
                s = d * previous_change[i]
                if s < 0
                    move_limits[i] = max(1e-3, 0.7 * move_limits[i])
                elseif s > 0
                    move_limits[i] = min(params.move_limit, 1.2 * move_limits[i])
                end
                previous_change[i] = d
            end
        end

        # Compute logging metrics
        n_gray = count(x -> 0.1 < x < 0.9, physical_densities)
        grayness = n_gray / length(physical_densities)
        max_displacement = maximum(abs, u)

        # Log iteration
        if logger !== nothing
            log_iteration!(
                logger,
                iteration,
                energy,
                current_volume_fraction,
                change,
                lagrange_multiplier,
                grayness,
                max_displacement,
            )
        end

        # Print progress
        @printf(
            "Iter %4d | Energy: %.4e | Vol.Frac: %.4f | Change: %.4e\n",
            iteration,
            energy,
            current_volume_fraction,
            change
        )

        # -----------------------------------------------------------------
        # CHECK TOLERANCE CHECKPOINTS
        # -----------------------------------------------------------------
        if !isempty(params.tolerance_checkpoints) && !isempty(params.export_path)
            for (idx, cp) in enumerate(params.tolerance_checkpoints)
                if !checkpoint_triggered[idx] && change < cp
                    checkpoint_triggered[idx] = true
                    tol_str = checkpoint_label(cp)

                    print_info(
                        "Tolerance checkpoint $(cp) reached at iteration $(iteration)",
                    )

                    export_intermediate_result(
                        joinpath(params.export_path, "final_results_$(tol_str)tol"),
                        grid,
                        dh,
                        cellvalues,
                        material_model,
                        physical_densities,
                        u,
                        energy,
                        current_volume,
                        iteration,
                        energy_history,
                        volume_history,
                        problem,
                    )
                end
            end
        end

        # Export intermediate results (periodic interval export)
        if params.export_interval > 0 && iteration % params.export_interval == 0
            if !isempty(params.export_path)
                export_intermediate_result(
                    joinpath(params.export_path, "iter_$(lpad(iteration, 4, '0'))"),
                    grid,
                    dh,
                    cellvalues,
                    material_model,
                    physical_densities,
                    u,
                    energy,
                    current_volume,
                    iteration,
                    energy_history,
                    volume_history,
                    problem,
                )
            end
        end

        # Periodic garbage collection to prevent fragmentation
        if iteration % 20 == 0
            GC.gc(false)  # Minor collection
        end

        if change < params.tolerance
            print_success("Converged after $iteration iterations")
            converged = true
            break
        end
    end

    # =========================================================================
    # FINAL ANALYSIS
    # =========================================================================

    # Compute final physical densities
    if use_density_filter
        apply_density_filter_cached!(
            filtered_densities,
            filter_cache,
            densities;
            solid_elements = solid_elements,
        )
        final_physical_densities = filtered_densities
    else
        final_physical_densities = densities
    end

    final_energy = solve_equilibrium!(
        u,
        K,
        f,
        dh,
        cellvalues,
        material_model,
        final_physical_densities,
        cache,
        ke_buffer,
        fe_buffer,
        f_loads,
        boundary_conditions,
        acceleration_data;
        linear_solver = linear_solver,
    )
    final_volume = dot(final_physical_densities, element_volumes)

    # Calculate stresses
    stress_field, max_von_mises, max_stress_cell =
        calculate_stresses_simp(u, dh, cellvalues, material_model, final_physical_densities)

    # Write summary and close logger
    if logger !== nothing
        write_summary(logger, final_energy, final_volume, converged)
        close_logger(logger)
    end

    # Final GC
    GC.gc(true)

    print_success("Optimization completed")
    print_data("Final energy: $final_energy")
    print_data("Final volume fraction: $(final_volume / total_volume)")

    return OptimizationResult(
        final_physical_densities,
        u,
        stress_field,
        final_energy,
        final_volume,
        iteration,
        converged,
        energy_history,
        volume_history,
        problem,
    )
end

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

"""
    checkpoint_label(tolerance) -> String

Tolerance in percent for the file name of a tolerance checkpoint. A whole number has two digits,
so 0.05 gives "05". In another number, the decimal point is replaced, so 0.005 gives "0_5" and
does not share its file with 0.001.

# Arguments
- `tolerance`: Value from `tolerance_checkpoints`

# Returns
- Label for the file name
"""
function checkpoint_label(tolerance)
    # Percent without the round-off error of the multiplication
    percent = round(100 * tolerance; sigdigits = 6)
    if percent >= 1 && isinteger(percent)
        return @sprintf("%02d", percent)
    end
    return replace(string(percent), "." => "_")
end

"""
    check_filter_type(filter_type)

Check the filter type of `simp_optimize`. Every name other than `:sensitivity` and `:density`
gives an error.

# Arguments
- `filter_type`: Filter type from the `OptimizationParameters`

# Returns
- `nothing`
"""
function check_filter_type(filter_type)
    # Only the two filters of the package
    if !(filter_type in (:sensitivity, :density))
        error("filter_type is :$filter_type, but it must be :sensitivity or :density")
    end
    return nothing
end

"""
    check_solid_elements(solid_elements, element_volumes, volume_fraction) -> Vector{Int}

Check the solid elements of `simp_optimize`. An input that does not satisfy step 2 or 3 gives
an error.
1. Each number is kept once, in increasing order.
2. Every number must be an element of the mesh.
3. The solid elements must have less volume than the target, so that a part of the target
   volume is left for the other elements.

# Arguments
- `solid_elements`: Numbers of the solid elements, in any collection
- `element_volumes`: Volume of each element
- `volume_fraction`: Target volume fraction

# Returns
- Numbers of the solid elements, each once, in increasing order
"""
function check_solid_elements(solid_elements, element_volumes, volume_fraction)
    # 1. Each number once, in increasing order
    checked_elements = sort!(unique(Int.(collect(solid_elements))))
    isempty(checked_elements) && return Int[]

    # 2. Only elements of the mesh
    n_cells = length(element_volumes)
    if first(checked_elements) < 1 || last(checked_elements) > n_cells
        error(
            "solid_elements has the numbers $(first(checked_elements)) to " *
            "$(last(checked_elements)), but the mesh has the elements 1 to $n_cells",
        )
    end

    # 3. Volume below the target
    solid_fraction = sum(element_volumes[checked_elements]) / sum(element_volumes)
    if solid_fraction >= volume_fraction
        error(
            "solid_elements has the volume fraction $solid_fraction, but the target " *
            "volume fraction is $volume_fraction",
        )
    end

    return checked_elements
end

"""
    check_solid_nodes(solid_nodes, solid_elements, grid) -> Vector{Int}

Check the nodes in the region of the solid elements.
1. Each number is kept once, in increasing order.
2. A number that is not in the mesh gives an error, and so do nodes without any solid element.
3. Only the nodes of the solid elements are kept. SIMP keeps an element solid when its center
   lies in the region, so the region can have nodes of other elements only.
4. Solid elements without any solid node give a message. A shape optimization keeps nodes, so it
   can remove the material of these elements.

# Arguments
- `solid_nodes`: Node numbers, for example from `select_nodes`
- `solid_elements`: Checked numbers of the solid elements, see `check_solid_elements`
- `grid`: Computational mesh

# Returns
- Checked numbers, empty without solid nodes
"""
function check_solid_nodes(solid_nodes, solid_elements, grid::Grid)
    # 1. Each number once, in increasing order
    checked_nodes = sort!(unique(Int.(collect(solid_nodes))))

    # 2. Only nodes of the mesh, and only next to solid elements
    n_nodes = getnnodes(grid)
    if !isempty(checked_nodes)
        if first(checked_nodes) < 1 || last(checked_nodes) > n_nodes
            error(
                "solid_nodes has the numbers $(first(checked_nodes)) to " *
                "$(last(checked_nodes)), but the mesh has the nodes 1 to $n_nodes",
            )
        end
        isempty(solid_elements) && error("solid_nodes needs solid_elements, but there are none")
    end

    # 3. The nodes of the solid elements
    nodes_of_elements = Set(n for e in solid_elements for n in getcells(grid, e).nodes)
    filter!(in(nodes_of_elements), checked_nodes)

    # 4. The solid elements without any solid node
    is_solid_node = Set(checked_nodes)
    n_without = count(e -> !any(in(is_solid_node), getcells(grid, e).nodes), solid_elements)
    if n_without > 0
        print_info(
            "$n_without of $(length(solid_elements)) solid elements have no node in " *
            "solid_nodes. A shape optimization of the result files needs these nodes.",
        )
    end
    return checked_nodes
end

"""
    solve_equilibrium!(u, K, f, dh, cellvalues, material_model, physical_densities, cache,
                       ke_buffer, fe_buffer, f_loads, boundary_conditions, acceleration_data;
                       linear_solver=LinearSolver(:cholesky))

Finite element analysis of one design: assemble K for the physical densities, set f to
the body force (if `acceleration_data` is given) plus the load vector `f_loads`, apply
the boundary conditions and solve K u = f by `linear_solver`. `u`, `K` and `f` are overwritten.
A solution with a large residual gives a warning, see `check_residual!`.

# Returns
- Energy 0.5 * uᵀ K u
"""
function solve_equilibrium!(
    u,
    K,
    f,
    dh,
    cellvalues,
    material_model,
    physical_densities,
    cache,
    ke_buffer,
    fe_buffer,
    f_loads,
    boundary_conditions,
    acceleration_data;
    linear_solver = LinearSolver(:cholesky),
)
    # Reset matrices (NO reallocation - just zero out values)
    fill!(K.nzval, 0.0)
    fill!(f, 0.0)

    # Assemble system with in-place operations
    assemble_stiffness_matrix_simp!(
        K,
        f,
        dh,
        cellvalues,
        material_model,
        physical_densities,
        cache,
        ke_buffer,
        fe_buffer,
    )

    # Apply acceleration if provided
    if acceleration_data !== nothing
        acceleration_vector, base_density = acceleration_data
        variable_densities = physical_densities .* base_density
        apply_variable_density_volume_force!(
            f,
            dh,
            cellvalues,
            acceleration_vector,
            variable_densities,
        )
    end

    # Apply loads and boundary conditions
    f .+= f_loads
    for bc in boundary_conditions
        apply!(K, f, bc)
    end

    # Solve K u = f and check the residual
    solve_linear_system!(u, K, f, linear_solver)
    K_u = K * u
    check_residual!(linear_solver, K_u, f)

    return 0.5 * dot(u, K_u)
end

"""
    export_intermediate_result(filename, grid, dh, cellvalues, material_model,
                               physical_densities, u, energy, volume, iteration,
                               energy_history, volume_history, problem)

Export the current state of the optimization (tolerance checkpoint or periodic export)
to the two VTU files of `export_results_vtu`.
"""
function export_intermediate_result(
    filename,
    grid,
    dh,
    cellvalues,
    material_model,
    physical_densities,
    u,
    energy,
    volume,
    iteration,
    energy_history,
    volume_history,
    problem,
)
    stress_field, _, _ =
        calculate_stresses_simp(u, dh, cellvalues, material_model, physical_densities)
    intermediate_result = OptimizationResult(
        copy(physical_densities),
        copy(u),
        stress_field,
        energy,
        volume,
        iteration,
        false,
        copy(energy_history),
        copy(volume_history),
        problem,
    )
    results_data = create_results_data(grid, dh, cellvalues, intermediate_result)
    export_results_vtu(results_data, filename)
end

end # module
