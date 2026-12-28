module FiniteElementAnalysis

using Ferrite
using LinearAlgebra
using SparseArrays
using StaticArrays
using ..Utils

export setup_problem,
    get_node_dofs,
    apply_variable_density_volume_force!,
    calculate_unit_body_force_vectors,
    create_constraint_handler,
    apply_force!,
    create_simp_material_model,
    simp_interpolation,
    assemble_stiffness_matrix_simp!,
    assemble_element_stiffness_matrix,
    assemble_element_stiffness_matrix!,
    calculate_stresses_simp,
    calculate_von_mises_stress,
    get_boundary_facets,
    apply_surface_traction!,
    AbstractLoadCondition,
    PointLoad,
    SurfaceTractionLoad,
    apply_load_condition!,
    calculate_element_volumes,
    calculate_volume,
    create_volume_quadrature,
    initialize_element_cache

include("ElementSize.jl")
include("SelectNodesForBC.jl")
include("LoadConditions.jl")
export select_nodes,
    select_nodes_by_plane,
    select_nodes_by_circle, select_nodes_by_cylinder, select_nodes_by_arc,
    select_elements

# =============================================================================
# UNIFIED MATERIAL CALCULATIONS
# =============================================================================

"""
    compute_lame_parameters(youngs_modulus::Float64, poissons_ratio::Float64)

Compute Lamé parameters (λ, μ) from Young's modulus and Poisson's ratio.

# Arguments
- `youngs_modulus`: Young's modulus E [Pa]
- `poissons_ratio`: Poisson's ratio ν [-]

# Returns
- `Tuple{Float64, Float64}`: (λ, μ) - Lamé's first and second parameters
"""
function compute_lame_parameters(youngs_modulus::Float64, poissons_ratio::Float64)
    λ = youngs_modulus * poissons_ratio / ((1 + poissons_ratio) * (1 - 2 * poissons_ratio))
    μ = youngs_modulus / (2 * (1 + poissons_ratio))
    return λ, μ
end

"""
    constitutive_relation(ε, λ, μ)

Apply linear elastic constitutive relation (Hooke's law).
"""
function constitutive_relation(ε, λ, μ)
    return λ * tr(ε) * one(ε) + 2μ * ε
end

# =============================================================================
# MATERIAL MODEL CREATION
# =============================================================================

"""
    simp_interpolation(ρ, p, rho_lin) -> (g, dg/dρ)

Stiffness interpolation g(ρ) in E(ρ) = Emin + (E0 - Emin) g(ρ), and its derivative.
`rho_lin = 0` gives plain SIMP, g = ρ^p. With `rho_lin > 0` the curve is linear below
rho_lin, g = rho_lin^(p-1) ρ, continuous at rho_lin (Bruyneel & Duysinx 2005). A body force
∝ ρ then never meets a stiffness ∝ ρ^p → 0, which otherwise lets low-density regions sag
under their own weight and drives the OC update into oscillation.
"""
@inline function simp_interpolation(density::Float64, p::Float64, rho_lin::Float64)
    if density < rho_lin
        slope = rho_lin^(p - 1)
        return slope * density, slope
    end
    return density^p, p * density^(p - 1)
end

"""
    create_simp_material_model(E0, nu, Emin=1e-6, p=3.0; rho_lin=0.0)

Create a SIMP (Solid Isotropic Material with Penalization) material model.

# Arguments
- `E0`: Base material Young's modulus
- `nu`: Poisson's ratio
- `Emin`: Minimum Young's modulus (default: 1e-6)
- `p`: Penalization power (default: 3.0)
- `rho_lin`: Below this density the interpolation is linear (default 0: plain SIMP),
  see `simp_interpolation`

# Returns
- Function mapping density ρ to Lamé parameters (λ, μ)

# SIMP Model
E(ρ) = Emin + (E0 - Emin) * ρ^p   (ρ ≥ rho_lin)
"""
function create_simp_material_model(
    E0::Float64,
    nu::Float64,
    Emin::Float64 = 1e-6,
    p::Float64 = 3.0;
    rho_lin::Float64 = 0.0,
)
    function material_for_density(density::Float64)
        E = Emin + (E0 - Emin) * simp_interpolation(density, p, rho_lin)[1]
        return compute_lame_parameters(E, nu)
    end

    return material_for_density
end

# =============================================================================
# PROBLEM SETUP
# =============================================================================

"""
    setup_problem(grid::Grid)

Set up the finite element problem for the given grid: a vector displacement field
of linear Lagrange elements on the cell type of the grid (tetrahedra or hexahedra).
`simp_optimize` allocates its own stiffness matrix and force vector.

# Arguments
- `grid`: Computational mesh, from `generate_grid` of Ferrite or from `import_mesh`

# Returns
- `dh`: DofHandler
- `cellvalues`: CellValues for interpolation and integration
"""
function setup_problem(grid::Grid)
    dim = 3

    refshape = getrefshape(getcelltype(grid))
    println("Setting up problem with $(nameof(getcelltype(grid))) elements")
    ip = Lagrange{refshape,1}()^dim
    qr = QuadratureRule{refshape}(2)

    cellvalues = CellValues(qr, ip)

    dh = DofHandler(grid)
    add!(dh, :u, ip)
    close!(dh)

    print_success("FEM setup complete: $(ndofs(dh)) DOFs")

    return dh, cellvalues
end

# =============================================================================
# STIFFNESS MATRIX ASSEMBLY
# =============================================================================

"""
    assemble_element_stiffness_matrix!(ke, cellvalues, λ, μ)

Compute element stiffness matrix in-place (no allocation).

# Arguments
- `ke`: Pre-allocated element stiffness matrix (modified in-place)
- `cellvalues`: CellValues object (must be reinitialized)
- `λ`: Lamé's first parameter
- `μ`: Lamé's second parameter
"""
function assemble_element_stiffness_matrix!(ke::Matrix{Float64}, cellvalues, λ, μ)
    n_basefuncs = getnbasefunctions(cellvalues)
    fill!(ke, 0.0)

    for q_point = 1:getnquadpoints(cellvalues)
        dΩ = getdetJdV(cellvalues, q_point)

        for i = 1:n_basefuncs
            ∇Ni = shape_gradient(cellvalues, q_point, i)
            εi = symmetric(∇Ni)

            for j = 1:n_basefuncs
                ∇Nj = shape_gradient(cellvalues, q_point, j)
                εj = symmetric(∇Nj)
                σ = constitutive_relation(εj, λ, μ)
                ke[i, j] += (εi ⊡ σ) * dΩ
            end
        end
    end
end

"""
    assemble_element_stiffness_matrix(cellvalues, λ, μ)

Compute element stiffness matrix (allocating version).

# Arguments
- `cellvalues`: CellValues object (must be reinitialized)
- `λ`: Lamé's first parameter
- `μ`: Lamé's second parameter

# Returns
- `ke`: Element stiffness matrix
"""
function assemble_element_stiffness_matrix(cellvalues, λ, μ)
    n_basefuncs = getnbasefunctions(cellvalues)
    ke = zeros(n_basefuncs, n_basefuncs)
    assemble_element_stiffness_matrix!(ke, cellvalues, λ, μ)
    return ke
end

"""
    assemble_stiffness_matrix_simp!(K, f, dh, cellvalues, material_model, density_data)

Assemble global stiffness matrix using SIMP material model.
Simple allocating version for one-off assembly (tests, initial setup).

# Arguments
- `K`: Global stiffness matrix (modified in-place)
- `f`: Global force vector (modified in-place, set to zero)
- `dh`: DofHandler
- `cellvalues`: CellValues for interpolation and integration
- `material_model`: Function mapping density to (λ, μ)
- `density_data`: Vector of density values for each cell
"""
function assemble_stiffness_matrix_simp!(K, f, dh, cellvalues, material_model, density_data)
    n_basefuncs = getnbasefunctions(cellvalues)
    ke_buffer = zeros(n_basefuncs, n_basefuncs)
    fe_buffer = zeros(n_basefuncs)

    assemble_variable_material!(
        K,
        f,
        dh,
        cellvalues,
        material_model,
        density_data,
        ke_buffer,
        fe_buffer,
    )
end

# =============================================================================
# NODE DOF MAPPING
# =============================================================================

"""
    get_node_dofs(dh::DofHandler)

Build mapping from node IDs to their global DOF indices.

# Returns
- `Dict{Int, Vector{Int}}`: Node ID -> Vector of DOF indices
"""
function get_node_dofs(dh::DofHandler)
    node_to_dofs = Dict{Int,Vector{Int}}()

    for cell in CellIterator(dh)
        cell_nodes = cell.nodes
        cell_dofs = celldofs(cell)

        nodes_per_cell = length(cell_nodes)
        dofs_per_node = length(cell_dofs) ÷ nodes_per_cell

        for (local_node_idx, global_node_idx) in enumerate(cell_nodes)
            start_dof = (local_node_idx - 1) * dofs_per_node + 1
            end_dof = local_node_idx * dofs_per_node
            local_dofs = cell_dofs[start_dof:end_dof]

            if !haskey(node_to_dofs, global_node_idx)
                node_to_dofs[global_node_idx] = local_dofs
            end
        end
    end

    return node_to_dofs
end

# =============================================================================
# BOUNDARY CONDITIONS
# =============================================================================

"""
    create_constraint_handler(dh, nodes, fixed_dofs=[1, 2, 3])

Create zero-displacement boundary conditions on the specified nodes. With all three
directions the nodes are fixed; with fewer they slide (symmetry plane, roller support).
`simp_optimize` applies the handler to the system of every iteration.

# Arguments
- `dh`: DofHandler
- `nodes`: Set or Array of node IDs
- `fixed_dofs`: Array of direction indices to fix (1=X, 2=Y, 3=Z), default all

# Returns
- Closed `ConstraintHandler`
"""
function create_constraint_handler(dh, nodes, fixed_dofs = [1, 2, 3])
    if isempty(nodes)
        error("No nodes provided for boundary conditions.")
    end

    ch = ConstraintHandler(dh)

    for d in fixed_dofs
        dbc = Dirichlet(:u, nodes, (x, t) -> 0.0, d)
        add!(ch, dbc)
    end

    close!(ch)
    update!(ch, 0.0)

    println("Boundary conditions on $(length(nodes)) nodes, fixed DOFs: $fixed_dofs")
    return ch
end

# =============================================================================
# FORCE APPLICATION
# =============================================================================

"""
    apply_force!(f, dh, nodes, force_vector)

Apply a force distributed equally across specified nodes. A node without an element has no
dofs and carries no force, for example the center of an arc in a GMSH mesh. Such nodes are left
out with a warning, so the total force is always `force_vector`.

# Arguments
- `f`: Global force vector (modified in-place)
- `dh`: DofHandler
- `nodes`: Array or Set of node IDs, at least one must belong to an element
- `force_vector`: Force vector [Fx, Fy, Fz] in Newtons
"""
function apply_force!(f, dh, nodes, force_vector)
    if isempty(nodes)
        error("No nodes provided for force application.")
    end

    # Leave out the nodes without an element
    node_to_dofs = get_node_dofs(dh)
    loaded_nodes = [node_id for node_id in nodes if haskey(node_to_dofs, node_id)]
    if isempty(loaded_nodes)
        error("No node for force application belongs to an element.")
    end
    if length(loaded_nodes) < length(nodes)
        @warn "$(length(nodes) - length(loaded_nodes)) of $(length(nodes)) nodes for force " *
              "application belong to no element. The force is divided among the other nodes."
    end

    # Divide the force among the other nodes
    force_per_node = force_vector ./ length(loaded_nodes)

    for node_id in loaded_nodes
        dofs = node_to_dofs[node_id]

        for (i, component) in enumerate(force_per_node)
            if i <= length(dofs)
                f[dofs[i]] += component
            end
        end
    end
end

"""
    apply_surface_traction!(f, dh, grid, boundary_facets, traction_function)

Apply position-dependent surface traction using Gauss quadrature.

# Arguments
- `f`: Global force vector (modified in-place)
- `dh`: DofHandler
- `grid`: Computational mesh
- `boundary_facets`: (cell_id, local_face_id) pairs, see `get_boundary_facets`
- `traction_function`: Function (x, y, z) -> [Tx, Ty, Tz]
"""
function apply_surface_traction!(
    f,
    dh::DofHandler,
    grid::Grid,
    boundary_facets,
    traction_function::Function,
)
    facevalues = create_facet_values(grid)

    n_basefuncs = getnbasefunctions(facevalues)
    fe = zeros(n_basefuncs)

    for (cell_id, local_face_id) in boundary_facets
        coords = getcoordinates(grid, cell_id)
        reinit!(facevalues, coords, local_face_id)

        fill!(fe, 0.0)

        for q_point = 1:getnquadpoints(facevalues)
            dΓ = getdetJdV(facevalues, q_point)
            x_qp = spatial_coordinate(facevalues, q_point, coords)
            traction = traction_function(x_qp[1], x_qp[2], x_qp[3])

            for i = 1:n_basefuncs
                N = shape_value(facevalues, q_point, i)
                fe[i] += (N ⋅ traction) * dΓ
            end
        end

        cell_dofs = celldofs(dh, cell_id)
        for (i, dof) in enumerate(cell_dofs)
            f[dof] += fe[i]
        end
    end
end

"""
    calculate_surface_area(grid, boundary_facets)

Total area of the boundary facets, integrated with the facet quadrature of the traction loads.
"""
function calculate_surface_area(grid::Grid, boundary_facets)
    facevalues = create_facet_values(grid)
    area = 0.0

    for (cell_id, local_face_id) in boundary_facets
        reinit!(facevalues, getcoordinates(grid, cell_id), local_face_id)
        area += sum(getdetJdV(facevalues, q_point) for q_point = 1:getnquadpoints(facevalues))
    end

    return area
end

"""
    create_facet_values(grid)

FacetValues for the integration over facets of linear elements of the grid's cell type.
"""
function create_facet_values(grid::Grid)
    refshape = getrefshape(getcelltype(grid))
    return FacetValues(FacetQuadratureRule{refshape}(2), Lagrange{refshape,1}()^3)
end

"""
    get_boundary_facets(grid, nodes)

Identify boundary facets whose nodes all lie in the given set. A facet is on the
boundary if it belongs to one cell only; the local facet ids follow Ferrite's
numbering (`Ferrite.facets`), which `reinit!` of FacetValues expects.

# Returns
- `Vector{Tuple{Int,Int}}`: (cell_id, local_face_id) pairs, in cell order
"""
function get_boundary_facets(grid::Grid, nodes::Set{Int})
    boundary_facets = find_boundary_facets(grid, nodes)
    println("Found $(length(boundary_facets)) boundary facets")
    return boundary_facets
end

"""
    find_boundary_facets(grid, nodes)

The search of `get_boundary_facets` without its message.

# Arguments
- `grid`: Computational mesh
- `nodes`: Set of node IDs

# Returns
- `Vector{Tuple{Int,Int}}`: (cell_id, local_face_id) pairs, in cell order
"""
function find_boundary_facets(grid::Grid, nodes::Set{Int})
    candidate_facets = Tuple{Int,Int}[]
    face_cell_count = Dict{Vector{Int},Int}()  # sorted face nodes -> number of cells

    for (cell_id, cell) in enumerate(getcells(grid))
        for (local_face_id, face_nodes) in enumerate(Ferrite.facets(cell))
            if all(n -> n in nodes, face_nodes)
                key = sort!(collect(face_nodes))
                face_cell_count[key] = get(face_cell_count, key, 0) + 1
                push!(candidate_facets, (cell_id, local_face_id))
            end
        end
    end

    # A face shared by two cells lies inside the mesh
    return filter(candidate_facets) do (cell_id, local_face_id)
        face_nodes = Ferrite.facets(getcells(grid, cell_id))[local_face_id]
        return face_cell_count[sort!(collect(face_nodes))] == 1
    end
end

"""
    assemble_element_body_force!(fe, cellvalues, body_force_vector, density)

Element body-force vector fe = ∫ Nᵀ (density · b) dΩ, in-place (cellvalues must be
reinitialized).
"""
function assemble_element_body_force!(fe, cellvalues, body_force_vector, density)
    n_basefuncs = getnbasefunctions(cellvalues)
    fill!(fe, 0.0)

    for q_point = 1:getnquadpoints(cellvalues)
        dΩ = getdetJdV(cellvalues, q_point)

        for i = 1:n_basefuncs
            N_vec = shape_value(cellvalues, q_point, i)
            dofs_per_node = 3
            dof_component = mod(i - 1, dofs_per_node) + 1
            N_scalar = N_vec[dof_component]

            fe[i] += density * body_force_vector[dof_component] * N_scalar * dΩ
        end
    end
end

"""
    apply_variable_density_volume_force!(f, dh, cellvalues, body_force_vector, density_data)

Apply volume forces with variable density distribution (for SIMP).
"""
function apply_variable_density_volume_force!(f, dh, cellvalues, body_force_vector, density_data)
    n_basefuncs = getnbasefunctions(cellvalues)
    fe_body = zeros(n_basefuncs)

    for cell in CellIterator(dh)
        cell_id = cellid(cell)
        density = density_data[cell_id]

        # Skip only empty cells. An absolute threshold on the effective density
        # (rho_e * material density, e.g. 1e-9 t/mm^3) would drop every cell.
        if density <= 0.0
            continue
        end

        reinit!(cellvalues, cell)
        assemble_element_body_force!(fe_body, cellvalues, body_force_vector, density)

        for (local_dof, global_dof) in enumerate(celldofs(cell))
            f[global_dof] += fe_body[local_dof]
        end
    end
end

"""
    calculate_unit_body_force_vectors(dh, cellvalues, body_force_vector)

Element body-force vectors g_e = ∫ Nᵀ b dΩ for unit element density, so that the
design-dependent body force of a cell is ρ_e g_e. Used for the body-force term of
the compliance sensitivity.
"""
function calculate_unit_body_force_vectors(dh, cellvalues, body_force_vector)
    n_basefuncs = getnbasefunctions(cellvalues)
    unit_vectors = [zeros(n_basefuncs) for _ = 1:getncells(dh.grid)]

    for cell in CellIterator(dh)
        reinit!(cellvalues, cell)
        assemble_element_body_force!(unit_vectors[cellid(cell)], cellvalues, body_force_vector, 1.0)
    end

    return unit_vectors
end

# =============================================================================
# STRESS CALCULATION
# =============================================================================

"""
    calculate_stress_at_quadrature_points(u_cell, cellvalues, λ, μ)

Calculate stresses at quadrature points for a single element.
"""
function calculate_stress_at_quadrature_points(u_cell, cellvalues, λ, μ)
    n_qpoints = getnquadpoints(cellvalues)
    cell_stresses = Vector{SymmetricTensor{2,3,Float64}}(undef, n_qpoints)
    avg_stress = zero(SymmetricTensor{2,3,Float64})

    for q_point = 1:n_qpoints
        grad_u = function_gradient(cellvalues, q_point, u_cell)
        ε = symmetric(grad_u)
        σ = constitutive_relation(ε, λ, μ)
        cell_stresses[q_point] = σ
        avg_stress += σ
    end

    if n_qpoints > 0
        avg_stress = avg_stress / n_qpoints
    end

    return cell_stresses, avg_stress
end

"""
    calculate_von_mises_stress(σ)

Von Mises equivalent stress σ_vM = √(3/2 s ⊡ s) of the stress tensor, s = dev(σ).
"""
function calculate_von_mises_stress(σ)
    dev_stress = dev(σ)
    return sqrt(3/2 * (dev_stress ⊡ dev_stress))
end

"""
    calculate_stresses_simp(u, dh, cellvalues, material_model, density_data)

Calculate stress field using SIMP material model.

# Returns
- `stress_field`: Dict of stress tensors per cell
- `max_von_mises`: Maximum von Mises stress
- `max_vm_cell_id`: Cell ID with maximum von Mises stress
"""
function calculate_stresses_simp(u, dh, cellvalues, material_model, density_data)
    stress_field = Dict{Int,Vector{SymmetricTensor{2,3,Float64}}}()
    max_von_mises = 0.0
    max_vm_cell_id = 0

    for cell in CellIterator(dh)
        cell_id = cellid(cell)
        cell_dofs = celldofs(cell)
        u_cell = u[cell_dofs]

        density = density_data[cell_id]
        λ, μ = material_model(density)

        reinit!(cellvalues, cell)

        cell_stresses, avg_stress = calculate_stress_at_quadrature_points(u_cell, cellvalues, λ, μ)

        cell_von_mises = calculate_von_mises_stress(avg_stress)

        if cell_von_mises > max_von_mises
            max_von_mises = cell_von_mises
            max_vm_cell_id = cell_id
        end

        stress_field[cell_id] = cell_stresses
    end

    println("Maximum von Mises stress: $max_von_mises at cell $max_vm_cell_id")

    return stress_field, max_von_mises, max_vm_cell_id
end

# =============================================================================
# CACHED ASSEMBLY FUNCTIONS
# =============================================================================

"""
    initialize_element_cache(dh, cellvalues, material_model, n_cells)

Initialize element stiffness matrix cache with unit matrices.
"""
function initialize_element_cache(dh, cellvalues, material_model, n_cells)
    n_basefuncs = getnbasefunctions(cellvalues)
    unit_matrices = Vector{Matrix{Float64}}(undef, n_cells)
    λ_unit, μ_unit = material_model(1.0)

    print_info("Computing element stiffness matrix cache...")

    for cell in CellIterator(dh)
        cell_id = cellid(cell)
        reinit!(cellvalues, cell)
        ke_unit = assemble_element_stiffness_matrix(cellvalues, λ_unit, μ_unit)
        unit_matrices[cell_id] = ke_unit
    end

    # Store μ of the solid material for scaling
    cache = Dict{Symbol,Any}()
    cache[:unit_matrices] = unit_matrices
    cache[:μ_unit] = μ_unit

    print_success("Element cache initialized: $(n_cells) unit matrices")
    return cache
end

"""
    assemble_stiffness_matrix_simp!(K, f, dh, cellvalues, material_model, densities, cache, ke_buffer, fe_buffer)

Assemble global stiffness matrix with in-place operations to avoid allocations.
"""
function assemble_stiffness_matrix_simp!(
    K,
    f,
    dh,
    cellvalues,
    material_model,
    densities,
    cache,
    ke_buffer,
    fe_buffer,
)
    if cache !== nothing
        assemble_with_cache!(
            K,
            f,
            dh,
            material_model,
            densities,
            cache,
            ke_buffer,
            fe_buffer,
        )
    else
        assemble_variable_material!(
            K,
            f,
            dh,
            cellvalues,
            material_model,
            densities,
            ke_buffer,
            fe_buffer,
        )
    end
end

"""
    assemble_with_cache!(K, f, dh, material_model, densities, cache, ke_buffer, fe_buffer)

Assembly using cached unit matrices with in-place scaling.
"""
function assemble_with_cache!(
    K,
    f,
    dh,
    material_model,
    densities,
    cache,
    ke_buffer,
    fe_buffer,
)
    unit_matrices = cache[:unit_matrices]
    μ_unit = cache[:μ_unit]

    fill!(fe_buffer, 0.0)
    assembler = start_assemble(K, f)

    for cell in CellIterator(dh)
        cell_id = cellid(cell)
        density = densities[cell_id]

        # Get current material parameters. λ and μ are proportional to Young's modulus, but
        # λ = 0 for ν = 0, so the factor comes from μ.
        _, μ_current = material_model(density)
        scaling_factor = μ_current / μ_unit

        # In-place scaling: ke_buffer = scaling_factor * unit_matrix
        unit_ke = unit_matrices[cell_id]
        @inbounds for j = 1:size(ke_buffer, 2)
            for i = 1:size(ke_buffer, 1)
                ke_buffer[i, j] = scaling_factor * unit_ke[i, j]
            end
        end

        assemble!(assembler, celldofs(cell), ke_buffer, fe_buffer)
    end
end

"""
    assemble_variable_material!(K, f, dh, cellvalues, material_model, densities, ke_buffer, fe_buffer)

Assembly for variable material properties without caching.
"""
function assemble_variable_material!(
    K,
    f,
    dh,
    cellvalues,
    material_model,
    densities,
    ke_buffer,
    fe_buffer,
)
    fill!(fe_buffer, 0.0)
    assembler = start_assemble(K, f)

    for cell in CellIterator(dh)
        reinit!(cellvalues, cell)

        cell_id = cellid(cell)
        density = densities[cell_id]
        λ, μ = material_model(density)

        # Compute element stiffness into buffer
        assemble_element_stiffness_matrix!(ke_buffer, cellvalues, λ, μ)
        assemble!(assembler, celldofs(cell), ke_buffer, fe_buffer)
    end
end

# =============================================================================
# ELEMENT VOLUMES AND VOLUME QUADRATURE
# =============================================================================

"""
    calculate_element_volumes(grid, cellvalues)

Calculate volume of each element in the grid.
"""
function calculate_element_volumes(grid::Grid, cellvalues)
    n_cells = getncells(grid)
    element_volumes = zeros(n_cells)

    for cell_idx = 1:n_cells
        coords = getcoordinates(grid, cell_idx)
        reinit!(cellvalues, coords)

        volume = 0.0
        for q_point = 1:getnquadpoints(cellvalues)
            dΩ = getdetJdV(cellvalues, q_point)
            volume += dΩ
        end
        element_volumes[cell_idx] = volume
    end

    return element_volumes
end

"""
    calculate_volume(grid, density_data=nothing)

Calculate the volume of the mesh, weighted by the density of each cell if
`density_data` is given (∑ element_volume * density).
"""
function calculate_volume(grid::Grid, density_data::Union{Vector{Float64},Nothing} = nothing)
    element_volumes = calculate_element_volumes(grid, create_volume_quadrature(grid))

    if density_data === nothing
        return sum(element_volumes)
    end

    if length(density_data) != getncells(grid)
        error(
            "Density data length ($(length(density_data))) does not match number of cells ($(getncells(grid)))",
        )
    end

    return dot(element_volumes, density_data)
end

"""
    create_volume_quadrature(grid)

Create CellValues for volume calculation with 3rd order quadrature.
"""
function create_volume_quadrature(grid::Grid)
    refshape = getrefshape(getcelltype(grid))
    return CellValues(QuadratureRule{refshape}(3), Lagrange{refshape,1}())
end

end # module
