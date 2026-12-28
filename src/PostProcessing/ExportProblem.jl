# src/PostProcessing/ExportProblem.jl
#
# The problem of a run in the result files, so that another program can continue with the
# design, for example the shape optimization of TopOptShape.jl. The file with the densities gets
# the material, the filter radius, the body force and the solid region. A second file holds the
# supports and the loads.
#
# The second file has the faces of the mesh with a support or a load. A support or a load in a
# single node is a point. Each face and each point has two fields:
# - `fixed`: 1 for each component of the displacement that is fixed, otherwise 0,
# - `force`: the force on the face or in the node.
#
# Example: a cube is clamped at the face x = 0 and carries the force 2 in -z on the face x = 1.
# The mesh has 2 × 2 × 2 elements, so each of the two faces has 4 element faces. The file has 8
# faces. Four of them have fixed = (1, 1, 1) and force = (0, 0, 0), and the other four have
# fixed = (0, 0, 0) and force = (0, 0, -0.5).
#
# The field `force` is the resultant on the face. A traction that changes inside a face loses its
# distribution there, and a face with the resultant 0 has no load in the file.

"""
    ProblemData

The inputs of `simp_optimize` that the result files keep.
"""
struct ProblemData
    loads::Vector{AbstractLoadCondition}    # the loads
    supports::Vector{ConstraintHandler}     # the supports
    youngs_modulus::Float64                 # Young's modulus of the solid material
    poissons_ratio::Float64                 # Poisson's ratio
    filter_radius::Float64                  # the filter radius as a length
    body_force::Vector{Float64}             # the force per volume at the density 1 in x, y and z
    solid_elements::Vector{Int}             # the elements that keep the density 1
    solid_nodes::Vector{Int}                # the nodes in the region of the solid elements
end

"""
    boundary_file_name(filename) -> String

The name of the file with the supports and the loads, without the ending `.vtu`.

# Arguments
- `filename`: Name of the file with the densities, with or without the ending

# Returns
- `String`: for example "final_boundary" for "final" and for "final.vtu"
"""
boundary_file_name(filename) = chopsuffix(filename, ".vtu") * "_boundary"

"""
    support_cells(grid, support, node_to_dofs) -> (cells, fixed)

The faces and the single nodes of one support.
1. Find the fixed components of each node.
2. A boundary face gets the components that all its nodes share. A face without such a
   component is left out.
3. A node becomes a point with the components that none of its faces has.

# Arguments
- `grid`: Computational mesh
- `support`: ConstraintHandler
- `node_to_dofs`: Dofs of each node, see `get_node_dofs`

# Returns
- `cells`: Vector of the node numbers of each face or point
- `fixed`: Vector of the fixed components, three values `true` or `false` for each face or point
"""
function support_cells(grid::Grid, support::ConstraintHandler, node_to_dofs)
    # 1. The fixed components of the nodes
    prescribed_dofs = Set(support.prescribed_dofs)
    fixed_of_node = Dict{Int,Vector{Bool}}()
    for (node, dofs) in node_to_dofs
        fixed = [dof in prescribed_dofs for dof in dofs]
        any(fixed) && (fixed_of_node[node] = fixed)
    end

    # 2. The faces
    cells, fixed_components = Vector{Int}[], Vector{Bool}[]
    rest_of_node = Dict(node => copy(fixed) for (node, fixed) in fixed_of_node)
    for (cell_id, local_face_id) in find_boundary_facets(grid, Set(keys(fixed_of_node)))
        face_nodes = collect(Ferrite.facets(getcells(grid, cell_id))[local_face_id])
        fixed = reduce((a, b) -> a .& b, (fixed_of_node[node] for node in face_nodes))
        any(fixed) || continue
        push!(cells, face_nodes)
        push!(fixed_components, fixed)
        for node in face_nodes
            rest_of_node[node] .&= .!fixed
        end
    end

    # 3. The single nodes, in increasing order
    for node in sort!(collect(keys(rest_of_node)))
        any(rest_of_node[node]) || continue
        push!(cells, [node])
        push!(fixed_components, rest_of_node[node])
    end
    return cells, fixed_components
end

"""
    load_cells(load::SurfaceTractionLoad) -> (cells, forces)
    load_cells(load::AbstractLoadCondition, node_to_dofs, n_dofs) -> (cells, forces)

The faces of a traction with the force on each face, the integral of the traction over the face.
Every other load gives the nodes with a force.

# Arguments
- `load`: The load
- `node_to_dofs`: Dofs of each node, see `get_node_dofs`
- `n_dofs`: Number of dofs

# Returns
- `cells`: Vector of the node numbers of each face or point
- `forces`: Vector of the forces [Fx, Fy, Fz]
"""
load_cells(load::SurfaceTractionLoad, node_to_dofs, n_dofs) = load_cells(load)
function load_cells(load::SurfaceTractionLoad)
    # The integral with the same quadrature as in `apply_surface_traction!`
    facet_values = create_facet_values(load.grid)
    cells, forces = Vector{Int}[], Vector{Float64}[]
    for (cell_id, local_face_id) in load.boundary_facets
        coordinates = getcoordinates(load.grid, cell_id)
        reinit!(facet_values, coordinates, local_face_id)
        force = zeros(3)
        for q_point = 1:getnquadpoints(facet_values)
            x = spatial_coordinate(facet_values, q_point, coordinates)
            force .+= load.traction_function(x[1], x[2], x[3]) .* getdetJdV(facet_values, q_point)
        end
        push!(cells, collect(Ferrite.facets(getcells(load.grid, cell_id))[local_face_id]))
        push!(forces, force)
    end
    return cells, forces
end
function load_cells(load::AbstractLoadCondition, node_to_dofs, n_dofs)
    # The force vector of the load alone, and the nodes with a force in increasing order
    f = zeros(n_dofs)
    apply_load_condition!(f, load)
    nodes = sort!([node for (node, dofs) in node_to_dofs if any(!iszero, f[dofs])])
    return [[node] for node in nodes], [f[node_to_dofs[node]] for node in nodes]
end

"""
    export_problem_boundary(problem, grid, dh, filename)

Write the faces and the nodes with the supports and the loads to a VTU file.
1. Stop with a warning when a support prescribes a displacement other than 0, because the file
   cannot hold it. An older file of this name belongs to another run, so it is removed.
2. Collect the supports (`support_cells`) and the loads (`load_cells`).
3. Write them on the points of the whole mesh, so a node has the same number in both result
   files.

# Arguments
- `problem`: ProblemData
- `grid`: Computational mesh
- `dh`: DofHandler
- `filename`: Name of the file, without the ending

# Returns
- nothing
"""
function export_problem_boundary(
    problem::ProblemData,
    grid::Grid,
    dh::DofHandler,
    filename::String,
)
    # 1. The prescribed displacements
    if any(support -> any(!iszero, support.inhomogeneities), problem.supports)
        rm("$filename.vtu"; force = true)
        print_warning(
            "A support prescribes a displacement other than 0, so $filename.vtu with the " *
            "supports and the loads was not written.",
        )
        return nothing
    end

    # 2. The supports and the loads
    node_to_dofs = get_node_dofs(dh)
    cells, fixed_components, forces = Vector{Int}[], Vector{Bool}[], Vector{Float64}[]
    for support in problem.supports
        new_cells, fixed = support_cells(grid, support, node_to_dofs)
        append!(cells, new_cells)
        append!(fixed_components, fixed)
        append!(forces, [zeros(3) for _ in new_cells])
    end
    for load in problem.loads
        new_cells, new_forces = load_cells(load, node_to_dofs, ndofs(dh))
        append!(cells, new_cells)
        append!(fixed_components, [falses(3) for _ in new_cells])
        append!(forces, new_forces)
    end

    # 3. The file
    cell_types = Dict(
        1 => VTKCellTypes.VTK_VERTEX,
        3 => VTKCellTypes.VTK_TRIANGLE,
        4 => VTKCellTypes.VTK_QUAD,
    )
    vtk_cells = [WriteVTK.MeshCell(cell_types[length(nodes)], nodes) for nodes in cells]
    vtk_grid(filename, mesh_points(grid), vtk_cells) do vtk
        vtk["fixed", VTKCellData()] = Int.(reduce(hcat, fixed_components))
        vtk["force", VTKCellData()] = reduce(hcat, forces)
    end
    return nothing
end
