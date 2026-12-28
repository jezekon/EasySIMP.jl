module PostProcessing

using Ferrite
using WriteVTK
using ..FiniteElementAnalysis
using ..FiniteElementAnalysis: create_facet_values, find_boundary_facets
using ..Utils

export export_results_vtu, ResultsData, create_results_data, export_boundary_conditions
export ProblemData

include("ExportBoundaryConditions.jl")
include("ExportProblem.jl")

"""
    ResultsData

Container for optimization results to be exported.
"""
struct ResultsData
    grid::Grid
    dh::DofHandler
    cellvalues
    densities::Vector{Float64}
    displacements::Vector{Float64}
    von_mises_stress::Vector{Float64}
    stress_tensors::Dict
    energy::Float64
    volume_fraction::Float64
    iterations::Int
    converged::Bool
    energy_history::Vector{Float64}
    volume_history::Vector{Float64}
    problem::Union{ProblemData,Nothing}     # the inputs of the run, or nothing when they are not known
end

# Results without the inputs of the run
ResultsData(
    grid, dh, cellvalues, densities, displacements, von_mises_stress, stress_tensors, energy,
    volume_fraction, iterations, converged, energy_history, volume_history,
) = ResultsData(
    grid, dh, cellvalues, densities, displacements, von_mises_stress, stress_tensors, energy,
    volume_fraction, iterations, converged, energy_history, volume_history, nothing,
)

"""
    create_results_data(grid, dh, cellvalues, opt_result)

Create ResultsData from optimization results. The `cellvalues` are stored for
post-processing computations such as element strain energy.
"""
function create_results_data(grid::Grid, dh::DofHandler, cellvalues, opt_result)
    von_mises = calculate_von_mises_stresses(opt_result.stresses)

    return ResultsData(
        grid,
        dh,
        cellvalues,
        opt_result.densities,
        opt_result.displacements,
        von_mises,
        opt_result.stresses,
        opt_result.energy,
        opt_result.volume / calculate_volume(grid),
        opt_result.iterations,
        opt_result.converged,
        opt_result.energy_history,
        opt_result.volume_history,
        opt_result.problem,
    )
end

"""
    export_results_vtu(results_data, filename_base)

Export optimization results to VTU files for ParaView visualization.
1. `<filename_base>.vtu` holds the mesh, the densities and the solution. It also holds the
   material, the filter radius, the body force and the solid region (`export_main_results`).
2. `<filename_base>_boundary.vtu` holds the supports and the loads (`export_problem_boundary`).

Results without the inputs of the run (`problem` is `nothing`) give only the first file, without
the data of the problem.

# Arguments
- `results_data`: ResultsData, see `create_results_data`
- `filename_base`: Name of the files, with or without the ending `.vtu`

# Returns
- nothing
"""
function export_results_vtu(results_data::ResultsData, filename_base::String)
    print_info("Exporting results to VTU format...")
    filename_base = String(chopsuffix(filename_base, ".vtu"))

    # 1. The densities and the solution
    export_main_results(results_data, filename_base)

    # 2. The supports and the loads
    (; problem, grid, dh) = results_data
    problem === nothing ||
        export_problem_boundary(problem, grid, dh, "$(filename_base)_boundary")
    print_success("VTU export completed: $(filename_base).vtu")
    return nothing
end

"""
    mesh_points(grid) -> Matrix{Float64}

Coordinates of the nodes for a VTU file, one column with three values for each node.

# Arguments
- `grid`: Computational mesh

# Returns
- `Matrix{Float64}`: 3 × number of nodes
"""
function mesh_points(grid::Grid)
    # A mesh in the plane gets zeros in the other directions
    points = zeros(3, getnnodes(grid))
    for (i, node) in enumerate(getnodes(grid))
        coord = node.x
        points[1, i] = coord[1]
        points[2, i] = length(coord) >= 2 ? coord[2] : 0.0
        points[3, i] = length(coord) >= 3 ? coord[3] : 0.0
    end
    return points
end

"""
    export_main_results(results_data, filename)

Export main optimization results to VTU file.
"""
function export_main_results(results_data::ResultsData, filename::String)
    grid = results_data.grid
    problem = results_data.problem

    points = mesh_points(grid)
    cells = create_vtk_cells(grid)

    # Each field says whether it belongs to the elements or to the nodes. Otherwise WriteVTK guesses
    # it from the length, and takes the nodes when the number of elements is a multiple of theirs.
    vtk_grid(filename, points, cells) do vtk
        vtk["density", VTKCellData()] = results_data.densities
        vtk["von_mises_stress", VTKCellData()] = results_data.von_mises_stress

        element_energy = calculate_element_energy(results_data)
        vtk["element_energy", VTKCellData()] = element_energy

        nodal_displacements = extract_nodal_displacements(results_data)
        vtk["displacement", VTKPointData()] = nodal_displacements

        displacement_magnitude =
            [norm(nodal_displacements[:, i]) for i = 1:size(nodal_displacements, 2)]
        vtk["displacement_magnitude", VTKPointData()] = displacement_magnitude

        vtk["energy", VTKFieldData()] = results_data.energy
        vtk["volume_fraction", VTKFieldData()] = results_data.volume_fraction
        vtk["iterations", VTKFieldData()] = results_data.iterations
        vtk["converged", VTKFieldData()] = results_data.converged ? 1 : 0

        # The inputs of the run. The solid elements and nodes have the value 1, the others 0.
        if problem !== nothing
            solid_element, solid_node = zeros(Int, getncells(grid)), zeros(Int, getnnodes(grid))
            solid_element[problem.solid_elements] .= 1
            solid_node[problem.solid_nodes] .= 1
            vtk["solid_element", VTKCellData()] = solid_element
            vtk["solid_node", VTKPointData()] = solid_node
            vtk["youngs_modulus", VTKFieldData()] = problem.youngs_modulus
            vtk["poissons_ratio", VTKFieldData()] = problem.poissons_ratio
            vtk["filter_radius", VTKFieldData()] = problem.filter_radius
            vtk["body_force", VTKFieldData()] = problem.body_force
        end
    end
end

"""
    create_vtk_cells(grid)

Convert Ferrite grid cells to VTK format.
"""
function create_vtk_cells(grid::Grid)
    cells = WriteVTK.MeshCell[]

    for cell in getcells(grid)
        if cell isa Ferrite.Tetrahedron
            push!(cells, WriteVTK.MeshCell(WriteVTK.VTKCellTypes.VTK_TETRA, cell.nodes))
        elseif cell isa Ferrite.Hexahedron
            push!(
                cells,
                WriteVTK.MeshCell(WriteVTK.VTKCellTypes.VTK_HEXAHEDRON, cell.nodes),
            )
        elseif cell isa Ferrite.Triangle
            push!(cells, WriteVTK.MeshCell(WriteVTK.VTKCellTypes.VTK_TRIANGLE, cell.nodes))
        elseif cell isa Ferrite.Quadrilateral
            push!(cells, WriteVTK.MeshCell(WriteVTK.VTKCellTypes.VTK_QUAD, cell.nodes))
        end
    end

    return cells
end

"""
    extract_nodal_displacements(results_data)

Extract nodal displacements for VTU export.
"""
function extract_nodal_displacements(results_data::ResultsData)
    u = results_data.displacements
    n_nodes = getnnodes(results_data.grid)
    nodal_displacements = zeros(3, n_nodes)

    # Ferrite numbers dofs cell by cell, not by node id, so map through the dof handler
    for (node, dofs) in get_node_dofs(results_data.dh)
        for dim = 1:3
            nodal_displacements[dim, node] = u[dofs[dim]]
        end
    end

    return nodal_displacements
end

"""
    calculate_element_energy(results_data)

Calculate energy contribution from each element.
"""
function calculate_element_energy(results_data::ResultsData)
    dh = results_data.dh
    u = results_data.displacements
    cellvalues = results_data.cellvalues
    n_cells = getncells(results_data.grid)
    element_energy = zeros(n_cells)

    for cell in CellIterator(dh)
        cell_id = cellid(cell)
        cell_dofs = celldofs(cell)
        u_cell = u[cell_dofs]
        reinit!(cellvalues, cell)

        W = 0.0
        for q_point in 1:getnquadpoints(cellvalues)
            dΩ = getdetJdV(cellvalues, q_point)
            grad_u = function_gradient(cellvalues, q_point, u_cell)
            ε = symmetric(grad_u)
            σ = results_data.stress_tensors[cell_id][q_point]
            W += (σ ⊡ ε) * dΩ
        end
        element_energy[cell_id] = 0.5 * W
    end

    return element_energy
end

"""
    calculate_von_mises_stresses(stress_tensors)

Calculate von Mises stress from stress tensor dictionary.
"""
function calculate_von_mises_stresses(stress_tensors::Dict)
    n_elements = length(stress_tensors)
    von_mises = zeros(n_elements)

    for (cell_id, stress_data) in stress_tensors
        if !isempty(stress_data)
            if stress_data isa Vector
                σ = sum(stress_data) / length(stress_data)  # cell average over Gauss points
            else
                σ = stress_data
            end

            von_mises[cell_id] = calculate_von_mises_stress(σ)
        end
    end

    return von_mises
end

end # module
