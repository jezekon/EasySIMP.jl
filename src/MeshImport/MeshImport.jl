module MeshImport

using Ferrite
using FerriteGmsh  # Required for parsing GMSH (.msh) files
using ReadVTK      # Required for parsing VTK XML formats (.vtu files)
export import_mesh

# Element types of a VTU file that a Ferrite grid can take, by their VTK number
const FERRITE_CELL_TYPES = Dict(
    3 => Ferrite.Line,
    5 => Ferrite.Triangle,
    9 => Ferrite.Quadrilateral,
    10 => Ferrite.Tetrahedron,
    12 => Ferrite.Hexahedron,
)

# VTK numbers of the points, the lines and the surface elements, linear and of a higher order.
# Every other number is a volume element.
const VTK_POINTS = (1, 2)
const VTK_LINES = (3, 4, 21, 35, 68)
const VTK_SURFACES = (5, 6, 7, 8, 9, 22, 23, 28, 30, 34, 36, 69, 70)

"""
    vtk_dimension(vtk_type) -> Int

Dimension of an element type of VTK: 0 for a point, 1 for a line, 2 for a surface element and
3 for a volume element.

# Arguments
- `vtk_type`: VTK number of the element type

# Returns
- The dimension
"""
function vtk_dimension(vtk_type)
    vtk_type in VTK_POINTS && return 0
    vtk_type in VTK_LINES && return 1
    vtk_type in VTK_SURFACES && return 2
    return 3
end

"""
    select_vtk_type(vtk_types) -> Int

Select the element type of a VTU file that forms the grid. A grid has one element type.
1. The elements with the highest dimension form the grid. A mesh of volume elements often comes
   with the elements of its surface. They are left out with a warning.
2. The elements of the grid must have one type, and it must be a type that Ferrite can take.
   Otherwise, a part of the mesh would be missing, so the function gives an error.

# Arguments
- `vtk_types`: VTK number of the type of each element in the file

# Returns
- VTK number of the type of the grid
"""
function select_vtk_type(vtk_types)
    # 1. Elements with the highest dimension
    dimension = maximum(vtk_dimension, vtk_types)
    grid_types = sort(unique(filter(type -> vtk_dimension(type) == dimension, vtk_types)))
    left_out = count(type -> vtk_dimension(type) < dimension, vtk_types)
    if left_out > 0
        @warn "$left_out elements of a lower dimension (for example of the surface) are left out."
    end

    # 2. One type that Ferrite can take
    if length(grid_types) > 1 || !haskey(FERRITE_CELL_TYPES, only(grid_types))
        error(
            "The mesh has elements of the VTK types $(join(grid_types, ", ")). It must have " *
            "one type only, tetrahedra (10) or hexahedra (12).",
        )
    end

    return only(grid_types)
end

"""
    check_cell_types(grid)

Check that a grid from a GMSH file has one element type, and that a volume mesh has linear
tetrahedra or hexahedra. Any other grid gives an error.

# Arguments
- `grid`: Ferrite Grid object

# Returns
- `nothing`
"""
function check_cell_types(grid)
    # Types of the elements, a volume element has the reference dimension 3
    cell_types = unique(typeof.(Ferrite.getcells(grid)))
    supported = (Ferrite.Tetrahedron, Ferrite.Hexahedron)
    is_volume_mesh = any(type -> Ferrite.getrefdim(type) == 3, cell_types)
    if length(cell_types) > 1 || (is_volume_mesh && !(only(cell_types) in supported))
        error(
            "The mesh has elements of the types $(join(nameof.(cell_types), ", ")). It must " *
            "have one type only, Tetrahedron or Hexahedron.",
        )
    end
    return nothing
end

"""
    import_mesh(mesh_file::String)

Imports a mesh file and returns the Ferrite Grid object.
Currently supports GMSH (.msh) and VTK XML UnstructuredGrid (.vtu) files.

The mesh must have one type of volume elements, linear tetrahedra or hexahedra. Two types or
another type give an error. Surface elements next to the volume elements are left out.

If a VTU file has the cell data `CellEntityIds`, `element_ids`, `gmsh:physical` or `ElementId`,
the elements with the value 1 form the cell set `cellset_1` of the grid, and so on.

Parameters:
- `mesh_file`: Path to the mesh file (.msh or .vtu)

Returns:
- A Ferrite Grid object
"""
function import_mesh(mesh_file::String)
    # Check file extension
    ext = lowercase(splitext(mesh_file)[2])

    if ext == ".msh"
        println("Importing GMSH mesh from $mesh_file...")

        # Import the GMSH .msh file using FerriteGmsh
        grid = FerriteGmsh.togrid(mesh_file)
        check_cell_types(grid)

    elseif ext == ".vtu"
        println("Importing VTU mesh from $mesh_file...")

        # Read the VTU file using ReadVTK
        vtk_file = ReadVTK.VTKFile(mesh_file)

        # Extract coordinates from points
        points = ReadVTK.get_points(vtk_file)

        # Extract cells
        vtk_cells = ReadVTK.get_cells(vtk_file)

        # Create Ferrite nodes from points (transpose to iterate over columns). The file can
        # have the coordinates in Float32, the package computes in Float64.
        nodes = [Ferrite.Node(Vec{3}(Float64.(points[:, i]))) for i = 1:size(points, 2)]

        # Process connectivity, offsets, and types from vtk_cells
        connectivity = vtk_cells.connectivity
        offsets = vtk_cells.offsets
        types = vtk_cells.types

        # Create start offsets for cell connectivity indexing
        start_indices = vcat(1, offsets[1:(end-1)] .+ 1)

        if isempty(types)
            error("No cells found in the mesh")
        end

        # Take the elements of one type, in the order of the file
        vtk_type = select_vtk_type(types)
        cell_type = FERRITE_CELL_TYPES[vtk_type]
        file_numbers = findall(==(vtk_type), types)
        cells = [cell_type(Tuple(connectivity[start_indices[i]:offsets[i]])) for i in file_numbers]
        grid = Ferrite.Grid(cells, nodes)
        println("  Created grid with $(length(cells)) $(nameof(cell_type)) cells")

        # Try to import cell data if present. Files without a CellData section
        # (e.g. stul14.vtu) have no cell sets; reading the section would fail.
        if !isempty(ReadVTK.piece(vtk_file)["CellData"])
            try
                cell_data = ReadVTK.get_cell_data(vtk_file)

                # Look for potential cell sets in cell data
                # Common names for cell entity IDs in different formats
                potential_cellset_names =
                    ["CellEntityIds", "element_ids", "gmsh:physical", "ElementId"]

                for name in potential_cellset_names
                    if name in ReadVTK.keys(cell_data)
                        # The data of the elements that are in the grid. The position in
                        # this array is the number of the element in the grid.
                        entity_ids_array = ReadVTK.get_data(cell_data[name])[file_numbers]
                        unique_ids = unique(entity_ids_array)

                        for id in unique_ids
                            cells_in_set = findall(entity_ids_array .== id)
                            if !isempty(cells_in_set)
                                Ferrite.addcellset!(grid, "cellset_$id", Set(cells_in_set))
                                println(
                                    "  Added cellset_$id with $(length(cells_in_set)) cells",
                                )
                            end
                        end

                        # Break after finding and processing the first valid cell set data
                        break
                    end
                end
            catch e
                @warn "Could not import cell data: $e"
            end
        end

    else
        error("Unsupported mesh format: $ext. Only .msh and .vtu formats are supported.")
    end

    println(
        "Mesh imported successfully: $(Ferrite.getnnodes(grid)) nodes, $(Ferrite.getncells(grid)) elements",
    )

    return grid
end

end # module
