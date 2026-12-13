"""
ElementSize.jl - Characteristic size of the elements of a mesh

The size of a tetrahedron is the mean length of its edges, the size of a hexahedron the
geometric mean of three edges from one corner. The mean size of all elements sets the radius
of the filters and the limit above which the node selection warns about its tolerance.
"""

using Ferrite
using LinearAlgebra

export estimate_element_size, calculate_element_sizes

"""
    estimate_element_size(grid)

Characteristic element size: mean of the element sizes of all cells. (A sample of the
first cells would make the filter radius depend on the cell order of unstructured meshes.)
"""
function estimate_element_size(grid::Grid)
    # Summed in cell order with foldl; the pairwise `sum` would change the last bits of R
    return foldl(+, calculate_element_sizes(grid)) / getncells(grid)
end

"""
    calculate_element_sizes(grid)

Calculate characteristic size for each element.
"""
function calculate_element_sizes(grid::Grid)
    n_cells = getncells(grid)
    element_sizes = zeros(n_cells)

    for cell_idx = 1:n_cells
        coords = getcoordinates(grid, cell_idx)
        element_sizes[cell_idx] = calculate_single_element_size(coords)
    end

    return element_sizes
end

"""
    calculate_single_element_size(coords)

Calculate characteristic size of a single element.
"""
function calculate_single_element_size(coords::Vector{Vec{3,Float64}})
    n_nodes = length(coords)

    if n_nodes == 4  # Tetrahedron
        return calculate_tet_size(coords)
    elseif n_nodes == 8  # Hexahedron
        return calculate_hex_size(coords)
    else
        total_length = 0.0
        n_edges = 0
        for i = 1:n_nodes, j = (i+1):n_nodes
            total_length += norm(coords[j] - coords[i])
            n_edges += 1
        end
        return n_edges > 0 ? total_length / n_edges : 1.0
    end
end

"""
    calculate_tet_size(coords)

Tetrahedral element size as average edge length.
"""
function calculate_tet_size(coords::Vector{Vec{3,Float64}})
    edges = [(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)]
    total_length = sum(norm(coords[j] - coords[i]) for (i, j) in edges)
    return total_length / 6.0
end

"""
    calculate_hex_size(coords)

Hexahedral element size as geometric mean of three orthogonal edge lengths.
"""
function calculate_hex_size(coords::Vector{Vec{3,Float64}})
    edge1 = norm(coords[2] - coords[1])
    edge2 = norm(coords[4] - coords[1])
    edge3 = norm(coords[5] - coords[1])
    return (edge1 * edge2 * edge3)^(1/3)
end
