"""
FilterCommon.jl - Shared filter infrastructure for SIMP topology optimization

Provides FilterCache, KD-tree construction, and geometry helpers used by both
sensitivity filtering and density filtering.

Filter radius = filter_radius_ratio × characteristic_element_size

Recommended filter_radius_ratio (from literature):
- Tetrahedral meshes: 1.3 - 1.5
- Hexahedral meshes: 2.3 - 2.5
"""

using Ferrite
using LinearAlgebra
using NearestNeighbors
using StaticArrays

export estimate_element_size,
    calculate_cell_centers,
    FilterCache,
    create_filter_cache

# =============================================================================
# FILTER CACHE STRUCTURE
# =============================================================================

"""
    FilterCache

Pre-computed data structure for efficient filtering.
Stores KD-tree and neighbor lists to avoid repeated O(n²) searches.

# Fields
- `neighbor_lists`: Pre-computed neighbor indices for each cell
- `cell_centers`: Center coordinates of all cells
- `filter_radius`: Actual filter radius used
- `element_volumes`: Volume of each element
"""
struct FilterCache
    neighbor_lists::Vector{Vector{Int}}
    cell_centers::Vector{Vec{3,Float64}}
    filter_radius::Float64
    element_volumes::Vector{Float64}
end

"""
    create_filter_cache(grid, filter_radius_ratio, element_volumes)

Create a FilterCache with pre-computed neighbors for all cells.
Call ONCE before the optimization loop.

# Arguments
- `grid`: Ferrite Grid object
- `filter_radius_ratio`: Filter radius as multiple of element size
- `element_volumes`: Volume of each element

# Returns
- `FilterCache` with pre-computed neighbor lists
"""
function create_filter_cache(
    grid::Grid,
    filter_radius_ratio::Float64,
    element_volumes::Vector{Float64},
)
    n_cells = getncells(grid)

    # Calculate cell centers
    cell_centers = calculate_cell_centers(grid)

    # Determine filter radius
    char_size = estimate_element_size(grid)
    filter_radius = filter_radius_ratio * char_size

    # Build KD-tree from cell centers
    centers_matrix = zeros(3, n_cells)
    for i = 1:n_cells
        centers_matrix[1, i] = cell_centers[i][1]
        centers_matrix[2, i] = cell_centers[i][2]
        centers_matrix[3, i] = cell_centers[i][3]
    end
    kdtree = KDTree(centers_matrix)

    # Pre-compute neighbor lists for all cells
    neighbor_lists = Vector{Vector{Int}}(undef, n_cells)
    for i = 1:n_cells
        point =
            SVector{3,Float64}(cell_centers[i][1], cell_centers[i][2], cell_centers[i][3])
        neighbor_lists[i] = inrange(kdtree, point, filter_radius)
    end

    avg_neighbors = sum(length.(neighbor_lists)) / n_cells
    println(
        "FilterCache created: $(n_cells) cells, r=$(round(filter_radius, digits=4)), avg_neighbors=$(round(avg_neighbors, digits=1))",
    )

    return FilterCache(neighbor_lists, cell_centers, filter_radius, element_volumes)
end

# =============================================================================
# GEOMETRY HELPERS
# =============================================================================

"""
    calculate_cell_centers(grid)

Calculate center coordinates of all cells.
"""
function calculate_cell_centers(grid::Grid)
    n_cells = getncells(grid)
    cell_centers = Vector{Vec{3,Float64}}(undef, n_cells)

    for (cell_id, cell) in enumerate(getcells(grid))
        node_coords = [grid.nodes[node_id].x for node_id in cell.nodes]
        cell_centers[cell_id] = sum(node_coords) / length(node_coords)
    end

    return cell_centers
end
