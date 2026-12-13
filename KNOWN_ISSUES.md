# Known issues

## Density filter with the radius 0

With `filter_type = :density` and `filter_radius = 0`, `simp_optimize` gives NaN from the second iteration on.
With this radius, the sum of the filter weights is zero in every element. The function
`apply_density_filter_chain_rule_cached!` (`src/Optimization/DensityFilter.jl`) then leaves all sensitivities at
zero, and the update of the densities divides zero by zero. The run gives the warning "All sensitivities are zero."

For a run without a filter, use `filter_type = :sensitivity` and `filter_radius = 0`.

## Default tolerance of the node selection

The functions `select_nodes_by_plane`, `select_nodes_by_cylinder` and `select_nodes_by_arc`
(`src/FiniteElementAnalysis/SelectNodesForBC.jl`) select the nodes whose distance from the surface is below a
tolerance. Its default value is 1e-4 in the units of the mesh, so it does not depend on the size of the elements.
The function `select_nodes_by_circle` has the default value 1e-6.

In a mesh in meters, 1e-4 is 0.1 mm. With elements of 0.05 mm, `select_nodes_by_plane` therefore selects nodes from
three layers instead of one, and there is no warning. Give a tolerance much smaller than the elements as the last
argument of the call.
