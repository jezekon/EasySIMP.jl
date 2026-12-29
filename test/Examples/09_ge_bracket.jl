# =============================================================================
# GE JET ENGINE BRACKET WITH SOLID RINGS - SIMP Topology Optimization
# =============================================================================
#
# Description:
#   Bracket of a jet engine from the GrabCAD challenge of General Electric
#   (2013), in the form of the dolfiny demo topopt_3d_ge_bracket.py. Four bolts
#   hold the bracket and a pin loads its two lugs. The elements around the bolts
#   are solid, so they keep the density 1 during the whole run.
#   The script checks the result against a reference run.
#
# Units: N, mm, MPa (energy in N·mm = mJ)
#
# Geometry:
#   - Imported mesh: ge_bracket.vtu (83,887 tetrahedra, 18,300 nodes)
#   - Origin and license of the mesh: data/README.md. The MIT license of this
#     package does not cover the mesh.
#
# Boundary Conditions:
#   - Fixed support: the four bolt holes and the flat rings around them, on the
#     bottom and on the top
#   - Load: 1 N at 42° from the vertical, uniform traction on the bores of the pin
#     in the two lugs
#
# Solid region:
#   - Elements with the center up to 9 mm from the axis of a bolt
#
# Optimization Goal:
#   - Minimize energy
#   - Target volume fraction: 30%, the solid elements count in it
#   - Material: E = 1 MPa, ν = 0.3
#
# Reference run (Julia 1.10.10, 1 thread, 1 BLAS thread):
#   13 iterations, energy U = 0.1584587612104441 N·mm
#
# =============================================================================

using EasySIMP
using Ferrite
using LinearAlgebra
using Test

# One BLAS thread as in the reference run: the summation order of the solver,
# and with it the last bits of every iteration, depends on the number of threads
LinearAlgebra.BLAS.set_num_threads(1)

# -----------------------------------------------------------------------------
# 1. MESH IMPORT
# -----------------------------------------------------------------------------
println("Importing bracket mesh...")
mesh_path = joinpath(@__DIR__, "..", "..", "data", "ge_bracket.vtu")

if !isfile(mesh_path)
    error(
        "Mesh file not found: $mesh_path\n" *
        "Please ensure the mesh file exists before running this example.",
    )
end

grid = import_mesh(mesh_path)
println("  ✓ Imported: $(getncells(grid)) elements, $(getnnodes(grid)) nodes")

# -----------------------------------------------------------------------------
# 2. FEM SETUP
# -----------------------------------------------------------------------------
println("\nSetting up FEM problem...")
dh, cellvalues = setup_problem(grid)
println("  ✓ DOFs: $(ndofs(dh))")

# -----------------------------------------------------------------------------
# 3. REGIONS OF THE BRACKET
# -----------------------------------------------------------------------------
# Bolts: center (x, y) and radius of each hole [mm]
bolts = [
    (-148.0566, -33.6105, 5.3340),
    (-148.0566, 18.4606, 5.1562),
    (0.0, -38.1064, 5.1562),
    (0.0, -0.0056, 5.1562),
]
ring_radius = 8.001           # Outer radius of the fixed rings [mm]
solid_radius = 9.0            # Radius of the solid region around a bolt [mm]
base_top = 7.95               # The base of the bracket ends below this height [mm]

# The bottom and the top of the base are two parallel planes with a small slope:
# z = base_slope * y + offset
base_slope = 1.423871983344e-3
base_offsets = (0.0, 7.848607956158)

# Pin: axis (y, z), radius, and the range of x of the two lugs [mm]
pin_y, pin_z, pin_radius = -56.8498, 44.6437, 9.5568
lugs = ((-62.916, -56.566), (-91.491, -85.141))

cylinder_tol = 0.1            # Tolerance of the cylinders [mm]
plane_tol = 1e-4              # Tolerance of the planes [mm]

"""
    on_support(x) -> Bool

True on the wall of a bolt hole and on the flat rings around the bolts.
"""
function on_support(x)
    # Wall of a hole: the distance from the axis of the bolt equals the radius
    on_hole = x[3] <= base_top && any(bolts) do (bolt_x, bolt_y, radius)
        abs(hypot(x[1] - bolt_x, x[2] - bolt_y) - radius) < cylinder_tol
    end

    # Flat ring: near a bolt, on the bottom or on the top plane of the base
    near_bolt = any(bolts) do (bolt_x, bolt_y, _)
        hypot(x[1] - bolt_x, x[2] - bolt_y) <= ring_radius + cylinder_tol
    end
    on_plane = any(base_offsets) do offset
        abs(x[3] - base_slope * x[2] - offset) / hypot(1, base_slope) < plane_tol
    end

    return on_hole || (near_bolt && on_plane)
end

"""
    on_pin(x) -> Bool

True on the bores of the pin in the two lugs.
"""
function on_pin(x)
    on_bore = abs(hypot(x[2] - pin_y, x[3] - pin_z) - pin_radius) < cylinder_tol
    return on_bore && any(low - 1e-3 <= x[1] <= high + 1e-3 for (low, high) in lugs)
end

"""
    in_solid_region(x) -> Bool

True in the base of the bracket up to `solid_radius` from the axis of a bolt.
"""
function in_solid_region(x)
    return x[3] <= base_top && any(bolts) do (bolt_x, bolt_y, _)
        hypot(x[1] - bolt_x, x[2] - bolt_y) <= solid_radius
    end
end

# -----------------------------------------------------------------------------
# 4. SUPPORT, LOAD AND SOLID ELEMENTS
# -----------------------------------------------------------------------------
println("\nApplying support and load...")
support_nodes = select_nodes(grid, on_support)
ch_fixed = create_constraint_handler(dh, support_nodes)
println("  ✓ Fixed support: $(length(support_nodes)) nodes (all DOFs)")

pin_nodes = select_nodes(grid, on_pin)
pin_load = SurfaceTractionLoad(dh, grid, pin_nodes, [0.0, -sind(42), cosd(42)])  # [N]
println("  ✓ Pin force: 1 N ($(length(pin_load.boundary_facets)) facets)")

solid_elements = select_elements(grid, in_solid_region)
solid_nodes = select_nodes(grid, in_solid_region)      # Only for the result files
println("  ✓ Solid region: $(length(solid_elements)) elements")

# -----------------------------------------------------------------------------
# 5. OPTIMIZATION PARAMETERS
# -----------------------------------------------------------------------------
results_dir = "./results/09_ge_bracket"
mkpath(results_dir)

opt_params = OptimizationParameters(
    E0 = 1.0,
    Emin = 1e-9,
    ν = 0.3,
    p = 3.0,
    volume_fraction = 0.3,
    max_iterations = 3000,         # Stop by the tolerance only
    tolerance = 0.04,
    filter_radius = 2.0,           # × mean element size
    move_limit = 0.2,
    damping = 0.5,
    export_interval = 0,           # No intermediate export
    export_path = results_dir,
)

# -----------------------------------------------------------------------------
# 6. RUN OPTIMIZATION
# -----------------------------------------------------------------------------
println("\n" * "="^80)
println("STARTING GE BRACKET OPTIMIZATION")
println("="^80)

results = simp_optimize(
    grid,
    dh,
    cellvalues,
    [pin_load],
    [ch_fixed],
    opt_params;
    solid_elements = solid_elements,
    solid_nodes = solid_nodes,
)

# -----------------------------------------------------------------------------
# 7. EXPORT FINAL RESULTS
# -----------------------------------------------------------------------------
println("\nExporting final results...")
results_data = create_results_data(grid, dh, cellvalues, results)
export_results_vtu(results_data, joinpath(results_dir, "final"))

println("\n" * "="^80)
println("OPTIMIZATION COMPLETED")
println("="^80)
println("Final energy: $(results.energy) N·mm")
println("Final volume fraction: $(results.volume / calculate_volume(grid))")
println("Iterations: $(results.iterations)")
println("Converged: $(results.converged)")

println("\nResults saved to: $results_dir")
println("  final.vtu           density and solution, solid elements in solid_element")
println("  final_boundary.vtu  faces of the support (fixed) and of the load (force)")
println("="^80)

# -----------------------------------------------------------------------------
# 8. COMPARISON WITH THE REFERENCE RUN
# -----------------------------------------------------------------------------
@testset "GE bracket vs. reference run" begin
    @test results.converged
    @test results.iterations == 13
    @test isapprox(results.energy, 0.1584587612104441; rtol = 1e-6)
    # The solid elements keep the density 1 exactly, no update changes them
    @test length(solid_elements) == 2649
    @test all(==(1.0), results.densities[solid_elements])
end
