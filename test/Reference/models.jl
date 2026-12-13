# Models of the comparison with Gridap. gridap_values.jl solves them in Gridap and saves the
# results, reference_tests.jl solves them in EasySIMP and compares.

using EasySIMP
import Ferrite

"""
    reference_models()

Models for one finite element analysis with given densities, p = 3 and Emin = 1e-9 E0:
1. `gripper`: hexahedra of data/stul14.vtu with the supports and the loads of
   test/Examples/04_gripper_complex.jl (N, mm, MPa, t). It has a symmetry plane, two
   tractions, a body force and the linear interpolation below the density 0.1.
2. `beam`: tetrahedra in the box 2 × 1 × 1. The inner nodes are moved, so the elements have
   different shapes. One end is clamped, the other one has a traction. The body force acts
   along the beam.

# Returns
- Vector of named tuples with the fields
  - `name`: Name of the model in gridap_values.toml
  - `grid`: Mesh
  - `supports`: Pairs of a region and its fixed directions (1 = x, 2 = y, 3 = z). A region is
    a function of the coordinates, true for its nodes
  - `tractions`: Pairs of a region and the total force, uniform over the surface of the region
  - `body_force`: Force per volume of a solid element
  - `E0`, `ν`, `rho_lin`: Material, see `OptimizationParameters`
  - `densities`: Density of each element, different values from 0.05 to 0.95
"""
function reference_models()
    densities(grid) = [0.5 + 0.45 * sin(1.7 * i) for i = 1:Ferrite.getncells(grid)]

    # 1. Gripper
    grid = import_mesh(joinpath(@__DIR__, "..", "..", "data", "stul14.vtu"))
    gripper = (
        name = "gripper",
        grid = grid,
        supports = [
            (x -> abs(x[2] - 75) < 1e-6 && hypot(x[1], x[3] - 115) < 16.11 + 1e-6, [1, 2, 3]),
            (x -> abs(x[1]) < 1e-6, [1]),
        ],
        tractions = [
            (x -> abs(x[3] + 90) < 1e-6, [0.0, 0.0, -13.0]),
            (x -> abs(x[3] - 5) < 1e-6 && hypot(x[1], x[2]) < 21.5 + 1e-6, [0.0, 0.0, -0.5]),
        ],
        body_force = [0.0, 6000.0 * 1.04e-9, 0.0],
        E0 = 2.4e3,
        ν = 0.35,
        rho_lin = 0.1,
        densities = densities(grid),
    )

    # 2. Beam. The shift of the nodes is zero on the surface of the box.
    grid = Ferrite.generate_grid(
        Ferrite.Tetrahedron,
        (8, 4, 4),
        Ferrite.Vec((0.0, 0.0, 0.0)),
        Ferrite.Vec((2.0, 1.0, 1.0)),
    )
    shift(x) = 0.05 * sinpi(x[1] / 2) * sinpi(x[2]) * sinpi(x[3])
    Ferrite.transform_coordinates!(grid, x -> x + shift(x) * Ferrite.Vec((1.0, -1.0, 0.5)))
    beam = (
        name = "beam",
        grid = grid,
        supports = [(x -> abs(x[1]) < 1e-9, [1, 2, 3])],
        tractions = [(x -> abs(x[1] - 2) < 1e-9, [0.0, 0.0, -1.0])],
        body_force = [0.5, 0.0, 0.0],
        E0 = 1.0,
        ν = 0.3,
        rho_lin = 0.0,
        densities = densities(grid),
    )

    return [gripper, beam]
end
