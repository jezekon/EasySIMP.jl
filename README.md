# EasySIMP.jl

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Julia 1.10+](https://img.shields.io/badge/julia-1.10%2B-9558B2.svg)](https://julialang.org)

**Simple topology optimization with the SIMP method in Julia.** Give EasySIMP a mesh, the supports and the loads. It finds the stiffest structure for the given volume of material.

<p align="center">
  <img src="doc/04_gripper_complex-transparent.png" width="70%" alt="Optimized gripper" />
</p>
<p align="center"><sub>Gripper under acceleration (<code>04_gripper_complex.jl</code>)</sub></p>

## Features

- **Meshes**: hexahedra and tetrahedra, generated with Ferrite or imported from GMSH (`.msh`) and VTU files
- **Loads**: point loads, surface traction, and body forces from acceleration
- **Supports**: clamped or sliding
- **Filters**: sensitivity filter or density filter
- **Solvers**: sparse Cholesky factorization with the order of the unknowns from AMD or from METIS
- **Solid regions**: elements that keep the density 1, for example around a bolt
- **ParaView output**: density, displacement, and stress in VTU files, also during the run

## Installation

```julia
pkg> add https://github.com/jezekon/EasySIMP.jl
```

## Quick start

```julia
using EasySIMP, Ferrite

# Cantilever beam 60 × 20 × 4, clamped at x = 0 and loaded at the free end
grid = generate_grid(Hexahedron, (60, 20, 4), Vec((0.0, 0.0, 0.0)), Vec((60.0, 20.0, 4.0)))
dh, cellvalues = setup_problem(grid)

clamped = select_nodes_by_plane(grid, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 1e-3)  # point, normal, tolerance
loaded = select_nodes_by_circle(grid, [60.0, 0.0, 2.0], [1.0, 0.0, 0.0], 1.0)  # center, normal, radius
support = create_constraint_handler(dh, clamped)
load = PointLoad(dh, collect(loaded), [0.0, -1.0, 0.0])

params = OptimizationParameters(E0 = 200.0, volume_fraction = 0.4, filter_radius = 2.5)
results = simp_optimize(grid, dh, cellvalues, [load], [support], params)

export_results_vtu(create_results_data(grid, dh, cellvalues, results), "cantilever_beam")
```

Open `cantilever_beam.vtu` in ParaView and apply the Threshold filter on the `density` field. The arguments and the options are described in the docstrings: `?simp_optimize` and `?OptimizationParameters`.

## Examples

Complete scripts are in [`test/Examples/`](test/Examples/). Run them from the package folder:

```bash
julia --project=. test/Examples/01_basic_cantilever.jl
```

| Script | Problem |
|--------|---------|
| `01_basic_cantilever.jl` | Cantilever beam with a load at the free end |
| `02_sliding_support.jl` | Cantilever beam with a sliding support |
| `03_with_acceleration.jl` | Cantilever beam under body forces from acceleration |
| `04_gripper_complex.jl` | Gripper from an imported mesh: several loads, a symmetry plane, and acceleration |
| `05_3D_2x1x1_4Legs.jl` | Beam clamped at four corners |
| `06_3D_2x1x1_MBB.jl` | MBB beam with a symmetry plane |
| `09_ge_bracket.jl` | Bracket of a jet engine from an imported mesh, with solid elements around the bolts. The MIT license does not cover this mesh, see [`data/README.md`](data/README.md). |

## Result files

`export_results_vtu(results_data, "final")` writes two files:

- `final.vtu`: the mesh, the densities and the solution. It also has Young's modulus, Poisson's ratio, the filter radius, the body force and the solid region.
- `final_boundary.vtu`: the faces with a support or a load. The field `fixed` has the fixed components of the displacement, and `force` has the force on the face. A support or a load in a single node is a point. The file is not written when a support prescribes a displacement other than 0.

A shape optimization can start from these two files, without another definition of the problem. It needs each load on faces (`SurfaceTractionLoad`, not `PointLoad`) and the nodes of a solid region (`solid_nodes`, see below). The file has only the resultant on each face, so a traction that changes inside a face becomes uniform there.

## Solid elements

```julia
in_bolt(x) = hypot(x[1], x[2]) <= 9.0       # a cylinder
results = simp_optimize(grid, dh, cellvalues, [load], [support], params;
    solid_elements = select_elements(grid, in_bolt),        # elements with the center in the cylinder
    solid_nodes = select_nodes(grid, in_bolt))              # only for the result files
```

- The solid elements keep the density 1 during the whole run.
- Their volume counts in `volume_fraction`, as in top88 ([Andreassen et al. 2011](https://doi.org/10.1007/s00158-010-0594-7)) and top99neo ([Ferrari & Sigmund 2020](https://arxiv.org/abs/2005.05436)). OptiStruct, in contrast, counts only the design elements.
- The energy includes the strain energy of the solid elements.
- Both filters use the solid elements in the averages of their neighbors, so the optimization tends to add material next to them.
- `solid_nodes` does not change the optimization. A shape optimization keeps nodes and not elements, so it needs the nodes of the region in the result files.
- For a void region, remove the elements from the mesh.

<p align="center">
  <img src="doc/09_ge_bracket.png" width="80%" alt="Bracket with solid elements around the bolts" />
</p>
<p align="center"><sub>Bracket with solid elements around the bolts (<code>09_ge_bracket.jl</code>). Gray: elements with the density 0.5 or more. Orange: solid elements. Blue: supports. Red: loads.</sub></p>

## Solver

```julia
params = OptimizationParameters(solver = :cholesky_metis)
```

On a fine mesh, most of the time goes into the solution of K u = f. The keyword `solver` selects how the package solves it:

- `:cholesky` (default): sparse Cholesky factorization of CHOLMOD. The order of the unknowns comes from AMD and is found in every iteration.
- `:cholesky_metis`: the same factorization, but CHOLMOD also tries the order of METIS and takes the better one. The order is found once and kept for the whole run.

The results agree up to round-off error, because the order changes only the time and the memory. Use `:cholesky_metis` on fine 3D meshes.

| Mesh | Unknowns | `:cholesky` | `:cholesky_metis` |
|------|----------|-------------|-------------------|
| Gripper (`04_gripper_complex.jl`), 16,490 hexahedra | 61,626 | 2.9 s, 0.42 GB | 0.8 s, 0.23 GB |
| Bracket (`09_ge_bracket.jl`), 83,887 tetrahedra | 54,900 | 1.2 s, 0.25 GB | 0.6 s, 0.18 GB |
| Box of 60 × 30 × 30 hexahedra | 175,863 | 41 s, 2.8 GB | 11 s, 1.5 GB |

The table has the time of one factorization with one BLAS thread on an Apple M3 Pro, and the memory of the factor.

After each solution, the package computes the residual ‖f − K u‖ / ‖f‖. A value above 1e-6 gives a warning, because the displacements are then not accurate. The usual reason is a missing support.

## Methods

The optimization loop follows the 99 line code of [Sigmund (2001)](https://doi.org/10.1007/s001580050176) and top88 of [Andreassen et al. (2011)](https://doi.org/10.1007/s00158-010-0594-7). The other parts come from these papers:

- Density filter: [Bruns & Tortorelli (2001)](https://doi.org/10.1016/S0045-7825%2800%2900278-4), [Bourdin (2001)](https://doi.org/10.1002/nme.116)
- Lower bound of the density in the sensitivity filter: [Sigmund (2007)](https://doi.org/10.1007/s00158-006-0087-x)
- Solver: CHOLMOD of [Chen et al. (2008)](https://doi.org/10.1145/1391989.1391995), with the order of METIS of [Karypis & Kumar (1998)](https://doi.org/10.1137/S1064827595287997)
- Solid elements: [Andreassen et al. (2011)](https://doi.org/10.1007/s00158-010-0594-7), Section 5.3
- Linear stiffness at low densities for body forces (`rho_lin`): [Bruyneel & Duysinx (2005)](https://doi.org/10.1007/s00158-004-0484-y)
- Move limit of each element (`adaptive_move`), adapted like the asymptotes of MMA: [Svanberg (1987)](https://doi.org/10.1002/nme.1620240207)

The finite element analysis uses [Ferrite.jl](https://github.com/Ferrite-FEM/Ferrite.jl). The tests compare EasySIMP with top88 and with [Gridap.jl](https://github.com/gridap/Gridap.jl).
