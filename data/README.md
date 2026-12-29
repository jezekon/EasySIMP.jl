# Origin of the meshes

## `ge_bracket.vtu`

This mesh is the design space of the jet engine bracket from the GrabCAD challenge of General Electric (2013). It has 18,300 nodes and 83,887 tetrahedra, with coordinates in mm. The example [`09_ge_bracket.jl`](../test/Examples/09_ge_bracket.jl) uses it.

- **Geometry**: General Electric gave the part to the participants of the [challenge](https://grabcad.com/challenges/ge-jet-engine-bracket-challenge).
- **STEP file**: [dolfiny](https://github.com/fenics-dolfiny/dolfiny) rotated the part to the coordinate axes and split it into the design volume and four rings around the bolts. The file is `demo/structural_optimisation/ge_bracket_rotated_nonds.step` in the commit `5e9fbc9354`.
- **Mesh**: made from this STEP file with Gmsh 4.15.2 (Delaunay, target edge 3 mm).
- **License**: no license of the geometry was found. The repository of dolfiny has the license LGPL-3.0, without a note on the STEP file. The MIT license of EasySIMP.jl does not cover this mesh.
