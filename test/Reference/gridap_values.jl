# Reference for the finite element analysis: the models of models.jl solved in Gridap.
#
# The script writes the compliance, and the sensitivities and the stresses of 40 elements, to
# gridap_values.toml. reference_tests.jl compares EasySIMP with these values. EasySIMP is used
# here only to read the mesh of the gripper. The tests do not need Gridap, so the script has
# its own environment. Run it again only when models.jl changes:
#
#   julia --project=test/Reference -e 'using Pkg; Pkg.develop(path = "."); Pkg.instantiate()'
#   julia --project=test/Reference test/Reference/gridap_values.jl

using LinearAlgebra
using TOML
using Gridap
using Gridap.Geometry
using Gridap.ReferenceFEs
using Gridap.Arrays

include("models.jl")

"""
    gridap_mesh(grid)

Mesh of Ferrite as a mesh of Gridap. The nodes of a tetrahedron have the same order in both
libraries. In a hexahedron the nodes 3 and 4 change places, and so do the nodes 7 and 8.

# Arguments
- `grid`: Mesh of Ferrite with hexahedra or tetrahedra

# Returns
- `UnstructuredDiscreteModel` with the same numbers of the nodes and the elements
"""
function gridap_mesh(grid)
    is_hexahedron = Ferrite.getcelltype(grid) == Ferrite.Hexahedron
    node_order = is_hexahedron ? [1, 2, 4, 3, 5, 6, 8, 7] : [1, 2, 3, 4]
    element = LagrangianRefFE(Float64, is_hexahedron ? HEX : TET, 1)

    nodes = [Point(Tuple(node.x)) for node in grid.nodes]
    cells = Table([[cell.nodes[i] for i in node_order] for cell in grid.cells])
    cell_types = fill(Int8(1), length(grid.cells))
    return UnstructuredDiscreteModel(UnstructuredGrid(nodes, cells, [element], cell_types))
end

"""
    tag_supports!(mesh, supports)

Mark the nodes with fixed displacements. Gridap fixes the directions by tags, so all nodes with
the same fixed directions get one tag. A node of two regions has the directions of both.

# Arguments
- `mesh`: Mesh of Gridap (the tags are added to its labels)
- `supports`: Pairs of a region and its fixed directions

# Returns
- `tags`: Names of the tags
- `masks`: For each tag, three values that say which directions are fixed
"""
function tag_supports!(mesh, supports)
    # Fixed directions of each node
    nodes = get_vertex_coordinates(get_grid_topology(mesh))
    fixed_directions = map(nodes) do x
        is_fixed(d) = any(region(x) && d in directions for (region, directions) in supports)
        return (is_fixed(1), is_fixed(2), is_fixed(3))
    end

    # One new entity and one tag for each combination of directions
    labels = get_face_labeling(mesh)
    node_entities = labels.d_to_dface_to_entity[1]
    last_entity = maximum(maximum, labels.d_to_dface_to_entity)
    masks = filter(any, unique(fixed_directions))
    tags = ["support_$k" for k in eachindex(masks)]
    for (k, mask) in enumerate(masks)
        node_entities[fixed_directions .== Ref(mask)] .= last_entity + k
        add_tag!(labels, tags[k], [last_entity + k])
    end
    return tags, masks
end

"""
    solve_in_gridap(model)

Analysis of one model in Gridap, with linear elements and Gauss points of the degree 2.
1. Build the mesh, the supports and the spaces of the displacements.
2. Set Young's modulus of each element from its density, and its derivative.
3. Integrate the tractions, the body force and the stiffness, and solve.
4. Compute the compliance, its sensitivities and the von Mises stress.

# Arguments
- `model`: One of `reference_models()`

# Returns
- `compliance`: Work of the loads, fᵀu
- `sensitivities`: Derivative of the compliance by the density of each element
- `von_mises`: Von Mises stress of each element, from its average stress in the Gauss points
"""
function solve_in_gridap(model)
    # 1. Mesh, supports, spaces
    mesh = gridap_mesh(model.grid)
    tags, masks = tag_supports!(mesh, model.supports)
    V = TestFESpace(
        mesh,
        ReferenceFE(lagrangian, VectorValue{3,Float64}, 1);
        dirichlet_tags = tags,
        dirichlet_masks = masks,
    )
    U = TrialFESpace(V, fill(VectorValue(0.0, 0.0, 0.0), length(tags)))
    Ω = Triangulation(mesh)
    dΩ = Measure(Ω, 2)

    # 2. Young's modulus E(ρ) = Emin + (E0 - Emin) g(ρ) with g = ρ³, linear below rho_lin
    (; E0, ν, rho_lin) = model
    Emin, p = 1e-9 * E0, 3
    g(ρ) = ρ < rho_lin ? rho_lin^(p - 1) * ρ : ρ^p
    dg(ρ) = ρ < rho_lin ? rho_lin^(p - 1) : p * ρ^(p - 1)
    E = CellField(Emin .+ (E0 - Emin) .* g.(model.densities), Ω)
    dE = CellField((E0 - Emin) .* dg.(model.densities), Ω)
    ρ = CellField(model.densities, Ω)

    # Stress for Young's modulus 1
    λ, μ = ν / ((1 + ν) * (1 - 2ν)), 1 / (2 * (1 + ν))
    σ(ε) = λ * tr(ε) * one(ε) + 2μ * ε

    # 3. Tractions on the boundary faces with all nodes in the region
    topology = get_grid_topology(mesh)
    nodes = get_vertex_coordinates(topology)
    face_nodes = get_faces(topology, 2, 0)
    on_boundary = get_isboundary_face(topology, 2)
    tractions = map(model.tractions) do (region, force)
        in_region = [all(n -> region(nodes[n]), face_nodes[i]) for i in eachindex(on_boundary)]
        dΓ = Measure(BoundaryTriangulation(mesh, on_boundary .& in_region), 2)
        area = sum(∫(1.0)dΓ)
        return dΓ, VectorValue(Tuple(force ./ area))
    end
    body_force = VectorValue(Tuple(model.body_force))

    # Work of the loads, work of the stresses, solution
    load_work(v) = ∫(ρ * (body_force ⋅ v))dΩ + sum(∫(t ⋅ v)dΓ for (dΓ, t) in tractions)
    stress_work(u, v) = ∫(E * ((σ ∘ ε(u)) ⊙ ε(v)))dΩ
    operator = AffineFEOperator(stress_work, load_work, U, V)
    K, f = get_matrix(operator), get_vector(operator)
    u = FEFunction(U, cholesky(Symmetric(K, :L)) \ f)

    # 4. Results
    compliance = sum(load_work(u))
    sensitivities =
        get_array(∫(2.0 * (body_force ⋅ u) - dE * ((σ ∘ ε(u)) ⊙ ε(u)))dΩ)
    stresses = (E * (σ ∘ ε(u)))(get_cell_points(dΩ))
    von_mises = map(stresses) do values
        average = sum(values) / length(values)
        deviator = average - tr(average) / 3 * one(average)
        return sqrt(3 / 2 * (deviator ⊙ deviator))
    end
    return (; compliance, sensitivities = collect(sensitivities), von_mises = collect(von_mises))
end

# Solve the models and keep 40 elements, from the smallest sensitivity to the largest one
results = Dict{String,Any}()
for model in reference_models()
    solution = solve_in_gridap(model)
    by_size = sortperm(abs.(solution.sensitivities))
    elements = by_size[round.(Int, range(1, length(by_size); length = 40))]
    results[model.name] = Dict(
        "compliance" => solution.compliance,
        "elements" => elements,
        "sensitivities" => solution.sensitivities[elements],
        "von_mises" => solution.von_mises[elements],
    )
end

# Save the values. Julia prints the shortest decimal number that gives the same Float64.
open(joinpath(@__DIR__, "gridap_values.toml"), "w") do io
    println(io, "# Written by gridap_values.jl with Gridap $(pkgversion(Gridap))")
    TOML.print(io, results; sorted = true)
end
