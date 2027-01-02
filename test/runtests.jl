using Test
using TOML
using Ferrite
using WriteVTK
import ReadVTK
using LinearAlgebra
using SparseArrays
using EasySIMP
using EasySIMP.MeshImport
using EasySIMP.FiniteElementAnalysis
using EasySIMP.Optimization
using EasySIMP.PostProcessing
using EasySIMP.Utils

# Unit tests of the finite element and sensitivity building blocks. The full
# optimizations (cantilever, gripper) are in test/Examples
# (01_basic_cantilever.jl, 04_gripper_complex.jl) and check their own results.
# The comparison with other codes (top88.m, Gridap) is in test/Reference.

# One BLAS thread. The matrices of the tests are small, so more threads do not help. Next to
# another computation they make the tests many times slower.
LinearAlgebra.BLAS.set_num_threads(1)

# Linear static solution: assemble K for the densities, add the loads, apply the
# boundary conditions, solve. Returns u and the compliance fᵀu.
function solve_static(dh, cellvalues, material_model, densities, add_loads!, ch)
    K = allocate_matrix(dh)
    f = zeros(ndofs(dh))
    assemble_stiffness_matrix_simp!(K, f, dh, cellvalues, material_model, densities)
    add_loads!(f)
    apply!(K, f, ch)
    u = cholesky(Symmetric(K)) \ f
    return u, dot(f, u)
end

# Total force of a global force vector in direction d, summed through the node → dof map
total_force(f, node_to_dofs, d) = sum(f[dofs[d]] for dofs in values(node_to_dofs))

# Optimization of a beam without its output. The beam has n[1] × n[2] × n[3] cubes with the
# edge length h and is clamped at x = 0. The nodes of the free end with y <= load_height · h
# carry the total force as a uniform traction.
function optimize_beam(n, h, load_height, force; options...)
    return redirect_stdout(devnull) do
        grid = generate_grid(Hexahedron, n, Vec((0.0, 0.0, 0.0)), Vec(Float64.(n) .* h))
        dh, cellvalues = setup_problem(grid)
        support = select_nodes(grid, x -> x[1] < 1e-3 * h)
        loaded = select_nodes(
            grid,
            x -> x[1] > (n[1] - 1e-3) * h && x[2] < (load_height + 1e-3) * h,
        )
        load = SurfaceTractionLoad(dh, grid, loaded, force)
        ch = create_constraint_handler(dh, support)
        parameters = OptimizationParameters(; options...)
        return simp_optimize(grid, dh, cellvalues, [load], [ch], parameters)
    end
end

@testset "EasySIMP.jl Tests" begin
    include("Reference/reference_tests.jl")

    # Cantilever mesh of 01_basic_cantilever.jl: 60 × 20 × 4 mm, 1 mm hexahedra
    grid = generate_grid(Hexahedron, (60, 20, 4), Vec((0.0, 0.0, 0.0)), Vec((60.0, 20.0, 4.0)))
    dh, cellvalues = setup_problem(grid)
    node_to_dofs = get_node_dofs(dh)
    material_model = create_simp_material_model(1.0, 0.3, 1e-9, 3.0)
    fixed_nodes = select_nodes_by_plane(grid, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 1e-6)
    end_face_nodes = select_nodes_by_plane(grid, [60.0, 0.0, 0.0], [1.0, 0.0, 0.0], 1e-6)
    ch_fixed = redirect_stdout(() -> create_constraint_handler(dh, fixed_nodes), devnull)

    @testset "Surface traction: facets and resultant" begin
        # The local facet id goes to reinit! of the FacetValues, so it must follow
        # Ferrite's numbering: the quadrature points of every facet of the end face
        # x = L lie on that face, and a total force F gives the resultant F. A plane
        # inside the mesh (x = L/2) has no boundary facets.
        for (cell_type, n_facets) in ((Hexahedron, 4), (Tetrahedron, 4 * 2))
            g = generate_grid(cell_type, (6, 2, 2), Vec((0.0, 0.0, 0.0)), Vec((6.0, 2.0, 2.0)))
            d, _ = redirect_stdout(() -> setup_problem(g), devnull)
            face = select_nodes_by_plane(g, [6.0, 0.0, 0.0], [1.0, 0.0, 0.0], 1e-6)
            inner = select_nodes_by_plane(g, [3.0, 0.0, 0.0], [1.0, 0.0, 0.0], 1e-6)

            facets = redirect_stdout(() -> get_boundary_facets(g, face), devnull)
            @test length(facets) == n_facets
            @test isempty(redirect_stdout(() -> get_boundary_facets(g, inner), devnull))

            x_quadrature = Float64[]
            traction_function = function (x, y, z)
                push!(x_quadrature, x)
                return [0.0, -1.0, 0.0]
            end
            apply_surface_traction!(zeros(ndofs(d)), d, g, facets, traction_function)
            @test all(x -> isapprox(x, 6.0; atol = 1e-12), x_quadrature)

            load = redirect_stdout(() -> SurfaceTractionLoad(d, g, face, [0.0, -1.0, 0.0]), devnull)
            f = zeros(ndofs(d))
            apply_load_condition!(f, load)
            @test isapprox(total_force(f, get_node_dofs(d), 2), -1.0; atol = 1e-12)
            @test isapprox(total_force(f, get_node_dofs(d), 1), 0.0; atol = 1e-12)
        end
    end

    @testset "Full block vs. Timoshenko beam" begin
        # Solid block (ρ = 1), E0 = 1 MPa, ν = 0.3, clamped at x = 0, 1 N in -y as a
        # uniform traction on the whole end face. Timoshenko beam: U = F w / 2 with
        # w = L³/(3EI) + L/(κGA), κ = 5/6, which gives 14.670 N·mm; the 3D block with
        # its clamped root is slightly stiffer: U = 14.4824 N·mm.
        load = redirect_stdout(devnull) do
            SurfaceTractionLoad(dh, grid, end_face_nodes, [0.0, -1.0, 0.0])
        end
        _, compliance = solve_static(
            dh,
            cellvalues,
            material_model,
            ones(getncells(grid)),
            f -> apply_load_condition!(f, load),
            ch_fixed,
        )
        U = compliance / 2

        b, h, L, E, ν = 4.0, 20.0, 60.0, 1.0, 0.3
        I = b * h^3 / 12
        G = E / (2 * (1 + ν))
        w = L^3 / (3 * E * I) + L / (5 / 6 * G * b * h)
        @test isapprox(U, 14.4824; atol = 1e-4)
        @test abs(U / (w / 2) - 1) < 0.02
    end

    @testset "VTU displacements through the node → dof map" begin
        # Ferrite numbers the dofs cell by cell, not as 3(n-1)+d by node id (3029 of
        # the 6405 nodes differ), so the export must take the displacement of each
        # node through get_node_dofs. Solid block, 1 N in -y on the edge x = 60,
        # y = 0: the tip (60, 0, 2) moves u_y = -30.3592 mm.
        edge_nodes = select_nodes(grid, x -> abs(x[1] - 60.0) < 1e-6 && abs(x[2]) < 1e-6)
        u, _ = solve_static(
            dh,
            cellvalues,
            material_model,
            ones(getncells(grid)),
            f -> apply_force!(f, dh, collect(edge_nodes), [0.0, -1.0, 0.0]),
            ch_fixed,
        )
        @test count(n -> node_to_dofs[n] != [3n - 2, 3n - 1, 3n], 1:getnnodes(grid)) > 0

        results_data = ResultsData(
            grid,
            dh,
            cellvalues,
            ones(getncells(grid)),
            u,
            zeros(getncells(grid)),
            Dict(),
            0.0,
            1.0,
            0,
            true,
            Float64[],
            Float64[],
        )
        nodal_displacements = EasySIMP.PostProcessing.extract_nodal_displacements(results_data)
        @test all(
            nodal_displacements[d, n] == u[node_to_dofs[n][d]] for
            n = 1:getnnodes(grid), d = 1:3
        )

        tip = only(select_nodes(grid, x -> norm(x - Vec((60.0, 0.0, 2.0))) < 1e-6))
        @test isapprox(nodal_displacements[2, tip], -30.3592; atol = 1e-4)
    end

    @testset "VTU fields of the elements and of the nodes" begin
        # A box of 2 × 2 × 3 cubes with 6 tetrahedra each has 72 elements and 3 × 3 × 4 = 36 nodes.
        # The length of a field does not tell here where it belongs, because 72 is a multiple of 36.
        g = generate_grid(Tetrahedron, (2, 2, 3))
        file = joinpath(mktempdir(), "final")
        densities = collect(1:getncells(g)) ./ getncells(g)
        redirect_stdout(devnull) do
            d, cv = setup_problem(g)
            no_stress = zero(SymmetricTensor{2,3})
            stress_tensors = Dict(e => fill(no_stress, getnquadpoints(cv)) for e = 1:getncells(g))
            results_data = ResultsData(
                g, d, cv, densities, zeros(ndofs(d)), zeros(getncells(g)), stress_tensors, 0.0, 1.0,
                0, true, Float64[], Float64[],
            )
            export_results_vtu(results_data, file)
        end
        vtk = ReadVTK.VTKFile("$file.vtu")
        cell_data, point_data = ReadVTK.get_cell_data(vtk), ReadVTK.get_point_data(vtk)
        @test Set(keys(cell_data)) == Set(["density", "von_mises_stress", "element_energy"])
        @test Set(keys(point_data)) == Set(["displacement", "displacement_magnitude"])
        @test ReadVTK.get_data(cell_data["density"]) == densities

        # The file with the marked faces: a box of 1 × 2 × 3 cubes has 2 × 3 × 4 = 24 nodes, and its
        # two ends in x have 2 × 6 squares, so 24 triangles
        g = generate_grid(Tetrahedron, (1, 2, 3))
        ends = (select_nodes(g, x -> x[1] < 0), select_nodes(g, x -> x[1] > 0))
        redirect_stdout(() -> export_boundary_conditions(g, ends..., file), devnull)
        boundary_type = ReadVTK.get_cell_data(ReadVTK.VTKFile("$file.vtu"))["boundary_type"]
        @test sort(ReadVTK.get_data(boundary_type)) == [fill(1, 12); fill(2, 12)]
    end

    @testset "Problem in the result files" begin
        # A box 4 × 2 × 2 of unit cubes. The numbers of the faces and the forces follow from the
        # geometry. A tetrahedral mesh has two triangles in each square.
        cell_fields(file) = ReadVTK.get_cell_data(ReadVTK.VTKFile(file))
        value(fields, name) = ReadVTK.get_data(fields[name])
        for (cell_type, faces_per_square) in ((Hexahedron, 1), (Tetrahedron, 2))
            g = generate_grid(cell_type, (4, 2, 2), Vec((0.0, 0.0, 0.0)), Vec((4.0, 2.0, 2.0)))
            folder = mktempdir()
            in_region = x -> x[1] > 3 && x[3] < 1
            nodes(condition) = select_nodes(g, condition)
            d, results = redirect_stdout(devnull) do
                d, cv = setup_problem(g)
                # One support with u_x = 0 on the face x = 0 (4 squares) and u_y = u_z = 0 in the 3
                # nodes of its lower edge, which have no common face
                support = ConstraintHandler(d)
                face, edge = nodes(x -> x[1] == 0), nodes(x -> x[1] == 0 && x[3] == 0)
                add!(support, Dirichlet(:u, face, (x, t) -> 0.0, 1))
                add!(support, Dirichlet(:u, edge, (x, t) -> [0.0, 0.0], [2, 3]))
                close!(support)
                update!(support, 0.0)
                # Another support with u_y = 0 on the face y = 0 (8 squares)
                supports = [support, create_constraint_handler(d, nodes(x -> x[2] == 0), [2])]
                # The force 1 on the face x = 4 (4 squares), the traction (0, z, 0) on the face
                # y = 2 (8 squares), and the force 2 in two nodes
                loads = [
                    SurfaceTractionLoad(d, g, nodes(x -> x[1] > 4 - 1e-6), [0.0, 0.0, -1.0]),
                    SurfaceTractionLoad(
                        d,
                        g,
                        nodes(x -> x[2] > 2 - 1e-6),
                        (x, y, z) -> [0.0, z, 0.0],
                    ),
                    PointLoad(
                        d,
                        collect(nodes(x -> x[1] == 4 && x[3] == 2 && x[2] != 1)),
                        [0.0, 0.0, -2.0],
                    ),
                ]
                parameters = OptimizationParameters(;
                    E0 = 200.0,
                    ν = 0.25,
                    filter_radius = 1.5,
                    max_iterations = 2,
                    export_path = folder,
                    export_interval = 2,
                )
                # The first node lies outside of the solid elements, so it is left out
                results = simp_optimize(
                    g,
                    d,
                    cv,
                    loads,
                    supports,
                    parameters,
                    ([0.0, 0.0, -10.0], 0.1);
                    solid_elements = select_elements(g, in_region),
                    solid_nodes = push!(nodes(in_region), 1),
                )
                results_data = create_results_data(g, d, cv, results)
                # The ending in the name does not change the names of the two files
                export_results_vtu(results_data, joinpath(folder, "final.vtu"))
                d, results
            end

            # The material, the filter, the body force and the solid region. The region has the
            # centers of the elements with 3 < x < 4 and z < 1, and the nodes with x = 4 and z = 0.
            vtk = ReadVTK.VTKFile(joinpath(folder, "final.vtu"))
            fields = ReadVTK.get_field_data(vtk)
            @test only(value(fields, "youngs_modulus")) == 200
            @test only(value(fields, "poissons_ratio")) == 0.25
            @test only(value(fields, "filter_radius")) == 1.5 * estimate_element_size(g)
            @test vec(value(fields, "body_force")) == [0, 0, -1]
            solid_elements = findall(==(1), value(cell_fields(vtk.filename), "solid_element"))
            solid_nodes = findall(==(1), value(ReadVTK.get_point_data(vtk), "solid_node"))
            @test solid_elements == select_elements(g, in_region)
            @test Set(solid_nodes) == nodes(x -> x[1] == 4 && x[3] == 0)

            # The supports: the faces and the nodes give the prescribed dofs again
            file = joinpath(folder, "final_boundary.vtu")
            fixed, force = value(cell_fields(file), "fixed"), value(cell_fields(file), "force")
            vtk_cells = ReadVTK.to_meshcells(ReadVTK.get_cells(ReadVTK.VTKFile(file)))
            cells = [cell.connectivity for cell in vtk_cells]
            is_support = vec(any(==(1), fixed; dims = 1))
            is_point = length.(cells) .== 1
            @test count(is_support .& .!is_point) == (4 + 8) * faces_per_square
            @test count(is_support .& is_point) == 3
            dofs = get_node_dofs(d)
            dofs_in_file = Set(
                dofs[n][i] for (k, cell) in enumerate(cells) for n in cell for i = 1:3 if
                fixed[i, k] == 1
            )
            prescribed_dofs = (support.prescribed_dofs for support in results.problem.supports)
            @test dofs_in_file == Set(Iterators.flatten(prescribed_dofs))

            # Both files have the nodes of the mesh
            for name in ("final.vtu", "final_boundary.vtu")
                points = ReadVTK.get_points(ReadVTK.VTKFile(joinpath(folder, name)))
                @test points == reduce(hcat, [collect(node.x) for node in g.nodes])
            end

            # The loads: 12 squares and 2 nodes. On the face y = 2, the traction z gives 1/2 on each
            # lower square and 3/2 on each upper one.
            is_load = .!is_support
            @test count(is_load .& .!is_point) == 12 * faces_per_square
            @test count(is_load .& is_point) == 2
            @test all(k -> force[:, k] == [0, 0, -1], findall(is_load .& is_point))
            @test vec(sum(force; dims = 2)) ≈ [0, 8, -3]
            height(k) = sum(g.nodes[n].x[3] for n in cells[k]) / length(cells[k])
            is_lower = [is_load[k] && height(k) < 1 && force[2, k] > 0 for k in eachindex(cells)]
            @test sum(force[2, is_lower]) ≈ 4 * 1 / 2

            # The files that are written during the run hold the same problem
            @test read(joinpath(folder, "iter_0002_boundary.vtu")) == read(file)
        end

        # A support with a displacement other than 0 gives no second file, and an older file with
        # this name is removed
        folder = mktempdir()
        problem = redirect_stdout(devnull) do
            support = ConstraintHandler(dh)
            add!(support, Dirichlet(:u, fixed_nodes, (x, t) -> 0.5, 1))
            close!(support)
            update!(support, 0.0)
            ProblemData([], [support], 1.0, 0.3, 1.5, zeros(3), Int[], Int[])
        end
        file = joinpath(folder, "final_boundary")
        write("$file.vtu", "older file")
        redirect_stdout(devnull) do
            EasySIMP.PostProcessing.export_problem_boundary(problem, grid, dh, file)
        end
        @test !isfile("$file.vtu")

        # Wrong solid nodes: outside of the mesh, and without solid elements
        check_solid_nodes = EasySIMP.Optimization.check_solid_nodes
        for node in (0, getnnodes(grid) + 1)
            @test_throws "the mesh has the nodes 1 to" check_solid_nodes([node], [1], grid)
        end
        @test_throws "needs solid_elements" check_solid_nodes([1], Int[], grid)
    end

    @testset "Body force on every cell" begin
        # The body force is ρ_e ρ_mat a on every cell with ρ_e > 0, so its total over
        # the block (4800 mm³) is ρ_e ρ_mat a V, with ρ_mat in kg/mm³ as in t/mm³. The
        # former cut-off ρ_e ρ_mat < 1e-6 dropped every cell below ρ_e = 0.96 in
        # kg/mm³ and all cells in t/mm³.
        acceleration = [0.0, 6000.0, 0.0]
        for ρ_mat in (1.04e-6, 1.04e-9), ρ_e in (1.0, 0.5)
            f = zeros(ndofs(dh))
            apply_variable_density_volume_force!(
                f,
                dh,
                cellvalues,
                acceleration,
                fill(ρ_e * ρ_mat, getncells(grid)),
            )
            expected = ρ_e * ρ_mat * 6000.0 * 4800.0
            @test isapprox(total_force(f, node_to_dofs, 2), expected; rtol = 1e-12)
        end
    end

    @testset "Sensitivities vs. finite differences" begin
        # Compliance C = fᵀu of a small clamped beam (6 × 2 × 2 elements, tip load on
        # the edge x = 6, y = 0) with smoothly varying densities 0.3–0.9. Analytic
        # sensitivities against central differences (step 1e-6):
        #   - without body force;
        #   - with a body force ρ_e ρ_mat a: the term 2 u_eᵀ g_e is needed, without it
        #     the error is 0.38 (12 of the 24 sensitivities are positive);
        #   - with the body force and rho_lin = 0.5 (8 of the 24 cells in the linear part).
        # The errors are about 6e-8.
        g = generate_grid(Hexahedron, (6, 2, 2), Vec((0.0, 0.0, 0.0)), Vec((6.0, 2.0, 2.0)))
        d, cv = redirect_stdout(() -> setup_problem(g), devnull)
        fixed = select_nodes_by_plane(g, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 1e-6)
        tip = select_nodes(g, x -> abs(x[1] - 6.0) < 1e-6 && abs(x[2]) < 1e-6)
        ch = redirect_stdout(() -> create_constraint_handler(d, fixed), devnull)

        E0, Emin, ν, p = 1.0, 1e-9, 0.3, 3.0
        acceleration, ρ_mat = [0.0, -50.0, 0.0], 1.0
        densities = [0.3 + 0.6 * (0.5 + 0.5 * sin(1.7 * i)) for i = 1:getncells(g)]

        for (body_force, rho_lin) in ((false, 0.0), (true, 0.0), (true, 0.5))
            model = create_simp_material_model(E0, ν, Emin, p; rho_lin = rho_lin)
            function add_loads!(f, ρ)
                if body_force
                    apply_variable_density_volume_force!(f, d, cv, acceleration, ρ .* ρ_mat)
                end
                apply_force!(f, d, collect(tip), [0.0, -1.0, 0.0])
            end
            compliance(ρ) = solve_static(d, cv, model, ρ, f -> add_loads!(f, ρ), ch)

            u, _ = compliance(densities)
            unit_body_forces =
                body_force ? calculate_unit_body_force_vectors(d, cv, acceleration .* ρ_mat) :
                nothing
            analytic = calculate_sensitivities(
                g,
                d,
                cv,
                densities,
                u,
                E0,
                Emin,
                ν,
                p;
                unit_body_forces = unit_body_forces,
                rho_lin = rho_lin,
            )

            step = 1e-6
            finite_difference = map(eachindex(densities)) do e
                ρ_plus = copy(densities)
                ρ_plus[e] += step
                ρ_minus = copy(densities)
                ρ_minus[e] -= step
                return (compliance(ρ_plus)[2] - compliance(ρ_minus)[2]) / (2 * step)
            end

            rel_error =
                maximum(abs.(analytic .- finite_difference)) / maximum(abs.(finite_difference))
            @test rel_error < 1e-6
        end
    end

    @testset "Optimization in other units" begin
        # One steel beam of 2.4 × 0.8 × 0.4 mm with the load 1 mN, in N, mm, MPa and in
        # N, m, Pa. Both runs describe the same problem, so the densities and the number of
        # iterations are the same, and the energy in N·m is 1e-3 of the energy in N·mm. In
        # N, m, Pa the volume is 7.7e-10 and the energy 4.5e-12, so a fixed limit such as
        # 1e-6 in the loop changes the result. The densities agree to about 1e-10, which is
        # the round-off error. No run gives a warning.
        for filter_type in (:sensitivity, :density)
            run_in_units(millimeter, megapascal) = @test_logs(
                min_level = Base.CoreLogging.Warn,
                optimize_beam(
                    (12, 4, 2),
                    0.2 * millimeter,
                    1,
                    [0.0, -1e-3, 0.0];
                    E0 = 2.1e5 * megapascal,
                    Emin = 2.1e-4 * megapascal,
                    volume_fraction = 0.4,
                    max_iterations = 30,
                    filter_type = filter_type,
                )
            )
            in_mm = run_in_units(1.0, 1.0)
            in_m = run_in_units(1e-3, 1e6)
            @test isapprox(in_mm.volume, 0.4 * 0.768; rtol = 1e-8)
            @test isapprox(in_m.volume, 0.4 * 0.768e-9; rtol = 1e-8)
            @test in_m.iterations == in_mm.iterations
            @test maximum(abs, in_m.densities .- in_mm.densities) < 1e-6
            @test isapprox(in_m.energy, 1e-3 * in_mm.energy; rtol = 1e-6)
        end

        # The check of the sensitivities compares only ratios. Small values are correct in
        # N, m, Pa and give no warning. Zeros and a range above 1e8 give one.
        small_values = [-1e-20, -3e-20, -2e-20]
        @test @test_logs(
            min_level = Base.CoreLogging.Warn,
            check_sensitivity_health(small_values)
        )
        @test !@test_logs((:warn, r"zero"), check_sensitivity_health(zeros(3)))
        @test !@test_logs((:warn, r"range"), check_sensitivity_health([-1e-20, -1e-20, -1.0]))
    end

    @testset "Optimality criteria: damping 0.05" begin
        # The bisection of λ starts at an upper bound that grows as 1000^(1 / damping). With
        # the damping 0.05 the bound is 1e60 times the largest ratio of the sensitivities. The
        # bisection then needs about 225 steps in this beam, and 48 steps with the usual
        # damping 0.5. It ends when the error of the volume is below 1e-9 of the mesh volume,
        # which is 96. The result therefore has the volume 0.4 · 96, and no iteration gives a
        # warning.
        result = @test_logs(
            min_level = Base.CoreLogging.Warn,
            optimize_beam(
                (12, 4, 2),
                1.0,
                1,
                [0.0, -1.0, 0.0];
                volume_fraction = 0.4,
                damping = 0.05,
            )
        )
        @test result.converged
        @test isapprox(result.volume, 0.4 * 96; rtol = 1e-8)
    end

    @testset "Poisson's ratio 0: bar in tension" begin
        # For ν = 0 a bar in tension does not get thinner, so the clamped end does not disturb
        # it: the stress is F/A everywhere and the linear hexahedra contain the solution. The
        # sensitivities are the same in all elements, so the optimization keeps the uniform
        # start 0.4. The energy is exactly U = F² L / (2 A E(0.4)), here with F = 1, L = 6,
        # A = 4 and E(0.4) = Emin + 0.4³ (E0 - Emin).
        for use_cache in (true, false)
            result = optimize_beam(
                (6, 2, 2),
                1.0,
                2,
                [1.0, 0.0, 0.0];
                ν = 0.0,
                volume_fraction = 0.4,
                use_cache = use_cache,
            )
            E = 1e-9 + 0.4^3 * (1.0 - 1e-9)
            @test result.converged
            @test isapprox(result.energy, 6.0 / (2 * 4.0 * E); rtol = 1e-8)
            @test maximum(abs, result.densities .- 0.4) < 1e-8
        end
    end

    @testset "Filter radius from all cells" begin
        # The filter radius is filter_radius × the mean element size of ALL cells. On
        # the unstructured gripper mesh the first 10 cells give 2.775 mm, all cells
        # 3.9386 mm (median 3.981, range 2.10–5.70), so R = 1.5 is 5.908 mm.
        mesh_path = joinpath(@__DIR__, "..", "data", "stul14.vtu")
        gripper_grid = redirect_stdout(() -> import_mesh(mesh_path), devnull)
        element_sizes = EasySIMP.FiniteElementAnalysis.calculate_element_sizes(gripper_grid)
        @test isapprox(estimate_element_size(gripper_grid), 3.9386; atol = 1e-4)
        @test estimate_element_size(gripper_grid) ≈ sum(element_sizes) / length(element_sizes)
    end

    @testset "Tolerance of the node selection" begin
        # A cube of 4 × 4 × 4 hexahedra with the edge 1 (mm) and 4e-5 (m). The mean element
        # size is the edge, so the warning comes above 0.01 in mm and above 4e-7 in m. The
        # default tolerances 1e-4 and 1e-6 give no warning in mm and a warning in m. A given
        # tolerance of half an edge gives the warning in both. In m, 1e-4 is 2.5 edges, so
        # the plane x = 0 takes the layers at x = 0, 4e-5 and 8e-5, which are 3 of the 5
        # layers of 25 nodes. The tolerance 1e-9 takes one layer and gives no warning.
        x_axis = [1.0, 0.0, 0.0]
        for edge in (1.0, 4e-5)
            corner = Vec((4.0, 4.0, 4.0)) * edge
            cube = generate_grid(Hexahedron, (4, 4, 4), Vec((0.0, 0.0, 0.0)), corner)
            center = [0.0, 2.0, 2.0] * edge
            default_selections = (
                () -> select_nodes_by_plane(cube, zeros(3), x_axis),
                () -> select_nodes_by_circle(cube, center, x_axis, edge),
                () -> select_nodes_by_cylinder(cube, center, x_axis, edge),
                () -> select_nodes_by_arc(cube, center, x_axis, edge, 0.0, 360.0),
            )
            for select in default_selections
                if edge == 1.0
                    @test_logs min_level = Base.CoreLogging.Warn redirect_stdout(select, devnull)
                else
                    @test_logs (:warn, r"tolerance") redirect_stdout(select, devnull)
                end
            end
            @test_logs (:warn, r"tolerance") select_nodes_by_plane(
                cube,
                zeros(3),
                x_axis,
                0.5 * edge,
            )

            if edge == 4e-5
                plane = @test_logs (:warn, r"tolerance") select_nodes_by_plane(
                    cube,
                    zeros(3),
                    x_axis,
                )
                @test length(plane) == 3 * 25
                plane = @test_logs select_nodes_by_plane(cube, zeros(3), x_axis, 1e-9)
                @test length(plane) == 25
            end
        end
    end

    @testset "Selection of elements by their center" begin
        # 6 × 2 × 2 hexahedra of the size 1 have their centers at x = 0.5, 1.5, ... The
        # condition x <= 2 selects the first two layers of 4 elements. The numbers grow along x
        # first, so they are 1, 2, 7, 8, ... The third layer has nodes at x = 2 but its center
        # at 2.5, so it is not selected. Each hexahedron is split into 6 tetrahedra, and their
        # centers lie inside of it. The same condition therefore selects all tetrahedra of the
        # first two of the 6 layers. They are a third of all, and all their nodes have x <= 2.
        corners = (Vec((0.0, 0.0, 0.0)), Vec((6.0, 2.0, 2.0)))
        hexahedra = generate_grid(Hexahedron, (6, 2, 2), corners...)
        @test select_elements(hexahedra, x -> x[1] <= 2.0) == [1, 2, 7, 8, 13, 14, 19, 20]
        @test select_elements(hexahedra, x -> false) == Int[]

        tetrahedra = generate_grid(Tetrahedron, (6, 2, 2), corners...)
        selected = select_elements(tetrahedra, x -> x[1] <= 2.0)
        @test length(selected) == getncells(tetrahedra) ÷ 3
        @test all(e -> all(x -> x[1] <= 2.0, getcoordinates(tetrahedra, e)), selected)
    end

    # Clamped beam of 12 × 4 × 4 elements with a load of 1 N at the end face, for the tests
    # of the solid elements. The solid block has 3 × 2 × 2 elements at the end of the beam,
    # at the top, where the optimization without it leaves little material.
    beam = generate_grid(Hexahedron, (12, 4, 4), Vec((0.0, 0.0, 0.0)), Vec((12.0, 4.0, 4.0)))
    beam_dh, beam_cellvalues = redirect_stdout(() -> setup_problem(beam), devnull)
    beam_support = redirect_stdout(devnull) do
        fixed = select_nodes_by_plane(beam, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 1e-6)
        create_constraint_handler(beam_dh, fixed)
    end
    beam_load = redirect_stdout(devnull) do
        end_edge = select_nodes(beam, x -> abs(x[1] - 12.0) < 1e-6 && abs(x[2]) < 1e-6)
        PointLoad(beam_dh, collect(end_edge), [0.0, -1.0, 0.0])
    end
    solid_block = select_elements(beam, x -> x[1] > 9.0 && x[2] > 2.0 && x[3] > 2.0)

    # A run of the beam without its output. The options are the keywords of simp_optimize.
    function run_beam(
        filter_type;
        iterations = 15,
        volume_fraction = 0.4,
        filter_radius = 1.5,
        export_path = "",
        options...,
    )
        parameters = OptimizationParameters(;
            volume_fraction = volume_fraction,
            max_iterations = iterations,
            tolerance = 1e-9,
            filter_radius = filter_radius,
            filter_type = filter_type,
            export_path = export_path,
        )
        return redirect_stdout(devnull) do
            simp_optimize(
                beam,
                beam_dh,
                beam_cellvalues,
                [beam_load],
                [beam_support],
                parameters;
                options...,
            )
        end
    end

    @testset "Solid elements keep the density 1" begin
        # The solid elements have the density 1 exactly, because the optimality criteria and
        # the density filter set it. The bisection keeps the volume 0.4 · 192 of all elements
        # within 1e-6, so the other elements give the material for the block. Only the start
        # has more volume: 0.4 in 180 elements and 1 in the 12 elements of the block, 84 with
        # the sensitivity filter. Without the option, the block has intermediate densities.
        @test length(solid_block) == 3 * 2 * 2
        for filter_type in (:sensitivity, :density)
            result = run_beam(filter_type; solid_elements = solid_block)
            @test all(result.densities[solid_block] .== 1.0)
            @test isapprox(result.volume, 0.4 * 192; atol = 1e-6)
            @test all(isapprox.(result.volume_history[2:end], 0.4 * 192; atol = 1e-6))
            @test all(1e-3 .<= result.densities .<= 1.0)

            filter_type == :sensitivity && @test isapprox(result.volume_history[1], 84.0)

            without = run_beam(filter_type)
            @test maximum(without.densities[solid_block]) < 0.99
        end
    end

    @testset "Solid elements: forms of the input" begin
        # An empty list is the run without the option, so every value is the same. A Set and
        # a list in another order give the run of the sorted list. A repeated number counts
        # once: the block seven times would have the volume 84, more than the target 76.8.
        for filter_type in (:sensitivity, :density)
            without = run_beam(filter_type; iterations = 5)
            empty = run_beam(filter_type; iterations = 5, solid_elements = Int[])
            @test empty.densities == without.densities
            @test empty.energy_history == without.energy_history
        end
        sorted = run_beam(:sensitivity; iterations = 5, solid_elements = solid_block)
        for elements in (Set(solid_block), repeat(reverse(solid_block), 7))
            result = run_beam(:sensitivity; iterations = 5, solid_elements = elements)
            @test result.densities == sorted.densities
        end

        # Errors: numbers outside of the mesh of 192 elements, and a solid region above the
        # target volume (2 of 12 layers are 0.167 of the volume, the target is 0.15). The
        # volume of the target itself is an error too: 2 of 4 equal elements are exactly 0.5.
        @test_throws ErrorException run_beam(:sensitivity; solid_elements = [0, 1])
        @test_throws ErrorException run_beam(:sensitivity; solid_elements = [192, 193])
        two_layers = select_elements(beam, x -> x[1] < 2.0)
        @test_throws ErrorException run_beam(
            :sensitivity;
            volume_fraction = 0.15,
            solid_elements = two_layers,
        )
        @test_throws ErrorException EasySIMP.Optimization.check_solid_elements(
            [1, 2],
            ones(4),
            0.5,
        )

        # The error comes before the logger opens its file, so the progress file of an earlier
        # run keeps its text
        mktempdir() do folder
            progress_file = joinpath(folder, "optimization_progress.csv")
            write(progress_file, "earlier run")
            @test_throws ErrorException run_beam(
                :sensitivity;
                export_path = folder,
                solid_elements = [0, 1],
            )
            @test read(progress_file, String) == "earlier run"
        end
    end

    @testset "Solid elements: density filter vs. finite differences" begin
        # Compliance and volume as functions of the design densities: the density filter with
        # the solid block gives the physical densities. Sensitivities by the chain rule
        # against central differences for elements inside of the block, next to it and far
        # from it. The error of the compliance relative to the largest sensitivity is about
        # 1e-8 with the step 1e-4. A smaller step has a larger round-off error. The volume is
        # linear in the design, so its differences have only the round-off error. With the
        # filter radius 1.5 an element reaches the neighbors over its faces and edges. The
        # element 192 in the corner of the block has only solid neighbors, so its
        # sensitivities are exactly 0.
        E0, Emin, ν, p = 1.0, 1e-9, 0.3, 3.0
        model = create_simp_material_model(E0, ν, Emin, p)
        n_elements = getncells(beam)
        volumes = fill(1.0, n_elements)
        cache = redirect_stdout(() -> create_filter_cache(beam, 1.5, volumes), devnull)
        design = [0.3 + 0.6 * (0.5 + 0.5 * sin(1.7 * i)) for i = 1:n_elements]

        # Physical densities of a design
        physical(ρ) = apply_density_filter_cached!(
            zeros(n_elements),
            cache,
            ρ;
            solid_elements = solid_block,
        )
        # Displacements and compliance of a design
        solve(ρ) = solve_static(
            beam_dh,
            beam_cellvalues,
            model,
            physical(ρ),
            f -> apply_load_condition!(f, beam_load),
            beam_support,
        )
        # Sensitivities of the design densities from those of the physical densities
        to_design(sensitivities) = apply_density_filter_chain_rule_cached!(
            zeros(n_elements),
            cache,
            sensitivities;
            solid_elements = solid_block,
        )

        # Sensitivities by the chain rule
        u, _ = solve(design)
        compliance_sensitivities = to_design(
            calculate_sensitivities(
                beam,
                beam_dh,
                beam_cellvalues,
                physical(design),
                u,
                E0,
                Emin,
                ν,
                p,
            ),
        )
        volume_sensitivities = to_design(volumes)

        # Elements of the check: two far from the block, those around its edge, its corner
        near = select_elements(beam, x -> 8.0 < x[1] < 10.0 && x[2] > 1.0 && x[3] > 1.0)
        elements = [1; 100; near; 192]
        @test any(in(solid_block), near) && !all(in(solid_block), near)

        # Central differences of the compliance and of the volume
        step = 1e-4
        differences = map(elements) do e
            ρ_plus = copy(design)
            ρ_plus[e] += step
            ρ_minus = copy(design)
            ρ_minus[e] -= step
            compliance = (solve(ρ_plus)[2] - solve(ρ_minus)[2]) / (2 * step)
            volume = (sum(physical(ρ_plus)) - sum(physical(ρ_minus))) / (2 * step)
            return (compliance, volume)
        end
        scale = maximum(abs, compliance_sensitivities)
        @test all(
            isapprox.(compliance_sensitivities[elements], first.(differences); atol = 1e-7 * scale),
        )
        @test all(isapprox.(volume_sensitivities[elements], last.(differences); atol = 1e-9))
        @test compliance_sensitivities[192] == 0.0 && volume_sensitivities[192] == 0.0

        # The first iteration of simp_optimize uses the same sensitivities: the update of the
        # start (0.4, and 1 in the block) with the functions checked above gives its result
        start = fill(0.4, n_elements)
        start[solid_block] .= 1.0
        u, _ = solve(start)
        start_sensitivities = to_design(
            calculate_sensitivities(
                beam,
                beam_dh,
                beam_cellvalues,
                physical(start),
                u,
                E0,
                Emin,
                ν,
                p,
            ),
        )
        updated, _ = optimality_criteria_update(
            start,
            start_sensitivities,
            to_design(volumes ./ n_elements),
            0.4,
            Float64(n_elements),
            volumes,
            0.2,
            0.5;
            use_density_filter = true,
            solid_elements = solid_block,
        )
        one_iteration = run_beam(:density; iterations = 1, solid_elements = solid_block)
        @test isapprox(one_iteration.densities, physical(updated); atol = 1e-8)
    end

    @testset "Density filter with the radius 0" begin
        # With the radius 0, every filter weight is 0, so both filters keep the densities and
        # the sensitivities. The chain rule therefore returns its input, with 0 in the solid
        # elements, whose physical density does not depend on the design. The runs with the
        # two filters then do the same operations, so their results are equal.
        n_elements = getncells(beam)
        cache = redirect_stdout(() -> create_filter_cache(beam, 0.0, ones(n_elements)), devnull)
        sensitivities = [sin(1.7 * i) for i = 1:n_elements]
        @test apply_density_filter_chain_rule_cached!(zeros(n_elements), cache, sensitivities) ==
              sensitivities
        expected = copy(sensitivities)
        expected[solid_block] .= 0.0
        @test apply_density_filter_chain_rule_cached!(
            zeros(n_elements),
            cache,
            sensitivities;
            solid_elements = solid_block,
        ) == expected

        for elements in (Int[], solid_block)
            density = run_beam(:density; filter_radius = 0.0, solid_elements = elements)
            sensitivity = run_beam(:sensitivity; filter_radius = 0.0, solid_elements = elements)
            @test all(isfinite, density.densities)
            @test density.densities == sensitivity.densities
            @test density.energy_history == sensitivity.energy_history
        end
    end

    @testset "Filter type with a typo" begin
        # Only two names are filters. Any other name stops the run before the first iteration.
        @test_throws ErrorException run_beam(:desnity)
        @test_throws ErrorException EasySIMP.Optimization.check_filter_type(:none)
        @test EasySIMP.Optimization.check_filter_type(:density) === nothing
    end

    @testset "Solver with the order of METIS" begin
        # The order of the unknowns does not change the solution, so the displacements of the two
        # solvers agree up to round-off error. The box has 3456 elements. This is enough for
        # CHOLMOD to try METIS, and its factor has fewer entries than the one with AMD. Without
        # METIS, the two numbers of entries are equal. The second design has other densities and
        # uses the order of the first one. Its solution is correct only when the factor is
        # computed again from the new matrix.
        box = generate_grid(Hexahedron, (24, 12, 12), Vec((0.0, 0.0, 0.0)), Vec((24.0, 12.0, 12.0)))
        box_dh, box_cellvalues = setup_problem(box)
        box_support = redirect_stdout(devnull) do
            create_constraint_handler(box_dh, select_nodes(box, x -> x[1] < 1e-6))
        end
        box_material = create_simp_material_model(1.0, 0.3, 1e-9, 3.0)
        K, f = allocate_matrix(box_dh), zeros(ndofs(box_dh))
        metis = EasySIMP.Optimization.LinearSolver(:cholesky_metis)
        default = EasySIMP.Optimization.LinearSolver(:cholesky)
        for shift in (0, 3)
            # Solid and void elements in a regular pattern, loaded by their weight
            densities = [(e + shift) % 7 < 3 ? 1e-3 : 1.0 for e = 1:getncells(box)]
            fill!(K.nzval, 0.0)
            fill!(f, 0.0)
            assemble_stiffness_matrix_simp!(K, f, box_dh, box_cellvalues, box_material, densities)
            f[2:3:end] .-= 1.0
            apply!(K, f, box_support)

            with_metis = EasySIMP.Optimization.solve_linear_system!(zero(f), K, f, metis)
            with_amd = EasySIMP.Optimization.solve_linear_system!(zero(f), K, f, default)
            @test isapprox(with_metis, with_amd; rtol = 1e-8)
            @test norm(K * with_metis - f) < 1e-8 * norm(f)
        end
        @test nnz(metis.factor) < 0.9 * nnz(cholesky(Symmetric(K, :L)))
        @test default.factor === nothing
    end

    @testset "Optimization with the two solvers" begin
        # The solvers give the same displacements up to round-off error, so the whole run is the
        # same: the number of iterations, the densities and the energies.
        for filter_type in (:sensitivity, :density)
            run_with(solver) = optimize_beam(
                (12, 4, 2),
                1.0,
                1,
                [0.0, -1.0, 0.0];
                volume_fraction = 0.4,
                max_iterations = 30,
                filter_type = filter_type,
                solver = solver,
            )
            default = run_with(:cholesky)
            metis = run_with(:cholesky_metis)
            @test metis.iterations == default.iterations
            @test maximum(abs, metis.densities .- default.densities) < 1e-6
            @test isapprox(metis.energy_history, default.energy_history; rtol = 1e-8)
        end
    end

    @testset "Residual of the solution" begin
        # With u multiplied by 1 + s, the residual f − K u is −s f, so its relative value is s
        # exactly. A value above the limit 1e-6 gives one warning per run. NaN gives it too, and
        # a zero load has the residual 0.
        solver = EasySIMP.Optimization.LinearSolver(:cholesky)
        check(K_u, f) = EasySIMP.Optimization.check_residual!(solver, K_u, f)
        f = [3.0, 0.0, -4.0]
        @test check(f, f) == 0.0
        @test isapprox(check(f .* (1 + 1e-7), f), 1e-7; rtol = 1e-6)
        @test check(zeros(3), zeros(3)) == 0.0
        @test !solver.has_warned
        residual = @test_logs (:warn, r"rigid body motion") check(f .* 1.01, f)
        @test isapprox(residual, 0.01; rtol = 1e-10)
        @test_logs min_level = Base.CoreLogging.Warn check(f .* 1.01, f)
        solver = EasySIMP.Optimization.LinearSolver(:cholesky)
        @test_logs (:warn, r"rigid body motion") check(fill(NaN, 3), f)
    end

    @testset "Volume with the density filter" begin
        # The bisection computes the volume of the filtered densities by a scalar product. The
        # filter itself has to give the same volume, so the volume of the filtered result is the
        # target within the tolerance of the bisection, 1e-9 of the total volume. The elements
        # of the two meshes have different volumes and some of them are solid, so the filter
        # does not keep the volume of the design densities.
        for shape in (Hexahedron, Tetrahedron)
            grid = generate_grid(shape, (8, 4, 4))
            transform_coordinates!(grid, x -> Vec(x[1] + 0.3 * x[1]^2, x[2], x[3] * (1.5 + x[1])))
            volumes = calculate_element_volumes(grid, create_volume_quadrature(grid))
            total, n_elements = sum(volumes), getncells(grid)
            cache = redirect_stdout(() -> create_filter_cache(grid, 2.0, volumes), devnull)
            solid = collect(1:9:n_elements)
            to_design(values) = apply_density_filter_chain_rule_cached!(
                zeros(n_elements), cache, values; solid_elements = solid)

            start = fill(0.4, n_elements)
            start[solid] .= 1.0
            sensitivities = to_design([-(1.5 + sin(1.7 * i)) * volumes[i] for i = 1:n_elements])
            updated, _ = optimality_criteria_update(
                start, sensitivities, to_design(volumes ./ total), 0.4, total, volumes, 0.2, 0.5;
                use_density_filter = true, solid_elements = solid)
            physical = apply_density_filter_cached!(
                zeros(n_elements), cache, updated; solid_elements = solid)
            @test abs(dot(physical, volumes) - 0.4 * total) < 1.01e-9 * total
            @test abs(dot(updated, volumes) - 0.4 * total) > 1e-4 * total
        end
    end

    @testset "Solver with a typo" begin
        # Only two names are solvers. Any other name stops the run before the first iteration.
        @test OptimizationParameters().solver == :cholesky
        @test_throws ErrorException optimize_beam(
            (4, 2, 2),
            1.0,
            1,
            [0.0, -1.0, 0.0];
            solver = :cholesky_mets,
        )
        @test EasySIMP.Optimization.check_solver(:cholesky_metis) === nothing
    end

    @testset "Supports of the examples 02 and 03" begin
        # The supports must prevent the 6 rigid body motions. Otherwise the stiffness matrix is
        # singular, and it depends on the round-off error whether the solver stops. The test
        # therefore counts the motions. Each column of the matrix is one supported dof, with its
        # displacement in the 6 motions. A combination of the motions that moves no supported
        # dof is free, so without a free motion the rank is exactly 6. The scripts themselves
        # run here for 2 iterations only.
        for name in ("02_sliding_support", "03_with_acceleration")
            path = joinpath(@__DIR__, "Examples", "$name.jl")
            script = replace(read(path, String), r"max_iterations = \d+" => "max_iterations = 2")
            example = Module()
            mktempdir() do directory
                cd(directory) do
                    redirect_stdout(() -> include_string(example, script, path), devnull)
                end
            end
            value(variable) = Base.invokelatest(getfield, example, variable)
            @test value(:results).iterations == 2

            # Direction and node of each dof
            supported_dofs = Set{Int}()
            for handler in (:ch_sliding, :ch_support, :ch_z_fix)
                union!(supported_dofs, value(handler).prescribed_dofs)
            end
            motions = Vector{Float64}[]
            for (node, dofs) in get_node_dofs(value(:dh)), direction = 1:3
                dofs[direction] in supported_dofs || continue
                x = value(:grid).nodes[node].x
                translation = [Float64(direction == i) for i = 1:3]
                rotation = [cross(Vec{3}(i -> Float64(i == axis)), x)[direction] for axis = 1:3]
                push!(motions, vcat(translation, rotation))
            end
            @test length(motions) == 105 + 1 + 21
            @test rank(reduce(hcat, motions)) == 6
        end
    end

    @testset "Point load: nodes without an element" begin
        # A node without an element has no dofs. GMSH stores such nodes, for example the center
        # of an arc. The force is divided among the other nodes, so the force vector is the same
        # as without this node, and the total force is 1 N.
        mesh = generate_grid(Hexahedron, (3, 2, 2))
        extra_node = Node(Vec((1.0, 0.1, 0.1)))
        mesh = Grid(mesh.cells, vcat(mesh.nodes, [extra_node]))
        mesh_dh, _ = redirect_stdout(() -> setup_problem(mesh), devnull)
        selected_nodes = select_nodes(mesh, x -> x[1] > 1 - 1e-6)
        @test getnnodes(mesh) in selected_nodes
        element_nodes = setdiff(selected_nodes, getnnodes(mesh))

        expected = zeros(ndofs(mesh_dh))
        @test_logs apply_force!(expected, mesh_dh, element_nodes, [0.0, -1.0, 0.0])
        force = zeros(ndofs(mesh_dh))
        @test_logs (:warn, r"1 of 10 nodes") apply_force!(
            force,
            mesh_dh,
            selected_nodes,
            [0.0, -1.0, 0.0],
        )
        @test force == expected
        @test isapprox(sum(force), -1.0; atol = 1e-12)

        # Without a node of an element, there is nothing to load
        no_element = [getnnodes(mesh)]
        @test_throws ErrorException apply_force!(force, mesh_dh, no_element, [0.0, -1.0, 0.0])
    end

    @testset "VTU import: coordinates and element types" begin
        # Each file is written from a known mesh of 3 × 2 × 2 hexahedra with the edge 1 mm, so
        # the imported elements, nodes and sets are known exactly. All coordinates are small
        # whole numbers, which Float32 stores without an error.
        mesh = generate_grid(Hexahedron, (3, 2, 2), Vec((0.0, 0.0, 0.0)), Vec((3.0, 2.0, 2.0)))
        coordinates = reduce(hcat, [collect(node.x) for node in mesh.nodes])
        hexahedra =
            [MeshCell(VTKCellTypes.VTK_HEXAHEDRON, collect(cell.nodes)) for cell in mesh.cells]
        surface = [
            MeshCell(VTKCellTypes.VTK_QUAD, collect(Ferrite.facets(cell)[1])) for
            cell in mesh.cells[1:4]
        ]
        # The corner of an element as a tetrahedron, and one half of it as a wedge
        tetrahedron = MeshCell(VTKCellTypes.VTK_TETRA, collect(mesh.cells[12].nodes[[1, 2, 4, 5]]))
        wedge =
            MeshCell(VTKCellTypes.VTK_WEDGE, collect(mesh.cells[12].nodes[[1, 2, 4, 5, 6, 8]]))

        # Write the elements to a VTU file and import it
        function import_elements(elements; number_type = Float64, entity_ids = Int[])
            return mktempdir() do directory
                path = joinpath(directory, "mesh")
                vtk_grid(path, number_type.(coordinates), elements) do vtk
                    isempty(entity_ids) || (vtk["CellEntityIds"] = entity_ids)
                end
                redirect_stdout(() -> import_mesh(path * ".vtu"), devnull)
            end
        end

        # Coordinates in Float32: the grid is the same as with Float64
        for number_type in (Float64, Float32)
            imported = @test_logs import_elements(hexahedra; number_type = number_type)
            @test imported.cells == mesh.cells
            @test imported.nodes == mesh.nodes
            @test eltype(imported.nodes[1].x) == Float64
        end

        # Surface elements in front of the volume elements: only the hexahedra form the grid, and
        # the numbers in the cell sets are the numbers in the grid
        entity_ids = vcat(fill(7, 4), fill(1, 5), fill(2, 7))
        imported = @test_logs (:warn, r"4 elements of a lower dimension") import_elements(
            vcat(surface, hexahedra);
            entity_ids = entity_ids,
        )
        @test imported.cells == mesh.cells
        @test sort(collect(keys(imported.cellsets))) == ["cellset_1", "cellset_2"]
        @test sort(collect(getcellset(imported, "cellset_1"))) == 1:5
        @test sort(collect(getcellset(imported, "cellset_2"))) == 6:12

        # Two types of volume elements, and a type that the package does not have
        @test_throws r"VTK types 10, 12" import_elements(vcat(hexahedra[1:11], [tetrahedron]))
        @test_throws r"VTK types 12, 13" import_elements(vcat(hexahedra[1:11], [wedge]))
        @test_throws r"VTK types 13" import_elements([wedge])
    end

    @testset "GMSH import: check of the element types" begin
        # The check accepts a grid of one type and refuses two types and wedges
        check_cell_types = EasySIMP.MeshImport.check_cell_types
        mesh = generate_grid(Hexahedron, (2, 1, 1))
        corner = Tetrahedron(mesh.cells[2].nodes[[1, 2, 4, 5]])
        @test check_cell_types(mesh) === nothing
        @test check_cell_types(generate_grid(Tetrahedron, (1, 1, 1))) === nothing
        mixed_cells = Ferrite.AbstractCell[mesh.cells[1], corner]
        @test_throws r"Hexahedron, Tetrahedron" check_cell_types(Grid(mixed_cells, mesh.nodes))
        @test_throws r"Wedge" check_cell_types(generate_grid(Wedge, (1, 1, 1)))
    end

    @testset "File names of the tolerance checkpoints" begin
        # Whole percents have two digits. Each of the other values has its own name.
        labels = EasySIMP.Optimization.checkpoint_label.([0.16, 0.05, 0.01, 0.015, 0.005, 0.001])
        @test labels == ["16", "05", "01", "1_5", "0_5", "0_1"]
    end

    @testset "Version and docstrings" begin
        # The constant follows Project.toml. Every exported name has a docstring, Julia lists the
        # names without one since the version 1.11.
        project = TOML.parsefile(joinpath(@__DIR__, "..", "Project.toml"))
        @test EasySIMP.VERSION == VersionNumber(project["version"])
        if isdefined(Docs, :undocumented_names)
            @test isempty(Docs.undocumented_names(EasySIMP))
        end
    end
end
