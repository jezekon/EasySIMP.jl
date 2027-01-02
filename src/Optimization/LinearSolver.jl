"""
LinearSolver.jl - Solution of K u = f in every iteration of SIMP topology optimization

Every solver here is a sparse Cholesky factorization K = L Lᵀ from the library CHOLMOD. The
solvers differ in the order in which the unknowns are factorized. The order changes the number of
entries in L, so it changes the time and the memory. The displacements are the same up to
round-off error.

AMD takes first the unknowns with the fewest neighbors. METIS cuts the mesh into two halves again
and again and puts the unknowns on the cuts to the end.

The residual ‖f − K u‖ / ‖f‖ checks every solution. CHOLMOD can factorize a stiffness matrix that is
singular, for example with a free rigid body motion, and the displacements are then wrong.
"""

using LinearAlgebra
using SparseArrays

# Largest relative residual without a warning. Correct models have 1e-13 to 1e-11 (the gripper, the
# GE bracket and beams), and beams with a load along a free rigid body motion have 0.9 and more.
# The limit is far from both, so its exact value does not matter.
const RESIDUAL_LIMIT = 1e-6

# =============================================================================
# SOLVER OF ONE RUN
# =============================================================================

"""
    LinearSolver(name)

Solver of K u = f for one run of `simp_optimize`. The matrices of one run must have the same
pattern of entries, because `:cholesky_metis` finds the order of the unknowns only once.

# Fields
- `name`: `:cholesky` or `:cholesky_metis`, see `solver` in `?OptimizationParameters`
- `factor`: Factorization with the order of the unknowns that `:cholesky_metis` keeps. It is
  `nothing` before the first solution, and always with `:cholesky`
- `has_warned`: Whether this run already gave the warning about the residual
"""
mutable struct LinearSolver
    name::Symbol  # :cholesky or :cholesky_metis
    factor::Union{Nothing,SparseArrays.CHOLMOD.Factor{Float64}}  # Kept order and factor L
    has_warned::Bool  # The warning about the residual comes once per run

    function LinearSolver(name::Symbol)
        check_solver(name)
        return new(name, nothing, false)
    end
end

"""
    check_solver(solver)

Check the solver of `simp_optimize`. Every name other than `:cholesky` and `:cholesky_metis`
gives an error.

# Arguments
- `solver`: Solver from the `OptimizationParameters`

# Returns
- `nothing`
"""
function check_solver(solver)
    # Only the solvers of the package
    if !(solver in (:cholesky, :cholesky_metis))
        error("solver is :$solver, but it must be :cholesky or :cholesky_metis")
    end
    return nothing
end

# =============================================================================
# SOLUTION
# =============================================================================

"""
    solve_linear_system!(u, K, f, linear_solver)

Solve K u = f. A matrix that is not positive definite gives a `PosDefException`.
1. `:cholesky` finds the order of the unknowns by AMD and factorizes K.
2. `:cholesky_metis` finds the order in the first call. CHOLMOD tries AMD first. When the
   factorization is large enough, it also tries METIS and takes the order with fewer entries in L
   (Chen et al. 2008, Section 2.2). Each call then factorizes K in this order.

# Arguments
- `u`: Displacement vector (modified in-place)
- `K`: Stiffness matrix with the boundary conditions. Only its lower triangle is used
- `f`: Load vector with the boundary conditions
- `linear_solver`: `LinearSolver` of this run (modified by `:cholesky_metis`)

# Returns
- `u` (modified in-place)
"""
function solve_linear_system!(u, K, f, linear_solver::LinearSolver)
    # Symmetric wrapper for CHOLMOD compatibility
    K_symmetric = Symmetric(K, :L)

    # 1. Order from AMD, found again in each call
    if linear_solver.name == :cholesky
        u .= cholesky(K_symmetric) \ f
        return u
    end

    # 2. Order from METIS or AMD, found once. `symbolic` is not a public function of Julia, but
    # the public `cholesky` has no option for METIS.
    if linear_solver.factor === nothing
        linear_solver.factor = SparseArrays.CHOLMOD.symbolic(
            SparseArrays.CHOLMOD.Sparse(K_symmetric);
            nested_dissection = true,
        )
    end
    cholesky!(linear_solver.factor, K_symmetric)
    u .= linear_solver.factor \ f
    return u
end

"""
    check_residual!(linear_solver, K_u, f) -> Float64

Check the solution of K u = f by its relative residual ‖f − K u‖ / ‖f‖. A residual above
`RESIDUAL_LIMIT` gives a warning, once per run.

# Arguments
- `linear_solver`: `LinearSolver` of this run (modified by the warning)
- `K_u`: Product of the stiffness matrix and the solution
- `f`: Load vector with the boundary conditions

# Returns
- Relative residual, 0 without a load
"""
function check_residual!(linear_solver::LinearSolver, K_u, f)
    # Without a load, the solution is zero and there is nothing to compare with
    load = norm(f)
    load == 0.0 && return 0.0
    residual = norm(f .- K_u) / load

    # The negated condition is true for NaN too
    if !(residual <= RESIDUAL_LIMIT) && !linear_solver.has_warned
        linear_solver.has_warned = true
        @warn "The solution of K u = f is not accurate: ‖f − K u‖ / ‖f‖ is $residual, the limit " *
              "is $RESIDUAL_LIMIT. Check the supports, they must prevent every rigid body motion."
    end
    return residual
end
