# src/EasySIMP.jl
"""
EasySIMP.jl - SIMP Topology Optimization Package

A Julia package for Solid Isotropic Material with Penalization (SIMP)
topology optimization based on Ferrite.jl finite element framework.

Main features:
- SIMP material interpolation with OC method
- KD-tree accelerated filtering with sensitivity and density filter types (O(n log n) instead of O(n²))
- Memory-optimized assembly with matrix reuse
- Support for point loads, surface traction and body forces
- VTU export for ParaView visualization
"""
module EasySIMP

# Version of the package, read from Project.toml. A change of this file compiles the package
# again, otherwise the constant would keep the old version.
include_dependency("../Project.toml")
const VERSION = pkgversion(@__MODULE__)

# Core dependencies
using Ferrite
using WriteVTK
using LinearAlgebra
using SparseArrays

# Include core modules
include("Utils/Utils.jl")
using .Utils

include("MeshImport/MeshImport.jl")
using .MeshImport

include("FiniteElementAnalysis/FiniteElementAnalysis.jl")
using .FiniteElementAnalysis

include("PostProcessing/PostProcessing.jl")
using .PostProcessing

include("Optimization/Optimization.jl")
using .Optimization

# =============================================================================
# EXPORTS
# =============================================================================

# Mesh import
export import_mesh

# FEM setup and material
export setup_problem, create_simp_material_model, assemble_stiffness_matrix_simp!

# Boundary conditions
export create_constraint_handler

# Force application
export apply_force!, apply_surface_traction!, get_boundary_facets

# Node selection
export select_nodes,
    select_nodes_by_plane,
    select_nodes_by_circle, select_nodes_by_cylinder, select_nodes_by_arc

# Element selection
export select_elements

# Optimization
export OptimizationParameters, simp_optimize

# Load condition types
export AbstractLoadCondition, PointLoad, SurfaceTractionLoad

# Filter cache (for advanced users)
export FilterCache, create_filter_cache

# Post-processing
export export_results_vtu, create_results_data, export_boundary_conditions

# Utilities
export calculate_volume, print_info, print_success, print_warning, print_error, print_data

end # module EasySIMP
