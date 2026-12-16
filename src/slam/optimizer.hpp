#pragma once

#include <cstdint>

#include "slam/factor_graph.hpp"
#include "slam/state.hpp"

namespace slam {

// Nonlinear least-squares optimization method.
enum class SolverMethod : uint8_t {
    GaussNewton = 0,
    LevenbergMarquardt = 1
};

// Termination status returned by the sparse nonlinear optimizer.
enum class OptimizationStatus : uint8_t {
    ConvergedStepNorm = 0,
    ConvergedRelativeCost = 1,
    ConvergedGradient = 2,
    MaxIterationsReached = 3,
    TrivialGraph = 4,
    LinearSolverFailure = 5,
    TrustRegionStalled = 6
};

// Tunable convergence tolerances and Levenberg-Marquardt trust-region parameters.
struct OptimizerConfig {
    SolverMethod method{SolverMethod::LevenbergMarquardt};
    uint32_t max_iterations{20};
    uint32_t max_lm_trials{10};

    double gradient_inf_tol{1.0e-7};
    double step_norm_tol{1.0e-6};
    double relative_cost_tol{1.0e-7};

    double initial_lambda{1.0e-3};
    double min_lambda{1.0e-9};
    double max_lambda{1.0e7};
    double diagonal_damping_floor{1.0e-6};
    double gauss_newton_reg_floor{1.0e-10};
    double lm_initial_nu{2.0};
    double lm_nu_growth_factor{2.0};
    double lm_min_shrink_factor{1.0 / 3.0};
    double lm_inflated_lambda_factor{100.0};
};

// Diagnostic summary of a FactorGraph optimization run.
struct OptimizationSummary {
    OptimizationStatus status{OptimizationStatus::TrivialGraph};
    uint32_t iterations{0};
    uint32_t accepted_steps{0};
    double initial_cost{0.0};
    double final_cost{0.0};
    double final_gradient_inf_norm{0.0};
    double final_step_norm{0.0};

    [[nodiscard]] constexpr bool succeeded() const noexcept {
        return this->status != OptimizationStatus::LinearSolverFailure;
    }
};

// Maps an OptimizationStatus enum value to a short human-readable diagnostic label.
[[nodiscard]] const char* optimization_status_to_label(
    OptimizationStatus status
) noexcept;

// Optimizes state in place to minimize the robustified nonlinear least-squares cost of graph.
// When final_linearization is non-null, populates it with the normal equations assembled at the returned state.
[[nodiscard]] OptimizationSummary optimize(
    const FactorGraph& graph,
    State& state,
    const OptimizerConfig& config = {},
    LinearizedSystem* final_linearization = nullptr
);

} // namespace slam
