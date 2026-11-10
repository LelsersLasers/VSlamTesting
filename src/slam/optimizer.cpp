#include "slam/optimizer.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <utility>

#include <Eigen/OrderingMethods>
#include <Eigen/SparseCholesky>
#include <Eigen/SparseQR>

namespace slam {

namespace {

// Returns a copy of hessian with Marquardt diagonal damping $H_\lambda = H + \lambda\,\text{diag}(\max(d_{\min}, H_{ii}))$
// added in place without altering the compressed sparsity pattern.
[[nodiscard]] Eigen::SparseMatrix<double> build_damped_hessian(
    const Eigen::SparseMatrix<double>& hessian,
    double lambda,
    double diag_floor
) {
    Eigen::SparseMatrix<double> damped = hessian;
    for (Eigen::Index col = 0; col < damped.outerSize(); ++col) {
        for (Eigen::SparseMatrix<double>::InnerIterator it(damped, col); it; ++it) {
            if (it.row() == col) {
                it.valueRef() += lambda * std::max(diag_floor, it.value());
                break;
            }
        }
    }
    return damped;
}

// Adds a uniform Tikhonov floor $\epsilon I$ to the existing diagonal entries of hessian.
[[nodiscard]] Eigen::SparseMatrix<double> add_diagonal_floor(
    const Eigen::SparseMatrix<double>& hessian,
    double reg_floor
) {
    Eigen::SparseMatrix<double> reg = hessian;
    for (Eigen::Index col = 0; col < reg.outerSize(); ++col) {
        for (Eigen::SparseMatrix<double>::InnerIterator it(reg, col); it; ++it) {
            if (it.row() == col) {
                it.valueRef() += reg_floor;
                break;
            }
        }
    }
    return reg;
}

// Solves $A \Delta\mathbf{x} = \mathbf{rhs}$ using a pre-analyzed SimplicialLDLT solver
// (whose analyzePattern was called on a matrix with identical CSC sparsity structure),
// falling back to rank-revealing SparseQR if LDLT encounters numerical indefiniteness.
[[nodiscard]] std::optional<Eigen::VectorXd> solve_preanalyzed_sparse_system(
    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>>& ldlt,
    const Eigen::SparseMatrix<double>& matrix,
    const Eigen::VectorXd& rhs
) {
    ldlt.factorize(matrix);
    if (ldlt.info() == Eigen::Success) {
        Eigen::VectorXd sol = ldlt.solve(rhs);
        if (sol.allFinite()) {
            return sol;
        }
    }

    Eigen::SparseQR<Eigen::SparseMatrix<double>, Eigen::COLAMDOrdering<int32_t>> qr;
    qr.compute(matrix);
    if (qr.info() != Eigen::Success) {
        return std::nullopt;
    }
    Eigen::VectorXd fallback_sol = qr.solve(rhs);
    if (!fallback_sol.allFinite()) {
        return std::nullopt;
    }
    return fallback_sol;
}

[[nodiscard]] OptimizationSummary run_gauss_newton(
    const FactorGraph& graph,
    State& state,
    const OptimizerConfig& config
) {
    OptimizationSummary summary;

    for (uint32_t iter = 0; iter < config.max_iterations; ++iter) {
        const LinearizedSystem sys = assemble_linear_system(graph, state);
        if (iter == 0) {
            summary.initial_cost = sys.cost;
        }
        summary.final_cost = sys.cost;
        summary.final_gradient_inf_norm =
            sys.gradient.size() > 0 ? sys.gradient.lpNorm<Eigen::Infinity>() : 0.0;

        if (summary.final_gradient_inf_norm <= config.gradient_inf_tol) {
            summary.status = OptimizationStatus::ConvergedGradient;
            return summary;
        }

        const Eigen::SparseMatrix<double> reg_h =
            add_diagonal_floor(sys.hessian, config.gauss_newton_reg_floor);
        Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt;
        ldlt.analyzePattern(reg_h);
        const std::optional<Eigen::VectorXd> step =
            solve_preanalyzed_sparse_system(ldlt, reg_h, -sys.gradient);
        if (!step.has_value()) {
            summary.status = OptimizationStatus::LinearSolverFailure;
            return summary;
        }

        ++summary.iterations;
        summary.final_step_norm = step->norm();
        if (summary.final_step_norm <= config.step_norm_tol) {
            summary.status = OptimizationStatus::ConvergedStepNorm;
            return summary;
        }

        apply_state_increment(state, sys.layout, *step);
        ++summary.accepted_steps;

        const double updated_cost = graph.evaluate_cost(state);
        const double rel_change =
            std::abs(sys.cost - updated_cost) / std::max(1.0, sys.cost);
        summary.final_cost = updated_cost;
        if (rel_change <= config.relative_cost_tol) {
            summary.status = OptimizationStatus::ConvergedRelativeCost;
            return summary;
        }
    }

    summary.status = OptimizationStatus::MaxIterationsReached;
    return summary;
}

[[nodiscard]] OptimizationSummary run_levenberg_marquardt(
    const FactorGraph& graph,
    State& state,
    const OptimizerConfig& config
) {
    OptimizationSummary summary;

    double lambda = std::clamp(config.initial_lambda, config.min_lambda, config.max_lambda);
    double nu = 2.0;

    for (uint32_t iter = 0; iter < config.max_iterations; ++iter) {
        const LinearizedSystem sys = assemble_linear_system(graph, state);
        if (iter == 0) {
            summary.initial_cost = sys.cost;
        }
        summary.final_cost = sys.cost;
        summary.final_gradient_inf_norm =
            sys.gradient.size() > 0 ? sys.gradient.lpNorm<Eigen::Infinity>() : 0.0;

        if (summary.final_gradient_inf_norm <= config.gradient_inf_tol) {
            summary.status = OptimizationStatus::ConvergedGradient;
            return summary;
        }

        // Analyze the symbolic Cholesky elimination tree for this outer iteration's Hessian pattern;
        // all inner LM trials only shift existing diagonal entries in-place.
        Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt;
        ldlt.analyzePattern(sys.hessian);

        bool step_accepted = false;
        for (uint32_t trial = 0; trial < config.max_lm_trials; ++trial) {
            const Eigen::SparseMatrix<double> damped_h = build_damped_hessian(
                sys.hessian,
                lambda,
                config.diagonal_damping_floor
            );
            const std::optional<Eigen::VectorXd> step =
                solve_preanalyzed_sparse_system(ldlt, damped_h, -sys.gradient);
            if (!step.has_value()) {
                lambda = std::min(config.max_lambda, lambda * nu);
                nu *= 2.0;
                continue;
            }

            summary.final_step_norm = step->norm();
            if (summary.final_step_norm <= config.step_norm_tol) {
                ++summary.iterations;
                summary.status = OptimizationStatus::ConvergedStepNorm;
                return summary;
            }

            State candidate = state;
            apply_state_increment(candidate, sys.layout, *step);
            const double candidate_cost = graph.evaluate_cost(candidate);

            // Quadratic model decrease $\Delta m = -\Delta\mathbf{x}^\top \mathbf{g} - \frac{1}{2}\Delta\mathbf{x}^\top H \Delta\mathbf{x}$.
            const double model_decrease =
                -step->dot(sys.gradient) - 0.5 * step->dot(sys.hessian * (*step));
            const double actual_decrease = sys.cost - candidate_cost;

            if (actual_decrease > 0.0 && model_decrease > 0.0) {
                const double gain_ratio = actual_decrease / model_decrease;
                const double shrink =
                    std::max(1.0 / 3.0, 1.0 - std::pow(2.0 * gain_ratio - 1.0, 3));
                lambda = std::clamp(lambda * shrink, config.min_lambda, config.max_lambda);
                nu = 2.0;

                state = std::move(candidate);
                summary.final_cost = candidate_cost;
                ++summary.iterations;
                ++summary.accepted_steps;
                step_accepted = true;

                const double rel_decrease = actual_decrease / std::max(1.0, sys.cost);
                if (rel_decrease <= config.relative_cost_tol) {
                    summary.status = OptimizationStatus::ConvergedRelativeCost;
                    return summary;
                }
                break;
            }

            lambda = std::min(config.max_lambda, lambda * nu);
            nu *= 2.0;
            if (lambda >= config.max_lambda) {
                break;
            }
        }

        if (!step_accepted) {
            ++summary.iterations;
            summary.status = (summary.accepted_steps > 0)
                ? OptimizationStatus::ConvergedRelativeCost
                : OptimizationStatus::LinearSolverFailure;
            return summary;
        }
    }

    summary.status = OptimizationStatus::MaxIterationsReached;
    return summary;
}

} // namespace

const char* optimization_status_to_label(OptimizationStatus status) noexcept {
    switch (status) {
        case OptimizationStatus::ConvergedStepNorm:
            return "CONV_STEP";
        case OptimizationStatus::ConvergedRelativeCost:
            return "CONV_COST";
        case OptimizationStatus::ConvergedGradient:
            return "CONV_GRAD";
        case OptimizationStatus::MaxIterationsReached:
            return "MAX_ITERS";
        case OptimizationStatus::TrivialGraph:
            return "TRIVIAL";
        case OptimizationStatus::LinearSolverFailure:
            return "SOLVER_FAIL";
    }
    return "TRIVIAL";
}

OptimizationSummary optimize(
    const FactorGraph& graph,
    State& state,
    const OptimizerConfig& config
) {
    if (graph.empty() || state.empty()) {
        const double cost = graph.evaluate_cost(state);
        return OptimizationSummary{
            .status = OptimizationStatus::TrivialGraph,
            .iterations = 0,
            .accepted_steps = 0,
            .initial_cost = cost,
            .final_cost = cost,
            .final_gradient_inf_norm = 0.0,
            .final_step_norm = 0.0
        };
    }

    if (config.method == SolverMethod::GaussNewton) {
        return run_gauss_newton(graph, state, config);
    }
    return run_levenberg_marquardt(graph, state, config);
}

} // namespace slam
