#include "slam/optimizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <optional>
#include <utility>
#include <vector>

#include <Eigen/OrderingMethods>
#include <Eigen/SparseCholesky>
#include <Eigen/SparseQR>

namespace slam {

namespace {

using SparsePatternIndex = Eigen::SparseMatrix<double>::StorageIndex;

// Tracks the CSC sparsity structure analyzed by SimplicialLDLT so outer iterations reuse the symbolic
// elimination tree whenever the Hessian's compressed pattern is unchanged.
struct AnalyzedPatternCache {
    Eigen::Index cols{-1};
    std::vector<SparsePatternIndex> outer_indices{};
    std::vector<SparsePatternIndex> inner_indices{};

    [[nodiscard]] bool matches(const Eigen::SparseMatrix<double>& mat) const noexcept {
        if (this->cols != mat.cols()) {
            return false;
        }
        const auto outer_len = static_cast<size_t>(mat.cols() + 1);
        const auto nnz = static_cast<size_t>(mat.nonZeros());
        if (this->outer_indices.size() != outer_len || this->inner_indices.size() != nnz) {
            return false;
        }
        return std::memcmp(
                   this->outer_indices.data(),
                   mat.outerIndexPtr(),
                   outer_len * sizeof(SparsePatternIndex)
               ) == 0 &&
               std::memcmp(
                   this->inner_indices.data(),
                   mat.innerIndexPtr(),
                   nnz * sizeof(SparsePatternIndex)
               ) == 0;
    }

    void record(const Eigen::SparseMatrix<double>& mat) {
        this->cols = mat.cols();
        const auto outer_len = static_cast<size_t>(mat.cols() + 1);
        const auto nnz = static_cast<size_t>(mat.nonZeros());
        this->outer_indices.assign(mat.outerIndexPtr(), mat.outerIndexPtr() + outer_len);
        this->inner_indices.assign(mat.innerIndexPtr(), mat.innerIndexPtr() + nnz);
    }
};

// Returns a copy of hessian with Marquardt diagonal damping $H_\lambda = H + \text{diag}(\mathbf{d}_\lambda)$,
// where $d_{\lambda,i} = \lambda \max(d_{\min}, H_{ii})$, without altering the compressed sparsity pattern.
[[nodiscard]] Eigen::SparseMatrix<double> build_damped_hessian(
    const Eigen::SparseMatrix<double>& hessian,
    double lambda,
    double diag_floor,
    Eigen::VectorXd& damping_diag
) {
    Eigen::SparseMatrix<double> damped = hessian;
    damping_diag.setZero(damped.cols());
    for (Eigen::Index col = 0; col < damped.outerSize(); ++col) {
        for (Eigen::SparseMatrix<double>::InnerIterator it(damped, col); it; ++it) {
            if (it.row() == col) {
                const double d_col = lambda * std::max(diag_floor, it.value());
                damping_diag(col) = d_col;
                it.valueRef() += d_col;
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

// Solves $A \Delta\mathbf{x} = \mathbf{rhs}$ using a pre-analyzed SimplicialLDLT solver,
// falling back to rank-revealing SparseQR if LDLT encounters numerical indefiniteness.
[[nodiscard]] std::optional<Eigen::VectorXd> solve_preanalyzed_sparse_system(
    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>>& ldlt,
    const Eigen::SparseMatrix<double>& matrix,
    const Eigen::VectorXd& rhs
) {
    ldlt.factorize(matrix);
    if (ldlt.info() == Eigen::Success &&
        (ldlt.vectorD().array() > 1.0e-15).all()) {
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
    const OptimizerConfig& config,
    LinearizedSystem* final_linearization
) {
    OptimizationSummary summary;
    auto ldlt = std::make_shared<Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>>>();
    AnalyzedPatternCache pattern_cache;

    auto publish_final_system = [&](LinearizedSystem&& sys) {
        if (final_linearization != nullptr) {
            if (pattern_cache.matches(sys.hessian)) {
                sys.analyzed_ldlt = ldlt;
            }
            *final_linearization = std::move(sys);
        }
    };

    for (uint32_t iter = 0; iter < config.max_iterations; ++iter) {
        LinearizedSystem sys = assemble_linear_system(graph, state);
        if (iter == 0) {
            summary.initial_cost = sys.cost;
        }
        summary.final_cost = sys.cost;
        summary.final_gradient_inf_norm =
            sys.gradient.size() > 0 ? sys.gradient.lpNorm<Eigen::Infinity>() : 0.0;

        if (summary.final_gradient_inf_norm <= config.gradient_inf_tol) {
            summary.status = OptimizationStatus::ConvergedGradient;
            publish_final_system(std::move(sys));
            return summary;
        }

        const Eigen::SparseMatrix<double> reg_h =
            add_diagonal_floor(sys.hessian, config.gauss_newton_reg_floor);
        if (!pattern_cache.matches(reg_h)) {
            ldlt->analyzePattern(reg_h);
            pattern_cache.record(reg_h);
        }
        const std::optional<Eigen::VectorXd> step =
            solve_preanalyzed_sparse_system(*ldlt, reg_h, -sys.gradient);
        if (!step.has_value()) {
            summary.status = OptimizationStatus::LinearSolverFailure;
            publish_final_system(std::move(sys));
            return summary;
        }

        ++summary.iterations;
        summary.final_step_norm = step->norm();
        if (summary.final_step_norm <= config.step_norm_tol) {
            summary.status = OptimizationStatus::ConvergedStepNorm;
            publish_final_system(std::move(sys));
            return summary;
        }

        apply_state_increment(state, sys.layout, *step);
        ++summary.accepted_steps;

        const double updated_cost = graph.evaluate_cost(state);
        const double decrease = sys.cost - updated_cost;
        const double rel_change = decrease / std::max(1.0, sys.cost);
        summary.final_cost = updated_cost;
        if (decrease >= 0.0 && rel_change <= config.relative_cost_tol) {
            summary.status = OptimizationStatus::ConvergedRelativeCost;
            LinearizedSystem final_sys = assemble_linear_system(graph, state);
            summary.final_cost = final_sys.cost;
            summary.final_gradient_inf_norm =
                final_sys.gradient.size() > 0 ? final_sys.gradient.lpNorm<Eigen::Infinity>() : 0.0;
            publish_final_system(std::move(final_sys));
            return summary;
        }
    }

    summary.status = OptimizationStatus::MaxIterationsReached;
    LinearizedSystem final_sys = assemble_linear_system(graph, state);
    summary.final_cost = final_sys.cost;
    summary.final_gradient_inf_norm =
        final_sys.gradient.size() > 0 ? final_sys.gradient.lpNorm<Eigen::Infinity>() : 0.0;
    publish_final_system(std::move(final_sys));
    return summary;
}

[[nodiscard]] OptimizationSummary run_levenberg_marquardt(
    const FactorGraph& graph,
    State& state,
    const OptimizerConfig& config,
    LinearizedSystem* final_linearization
) {
    OptimizationSummary summary;
    auto ldlt = std::make_shared<Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>>>();
    AnalyzedPatternCache pattern_cache;
    Eigen::VectorXd damping_diag;

    auto publish_final_system = [&](LinearizedSystem&& sys) {
        if (final_linearization != nullptr) {
            if (pattern_cache.matches(sys.hessian)) {
                sys.analyzed_ldlt = ldlt;
            }
            *final_linearization = std::move(sys);
        }
    };

    double lambda = std::clamp(config.initial_lambda, config.min_lambda, config.max_lambda);
    const double initial_nu = std::max(1.1, config.lm_initial_nu);
    const double nu_growth = std::max(1.1, config.lm_nu_growth_factor);
    const double min_shrink = std::clamp(config.lm_min_shrink_factor, 0.05, 0.95);
    double nu = initial_nu;

    for (uint32_t iter = 0; iter < config.max_iterations; ++iter) {
        LinearizedSystem sys = assemble_linear_system(graph, state);
        if (iter == 0) {
            summary.initial_cost = sys.cost;
        }
        summary.final_cost = sys.cost;
        summary.final_gradient_inf_norm =
            sys.gradient.size() > 0 ? sys.gradient.lpNorm<Eigen::Infinity>() : 0.0;

        if (summary.final_gradient_inf_norm <= config.gradient_inf_tol) {
            summary.status = OptimizationStatus::ConvergedGradient;
            publish_final_system(std::move(sys));
            return summary;
        }

        // Reuse symbolic Cholesky elimination tree across outer and inner iterations whenever sparsity matches.
        if (!pattern_cache.matches(sys.hessian)) {
            ldlt->analyzePattern(sys.hessian);
            pattern_cache.record(sys.hessian);
        }

        bool step_accepted = false;
        bool any_linear_solve_succeeded = false;
        for (uint32_t trial = 0; trial < config.max_lm_trials; ++trial) {
            const Eigen::SparseMatrix<double> damped_h = build_damped_hessian(
                sys.hessian,
                lambda,
                config.diagonal_damping_floor,
                damping_diag
            );
            const std::optional<Eigen::VectorXd> step =
                solve_preanalyzed_sparse_system(*ldlt, damped_h, -sys.gradient);
            if (!step.has_value()) {
                lambda = std::min(config.max_lambda, lambda * nu);
                nu *= nu_growth;
                continue;
            }
            any_linear_solve_succeeded = true;

            summary.final_step_norm = step->norm();
            if (summary.final_step_norm <= config.step_norm_tol) {
                const bool lambda_not_inflated =
                    (lambda <= config.initial_lambda * config.lm_inflated_lambda_factor) ||
                    (summary.final_gradient_inf_norm <= config.gradient_inf_tol);
                if (trial == 0 && lambda_not_inflated) {
                    ++summary.iterations;
                    summary.status = OptimizationStatus::ConvergedStepNorm;
                    publish_final_system(std::move(sys));
                    return summary;
                }
                // Step norm shrank only because lambda inflated across rejected trials at this state.
                break;
            }

            State candidate = state;
            apply_state_increment(candidate, sys.layout, *step);
            const double candidate_cost = graph.evaluate_cost(candidate);

            // Exact damped trust-region quadratic model decrease:
            // $\Delta m = \frac{1}{2} \Delta\mathbf{x}^\top (\mathbf{d}_\lambda \odot \Delta\mathbf{x} - \mathbf{g})$.
            const double model_decrease =
                0.5 * step->dot(damping_diag.cwiseProduct(*step) - sys.gradient);
            const double actual_decrease = sys.cost - candidate_cost;

            if (actual_decrease > 0.0 && model_decrease > 0.0) {
                const double gain_ratio = actual_decrease / model_decrease;
                const double shrink =
                    std::max(min_shrink, 1.0 - std::pow(2.0 * gain_ratio - 1.0, 3));
                lambda = std::clamp(lambda * shrink, config.min_lambda, config.max_lambda);
                nu = initial_nu;

                state = std::move(candidate);
                summary.final_cost = candidate_cost;
                ++summary.iterations;
                ++summary.accepted_steps;
                step_accepted = true;

                const double rel_decrease = actual_decrease / std::max(1.0, sys.cost);
                if (rel_decrease <= config.relative_cost_tol) {
                    summary.status = OptimizationStatus::ConvergedRelativeCost;
                    LinearizedSystem final_sys = assemble_linear_system(graph, state);
                    summary.final_cost = final_sys.cost;
                    summary.final_gradient_inf_norm =
                        final_sys.gradient.size() > 0 ? final_sys.gradient.lpNorm<Eigen::Infinity>() : 0.0;
                    publish_final_system(std::move(final_sys));
                    return summary;
                }
                break;
            }

            lambda = std::min(config.max_lambda, lambda * nu);
            nu *= nu_growth;
            if (lambda >= config.max_lambda) {
                break;
            }
        }

        if (!step_accepted) {
            ++summary.iterations;
            if (summary.accepted_steps > 0) {
                summary.status = OptimizationStatus::TrustRegionStalled;
            } else if (any_linear_solve_succeeded) {
                summary.status = OptimizationStatus::MaxIterationsReached;
            } else {
                summary.status = OptimizationStatus::LinearSolverFailure;
            }
            publish_final_system(std::move(sys));
            return summary;
        }
    }

    summary.status = OptimizationStatus::MaxIterationsReached;
    LinearizedSystem final_sys = assemble_linear_system(graph, state);
    summary.final_cost = final_sys.cost;
    summary.final_gradient_inf_norm =
        final_sys.gradient.size() > 0 ? final_sys.gradient.lpNorm<Eigen::Infinity>() : 0.0;
    publish_final_system(std::move(final_sys));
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
        case OptimizationStatus::TrustRegionStalled:
            return "LM_STALLED";
    }
    return "TRIVIAL";
}

OptimizationSummary optimize(
    const FactorGraph& graph,
    State& state,
    const OptimizerConfig& config,
    LinearizedSystem* final_linearization
) {
    if (graph.empty() || state.empty()) {
        const double cost = graph.evaluate_cost(state);
        if (final_linearization != nullptr) {
            *final_linearization = assemble_linear_system(graph, state);
        }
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
        return run_gauss_newton(graph, state, config, final_linearization);
    }
    return run_levenberg_marquardt(graph, state, config, final_linearization);
}

} // namespace slam
