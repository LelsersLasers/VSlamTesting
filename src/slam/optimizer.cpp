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

// Precomputes flat `valuePtr()` offsets and original values for every column's diagonal entry in a CSC Hessian,
// enabling zero-copy in-place Marquardt damping and exact restoration across LM trials.
struct SparseDiagonalCache {
    std::vector<Eigen::Index> value_offsets{};
    std::vector<double> base_values{};

    void extract(const Eigen::SparseMatrix<double>& hessian) {
        const auto num_cols = static_cast<size_t>(hessian.cols());
        this->value_offsets.assign(num_cols, -1);
        this->base_values.assign(num_cols, 0.0);

        const auto* outer = hessian.outerIndexPtr();
        const auto* inner = hessian.innerIndexPtr();
        const double* vals = hessian.valuePtr();
        for (Eigen::Index col = 0; col < hessian.cols(); ++col) {
            const auto start = static_cast<Eigen::Index>(outer[col]);
            const auto end = static_cast<Eigen::Index>(outer[col + 1]);
            for (Eigen::Index k = start; k < end; ++k) {
                if (static_cast<Eigen::Index>(inner[k]) == col) {
                    this->value_offsets[static_cast<size_t>(col)] = k;
                    this->base_values[static_cast<size_t>(col)] = vals[k];
                    break;
                }
            }
        }
    }

    void apply_damping(
        Eigen::SparseMatrix<double>& hessian,
        double lambda,
        double diag_floor,
        Eigen::VectorXd& damping_diag
    ) const noexcept {
        const auto num_cols = static_cast<Eigen::Index>(this->value_offsets.size());
        damping_diag.setZero(num_cols);
        double* vals = hessian.valuePtr();
        for (size_t col = 0; col < this->value_offsets.size(); ++col) {
            const Eigen::Index offset = this->value_offsets[col];
            if (offset < 0) {
                continue;
            }
            const double base = this->base_values[col];
            const double d_col = lambda * std::max(diag_floor, base);
            damping_diag(static_cast<Eigen::Index>(col)) = d_col;
            vals[offset] = base + d_col;
        }
    }

    void restore(Eigen::SparseMatrix<double>& hessian) const noexcept {
        double* vals = hessian.valuePtr();
        for (size_t col = 0; col < this->value_offsets.size(); ++col) {
            const Eigen::Index offset = this->value_offsets[col];
            if (offset >= 0) {
                vals[offset] = this->base_values[col];
            }
        }
    }
};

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

void publish_linearized_system(
    LinearizedSystem* final_linearization,
    LinearizedSystem&& sys,
    const AnalyzedPatternCache& pattern_cache,
    const std::shared_ptr<Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>>>& ldlt
) {
    if (final_linearization == nullptr) {
        return;
    }
    if (pattern_cache.matches(sys.hessian)) {
        sys.analyzed_ldlt = ldlt;
    }
    *final_linearization = std::move(sys);
}

void finalize_updated_state(
    const FactorGraph& graph,
    const State& state,
    OptimizationSummary& summary,
    LinearizedSystem* final_linearization,
    const AnalyzedPatternCache& pattern_cache,
    const std::shared_ptr<Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>>>& ldlt
) {
    if (final_linearization == nullptr) {
        return;
    }
    LinearizedSystem final_sys = assemble_linear_system(graph, state);
    summary.final_cost = final_sys.cost;
    summary.final_gradient_inf_norm =
        final_sys.gradient.size() > 0 ? final_sys.gradient.lpNorm<Eigen::Infinity>() : 0.0;
    publish_linearized_system(final_linearization, std::move(final_sys), pattern_cache, ldlt);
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
    SparseDiagonalCache diag_cache;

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
            publish_linearized_system(final_linearization, std::move(sys), pattern_cache, ldlt);
            return summary;
        }

        if (!pattern_cache.matches(sys.hessian)) {
            ldlt->analyzePattern(sys.hessian);
            pattern_cache.record(sys.hessian);
        }

        diag_cache.extract(sys.hessian);
        add_sparse_diagonal_floor_in_place(sys.hessian, config.gauss_newton_reg_floor);
        const std::optional<Eigen::VectorXd> step =
            solve_preanalyzed_sparse_system(*ldlt, sys.hessian, -sys.gradient);
        diag_cache.restore(sys.hessian);

        if (!step.has_value()) {
            summary.status = OptimizationStatus::LinearSolverFailure;
            publish_linearized_system(final_linearization, std::move(sys), pattern_cache, ldlt);
            return summary;
        }

        ++summary.iterations;
        summary.final_step_norm = step->norm();
        if (summary.final_step_norm <= config.step_norm_tol) {
            summary.status = OptimizationStatus::ConvergedStepNorm;
            publish_linearized_system(final_linearization, std::move(sys), pattern_cache, ldlt);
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
            finalize_updated_state(graph, state, summary, final_linearization, pattern_cache, ldlt);
            return summary;
        }
    }

    summary.status = OptimizationStatus::MaxIterationsReached;
    finalize_updated_state(graph, state, summary, final_linearization, pattern_cache, ldlt);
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
    SparseDiagonalCache diag_cache;
    Eigen::VectorXd damping_diag;
    State candidate_scratch;
    candidate_scratch.reserve(state.size());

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
            publish_linearized_system(final_linearization, std::move(sys), pattern_cache, ldlt);
            return summary;
        }

        // Reuse symbolic Cholesky elimination tree across outer and inner iterations whenever sparsity matches.
        if (!pattern_cache.matches(sys.hessian)) {
            ldlt->analyzePattern(sys.hessian);
            pattern_cache.record(sys.hessian);
        }
        diag_cache.extract(sys.hessian);

        bool step_accepted = false;
        bool any_linear_solve_succeeded = false;
        for (uint32_t trial = 0; trial < config.max_lm_trials; ++trial) {
            diag_cache.apply_damping(
                sys.hessian,
                lambda,
                config.diagonal_damping_floor,
                damping_diag
            );
            const std::optional<Eigen::VectorXd> step =
                solve_preanalyzed_sparse_system(*ldlt, sys.hessian, -sys.gradient);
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
                    diag_cache.restore(sys.hessian);
                    ++summary.iterations;
                    summary.status = OptimizationStatus::ConvergedStepNorm;
                    publish_linearized_system(
                        final_linearization,
                        std::move(sys),
                        pattern_cache,
                        ldlt
                    );
                    return summary;
                }
                // Step norm shrank only because lambda inflated across rejected trials at this state.
                break;
            }

            candidate_scratch.copy_from(state);
            apply_state_increment(candidate_scratch, sys.layout, *step);
            const double candidate_cost = graph.evaluate_cost(candidate_scratch);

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

                std::swap(state, candidate_scratch);
                summary.final_cost = candidate_cost;
                ++summary.iterations;
                ++summary.accepted_steps;
                step_accepted = true;

                const double rel_decrease = actual_decrease / std::max(1.0, sys.cost);
                if (rel_decrease <= config.relative_cost_tol) {
                    summary.status = OptimizationStatus::ConvergedRelativeCost;
                    finalize_updated_state(
                        graph,
                        state,
                        summary,
                        final_linearization,
                        pattern_cache,
                        ldlt
                    );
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
            diag_cache.restore(sys.hessian);
            ++summary.iterations;
            if (summary.accepted_steps > 0) {
                summary.status = OptimizationStatus::TrustRegionStalled;
            } else if (any_linear_solve_succeeded) {
                summary.status = OptimizationStatus::MaxIterationsReached;
            } else {
                summary.status = OptimizationStatus::LinearSolverFailure;
            }
            publish_linearized_system(final_linearization, std::move(sys), pattern_cache, ldlt);
            return summary;
        }
    }

    summary.status = OptimizationStatus::MaxIterationsReached;
    finalize_updated_state(graph, state, summary, final_linearization, pattern_cache, ldlt);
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
