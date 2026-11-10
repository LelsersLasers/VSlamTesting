#include "slam/factor_graph.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace slam {

void FactorGraph::add_factor(std::unique_ptr<Factor> factor) {
    if (factor == nullptr) {
        throw std::invalid_argument("Cannot add null Factor to FactorGraph");
    }
    this->factors_.push_back(std::move(factor));
}

Eigen::Index FactorGraph::total_residual_dim() const noexcept {
    Eigen::Index total = 0;
    for (const auto& factor : this->factors_) {
        total += static_cast<Eigen::Index>(factor->residual_dim());
    }
    return total;
}

double FactorGraph::evaluate_cost(const State& state) const {
    double total_cost = 0.0;
    Eigen::VectorXd residual;
    JacobianBlocks unused_jacobians;

    for (const auto& factor : this->factors_) {
        factor->evaluate(state, residual, unused_jacobians);
        const double sq_norm = residual.squaredNorm();
        if (const RobustLoss* loss = factor->robust_loss(); loss != nullptr) {
            total_cost += 0.5 * loss->evaluate(sq_norm).rho;
        } else {
            total_cost += 0.5 * sq_norm;
        }
    }

    return total_cost;
}

LinearizationLayout build_linearization_layout(const State& state) {
    LinearizationLayout layout;
    layout.entries.reserve(state.size());
    layout.index_by_id.reserve(state.size());

    Eigen::Index offset = 0;
    for (const auto& [id, blk] : state.blocks()) {
        const int32_t dim = blk->tangent_dim();
        const size_t entry_idx = layout.entries.size();
        layout.entries.push_back(VariableLayoutEntry{
            .variable_id = id,
            .col_offset = offset,
            .tangent_dim = dim
        });
        layout.index_by_id.emplace(id, entry_idx);
        offset += static_cast<Eigen::Index>(dim);
    }

    layout.total_tangent_dim = offset;
    return layout;
}

void apply_state_increment(
    State& state,
    const LinearizationLayout& layout,
    const Eigen::VectorXd& step
) {
    if (step.size() != layout.total_tangent_dim) {
        throw std::invalid_argument("Step vector dimension does not match LinearizationLayout");
    }

    for (const VariableLayoutEntry& entry : layout.entries) {
        const auto dim = static_cast<Eigen::Index>(entry.tangent_dim);
        state.block(entry.variable_id).apply_increment(step.segment(entry.col_offset, dim));
    }
}

LinearizedSystem assemble_linear_system(
    const FactorGraph& graph,
    const State& state
) {
    LinearizedSystem sys;
    sys.layout = build_linearization_layout(state);

    const Eigen::Index num_rows = graph.total_residual_dim();
    const Eigen::Index num_cols = sys.layout.total_tangent_dim;

    sys.weighted_residual = Eigen::VectorXd::Zero(num_rows);
    if (num_cols == 0) {
        sys.jacobian.resize(num_rows, 0);
        sys.hessian.resize(0, 0);
        sys.gradient.resize(0);
        sys.cost = graph.evaluate_cost(state);
        return sys;
    }

    std::vector<Eigen::Triplet<double>> j_triplets;
    j_triplets.reserve(static_cast<size_t>(std::max<Eigen::Index>(16, num_rows * 6)));

    Eigen::VectorXd factor_residual;
    JacobianBlocks factor_jacobians;
    Eigen::Index row_offset = 0;
    double total_cost = 0.0;

    for (const auto& factor : graph.factors()) {
        factor->evaluate(state, factor_residual, factor_jacobians);
        const auto res_dim = static_cast<Eigen::Index>(factor->residual_dim());
        if (factor_residual.size() != res_dim) {
            throw std::logic_error("Factor returned unexpected residual dimension");
        }

        const double sq_norm = factor_residual.squaredNorm();
        double irls_weight = 1.0;
        if (const RobustLoss* loss = factor->robust_loss(); loss != nullptr) {
            const RobustLossEval eval = loss->evaluate(sq_norm);
            total_cost += 0.5 * eval.rho;
            irls_weight = std::max(0.0, eval.first_deriv);
        } else {
            total_cost += 0.5 * sq_norm;
        }

        const double sqrt_w = std::sqrt(irls_weight);
        sys.weighted_residual.segment(row_offset, res_dim) = sqrt_w * factor_residual;

        for (const JacobianBlock& j_blk : factor_jacobians) {
            const auto it = sys.layout.index_by_id.find(j_blk.variable_id);
            if (it == sys.layout.index_by_id.end()) {
                throw std::out_of_range("Factor references VariableId absent from State");
            }
            const VariableLayoutEntry& var_entry = sys.layout.entries[it->second];
            const auto var_dim = static_cast<Eigen::Index>(var_entry.tangent_dim);
            if (j_blk.matrix.rows() != res_dim || j_blk.matrix.cols() != var_dim) {
                throw std::logic_error("Factor returned unexpected JacobianBlock dimensions");
            }

            for (Eigen::Index c = 0; c < var_dim; ++c) {
                const auto global_col = static_cast<int32_t>(var_entry.col_offset + c);
                for (Eigen::Index r = 0; r < res_dim; ++r) {
                    const double val = sqrt_w * j_blk.matrix(r, c);
                    if (val != 0.0) {
                        j_triplets.emplace_back(
                            static_cast<int32_t>(row_offset + r),
                            global_col,
                            val
                        );
                    }
                }
            }
        }

        row_offset += res_dim;
    }

    sys.cost = total_cost;
    sys.jacobian.resize(num_rows, num_cols);
    sys.jacobian.setFromTriplets(j_triplets.begin(), j_triplets.end());
    sys.jacobian.makeCompressed();

    // Compute raw Gauss-Newton Hessian $H_0 = \tilde{J}^\top \tilde{J}$ and preserve structural intra-variable
    // diagonal blocks so damping updates and chordal Cholesky elimination cover every variable block.
    const Eigen::SparseMatrix<double> raw_jtj =
        (sys.jacobian.transpose() * sys.jacobian).eval();

    std::vector<Eigen::Triplet<double>> h_triplets;
    h_triplets.reserve(
        static_cast<size_t>(raw_jtj.nonZeros()) + sys.layout.entries.size() * 9
    );
    for (Eigen::Index outer = 0; outer < raw_jtj.outerSize(); ++outer) {
        for (Eigen::SparseMatrix<double>::InnerIterator it(raw_jtj, outer); it; ++it) {
            h_triplets.emplace_back(
                static_cast<int32_t>(it.row()),
                static_cast<int32_t>(it.col()),
                it.value()
            );
        }
    }
    for (const VariableLayoutEntry& entry : sys.layout.entries) {
        const auto dim = static_cast<Eigen::Index>(entry.tangent_dim);
        for (Eigen::Index r = 0; r < dim; ++r) {
            for (Eigen::Index c = 0; c < dim; ++c) {
                h_triplets.emplace_back(
                    static_cast<int32_t>(entry.col_offset + r),
                    static_cast<int32_t>(entry.col_offset + c),
                    0.0
                );
            }
        }
    }

    sys.hessian.resize(num_cols, num_cols);
    sys.hessian.setFromTriplets(h_triplets.begin(), h_triplets.end());
    sys.hessian.makeCompressed();

    sys.gradient = sys.jacobian.transpose() * sys.weighted_residual;
    return sys;
}

} // namespace slam
