#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/SparseCholesky>
#include <Eigen/SparseCore>

#include "slam/factor.hpp"
#include "slam/state.hpp"
#include "utils/ids.hpp"

namespace slam {

// Contiguous column slice assigned to one optimization variable in the global linearized system.
struct VariableLayoutEntry {
    utils::VariableId variable_id{};
    Eigen::Index col_offset{0};
    int32_t tangent_dim{0};
};

// Deterministic mapping between VariableIds in State and tangent-space column offsets $[0, D)$.
struct LinearizationLayout {
    std::vector<VariableLayoutEntry> entries{};
    Eigen::Index total_tangent_dim{0};

    // Finds the index of `id` in `entries` via binary search on sorted VariableIds.
    [[nodiscard]] std::optional<size_t> find_index(utils::VariableId id) const noexcept {
        const auto it = std::ranges::lower_bound(
            this->entries,
            id,
            {},
            &VariableLayoutEntry::variable_id
        );
        if (it == this->entries.end() || it->variable_id != id) {
            return std::nullopt;
        }
        return static_cast<size_t>(it - this->entries.begin());
    }
};

// Assembled sparse Gauss-Newton Hessian $H = \tilde{J}^\top \tilde{J}$, gradient $\mathbf{g} = \tilde{J}^\top \tilde{\mathbf{e}}$,
// robustified objective cost $F(\mathbf{x})$, and optional pre-analyzed sparse Cholesky solver for marginal extraction.
struct LinearizedSystem {
    LinearizationLayout layout{};
    Eigen::SparseMatrix<double> hessian{};
    Eigen::VectorXd gradient{};
    double cost{0.0};
    std::shared_ptr<Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>>> analyzed_ldlt{};
};

// Owns a collection of generic measurement Factors and evaluates/linearizes them against a State.
class FactorGraph {
public:
    FactorGraph() = default;
    FactorGraph(const FactorGraph&) = delete;
    FactorGraph& operator=(const FactorGraph&) = delete;
    FactorGraph(FactorGraph&&) noexcept = default;
    FactorGraph& operator=(FactorGraph&&) noexcept = default;
    ~FactorGraph() = default;

    // Appends a heap-allocated Factor to the graph.
    void add_factor(std::unique_ptr<Factor> factor);

    // Constructs and appends a concrete Factor type in place.
    template <typename FactorT, typename... Args>
    FactorT& emplace_factor(Args&&... args) {
        auto ptr = std::make_unique<FactorT>(std::forward<Args>(args)...);
        FactorT& ref = *ptr;
        this->add_factor(std::move(ptr));
        return ref;
    }

    [[nodiscard]] size_t size() const noexcept {
        return this->factors_.size();
    }

    [[nodiscard]] bool empty() const noexcept {
        return this->factors_.empty();
    }

    void clear() noexcept {
        this->factors_.clear();
    }

    [[nodiscard]] const std::vector<std::unique_ptr<Factor>>& factors() const noexcept {
        return this->factors_;
    }

    // Returns the sum of residual dimensions across all factors in the graph.
    [[nodiscard]] Eigen::Index total_residual_dim() const noexcept;

    // Evaluates total robustified nonlinear least-squares cost:
    // $$ F(\mathbf{x}) = \frac{1}{2} \sum_{k} \rho_k\!\left(\|\mathbf{e}_k(\mathbf{x})\|_2^2\right) $$
    [[nodiscard]] double evaluate_cost(const State& state) const;

private:
    std::vector<std::unique_ptr<Factor>> factors_{};
};

// Builds a deterministic column layout ordered by VariableId for all variables in state.
[[nodiscard]] LinearizationLayout build_linearization_layout(const State& state);

// Applies a stacked tangent-space step vector $\Delta\mathbf{x} \in \mathbb{R}^D$ across all variables in state.
void apply_state_increment(
    State& state,
    const LinearizationLayout& layout,
    const Eigen::VectorXd& step
);

// Adds a uniform Tikhonov diagonal floor $\epsilon I$ in place to every column's diagonal entry
// of a compressed column-major sparse Hessian without altering its sparsity pattern.
void add_sparse_diagonal_floor_in_place(
    Eigen::SparseMatrix<double>& hessian,
    double reg_floor
) noexcept;

// Evaluates all factors and assembles the sparse Jacobian $\tilde{J}$ and normal equations $H \Delta\mathbf{x} = -\mathbf{g}$.
[[nodiscard]] LinearizedSystem assemble_linear_system(
    const FactorGraph& graph,
    const State& state
);

} // namespace slam
