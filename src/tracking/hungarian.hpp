#pragma once

#include <cstddef>
#include <vector>

#include <Eigen/Core>

namespace tracking {

// Single matched (row, col) assignment produced by the Hungarian algorithm.
struct AssignmentPair {
    size_t row{0};
    size_t col{0};
    double cost{0.0};
};

// Solves the minimum-cost bipartite matching problem for an R x C cost matrix,
// ignoring any entry whose cost exceeds max_valid_cost.
[[nodiscard]] std::vector<AssignmentPair> solve_hungarian(
    const Eigen::MatrixXd& cost_matrix,
    double max_valid_cost
);

} // namespace tracking
