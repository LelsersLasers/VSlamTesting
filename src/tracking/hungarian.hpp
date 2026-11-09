#pragma once

#include <cstdint>
#include <vector>

#include <Eigen/Core>

namespace tracking {

// Single matched (row, col) assignment produced by the Hungarian algorithm.
struct AssignmentPair {
    int32_t row{-1};
    int32_t col{-1};
    double cost{0.0};
};

// Solves the minimum-cost bipartite matching problem for an R x C cost matrix,
// ignoring any entry whose cost exceeds max_valid_cost.
[[nodiscard]] std::vector<AssignmentPair> solve_hungarian(
    const Eigen::MatrixXd& cost_matrix,
    double max_valid_cost
);

} // namespace tracking
