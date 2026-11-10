#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include <Eigen/Core>

namespace tracking {

// Single matched (row, col) assignment produced by the Hungarian algorithm.
struct AssignmentPair {
    size_t row{0};
    size_t col{0};
    double cost{0.0};
};

// Thresholds for post-Hungarian ambiguity detection and gate-based duplicate suppression.
struct GatedAssociationConfig {
    double mahalanobis_gate{3.5};
    double ambiguous_mahalanobis_margin{0.60};
    double min_ambiguous_col_separation_m{0.15};
};

// Classification of bipartite candidate assignments into unambiguous matches and ambiguity rejections.
struct GatedAssociationResult {
    std::vector<std::optional<size_t>> row_matched_col{};
    std::vector<std::optional<double>> row_ambiguous_maha{};
    std::vector<std::optional<size_t>> col_matched_row{};
    std::vector<std::optional<size_t>> col_ambiguous_row{};
    std::vector<double> col_mahalanobis{};
};

// Solves the minimum-cost bipartite matching problem for an R x C cost matrix,
// ignoring any entry whose cost exceeds max_valid_cost.
[[nodiscard]] std::vector<AssignmentPair> solve_hungarian(
    const Eigen::MatrixXd& cost_matrix,
    double max_valid_cost
);

// Classifies Hungarian assignments into unambiguous matches vs. ambiguous rejections using a 4-pass
// competitor scan:
//   Pass 1: Evaluate each candidate pair for competing columns/rows within ambiguous_mahalanobis_margin.
//   Pass 2: Commit unambiguous matches so they cannot be clobbered by another pair's ambiguity list.
//   Pass 3: Record ambiguity diagnostics for rejected pairs and their unmatched competitors.
//   Pass 4: Flag any remaining unmatched column that still lies inside any row's mahalanobis_gate.
[[nodiscard]] GatedAssociationResult classify_gated_associations(
    const Eigen::MatrixXd& maha_matrix,
    std::span<const AssignmentPair> candidate_matches,
    std::span<const Eigen::Vector2d> col_positions_m,
    std::span<const uint8_t> row_priority,
    const GatedAssociationConfig& config,
    std::span<const uint8_t> candidate_exempt_mask = {}
);

} // namespace tracking
