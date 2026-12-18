#pragma once

#include <cstddef>
#include <limits>
#include <optional>
#include <span>
#include <vector>

#include "camera/camera_calibration.hpp"
#include "geometry/se2.hpp"
#include "odometry/se2_correspondence.hpp"
#include "odometry/se2_refinement.hpp"
#include "utils/quantities.hpp"

namespace odometry {

// Consensus hypothesis generation and inlier-ratio gating parameters.
struct ConsensusConfig {
    size_t min_inliers{2};
    size_t min_well_constrained_inliers{3};
    size_t max_consensus_candidates{14};
    utils::Length min_pair_baseline{utils::length(0.50)};
    utils::Length max_pair_distance_mismatch{utils::length(1.20)};
    double consensus_mahalanobis_gate{3.2};
    double inlier_mahalanobis_gate{3.0};
    double min_inlier_ratio{0.35};
    size_t min_candidates_for_inlier_ratio_check{4};
};

// Robust consensus score and inlier correspondence indices for a candidate SE(2) pose.
struct ConsensusHypothesis {
    geometry::Pose2d pose{geometry::Pose2d::identity()};
    std::vector<size_t> inliers{};
    double truncated_cost{std::numeric_limits<double>::infinity()};
};

// Closed-form decoupled non-holonomic SE(2) solver for forward-looking vehicle cone correspondences:
// $$ \Delta\psi = \frac{\sum w_{y,i}\,\bar{x}_i\,(q_{i,y} - p_{i,y})}{\sum w_{y,i}\,\bar{x}_i^2}, \quad \Delta x = \frac{\sum w_{x,i}\,\bigl(q_{i,x} - (p_{i,x}\cos\Delta\psi - p_{i,y}\sin\Delta\psi)\bigr)}{\sum w_{x,i}}, \quad \Delta y = \frac{1}{2}\,\Delta x\,\Delta\psi $$
[[nodiscard]] std::optional<geometry::Pose2d> solve_nonholonomic_se2(
    std::span<const ConeCorrespondence> correspondences,
    std::span<const size_t> subset_indices,
    double tentative_track_weight,
    const camera::ConeNoiseModelConfig& noise_model
);

// Runs deterministic 2-point minimal subset consensus to find the largest mutually consistent inlier set.
[[nodiscard]] ConsensusHypothesis find_consensus_inliers(
    std::span<const ConeCorrespondence> correspondences,
    double tentative_track_weight,
    const camera::ConeNoiseModelConfig& noise_model,
    const PitchDecouplingConfig& pitch_cfg,
    const ConsensusConfig& consensus_cfg
);

} // namespace odometry
