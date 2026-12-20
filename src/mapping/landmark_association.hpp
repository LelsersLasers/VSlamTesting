#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <vector>

#include <Eigen/Core>

#include "mapping/landmark_types.hpp"
#include "tracking/cone_tracker.hpp"
#include "tracking/gated_association.hpp"
#include "tracking/hungarian.hpp"

namespace mapping {

// Gated Mahalanobis distance and total assignment cost matrices between active landmarks and frame observations.
struct LandmarkAssociationMatrices {
    std::vector<size_t> active_landmark_indices{};
    Eigen::MatrixXd maha_matrix{};
    Eigen::MatrixXd cost_matrix{};
};

// Collects active current-frame matched track observations and projects them into the world frame.
[[nodiscard]] std::vector<ProjectedFrameObservation> project_current_frame_observations(
    const std::vector<tracking::ConeTrack>& tracks,
    const odometry::OdometryResult& odometry,
    utils::PoseId current_pose_id,
    const GlobalMapConfig& config
);

// Computes world-frame Mahalanobis distance between a persistent landmark and a projected observation:
// $$ S_{ij} = \Sigma_{\mathbf{m},i} + \Sigma_{\text{meas},w,j} + \sigma_{\text{drift}}^2 \Delta k\, I_2, \quad d_M = \sqrt{\mathbf{r}_w^\top S_{ij}^{-1} \mathbf{r}_w} $$
[[nodiscard]] std::optional<double> compute_world_mahalanobis_distance(
    const GlobalLandmark& landmark,
    const LandmarkObservationRecord& obs_rec,
    uint64_t current_frame,
    bool is_same_recent_track,
    const GlobalMapConfig& config
) noexcept;

// Builds the gated Mahalanobis and assignment cost matrices between active landmarks and current observations,
// enforcing symmetric track ownership and evaluating unambiguous inter-pass track handoffs.
[[nodiscard]] LandmarkAssociationMatrices build_landmark_association_matrices(
    const std::vector<GlobalLandmark>& landmarks,
    const std::vector<ProjectedFrameObservation>& frame_obs,
    uint64_t current_frame,
    bool allow_inter_pass_reobs,
    const std::unordered_map<utils::TrackId, utils::LandmarkId>& verified_closure_target_by_track,
    const GlobalMapConfig& config,
    bool allow_tracking_loss_reassociation = false
);

// Classifies Hungarian assignments between active landmarks and frame observations using the shared
// 4-pass gated classifier plus track-ownership and physical-separation duplicate guards.
[[nodiscard]] tracking::GatedAssociationResult classify_landmark_associations(
    const std::vector<GlobalLandmark>& landmarks,
    const LandmarkAssociationMatrices& mats,
    const std::vector<ProjectedFrameObservation>& frame_obs,
    const std::vector<tracking::AssignmentPair>& candidate_matches,
    bool allow_inter_pass_reobs,
    bool in_mapped_corridor,
    const GlobalMapConfig& config,
    bool allow_tracking_loss_reassociation = false
);

} // namespace mapping
