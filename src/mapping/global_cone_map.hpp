#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "camera/camera_calibration.hpp"
#include "mapping/landmark_existence.hpp"
#include "mapping/landmark_types.hpp"
#include "odometry/monocular_odometry.hpp"
#include "perception/roi_mask.hpp"
#include "tracking/cone_tracker.hpp"

namespace mapping {

// Output of a single GlobalConeMap update step (landmark storage lives in GlobalConeMap::landmarks()).
struct GlobalMapResult {
    std::vector<FrameLandmarkAssociation> associations{};
    GlobalMapDiagnostics diagnostics{};
};

// Intermediate per-frame association & fusion state passed into GlobalConeMap::finalize_frame
// after any external loop-closure post-association update has evaluated current-frame matches.
struct GlobalMapAssociationStep {
    uint64_t current_frame{0};
    odometry::OdometryResult aligned_odometry{};
    bool allow_inter_pass_reobservation{true};
    bool pose_valid_for_mapping{false};
    bool can_initialize_new_landmarks{false};
    std::vector<FrameLandmarkAssociation> associations{};
    GlobalMapDiagnostics diagnostics{};
    std::vector<uint8_t> exempt_landmark_mask{};
    std::vector<camera::LocalConeObservation> detected_local_cones{};
    std::vector<camera::LocalConeObservation> unmatched_local_cones{};
};

// Stateful persistent world-frame cone map performing covariance-aware data association,
// canonical information fusion, false-landmark rejection, and safe duplicate handling.
// Strictly decoupled from loop closure: callers pass alignment context via MapAlignmentContext.
class GlobalConeMap {
public:
    explicit GlobalConeMap(
        const camera::CameraCalibration& calibration,
        const GlobalMapConfig& config = {},
        std::optional<perception::RoiMask> roi_mask = std::nullopt
    );

    // Phase 1 of a per-frame map update: projects tracks using alignment.aligned_odometry,
    // associates observations against stored landmarks, fuses matches, and initializes new landmarks.
    [[nodiscard]] GlobalMapAssociationStep associate_and_fuse(
        const std::vector<tracking::ConeTrack>& tracks,
        const MapAlignmentContext& alignment
    );

    // Phase 2 of a per-frame map update: evaluates negative observability / Bayesian existence decay
    // (using cross_lap_se2_lock_verified from any external loop-closure module), deduplicates converged
    // landmarks, and tallies final map diagnostics.
    [[nodiscard]] GlobalMapResult finalize_frame(
        GlobalMapAssociationStep&& step,
        bool cross_lap_se2_lock_verified
    );

    // Single-step open-loop convenience overload (equivalent to associate_and_fuse + finalize_frame
    // with default open-loop MapAlignmentContext and cross_lap_se2_lock_verified = false).
    [[nodiscard]] GlobalMapResult update(
        const std::vector<tracking::ConeTrack>& tracks,
        const odometry::OdometryResult& odometry
    );

    // Clears all stored landmarks while keeping LandmarkId assignment monotonic.
    void reset() noexcept;

    // Synchronizes active landmarks with optimized positions, marginal covariances, and per-frame vehicle yaws.
    void sync_optimized_landmarks(
        std::span<const OptimizedLandmarkEstimate> optimized_landmarks,
        std::span<const odometry::TrajectoryNode> optimized_trajectory
    );

    // Returns the full list of stored landmarks (Tentative, Confirmed, and Rejected) without copying.
    [[nodiscard]] const std::vector<GlobalLandmark>& landmarks() const noexcept {
        return this->stored_landmarks;
    }

    // Returns the map configuration.
    [[nodiscard]] const GlobalMapConfig& config() const noexcept {
        return this->config_;
    }

    // Returns true when metric scale and odometry state allow mapping on this frame.
    [[nodiscard]] bool is_pose_valid_for_mapping(
        const odometry::OdometryResult& odometry
    ) const noexcept;

private:
    camera::CameraCalibration calibration_;
    GlobalMapConfig config_;
    std::optional<perception::RoiMask> roi_mask_{};
    std::vector<GlobalLandmark> stored_landmarks{};
    uint64_t next_landmark_id{1};
};

} // namespace mapping
