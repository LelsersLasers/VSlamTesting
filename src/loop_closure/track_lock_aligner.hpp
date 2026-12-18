#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

#include <Eigen/Core>

#include "loop_closure/loop_closure_types.hpp"
#include "mapping/landmark_types.hpp"
#include "odometry/monocular_odometry.hpp"
#include "tracking/cone_tracker.hpp"

namespace loop_closure {

// Output of Phase-2 multi-pass locked-track SE(2) pose alignment.
struct TrackLockAlignmentOutcome {
    size_t active_lock_count{0};
    bool yaw_observable{false};
    bool full_se2_healthy{false};
    bool anchor_valid{false};
    Eigen::Vector2d mean_local_m{Eigen::Vector2d::Zero()};
    Eigen::Vector2d mean_world_m{Eigen::Vector2d::Zero()};
    std::optional<LoopClosureResult> result{};
};

// Evaluates Phase-2 rigid SE(2) alignment from local tracks that already own earlier-pass
// Confirmed landmarks, enforcing monocular longitudinal bearing spread before unlocking yaw.
[[nodiscard]] TrackLockAlignmentOutcome align_from_locked_tracks(
    std::span<const tracking::ConeTrack> tracks,
    std::span<const mapping::GlobalLandmark> landmarks,
    uint64_t current_frame,
    const odometry::OdometryResult& predicted_odometry,
    bool in_closed_loop,
    bool allow_phase2_track_lock,
    const LoopClosureResult& base_result,
    const LoopClosureConfig& config
);

} // namespace loop_closure
