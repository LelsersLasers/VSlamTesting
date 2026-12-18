#pragma once

#include <cstddef>
#include <vector>

#include "estimator/slam_backend_config.hpp"
#include "odometry/monocular_odometry.hpp"

namespace estimator {

// Synchronizes per-node instantaneous and smoothed velocities with the SLAM-optimized trajectory poses
// using a Huber-gated trailing window so systematic SLAM scale/drift corrections propagate into speed
// while single-frame landmark-subset switching jitter and loop-closure gauge snaps are suppressed.
// Only updates nodes in `[max(1, start_index), n)`, using a `window_frames` lookback so partial suffix
// updates on fixed historical prefixes match full-trajectory synchronization identically.
void synchronize_optimized_trajectory_kinematics(
    std::vector<odometry::TrajectoryNode>& opt_trajectory,
    const std::vector<odometry::TrajectoryNode>& raw_trajectory,
    const KinematicSyncConfig& config,
    size_t start_index = 1
) noexcept;

} // namespace estimator
