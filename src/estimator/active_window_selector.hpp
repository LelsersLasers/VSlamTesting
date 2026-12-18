#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include "estimator/slam_backend_config.hpp"
#include "mapping/landmark_types.hpp"
#include "odometry/monocular_odometry.hpp"
#include "utils/ids.hpp"
#include "utils/quantities.hpp"

namespace estimator {

// Fast O(1) / O(log N) lookup from PoseId to trajectory index avoiding std::unordered_map allocations.
class PoseIndexLookup {
public:
    explicit PoseIndexLookup(const std::vector<odometry::TrajectoryNode>& trajectory);

    [[nodiscard]] std::optional<size_t> find(utils::PoseId id) const noexcept;

private:
    static constexpr size_t INVALID_INDEX = std::numeric_limits<size_t>::max();
    std::vector<size_t> direct_lut_{};
    std::vector<std::pair<utils::PoseId, size_t>> sorted_pairs_{};
};

// Selects which trajectory poses enter the active factor graph.
// - In ClosedLoopAnchored phase, only the trailing `closed_loop_sliding_pose_window` poses (clamped by
//   `context.min_active_pose_index`) are active variables while older converged poses are held fixed.
// - For open-loop trajectories up to `max_full_rate_pose_window`, all poses remain active at 100% rate.
// - Beyond `max_full_rate_pose_window`, the trailing `open_loop_sliding_pose_window` poses stay at full rate
//   and older poses are subsampled at `historical_keyframe_stride`, retaining extra poses only for landmarks
//   with fewer than `min_active_pass1_obs_per_landmark` strided Pass-1 observations.
[[nodiscard]] std::vector<uint8_t> select_active_pose_mask(
    const std::vector<odometry::TrajectoryNode>& trajectory,
    const std::vector<mapping::GlobalLandmark>& landmarks,
    const PoseIndexLookup& pose_lookup,
    const WindowingConfig& windowing,
    const CadenceConfig& cadence,
    utils::Area max_cone_factor_variance,
    const SlamBuildContext& context
);

} // namespace estimator
