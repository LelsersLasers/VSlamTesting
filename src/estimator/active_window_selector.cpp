#include "estimator/active_window_selector.hpp"

#include <algorithm>
#include <limits>

#include "slam/variable_ids.hpp"

namespace estimator {

namespace {

[[nodiscard]] bool is_selectable_pose(
    const odometry::TrajectoryNode& node,
    size_t pose_index
) noexcept {
    const bool is_unlocalized_reloc_pose =
        node.odometry_chain_broken && node.estimator_state == odometry::EstimatorState::Lost;
    return slam::pose_variable_id(node.pose_id).is_valid() &&
           (pose_index == 0 || !is_unlocalized_reloc_pose);
}

} // namespace

PoseIndexLookup::PoseIndexLookup(const std::vector<odometry::TrajectoryNode>& trajectory) {
    uint64_t max_id = 0;
    for (const odometry::TrajectoryNode& node : trajectory) {
        if (node.pose_id.is_valid()) {
            max_id = std::max(max_id, node.pose_id.value);
        }
    }
    if (max_id > 0 && max_id <= trajectory.size() * 4 + 16) {
        this->direct_lut_.assign(static_cast<size_t>(max_id + 1), INVALID_INDEX);
        for (size_t k = 0; k < trajectory.size(); ++k) {
            const utils::PoseId pid = trajectory[k].pose_id;
            if (pid.is_valid()) {
                this->direct_lut_[static_cast<size_t>(pid.value)] = k;
            }
        }
    } else {
        this->sorted_pairs_.reserve(trajectory.size());
        for (size_t k = 0; k < trajectory.size(); ++k) {
            if (trajectory[k].pose_id.is_valid()) {
                this->sorted_pairs_.emplace_back(trajectory[k].pose_id, k);
            }
        }
        std::ranges::sort(this->sorted_pairs_, {}, &std::pair<utils::PoseId, size_t>::first);
    }
}

std::optional<size_t> PoseIndexLookup::find(utils::PoseId id) const noexcept {
    if (!id.is_valid()) {
        return std::nullopt;
    }
    if (!this->direct_lut_.empty()) {
        const auto raw = static_cast<size_t>(id.value);
        if (raw < this->direct_lut_.size() && this->direct_lut_[raw] != INVALID_INDEX) {
            return this->direct_lut_[raw];
        }
        return std::nullopt;
    }
    const auto it = std::ranges::lower_bound(
        this->sorted_pairs_,
        id,
        {},
        &std::pair<utils::PoseId, size_t>::first
    );
    if (it != this->sorted_pairs_.end() && it->first == id) {
        return it->second;
    }
    return std::nullopt;
}

std::vector<uint8_t> select_active_pose_mask(
    const std::vector<odometry::TrajectoryNode>& trajectory,
    const std::vector<mapping::GlobalLandmark>& landmarks,
    const PoseIndexLookup& pose_lookup,
    const WindowingConfig& windowing,
    const CadenceConfig& cadence,
    utils::Area max_cone_factor_variance,
    const SlamBuildContext& context
) {
    const size_t n = trajectory.size();
    std::vector<uint8_t> mask(n, 0);
    if (n == 0) {
        return mask;
    }

    if (context.is_closed_loop_anchored()) {
        const size_t window = std::max<size_t>(1, windowing.closed_loop_sliding_pose_window);
        size_t recent_start = (n > window) ? (n - window) : 0;
        if (context.min_active_pose_index > recent_start) {
            recent_start = std::min(context.min_active_pose_index, n - 1);
        }
        for (size_t k = recent_start; k < n; ++k) {
            if (is_selectable_pose(trajectory[k], k)) {
                mask[k] = 1;
            }
        }
        return mask;
    }

    if (windowing.max_full_rate_pose_window == 0 ||
        windowing.historical_keyframe_stride <= 1 ||
        n <= windowing.max_full_rate_pose_window) {
        for (size_t k = 0; k < n; ++k) {
            if (is_selectable_pose(trajectory[k], k)) {
                mask[k] = 1;
            }
        }
        return mask;
    }

    const size_t open_window = std::max<size_t>(
        windowing.min_open_loop_window_floor,
        windowing.open_loop_sliding_pose_window
    );
    const size_t recent_start = (n > open_window) ? (n - open_window) : 0;
    const size_t max_hist_kf = std::max<size_t>(1, windowing.max_historical_keyframes);
    const size_t stride = std::max<size_t>(
        windowing.historical_keyframe_stride,
        recent_start / max_hist_kf
    );

    if (is_selectable_pose(trajectory[0], 0)) {
        mask[0] = 1;
    }
    for (size_t k = 0; k < recent_start; k += stride) {
        if (is_selectable_pose(trajectory[k], k)) {
            mask[k] = 1;
        }
    }
    for (size_t k = recent_start; k < n; ++k) {
        if (is_selectable_pose(trajectory[k], k)) {
            mask[k] = 1;
        }
    }

    // Preserve historical relocalization recovery poses and their immediately preceding valid pose
    // so cross-gap landmark bridges are never strided out of the active graph.
    for (size_t k = 1; k < n; ++k) {
        if (!trajectory[k].odometry_chain_broken || !is_selectable_pose(trajectory[k], k)) {
            continue;
        }
        mask[k] = 1;
        for (size_t prev = k; prev-- > 0;) {
            if (is_selectable_pose(trajectory[prev], prev)) {
                mask[prev] = 1;
                break;
            }
        }
    }

    const double max_cone_var_m2 = utils::siValue(max_cone_factor_variance);

    // Ensure every active landmark has sufficient Pass-1 observations on active poses for triangulation.
    for (const mapping::GlobalLandmark& lm : landmarks) {
        if (!lm.is_active() || lm.observation_history.empty()) {
            continue;
        }
        size_t first_idx = n;
        size_t last_pass1_idx = n;
        size_t min_range_idx = n;
        size_t active_pass1_count = 0;
        double min_range_m = std::numeric_limits<double>::infinity();
        uint64_t prev_frame = lm.observation_history.front().frame_index;

        for (const mapping::LandmarkObservationRecord& rec : lm.observation_history) {
            if (cadence.reobservation_min_frame_gap > 0 &&
                rec.frame_index > prev_frame &&
                (rec.frame_index - prev_frame) >= cadence.reobservation_min_frame_gap) {
                break;
            }
            prev_frame = rec.frame_index;

            const std::optional<size_t> k_opt = pose_lookup.find(rec.pose_id);
            if (!k_opt.has_value()) {
                continue;
            }
            const size_t k = *k_opt;
            if (first_idx == n) {
                first_idx = k;
            }
            last_pass1_idx = k;
            const double obs_var =
                utils::siValue(rec.local_observation.covariance).trace();
            const double r =
                utils::siValue(rec.local_observation.position).norm();
            if (obs_var <= max_cone_var_m2) {
                if (mask[k] != 0) {
                    ++active_pass1_count;
                }
                if (r < min_range_m) {
                    min_range_m = r;
                    min_range_idx = k;
                }
            }
        }

        if (active_pass1_count < windowing.min_active_pass1_obs_per_landmark) {
            if (first_idx < n && is_selectable_pose(trajectory[first_idx], first_idx)) {
                mask[first_idx] = 1;
            }
            if (min_range_idx < n && is_selectable_pose(trajectory[min_range_idx], min_range_idx)) {
                mask[min_range_idx] = 1;
            }
            if (last_pass1_idx < n && is_selectable_pose(trajectory[last_pass1_idx], last_pass1_idx)) {
                mask[last_pass1_idx] = 1;
            }
        }
    }

    return mask;
}

} // namespace estimator
