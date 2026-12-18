#include "estimator/slam_problem_builder.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include "geometry/frames.hpp"
#include "slam/factors.hpp"
#include "slam/robust_loss.hpp"
#include "slam/variable_ids.hpp"
#include "utils/ids.hpp"

namespace estimator {

namespace {

// Per-pose summary of constraining multi-view landmarks (landmarks observed by >= 2 poses in the graph).
// Because landmarks are iterated once in outer order and observations are deduplicated per pose,
// `landmark_ids` is naturally sorted in ascending order of insertion without needing a hash set.
struct PoseMultiviewSummary {
    std::vector<utils::LandmarkId> landmark_ids{};
    std::vector<Eigen::Vector2d> local_positions_m{};
};

// Partitioning summary for a landmark's in-graph observations across continuous passes.
struct ObservationPassPartition {
    std::vector<size_t> pass_obs_counts{};
    std::vector<double> pass_min_range_m{};
    size_t num_passes = 1;
    size_t pass1_end_index = 0;
};

// Fast O(1) / O(log N) lookup from PoseId to trajectory index avoiding std::unordered_map allocations.
class PoseIndexLookup {
public:
    explicit PoseIndexLookup(const std::vector<odometry::TrajectoryNode>& trajectory) {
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
            std::ranges::sort(this->sorted_pairs_, {}, & std::pair<utils::PoseId, size_t>::first);
        }
    }

    [[nodiscard]] std::optional<size_t> find(utils::PoseId id) const noexcept {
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

private:
    static constexpr size_t INVALID_INDEX = std::numeric_limits<size_t>::max();
    std::vector<size_t> direct_lut_{};
    std::vector<std::pair<utils::PoseId, size_t>> sorted_pairs_{};
};

// Counts landmarks present in both pose summaries using a two-pointer scan on sorted landmark_ids.
[[nodiscard]] size_t count_shared_landmarks(
    const PoseMultiviewSummary& prev_summary,
    const PoseMultiviewSummary& curr_summary
) noexcept {
    size_t shared = 0;
    size_t i = 0;
    size_t j = 0;
    const auto& a = prev_summary.landmark_ids;
    const auto& b = curr_summary.landmark_ids;
    while (i < a.size() && j < b.size()) {
        if (a[i] == b[j]) {
            ++shared;
            ++i;
            ++j;
        } else if (a[i] < b[j]) {
            ++i;
        } else {
            ++j;
        }
    }
    return shared;
}

// Builds a diagonal $3 \times 3$ fallback relative-pose covariance matrix.
[[nodiscard]] Eigen::Matrix3d build_fallback_relative_covariance(
    const SlamBackendConfig& config
) noexcept {
    const double trans_sigma_m =
        std::max(1.0e-4, utils::siValue(config.fallback_rel_trans_sigma));
    const double yaw_sigma_rad =
        std::max(1.0e-4, utils::siValue(config.fallback_rel_yaw_sigma));

    Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
    cov(0, 0) = trans_sigma_m * trans_sigma_m;
    cov(1, 1) = trans_sigma_m * trans_sigma_m;
    cov(2, 2) = yaw_sigma_rad * yaw_sigma_rad;
    return cov;
}

// Regularizes a $3 \times 3$ relative pose covariance so it is strictly symmetric positive-definite.
[[nodiscard]] Eigen::Matrix3d sanitize_relative_covariance(
    const Eigen::Matrix3d& raw_cov,
    const SlamBackendConfig& config
) noexcept {
    if (!raw_cov.allFinite() || raw_cov.isZero(1.0e-12)) {
        return build_fallback_relative_covariance(config);
    }

    Eigen::Matrix3d sym = 0.5 * (raw_cov + raw_cov.transpose());
    sym(0, 0) = std::max(1.0e-6, sym(0, 0));
    sym(1, 1) = std::max(1.0e-6, sym(1, 1));
    sym(2, 2) = std::max(1.0e-7, sym(2, 2));
    return sym;
}

// Selects the non-double-counting $3 \times 3$ covariance for an unconstrained/weakly-constrained step $(k-1 \to k)$.
[[nodiscard]] Eigen::Matrix3d compute_non_double_counted_relative_covariance(
    const odometry::TrajectoryNode& node,
    size_t shared_multiview_count,
    const SlamBackendConfig& config
) noexcept {
    const Eigen::Matrix3d fallback_cov = build_fallback_relative_covariance(config);

    // When registration succeeded using additional unmapped tracks not shared as multi-view landmarks,
    // inflate registration covariance so shared cones' Fisher information is subtracted out.
    if (node.pose_observable &&
        node.inlier_count > shared_multiview_count &&
        !node.relative_covariance.is_zero(1.0e-12)) {
        const size_t unmapped_inliers = node.inlier_count - shared_multiview_count;
        const double inflation =
            static_cast<double>(node.inlier_count) /
            static_cast<double>(unmapped_inliers);
        return sanitize_relative_covariance(inflation * node.relative_covariance.matrix, config);
    }

    // For coasting/lost frames or degenerate narrow-spread frames where all tracks are already in the graph,
    // use at least the weak motion-continuity fallback covariance so cone information is never double-counted.
    if (!node.relative_covariance.is_zero(1.0e-12) && node.relative_covariance.all_finite()) {
        Eigen::Matrix3d cov = sanitize_relative_covariance(node.relative_covariance.matrix, config);
        cov(0, 0) = std::max(cov(0, 0), fallback_cov(0, 0));
        cov(1, 1) = std::max(cov(1, 1), fallback_cov(1, 1));
        cov(2, 2) = std::max(cov(2, 2), fallback_cov(2, 2));
        return cov;
    }

    return fallback_cov;
}

// Conditions a vehicle-frame cone measurement covariance using Schur-complement lateral bearing decoupling
// and equicorrelation longitudinal depth inflation $1 + \rho_x (\min(N, N_{\max}) - 1)$.
[[nodiscard]] Eigen::Matrix2d build_cone_factor_covariance(
    const camera::LocalConeObservation& local_obs,
    size_t observation_count_for_landmark,
    const SlamBackendConfig& config
) noexcept {
    const Eigen::Matrix2d raw_cov = utils::siValue(local_obs.covariance);
    const size_t max_corr = std::max<size_t>(1, config.max_correlated_depth_frames);
    const size_t capped_count =
        std::max<size_t>(1, std::min(observation_count_for_landmark, max_corr));
    const double rho = std::max(0.0, config.depth_correlation_rho);
    const double depth_corr_scale = 1.0 + rho * static_cast<double>(capped_count - 1);
    const double floor_x_m = std::max(0.0, utils::siValue(config.cone_longitudinal_sigma_floor));

    const Eigen::Matrix2d decoupled = geometry::decouple_vehicle_ray_covariance(
        raw_cov,
        utils::length(0.0),
        config.cone_lateral_sigma_floor,
        config.uncorrelated_radial_lateral_weight
    );

    Eigen::Matrix2d cov = Eigen::Matrix2d::Zero();
    cov(0, 0) = std::max(
        1.0e-6,
        depth_corr_scale * raw_cov(0, 0) + floor_x_m * floor_x_m
    );
    cov(1, 1) = decoupled(1, 1);

    if (observation_count_for_landmark > 1) {
        const double gain =
            std::clamp(config.repeated_observation_information_gain, 0.02, 1.0);
        cov(1, 1) /= gain;
    }
    return cov;
}

// Selects which trajectory poses enter the active factor graph.
// - For trajectories up to `max_full_rate_pose_window`, all poses remain active at 100% rate.
// - When `fix_historical_poses_outside_window` is true (steady-state closed-loop tracking after Lap 1 closure),
//   only the trailing `closed_loop_sliding_pose_window` poses are active variables while older converged poses
//   are held fixed.
// - Otherwise (open-loop / initial full-lap closure beyond `max_full_rate_pose_window`), the trailing
//   `open_loop_sliding_pose_window` poses remain at full rate and older historical poses are subsampled at
//   `historical_keyframe_stride`, retaining extra poses only for landmarks with < 2 strided Pass-1 observations.
[[nodiscard]] std::vector<uint8_t> select_active_pose_mask(
    const std::vector<odometry::TrajectoryNode>& trajectory,
    const std::vector<mapping::GlobalLandmark>& landmarks,
    const PoseIndexLookup& pose_lookup,
    const SlamBackendConfig& config,
    const slam::State* warm_start_state
) {
    const size_t n = trajectory.size();
    std::vector<uint8_t> mask(n, 0);
    if (n == 0) {
        return mask;
    }

    if (config.fix_historical_poses_outside_window &&
        warm_start_state != nullptr &&
        !warm_start_state->empty()) {
        const size_t window = std::max<size_t>(1, config.closed_loop_sliding_pose_window);
        size_t recent_start = (n > window) ? (n - window) : 0;
        if (config.min_active_pose_index > recent_start) {
            recent_start = std::min(config.min_active_pose_index, n - 1);
        }
        for (size_t k = recent_start; k < n; ++k) {
            if (slam::pose_variable_id(trajectory[k].pose_id).is_valid()) {
                mask[k] = 1;
            }
        }
        return mask;
    }

    if (config.max_full_rate_pose_window == 0 ||
        config.historical_keyframe_stride <= 1 ||
        n <= config.max_full_rate_pose_window) {
        for (size_t k = 0; k < n; ++k) {
            if (slam::pose_variable_id(trajectory[k].pose_id).is_valid()) {
                mask[k] = 1;
            }
        }
        return mask;
    }

    const size_t open_window = std::max<size_t>(
        config.min_open_loop_window_floor,
        config.open_loop_sliding_pose_window
    );
    const size_t recent_start = (n > open_window) ? (n - open_window) : 0;
    const size_t max_hist_kf = std::max<size_t>(1, config.max_historical_keyframes);
    const size_t stride = std::max<size_t>(
        config.historical_keyframe_stride,
        recent_start / max_hist_kf
    );

    if (slam::pose_variable_id(trajectory[0].pose_id).is_valid()) {
        mask[0] = 1;
    }
    for (size_t k = 0; k < recent_start; k += stride) {
        if (slam::pose_variable_id(trajectory[k].pose_id).is_valid()) {
            mask[k] = 1;
        }
    }
    for (size_t k = recent_start; k < n; ++k) {
        if (slam::pose_variable_id(trajectory[k].pose_id).is_valid()) {
            mask[k] = 1;
        }
    }

    // Ensure every active landmark has at least 2 Pass-1 observations on active poses for triangulation.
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
            if (config.reobservation_min_frame_gap > 0 &&
                rec.frame_index > prev_frame &&
                (rec.frame_index - prev_frame) >= config.reobservation_min_frame_gap) {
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
            if (obs_var <= utils::siValue(config.max_cone_factor_variance)) {
                if (mask[k] != 0) {
                    ++active_pass1_count;
                }
                if (r < min_range_m) {
                    min_range_m = r;
                    min_range_idx = k;
                }
            }
        }

        if (active_pass1_count < config.min_active_pass1_obs_per_landmark) {
            if (first_idx < n && slam::pose_variable_id(trajectory[first_idx].pose_id).is_valid()) {
                mask[first_idx] = 1;
            }
            if (min_range_idx < n && slam::pose_variable_id(trajectory[min_range_idx].pose_id).is_valid()) {
                mask[min_range_idx] = 1;
            }
            if (last_pass1_idx < n && slam::pose_variable_id(trajectory[last_pass1_idx].pose_id).is_valid()) {
                mask[last_pass1_idx] = 1;
            }
        }
    }

    return mask;
}

// Collects unique in-graph pose observations passing `max_cone_factor_variance` and counts
// valid historical observations on fixed poses outside the active pose mask.
void collect_valid_landmark_observations(
    const mapping::GlobalLandmark& lm,
    const PoseIndexLookup& pose_lookup,
    const std::vector<uint8_t>& active_pose_mask,
    std::vector<uint32_t>& pose_seen_stamp,
    uint32_t current_stamp,
    const SlamBackendConfig& config,
    std::vector<const mapping::LandmarkObservationRecord*>& valid_records,
    std::vector<size_t>& valid_pose_indices,
    size_t& historical_obs_count
) {
    valid_records.clear();
    valid_pose_indices.clear();
    historical_obs_count = 0;

    const mapping::LandmarkObservationRecord* min_var_fallback = nullptr;
    size_t min_var_pose_idx = 0;
    double min_var_trace = std::numeric_limits<double>::infinity();
    const double max_cone_var_m2 = utils::siValue(config.max_cone_factor_variance);

    for (const mapping::LandmarkObservationRecord& rec : lm.observation_history) {
        const std::optional<size_t> pose_idx_opt = pose_lookup.find(rec.pose_id);
        if (!pose_idx_opt.has_value()) {
            continue;
        }
        const size_t pose_idx = *pose_idx_opt;
        if (pose_seen_stamp[pose_idx] == current_stamp) {
            continue;
        }
        pose_seen_stamp[pose_idx] = current_stamp;

        const double obs_var_trace =
            utils::siValue(rec.local_observation.covariance).trace();
        if (active_pose_mask[pose_idx] == 0) {
            if (obs_var_trace <= max_cone_var_m2) {
                ++historical_obs_count;
            }
            continue;
        }

        if (obs_var_trace < min_var_trace) {
            min_var_trace = obs_var_trace;
            min_var_fallback = &rec;
            min_var_pose_idx = pose_idx;
        }
        if (obs_var_trace <= max_cone_var_m2) {
            valid_records.push_back(&rec);
            valid_pose_indices.push_back(pose_idx);
        }
    }
    if (valid_records.empty() && historical_obs_count == 0 && min_var_fallback != nullptr) {
        valid_records.push_back(min_var_fallback);
        valid_pose_indices.push_back(min_var_pose_idx);
    }
}

// Partitions `valid_records` into continuous observation passes separated by `>= reobservation_min_frame_gap`
// so equicorrelated depth inflation and excess-range lever-arm damping apply per pass.
[[nodiscard]] ObservationPassPartition partition_observation_passes(
    const std::vector<const mapping::LandmarkObservationRecord*>& valid_records,
    const SlamBackendConfig& config
) {
    ObservationPassPartition part;
    part.pass_obs_counts.assign(valid_records.size(), valid_records.size());
    part.pass_min_range_m.assign(valid_records.size(), 100.0);
    part.num_passes = 0;
    part.pass1_end_index = valid_records.size();

    if (valid_records.empty()) {
        return part;
    }

    size_t pass_start = 0;
    for (size_t i = 1; i <= valid_records.size(); ++i) {
        const bool pass_boundary =
            (i == valid_records.size()) ||
            (config.reobservation_min_frame_gap > 0 &&
             valid_records[i]->frame_index > valid_records[i - 1]->frame_index &&
             (valid_records[i]->frame_index - valid_records[i - 1]->frame_index) >=
                 config.reobservation_min_frame_gap);
        if (pass_boundary) {
            if (part.num_passes == 0) {
                part.pass1_end_index = i;
            }
            const size_t pass_len = i - pass_start;
            double min_r = 100.0;
            for (size_t j = pass_start; j < i; ++j) {
                const double r =
                    utils::siValue(valid_records[j]->local_observation.position).norm();
                if (r < min_r) {
                    min_r = r;
                }
            }
            for (size_t j = pass_start; j < i; ++j) {
                part.pass_obs_counts[j] = pass_len;
                part.pass_min_range_m[j] = min_r;
            }
            pass_start = i;
            ++part.num_passes;
        }
    }
    return part;
}

// Returns the final frame index of Pass 1 (before the first gap >= reobservation_min_frame_gap).
[[nodiscard]] uint64_t compute_pass1_last_frame(
    const mapping::GlobalLandmark& lm,
    const SlamBackendConfig& config
) noexcept {
    return lm.pass1_last_frame(config.reobservation_min_frame_gap);
}

// Checks whether a later-pass observation's heading is compatible with Pass 1 at matching range.
[[nodiscard]] bool is_reobservation_heading_compatible(
    const mapping::GlobalLandmark& lm,
    uint64_t pass1_last_frame,
    const mapping::LandmarkObservationRecord& rec,
    const slam::State& initial_state,
    const slam::State* warm_start_state,
    const SlamBackendConfig& config
) {
    if (lm.observation_history.empty()) {
        return true;
    }

    const uint64_t first_frame = lm.observation_history.front().frame_index;
    const bool is_later_pass_obs =
        (rec.frame_index > pass1_last_frame) ||
        (rec.frame_index >= first_frame + config.min_inter_pass_yaw_gate_frames);
    if (!is_later_pass_obs) {
        return true;
    }

    const double obs_r = utils::siValue(rec.local_observation.position).norm();
    const mapping::LandmarkObservationRecord* best_pass1_rec =
        lm.find_pass1_observation_at_range(obs_r, config.reobservation_min_frame_gap);
    if (best_pass1_rec == nullptr) {
        return true;
    }

    const utils::VariableId ref_pose_var =
        slam::pose_variable_id(best_pass1_rec->pose_id);
    const utils::VariableId cur_pose_var =
        slam::pose_variable_id(rec.pose_id);

    double state_ref_yaw = utils::siValue(best_pass1_rec->vehicle_yaw_or_zero());
    if (ref_pose_var.is_valid() && initial_state.contains(ref_pose_var)) {
        state_ref_yaw = utils::siValue(initial_state.pose(ref_pose_var).yaw);
    } else if (warm_start_state != nullptr && ref_pose_var.is_valid() &&
               warm_start_state->contains(ref_pose_var)) {
        state_ref_yaw = utils::siValue(warm_start_state->pose(ref_pose_var).yaw);
    }

    const double state_cur_yaw = utils::siValue(initial_state.pose(cur_pose_var).yaw);
    const double state_dyaw = std::abs(utils::siValue(
        geometry::wrap_angle(utils::angle(state_cur_yaw - state_ref_yaw))
    ));
    double effective_dyaw = state_dyaw;

    if (best_pass1_rec->vehicle_yaw.has_value() && rec.vehicle_yaw.has_value()) {
        const double rec_dyaw = std::abs(utils::siValue(
            geometry::wrap_angle(*rec.vehicle_yaw - *best_pass1_rec->vehicle_yaw)
        ));
        effective_dyaw = std::min(state_dyaw, rec_dyaw);
    }

    return effective_dyaw <= utils::siValue(config.max_reobservation_heading_diff);
}

// Adds active 2D landmark variables, historical LandmarkPriorFactors, and ConeObservationFactors to `problem`.
// Returns the count of landmarks anchored by fixed historical observations.
[[nodiscard]] size_t add_landmark_cone_factors(
    const std::vector<mapping::GlobalLandmark>& landmarks,
    const PoseIndexLookup& pose_lookup,
    const std::vector<uint8_t>& active_pose_mask,
    bool need_multiview_summary,
    const SlamBackendConfig& config,
    const slam::State* warm_start_state,
    const std::unordered_map<utils::VariableId, utils::Position2d>* anchored_landmark_positions,
    BuiltSlamProblem& problem,
    std::vector<PoseMultiviewSummary>& multiview_per_pose
) {
    const std::shared_ptr<const slam::RobustLoss> cone_loss =
        (config.huber_cone_threshold > 0.0)
            ? std::make_shared<const slam::HuberLoss>(config.huber_cone_threshold)
            : nullptr;
    const std::shared_ptr<const slam::RobustLoss> multipass_loss =
        (config.huber_cone_threshold > 0.0 && config.multipass_huber_threshold > 0.0)
            ? std::make_shared<const slam::HuberLoss>(config.multipass_huber_threshold)
            : cone_loss;

    const bool use_physical_depth_discount = (config.depth_correlation_rho > 0.0);
    const double excess_margin_m = std::max(0.0, utils::siValue(config.excess_range_margin));
    const double base_prior_sigma_m =
        std::max(1.0e-3, utils::siValue(config.anchored_landmark_prior_sigma));

    std::vector<uint32_t> pose_seen_stamp(active_pose_mask.size(), 0);
    uint32_t current_stamp = 0;
    std::vector<const mapping::LandmarkObservationRecord*> valid_records;
    std::vector<size_t> valid_pose_indices;
    valid_records.reserve(64);
    valid_pose_indices.reserve(64);
    size_t anchored_landmark_count = 0;

    for (const mapping::GlobalLandmark& lm : landmarks) {
        const utils::VariableId lm_var = slam::landmark_variable_id(lm.id);
        if (!lm.is_active() || !lm_var.is_valid()) {
            continue;
        }

        ++current_stamp;
        size_t historical_obs_count = 0;
        collect_valid_landmark_observations(
            lm,
            pose_lookup,
            active_pose_mask,
            pose_seen_stamp,
            current_stamp,
            config,
            valid_records,
            valid_pose_indices,
            historical_obs_count
        );
        if (valid_records.empty()) {
            continue;
        }

        utils::Position2d init_lm_pos = lm.position;
        if (warm_start_state != nullptr && warm_start_state->contains(lm_var)) {
            init_lm_pos = warm_start_state->landmark(lm_var);
        }
        const bool has_fixed_anchor_pos =
            (anchored_landmark_positions != nullptr) &&
            anchored_landmark_positions->contains(lm_var);
        const bool anchored_by_fixed_history =
            config.fix_historical_poses_outside_window &&
            (historical_obs_count > 0 || has_fixed_anchor_pos) &&
            ((warm_start_state != nullptr && warm_start_state->contains(lm_var)) ||
             has_fixed_anchor_pos);
        bool landmark_registered = false;
        auto ensure_landmark_registered = [&]() {
            if (!landmark_registered) {
                problem.initial_state.set_landmark(lm_var, init_lm_pos);
                ++problem.landmark_variable_count;
                landmark_registered = true;
                if (anchored_by_fixed_history) {
                    const utils::Position2d prior_lm_pos = has_fixed_anchor_pos
                        ? anchored_landmark_positions->at(lm_var)
                        : init_lm_pos;
                    const size_t effective_hist_obs = std::max<size_t>(
                        1,
                        std::min<size_t>(
                            std::max<size_t>(historical_obs_count, 1),
                            config.max_historical_obs_per_landmark
                        )
                    );
                    const double scaled_var_m2 =
                        (base_prior_sigma_m * base_prior_sigma_m) /
                        static_cast<double>(effective_hist_obs);
                    const Eigen::Matrix2d lm_prior_cov =
                        scaled_var_m2 * Eigen::Matrix2d::Identity();
                    problem.graph.emplace_factor<slam::LandmarkPriorFactor>(
                        lm_var,
                        prior_lm_pos,
                        lm_prior_cov
                    );
                    ++problem.prior_factor_count;
                    ++anchored_landmark_count;
                }
            }
        };

        const ObservationPassPartition partition =
            partition_observation_passes(valid_records, config);
        const uint64_t pass1_last_frame = compute_pass1_last_frame(lm, config);
        const bool is_multiview = (valid_records.size() + historical_obs_count >= 2);
        const bool is_multipass =
            (partition.num_passes >= 2) ||
            (anchored_by_fixed_history &&
             !lm.observation_history.empty() &&
             valid_records.back()->frame_index >=
                 lm.observation_history.front().frame_index + config.reobservation_min_frame_gap);

        for (size_t idx = 0; idx < valid_records.size(); ++idx) {
            const mapping::LandmarkObservationRecord* rec = valid_records[idx];
            if (!is_reobservation_heading_compatible(
                    lm,
                    pass1_last_frame,
                    *rec,
                    problem.initial_state,
                    warm_start_state,
                    config
                )) {
                continue;
            }

            const size_t pose_idx = valid_pose_indices[idx];
            const utils::VariableId pose_var = slam::pose_variable_id(rec->pose_id);
            const double obs_r = utils::siValue(rec->local_observation.position).norm();

            Eigen::Matrix2d obs_cov = build_cone_factor_covariance(
                rec->local_observation,
                partition.pass_obs_counts[idx],
                config
            );
            if (use_physical_depth_discount) {
                const double excess_r =
                    std::max(0.0, obs_r - (partition.pass_min_range_m[idx] + excess_margin_m));
                const double span_inflate =
                    1.0 + config.excess_range_weight_quad_scale * excess_r * excess_r;
                if (anchored_by_fixed_history) {
                    // Keep vehicle-frame anisotropic bearing vs. depth noise while adding a physical
                    // map-to-observation floor in quadrature so tight lateral bearing locks pose onto
                    // the anchored map without pitch-depth smear or sub-decimeter calibration stiffness.
                    const double reobs_floor_m =
                        std::max(0.0, utils::siValue(config.anchored_reobs_sigma_floor));
                    obs_cov(0, 0) += reobs_floor_m * reobs_floor_m;
                    obs_cov(1, 1) += reobs_floor_m * reobs_floor_m;
                    obs_cov *= span_inflate;
                } else if (is_multipass) {
                    const double pass_weight =
                        config.multi_pass_depth_discount_weight * span_inflate;
                    const double iso_var = 0.5 * (obs_cov(0, 0) + obs_cov(1, 1));
                    obs_cov = (pass_weight * iso_var) * Eigen::Matrix2d::Identity();
                } else {
                    obs_cov *= (config.single_pass_depth_discount_weight * span_inflate);
                }
            }

            const std::shared_ptr<const slam::RobustLoss>& factor_loss =
                (use_physical_depth_discount && is_multipass && !anchored_by_fixed_history)
                    ? multipass_loss
                    : cone_loss;
            ensure_landmark_registered();
            problem.graph.emplace_factor<slam::ConeObservationFactor>(
                pose_var,
                lm_var,
                rec->local_observation.position,
                obs_cov,
                factor_loss
            );
            ++problem.cone_factor_count;

            if (need_multiview_summary && is_multiview) {
                multiview_per_pose[pose_idx].landmark_ids.push_back(lm.id);
                multiview_per_pose[pose_idx].local_positions_m.push_back(
                    utils::siValue(rec->local_observation.position)
                );
            }
        }
    }
    return anchored_landmark_count;
}

// Adds planar circular-arc tangent constraints and variable-dt constant-velocity smoothness priors
// when RelativePoseFactors are disabled.
void add_trajectory_motion_factors(
    const std::vector<odometry::TrajectoryNode>& trajectory,
    const std::vector<size_t>& active_pose_indices,
    const SlamBackendConfig& config,
    BuiltSlamProblem& problem
) {
    if (config.relative_pose_policy != RelativePoseFactorPolicy::Never) {
        return;
    }

    if (utils::siValue(config.planar_arc_lateral_sigma) > 0.0) {
        for (size_t m = 1; m < active_pose_indices.size(); ++m) {
            const size_t k_prev = active_pose_indices[m - 1];
            const size_t k_curr = active_pose_indices[m];
            const utils::VariableId prev_var =
                slam::pose_variable_id(trajectory[k_prev].pose_id);
            const utils::VariableId curr_var =
                slam::pose_variable_id(trajectory[k_curr].pose_id);
            if (!prev_var.is_valid() || !curr_var.is_valid()) {
                continue;
            }
            problem.graph.emplace_factor<slam::PlanarArcMotionFactor>(
                prev_var,
                curr_var,
                config.planar_arc_lateral_sigma
            );
        }
    }

    if (utils::siValue(config.constant_velocity_lon_sigma) > 0.0 &&
        utils::siValue(config.constant_velocity_yaw_sigma) > 0.0) {
        for (size_t m = 2; m < active_pose_indices.size(); ++m) {
            const size_t k_i = active_pose_indices[m - 2];
            const size_t k_j = active_pose_indices[m - 1];
            const size_t k_k = active_pose_indices[m];
            const utils::VariableId p_i = slam::pose_variable_id(trajectory[k_i].pose_id);
            const utils::VariableId p_j = slam::pose_variable_id(trajectory[k_j].pose_id);
            const utils::VariableId p_k = slam::pose_variable_id(trajectory[k_k].pose_id);
            if (!p_i.is_valid() || !p_j.is_valid() || !p_k.is_valid()) {
                continue;
            }

            utils::Duration dt_prev =
                trajectory[k_j].timestamp - trajectory[k_i].timestamp;
            utils::Duration dt_curr =
                trajectory[k_k].timestamp - trajectory[k_j].timestamp;
            if (utils::siValue(dt_prev) <= 1.0e-6 || utils::siValue(dt_curr) <= 1.0e-6) {
                if (trajectory[k_j].frame_index <= trajectory[k_i].frame_index ||
                    trajectory[k_k].frame_index <= trajectory[k_j].frame_index) {
                    continue;
                }
                dt_prev = utils::duration(static_cast<double>(
                    trajectory[k_j].frame_index.value - trajectory[k_i].frame_index.value
                ));
                dt_curr = utils::duration(static_cast<double>(
                    trajectory[k_k].frame_index.value - trajectory[k_j].frame_index.value
                ));
            }

            problem.graph.emplace_factor<slam::ConstantVelocityMotionFactor>(
                p_i,
                p_j,
                p_k,
                dt_prev,
                dt_curr,
                config.constant_velocity_lon_sigma,
                config.constant_velocity_yaw_sigma
            );
        }
    }
}

// Computes the single-step differential-backbone covariance for node `curr_node`.
[[nodiscard]] Eigen::Matrix3d compute_differential_backbone_step_covariance(
    const odometry::TrajectoryNode& curr_node,
    const SlamBackendConfig& config
) noexcept {
    if (!curr_node.pose_observable ||
        !curr_node.relative_covariance.all_finite() ||
        curr_node.relative_covariance.is_zero(1.0e-12)) {
        return build_fallback_relative_covariance(config);
    }
    const double min_trans_var_m2 =
        utils::siValue(config.differential_backbone_min_trans_var);
    const double min_yaw_var_rad2 =
        utils::siValue(config.differential_backbone_min_yaw_var);
    const double base_max_yaw_var_rad2 =
        utils::siValue(config.differential_backbone_max_yaw_var);
    const double max_yaw_var = config.fix_historical_poses_outside_window
        ? std::max(base_max_yaw_var_rad2, utils::siValue(config.closed_loop_max_yaw_var))
        : base_max_yaw_var_rad2;

    const Eigen::Matrix3d raw_sym =
        0.5 * (curr_node.relative_covariance.matrix + curr_node.relative_covariance.matrix.transpose());
    const double raw_vx = std::max(1.0e-12, raw_sym(0, 0));
    const double raw_vy = std::max(1.0e-12, raw_sym(1, 1));
    const double raw_vpsi = std::max(1.0e-12, raw_sym(2, 2));

    const double target_vx = std::max(min_trans_var_m2, raw_vx);
    const double target_vy = std::max(min_trans_var_m2, raw_vy);
    const double target_vpsi = std::clamp(raw_vpsi, min_yaw_var_rad2, max_yaw_var);

    // Rescale symmetrically $S \Sigma S$ to preserve valid off-diagonal $(x, y, \psi)$ correlations and SPDness.
    const Eigen::Vector3d scale(
        std::sqrt(target_vx / raw_vx),
        std::sqrt(target_vy / raw_vy),
        std::sqrt(target_vpsi / raw_vpsi)
    );
    Eigen::Matrix3d rel_cov =
        (scale.asDiagonal() * raw_sym * scale.asDiagonal()).eval();
    rel_cov = 0.5 * (rel_cov + rel_cov.transpose());
    return rel_cov;
}

// Adds RelativePoseFactors between consecutive active poses according to the anti-double-counting policy.
void add_relative_pose_factors(
    const std::vector<odometry::TrajectoryNode>& trajectory,
    const std::vector<size_t>& active_pose_indices,
    const std::vector<PoseMultiviewSummary>& multiview_per_pose,
    const SlamBackendConfig& config,
    BuiltSlamProblem& problem
) {
    if (config.relative_pose_policy == RelativePoseFactorPolicy::Never) {
        return;
    }

    const std::shared_ptr<const slam::RobustLoss> rel_loss =
        (config.huber_relative_pose_threshold > 0.0)
            ? std::make_shared<const slam::HuberLoss>(config.huber_relative_pose_threshold)
            : nullptr;
    const bool use_differential_backbone =
        config.use_differential_backbone && (config.depth_correlation_rho > 0.0);

    for (size_t m = 1; m < active_pose_indices.size(); ++m) {
        const size_t k_prev = active_pose_indices[m - 1];
        const size_t k_curr = active_pose_indices[m];
        const odometry::TrajectoryNode& prev_node = trajectory[k_prev];
        const odometry::TrajectoryNode& curr_node = trajectory[k_curr];
        const utils::VariableId prev_var = slam::pose_variable_id(prev_node.pose_id);
        const utils::VariableId curr_var = slam::pose_variable_id(curr_node.pose_id);
        if (!prev_var.is_valid() || !curr_var.is_valid()) {
            continue;
        }

        // Compose intermediate relative motions when connecting strided historical keyframes (k_curr > k_prev + 1).
        if (k_curr > k_prev + 1) {
            geometry::Pose2d composed_rel = geometry::Pose2d::identity();
            Eigen::Matrix3d composed_cov = Eigen::Matrix3d::Zero();
            for (size_t j = k_prev + 1; j <= k_curr; ++j) {
                const Eigen::Matrix3d step_cov = use_differential_backbone
                    ? compute_differential_backbone_step_covariance(trajectory[j], config)
                    : sanitize_relative_covariance(trajectory[j].relative_covariance.matrix, config);
                composed_cov = geometry::propagate_pose_covariance(
                    composed_rel,
                    composed_cov,
                    trajectory[j].relative_motion,
                    step_cov
                );
                composed_rel = composed_rel.compose(trajectory[j].relative_motion);
            }
            problem.graph.emplace_factor<slam::RelativePoseFactor>(
                prev_var,
                curr_var,
                composed_rel,
                sanitize_relative_covariance(composed_cov, config),
                rel_loss
            );
            ++problem.relative_pose_factor_count;
            continue;
        }

        if (use_differential_backbone) {
            const Eigen::Matrix3d rel_cov =
                compute_differential_backbone_step_covariance(curr_node, config);
            problem.graph.emplace_factor<slam::RelativePoseFactor>(
                prev_var,
                curr_var,
                curr_node.relative_motion,
                rel_cov,
                rel_loss
            );
            ++problem.relative_pose_factor_count;
            continue;
        }

        if (config.relative_pose_policy == RelativePoseFactorPolicy::Always) {
            const Eigen::Matrix3d rel_cov =
                sanitize_relative_covariance(curr_node.relative_covariance.matrix, config);
            problem.graph.emplace_factor<slam::RelativePoseFactor>(
                prev_var,
                curr_var,
                curr_node.relative_motion,
                rel_cov,
                rel_loss
            );
            ++problem.relative_pose_factor_count;
            continue;
        }

        // UnconstrainedPosesOnly: skip RelativePoseFactor when shared multi-view landmarks already
        // constrain pose progression with non-degenerate spatial spread (zero cone double counting).
        const size_t shared_mv = count_shared_landmarks(
            multiview_per_pose[k_prev],
            multiview_per_pose[k_curr]
        );
        const utils::Length mv_spread =
            geometry::compute_rms_point_spread(multiview_per_pose[k_curr].local_positions_m);
        const bool well_constrained_by_cones =
            (shared_mv >= config.min_shared_multiview_landmarks) &&
            (mv_spread >= config.min_multiview_spatial_spread);

        if (well_constrained_by_cones) {
            continue;
        }

        const Eigen::Matrix3d rel_cov = compute_non_double_counted_relative_covariance(
            curr_node,
            shared_mv,
            config
        );
        problem.graph.emplace_factor<slam::RelativePoseFactor>(
            prev_var,
            curr_var,
            curr_node.relative_motion,
            rel_cov,
            rel_loss
        );
        ++problem.relative_pose_factor_count;
    }
}

} // namespace

BuiltSlamProblem build_slam_problem(
    const std::vector<odometry::TrajectoryNode>& trajectory,
    const std::vector<mapping::GlobalLandmark>& landmarks,
    const SlamBackendConfig& config,
    const slam::State* warm_start_state,
    const std::unordered_map<utils::VariableId, utils::Position2d>* anchored_landmark_positions
) {
    BuiltSlamProblem problem;
    if (trajectory.empty()) {
        return problem;
    }

    const PoseIndexLookup pose_lookup(trajectory);
    const std::vector<uint8_t> active_pose_mask =
        select_active_pose_mask(trajectory, landmarks, pose_lookup, config, warm_start_state);

    std::vector<size_t> active_pose_indices;
    active_pose_indices.reserve(trajectory.size());
    for (size_t k = 0; k < trajectory.size(); ++k) {
        if (active_pose_mask[k] != 0) {
            active_pose_indices.push_back(k);
        }
    }
    if (active_pose_indices.empty()) {
        return problem;
    }

    problem.initial_state.reserve(active_pose_indices.size() + landmarks.size());

    // 1. Initialize active SE(2) pose variables (anchored at Pose 0, warm-started when available).
    geometry::Pose2d rolling_pose = trajectory.front().world_from_vehicle;
    for (size_t k = 0; k < trajectory.size(); ++k) {
        const odometry::TrajectoryNode& node = trajectory[k];
        const utils::VariableId pose_var = slam::pose_variable_id(node.pose_id);
        if (k == 0) {
            rolling_pose = node.world_from_vehicle;
        } else if (warm_start_state != nullptr && pose_var.is_valid() &&
                   warm_start_state->contains(pose_var)) {
            rolling_pose = warm_start_state->pose(pose_var);
        } else {
            rolling_pose = rolling_pose.compose(node.relative_motion);
        }

        if (active_pose_mask[k] == 0 || !pose_var.is_valid()) {
            continue;
        }

        const geometry::Pose2d init_pose =
            (k == 0 || warm_start_state == nullptr) ? node.world_from_vehicle : rolling_pose;
        problem.initial_state.set_pose(pose_var, init_pose);
        ++problem.pose_variable_count;
    }

    if (problem.pose_variable_count == 0) {
        return problem;
    }

    // 2. Add active 2D landmark variables and ConeObservationFactors from raw vehicle-frame observations.
    const bool need_multiview_summary =
        (config.relative_pose_policy == RelativePoseFactorPolicy::UnconstrainedPosesOnly) &&
        (!config.use_differential_backbone || config.depth_correlation_rho <= 0.0);
    std::vector<PoseMultiviewSummary> multiview_per_pose(
        need_multiview_summary ? trajectory.size() : 0
    );
    const size_t anchored_landmark_count = add_landmark_cone_factors(
        landmarks,
        pose_lookup,
        active_pose_mask,
        need_multiview_summary,
        config,
        warm_start_state,
        anchored_landmark_positions,
        problem,
        multiview_per_pose
    );

    // 3. Anchor the first active pose to remove global SE(2) gauge freedom.
    // In closed-loop sliding-window mode when >= 2 anchored map landmarks already constrain the
    // global SE(2) gauge, use a soft regularization prior on the window start pose so the window
    // can align smoothly to the map without fighting a rigid historical pin.
    const bool map_anchors_window_gauge =
        config.fix_historical_poses_outside_window &&
        (active_pose_indices.front() > 0) &&
        (anchored_landmark_count >= config.anchored_gauge_min_landmarks);
    const double prior_xy_m = std::max(
        1.0e-7,
        utils::siValue(map_anchors_window_gauge
                           ? config.closed_loop_window_prior_trans_sigma
                           : config.anchor_prior_trans_sigma)
    );
    const double prior_yaw_rad = std::max(
        1.0e-7,
        utils::siValue(map_anchors_window_gauge
                           ? config.closed_loop_window_prior_yaw_sigma
                           : config.anchor_prior_yaw_sigma)
    );
    Eigen::Matrix3d prior_cov = Eigen::Matrix3d::Zero();
    prior_cov(0, 0) = prior_xy_m * prior_xy_m;
    prior_cov(1, 1) = prior_xy_m * prior_xy_m;
    prior_cov(2, 2) = prior_yaw_rad * prior_yaw_rad;

    const odometry::TrajectoryNode& anchor_node = trajectory[active_pose_indices.front()];
    const utils::VariableId anchor_var = slam::pose_variable_id(anchor_node.pose_id);
    if (anchor_var.is_valid() && problem.initial_state.contains(anchor_var)) {
        problem.graph.emplace_factor<slam::PosePriorFactor>(
            anchor_var,
            problem.initial_state.pose(anchor_var),
            prior_cov
        );
        ++problem.prior_factor_count;
    }

    // 4. Add trajectory smoothness factors when RelativePoseFactors are disabled.
    add_trajectory_motion_factors(trajectory, active_pose_indices, config, problem);

    // 5. Add optional RelativePoseFactors according to the anti-double-counting policy.
    add_relative_pose_factors(
        trajectory,
        active_pose_indices,
        multiview_per_pose,
        config,
        problem
    );

    return problem;
}

} // namespace estimator
