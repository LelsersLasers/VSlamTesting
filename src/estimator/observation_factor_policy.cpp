#include "estimator/observation_factor_policy.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <optional>

#include "geometry/frames.hpp"
#include "slam/factors.hpp"
#include "slam/robust_loss.hpp"
#include "slam/variable_ids.hpp"

namespace estimator {

namespace {

// Partitioning summary for a landmark's in-graph observations across continuous passes.
struct ObservationPassPartition {
    std::vector<size_t> pass_obs_counts{};
    std::vector<double> pass_min_range_m{};
    size_t num_passes{1};
};

// Conditions a vehicle-frame cone measurement covariance using Schur-complement lateral bearing decoupling
// and equicorrelation longitudinal depth inflation $1 + \rho_x (\min(N, N_{\max}) - 1)$.
[[nodiscard]] Eigen::Matrix2d build_cone_factor_covariance(
    const camera::LocalConeObservation& local_obs,
    size_t observation_count_for_landmark,
    const ObservationWeightingConfig& obs_config
) noexcept {
    const Eigen::Matrix2d raw_cov = utils::siValue(local_obs.covariance);
    const size_t max_corr = std::max<size_t>(1, obs_config.max_correlated_depth_frames);
    const size_t capped_count =
        std::max<size_t>(1, std::min(observation_count_for_landmark, max_corr));
    const double rho = std::max(0.0, obs_config.depth_correlation_rho);
    const double depth_corr_scale = 1.0 + rho * static_cast<double>(capped_count - 1);
    const double floor_x_m = std::max(0.0, utils::siValue(obs_config.cone_longitudinal_sigma_floor));

    const Eigen::Matrix2d decoupled = geometry::decouple_vehicle_ray_covariance(
        raw_cov,
        utils::length(0.0),
        obs_config.cone_lateral_sigma_floor,
        obs_config.uncorrelated_radial_lateral_weight
    );

    Eigen::Matrix2d cov = Eigen::Matrix2d::Zero();
    cov(0, 0) = std::max(
        1.0e-6,
        depth_corr_scale * raw_cov(0, 0) + floor_x_m * floor_x_m
    );
    cov(1, 1) = decoupled(1, 1);

    if (observation_count_for_landmark > 1) {
        const double gain =
            std::clamp(obs_config.repeated_observation_information_gain, 0.02, 1.0);
        cov(1, 1) /= gain;
    }
    return cov;
}

// Collects unique in-graph pose observations passing `max_cone_factor_variance` and counts
// valid historical observations on fixed poses outside the active pose mask.
void collect_valid_landmark_observations(
    const mapping::GlobalLandmark& lm,
    const PoseIndexLookup& pose_lookup,
    const std::vector<uint8_t>& active_pose_mask,
    std::vector<uint32_t>& pose_seen_stamp,
    uint32_t current_stamp,
    double max_cone_var_m2,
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
    uint64_t reobservation_min_frame_gap
) {
    ObservationPassPartition part;
    part.pass_obs_counts.assign(valid_records.size(), valid_records.size());
    part.pass_min_range_m.assign(valid_records.size(), 100.0);
    part.num_passes = 0;

    if (valid_records.empty()) {
        return part;
    }

    size_t pass_start = 0;
    for (size_t i = 1; i <= valid_records.size(); ++i) {
        const bool pass_boundary =
            (i == valid_records.size()) ||
            (reobservation_min_frame_gap > 0 &&
             valid_records[i]->frame_index > valid_records[i - 1]->frame_index &&
             (valid_records[i]->frame_index - valid_records[i - 1]->frame_index) >=
                 reobservation_min_frame_gap);
        if (pass_boundary) {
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

// Checks whether a later-pass observation's heading is compatible with Pass 1 at matching range.
[[nodiscard]] bool is_reobservation_heading_compatible(
    const mapping::GlobalLandmark& lm,
    uint64_t pass1_last_frame,
    const mapping::LandmarkObservationRecord& rec,
    const slam::State& initial_state,
    const slam::State* warm_start_state,
    const ObservationWeightingConfig& obs_config,
    uint64_t reobservation_min_frame_gap
) {
    if (lm.observation_history.empty()) {
        return true;
    }

    const uint64_t first_frame = lm.observation_history.front().frame_index;
    const bool is_later_pass_obs =
        (rec.frame_index > pass1_last_frame) ||
        (rec.frame_index >= first_frame + obs_config.min_inter_pass_yaw_gate_frames);
    if (!is_later_pass_obs) {
        return true;
    }

    const double obs_r = utils::siValue(rec.local_observation.position).norm();
    const mapping::LandmarkObservationRecord* best_pass1_rec =
        lm.find_pass1_observation_at_range(obs_r, reobservation_min_frame_gap);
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

    return effective_dyaw <= utils::siValue(obs_config.max_reobservation_heading_diff);
}

} // namespace

size_t count_shared_landmarks(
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

LandmarkFactorCounts add_landmark_cone_factors(
    const std::vector<mapping::GlobalLandmark>& landmarks,
    const PoseIndexLookup& pose_lookup,
    const std::vector<uint8_t>& active_pose_mask,
    bool need_multiview_summary,
    const ObservationWeightingConfig& obs_config,
    const WindowingConfig& windowing,
    const CadenceConfig& cadence,
    const SlamBuildContext& context,
    slam::State& initial_state,
    slam::FactorGraph& graph,
    std::vector<PoseMultiviewSummary>& multiview_per_pose
) {
    LandmarkFactorCounts counts;

    const std::shared_ptr<const slam::RobustLoss> cone_loss =
        (obs_config.huber_cone_threshold > 0.0)
            ? std::make_shared<const slam::HuberLoss>(obs_config.huber_cone_threshold)
            : nullptr;
    const std::shared_ptr<const slam::RobustLoss> multipass_loss =
        (obs_config.huber_cone_threshold > 0.0 && obs_config.multipass_huber_threshold > 0.0)
            ? std::make_shared<const slam::HuberLoss>(obs_config.multipass_huber_threshold)
            : cone_loss;

    const bool closed_loop_anchored = context.is_closed_loop_anchored();
    const bool use_physical_depth_discount = (obs_config.depth_correlation_rho > 0.0);
    const double excess_margin_m = std::max(0.0, utils::siValue(obs_config.excess_range_margin));
    const double base_prior_sigma_m =
        std::max(1.0e-3, utils::siValue(windowing.anchored_landmark_prior_sigma));
    const double max_cone_var_m2 = utils::siValue(obs_config.max_cone_factor_variance);
    const double reobs_floor_m =
        std::max(0.0, utils::siValue(windowing.anchored_reobs_sigma_floor));

    std::vector<uint32_t> pose_seen_stamp(active_pose_mask.size(), 0);
    uint32_t current_stamp = 0;
    std::vector<const mapping::LandmarkObservationRecord*> valid_records;
    std::vector<size_t> valid_pose_indices;
    valid_records.reserve(64);
    valid_pose_indices.reserve(64);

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
            max_cone_var_m2,
            valid_records,
            valid_pose_indices,
            historical_obs_count
        );
        if (valid_records.empty()) {
            continue;
        }

        utils::Position2d init_lm_pos = lm.position;
        if (context.warm_start_state != nullptr && context.warm_start_state->contains(lm_var)) {
            init_lm_pos = context.warm_start_state->landmark(lm_var);
        }
        const bool has_fixed_anchor_pos =
            (context.anchored_landmark_positions != nullptr) &&
            context.anchored_landmark_positions->contains(lm_var);
        const bool anchored_by_fixed_history =
            closed_loop_anchored &&
            (historical_obs_count > 0 || has_fixed_anchor_pos) &&
            ((context.warm_start_state != nullptr && context.warm_start_state->contains(lm_var)) ||
             has_fixed_anchor_pos);

        bool landmark_registered = false;
        auto ensure_landmark_registered = [&]() {
            if (!landmark_registered) {
                initial_state.set_landmark(lm_var, init_lm_pos);
                ++counts.landmark_variables;
                landmark_registered = true;
                if (anchored_by_fixed_history) {
                    const utils::Position2d prior_lm_pos = has_fixed_anchor_pos
                        ? context.anchored_landmark_positions->at(lm_var)
                        : init_lm_pos;
                    const size_t effective_hist_obs = std::max<size_t>(
                        1,
                        std::min<size_t>(
                            std::max<size_t>(historical_obs_count, 1),
                            windowing.max_historical_obs_per_landmark
                        )
                    );
                    const double scaled_var_m2 =
                        (base_prior_sigma_m * base_prior_sigma_m) /
                        static_cast<double>(effective_hist_obs);
                    const Eigen::Matrix2d lm_prior_cov =
                        scaled_var_m2 * Eigen::Matrix2d::Identity();
                    graph.emplace_factor<slam::LandmarkPriorFactor>(
                        lm_var,
                        prior_lm_pos,
                        lm_prior_cov
                    );
                    ++counts.prior_factors;
                    ++counts.anchored_landmarks;
                }
            }
        };

        const ObservationPassPartition partition =
            partition_observation_passes(valid_records, cadence.reobservation_min_frame_gap);
        const uint64_t pass1_last_frame = lm.pass1_last_frame(cadence.reobservation_min_frame_gap);
        const bool is_multiview = (valid_records.size() + historical_obs_count >= 2);
        const bool is_multipass =
            (partition.num_passes >= 2) ||
            (anchored_by_fixed_history &&
             !lm.observation_history.empty() &&
             valid_records.back()->frame_index >=
                 lm.observation_history.front().frame_index + cadence.reobservation_min_frame_gap);

        for (size_t idx = 0; idx < valid_records.size(); ++idx) {
            const mapping::LandmarkObservationRecord* rec = valid_records[idx];
            if (!is_reobservation_heading_compatible(
                    lm,
                    pass1_last_frame,
                    *rec,
                    initial_state,
                    context.warm_start_state,
                    obs_config,
                    cadence.reobservation_min_frame_gap
                )) {
                continue;
            }

            const size_t pose_idx = valid_pose_indices[idx];
            const utils::VariableId pose_var = slam::pose_variable_id(rec->pose_id);
            const double obs_r = utils::siValue(rec->local_observation.position).norm();

            Eigen::Matrix2d obs_cov = build_cone_factor_covariance(
                rec->local_observation,
                partition.pass_obs_counts[idx],
                obs_config
            );
            if (use_physical_depth_discount) {
                const double excess_r =
                    std::max(0.0, obs_r - (partition.pass_min_range_m[idx] + excess_margin_m));
                const double span_inflate =
                    1.0 + obs_config.excess_range_weight_quad_scale * excess_r * excess_r;
                if (anchored_by_fixed_history) {
                    // Keep vehicle-frame anisotropic bearing vs. depth noise while adding a physical
                    // map-to-observation floor in quadrature so tight lateral bearing locks pose onto
                    // the anchored map without pitch-depth smear or sub-decimeter calibration stiffness.
                    obs_cov(0, 0) += reobs_floor_m * reobs_floor_m;
                    obs_cov(1, 1) += reobs_floor_m * reobs_floor_m;
                    obs_cov *= span_inflate;
                } else if (is_multipass) {
                    const double pass_weight =
                        obs_config.multi_pass_depth_discount_weight * span_inflate;
                    const double iso_var = 0.5 * (obs_cov(0, 0) + obs_cov(1, 1));
                    obs_cov = (pass_weight * iso_var) * Eigen::Matrix2d::Identity();
                } else {
                    obs_cov *= (obs_config.single_pass_depth_discount_weight * span_inflate);
                }
            }

            const std::shared_ptr<const slam::RobustLoss>& factor_loss =
                (use_physical_depth_discount && is_multipass && !anchored_by_fixed_history)
                    ? multipass_loss
                    : cone_loss;
            ensure_landmark_registered();
            graph.emplace_factor<slam::Pose2dPoint2dFactor>(
                pose_var,
                lm_var,
                rec->local_observation.position,
                obs_cov,
                factor_loss
            );
            ++counts.cone_factors;

            if (need_multiview_summary && is_multiview) {
                multiview_per_pose[pose_idx].landmark_ids.push_back(lm.id);
                multiview_per_pose[pose_idx].local_positions_m.push_back(
                    utils::siValue(rec->local_observation.position)
                );
            }
        }
    }

    return counts;
}

} // namespace estimator
