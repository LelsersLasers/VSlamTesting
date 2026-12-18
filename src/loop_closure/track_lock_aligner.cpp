#include "loop_closure/track_lock_aligner.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#include "geometry/covariance.hpp"
#include "geometry/kabsch.hpp"
#include "loop_closure/constellation_matcher.hpp"

namespace loop_closure {

namespace {

struct LockedInterPassCorrespondence {
    VerifiedLandmarkCorrespondence correspondence{};
    double inverse_variance_weight{1.0};
};

// Collects active multi-pass locked correspondences when local tracks already own earlier-pass Confirmed landmarks.
[[nodiscard]] std::vector<LockedInterPassCorrespondence> collect_locked_inter_pass_correspondences(
    std::span<const tracking::ConeTrack> tracks,
    std::span<const mapping::GlobalLandmark> landmarks,
    uint64_t current_frame,
    const geometry::Pose2d& current_pose,
    const LoopClosureConfig& config
) {
    std::vector<LockedInterPassCorrespondence> locked;
    for (const mapping::GlobalLandmark& lm : landmarks) {
        if (lm.status != mapping::LandmarkStatus::Confirmed ||
            !lm.latest_track_id.has_value()) {
            continue;
        }
        if (current_frame < lm.created_frame + config.reobservation_min_frame_gap ||
            current_frame > lm.last_observed_frame + config.recent_track_lock_frames) {
            continue;
        }
        for (const tracking::ConeTrack& t : tracks) {
            if (t.missed_frames == 0 &&
                t.matched_detection_id.has_value() &&
                t.id == *lm.latest_track_id) {
                const utils::Position2d proj_world =
                    current_pose.transform_point(t.latest_observation.position);
                const double obs_var_m2 =
                    utils::siValue(t.latest_observation.covariance).trace();
                const double lm_local_var_m2 =
                    geometry::invert_2x2_spd(lm.local_information).trace();
                const double total_var_m2 = std::max(
                    config.kabsch_min_point_variance_m2,
                    obs_var_m2 + lm_local_var_m2
                );
                locked.push_back(LockedInterPassCorrespondence{
                    .correspondence = VerifiedLandmarkCorrespondence{
                        .track_id = t.id,
                        .detection_id = *t.matched_detection_id,
                        .landmark_id = lm.id,
                        .landmark_created_pose_id = lm.created_pose_id,
                        .landmark_created_frame = lm.created_frame,
                        .color = lm.color,
                        .local_position = t.latest_observation.position,
                        .world_landmark_position = lm.position,
                        .projected_world_position = proj_world,
                        .residual_distance = utils::distance(proj_world, lm.position),
                        .mahalanobis_distance = 0.0
                    },
                    .inverse_variance_weight = 1.0 / total_var_m2
                });
                break;
            }
        }
    }
    return locked;
}

} // namespace

TrackLockAlignmentOutcome align_from_locked_tracks(
    std::span<const tracking::ConeTrack> tracks,
    std::span<const mapping::GlobalLandmark> landmarks,
    uint64_t current_frame,
    const odometry::OdometryResult& predicted_odometry,
    bool in_closed_loop,
    bool allow_phase2_track_lock,
    const LoopClosureResult& base_result,
    const LoopClosureConfig& config
) {
    TrackLockAlignmentOutcome out{};
    const std::vector<LockedInterPassCorrespondence> locked_pairs =
        collect_locked_inter_pass_correspondences(
            tracks,
            landmarks,
            current_frame,
            predicted_odometry.current_pose,
            config
        );
    const size_t active_mp_locks = locked_pairs.size();
    out.active_lock_count = active_mp_locks;

    if (!allow_phase2_track_lock ||
        !(active_mp_locks >= 2 || (active_mp_locks == 1 && in_closed_loop))) {
        return out;
    }

    const Eigen::Vector2d pred_pos_m = utils::siValue(predicted_odometry.current_pose.translation);
    const double pred_yaw_rad = utils::siValue(predicted_odometry.current_pose.yaw);

    LoopClosureResult p2_res = base_result;
    std::vector<VerifiedLandmarkCorrespondence> locked_corrs;
    locked_corrs.reserve(active_mp_locks);

    std::vector<Eigen::Vector2d> src_pts;
    std::vector<Eigen::Vector2d> dst_pts;
    std::vector<double> weights;
    src_pts.reserve(active_mp_locks);
    dst_pts.reserve(active_mp_locks);
    weights.reserve(active_mp_locks);

    double sum_w = 0.0;
    Eigen::Vector2d mean_loc = Eigen::Vector2d::Zero();
    Eigen::Vector2d mean_world = Eigen::Vector2d::Zero();
    Eigen::Vector2d unweighted_mean_loc = Eigen::Vector2d::Zero();
    uint64_t earliest_frame = current_frame;
    std::optional<utils::PoseId> earliest_pose_id{};

    for (const LockedInterPassCorrespondence& lp : locked_pairs) {
        const VerifiedLandmarkCorrespondence& c = lp.correspondence;
        const double w = lp.inverse_variance_weight;
        const Eigen::Vector2d loc_m = utils::siValue(c.local_position);
        const Eigen::Vector2d world_m = utils::siValue(c.world_landmark_position);
        src_pts.push_back(loc_m);
        dst_pts.push_back(world_m);
        weights.push_back(w);
        sum_w += w;
        mean_loc += w * loc_m;
        mean_world += w * world_m;
        unweighted_mean_loc += loc_m;
        if (c.landmark_created_frame < earliest_frame) {
            earliest_frame = c.landmark_created_frame;
            earliest_pose_id = c.landmark_created_pose_id;
        }
        locked_corrs.push_back(c);
    }
    mean_loc /= std::max(1.0e-9, sum_w);
    mean_world /= std::max(1.0e-9, sum_w);
    unweighted_mean_loc /= static_cast<double>(active_mp_locks);

    double aligned_yaw_rad = pred_yaw_rad;
    double yaw_corr_abs_rad = 0.0;
    if (active_mp_locks >= 2) {
        double spread_sq = 0.0;
        double lon_spread_sq = 0.0;
        for (const Eigen::Vector2d& p_loc : src_pts) {
            const Eigen::Vector2d dl_u = p_loc - unweighted_mean_loc;
            spread_sq += dl_u.squaredNorm();
            lon_spread_sq += dl_u.x() * dl_u.x();
        }
        // Monocular cameras have tight lateral bearing precision but larger longitudinal depth
        // noise: a 2-cone cross-track gate at the same forward range (lon_spread_sq ~ 0) cannot
        // constrain yaw accurately without turning depth noise into bogus rotation + lever-arm
        // lateral shift. Require either >= 3 cones or longitudinal baseline separation for 2 cones.
        const bool bearing_constrains_yaw =
            (active_mp_locks >= config.min_track_lock_full_bearing_cones) ||
            (lon_spread_sq >=
             config.min_track_lock_lon_spread_ratio * config.min_track_lock_kabsch_spread_m2);
        if (spread_sq >= config.min_track_lock_kabsch_spread_m2 && bearing_constrains_yaw) {
            if (const std::optional<geometry::Pose2d> kabsch_pose =
                    geometry::solve_weighted_kabsch_se2(src_pts, dst_pts, weights)) {
                const double kabsch_yaw = utils::siValue(kabsch_pose->yaw);
                const double dyaw = wrap_angle_rad(kabsch_yaw - pred_yaw_rad);
                if (std::abs(dyaw) <= utils::siValue(config.max_pose_yaw_correction)) {
                    aligned_yaw_rad = kabsch_yaw;
                    yaw_corr_abs_rad = std::abs(dyaw);
                    out.yaw_observable = true;
                }
            }
        }
    }

    // Validate BOTH yaw and translation bounds before applying the rigid SE(2) update atomically.
    const Eigen::Matrix2d r_aligned =
        geometry::Pose2d{.yaw = utils::angle(aligned_yaw_rad)}.rotation_matrix();
    const Eigen::Vector2d aligned_t = mean_world - r_aligned * mean_loc;
    const double shift_m = (aligned_t - pred_pos_m).norm();
    const bool shift_within_bounds =
        (shift_m <= utils::siValue(config.max_track_lock_translation_correction));
    double sum_sq_res_m2 = 0.0;
    if (shift_within_bounds) {
        p2_res.aligned_odometry.current_pose.yaw = utils::angle(aligned_yaw_rad);
        p2_res.aligned_odometry.current_pose.translation = utils::pos2d(aligned_t);
        p2_res.diagnostics.pose_yaw_correction = utils::angle(yaw_corr_abs_rad);
        p2_res.diagnostics.pose_translation_correction = utils::length(shift_m);
        for (VerifiedLandmarkCorrespondence& c : locked_corrs) {
            c.projected_world_position =
                p2_res.aligned_odometry.current_pose.transform_point(c.local_position);
            c.residual_distance =
                utils::distance(c.projected_world_position, c.world_landmark_position);
            const double r_m = utils::siValue(c.residual_distance);
            sum_sq_res_m2 += r_m * r_m;
        }
    } else {
        for (const VerifiedLandmarkCorrespondence& c : locked_corrs) {
            const double r_m = utils::siValue(c.residual_distance);
            sum_sq_res_m2 += r_m * r_m;
        }
    }

    const double p2_rms_m = std::sqrt(sum_sq_res_m2 / static_cast<double>(active_mp_locks));
    if (shift_within_bounds && p2_rms_m <= utils::siValue(config.max_verified_rms_residual)) {
        out.anchor_valid = true;
        out.mean_local_m = mean_loc;
        out.mean_world_m = mean_world;
    }

    p2_res.status = LoopClosureStatus::TrackingClosedLoop;
    p2_res.allow_inter_pass_reobservation = true;
    p2_res.closure_triggered_this_frame = !in_closed_loop;
    p2_res.earliest_matched_pose_id = earliest_pose_id;
    p2_res.earliest_matched_frame = earliest_frame;
    p2_res.active_correspondences = std::move(locked_corrs);
    p2_res.diagnostics.status = p2_res.status;
    p2_res.diagnostics.verified_inlier_count = active_mp_locks;
    p2_res.diagnostics.verified_rms_residual = utils::length(p2_rms_m);

    out.full_se2_healthy =
        out.yaw_observable &&
        shift_within_bounds &&
        (p2_rms_m <= utils::siValue(config.max_verified_rms_residual));
    out.result = std::move(p2_res);
    return out;
}

} // namespace loop_closure
