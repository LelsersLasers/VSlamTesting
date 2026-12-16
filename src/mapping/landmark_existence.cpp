#include "mapping/landmark_existence.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <vector>

#include <Eigen/Core>

#include "mapping/global_cone_map.hpp"

namespace mapping {

namespace {

// 3D cone frustum projected onto the 2D camera image plane with NMS/occlusion padding bounds.
struct ProjectedConeBox {
    double u_base_px{0.0};
    double v_base_px{0.0};
    double u_top_px{0.0};
    double v_top_px{0.0};
    double u_min_px{0.0};
    double u_max_px{0.0};
    double v_min_px{0.0};
    double v_max_px{0.0};
    double cam_xy_dist_m{0.0};
};

// Computes the effective upper log-odds clamp for a landmark given its closest observed range,
// ensuring confirmation_log_odds_threshold(config) is always strictly reachable even when
// callers override min_observations_to_confirm.
[[nodiscard]] double effective_max_log_odds(
    utils::Length min_observed_range,
    const GlobalMapConfig& config
) noexcept {
    const double confirm_thresh = confirmation_log_odds_threshold(config);
    const double full_cap = std::max(
        config.existence.max_log_odds,
        confirm_thresh + 1.5 * config.existence.hit_log_odds
    );
    if (min_observed_range <= config.existence.far_only_min_range) {
        return full_cap;
    }
    const double far_cap = std::max(
        config.existence.far_only_max_log_odds,
        confirm_thresh + 1.0e-3
    );
    return std::min(full_cap, far_cap);
}

// Projects a vehicle-frame 2D cone position and physical 3D cone frustum (front base contact point at Z_v = 0
// and apex at Z_v = H_cone) into camera pixel coordinates and padded 2D bounding box bounds.
[[nodiscard]] std::optional<ProjectedConeBox> project_cone_pixel_box(
    const utils::Position2d& pos_veh,
    perception::ConeColor color,
    const CameraCalibration& calibration,
    const geometry::CameraToVehicleTransform& cam_to_veh,
    const perception::ConeGeometryConfig& cone_geometry,
    const LandmarkExistenceConfig& existence_cfg
) noexcept {
    if (!calibration.has_observable_metric_scale()) {
        return std::nullopt;
    }

    const Eigen::Vector2d ground_m = utils::siValue(pos_veh);
    const Eigen::Vector3d mount_m = utils::siValue(cam_to_veh.mount_position());
    const Eigen::Vector2d delta_xy = ground_m - mount_m.head<2>();
    const double dist_xy_m = delta_xy.norm();
    const double radius_m = std::max(0.0, utils::siValue(cone_geometry.base_radius_for(color)));
    const double height_m = std::max(0.05, utils::siValue(cone_geometry.height_for(color)));
    if (dist_xy_m <= std::max(1.0e-3, radius_m)) {
        return std::nullopt;
    }

    const Eigen::Vector2d front_xy_m = ground_m - (radius_m / dist_xy_m) * delta_xy;
    const Eigen::Vector3d ray_base_cam = utils::siValue(
        cam_to_veh.vehicle_to_camera_point(utils::pos3d(front_xy_m.x(), front_xy_m.y(), 0.0))
    );
    const Eigen::Vector3d ray_top_cam = utils::siValue(
        cam_to_veh.vehicle_to_camera_point(utils::pos3d(ground_m.x(), ground_m.y(), height_m))
    );
    if (ray_base_cam.z() <= 1.0e-4 || ray_top_cam.z() <= 1.0e-4) {
        return std::nullopt;
    }

    const double u_base =
        calibration.fx_px * (ray_base_cam.x() / ray_base_cam.z()) + calibration.cx_px;
    const double v_base =
        calibration.fy_px * (ray_base_cam.y() / ray_base_cam.z()) + calibration.cy_px;
    const double u_top =
        calibration.fx_px * (ray_top_cam.x() / ray_top_cam.z()) + calibration.cx_px;
    const double v_top =
        calibration.fy_px * (ray_top_cam.y() / ray_top_cam.z()) + calibration.cy_px;
    if (!std::isfinite(u_base) || !std::isfinite(v_base) ||
        !std::isfinite(u_top) || !std::isfinite(v_top)) {
        return std::nullopt;
    }

    const double half_w_px = std::max(2.0, calibration.fx_px * (radius_m / ray_base_cam.z()));
    const double v_low = std::min(v_top, v_base);
    const double v_high = std::max(v_top, v_base);
    const double box_h_px = std::max(4.0, v_high - v_low);
    const double u_center = 0.5 * (u_base + u_top);
    const double pad_u =
        std::max(0.0, existence_cfg.occlusion_width_padding_ratio) * half_w_px +
        std::max(0.0, existence_cfg.occlusion_min_padding_px);
    const double pad_v =
        std::max(0.0, existence_cfg.occlusion_height_padding_ratio) * box_h_px +
        std::max(0.0, existence_cfg.occlusion_min_padding_px);

    return ProjectedConeBox{
        .u_base_px = u_base,
        .v_base_px = v_base,
        .u_top_px = u_top,
        .v_top_px = v_top,
        .u_min_px = u_center - half_w_px - pad_u,
        .u_max_px = u_center + half_w_px + pad_u,
        .v_min_px = v_low - pad_v,
        .v_max_px = v_high + pad_v,
        .cam_xy_dist_m = dist_xy_m
    };
}

// Verifies that both the projected cone base and cone apex lie inside the active unmasked camera image.
[[nodiscard]] bool is_projected_cone_unmasked(
    const ProjectedConeBox& box,
    const CameraCalibration& calibration,
    const perception::RoiMask* roi_mask,
    int32_t border_margin_px
) noexcept {
    if (roi_mask != nullptr && !roi_mask->empty()) {
        return roi_mask->is_pixel_unmasked(box.u_base_px, box.v_base_px, border_margin_px) &&
               roi_mask->is_pixel_unmasked(box.u_top_px, box.v_top_px, border_margin_px);
    }

    const double margin = static_cast<double>(std::max<int32_t>(0, border_margin_px));
    if (calibration.cx_px > margin && calibration.cy_px > margin) {
        const double max_u = 2.0 * calibration.cx_px - margin;
        const double max_v = 2.0 * calibration.cy_px - margin;
        return box.u_base_px >= margin && box.u_base_px <= max_u &&
               box.v_base_px >= margin && box.v_base_px <= max_v &&
               box.u_top_px >= margin && box.u_top_px <= max_u &&
               box.v_top_px >= margin && box.v_top_px <= max_v;
    }
    return true;
}

// Returns true when any closer current-frame detected cone overlaps the candidate landmark's 3D projected pixel box.
[[nodiscard]] bool is_occluded_by_closer_detection(
    const ProjectedConeBox& candidate_box,
    std::span<const ProjectedConeBox> detected_boxes,
    double min_depth_gap_m
) noexcept {
    for (const ProjectedConeBox& det_box : detected_boxes) {
        if (det_box.cam_xy_dist_m + min_depth_gap_m >= candidate_box.cam_xy_dist_m) {
            continue;
        }
        const bool overlaps_u =
            det_box.u_min_px <= candidate_box.u_max_px &&
            det_box.u_max_px >= candidate_box.u_min_px;
        const bool overlaps_v =
            det_box.v_min_px <= candidate_box.v_max_px &&
            det_box.v_max_px >= candidate_box.v_min_px;
        if (overlaps_u && overlaps_v) {
            return true;
        }
    }
    return false;
}

// Extracts bounded translational and yaw standard deviations from the current odometry step
// so projected pose/yaw uncertainty inflates the unexplained-detection guard without blowing up
// during long open-loop excursions.
void extract_bounded_pose_sigmas(
    const odometry::OdometryResult& odometry,
    const GlobalMapConfig& config,
    double& out_trans_sigma_m,
    double& out_yaw_sigma_rad
) noexcept {
    const double max_trans_m = std::max(0.0, utils::siValue(config.max_local_pose_trans_sigma));
    const double max_yaw_rad = std::max(0.0, utils::siValue(config.max_local_pose_yaw_sigma));

    Eigen::Matrix3d cov = odometry.current_pose_covariance;
    if (odometry.latest_node.has_value() &&
        odometry.latest_node->relative_covariance.allFinite() &&
        !odometry.latest_node->relative_covariance.isZero(1.0e-12)) {
        cov = odometry.latest_node->relative_covariance;
    } else if (odometry.latest_registration.is_accepted() &&
               odometry.latest_registration.covariance.allFinite()) {
        cov = odometry.latest_registration.covariance;
    }

    const double var_xy = std::max(0.0, 0.5 * (cov(0, 0) + cov(1, 1)));
    const double var_yaw = std::max(0.0, cov(2, 2));
    out_trans_sigma_m = std::isfinite(var_xy) ? std::min(max_trans_m, std::sqrt(var_xy)) : max_trans_m;
    out_yaw_sigma_rad = std::isfinite(var_yaw) ? std::min(max_yaw_rad, std::sqrt(var_yaw)) : max_yaw_rad;
}

// Returns true when an unmatched (unexplained) color-compatible cone detection lies within the
// pose-uncertainty-inflated neighborhood of `pos_veh`, preventing a gated-out real detection under
// pose/yaw slip from being misinterpreted as physical absence of the cone.
[[nodiscard]] bool has_nearby_unexplained_compatible_detection(
    const utils::Position2d& pos_veh,
    double range_m,
    perception::ConeColor landmark_color,
    std::span<const LocalConeObservation> unmatched_local_cones,
    double base_radius_m,
    double pose_sigma_scale,
    double pose_trans_sigma_m,
    double pose_yaw_sigma_rad
) noexcept {
    if (unmatched_local_cones.empty()) {
        return false;
    }
    const double pose_uncert_m =
        std::hypot(pose_trans_sigma_m, range_m * pose_yaw_sigma_rad);
    const double max_dist_m =
        std::max(0.0, base_radius_m) + std::max(0.0, pose_sigma_scale) * pose_uncert_m;
    const double max_dist_sq = max_dist_m * max_dist_m;
    const Eigen::Vector2d target_m = utils::siValue(pos_veh);

    for (const LocalConeObservation& det : unmatched_local_cones) {
        if (!perception::are_cone_colors_compatible(landmark_color, det.color)) {
            continue;
        }
        const double det_sigma_m = std::sqrt(
            std::max(0.0, 0.5 * utils::siValue(det.covariance).trace())
        );
        const double eff_limit_m = max_dist_m + det_sigma_m;
        const double d_sq = (utils::siValue(det.position) - target_m).squaredNorm();
        if (d_sq <= std::max(max_dist_sq, eff_limit_m * eff_limit_m)) {
            return true;
        }
    }
    return false;
}

} // namespace

bool has_observable_inter_pass_se2_lock(
    const loop_closure::LoopClosureResult& loop_closure,
    const geometry::Pose2d& world_from_vehicle,
    size_t min_correspondences,
    double min_spread_sq_m2,
    utils::Length max_rms_residual
) noexcept {
    if (!loop_closure.allow_inter_pass_reobservation || !loop_closure.is_verified()) {
        return false;
    }
    const auto& corrs = loop_closure.active_correspondences;
    const size_t effective_required = std::max<size_t>(2, min_correspondences);
    if (corrs.size() < effective_required) {
        return false;
    }

    Eigen::Vector2d mean_loc = Eigen::Vector2d::Zero();
    for (const loop_closure::VerifiedLandmarkCorrespondence& c : corrs) {
        mean_loc += utils::siValue(c.local_position);
    }
    mean_loc /= static_cast<double>(corrs.size());

    double spread_sq_m2 = 0.0;
    double sum_sq_res_m2 = 0.0;
    for (const loop_closure::VerifiedLandmarkCorrespondence& c : corrs) {
        spread_sq_m2 += (utils::siValue(c.local_position) - mean_loc).squaredNorm();
        const utils::Position2d proj_world =
            world_from_vehicle.transform_point(c.local_position);
        const double res_m =
            utils::siValue(utils::distance(proj_world, c.world_landmark_position));
        sum_sq_res_m2 += res_m * res_m;
    }
    if (!std::isfinite(spread_sq_m2) || spread_sq_m2 < std::max(0.0, min_spread_sq_m2)) {
        return false;
    }
    const double rms_res_m = std::sqrt(sum_sq_res_m2 / static_cast<double>(corrs.size()));
    return std::isfinite(rms_res_m) && rms_res_m <= utils::siValue(max_rms_residual);
}

double confirmation_log_odds_threshold(const GlobalMapConfig& config) noexcept {
    return config.existence.confirm_log_odds;
}

double initial_landmark_existence_log_odds(
    utils::Length local_obs_range,
    const GlobalMapConfig& config
) noexcept {
    const double cap = effective_max_log_odds(local_obs_range, config);
    return std::clamp(
        config.existence.prior_log_odds + config.existence.hit_log_odds,
        config.existence.min_log_odds,
        cap
    );
}

bool meets_landmark_confirmation_criteria(
    const GlobalLandmark& landmark,
    double covariance_trace_m2,
    const GlobalMapConfig& config
) noexcept {
    return landmark.status == LandmarkStatus::Tentative &&
           landmark.observation_count >= config.min_observations_to_confirm &&
           landmark.existence_log_odds >= confirmation_log_odds_threshold(config) &&
           covariance_trace_m2 <= utils::siValue(config.max_confirmation_variance);
}

void record_landmark_existence_hit(
    GlobalLandmark& landmark,
    utils::Length local_obs_range,
    bool starts_new_visit,
    const GlobalMapConfig& config
) noexcept {
    if (starts_new_visit) {
        landmark.current_pass_observations = 0;
        landmark.current_pass_close_observations = 0;
    }
    ++landmark.current_pass_observations;
    if (local_obs_range <= config.existence.close_corroboration_max_range) {
        ++landmark.current_pass_close_observations;
    }
    landmark.min_observed_range = std::min(landmark.min_observed_range, local_obs_range);
    landmark.consecutive_misses = 0;
    const double cap = effective_max_log_odds(landmark.min_observed_range, config);
    landmark.existence_log_odds = std::clamp(
        landmark.existence_log_odds + config.existence.hit_log_odds,
        config.existence.min_log_odds,
        cap
    );
}

void merge_landmark_existence_evidence(
    GlobalLandmark& primary,
    const GlobalLandmark& duplicate,
    const GlobalMapConfig& config
) noexcept {
    primary.min_observed_range = std::min(
        primary.min_observed_range,
        duplicate.min_observed_range
    );
    const bool same_visit =
        (std::max(primary.last_observed_frame, duplicate.last_observed_frame) <
         std::min(primary.last_observed_frame, duplicate.last_observed_frame) +
             config.reobservation_min_frame_gap);
    if (same_visit) {
        primary.current_pass_observations += duplicate.current_pass_observations;
        primary.current_pass_close_observations += duplicate.current_pass_close_observations;
    } else if (duplicate.last_observed_frame > primary.last_observed_frame) {
        primary.current_pass_observations = duplicate.current_pass_observations;
        primary.current_pass_close_observations = duplicate.current_pass_close_observations;
    }
    const double dup_net_evidence = std::max(
        0.0,
        duplicate.existence_log_odds - config.existence.prior_log_odds
    );
    const double cap = effective_max_log_odds(primary.min_observed_range, config);
    primary.existence_log_odds = std::clamp(
        primary.existence_log_odds + dup_net_evidence,
        config.existence.min_log_odds,
        cap
    );
    if (duplicate.last_observed_frame >= primary.last_observed_frame) {
        primary.consecutive_misses = std::min(
            primary.consecutive_misses,
            duplicate.consecutive_misses
        );
    }
}

void mark_landmark_rejected(
    GlobalLandmark& landmark,
    GlobalMapDiagnostics& diag,
    bool count_as_existence_prune
) noexcept {
    if (!landmark.is_active()) {
        return;
    }
    if (count_as_existence_prune && landmark.status == LandmarkStatus::Confirmed) {
        ++diag.pruned_confirmed_count;
    }
    landmark.status = LandmarkStatus::Rejected;
    landmark.latest_track_id = std::nullopt;
    landmark.observation_history.clear();
    ++diag.newly_rejected_count;
}

void update_negative_landmark_existence(
    std::vector<GlobalLandmark>& landmarks,
    const LandmarkExistenceFrameContext& ctx,
    const GlobalMapConfig& config,
    GlobalMapDiagnostics& diag
) noexcept {
    const bool odom_tracking_healthy =
        ctx.aligned_odometry.estimator_state == odometry::EstimatorState::Tracking &&
        (ctx.aligned_odometry.pose_observable || ctx.current_frame == 1);
    if (!odom_tracking_healthy) {
        return;
    }

    const LandmarkExistenceConfig& ex_cfg = config.existence;
    const geometry::Pose2d& world_from_vehicle = ctx.aligned_odometry.current_pose;
    const geometry::CameraToVehicleTransform cam_to_veh =
        ctx.calibration.camera_to_vehicle_transform();

    std::vector<ProjectedConeBox> detected_boxes;
    detected_boxes.reserve(ctx.detected_local_cones.size());
    for (const LocalConeObservation& det : ctx.detected_local_cones) {
        if (const std::optional<ProjectedConeBox> box = project_cone_pixel_box(
                det.position,
                det.color,
                ctx.calibration,
                cam_to_veh,
                config.cone_geometry,
                ex_cfg
            )) {
            detected_boxes.push_back(*box);
        }
    }

    const bool camera_channel_active = !ctx.detected_local_cones.empty();
    const bool cross_lap_pose_verified =
        camera_channel_active &&
        (ctx.loop_closure.diagnostics.active_inter_pass_matches >=
         ex_cfg.min_inter_pass_matches_for_pruning) &&
        has_observable_inter_pass_se2_lock(
            ctx.loop_closure,
            world_from_vehicle,
            ex_cfg.min_inter_pass_matches_for_pruning,
            config.loop_closure.min_track_lock_kabsch_spread_m2,
            ex_cfg.max_pruning_closure_rms_residual
        );

    double pose_trans_sigma_m = 0.0;
    double pose_yaw_sigma_rad = 0.0;
    extract_bounded_pose_sigmas(
        ctx.aligned_odometry,
        config,
        pose_trans_sigma_m,
        pose_yaw_sigma_rad
    );
    const double unexplained_radius_m = utils::siValue(ex_cfg.unexplained_detection_radius);

    const double tentative_max_range_m = utils::siValue(ex_cfg.tentative_max_visibility_range);
    const double confirmed_min_range_m = utils::siValue(ex_cfg.confirmed_verification_min_range);
    const double confirmed_max_range_m = utils::siValue(ex_cfg.confirmed_verification_max_range);
    const double max_reobs_assoc_range_m = utils::siValue(config.max_reobservation_association_range);
    const double chassis_min_x_m = utils::siValue(ex_cfg.chassis_footprint_min_x);
    const double chassis_max_x_m = utils::siValue(ex_cfg.chassis_footprint_max_x);
    const double chassis_half_w_m = utils::siValue(ex_cfg.chassis_footprint_half_width);
    const double occ_depth_gap_m = std::max(0.0, utils::siValue(ex_cfg.occlusion_min_depth_gap));

    for (size_t i = 0; i < landmarks.size(); ++i) {
        GlobalLandmark& lm = landmarks[i];
        if (!lm.is_active() || lm.last_observed_frame == ctx.current_frame) {
            continue;
        }
        if (i < ctx.exempt_landmark_mask.size() && ctx.exempt_landmark_mask[i] != 0) {
            continue;
        }

        // Reset per-visit corroboration once the vehicle has left the landmark for a full
        // inter-pass frame gap, so every subsequent lap/revisit re-verifies the landmark fresh.
        if (ctx.current_frame >= lm.last_observed_frame + config.reobservation_min_frame_gap) {
            lm.current_pass_observations = 0;
            lm.current_pass_close_observations = 0;
        }
        if (lm.status == LandmarkStatus::Confirmed &&
            lm.current_pass_close_observations >= ex_cfg.min_close_observations_to_certify_pass &&
            lm.current_pass_observations >= ex_cfg.min_observations_to_certify_pass) {
            continue;
        }

        // 1. Unconfirmed Tentative landmarks expire if unseen longer than max_tentative_unseen_frames.
        if (lm.status == LandmarkStatus::Tentative &&
            ctx.current_frame > lm.last_observed_frame + ex_cfg.max_tentative_unseen_frames) {
            mark_landmark_rejected(lm, diag, true);
            continue;
        }

        const bool is_same_pass =
            (ctx.current_frame < lm.created_frame + config.reobservation_min_frame_gap);
        const utils::Position2d pos_veh = world_from_vehicle.inverse_transform_point(lm.position);
        const double xv = utils::siValue(utils::x(pos_veh));
        const double yv = utils::siValue(utils::y(pos_veh));
        const double range_m = std::hypot(xv, yv);

        // Same-pass detector-flicker immunity: if a landmark already accumulated >= min_observations_to_certify_pass
        // on this visit, exempt it while the vehicle has not approached significantly closer than min_observed_range
        // (protecting stationary/distant boundary cones from threshold flicker while still refuting corner-entry
        // ghosts once the vehicle drives closer into the verification zone without close corroboration).
        const double approach_margin_m =
            std::max(0.0, utils::siValue(ex_cfg.same_pass_refutation_approach_margin));
        if (is_same_pass &&
            lm.status == LandmarkStatus::Confirmed &&
            lm.current_pass_observations >= ex_cfg.min_observations_to_certify_pass &&
            range_m + approach_margin_m >= utils::siValue(lm.min_observed_range)) {
            continue;
        }

        // 2. Same-pass pass-by hygiene for depth-unverified far-only hypotheses that pass abeam
        //    of the vehicle without ever obtaining a close-range corroborating observation.
        if (is_same_pass &&
            config.min_observations_to_confirm > 1 &&
            lm.min_observed_range > ex_cfg.far_only_min_range &&
            (ctx.current_frame > lm.last_observed_frame + ex_cfg.max_tentative_unseen_frames)) {
            const double pass_lat_limit_m =
                (lm.observation_count < ex_cfg.far_only_well_supported_min_obs)
                    ? utils::siValue(ex_cfg.far_only_wide_pass_lat_limit)
                    : utils::siValue(ex_cfg.far_only_tight_pass_lat_limit);
            if (xv < utils::siValue(ex_cfg.far_only_pass_x_threshold) &&
                std::abs(yv) <= pass_lat_limit_m) {
                mark_landmark_rejected(lm, diag, true);
                continue;
            }
        }

        // 3. Enforce pose trustworthiness, active visual perception proof, and association eligibility
        //    before treating absence of a match as negative Bayesian evidence.
        if (lm.status == LandmarkStatus::Confirmed && !camera_channel_active) {
            continue;
        }
        bool association_gated_by_heading = false;
        if (!is_same_pass) {
            if (!cross_lap_pose_verified) {
                continue;
            }
            if (landmarks.size() >= config.loop_closure.min_sparse_map_landmarks &&
                range_m > max_reobs_assoc_range_m) {
                continue;
            }
            if (const LandmarkObservationRecord* ref_rec =
                    lm.find_pass1_observation_at_range(range_m, config.reobservation_min_frame_gap)) {
                const utils::Angle dyaw = geometry::wrap_angle(
                    world_from_vehicle.yaw - ref_rec->vehicle_yaw_or_zero()
                );
                const utils::Angle abs_dyaw = utils::abs(dyaw);
                const double ref_range_m =
                    utils::siValue(ref_rec->local_observation.position).norm();
                const double pre_corner_gap_m = std::max(0.0, ref_range_m - range_m);
                const double approach_curvature =
                    std::max(0.0, utils::siValue(ex_cfg.max_approach_curvature));
                const double base_yaw_allow_rad =
                    std::max(0.0, utils::siValue(config.max_reobservation_yaw_difference));
                const double cap_yaw_allow_rad = std::max(
                    base_yaw_allow_rad,
                    utils::siValue(ex_cfg.max_approach_yaw_difference)
                );
                const double max_allowed_dyaw_rad = std::min(
                    cap_yaw_allow_rad,
                    base_yaw_allow_rad + approach_curvature * pre_corner_gap_m
                );
                if (utils::siValue(abs_dyaw) > max_allowed_dyaw_rad) {
                    continue;
                }
                association_gated_by_heading =
                    (abs_dyaw > config.max_reobservation_yaw_difference);
            }
        }

        const std::span<const LocalConeObservation> protective_detections =
            association_gated_by_heading ? ctx.detected_local_cones : ctx.unmatched_local_cones;
        if (lm.status == LandmarkStatus::Confirmed &&
            has_nearby_unexplained_compatible_detection(
                pos_veh,
                range_m,
                lm.color,
                protective_detections,
                unexplained_radius_m,
                ex_cfg.unexplained_pose_sigma_scale,
                pose_trans_sigma_m,
                pose_yaw_sigma_rad
            )) {
            continue;
        }

        // 4. Evaluate 3D projective camera/ROI/non-occlusion observability or swept ego-corridor occupancy.
        const bool is_confirmed = (lm.status == LandmarkStatus::Confirmed);
        const std::optional<ProjectedConeBox> lm_box = is_confirmed
            ? project_cone_pixel_box(
                  pos_veh,
                  lm.color,
                  ctx.calibration,
                  cam_to_veh,
                  config.cone_geometry,
                  ex_cfg
              )
            : std::nullopt;
        const bool occluded_by_closer_cone =
            lm_box.has_value() &&
            is_occluded_by_closer_detection(*lm_box, detected_boxes, occ_depth_gap_m);

        const bool in_chassis_footprint =
            camera_channel_active &&
            !occluded_by_closer_cone &&
            (xv >= chassis_min_x_m && xv <= chassis_max_x_m &&
             std::abs(yv) <= chassis_half_w_m);

        bool in_unoccluded_camera_view = false;
        const double min_verify_range_m = is_confirmed ? confirmed_min_range_m : 0.0;
        const double max_verify_range_m =
            is_confirmed ? confirmed_max_range_m : tentative_max_range_m;
        if (!in_chassis_footprint &&
            !occluded_by_closer_cone &&
            range_m >= min_verify_range_m &&
            range_m <= max_verify_range_m &&
            is_within_camera_fov(
                pos_veh,
                ctx.calibration,
                ex_cfg.min_visibility_x,
                ex_cfg.visibility_fov_margin
            )) {
            if (!is_confirmed || !ctx.calibration.has_observable_metric_scale()) {
                in_unoccluded_camera_view = true;
            } else if (lm_box.has_value()) {
                in_unoccluded_camera_view = is_projected_cone_unmasked(
                    *lm_box,
                    ctx.calibration,
                    ctx.roi_mask,
                    ex_cfg.roi_border_margin_px
                );
            }
        }

        if (in_chassis_footprint || in_unoccluded_camera_view) {
            ++lm.consecutive_misses;
            lm.existence_log_odds = std::max(
                ex_cfg.min_log_odds,
                lm.existence_log_odds - ex_cfg.miss_log_odds
            );
            const bool tentative_streak_exceeded =
                (lm.status == LandmarkStatus::Tentative) &&
                (lm.consecutive_misses >= ex_cfg.max_tentative_consecutive_misses);
            if (tentative_streak_exceeded || lm.existence_log_odds <= ex_cfg.reject_log_odds) {
                mark_landmark_rejected(lm, diag, true);
            }
        }
    }
}

} // namespace mapping
