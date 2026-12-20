#include "config/mapping_config_io.hpp"

#include <cstdint>
#include <stdexcept>

namespace config::detail {

void load_global_mapping_config(MapReader& top, SystemConfig& cfg) {
    top.read_tiered_section(
        "global_mapping",
        [&](MapReader& k) {
            auto& gm = cfg.global_map;
            k.read_scalar_gt("mahalanobis_gate_sigma", gm.mahalanobis_gate, 0.0);
            k.read_length_gt_m("max_association_distance_m", gm.max_association_distance);
            k.read_length_gt_m("min_distinct_cone_separation_m", gm.min_distinct_cone_separation);
            k.read_scalar_gt("min_track_hits_to_initialize", gm.min_track_hits_to_initialize, uint32_t{0});
            k.read_scalar_gt("min_observations_to_confirm", gm.min_observations_to_confirm, uint32_t{0});
            k.read_length_gt_m("max_initialization_range_m", gm.max_initialization_range);
            k.read_length_gt_m("duplicate_merge_max_distance_m", gm.duplicate_merge_max_distance);
        },
        [&](MapReader& in) {
            auto& gm = cfg.global_map;
            in.read_scalar_gt("continuity_mahalanobis_gate_sigma", gm.continuity_mahalanobis_gate, 0.0);
            in.read_length_gt_m(
                "max_continuity_association_distance_m",
                gm.max_continuity_association_distance
            );
            in.read_scalar_ge("ambiguous_mahalanobis_margin_sigma", gm.ambiguous_mahalanobis_margin, 0.0);
            in.read_length_ge_m("min_ambiguous_separation_m", gm.min_ambiguous_separation);
            in.read_scalar_ge("track_continuity_cost_bonus", gm.track_continuity_cost_bonus, 0.0);
            in.read_scalar_gt("huber_mahalanobis_threshold_sigma", gm.huber_mahalanobis_threshold, 0.0);
            in.read_scalar_ge("tentative_landmark_cost_bias", gm.tentative_landmark_cost_bias, 0.0);
            in.read_area_gt_m2("max_confirmation_variance_m2", gm.max_confirmation_variance);
            in.read_area_gt_m2("max_initialization_variance_m2", gm.max_initialization_variance);

            in.read_section("existence", [&](MapReader& ex_r) {
                auto& ex = gm.existence;
                ex_r.read_scalar("prior_log_odds", ex.prior_log_odds);
                ex_r.read_scalar_gt("hit_log_odds", ex.hit_log_odds, 0.0);
                ex_r.read_scalar_gt("miss_log_odds", ex.miss_log_odds, 0.0);
                ex_r.read_scalar("max_log_odds", ex.max_log_odds);
                ex_r.read_scalar("min_log_odds", ex.min_log_odds);
                ex_r.read_scalar("far_only_max_log_odds", ex.far_only_max_log_odds);
                ex_r.read_scalar("confirm_log_odds", ex.confirm_log_odds);
                ex_r.read_scalar("reject_log_odds", ex.reject_log_odds);
                ex_r.read_scalar_gt(
                    "max_tentative_consecutive_misses_frames",
                    ex.max_tentative_consecutive_misses,
                    uint32_t{0}
                );
                ex_r.read_scalar_gt(
                    "max_tentative_unseen_frames",
                    ex.max_tentative_unseen_frames,
                    uint64_t{0}
                );
                ex_r.read_length_gt_m(
                    "close_corroboration_max_range_m",
                    ex.close_corroboration_max_range
                );
                ex_r.read_scalar_gt(
                    "min_close_observations_to_certify_pass",
                    ex.min_close_observations_to_certify_pass,
                    uint32_t{0}
                );
                ex_r.read_scalar_gt(
                    "min_observations_to_certify_pass",
                    ex.min_observations_to_certify_pass,
                    uint32_t{0}
                );
                ex_r.read_length_ge_m(
                    "same_pass_refutation_approach_margin_m",
                    ex.same_pass_refutation_approach_margin
                );
                ex_r.read_curvature_ge_inv_m(
                    "max_approach_curvature_inv_m",
                    ex.max_approach_curvature
                );
                ex_r.read_deg_angle_range(
                    "max_approach_yaw_difference_deg",
                    ex.max_approach_yaw_difference,
                    0.01,
                    89.99
                );
                ex_r.read_scalar_gt(
                    "min_inter_pass_matches_for_pruning",
                    ex.min_inter_pass_matches_for_pruning,
                    size_t{0}
                );
                ex_r.read_length_gt_m(
                    "max_pruning_closure_rms_residual_m",
                    ex.max_pruning_closure_rms_residual
                );
                ex_r.read_length_ge_m(
                    "unexplained_detection_radius_m",
                    ex.unexplained_detection_radius
                );
                ex_r.read_scalar_ge(
                    "unexplained_pose_sigma_scale",
                    ex.unexplained_pose_sigma_scale,
                    0.0
                );
                ex_r.read_length_ge_m("min_visibility_x_m", ex.min_visibility_x);
                ex_r.read_length_gt_m(
                    "tentative_max_visibility_range_m",
                    ex.tentative_max_visibility_range
                );
                ex_r.read_length_ge_m(
                    "confirmed_verification_min_range_m",
                    ex.confirmed_verification_min_range
                );
                ex_r.read_length_gt_m(
                    "confirmed_verification_max_range_m",
                    ex.confirmed_verification_max_range
                );
                ex_r.read_deg_angle_range(
                    "visibility_fov_margin_deg",
                    ex.visibility_fov_margin,
                    -45.0,
                    45.0
                );
                ex_r.read_scalar_ge("roi_border_margin_px", ex.roi_border_margin_px, int32_t{0});
                ex_r.read_length_ge_m("occlusion_min_depth_gap_m", ex.occlusion_min_depth_gap);
                ex_r.read_scalar_ge(
                    "occlusion_width_padding_ratio",
                    ex.occlusion_width_padding_ratio,
                    0.0
                );
                ex_r.read_scalar_ge(
                    "occlusion_height_padding_ratio",
                    ex.occlusion_height_padding_ratio,
                    0.0
                );
                ex_r.read_scalar_ge("occlusion_min_padding_px", ex.occlusion_min_padding_px, 0.0);
                ex_r.read_length_m("chassis_footprint_min_x_m", ex.chassis_footprint_min_x);
                ex_r.read_length_m("chassis_footprint_max_x_m", ex.chassis_footprint_max_x);
                ex_r.read_length_ge_m(
                    "chassis_footprint_half_width_m",
                    ex.chassis_footprint_half_width
                );
                ex_r.read_length_gt_m("far_only_min_range_m", ex.far_only_min_range);
                ex_r.read_scalar_gt(
                    "far_only_well_supported_min_obs",
                    ex.far_only_well_supported_min_obs,
                    uint32_t{0}
                );
                ex_r.read_length_gt_m(
                    "far_only_wide_pass_lat_limit_m",
                    ex.far_only_wide_pass_lat_limit
                );
                ex_r.read_length_gt_m(
                    "far_only_tight_pass_lat_limit_m",
                    ex.far_only_tight_pass_lat_limit
                );
                ex_r.read_length_ge_m("far_only_pass_x_threshold_m", ex.far_only_pass_x_threshold);
            });

            in.read_scalar_range(
                "cross_ray_variance_fraction",
                gm.cross_ray_variance_fraction,
                0.0,
                1.0
            );
            in.read_length_ge_m("cone_base_sigma_floor_m", gm.cone_base_sigma_floor);
            in.read_length_gt_m("max_local_pose_trans_sigma_m", gm.max_local_pose_trans_sigma);
            in.read_deg_angle_gt("max_local_pose_yaw_sigma_deg", gm.max_local_pose_yaw_sigma);
            in.read_length_ge_m("drift_sigma_per_missed_frame_m", gm.drift_sigma_per_missed_frame);
            in.read_scalar_ge("max_drift_missed_frames", gm.max_drift_missed_frames, uint64_t{0});

            in.read_area_gt_m2(
                "max_reobservation_fusion_variance_m2",
                gm.max_reobservation_fusion_variance
            );
            in.read_scalar_gt(
                "reobservation_continuity_mahalanobis_gate_sigma",
                gm.reobservation_continuity_mahalanobis_gate,
                0.0
            );
            in.read_deg_angle_gt(
                "max_reobservation_yaw_difference_deg",
                gm.max_reobservation_yaw_difference
            );
            in.read_length_gt_m(
                "max_reobservation_association_range_m",
                gm.max_reobservation_association_range
            );
            in.read_length_gt_m(
                "corridor_max_initialization_range_m",
                gm.corridor_max_initialization_range
            );
            in.read_length_gt_m(
                "corridor_min_distinct_separation_m",
                gm.corridor_min_distinct_separation
            );
            in.read_length_gt_m(
                "inter_pass_handoff_max_distance_m",
                gm.inter_pass_handoff_max_distance
            );
            in.read_scalar_gt(
                "post_lap_new_landmark_min_matches",
                gm.post_lap_new_landmark_min_matches,
                size_t{0}
            );
            in.read_scalar_gt(
                "duplicate_merge_mahalanobis_gate_sigma",
                gm.duplicate_merge_mahalanobis_gate,
                0.0
            );
            in.read_scalar_range(
                "dedup_max_frame_overlap_ratio",
                gm.dedup_max_frame_overlap_ratio,
                0.0,
                1.0
            );
            in.read_scalar_gt(
                "dedup_overlapping_mahalanobis_gate_sigma",
                gm.dedup_overlapping_mahalanobis_gate,
                0.0
            );
        }
    );
}

void load_loop_closure_config(MapReader& top, SystemConfig& cfg) {
    top.read_tiered_section(
        "loop_closure",
        [&](MapReader& k) {
            auto& lc = cfg.loop_closure;
            k.read_length_gt_m("max_query_cone_range_m", lc.max_query_cone_range);
            k.read_length_gt_m("candidate_search_radius_m", lc.candidate_search_radius);
            k.read_length_gt_m("max_pose_translation_correction_m", lc.max_pose_translation_correction);
            k.read_deg_angle_gt("max_pose_yaw_correction_deg", lc.max_pose_yaw_correction);
            k.read_scalar_gt("min_verified_inliers", lc.min_verified_inliers, size_t{0});
            k.read_length_gt_m("max_verified_rms_residual_m", lc.max_verified_rms_residual);
            k.read_length_gt_m("min_lap_arc_length_m", lc.min_lap_arc_length);
            k.read_length_gt_m("min_lap_excursion_distance_m", lc.min_lap_excursion_distance);
            k.read_scalar_gt("min_lap_frames", lc.min_lap_frames, uint64_t{0});
            k.read_length_gt_m("start_finish_gate_radius_m", lc.start_finish_gate_radius);
            k.read_deg_angle_gt("max_start_heading_diff_deg", lc.max_start_heading_diff);
        },
        [&](MapReader& in) {
            auto& lc = cfg.loop_closure;
            in.read_scalar_gt("min_query_track_hits", lc.min_query_track_hits, uint32_t{0});
            in.read_scalar_gt("max_query_cone_variance_m2", lc.max_query_cone_variance_m2, 0.0);
            in.read_scalar_gt("min_constellation_landmarks", lc.min_constellation_landmarks, size_t{0});
            in.read_scalar_gt("min_sparse_map_landmarks", lc.min_sparse_map_landmarks, size_t{0});
            cfg.global_map.min_sparse_map_landmarks = lc.min_sparse_map_landmarks;
            in.read_scalar_gt(
                "corridor_min_historical_landmarks",
                lc.corridor_min_historical_landmarks,
                size_t{0}
            );
            in.read_length_gt_m("min_pair_baseline_m", lc.min_pair_baseline);
            in.read_length_gt_m("max_pair_distance_mismatch_m", lc.max_pair_distance_mismatch);
            in.read_length_gt_m(
                "max_track_lock_translation_correction_m",
                lc.max_track_lock_translation_correction
            );
            in.read_length_gt_m("hypothesis_cluster_radius_m", lc.hypothesis_cluster_radius);
            in.read_deg_angle_gt("hypothesis_cluster_yaw_deg", lc.hypothesis_cluster_yaw);
            in.read_scalar_gt("max_published_candidates", lc.max_published_candidates, size_t{0});
            in.read_scalar_ge("open_loop_trans_drift_per_m", lc.open_loop_trans_drift_per_m, 0.0);
            in.read_scalar_ge("open_loop_yaw_drift_deg_per_m", lc.open_loop_yaw_drift_deg_per_m, 0.0);
            in.read_scalar_gt("max_drift_search_radius_fraction", lc.max_drift_search_radius_fraction, 0.0);
            in.read_scalar_gt(
                "closed_loop_base_trans_inlier_scale",
                lc.closed_loop_base_trans_inlier_scale,
                0.0
            );
            in.read_scalar_gt(
                "track_lock_anchor_consistency_inlier_scale",
                lc.track_lock_anchor_consistency_inlier_scale,
                0.0
            );
            in.read_scalar_gt("global_reloc_min_inliers", lc.global_reloc_min_inliers, size_t{0});
            in.read_length_gt_m("global_reloc_max_rms_residual_m", lc.global_reloc_max_rms_residual);
            in.read_length_gt_m(
                "global_reloc_max_pair_distance_mismatch_m",
                lc.global_reloc_max_pair_distance_mismatch
            );
            in.read_scalar_ge(
                "global_reloc_ambiguous_cost_ratio_margin",
                lc.global_reloc_ambiguous_cost_ratio_margin,
                0.0
            );
            in.read_scalar_gt("global_reloc_max_query_cones", lc.global_reloc_max_query_cones, size_t{0});
            in.read_scalar_gt("global_reloc_max_clusters", lc.global_reloc_max_clusters, size_t{0});
            in.read_scalar_gt("global_max_pre_score_clusters", lc.global_max_pre_score_clusters, size_t{0});
            in.read_length_gt_m("global_nominal_lookup_range_m", lc.global_nominal_lookup_range);
            in.read_length_ge_m("global_local_range_margin_m", lc.global_local_range_margin);
            in.read_scalar_gt(
                "global_reloc_min_consistent_frames",
                lc.global_reloc_min_consistent_frames,
                uint32_t{0}
            );
            in.read_length_ge_m(
                "global_reloc_min_confirmation_travel_m",
                lc.global_reloc_min_confirmation_travel
            );
            in.read_scalar_gt(
                "global_reloc_min_unique_landmarks",
                lc.global_reloc_min_unique_landmarks,
                size_t{0}
            );
            in.read_scalar_gt(
                "global_reloc_max_consecutive_misses_frames",
                lc.global_reloc_max_consecutive_misses,
                uint32_t{0}
            );
            in.read_scalar_gt(
                "global_reloc_temporal_max_frame_gap_frames",
                lc.global_reloc_temporal_max_frame_gap,
                uint64_t{0}
            );
            in.read_length_gt_m("global_reloc_temporal_trans_tol_m", lc.global_reloc_temporal_trans_tol);
            in.read_deg_angle_gt("global_reloc_temporal_yaw_tol_deg", lc.global_reloc_temporal_yaw_tol);
            in.read_length_gt_m(
                "global_reloc_local_refine_trans_limit_m",
                lc.global_reloc_local_refine_trans_limit
            );
            in.read_deg_angle_gt(
                "global_reloc_local_refine_yaw_limit_deg",
                lc.global_reloc_local_refine_yaw_limit
            );
            in.read_length_gt_m("verification_inlier_radius_m", lc.verification_inlier_radius);
            in.read_scalar_gt("verification_mahalanobis_gate_sigma", lc.verification_mahalanobis_gate, 0.0);
            in.read_deg_angle_gt("max_verification_heading_diff_deg", lc.max_verification_heading_diff);
            in.read_scalar_gt("min_inlier_numerator", lc.min_inlier_numerator, size_t{0});
            in.read_scalar_gt("min_inlier_denominator", lc.min_inlier_denominator, size_t{0});
            in.read_length_gt_m("min_constellation_spread_m", lc.min_constellation_spread);
            in.read_length_ge_m("min_lateral_span_m", lc.min_lateral_span);
            in.read_length_gt_m("distinct_hypothesis_separation_m", lc.distinct_hypothesis_separation);
            in.read_scalar_ge("ambiguous_cost_ratio_margin", lc.ambiguous_cost_ratio_margin, 0.0);
            in.read_scalar_ge("min_competing_candidate_cost", lc.min_competing_candidate_cost, 0.0);
            in.read_scalar_range(
                "competing_candidate_min_overlap_ratio",
                lc.competing_candidate_min_overlap_ratio,
                0.0,
                1.0
            );
            in.read_scalar_ge(
                "competing_candidate_inlier_margin",
                lc.competing_candidate_inlier_margin,
                size_t{0}
            );
            in.read_scalar_gt(
                "min_competing_candidate_inliers",
                lc.min_competing_candidate_inliers,
                size_t{0}
            );
            in.read_scalar_ge("unknown_color_evidence_penalty", lc.unknown_color_evidence_penalty, 0.0);
            in.read_scalar_ge(
                "uninformative_color_mismatch_penalty",
                lc.uninformative_color_mismatch_penalty,
                0.0
            );
            in.read_scalar_ge("max_color_cosine_penalty", lc.max_color_cosine_penalty, 0.0);
            in.read_scalar_gt(
                "correspondence_cov_diagonal_floor_m2",
                lc.correspondence_cov_diagonal_floor_m2,
                0.0
            );
            in.read_scalar_gt("correspondence_mahalanobis_weight", lc.correspondence_mahalanobis_weight, 0.0);
            in.read_scalar_ge(
                "correspondence_max_color_cost_allowance",
                lc.correspondence_max_color_cost_allowance,
                0.0
            );
            in.read_scalar_gt("kabsch_min_point_variance_m2", lc.kabsch_min_point_variance_m2, 0.0);
            in.read_scalar_gt("min_track_lock_kabsch_spread_m2", lc.min_track_lock_kabsch_spread_m2, 0.0);
            in.read_scalar_gt(
                "min_track_lock_full_bearing_cones",
                lc.min_track_lock_full_bearing_cones,
                size_t{0}
            );
            in.read_scalar_ge(
                "min_track_lock_lon_spread_ratio",
                lc.min_track_lock_lon_spread_ratio,
                0.0
            );
            in.read_scalar_gt("start_zone_max_frame", lc.start_zone_max_frame, uint64_t{0});
            in.read_length_gt_m("start_zone_landmark_radius_m", lc.start_zone_landmark_radius);
            in.read_scalar_gt(
                "min_lap_completion_landmarks",
                lc.min_lap_completion_landmarks,
                size_t{0}
            );
            in.read_length_gt_m("max_valid_odometry_step_m", lc.max_valid_odometry_step);
            in.read_scalar_range(
                "start_departure_min_arc_fraction",
                lc.start_departure_min_arc_fraction,
                0.0,
                1.0
            );
            in.read_length_gt_m(
                "reloc_jump_arc_skip_threshold_m",
                lc.reloc_jump_arc_skip_threshold
            );
            in.read_scalar_gt(
                "recovery_min_query_track_hits",
                lc.recovery_min_query_track_hits,
                uint32_t{0}
            );
            in.read_scalar_gt(
                "recovery_local_min_consistent_frames",
                lc.recovery_local_min_consistent_frames,
                uint32_t{0}
            );
            in.read_length_gt_m(
                "recovery_max_rms_residual_m",
                lc.recovery_max_rms_residual
            );
            in.read_length_gt_m(
                "recovery_local_base_search_radius_m",
                lc.recovery_local_base_search_radius
            );
            in.read_speed_ge_mps(
                "recovery_max_assumed_speed_mps",
                lc.recovery_max_assumed_speed
            );
            in.read_length_gt_m(
                "recovery_max_local_search_radius_m",
                lc.recovery_max_local_search_radius
            );
            if (lc.recovery_local_base_search_radius > lc.recovery_max_local_search_radius) {
                throw std::runtime_error(
                    "loop_closure.internal.recovery_local_base_search_radius_m must be <= recovery_max_local_search_radius_m."
                );
            }
            in.read_deg_angle_gt(
                "recovery_local_base_yaw_tolerance_deg",
                lc.recovery_local_base_yaw_tolerance
            );
            in.read_ang_speed_ge_radps(
                "recovery_max_assumed_yaw_rate_radps",
                lc.recovery_max_assumed_yaw_rate
            );
            in.read_deg_angle_gt(
                "recovery_max_local_yaw_tolerance_deg",
                lc.recovery_max_local_yaw_tolerance
            );
            if (lc.recovery_local_base_yaw_tolerance > lc.recovery_max_local_yaw_tolerance) {
                throw std::runtime_error(
                    "loop_closure.internal.recovery_local_base_yaw_tolerance_deg must be <= recovery_max_local_yaw_tolerance_deg."
                );
            }
            in.read_deg_angle_gt(
                "recovery_max_heading_diff_deg",
                lc.recovery_max_heading_diff
            );
            in.read_length_gt_m(
                "recovery_temporal_trans_tol_m",
                lc.recovery_temporal_trans_tol
            );
            in.read_deg_angle_gt(
                "recovery_temporal_yaw_tol_deg",
                lc.recovery_temporal_yaw_tol
            );
            in.read_scalar_ge(
                "recovery_open_loop_fallback_frames",
                lc.recovery_open_loop_fallback_frames,
                uint32_t{0}
            );
            in.read_scalar_ge(
                "recovery_reassociation_grace_frames",
                lc.recovery_reassociation_grace_frames,
                uint64_t{0}
            );
        }
    );
}

} // namespace config::detail
