#include "config/planning_config_io.hpp"

#include <cstdint>
#include <stdexcept>

namespace config::detail {

void load_planning_config(MapReader& top, SystemConfig& cfg) {
    top.read_tiered_section(
        "planning",
        [&](MapReader& k) {
            auto& p = cfg.track_reconstructor;
            k.read_section("track_width", [&](MapReader& tw) {
                tw.read_length_gt_m("min_track_width_m", p.min_track_width);
                tw.read_length_gt_m("nominal_track_width_m", p.nominal_track_width);
                tw.read_length_gt_m("max_track_width_m", p.max_track_width);
                tw.read_length_gt_m("track_width_sigma_m", p.track_width_sigma);
                tw.read_scalar_gt("max_cross_leg_frame_gap_frames", p.max_cross_leg_frame_gap, uint64_t{0});
                tw.read_scalar_gt(
                    "max_segment_projection_frame_gap_frames",
                    p.max_segment_projection_frame_gap,
                    uint64_t{0}
                );
            });
            if (p.min_track_width > p.max_track_width) {
                throw std::runtime_error(
                    "planning.knobs.track_width.min_track_width_m must be <= max_track_width_m."
                );
            }

            k.read_length_gt_m("spline_sample_step_m", p.spline_sample_step);
            k.read_length_gt_m("min_knot_spacing_m", p.min_knot_spacing);
            k.read_scalar_range("midpoint_smoothing_alpha", p.midpoint_smoothing_alpha, 0.0, 1.0);
            k.read_scalar_ge("midpoint_smoothing_passes", p.midpoint_smoothing_passes, uint32_t{0});
            k.read_scalar_gt("beam_width", p.beam_width, size_t{0});
            k.read_scalar_gt("max_candidate_paths", p.max_candidate_paths, size_t{0});
            k.read_scalar_gt("min_closed_loop_gates", p.min_closed_loop_gates, size_t{2});
            k.read_length_gt_m("min_closed_loop_arc_length_m", p.min_closed_loop_arc_length);
            k.read_length_gt_m("min_closed_loop_excursion_m", p.min_closed_loop_excursion);
            k.read_length_gt_m("max_loop_closure_gate_gap_m", p.max_loop_closure_gate_gap);
            k.read_deg_angle_gt("max_loop_closure_heading_diff_deg", p.max_loop_closure_heading_diff);

            k.read_section("local_cone_extension", [&](MapReader& le) {
                le.read_scalar("enable", p.enable_local_cone_extension);
                le.read_length_gt_m("max_range_m", p.max_local_extension_range);
                le.read_length_ge_m("min_x_m", p.min_local_extension_x);
                le.read_length_gt_m("dedup_radius_m", p.local_cone_dedup_radius);
                le.read_scalar_gt("min_hits", p.min_local_hits_for_extension, uint32_t{0});
            });
        },
        [&](MapReader& in) {
            auto& p = cfg.track_reconstructor;
            in.read_scalar_gt("color_dirichlet_prior", p.color_dirichlet_prior, 0.0);
            in.read_scalar_range("default_color_confidence", p.default_color_confidence, 0.5, 1.0);
            in.read_length_gt_m("trajectory_lateral_scale_m", p.trajectory_lateral_scale);
            in.read_length_gt_m("max_trajectory_association_dist_m", p.max_trajectory_association_dist);
            in.read_scalar_ge("color_logit_weight", p.color_logit_weight, 0.0);
            in.read_scalar_ge("position_logit_weight", p.position_logit_weight, 0.0);
            in.read_scalar_ge("neighborhood_logit_weight", p.neighborhood_logit_weight, 0.0);
            in.read_scalar_range(
                "confident_side_probability_threshold",
                p.confident_side_probability_threshold,
                0.5,
                1.0
            );
            in.read_length_gt_m("max_reliable_longitudinal_range_m", p.max_reliable_longitudinal_range);
            in.read_scalar_gt("pass1_entry_window_frames", p.pass1_entry_window_frames, uint64_t{0});

            in.read_length_gt_m("min_gate_step_length_m", p.min_gate_step_length);
            in.read_length_gt_m("nominal_gate_step_length_m", p.nominal_gate_step_length);
            in.read_length_gt_m("max_gate_step_length_m", p.max_gate_step_length);
            if (p.min_gate_step_length > p.max_gate_step_length) {
                throw std::runtime_error(
                    "planning.internal.min_gate_step_length_m must be <= max_gate_step_length_m."
                );
            }
            in.read_length_gt_m("max_corridor_gate_distance_m", p.max_corridor_gate_distance);
            in.read_deg_angle_gt("max_step_heading_change_deg", p.max_step_heading_change);
            in.read_deg_angle_gt("max_gate_normal_misalignment_deg", p.max_gate_normal_misalignment);
            in.read_scalar_ge("geometry_score_weight", p.geometry_score_weight, 0.0);
            in.read_scalar_ge("continuity_score_weight", p.continuity_score_weight, 0.0);
            in.read_scalar_ge("track_width_score_weight", p.track_width_score_weight, 0.0);
            in.read_scalar_ge("color_score_weight", p.color_score_weight, 0.0);

            in.read_section("classifier", [&](MapReader& cl) {
                auto& c = p.classifier;
                cl.read_length_gt_m("abeam_max_x_m", c.abeam_max_x);
                cl.read_scalar_ge("abeam_longitudinal_weight", c.abeam_longitudinal_weight, 0.0);
                cl.read_scalar_ge("abeam_lateral_weight", c.abeam_lateral_weight, 0.0);
                cl.read_length_ge_m("pre_abeam_min_x_m", c.pre_abeam_min_x);
                cl.read_scalar_ge("pre_abeam_distance_decay", c.pre_abeam_distance_decay, 0.0);
                cl.read_scalar_ge("pre_abeam_position_weight_scale", c.pre_abeam_position_weight_scale, 0.0);
                cl.read_length_gt_m("neighborhood_min_dist_m", c.neighborhood_min_dist);
                cl.read_scalar_ge("neighborhood_prior_color_weight", c.neighborhood_prior_color_weight, 0.0);
                cl.read_scalar_ge("neighborhood_prior_pos_weight", c.neighborhood_prior_pos_weight, 0.0);
                cl.read_length_gt_m("neighborhood_interior_max_dist_m", c.neighborhood_interior_max_dist);
                cl.read_length_gt_m("neighborhood_endpoint_min_step_m", c.neighborhood_endpoint_min_step);
                cl.read_length_gt_m("neighborhood_endpoint_max_dist_m", c.neighborhood_endpoint_max_dist);
                cl.read_scalar_range("neighborhood_min_collinear_cos", c.neighborhood_min_collinear_cos, -1.0, 1.0);
                cl.read_length_gt_m("neighborhood_opposite_min_width_m", c.neighborhood_opposite_min_width);
                cl.read_length_gt_m("neighborhood_opposite_max_width_m", c.neighborhood_opposite_max_width);
                cl.read_scalar_gt("neighborhood_max_along_fraction", c.neighborhood_max_along_fraction, 0.0);
                cl.read_scalar_ge("neighborhood_along_weight_decay", c.neighborhood_along_weight_decay, 0.0);
                cl.read_scalar_ge("neighborhood_perp_quality_offset", c.neighborhood_perp_quality_offset, 0.0);
                cl.read_scalar_ge(
                    "neighborhood_contrast_quality_offset",
                    c.neighborhood_contrast_quality_offset,
                    0.0
                );
                cl.read_scalar_ge("neighborhood_min_contrast", c.neighborhood_min_contrast, 0.0);
                cl.read_scalar_range("neighborhood_same_rail_blend", c.neighborhood_same_rail_blend, 0.0, 1.0);
                cl.read_scalar_range("neighborhood_prob_clamp_min", c.neighborhood_prob_clamp_min, 0.0, 0.5);
                cl.read_scalar_range("neighborhood_prob_clamp_max", c.neighborhood_prob_clamp_max, 0.5, 1.0);
                cl.read_scalar_range("nominal_width_min_cross_prob", c.nominal_width_min_cross_prob, 0.0, 1.0);
                cl.read_scalar_gt("nominal_width_min_edges", c.nominal_width_min_edges, size_t{0});
                cl.read_length_gt_m("nominal_width_clamp_min_m", c.nominal_width_clamp_min);
                cl.read_length_gt_m("nominal_width_clamp_max_m", c.nominal_width_clamp_max);
                cl.read_scalar_gt(
                    "min_confirmed_landmarks_before_fallback",
                    c.min_confirmed_landmarks_before_fallback,
                    size_t{0}
                );
                cl.read_scalar_range("confident_raw_color_upper", c.confident_raw_color_upper, 0.5, 1.0);
                cl.read_scalar_range("confident_raw_color_lower", c.confident_raw_color_lower, 0.0, 0.5);
                cl.read_scalar_range("pos_corroboration_upper", c.pos_corroboration_upper, 0.5, 1.0);
                cl.read_scalar_range("pos_corroboration_lower", c.pos_corroboration_lower, 0.0, 0.5);
                cl.read_scalar_range("strong_conflict_neigh_lower", c.strong_conflict_neigh_lower, 0.0, 0.5);
                cl.read_scalar_range("strong_conflict_neigh_upper", c.strong_conflict_neigh_upper, 0.5, 1.0);
                cl.read_scalar_ge("strong_conflict_color_weight", c.strong_conflict_color_weight, 0.0);
                cl.read_scalar_gt("strong_conflict_neigh_boost", c.strong_conflict_neigh_boost, 0.0);
                cl.read_scalar_range(
                    "gate_resolved_unknown_probability",
                    c.gate_resolved_unknown_probability,
                    0.5,
                    1.0
                );
                cl.read_scalar_gt(
                    "cold_start_min_confirmed_landmarks",
                    c.cold_start_min_confirmed_landmarks,
                    size_t{0}
                );
            });

            in.read_section("scoring", [&](MapReader& sc) {
                auto& s = p.scoring;
                sc.read_scalar_range("single_gate_fallback_score", s.single_gate_fallback_score, 0.0, 1.0);
                sc.read_scalar_range("single_gate_total_penalty", s.single_gate_total_penalty, 0.0, 1.0);
                sc.read_scalar_gt("step_regularization_sigma_scale", s.step_regularization_sigma_scale, 0.0);
                sc.read_scalar_range("crossing_rail_penalty", s.crossing_rail_penalty, 0.0, 1.0);
                sc.read_scalar_ge("geom_align0_weight", s.geom_align0_weight, 0.0);
                sc.read_scalar_ge("geom_align1_weight", s.geom_align1_weight, 0.0);
                sc.read_scalar_ge("geom_step_reg_weight", s.geom_step_reg_weight, 0.0);
                sc.read_scalar_gt("width_continuity_variance_m2", s.width_continuity_variance_m2, 0.0);
                sc.read_scalar_range("two_gate_continuity_fallback", s.two_gate_continuity_fallback, 0.0, 1.0);
                sc.read_scalar_ge("turn_continuity_decay", s.turn_continuity_decay, 0.0);
                sc.read_scalar_range("width_score_proximity_weight", s.width_score_proximity_weight, 0.0, 1.0);
                sc.read_scalar_gt("coverage_saturation_gates", s.coverage_saturation_gates, 0.0);
                sc.read_scalar_ge("closed_loop_score_bonus", s.closed_loop_score_bonus, 1.0);
                sc.read_scalar_ge("trajectory_candidate_geom_bonus", s.trajectory_candidate_geom_bonus, 0.0);
                sc.read_scalar_ge("trajectory_candidate_total_bonus", s.trajectory_candidate_total_bonus, 0.0);
                sc.read_scalar_range("min_relative_coverage_scale", s.min_relative_coverage_scale, 0.0, 1.0);
            });

            in.read_section("search", [&](MapReader& sh) {
                auto& s = p.search;
                sh.read_scalar_ge("transition_delaunay_bonus", s.transition_delaunay_bonus, 0.0);
                sh.read_scalar_ge("transition_align_weight", s.transition_align_weight, 0.0);
                sh.read_scalar_ge("transition_quality_weight", s.transition_quality_weight, 0.0);
                sh.read_scalar_ge("transition_distance_penalty_per_m", s.transition_distance_penalty_per_m, 0.0);
                sh.read_scalar_gt("max_transitions_per_gate", s.max_transitions_per_gate, size_t{0});
                sh.read_length_gt_m("seed_max_start_distance_m", s.seed_max_start_distance);
                sh.read_scalar_range("seed_min_dir_align", s.seed_min_dir_align, -1.0, 1.0);
                sh.read_scalar_ge("seed_color_weight", s.seed_color_weight, 0.0);
                sh.read_scalar_ge("seed_width_weight", s.seed_width_weight, 0.0);
                sh.read_scalar_ge("seed_align_weight", s.seed_align_weight, 0.0);
                sh.read_scalar_ge("seed_distance_penalty_per_m", s.seed_distance_penalty_per_m, 0.0);
                sh.read_scalar_gt("reduced_beam_pose_threshold", s.reduced_beam_pose_threshold, size_t{0});
                sh.read_scalar_gt("reduced_beam_width", s.reduced_beam_width, size_t{0});
                sh.read_scalar_gt("max_beam_depth", s.max_beam_depth, size_t{0});
                sh.read_length_gt_m("lookahead_min_forward_range_m", s.lookahead_min_forward_range);
                sh.read_length_gt_m("lookahead_max_lateral_offset_m", s.lookahead_max_lateral_offset);
                sh.read_length_ge_m("lookahead_bend_blend_min_fwd_m", s.lookahead_bend_blend_min_fwd);
                sh.read_scalar_range("lookahead_heading_blend_weight", s.lookahead_heading_blend_weight, 0.0, 1.0);
                sh.read_scalar_range("lookahead_min_align_cos", s.lookahead_min_align_cos, -1.0, 1.0);
                sh.read_length_ge_m("lookahead_min_lr_projection_m", s.lookahead_min_lr_projection);
                sh.read_length_ge_m("corridor_min_lr_projection_m", s.corridor_min_lr_projection);
                sh.read_length_ge_m("corridor_max_cone_intrusion_m", s.corridor_max_cone_intrusion);
                sh.read_length_gt_m("corridor_max_midpoint_lateral_m", s.corridor_max_midpoint_lateral);
                sh.read_scalar_range("lookahead_min_color_score", s.lookahead_min_color_score, 0.0, 1.0);
                sh.read_scalar_range("min_station_advance_ratio", s.min_station_advance_ratio, 0.0, 1.0);
                sh.read_length_gt_m("local_kink_window_ds_m", s.local_kink_window_ds);
                sh.read_length_gt_m("local_kink_window_dist_m", s.local_kink_window_dist);
                sh.read_length_m("backward_step_dot_threshold_m", s.backward_step_dot_threshold);
                sh.read_scalar_range("sharp_kink_min_cos", s.sharp_kink_min_cos, -1.0, 1.0);
                sh.read_length_gt_m("adjacent_crossover_max_dist_m", s.adjacent_crossover_max_dist);
                sh.read_scalar_ge("max_forward_delaunay_steps", s.max_forward_delaunay_steps, size_t{0});
                sh.read_length_m("forward_ext_min_ahead_dot_m", s.forward_ext_min_ahead_dot);
                sh.read_scalar_range("forward_ext_min_smooth_cos", s.forward_ext_min_smooth_cos, -1.0, 1.0);
                sh.read_length_gt_m("closed_lap_trim_max_gap_m", s.closed_lap_trim_max_gap);
                sh.read_length_m("closed_lap_trim_dot_threshold_m", s.closed_lap_trim_dot_threshold);
                sh.read_length_gt_m("slam_closed_max_gate_gap_m", s.slam_closed_max_gate_gap);
                sh.read_deg_angle_gt("slam_closed_max_heading_diff_deg", s.slam_closed_max_heading_diff);
                sh.read_scalar_range("slam_closed_min_close_dot", s.slam_closed_min_close_dot, -1.0, 1.0);
                sh.read_scalar_range("map_only_min_close_dot", s.map_only_min_close_dot, -1.0, 1.0);
                sh.read_scalar_range(
                    "smoothing_max_offset_width_fraction",
                    s.smoothing_max_offset_width_fraction,
                    0.0,
                    1.0
                );
            });

            in.read_section("virtual_bridge", [&](MapReader& vb) {
                auto& v = p.virtual_bridge;
                vb.read_length_ge_m("min_cone_dist_m", v.min_cone_dist);
                vb.read_length_gt_m("max_cone_dist_m", v.max_cone_dist);
                vb.read_length_gt_m("min_gap_length_floor_m", v.min_gap_length_floor);
                vb.read_scalar_gt("min_gap_width_multiplier", v.min_gap_width_multiplier, 0.0);
                vb.read_scalar_range("interior_proj_t_min", v.interior_proj_t_min, 0.0, 1.0);
                vb.read_scalar_range("interior_proj_t_max", v.interior_proj_t_max, 0.0, 1.0);
                vb.read_scalar_range("inward_offset_blend_weight", v.inward_offset_blend_weight, 0.0, 1.0);
                vb.read_length_gt_m("merge_spacing_m", v.merge_spacing);
                vb.read_length_gt_m("tail_heading_blend_max_dist_m", v.tail_heading_blend_max_dist);
                vb.read_scalar_range("tail_heading_blend_min_cos", v.tail_heading_blend_min_cos, -1.0, 1.0);
                vb.read_scalar_ge("max_forward_steps", v.max_forward_steps, size_t{0});
                vb.read_length_ge_m("fwd_min_station_m", v.fwd_min_station);
                vb.read_length_gt_m("fwd_max_station_m", v.fwd_max_station);
                vb.read_length_gt_m("fwd_max_dist_m", v.fwd_max_dist);
                vb.read_length_ge_m("fwd_min_lateral_m", v.fwd_min_lateral);
                vb.read_length_gt_m("fwd_max_lateral_m", v.fwd_max_lateral);
                vb.read_length_gt_m("fwd_rail_min_step_m", v.fwd_rail_min_step);
                vb.read_length_gt_m("fwd_rail_max_step_m", v.fwd_rail_max_step);
                vb.read_scalar_range("fwd_rail_min_cos", v.fwd_rail_min_cos, -1.0, 1.0);
                vb.read_length_gt_m("fwd_virt_min_step_m", v.fwd_virt_min_step);
                vb.read_length_gt_m("fwd_virt_max_step_m", v.fwd_virt_max_step);
                vb.read_scalar_range("fwd_virt_min_cos", v.fwd_virt_min_cos, -1.0, 1.0);
                vb.read_length_gt_m("fwd_pair_max_stagger_m", v.fwd_pair_max_stagger);
                vb.read_scalar_range("fwd_pair_tan_blend_old", v.fwd_pair_tan_blend_old, 0.0, 1.0);
            });

            in.read_section("boundary_corridor", [&](MapReader& bc) {
                auto& b = p.boundary_corridor;
                bc.read_length_gt_m("knot_spacing_m", b.knot_spacing);
                bc.read_scalar_gt("min_knots", b.min_knots, size_t{1});
                bc.read_scalar_gt("max_knots", b.max_knots, size_t{1});
                if (b.min_knots > b.max_knots) {
                    throw std::runtime_error(
                        "planning.internal.boundary_corridor.min_knots must be <= max_knots."
                    );
                }
                bc.read_scalar_ge("smoothness_weight", b.smoothness_weight, 0.0);
                bc.read_scalar_gt("prior_weight", b.prior_weight, 0.0);
                bc.read_length_gt_m("huber_delta_m", b.huber_delta);
                bc.read_length_gt_m("outlier_residual_threshold_m", b.outlier_residual_threshold);
                bc.read_length_ge_m("min_interior_clearance_m", b.min_interior_clearance);
                bc.read_length_gt_m("min_half_width_m", b.min_half_width);
                bc.read_length_gt_m("max_half_width_m", b.max_half_width);
                if (b.min_half_width > b.max_half_width) {
                    throw std::runtime_error(
                        "planning.internal.boundary_corridor.min_half_width_m must be <= max_half_width_m."
                    );
                }
                bc.read_scalar_ge("irls_iterations", b.irls_iterations, uint32_t{0});
                bc.read_scalar_range(
                    "min_curvature_clearance_ratio",
                    b.min_curvature_clearance_ratio,
                    0.05,
                    0.95
                );
                bc.read_scalar_gt("max_width_slope", b.max_width_slope, 0.0);
                bc.read_length_gt_m("gap_bridge_support_threshold_m", b.gap_bridge_support_threshold);
                bc.read_length_ge_m(
                    "max_endpoint_longitudinal_overshoot_m",
                    b.max_endpoint_longitudinal_overshoot
                );
                bc.read_length_ge_m("duplicate_reclassified_radius_m", b.duplicate_reclassified_radius);
                bc.read_length_gt_m(
                    "min_corridor_association_half_width_m",
                    b.min_corridor_association_half_width
                );
                bc.read_scalar_gt("corridor_association_width_scale", b.corridor_association_width_scale, 0.0);
                bc.read_scalar_range(
                    "unknown_cone_resolved_probability",
                    b.unknown_cone_resolved_probability,
                    0.5,
                    1.0
                );
                bc.read_scalar_gt("reclassified_cone_fit_weight", b.reclassified_cone_fit_weight, 0.0);
                bc.read_scalar_gt("local_extension_fit_weight", b.local_extension_fit_weight, 0.0);
                bc.read_length_ge_m("wrong_side_lateral_threshold_m", b.wrong_side_lateral_threshold);
                bc.read_length_gt_m("projection_hint_window_m", b.projection_hint_window);
                bc.read_scalar_ge("closing_seam_sample_margin_samples", b.closing_seam_sample_margin, size_t{0});
            });
        }
    );
}

} // namespace config::detail
