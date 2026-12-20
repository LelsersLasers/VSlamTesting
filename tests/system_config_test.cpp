#include <cmath>
#include <exception>
#include <filesystem>
#include <print>
#include <stdexcept>
#include <string>

#include <yaml-cpp/yaml.h>

#include "config/camera_config_io.hpp"
#include "config/system_config.hpp"
#include "test_harness.hpp"
#include "utils/quantities.hpp"

namespace {

void expect_true(bool cond, const char* msg) {
    test_harness::record_check(cond, msg);
}

void expect_near(double a, double b, double tol, const char* msg) {
    test_harness::record_near(a, b, tol, msg, "expected");
}

template <typename Fn>
void expect_throws(Fn&& fn, const char* msg) {
    try {
        fn();
        test_harness::record_check(false, msg);
    } catch (const std::exception&) {
        // Expected.
    }
}

// 1. Verifies top-level vslam_config.yaml loads cleanly in Strict mode and matches C++ defaults.
void test_top_level_yaml_strict_and_matches_defaults() {
    const config::SystemConfig loaded =
        config::load_system_config("vslam_config.yaml", config::ConfigLoadMode::Strict);
    const config::SystemConfig def{};

    // Runtime & physical constants
    expect_true(
        loaded.runtime.default_video_path == def.runtime.default_video_path,
        "runtime.default_video_path matches default"
    );
    expect_near(loaded.runtime.fallback_fps_hz, def.runtime.fallback_fps_hz, 1e-12, "fallback_fps_hz");
    expect_true(
        loaded.runtime.latency_window_frames == def.runtime.latency_window_frames &&
            loaded.ui.latency_window_frames == def.ui.latency_window_frames,
        "latency_window_frames matches default"
    );
    expect_near(
        utils::siValue(loaded.cone_geometry.small_height),
        utils::siValue(def.cone_geometry.small_height),
        1e-12,
        "small_height_m"
    );
    expect_near(
        utils::siValue(loaded.cone_geometry.small_base_radius),
        utils::siValue(def.cone_geometry.small_base_radius),
        1e-12,
        "small_base_radius_m"
    );
    expect_near(
        utils::siValue(loaded.cone_geometry.big_orange_height),
        utils::siValue(def.cone_geometry.big_orange_height),
        1e-12,
        "big_orange_height_m"
    );

    // Perception & local mapping (both knobs & internal)
    expect_true(loaded.yolo_detector.input_size == def.yolo_detector.input_size, "yolo.input_size");
    expect_true(
        loaded.yolo_detector.letterbox_fill_gray == def.yolo_detector.letterbox_fill_gray &&
            loaded.yolo_detector.yellow_class_id == def.yolo_detector.yellow_class_id,
        "yolo internal defaults"
    );
    expect_near(
        loaded.yolo_detector.confidence_threshold,
        def.yolo_detector.confidence_threshold,
        1e-6,
        "perception.confidence_threshold"
    );
    expect_near(
        utils::degValue(loaded.local_mapper.dynamic_pitch_sigma),
        utils::degValue(def.local_mapper.dynamic_pitch_sigma),
        1e-9,
        "local_mapper.dynamic_pitch_sigma"
    );
    expect_near(
        loaded.local_mapper.horizon_ray_z_cutoff,
        def.local_mapper.horizon_ray_z_cutoff,
        1e-12,
        "local_mapper.horizon_ray_z_cutoff"
    );

    // Tracking & odometry
    expect_near(
        loaded.cone_tracker.association.mahalanobis_gate,
        def.cone_tracker.association.mahalanobis_gate,
        1e-12,
        "cone_tracker.association.mahalanobis_gate"
    );
    expect_near(
        utils::siValue(loaded.cone_tracker.maneuver_correlation_time),
        utils::siValue(def.cone_tracker.maneuver_correlation_time),
        1e-12,
        "cone_tracker.maneuver_correlation_time"
    );
    expect_near(
        utils::siValue(loaded.cone_tracker.yaw_rate_sigma),
        utils::siValue(def.cone_tracker.yaw_rate_sigma),
        1e-12,
        "cone_tracker.yaw_rate_sigma"
    );
    expect_near(
        loaded.odometry.registration.pitch.pitch_decoupling_depth_noise_scale,
        def.odometry.registration.pitch.pitch_decoupling_depth_noise_scale,
        1e-12,
        "registration.pitch.pitch_decoupling_depth_noise_scale"
    );
    expect_near(
        loaded.odometry.velocity.nominal_frame_rate_hz,
        def.odometry.velocity.nominal_frame_rate_hz,
        1e-12,
        "odometry.velocity.nominal_frame_rate_hz"
    );

    // Global map, loop closure, SLAM backend
    expect_true(
        loaded.global_map.reobservation_min_frame_gap == def.global_map.reobservation_min_frame_gap &&
            loaded.loop_closure.reobservation_min_frame_gap ==
                def.loop_closure.reobservation_min_frame_gap &&
            loaded.slam_backend.cadence.reobservation_min_frame_gap ==
                def.slam_backend.cadence.reobservation_min_frame_gap,
        "shared reobservation_min_frame_gap parity"
    );
    expect_true(
        loaded.global_map.existence.min_inter_pass_matches_for_pruning ==
            def.global_map.existence.min_inter_pass_matches_for_pruning &&
            loaded.global_map.existence.max_tentative_consecutive_misses ==
                def.global_map.existence.max_tentative_consecutive_misses &&
            loaded.global_map.existence.min_close_observations_to_certify_pass ==
                def.global_map.existence.min_close_observations_to_certify_pass &&
            loaded.global_map.post_lap_new_landmark_min_matches ==
                def.global_map.post_lap_new_landmark_min_matches &&
            loaded.global_map.max_drift_missed_frames == def.global_map.max_drift_missed_frames,
        "global_map existence, drift, and post-lap match counts"
    );
    expect_near(
        loaded.global_map.cross_ray_variance_fraction,
        def.global_map.cross_ray_variance_fraction,
        1e-12,
        "global_map.cross_ray_variance_fraction"
    );
    expect_near(
        utils::degValue(loaded.global_map.existence.visibility_fov_margin),
        utils::degValue(def.global_map.existence.visibility_fov_margin),
        1e-9,
        "global_map.existence.visibility_fov_margin"
    );
    expect_near(
        utils::siValue(loaded.global_map.existence.unexplained_detection_radius),
        utils::siValue(def.global_map.existence.unexplained_detection_radius),
        1e-12,
        "global_map.existence.unexplained_detection_radius"
    );
    expect_near(
        utils::siValue(loaded.global_map.existence.close_corroboration_max_range),
        utils::siValue(def.global_map.existence.close_corroboration_max_range),
        1e-12,
        "global_map.existence.close_corroboration_max_range"
    );
    expect_near(
        utils::siValue(loaded.global_map.existence.max_approach_curvature),
        utils::siValue(def.global_map.existence.max_approach_curvature),
        1e-12,
        "global_map.existence.max_approach_curvature"
    );
    expect_near(
        utils::degValue(loaded.global_map.existence.max_approach_yaw_difference),
        utils::degValue(def.global_map.existence.max_approach_yaw_difference),
        1e-9,
        "global_map.existence.max_approach_yaw_difference"
    );
    expect_near(
        loaded.loop_closure.open_loop_trans_drift_per_m,
        def.loop_closure.open_loop_trans_drift_per_m,
        1e-12,
        "loop_closure.open_loop_trans_drift_per_m"
    );
    expect_true(
        loaded.loop_closure.min_competing_candidate_inliers ==
            def.loop_closure.min_competing_candidate_inliers &&
            loaded.loop_closure.min_track_lock_full_bearing_cones ==
                def.loop_closure.min_track_lock_full_bearing_cones,
        "loop_closure competing/bearing cone counts"
    );
    expect_near(
        loaded.loop_closure.min_track_lock_lon_spread_ratio,
        def.loop_closure.min_track_lock_lon_spread_ratio,
        1e-12,
        "loop_closure.min_track_lock_lon_spread_ratio"
    );
    expect_near(
        loaded.loop_closure.closed_loop_base_trans_inlier_scale,
        def.loop_closure.closed_loop_base_trans_inlier_scale,
        1e-12,
        "loop_closure.closed_loop_base_trans_inlier_scale"
    );
    expect_near(
        loaded.loop_closure.track_lock_anchor_consistency_inlier_scale,
        def.loop_closure.track_lock_anchor_consistency_inlier_scale,
        1e-12,
        "loop_closure.track_lock_anchor_consistency_inlier_scale"
    );
    expect_true(
        loaded.loop_closure.recovery_min_query_track_hits ==
                def.loop_closure.recovery_min_query_track_hits &&
            loaded.loop_closure.recovery_local_min_consistent_frames ==
                def.loop_closure.recovery_local_min_consistent_frames &&
            loaded.loop_closure.recovery_open_loop_fallback_frames ==
                def.loop_closure.recovery_open_loop_fallback_frames &&
            loaded.loop_closure.recovery_reassociation_grace_frames ==
                def.loop_closure.recovery_reassociation_grace_frames,
        "loop_closure recovery integer defaults"
    );
    expect_near(
        utils::siValue(loaded.loop_closure.recovery_local_base_search_radius),
        utils::siValue(def.loop_closure.recovery_local_base_search_radius),
        1e-12,
        "loop_closure.recovery_local_base_search_radius"
    );
    expect_near(
        utils::siValue(loaded.loop_closure.recovery_max_assumed_speed),
        utils::siValue(def.loop_closure.recovery_max_assumed_speed),
        1e-12,
        "loop_closure.recovery_max_assumed_speed"
    );
    expect_near(
        utils::siValue(loaded.loop_closure.recovery_max_local_search_radius),
        utils::siValue(def.loop_closure.recovery_max_local_search_radius),
        1e-12,
        "loop_closure.recovery_max_local_search_radius"
    );
    expect_near(
        utils::degValue(loaded.loop_closure.recovery_local_base_yaw_tolerance),
        utils::degValue(def.loop_closure.recovery_local_base_yaw_tolerance),
        1e-9,
        "loop_closure.recovery_local_base_yaw_tolerance"
    );
    expect_near(
        utils::siValue(loaded.loop_closure.recovery_max_assumed_yaw_rate),
        utils::siValue(def.loop_closure.recovery_max_assumed_yaw_rate),
        1e-12,
        "loop_closure.recovery_max_assumed_yaw_rate"
    );
    expect_near(
        utils::degValue(loaded.loop_closure.recovery_max_local_yaw_tolerance),
        utils::degValue(def.loop_closure.recovery_max_local_yaw_tolerance),
        1e-9,
        "loop_closure.recovery_max_local_yaw_tolerance"
    );
    expect_near(
        utils::degValue(loaded.loop_closure.recovery_max_heading_diff),
        utils::degValue(def.loop_closure.recovery_max_heading_diff),
        1e-9,
        "loop_closure.recovery_max_heading_diff"
    );
    expect_near(
        utils::siValue(loaded.loop_closure.recovery_max_rms_residual),
        utils::siValue(def.loop_closure.recovery_max_rms_residual),
        1e-12,
        "loop_closure.recovery_max_rms_residual"
    );
    expect_near(
        utils::siValue(loaded.loop_closure.recovery_temporal_trans_tol),
        utils::siValue(def.loop_closure.recovery_temporal_trans_tol),
        1e-12,
        "loop_closure.recovery_temporal_trans_tol"
    );
    expect_near(
        utils::degValue(loaded.loop_closure.recovery_temporal_yaw_tol),
        utils::degValue(def.loop_closure.recovery_temporal_yaw_tol),
        1e-9,
        "loop_closure.recovery_temporal_yaw_tol"
    );
    expect_true(
        loaded.slam_backend.backbone.mode == def.slam_backend.backbone.mode,
        "slam_backend.backbone.mode matches default"
    );
    expect_true(
        loaded.slam_backend.relocalization.anchor_min_matches ==
            def.slam_backend.relocalization.anchor_min_matches,
        "slam_backend.relocalization.anchor_min_matches"
    );
    expect_near(
        loaded.slam_backend.optimizer.lm_min_shrink_factor,
        def.slam_backend.optimizer.lm_min_shrink_factor,
        1e-12,
        "optimizer.lm_min_shrink_factor"
    );
    expect_true(
        loaded.slam_backend.optimizer.max_iterations == def.slam_backend.optimizer.max_iterations,
        "slam_backend.optimizer.max_iterations"
    );

    // Planning & UI
    expect_near(
        utils::siValue(loaded.track_reconstructor.min_track_width),
        utils::siValue(def.track_reconstructor.min_track_width),
        1e-12,
        "planning.min_track_width"
    );
    expect_near(
        loaded.track_reconstructor.scoring.closed_loop_score_bonus,
        def.track_reconstructor.scoring.closed_loop_score_bonus,
        1e-12,
        "planning.scoring.closed_loop_score_bonus"
    );
    expect_near(
        loaded.track_reconstructor.boundary_corridor.max_width_slope,
        def.track_reconstructor.boundary_corridor.max_width_slope,
        1e-12,
        "planning.boundary_corridor.max_width_slope"
    );
    expect_true(
        loaded.ui.window_width_px == def.ui.window_width_px &&
            loaded.ui.max_coasting_frames == def.ui.max_coasting_frames,
        "ui defaults"
    );
    expect_near(
        utils::siValue(loaded.ui.max_color_speed),
        utils::siValue(def.ui.max_color_speed),
        1e-12,
        "ui.max_color_speed"
    );
    expect_near(
        utils::siValue(loaded.ui.max_rail_segment_length),
        utils::siValue(def.ui.max_rail_segment_length),
        1e-12,
        "ui.max_rail_segment_length"
    );
}

// 2. Verifies shared, knobs, and internal overrides propagate cleanly to all consuming subsystems.
void test_shared_override_propagation() {
    const YAML::Node override_yaml = YAML::Load(R"(
physical_constants:
  cones:
    small_base_radius_m: 0.130
shared:
  reobservation_min_frame_gap_frames: 120
  color_matching:
    unknown_color_penalty: 0.42
  cone_noise_model:
    longitudinal_sigma_floor_m: 0.08
  landmark_fusion:
    repeated_observation_information_gain: 0.50
  fallback_relative_pose:
    trans_sigma_m: 0.40
perception:
  knobs:
    confidence_threshold: 0.42
slam_backend:
  knobs:
    backbone_mode: "AlwaysRaw"
    optimize_every_n_frames: 5
  internal:
    optimizer:
      method: "GaussNewton"
      max_iterations: 15
ui:
  knobs:
    max_color_speed_mps: 22.0
    max_rail_segment_length_m: 9.5
)");

    const config::SystemConfig cfg =
        config::load_system_config(override_yaml, config::ConfigLoadMode::AllowDefaults);

    expect_near(utils::siValue(cfg.local_mapper.cone_geometry.small_base_radius), 0.130, 1e-12, "cone radius -> local_mapper");
    expect_near(utils::siValue(cfg.global_map.cone_geometry.small_base_radius), 0.130, 1e-12, "cone radius -> global_map");
    expect_near(utils::siValue(cfg.ui.cone_geometry.small_base_radius), 0.130, 1e-12, "cone radius -> ui");

    expect_true(cfg.global_map.reobservation_min_frame_gap == 120, "reobs gap -> global_map");
    expect_true(cfg.loop_closure.reobservation_min_frame_gap == 120, "reobs gap -> loop_closure");
    expect_true(cfg.slam_backend.cadence.reobservation_min_frame_gap == 120, "reobs gap -> slam_backend");

    expect_near(cfg.cone_tracker.color_match.unknown_color_penalty, 0.42, 1e-12, "color penalty -> cone_tracker");
    expect_near(cfg.global_map.color_match.unknown_color_penalty, 0.42, 1e-12, "color penalty -> global_map");

    expect_near(utils::siValue(cfg.odometry.registration.noise_model.longitudinal_sigma_floor), 0.08, 1e-12, "lon floor -> registration");
    expect_near(utils::siValue(cfg.slam_backend.observation.cone_longitudinal_sigma_floor), 0.08, 1e-12, "lon floor -> slam_backend");

    expect_near(cfg.global_map.repeated_observation_information_gain, 0.50, 1e-12, "info gain -> global_map");
    expect_near(cfg.slam_backend.observation.repeated_observation_information_gain, 0.50, 1e-12, "info gain -> slam_backend");

    expect_near(utils::siValue(cfg.odometry.coasting_trans_sigma_per_frame), 0.40, 1e-12, "fallback trans -> odometry");
    expect_near(utils::siValue(cfg.slam_backend.backbone.fallback_rel_trans_sigma), 0.40, 1e-12, "fallback trans -> slam_backend");

    expect_near(cfg.yolo_detector.confidence_threshold, 0.42, 1e-6, "perception.knobs.confidence_threshold override");
    expect_true(cfg.slam_backend.backbone.mode == estimator::BackboneMode::AlwaysRaw, "unified backbone_mode override");
    expect_true(cfg.slam_backend.cadence.optimize_every_n_frames == 5, "knobs optimize_every_n_frames override");
    expect_true(cfg.slam_backend.optimizer.method == slam::SolverMethod::GaussNewton, "solver method override");
    expect_true(cfg.slam_backend.optimizer.max_iterations == 15, "optimizer max_iterations override");
    expect_near(utils::siValue(cfg.ui.max_color_speed), 22.0, 1e-12, "ui.knobs.max_color_speed_mps override");
    expect_near(utils::siValue(cfg.ui.max_rail_segment_length), 9.5, 1e-12, "ui.knobs.max_rail_segment_length_m override");
}

// 3. Verifies strict validation rejects unknown keys, missing keys, NaN/Inf, bad enums, and bad ranges.
void test_validation_and_error_handling() {
    expect_throws(
        [] {
            const YAML::Node bad = YAML::Load("unknown_top_key: 123\n");
            (void)config::load_system_config(bad, config::ConfigLoadMode::AllowDefaults);
        },
        "unknown top-level key rejected"
    );

    expect_throws(
        [] {
            const YAML::Node bad = YAML::Load("perception:\n  classic:\n    knobs:\n      min_width_px: 5\n");
            (void)config::load_system_config(bad, config::ConfigLoadMode::AllowDefaults);
        },
        "legacy perception.classic section rejected"
    );

    expect_throws(
        [] {
            const YAML::Node bad = YAML::Load("perception:\n  yolo:\n    knobs:\n      input_size_px: 640\n");
            (void)config::load_system_config(bad, config::ConfigLoadMode::AllowDefaults);
        },
        "legacy perception.yolo nesting rejected"
    );

    expect_throws(
        [] {
            const YAML::Node bad = YAML::Load("tracking:\n  knobs:\n    typo_gate: 3.5\n");
            (void)config::load_system_config(bad, config::ConfigLoadMode::AllowDefaults);
        },
        "unknown key inside knobs rejected"
    );

    expect_throws(
        [] {
            const YAML::Node bad = YAML::Load("tracking:\n  internal:\n    typo_inner: 1.0\n");
            (void)config::load_system_config(bad, config::ConfigLoadMode::AllowDefaults);
        },
        "unknown key inside internal rejected"
    );

    expect_throws(
        [] {
            const YAML::Node partial = YAML::Load("runtime:\n  fallback_fps_hz: 30.0\n");
            (void)config::load_system_config(partial, config::ConfigLoadMode::Strict);
        },
        "missing keys rejected in Strict mode"
    );

    expect_throws(
        [] {
            const YAML::Node bad_nan = YAML::Load(
                "local_mapping:\n  knobs:\n    max_range_m: .nan\n"
            );
            (void)config::load_system_config(bad_nan, config::ConfigLoadMode::AllowDefaults);
        },
        "NaN floating-point value rejected"
    );

    expect_throws(
        [] {
            const YAML::Node bad_inf = YAML::Load(
                "local_mapping:\n  knobs:\n    max_range_m: .inf\n"
            );
            (void)config::load_system_config(bad_inf, config::ConfigLoadMode::AllowDefaults);
        },
        "Inf floating-point value rejected"
    );

    expect_throws(
        [] {
            const YAML::Node bad_neg = YAML::Load(
                "local_mapping:\n  knobs:\n    dynamic_pitch_sigma_deg: -0.5\n"
            );
            (void)config::load_system_config(bad_neg, config::ConfigLoadMode::AllowDefaults);
        },
        "negative sigma rejected"
    );

    expect_throws(
        [] {
            const YAML::Node bad_enum = YAML::Load(
                "slam_backend:\n  internal:\n    optimizer:\n      method: \"InvalidSolver\"\n"
            );
            (void)config::load_system_config(bad_enum, config::ConfigLoadMode::AllowDefaults);
        },
        "invalid enum rejected"
    );

    expect_throws(
        [] {
            const YAML::Node bad_range = YAML::Load(
                "planning:\n  knobs:\n    track_width:\n      min_track_width_m: 10.0\n      max_track_width_m: 2.0\n"
            );
            (void)config::load_system_config(bad_range, config::ConfigLoadMode::AllowDefaults);
        },
        "inverted min/max track width rejected"
    );

    expect_throws(
        [] {
            const YAML::Node bad_tau = YAML::Load(
                "tracking:\n  internal:\n    maneuver_correlation_time_s: 0.0\n"
            );
            (void)config::load_system_config(bad_tau, config::ConfigLoadMode::AllowDefaults);
        },
        "non-positive tracking.internal.maneuver_correlation_time_s rejected"
    );

    expect_throws(
        [] {
            const YAML::Node bad_log_odds = YAML::Load(
                "global_mapping:\n  internal:\n    existence:\n      reject_log_odds: 0.5\n      confirm_log_odds: 0.0\n"
            );
            (void)config::load_system_config(bad_log_odds, config::ConfigLoadMode::AllowDefaults);
        },
        "inconsistent existence log-odds bounds rejected"
    );

    expect_throws(
        [] {
            const YAML::Node bad_verify = YAML::Load(
                "global_mapping:\n  internal:\n    existence:\n"
                "      confirmed_verification_min_range_m: 10.0\n"
                "      confirmed_verification_max_range_m: 5.0\n"
            );
            (void)config::load_system_config(bad_verify, config::ConfigLoadMode::AllowDefaults);
        },
        "inverted existence confirmed_verification range rejected"
    );

    expect_throws(
        [] {
            const YAML::Node bad_win = YAML::Load("runtime:\n  latency_window_frames: 0\n");
            (void)config::load_system_config(bad_win, config::ConfigLoadMode::AllowDefaults);
        },
        "zero runtime.latency_window_frames rejected"
    );
}

// 4. Verifies every checked-in dataset camera_config.yaml loads and validates cleanly, and
//    rejects malformed camera/ROI fields.
void test_all_dataset_camera_configs() {
    namespace fs = std::filesystem;
    size_t checked = 0;
    const fs::path input_root{"input"};
    expect_true(fs::exists(input_root) && fs::is_directory(input_root), "input/ directory exists");

    for (const auto& entry : fs::directory_iterator(input_root)) {
        if (!entry.is_directory()) {
            continue;
        }
        const fs::path cfg_path = entry.path() / "camera_config.yaml";
        if (!fs::exists(cfg_path)) {
            continue;
        }
        const auto calib = config::load_camera_calibration(cfg_path.string());
        const auto roi = config::load_roi_config(cfg_path.string());
        expect_true(calib.has_observable_metric_scale(), "camera has observable metric scale");
        expect_true(calib.fx_px > 0.0 && calib.fy_px > 0.0, "camera focal lengths > 0");
        expect_true(roi.horizon_y >= 0, "roi horizon_y >= 0");
        ++checked;
    }
    expect_true(checked >= 10, "validated at least 10 dataset camera_config.yaml files");

    expect_throws(
        [] {
            const YAML::Node bad_cam = YAML::Load(R"(
image_size: [1920, 1080]
intrinsics:
  fx: 1000.0
  fy: 1000.0
  cx: 960.0
  cy: 540.0
extrinsics:
  mount_position_m: [1.0, 0.0, 1.0]
  roll_deg: .nan
  pitch_deg: 5.0
  yaw_deg: 0.0
)");
            (void)config::load_camera_calibration(bad_cam);
        },
        "non-finite roll_deg rejected in camera_config_io"
    );

    expect_throws(
        [] {
            const YAML::Node bad_roi = YAML::Load(R"(
image_size: [1920, 1080]
roi:
  horizon_y: 2500
)");
            (void)config::load_roi_config(bad_roi);
        },
        "out-of-bounds roi.horizon_y rejected in camera_config_io"
    );
}

} // namespace

int main() {
    test_top_level_yaml_strict_and_matches_defaults();
    test_shared_override_propagation();
    test_validation_and_error_handling();
    test_all_dataset_camera_configs();
    if (test_harness::failure_count() > 0) {
        std::println(stderr, "system_config_test: {} check(s) failed.", test_harness::failure_count());
        return 1;
    }
    std::println("system_config_test: all checks passed.");
    return 0;
}
