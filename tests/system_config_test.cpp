#include <cmath>
#include <exception>
#include <print>
#include <stdexcept>
#include <string>

#include <yaml-cpp/yaml.h>

#include "config/system_config.hpp"
#include "utils/quantities.hpp"

namespace {

int g_failures = 0;

void expect_true(bool cond, const char* msg) {
    if (!cond) {
        std::println(stderr, "[FAIL] {}", msg);
        ++g_failures;
    }
}

void expect_near(double a, double b, double tol, const char* msg) {
    if (!std::isfinite(a) || !std::isfinite(b) || std::abs(a - b) > tol) {
        std::println(stderr, "[FAIL] {} (got {:.9g}, expected {:.9g})", msg, a, b);
        ++g_failures;
    }
}

template <typename Fn>
void expect_throws(Fn&& fn, const char* msg) {
    try {
        fn();
        std::println(stderr, "[FAIL] expected exception: {}", msg);
        ++g_failures;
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

    // Perception & local mapping
    expect_true(loaded.yolo_detector.input_size == def.yolo_detector.input_size, "yolo.input_size");
    expect_near(
        loaded.yolo_detector.confidence_threshold,
        def.yolo_detector.confidence_threshold,
        1e-6,
        "yolo.confidence_threshold"
    );
    expect_true(
        loaded.classic_detector.hsv_blue.h_min == def.classic_detector.hsv_blue.h_min &&
            loaded.classic_detector.morph_close_kernel_height_px ==
                def.classic_detector.morph_close_kernel_height_px,
        "classic HSV and morph kernel defaults"
    );
    expect_near(
        utils::degValue(loaded.local_mapper.dynamic_pitch_sigma),
        utils::degValue(def.local_mapper.dynamic_pitch_sigma),
        1e-9,
        "local_mapper.dynamic_pitch_sigma"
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
            loaded.global_map.loop_closure.reobservation_min_frame_gap ==
                def.global_map.loop_closure.reobservation_min_frame_gap &&
            loaded.slam_backend.reobservation_min_frame_gap ==
                def.slam_backend.reobservation_min_frame_gap,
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
                def.global_map.post_lap_new_landmark_min_matches,
        "global_map existence and post-lap match counts"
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
        loaded.global_map.loop_closure.open_loop_trans_drift_per_m,
        def.global_map.loop_closure.open_loop_trans_drift_per_m,
        1e-12,
        "loop_closure.open_loop_trans_drift_per_m"
    );
    expect_true(
        loaded.global_map.loop_closure.min_competing_candidate_inliers ==
            def.global_map.loop_closure.min_competing_candidate_inliers &&
            loaded.global_map.loop_closure.min_track_lock_full_bearing_cones ==
                def.global_map.loop_closure.min_track_lock_full_bearing_cones,
        "loop_closure competing/bearing cone counts"
    );
    expect_near(
        loaded.global_map.loop_closure.min_track_lock_lon_spread_ratio,
        def.global_map.loop_closure.min_track_lock_lon_spread_ratio,
        1e-12,
        "loop_closure.min_track_lock_lon_spread_ratio"
    );
    expect_near(
        loaded.global_map.loop_closure.closed_loop_base_trans_inlier_scale,
        def.global_map.loop_closure.closed_loop_base_trans_inlier_scale,
        1e-12,
        "loop_closure.closed_loop_base_trans_inlier_scale"
    );
    expect_near(
        loaded.global_map.loop_closure.track_lock_anchor_consistency_inlier_scale,
        def.global_map.loop_closure.track_lock_anchor_consistency_inlier_scale,
        1e-12,
        "loop_closure.track_lock_anchor_consistency_inlier_scale"
    );
    expect_true(
        loaded.slam_backend.relocalization_anchor_min_matches ==
            def.slam_backend.relocalization_anchor_min_matches,
        "slam_backend.relocalization_anchor_min_matches"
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
}

// 2. Verifies shared and physical_constants overrides propagate to all consuming subsystems.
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
slam_backend:
  optimizer:
    method: "GaussNewton"
    max_iterations: 15
)");

    const config::SystemConfig cfg =
        config::load_system_config(override_yaml, config::ConfigLoadMode::AllowDefaults);

    expect_near(utils::siValue(cfg.local_mapper.cone_geometry.small_base_radius), 0.130, 1e-12, "cone radius -> local_mapper");
    expect_near(utils::siValue(cfg.global_map.cone_geometry.small_base_radius), 0.130, 1e-12, "cone radius -> global_map");
    expect_near(utils::siValue(cfg.ui.cone_geometry.small_base_radius), 0.130, 1e-12, "cone radius -> ui");

    expect_true(cfg.global_map.reobservation_min_frame_gap == 120, "reobs gap -> global_map");
    expect_true(cfg.global_map.loop_closure.reobservation_min_frame_gap == 120, "reobs gap -> loop_closure");
    expect_true(cfg.slam_backend.reobservation_min_frame_gap == 120, "reobs gap -> slam_backend");

    expect_near(cfg.cone_tracker.color_match.unknown_color_penalty, 0.42, 1e-12, "color penalty -> cone_tracker");
    expect_near(cfg.global_map.unknown_color_penalty, 0.42, 1e-12, "color penalty -> global_map");

    expect_near(utils::siValue(cfg.odometry.registration.noise_model.longitudinal_sigma_floor), 0.08, 1e-12, "lon floor -> registration");
    expect_near(utils::siValue(cfg.slam_backend.cone_longitudinal_sigma_floor), 0.08, 1e-12, "lon floor -> slam_backend");

    expect_near(cfg.global_map.repeated_observation_information_gain, 0.50, 1e-12, "info gain -> global_map");
    expect_near(cfg.slam_backend.repeated_observation_information_gain, 0.50, 1e-12, "info gain -> slam_backend");

    expect_near(utils::siValue(cfg.odometry.coasting_trans_sigma_per_frame), 0.40, 1e-12, "fallback trans -> odometry");
    expect_near(utils::siValue(cfg.slam_backend.fallback_rel_trans_sigma), 0.40, 1e-12, "fallback trans -> slam_backend");

    expect_true(cfg.slam_backend.optimizer.method == slam::SolverMethod::GaussNewton, "solver method override");
    expect_true(cfg.slam_backend.optimizer.max_iterations == 15, "optimizer max_iterations override");
}

// 3. Verifies strict validation rejects unknown keys, missing keys (Strict), bad enums, and bad ranges.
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
            const YAML::Node bad = YAML::Load("tracking:\n  typo_gate: 3.5\n");
            (void)config::load_system_config(bad, config::ConfigLoadMode::AllowDefaults);
        },
        "unknown nested key rejected"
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
            const YAML::Node bad_enum = YAML::Load(
                "slam_backend:\n  optimizer:\n    method: \"InvalidSolver\"\n"
            );
            (void)config::load_system_config(bad_enum, config::ConfigLoadMode::AllowDefaults);
        },
        "invalid enum rejected"
    );

    expect_throws(
        [] {
            const YAML::Node bad_range = YAML::Load(
                "planning:\n  track_width:\n    min_track_width_m: 10.0\n    max_track_width_m: 2.0\n"
            );
            (void)config::load_system_config(bad_range, config::ConfigLoadMode::AllowDefaults);
        },
        "inverted min/max track width rejected"
    );

    expect_throws(
        [] {
            const YAML::Node bad_tau = YAML::Load(
                "tracking:\n  maneuver_correlation_time_s: 0.0\n"
            );
            (void)config::load_system_config(bad_tau, config::ConfigLoadMode::AllowDefaults);
        },
        "non-positive tracking.maneuver_correlation_time_s rejected"
    );

    expect_throws(
        [] {
            const YAML::Node bad_log_odds = YAML::Load(
                "global_mapping:\n  existence:\n    reject_log_odds: 0.5\n    confirm_log_odds: 0.0\n"
            );
            (void)config::load_system_config(bad_log_odds, config::ConfigLoadMode::AllowDefaults);
        },
        "inconsistent existence log-odds bounds rejected"
    );

    expect_throws(
        [] {
            const YAML::Node bad_verify = YAML::Load(
                "global_mapping:\n  existence:\n"
                "    confirmed_verification_min_range_m: 10.0\n"
                "    confirmed_verification_max_range_m: 5.0\n"
            );
            (void)config::load_system_config(bad_verify, config::ConfigLoadMode::AllowDefaults);
        },
        "inverted existence confirmed_verification range rejected"
    );
}

} // namespace

int main() {
    test_top_level_yaml_strict_and_matches_defaults();
    test_shared_override_propagation();
    test_validation_and_error_handling();

    if (g_failures > 0) {
        std::println(stderr, "system_config_test: {} check(s) failed.", g_failures);
        return 1;
    }
    std::println("system_config_test: all checks passed.");
    return 0;
}
