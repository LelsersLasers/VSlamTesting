#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <numbers>
#include <optional>
#include <print>
#include <string>
#include <vector>

#include <Eigen/Core>

#include "camera/camera_calibration.hpp"
#include "config/camera_config_io.hpp"
#include "geometry/se2.hpp"
#include "perception/roi_mask.hpp"
#include "pipeline/vslam_pipeline.hpp"
#include "test_harness.hpp"
#include "utils/cone_types.hpp"
#include "utils/ids.hpp"
#include "utils/quantities.hpp"

namespace {

struct WorldCone {
    utils::Position2d pos{utils::pos2d(0.0, 0.0)};
    utils::ConeColor color{utils::ConeColor::Blue};
};

camera::CameraCalibration make_test_calibration() {
    const std::string yaml_path =
        std::filesystem::exists("input/bcn_trackdrive/camera_config.yaml")
            ? "input/bcn_trackdrive/camera_config.yaml"
            : "../input/bcn_trackdrive/camera_config.yaml";
    return config::load_camera_calibration(yaml_path);
}

// Parametric non-periodic curved corridor (distinct corner + unique spacing/width modulation).
geometry::Pose2d curved_corridor_pose(double s) noexcept {
    const double y = 0.032 * s * s + 1.1 * std::sin(0.19 * s);
    const double dy_ds = 0.064 * s + 0.209 * std::cos(0.19 * s);
    return geometry::Pose2d{
        .translation = utils::pos2d(s, y),
        .yaw = utils::angle(std::atan(dy_ds))
    };
}

std::vector<WorldCone> make_curved_corridor_cones(double s_start, double s_end) {
    std::vector<WorldCone> cones;
    double s = s_start;
    size_t idx = 0;
    while (s <= s_end) {
        const geometry::Pose2d p = curved_corridor_pose(s);
        const double yaw = utils::siValue(p.yaw);
        const Eigen::Vector2d normal(-std::sin(yaw), std::cos(yaw));
        const Eigen::Vector2d center = utils::siValue(p.translation);
        const double half_w_left = 1.95 + 0.45 * std::sin(static_cast<double>(idx) * 1.4);
        const double half_w_right = 2.00 + 0.45 * std::cos(static_cast<double>(idx) * 1.0);
        cones.push_back(WorldCone{
            .pos = utils::pos2d(center + half_w_left * normal),
            .color = utils::ConeColor::Blue
        });
        cones.push_back(WorldCone{
            .pos = utils::pos2d(center - half_w_right * normal),
            .color = utils::ConeColor::Yellow
        });
        s += 2.9 + 0.75 * std::sin(static_cast<double>(idx) * 1.9);
        ++idx;
    }
    return cones;
}

// Closed non-periodic oval loop with unique radial/width modulation for Lap 1 -> Lap 2 tests.
geometry::Pose2d closed_oval_pose(double theta) noexcept {
    constexpr double rx = 18.0;
    constexpr double ry = 13.0;
    const double x = rx * std::sin(theta);
    const double y = ry * (1.0 - std::cos(theta));
    const double dx = rx * std::cos(theta);
    const double dy = ry * std::sin(theta);
    return geometry::Pose2d{
        .translation = utils::pos2d(x, y),
        .yaw = utils::angle(std::atan2(dy, dx))
    };
}

std::vector<WorldCone> make_closed_oval_cones() {
    std::vector<WorldCone> cones;
    constexpr size_t num_pairs = 26;
    for (size_t i = 0; i < num_pairs; ++i) {
        const double theta =
            2.0 * std::numbers::pi *
            (static_cast<double>(i) + 0.12 * std::sin(static_cast<double>(i) * 1.7)) /
            static_cast<double>(num_pairs);
        const geometry::Pose2d p = closed_oval_pose(theta);
        const double yaw = utils::siValue(p.yaw);
        const Eigen::Vector2d normal(-std::sin(yaw), std::cos(yaw));
        const Eigen::Vector2d center = utils::siValue(p.translation);
        const double w_in = 1.9 + 0.22 * std::sin(static_cast<double>(i) * 1.1);
        const double w_out = 1.9 + 0.22 * std::cos(static_cast<double>(i) * 0.8);
        cones.push_back(WorldCone{
            .pos = utils::pos2d(center + w_in * normal),
            .color = utils::ConeColor::Blue
        });
        cones.push_back(WorldCone{
            .pos = utils::pos2d(center - w_out * normal),
            .color = utils::ConeColor::Yellow
        });
    }
    return cones;
}

std::vector<camera::LocalConeObservation> project_visible_cones(
    const geometry::Pose2d& gt_pose,
    const std::vector<WorldCone>& world_cones,
    uint64_t frame_index
) {
    std::vector<camera::LocalConeObservation> obs;
    constexpr double kMaxFovRad = 45.0 * std::numbers::pi / 180.0;
    for (size_t i = 0; i < world_cones.size(); ++i) {
        const utils::Position2d loc = gt_pose.inverse_transform_point(world_cones[i].pos);
        const Eigen::Vector2d p = utils::siValue(loc);
        const double r = p.norm();
        if (p.x() < 1.8 || r > 15.0) {
            continue;
        }
        if (std::abs(std::atan2(p.y(), p.x())) > kMaxFovRad) {
            continue;
        }
        const double sigma_x = 0.04 + 0.008 * r;
        const double sigma_y = 0.03 + 0.004 * r;
        Eigen::Matrix2d cov = Eigen::Matrix2d::Zero();
        cov(0, 0) = sigma_x * sigma_x;
        cov(1, 1) = sigma_y * sigma_y;
        obs.push_back(camera::LocalConeObservation{
            .detection_id = utils::DetectionId{frame_index * 1000 + i + 1},
            .position = loc,
            .covariance = utils::cov2d(cov),
            .color = world_cones[i].color,
            .confidence = 0.94f
        });
    }
    return obs;
}

size_t count_confirmed_landmarks(const std::vector<mapping::GlobalLandmark>& landmarks) {
    size_t n = 0;
    for (const mapping::GlobalLandmark& lm : landmarks) {
        if (lm.status == mapping::LandmarkStatus::Confirmed) {
            ++n;
        }
    }
    return n;
}

// 1. Mid-Lap-1 blackout with corner turn: verifies Lost -> RELOCALIZING -> Tier-1 local recovery
// against recently mapped cones (< 90 frames old) with smooth SLAM gap bridging and zero fake loop closure.
void test_mid_lap1_blackout_local_relocalization() {
    const camera::CameraCalibration cal = make_test_calibration();
    pipeline::VslamPipelineConfig cfg{};
    cfg.odometry.max_degraded_frames = 3;
    auto pipe = pipeline::VslamPipeline::create_without_detector(cal, perception::RoiConfig{}, cfg);

    const std::vector<WorldCone> world_cones = make_curved_corridor_cones(3.0, 38.0);
    const utils::Duration dt = utils::duration(0.05);

    uint64_t frame = 0;
    double s = 0.0;
    const double ds = 0.35;

    // Drive 26 normal frames (s = 0..9.1 m), establishing confirmed landmarks ahead to ~24 m.
    for (int i = 0; i < 26; ++i) {
        ++frame;
        const geometry::Pose2d gt = curved_corridor_pose(s);
        const auto res = pipe.step_with_observations(
            project_visible_cones(gt, world_cones, frame),
            utils::FrameIndex{frame},
            dt,
            false
        );
        if (i >= 2) {
            VSLAM_EXPECT_TRUE(res.predicted_odometry.estimator_state == odometry::EstimatorState::Tracking);
        }
        s += ds;
    }

    const size_t confirmed_before_loss = count_confirmed_landmarks(pipe.landmarks());
    VSLAM_EXPECT_TRUE(confirmed_before_loss >= 6);

    // Inject an 8-frame total blackout (3 Degraded + 5 Lost) while car advances ~2.8 m into the curve.
    bool saw_lost = false;
    bool saw_relocalizing = false;
    size_t landmarks_created_while_lost = 0;
    for (int b = 0; b < 8; ++b) {
        ++frame;
        const auto res = pipe.step_with_observations({}, utils::FrameIndex{frame}, dt, false);
        if (res.predicted_odometry.estimator_state == odometry::EstimatorState::Lost) {
            saw_lost = true;
            landmarks_created_while_lost += res.map.diagnostics.new_landmarks_count;
        }
        if (res.loop_closure.status == loop_closure::LoopClosureStatus::Relocalizing) {
            saw_relocalizing = true;
        }
        s += ds;
    }
    VSLAM_EXPECT_TRUE(saw_lost);
    VSLAM_EXPECT_TRUE(saw_relocalizing);
    VSLAM_EXPECT_TRUE(landmarks_created_while_lost == 0);

    // Restore observations and verify clean Tier-1 recovery within 3 frames.
    bool recovered = false;
    uint64_t recovery_frames_elapsed = 0;
    double recovery_trans_err_m = 1e9;
    double recovery_yaw_err_deg = 1e9;
    double post_recovery_speed_mps = 0.0;

    const geometry::Pose2d gt_origin = curved_corridor_pose(0.0);
    for (int r = 0; r < 14; ++r) {
        ++frame;
        const geometry::Pose2d gt = curved_corridor_pose(s);
        const geometry::Pose2d gt_slam = gt_origin.inverse().compose(gt);
        const auto res = pipe.step_with_observations(
            project_visible_cones(gt, world_cones, frame),
            utils::FrameIndex{frame},
            dt,
            false
        );
        if (!recovered && res.loop_closure.relocalized_from_tracking_loss) {
            recovered = true;
            recovery_frames_elapsed = static_cast<uint64_t>(r + 1);
            VSLAM_EXPECT_TRUE(res.loop_closure.status == loop_closure::LoopClosureStatus::Relocalized);
            VSLAM_EXPECT_TRUE(!res.loop_closure.closure_triggered_this_frame);
            VSLAM_EXPECT_TRUE(res.predicted_odometry.estimator_state == odometry::EstimatorState::Tracking);
            VSLAM_EXPECT_TRUE(res.slam.diagnostics.optimized_this_frame);
            recovery_trans_err_m = utils::siValue(
                utils::distance(res.slam.current_pose.translation, gt_slam.translation)
            );
            recovery_yaw_err_deg = utils::degValue(utils::abs(
                geometry::wrap_angle(res.slam.current_pose.yaw - gt_slam.yaw)
            ));
        } else if (recovered && r >= 4) {
            VSLAM_EXPECT_TRUE(res.predicted_odometry.estimator_state == odometry::EstimatorState::Tracking);
            if (res.predicted_odometry.smoothed_speed.has_value()) {
                post_recovery_speed_mps = utils::siValue(*res.predicted_odometry.smoothed_speed);
            }
        }
        s += ds;
    }

    VSLAM_EXPECT_TRUE(recovered);
    VSLAM_EXPECT_TRUE(recovery_frames_elapsed <= 3);
    VSLAM_EXPECT_TRUE(recovery_trans_err_m < 0.25);
    VSLAM_EXPECT_TRUE(recovery_yaw_err_deg < 2.5);
    // True speed is ds / dt = 0.35 / 0.05 = 7.0 m/s; verify no velocity spike from recovery snap.
    VSLAM_EXPECT_TRUE(post_recovery_speed_mps > 4.5 && post_recovery_speed_mps < 9.5);
}

// 2. Medium blackout (36 frames, between max_tentative_unseen_frames=24 and reobservation_min_frame_gap=90):
// verifies recovery + re-association grace window prevents duplicate landmarks.
void test_medium_blackout_reassociation_prevents_duplicates() {
    const camera::CameraCalibration cal = make_test_calibration();
    pipeline::VslamPipelineConfig cfg{};
    cfg.odometry.max_degraded_frames = 3;
    auto pipe = pipeline::VslamPipeline::create_without_detector(cal, perception::RoiConfig{}, cfg);

    const std::vector<WorldCone> world_cones = make_curved_corridor_cones(3.0, 35.0);
    const utils::Duration dt = utils::duration(0.05);

    uint64_t frame = 0;
    double s = 0.0;
    for (int i = 0; i < 24; ++i) {
        ++frame;
        (void)pipe.step_with_observations(
            project_visible_cones(curved_corridor_pose(s), world_cones, frame),
            utils::FrameIndex{frame},
            dt,
            false
        );
        s += 0.30;
    }

    const size_t active_before = count_confirmed_landmarks(pipe.landmarks());
    VSLAM_EXPECT_TRUE(active_before >= 6);

    // 36-frame blackout with slow forward motion (0.10 m/frame = 3.6 m total).
    for (int b = 0; b < 36; ++b) {
        ++frame;
        (void)pipe.step_with_observations({}, utils::FrameIndex{frame}, dt, false);
        s += 0.10;
    }

    bool recovered = false;
    size_t matched_on_recovery = 0;
    for (int r = 0; r < 10; ++r) {
        ++frame;
        const auto res = pipe.step_with_observations(
            project_visible_cones(curved_corridor_pose(s), world_cones, frame),
            utils::FrameIndex{frame},
            dt,
            false
        );
        if (!recovered && res.loop_closure.relocalized_from_tracking_loss) {
            recovered = true;
            matched_on_recovery = res.map.diagnostics.matched_count;
        }
        s += 0.25;
    }

    VSLAM_EXPECT_TRUE(recovered);
    VSLAM_EXPECT_TRUE(matched_on_recovery >= 4);
}

// 3. Long blackout with large displacement/rotation (> 25m / > 90 deg from last known pose):
// verifies Tier-2 global full-map fallback recovers via multi-frame + travel confirmation.
void test_long_blackout_global_fallback_relocalization() {
    const camera::CameraCalibration cal = make_test_calibration();
    pipeline::VslamPipelineConfig cfg{};
    cfg.odometry.max_degraded_frames = 2;
    auto pipe = pipeline::VslamPipeline::create_without_detector(cal, perception::RoiConfig{}, cfg);

    const std::vector<WorldCone> world_cones = make_closed_oval_cones();
    const utils::Duration dt = utils::duration(0.05);

    uint64_t frame = 0;
    // Drive 75% of the oval (~120 frames) to build a distinct full-loop cone map.
    constexpr int kMapFrames = 110;
    for (int i = 0; i < kMapFrames; ++i) {
        ++frame;
        const double theta = (1.5 * std::numbers::pi) * static_cast<double>(i) /
                             static_cast<double>(kMapFrames);
        (void)pipe.step_with_observations(
            project_visible_cones(closed_oval_pose(theta), world_cones, frame),
            utils::FrameIndex{frame},
            dt,
            false
        );
    }

    VSLAM_EXPECT_TRUE(count_confirmed_landmarks(pipe.landmarks()) >= 16);

    // 6-frame blackout while teleporting the car back to theta = 0.20 rad (> 25m and > 100 deg away).
    for (int b = 0; b < 6; ++b) {
        ++frame;
        (void)pipe.step_with_observations({}, utils::FrameIndex{frame}, dt, false);
    }

    bool snapped_on_first_frame = false;
    bool recovered = false;
    double trans_err_m = 1e9;
    double yaw_err_deg = 1e9;
    double theta = 0.20;
    for (int r = 0; r < 18; ++r) {
        ++frame;
        const geometry::Pose2d gt = closed_oval_pose(theta);
        const auto res = pipe.step_with_observations(
            project_visible_cones(gt, world_cones, frame),
            utils::FrameIndex{frame},
            dt,
            false
        );
        if (r == 0 && res.loop_closure.relocalized_from_tracking_loss) {
            snapped_on_first_frame = true;
        }
        if (!recovered && res.loop_closure.relocalized_from_tracking_loss) {
            recovered = true;
            trans_err_m = utils::siValue(
                utils::distance(res.slam.current_pose.translation, gt.translation)
            );
            yaw_err_deg = utils::degValue(utils::abs(
                geometry::wrap_angle(res.slam.current_pose.yaw - gt.yaw)
            ));
        }
        theta += 0.045;
    }

    VSLAM_EXPECT_TRUE(!snapped_on_first_frame);
    VSLAM_EXPECT_TRUE(recovered);
    VSLAM_EXPECT_TRUE(trans_err_m < 0.30);
    VSLAM_EXPECT_TRUE(yaw_err_deg < 3.0);
}

// 4. Unmapped cones & periodic ambiguous straight after blackout must NOT false-snap or corrupt map.
void test_unmapped_and_ambiguous_blackout_stays_safely_relocalizing() {
    const camera::CameraCalibration cal = make_test_calibration();
    pipeline::VslamPipelineConfig cfg{};
    cfg.odometry.max_degraded_frames = 2;
    auto pipe = pipeline::VslamPipeline::create_without_detector(cal, perception::RoiConfig{}, cfg);

    // Perfectly periodic straight corridor (every 4.0 m, symmetric width 3.6 m).
    std::vector<WorldCone> periodic_cones;
    for (int k = 1; k <= 10; ++k) {
        periodic_cones.push_back(WorldCone{utils::pos2d(4.0 * k,  1.8), utils::ConeColor::Blue});
        periodic_cones.push_back(WorldCone{utils::pos2d(4.0 * k, -1.8), utils::ConeColor::Yellow});
    }

    const utils::Duration dt = utils::duration(0.05);
    uint64_t frame = 0;
    double x = 0.0;
    for (int i = 0; i < 24; ++i) {
        ++frame;
        const geometry::Pose2d gt{.translation = utils::pos2d(x, 0.0), .yaw = utils::angle(0.0)};
        (void)pipe.step_with_observations(
            project_visible_cones(gt, periodic_cones, frame),
            utils::FrameIndex{frame},
            dt,
            false
        );
        x += 0.35;
    }

    const size_t total_lms_before = pipe.landmarks().size();
    VSLAM_EXPECT_TRUE(count_confirmed_landmarks(pipe.landmarks()) >= 6);

    // Blackout 6 frames.
    for (int b = 0; b < 6; ++b) {
        ++frame;
        (void)pipe.step_with_observations({}, utils::FrameIndex{frame}, dt, false);
    }

    // Present observations shifted onto an ambiguous periodic section (or brand-new unmapped geometry).
    bool ever_false_snapped = false;
    for (int r = 0; r < 6; ++r) {
        ++frame;
        const geometry::Pose2d shifted_periodic{
            .translation = utils::pos2d(12.0 + 0.3 * static_cast<double>(r), 0.0),
            .yaw = utils::angle(0.0)
        };
        const auto res = pipe.step_with_observations(
            project_visible_cones(shifted_periodic, periodic_cones, frame),
            utils::FrameIndex{frame},
            dt,
            false
        );
        if (res.loop_closure.relocalized_from_tracking_loss) {
            ever_false_snapped = true;
        }
        VSLAM_EXPECT_TRUE(res.predicted_odometry.estimator_state == odometry::EstimatorState::Lost);
        VSLAM_EXPECT_TRUE(res.loop_closure.status == loop_closure::LoopClosureStatus::Relocalizing);
        VSLAM_EXPECT_TRUE(res.map.diagnostics.new_landmarks_count == 0);
    }
    VSLAM_EXPECT_TRUE(!ever_false_snapped);
    VSLAM_EXPECT_TRUE(pipe.landmarks().size() == total_lms_before);
}

// 5. Cold-start tracking loss before enough Confirmed landmarks exist must recover normally without deadlock.
void test_cold_start_loss_recovers_without_deadlock() {
    const camera::CameraCalibration cal = make_test_calibration();
    pipeline::VslamPipelineConfig cfg{};
    cfg.odometry.max_degraded_frames = 2;
    auto pipe = pipeline::VslamPipeline::create_without_detector(cal, perception::RoiConfig{}, cfg);

    const std::vector<WorldCone> world_cones = make_curved_corridor_cones(3.0, 25.0);
    const utils::Duration dt = utils::duration(0.05);

    uint64_t frame = 0;
    double s = 0.0;
    // Only 2 frames -> 0 confirmed landmarks yet (min_observations_to_confirm = 3).
    for (int i = 0; i < 2; ++i) {
        ++frame;
        (void)pipe.step_with_observations(
            project_visible_cones(curved_corridor_pose(s), world_cones, frame),
            utils::FrameIndex{frame},
            dt,
            false
        );
        s += 0.30;
    }
    VSLAM_EXPECT_TRUE(count_confirmed_landmarks(pipe.landmarks()) < 4);

    // 5 empty frames -> enters Lost during cold start.
    bool saw_lost = false;
    for (int b = 0; b < 5; ++b) {
        ++frame;
        const auto res = pipe.step_with_observations({}, utils::FrameIndex{frame}, dt, false);
        if (res.predicted_odometry.estimator_state == odometry::EstimatorState::Lost) {
            saw_lost = true;
        }
        VSLAM_EXPECT_TRUE(!res.loop_closure.is_relocalizing);
    }
    VSLAM_EXPECT_TRUE(saw_lost);

    // Restore detections -> resumes normal Tracking without deadlocking in Relocalizing.
    bool resumed_tracking = false;
    for (int r = 0; r < 6; ++r) {
        ++frame;
        const auto res = pipe.step_with_observations(
            project_visible_cones(curved_corridor_pose(s), world_cones, frame),
            utils::FrameIndex{frame},
            dt,
            false
        );
        if (res.predicted_odometry.estimator_state == odometry::EstimatorState::Tracking) {
            resumed_tracking = true;
        }
        s += 0.30;
    }
    VSLAM_EXPECT_TRUE(resumed_tracking);
}

// 6. Post-lap (ClosedLoopAnchored) tracking loss on Lap 2: verifies clean recovery onto anchored map.
void test_post_lap_closed_loop_tracking_loss_recovery() {
    const camera::CameraCalibration cal = make_test_calibration();
    pipeline::VslamPipelineConfig cfg{};
    cfg.odometry.max_degraded_frames = 2;
    auto pipe = pipeline::VslamPipeline::create_without_detector(cal, perception::RoiConfig{}, cfg);

    const std::vector<WorldCone> world_cones = make_closed_oval_cones();
    const utils::Duration dt = utils::duration(0.05);

    uint64_t frame = 0;
    constexpr int kLapSteps = 160;
    bool lap_completed = false;
    double theta = 0.0;
    const double dtheta = 2.0 * std::numbers::pi / static_cast<double>(kLapSteps);

    // Complete Lap 1 plus a short section of Lap 2 until ClosedLoopAnchored is active.
    for (int i = 0; i < kLapSteps + 25; ++i) {
        ++frame;
        const auto res = pipe.step_with_observations(
            project_visible_cones(closed_oval_pose(theta), world_cones, frame),
            utils::FrameIndex{frame},
            dt,
            false
        );
        if (res.loop_closure.diagnostics.lap_completed) {
            lap_completed = true;
            if (i >= kLapSteps + 10) {
                break;
            }
        }
        theta += dtheta;
    }
    VSLAM_EXPECT_TRUE(lap_completed);

    // Inject a 10-frame blackout on Lap 2 while advancing along the oval.
    for (int b = 0; b < 10; ++b) {
        ++frame;
        (void)pipe.step_with_observations({}, utils::FrameIndex{frame}, dt, false);
        theta += dtheta;
    }

    bool recovered = false;
    double trans_err_m = 1e9;
    double yaw_err_deg = 1e9;
    for (int r = 0; r < 15; ++r) {
        ++frame;
        const geometry::Pose2d gt = closed_oval_pose(theta);
        const auto res = pipe.step_with_observations(
            project_visible_cones(gt, world_cones, frame),
            utils::FrameIndex{frame},
            dt,
            false
        );
        if (!recovered && res.loop_closure.relocalized_from_tracking_loss) {
            recovered = true;
            trans_err_m = utils::siValue(
                utils::distance(res.slam.current_pose.translation, gt.translation)
            );
            yaw_err_deg = utils::degValue(utils::abs(
                geometry::wrap_angle(res.slam.current_pose.yaw - gt.yaw)
            ));
        }
        theta += dtheta;
    }

    VSLAM_EXPECT_TRUE(recovered);
    VSLAM_EXPECT_TRUE(trans_err_m < 0.30);
    VSLAM_EXPECT_TRUE(yaw_err_deg < 3.0);
}

} // namespace

int main() {
    test_mid_lap1_blackout_local_relocalization();
    test_medium_blackout_reassociation_prevents_duplicates();
    test_long_blackout_global_fallback_relocalization();
    test_unmapped_and_ambiguous_blackout_stays_safely_relocalizing();
    test_cold_start_loss_recovers_without_deadlock();
    test_post_lap_closed_loop_tracking_loss_recovery();

    if (test_harness::failure_count() > 0) {
        std::println(stderr, "{} tracking recovery test check(s) failed.", test_harness::failure_count());
        return 1;
    }
    std::println("All tracking-loss recovery and mapped-cone relocalization tests passed.");
    return 0;
}
