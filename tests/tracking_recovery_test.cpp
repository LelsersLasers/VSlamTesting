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

// Parametric non-periodic curved corridor for pre-lap / cold-start tests.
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

struct CompletedLapState {
    uint64_t frame{0};
    double theta{0.0};
    double dtheta{0.0};
};

// Drives the closed oval until Lap 1 completes and ClosedLoopAnchored is active on Lap 2.
CompletedLapState drive_until_lap_completed(
    pipeline::VslamPipeline& pipe,
    const std::vector<WorldCone>& world_cones,
    utils::Duration dt
) {
    constexpr int kLapSteps = 160;
    const double dtheta = 2.0 * std::numbers::pi / static_cast<double>(kLapSteps);
    CompletedLapState st{.frame = 0, .theta = 0.0, .dtheta = dtheta};

    bool lap_completed = false;
    for (int i = 0; i < kLapSteps + 30; ++i) {
        ++st.frame;
        const auto res = pipe.step_with_observations(
            project_visible_cones(closed_oval_pose(st.theta), world_cones, st.frame),
            utils::FrameIndex{st.frame},
            dt,
            false
        );
        if (res.loop_closure.diagnostics.lap_completed) {
            lap_completed = true;
            if (i >= kLapSteps + 12) {
                st.theta += dtheta;
                break;
            }
        }
        st.theta += dtheta;
    }
    VSLAM_EXPECT_TRUE(lap_completed);
    return st;
}

// 1. Post-lap short blackout on Lap 2: verifies Lost -> RELOCALIZING -> zero duplicate cones ->
// Verified GlobalRelocalizer recovery with Fisher SE(2) covariance, smooth SLAM bridging, and
// uncorrupted post-recovery velocity filter.
void test_post_lap_short_blackout_relocalization() {
    const camera::CameraCalibration cal = make_test_calibration();
    pipeline::VslamPipelineConfig cfg{};
    cfg.odometry.max_degraded_frames = 2;
    auto pipe = pipeline::VslamPipeline::create_without_detector(cal, perception::RoiConfig{}, cfg);

    const std::vector<WorldCone> world_cones = make_closed_oval_cones();
    const utils::Duration dt = utils::duration(0.05);
    CompletedLapState st = drive_until_lap_completed(pipe, world_cones, dt);
    const size_t confirmed_before = count_confirmed_landmarks(pipe.landmarks());
    VSLAM_EXPECT_TRUE(confirmed_before >= 40);

    // Inject a 10-frame blackout while the vehicle continues advancing along Lap 2.
    bool saw_lost = false;
    bool saw_relocalizing = false;
    size_t landmarks_created_while_lost = 0;
    for (int b = 0; b < 10; ++b) {
        ++st.frame;
        const auto res = pipe.step_with_observations({}, utils::FrameIndex{st.frame}, dt, false);
        if (res.predicted_odometry.estimator_state == odometry::EstimatorState::Lost) {
            saw_lost = true;
            landmarks_created_while_lost += res.map.diagnostics.new_landmarks_count;
        }
        if (res.loop_closure.status == loop_closure::LoopClosureStatus::Relocalizing &&
            res.loop_closure.is_relocalizing) {
            saw_relocalizing = true;
        }
        st.theta += st.dtheta;
    }
    VSLAM_EXPECT_TRUE(saw_lost);
    VSLAM_EXPECT_TRUE(saw_relocalizing);
    VSLAM_EXPECT_TRUE(landmarks_created_while_lost == 0);

    // Restore observations and verify multi-frame confirmed recovery onto the Lap-1 map.
    bool recovered = false;
    double trans_err_m = 1e9;
    double yaw_err_deg = 1e9;
    double post_recovery_speed_mps = 0.0;
    size_t reloc_count = 0;
    for (int r = 0; r < 24; ++r) {
        ++st.frame;
        const geometry::Pose2d gt = closed_oval_pose(st.theta);
        const auto res = pipe.step_with_observations(
            project_visible_cones(gt, world_cones, st.frame),
            utils::FrameIndex{st.frame},
            dt,
            false
        );
        if (!recovered && res.loop_closure.relocalized_from_tracking_loss) {
            recovered = true;
            reloc_count = res.loop_closure.diagnostics.total_relocalizations_verified;
            VSLAM_EXPECT_TRUE(res.loop_closure.status == loop_closure::LoopClosureStatus::Verified);
            VSLAM_EXPECT_TRUE(!res.loop_closure.is_relocalizing);
            VSLAM_EXPECT_TRUE(res.predicted_odometry.estimator_state == odometry::EstimatorState::Tracking);
            VSLAM_EXPECT_TRUE(res.predicted_odometry.pose_observable);
            VSLAM_EXPECT_TRUE(res.predicted_odometry.current_pose_covariance.matrix.allFinite());
            VSLAM_EXPECT_TRUE(res.predicted_odometry.current_pose_covariance.matrix(0, 0) > 0.0);
            trans_err_m = utils::siValue(
                utils::distance(res.slam.current_pose.translation, gt.translation)
            );
            yaw_err_deg = utils::degValue(utils::abs(
                geometry::wrap_angle(res.slam.current_pose.yaw - gt.yaw)
            ));
        } else if (recovered && res.predicted_odometry.smoothed_speed.has_value()) {
            post_recovery_speed_mps = utils::siValue(*res.predicted_odometry.smoothed_speed);
        }
        st.theta += st.dtheta;
    }

    VSLAM_EXPECT_TRUE(recovered);
    VSLAM_EXPECT_TRUE(reloc_count == 1);
    VSLAM_EXPECT_TRUE(trans_err_m < 0.25);
    VSLAM_EXPECT_TRUE(yaw_err_deg < 2.5);
    // Oval speed at theta ~ 0.5 rad is ~12-14 m/s; verify recovery jump did not corrupt speed.
    VSLAM_EXPECT_TRUE(post_recovery_speed_mps > 6.0 && post_recovery_speed_mps < 20.0);
    // Zero duplicate landmarks created during or after recovery.
    VSLAM_EXPECT_TRUE(count_confirmed_landmarks(pipe.landmarks()) == confirmed_before);
}

// 2. Post-lap blackout with large displacement/rotation (> 25 m / > 100 deg teleport across map):
// verifies pose-prior-free GlobalRelocalizer requires multi-frame + travel confirmation (no
// single-frame snap) and recovers accurately using local VO step deltas.
void test_post_lap_large_displacement_global_relocalization() {
    const camera::CameraCalibration cal = make_test_calibration();
    pipeline::VslamPipelineConfig cfg{};
    cfg.odometry.max_degraded_frames = 2;
    auto pipe = pipeline::VslamPipeline::create_without_detector(cal, perception::RoiConfig{}, cfg);

    const std::vector<WorldCone> world_cones = make_closed_oval_cones();
    const utils::Duration dt = utils::duration(0.05);
    CompletedLapState st = drive_until_lap_completed(pipe, world_cones, dt);

    // 6-frame blackout while teleporting across the oval to the opposite side (theta += pi).
    for (int b = 0; b < 6; ++b) {
        ++st.frame;
        (void)pipe.step_with_observations({}, utils::FrameIndex{st.frame}, dt, false);
    }

    double teleport_theta = st.theta + std::numbers::pi;
    bool snapped_on_first_frame = false;
    bool recovered = false;
    double trans_err_m = 1e9;
    double yaw_err_deg = 1e9;
    for (int r = 0; r < 24; ++r) {
        ++st.frame;
        const geometry::Pose2d gt = closed_oval_pose(teleport_theta);
        const auto res = pipe.step_with_observations(
            project_visible_cones(gt, world_cones, st.frame),
            utils::FrameIndex{st.frame},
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
        teleport_theta += st.dtheta;
    }

    VSLAM_EXPECT_TRUE(!snapped_on_first_frame);
    VSLAM_EXPECT_TRUE(recovered);
    VSLAM_EXPECT_TRUE(trans_err_m < 0.30);
    VSLAM_EXPECT_TRUE(yaw_err_deg < 3.0);
}

// 3. Post-lap blackout followed by unmapped / ambiguous periodic cones must stay safely in
// Lost / RELOCALIZING without false-snapping or corrupting the map with duplicate landmarks.
void test_post_lap_unmapped_and_ambiguous_stays_safely_relocalizing() {
    const camera::CameraCalibration cal = make_test_calibration();
    pipeline::VslamPipelineConfig cfg{};
    cfg.odometry.max_degraded_frames = 2;
    auto pipe = pipeline::VslamPipeline::create_without_detector(cal, perception::RoiConfig{}, cfg);

    const std::vector<WorldCone> world_cones = make_closed_oval_cones();
    const utils::Duration dt = utils::duration(0.05);
    CompletedLapState st = drive_until_lap_completed(pipe, world_cones, dt);
    const size_t total_lms_before = pipe.landmarks().size();

    // Blackout 6 frames to enter post-lap RELOCALIZING.
    for (int b = 0; b < 6; ++b) {
        ++st.frame;
        (void)pipe.step_with_observations({}, utils::FrameIndex{st.frame}, dt, false);
    }

    // Build an unrelated, perfectly periodic straight corridor far from the mapped oval.
    std::vector<WorldCone> periodic_cones;
    for (int k = 1; k <= 12; ++k) {
        periodic_cones.push_back(WorldCone{utils::pos2d(4.0 * k, 1.8), utils::ConeColor::Blue});
        periodic_cones.push_back(WorldCone{utils::pos2d(4.0 * k, -1.8), utils::ConeColor::Yellow});
    }

    bool ever_false_snapped = false;
    for (int r = 0; r < 10; ++r) {
        ++st.frame;
        const geometry::Pose2d shifted_pose{
            .translation = utils::pos2d(4.0 + 0.35 * static_cast<double>(r), 0.0),
            .yaw = utils::angle(0.0)
        };
        const auto res = pipe.step_with_observations(
            project_visible_cones(shifted_pose, periodic_cones, st.frame),
            utils::FrameIndex{st.frame},
            dt,
            false
        );
        if (res.loop_closure.relocalized_from_tracking_loss) {
            ever_false_snapped = true;
        }
        VSLAM_EXPECT_TRUE(res.predicted_odometry.estimator_state == odometry::EstimatorState::Lost);
        VSLAM_EXPECT_TRUE(res.loop_closure.status == loop_closure::LoopClosureStatus::Relocalizing);
        VSLAM_EXPECT_TRUE(res.loop_closure.is_relocalizing);
        VSLAM_EXPECT_TRUE(res.map.diagnostics.new_landmarks_count == 0);
    }
    VSLAM_EXPECT_TRUE(!ever_false_snapped);
    VSLAM_EXPECT_TRUE(pipe.landmarks().size() == total_lms_before);
}

// 4. Pre-lap (Lap 1) blackout before a full lap map exists must NOT block in RELOCALIZING
// and must resume normal open-loop Tracking with finite SLAM state.
void test_pre_lap_tracking_loss_resumes_cleanly_without_blocking() {
    const camera::CameraCalibration cal = make_test_calibration();
    pipeline::VslamPipelineConfig cfg{};
    cfg.odometry.max_degraded_frames = 2;
    auto pipe = pipeline::VslamPipeline::create_without_detector(cal, perception::RoiConfig{}, cfg);

    const std::vector<WorldCone> world_cones = make_curved_corridor_cones(3.0, 38.0);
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
        s += 0.35;
    }
    VSLAM_EXPECT_TRUE(count_confirmed_landmarks(pipe.landmarks()) >= 6);

    bool saw_lost = false;
    for (int b = 0; b < 6; ++b) {
        ++frame;
        const auto res = pipe.step_with_observations({}, utils::FrameIndex{frame}, dt, false);
        if (res.predicted_odometry.estimator_state == odometry::EstimatorState::Lost) {
            saw_lost = true;
        }
        VSLAM_EXPECT_TRUE(!res.loop_closure.is_relocalizing);
        s += 0.35;
    }
    VSLAM_EXPECT_TRUE(saw_lost);

    bool resumed_tracking = false;
    for (int r = 0; r < 10; ++r) {
        ++frame;
        const auto res = pipe.step_with_observations(
            project_visible_cones(curved_corridor_pose(s), world_cones, frame),
            utils::FrameIndex{frame},
            dt,
            false
        );
        VSLAM_EXPECT_TRUE(!res.loop_closure.is_relocalizing);
        if (res.predicted_odometry.estimator_state == odometry::EstimatorState::Tracking) {
            resumed_tracking = true;
        }
        VSLAM_EXPECT_TRUE(std::isfinite(utils::siValue(res.slam.current_pose.translation).x()));
        VSLAM_EXPECT_TRUE(std::isfinite(utils::siValue(res.slam.current_pose.translation).y()));
        s += 0.35;
    }
    VSLAM_EXPECT_TRUE(resumed_tracking);
}

// 5. Cold-start tracking loss before enough Confirmed landmarks exist must recover without deadlock.
void test_cold_start_loss_recovers_without_deadlock() {
    const camera::CameraCalibration cal = make_test_calibration();
    pipeline::VslamPipelineConfig cfg{};
    cfg.odometry.max_degraded_frames = 2;
    auto pipe = pipeline::VslamPipeline::create_without_detector(cal, perception::RoiConfig{}, cfg);

    const std::vector<WorldCone> world_cones = make_curved_corridor_cones(3.0, 25.0);
    const utils::Duration dt = utils::duration(0.05);

    uint64_t frame = 0;
    double s = 0.0;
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

} // namespace

int main() {
    test_post_lap_short_blackout_relocalization();
    test_post_lap_large_displacement_global_relocalization();
    test_post_lap_unmapped_and_ambiguous_stays_safely_relocalizing();
    test_pre_lap_tracking_loss_resumes_cleanly_without_blocking();
    test_cold_start_loss_recovers_without_deadlock();

    if (test_harness::failure_count() > 0) {
        std::println(stderr, "{} tracking recovery test check(s) failed.", test_harness::failure_count());
        return 1;
    }
    std::println("All tracking-loss recovery and mapped-cone relocalization tests passed.");
    return 0;
}
