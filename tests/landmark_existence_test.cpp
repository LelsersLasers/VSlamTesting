#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <numbers>
#include <print>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <opencv2/core.hpp>

#include "estimator/slam_backend.hpp"
#include "geometry/frames.hpp"
#include "loop_closure/loop_closer.hpp"
#include "mapping/global_cone_map.hpp"
#include "mapping/landmark_existence.hpp"
#include "camera/camera_calibration.hpp"
#include "camera/ground_projector.hpp"
#include "config/camera_config_io.hpp"
#include "odometry/monocular_odometry.hpp"
#include "perception/cone_detector.hpp"
#include "perception/roi_mask.hpp"
#include "slam/variable_ids.hpp"
#include "tracking/cone_tracker.hpp"
#include "utils/ids.hpp"
#include "utils/quantities.hpp"

namespace {

int32_t g_failures = 0;

void check(bool condition, const char* expr, int32_t line) {
    if (!condition) {
        std::println(stderr, "[FAIL] Line {}: {}", line, expr);
        ++g_failures;
    }
}

#define EXPECT_TRUE(cond) check((cond), #cond, __LINE__)

camera::CameraCalibration make_test_calibration() {
    const std::string yaml_path =
        std::filesystem::exists("input/bcn_trackdrive/camera_config.yaml")
            ? "input/bcn_trackdrive/camera_config.yaml"
            : "../input/bcn_trackdrive/camera_config.yaml";
    if (std::filesystem::exists(yaml_path)) {
        return config::load_camera_calibration(yaml_path);
    }
    return camera::CameraCalibration{
        .fx_px = 960.0,
        .fy_px = 960.0,
        .cx_px = 960.0,
        .cy_px = 540.0,
        .hfov = utils::degAngle(90.0),
        .position = utils::pos3d(0.45, -0.04, 1.27),
        .roll = utils::degAngle(0.0),
        .pitch = utils::degAngle(17.13),
        .yaw = utils::degAngle(-3.65),
        .metric_scale_verified = true
    };
}

tracking::ConeTrack make_track(
    uint64_t track_id,
    uint64_t frame_index,
    const utils::Position2d& local_pos,
    perception::ConeColor color,
    double var_m2 = 0.015,
    uint32_t hits = 4
) {
    const Eigen::Matrix2d cov2 = var_m2 * Eigen::Matrix2d::Identity();
    camera::LocalConeObservation obs{
        .detection_id = utils::DetectionId{frame_index * 100 + track_id},
        .position = local_pos,
        .covariance = utils::cov2d(cov2),
        .color = color,
        .confidence = 0.94f,
        .bbox = camera::ImageRect{480, 420, 32, 56},
        .base_uv = camera::PixelPoint{496.0f, 476.0f},
        .sigma_u_px = 2.0,
        .sigma_v_px = 2.5
    };
    Eigen::Matrix4d state_cov = Eigen::Matrix4d::Identity();
    state_cov.topLeftCorner<2, 2>() = cov2;
    return tracking::ConeTrack{
        .id = utils::TrackId{track_id},
        .state = tracking::TrackState::Confirmed,
        .last_status = tracking::AssociationStatus::Matched,
        .position = local_pos,
        .velocity = utils::vel2d(-5.0, 0.0),
        .state_covariance = state_cov,
        .predicted_position = local_pos,
        .prev_matched_position = local_pos,
        .latest_observation = obs,
        .prev_matched_observation = obs,
        .color = color,
        .color_evidence = {1.0, 0.0, 0.0, 0.0},
        .matched_detection_id = obs.detection_id,
        .total_hits = hits,
        .consecutive_hits = hits,
        .missed_frames = 0
    };
}

odometry::OdometryResult make_odom(
    uint64_t frame_index,
    const geometry::Pose2d& world_from_vehicle,
    odometry::EstimatorState state = odometry::EstimatorState::Tracking
) {
    const Eigen::Matrix3d step_cov = 1.0e-4 * Eigen::Matrix3d::Identity();
    odometry::RegistrationResult reg{};
    reg.status = (frame_index == 1)
        ? odometry::RegistrationStatus::InsufficientCorrespondences
        : odometry::RegistrationStatus::Success;
    reg.covariance = geometry::LocalPoseCovariance3d{step_cov};
    reg.inlier_count = 4;

    odometry::TrajectoryNode node{
        .pose_id = utils::PoseId{frame_index},
        .frame_index = utils::FrameIndex{frame_index},
        .timestamp = utils::duration(static_cast<double>(frame_index) / 24.0),
        .world_from_vehicle = world_from_vehicle,
        .pose_covariance = geometry::WorldPoseCovariance3d{step_cov},
        .relative_motion = geometry::Pose2d::identity(),
        .relative_covariance = geometry::LocalPoseCovariance3d{step_cov},
        .pose_observable = (frame_index > 1 && state == odometry::EstimatorState::Tracking),
        .inlier_count = 4
    };
    return odometry::OdometryResult{
        .frame_index = utils::FrameIndex{frame_index},
        .timestamp = node.timestamp,
        .estimator_state = state,
        .scale_observability = odometry::ScaleObservability::Approximate,
        .pose_observable = node.pose_observable,
        .current_pose = world_from_vehicle,
        .current_pose_covariance = geometry::WorldPoseCovariance3d{step_cov},
        .latest_registration = reg,
        .smoothed_speed = utils::speed(5.0),
        .smoothed_yaw_rate = utils::angularSpeed(0.0),
        .latest_node = node
    };
}

// 1. Verifies Bayesian log-odds saturation bounds, far-only cap until close corroboration,
//    monotonic probability mapping, and recovery upon re-detection.
void test_bayesian_log_odds_clamping_and_probability_invariants() {
    const mapping::GlobalMapConfig cfg{};
    mapping::GlobalLandmark lm{};
    lm.id = utils::LandmarkId{1};
    lm.status = mapping::LandmarkStatus::Tentative;
    lm.existence_log_odds =
        mapping::initial_landmark_existence_log_odds(utils::length(12.0), cfg);
    lm.min_observed_range = utils::length(12.0);
    lm.observation_count = 1;

    const double p1 = lm.existence_probability();
    EXPECT_TRUE(p1 > 0.0 && p1 < 1.0);

    // 30 far-only observations (> 9.5m) must saturate strictly at far_only_max_log_odds (< max_log_odds).
    for (int i = 0; i < 30; ++i) {
        ++lm.observation_count;
        mapping::record_landmark_existence_hit(lm, utils::length(11.5), false, cfg);
    }
    EXPECT_TRUE(std::abs(lm.existence_log_odds - cfg.existence.far_only_max_log_odds) < 1.0e-12);
    EXPECT_TRUE(lm.existence_log_odds < cfg.existence.max_log_odds);
    EXPECT_TRUE(lm.current_pass_close_observations == 0);
    EXPECT_TRUE(lm.existence_probability() > p1);

    // Once corroborated at close range (<= 9.5m), log-odds unlocks and saturates strictly at max_log_odds.
    for (int i = 0; i < 30; ++i) {
        ++lm.observation_count;
        mapping::record_landmark_existence_hit(lm, utils::length(6.0), false, cfg);
    }
    EXPECT_TRUE(std::abs(lm.existence_log_odds - cfg.existence.max_log_odds) < 1.0e-12);
    EXPECT_TRUE(lm.current_pass_close_observations == 30);
    EXPECT_TRUE(lm.existence_probability() > 0.99 && lm.existence_probability() < 1.0);

    // Simulate partial decay followed by re-detection recovery.
    lm.existence_log_odds = 0.5;
    lm.consecutive_misses = 4;
    mapping::record_landmark_existence_hit(lm, utils::length(5.5), false, cfg);
    EXPECT_TRUE(lm.consecutive_misses == 0);
    EXPECT_TRUE(std::abs(lm.existence_log_odds - (0.5 + cfg.existence.hit_log_odds)) < 1.0e-12);
}

// 2. Verifies that a heavily observed (15-hit saturated) Lap-1 Confirmed stray cone is pruned
//    to Rejected when absent on a localized Lap-2 revisit, while real gate cones stay Confirmed.
void test_cross_lap_stray_confirmed_cone_pruning_under_verified_localization() {
    const camera::CameraCalibration cal = make_test_calibration();
    mapping::GlobalConeMap gmap(cal);
    loop_closure::LoopCloser lc;

    const std::vector<std::pair<utils::Position2d, perception::ConeColor>> real_gate = {
        {utils::pos2d(5.2,  1.8), perception::ConeColor::Blue},
        {utils::pos2d(5.4, -1.8), perception::ConeColor::Yellow},
        {utils::pos2d(8.4,  1.9), perception::ConeColor::Blue},
        {utils::pos2d(8.6, -1.7), perception::ConeColor::Yellow}
    };
    const utils::Position2d stray_cone = utils::pos2d(6.4, -1.5);

    // Lap 1 (frames 1..15): Observe all 4 real gate cones AND the stray cone 15 times so every
    // landmark saturates at max_log_odds and certifies Pass 1.
    for (uint64_t f = 1; f <= 15; ++f) {
        std::vector<tracking::ConeTrack> tracks;
        for (size_t i = 0; i < real_gate.size(); ++i) {
            tracks.push_back(make_track(i + 1, f, real_gate[i].first, real_gate[i].second));
        }
        tracks.push_back(make_track(5, f, stray_cone, perception::ConeColor::Yellow));
        (void)loop_closure::step_map_with_loop_closure(
            gmap,
            lc,
            tracks,
            make_odom(f, geometry::Pose2d::identity())
        );
    }
    EXPECT_TRUE(gmap.landmarks().size() == 5);
    for (const mapping::GlobalLandmark& lm : gmap.landmarks()) {
        EXPECT_TRUE(lm.status == mapping::LandmarkStatus::Confirmed);
        EXPECT_TRUE(std::abs(lm.existence_log_odds - 6.0) < 1.0e-9);
    }

    // Lap 2 (frames 120..134, > 15 + 90): Vehicle returns with +2.2m translational drift and +3 deg yaw drift.
    // LoopCloser verifies the 4 real gate cones (aligning pose back to identity), while the stray 5th cone
    // is never seen again across 15 close-range localized frames.
    const geometry::Pose2d drifted_odom_pose{
        .translation = utils::pos2d(2.2, -1.1),
        .yaw = utils::degAngle(3.0)
    };
    size_t total_pruned_confirmed = 0;
    for (uint64_t f = 120; f <= 134; ++f) {
        std::vector<tracking::ConeTrack> lap2_tracks;
        for (size_t i = 0; i < real_gate.size(); ++i) {
            lap2_tracks.push_back(
                make_track(20 + i, f, real_gate[i].first, real_gate[i].second)
            );
        }
        const loop_closure::MapLoopClosureStepResult res =
            loop_closure::step_map_with_loop_closure(
                gmap,
                lc,
                lap2_tracks,
                make_odom(f, drifted_odom_pose)
            );
        EXPECT_TRUE(res.loop_closure.is_verified());
        total_pruned_confirmed += res.map.diagnostics.pruned_confirmed_count;
    }

    EXPECT_TRUE(total_pruned_confirmed == 1);
    for (size_t i = 0; i < 4; ++i) {
        EXPECT_TRUE(gmap.landmarks()[i].status == mapping::LandmarkStatus::Confirmed);
    }
    EXPECT_TRUE(gmap.landmarks()[4].status == mapping::LandmarkStatus::Rejected);
    EXPECT_TRUE(gmap.landmarks()[4].observation_history.empty());
}

// 3. Verifies open-loop drift immunity (no cross-lap pruning without verified loop closure)
//    and camera blackout / coasting immunity (no Confirmed pruning on empty or Degraded frames).
void test_open_loop_drift_and_camera_blackout_immunity() {
    const camera::CameraCalibration cal = make_test_calibration();

    // Part A: Open-loop Pass 2 without verified loop closure must NEVER erode Lap-1 Confirmed cones.
    {
        mapping::GlobalConeMap gmap(cal);
        loop_closure::LoopCloser lc;
        const std::vector<std::pair<utils::Position2d, perception::ConeColor>> cones = {
            {utils::pos2d(5.5,  1.8), perception::ConeColor::Blue},
            {utils::pos2d(5.7, -1.8), perception::ConeColor::Yellow},
            {utils::pos2d(8.2,  1.9), perception::ConeColor::Blue},
            {utils::pos2d(8.4, -1.7), perception::ConeColor::Yellow}
        };
        for (uint64_t f = 1; f <= 6; ++f) {
            std::vector<tracking::ConeTrack> tracks;
            for (size_t i = 0; i < cones.size(); ++i) {
                tracks.push_back(make_track(i + 1, f, cones[i].first, cones[i].second));
            }
            (void)loop_closure::step_map_with_loop_closure(
                gmap,
                lc,
                tracks,
                make_odom(f, geometry::Pose2d::identity())
            );
        }
        const double initial_log_odds = gmap.landmarks()[1].existence_log_odds;

        // Frames 120..145: Only 1 cone is visible (insufficient for 4-cone constellation verification),
        // so LoopClosureStatus remains unverified. None of the 3 unseen Lap-1 cones may decay!
        for (uint64_t f = 120; f <= 145; ++f) {
            const loop_closure::MapLoopClosureStepResult res =
                loop_closure::step_map_with_loop_closure(
                    gmap,
                    lc,
                    {make_track(50, f, cones[0].first, cones[0].second)},
                    make_odom(f, geometry::Pose2d::identity())
                );
            EXPECT_TRUE(!res.loop_closure.is_verified());
            EXPECT_TRUE(res.map.diagnostics.pruned_confirmed_count == 0);
        }
        for (size_t i = 0; i < cones.size(); ++i) {
            EXPECT_TRUE(gmap.landmarks()[i].status == mapping::LandmarkStatus::Confirmed);
            EXPECT_TRUE(std::abs(gmap.landmarks()[i].existence_log_odds - initial_log_odds) < 1.0e-12);
        }
    }

    // Part B: Same-pass 3-obs Confirmed landmark (below min_observations_to_certify_pass = 5)
    // must NOT erode during a total camera blackout (tracks = {}) or coasting (EstimatorState::Degraded).
    {
        mapping::GlobalConeMap gmap(cal);
        for (uint64_t f = 1; f <= 3; ++f) {
            (void)gmap.update(
                {make_track(1, f, utils::pos2d(6.0, 1.5), perception::ConeColor::Blue)},
                make_odom(f, geometry::Pose2d::identity())
            );
        }
        EXPECT_TRUE(gmap.landmarks()[0].status == mapping::LandmarkStatus::Confirmed);
        const double confirmed_log_odds = gmap.landmarks()[0].existence_log_odds;

        // 20 frames of total camera blackout (0 detections).
        for (uint64_t f = 4; f <= 23; ++f) {
            (void)gmap.update({}, make_odom(f, geometry::Pose2d::identity()));
        }
        EXPECT_TRUE(gmap.landmarks()[0].status == mapping::LandmarkStatus::Confirmed);
        EXPECT_TRUE(std::abs(gmap.landmarks()[0].existence_log_odds - confirmed_log_odds) < 1.0e-12);

        // 20 frames of Degraded (coasting) odometry even with another cone detected.
        for (uint64_t f = 24; f <= 43; ++f) {
            (void)gmap.update(
                {make_track(2, f, utils::pos2d(7.0, -1.6), perception::ConeColor::Yellow)},
                make_odom(f, geometry::Pose2d::identity(), odometry::EstimatorState::Degraded)
            );
        }
        EXPECT_TRUE(gmap.landmarks()[0].status == mapping::LandmarkStatus::Confirmed);
        EXPECT_TRUE(std::abs(gmap.landmarks()[0].existence_log_odds - confirmed_log_odds) < 1.0e-12);
    }
}

// 4. Verifies that adjacent opposite-heading lane landmarks are immune to cross-lap pruning
//    when visible across an infield divider while locked onto the current lane.
void test_adjacent_opposite_lane_heading_immunity_on_cross_lap() {
    const camera::CameraCalibration cal = make_test_calibration();
    mapping::GlobalConeMap gmap(cal);
    loop_closure::LoopCloser lc;

    const std::vector<std::pair<utils::Position2d, perception::ConeColor>> lane_a = {
        {utils::pos2d(5.2,  1.8), perception::ConeColor::Blue},
        {utils::pos2d(5.4, -1.8), perception::ConeColor::Yellow},
        {utils::pos2d(8.4,  1.9), perception::ConeColor::Blue},
        {utils::pos2d(8.6, -1.7), perception::ConeColor::Yellow}
    };

    // Frames 1..6: Map Lane A driving East (yaw = 0 deg) at (0, 0).
    for (uint64_t f = 1; f <= 6; ++f) {
        std::vector<tracking::ConeTrack> tracks;
        for (size_t i = 0; i < lane_a.size(); ++i) {
            tracks.push_back(make_track(i + 1, f, lane_a[i].first, lane_a[i].second));
        }
        (void)loop_closure::step_map_with_loop_closure(
            gmap,
            lc,
            tracks,
            make_odom(f, geometry::Pose2d::identity())
        );
    }

    // Frames 30..35: Map an adjacent opposite-direction Lane-B cone at world (6.5, -2.2) while driving
    // West (yaw = 180 deg) from world pose (12.5, -3.5) so it sits right near Lane A's close camera view!
    const utils::Position2d lane_b_world = utils::pos2d(6.5, -2.2);
    const geometry::Pose2d west_pose{
        .translation = utils::pos2d(12.5, -3.5),
        .yaw = utils::degAngle(180.0)
    };
    for (uint64_t f = 30; f <= 35; ++f) {
        (void)loop_closure::step_map_with_loop_closure(
            gmap,
            lc,
            {make_track(
                10,
                f,
                west_pose.inverse_transform_point(lane_b_world),
                perception::ConeColor::Blue
            )},
            make_odom(f, west_pose)
        );
    }
    EXPECT_TRUE(gmap.landmarks().size() == 5);
    EXPECT_TRUE(gmap.landmarks()[4].status == mapping::LandmarkStatus::Confirmed);
    const double lane_b_log_odds = gmap.landmarks()[4].existence_log_odds;

    // Frames 140..160: Revisit Lane A driving East (yaw = 0 deg) under verified closed-loop lock.
    // Even though Lane B's cone at (6.5, -2.2) lies at 6.86m inside the unmasked close camera FOV,
    // its Pass-1 vehicle heading differs by 180 deg (> 22 deg), so it must lose ZERO existence log-odds!
    for (uint64_t f = 140; f <= 160; ++f) {
        std::vector<tracking::ConeTrack> tracks;
        for (size_t i = 0; i < lane_a.size(); ++i) {
            tracks.push_back(make_track(30 + i, f, lane_a[i].first, lane_a[i].second));
        }
        const loop_closure::MapLoopClosureStepResult res =
            loop_closure::step_map_with_loop_closure(
                gmap,
                lc,
                tracks,
                make_odom(f, geometry::Pose2d::identity())
            );
        EXPECT_TRUE(res.loop_closure.is_verified());
        EXPECT_TRUE(res.map.diagnostics.pruned_confirmed_count == 0);
    }
    EXPECT_TRUE(gmap.landmarks()[4].status == mapping::LandmarkStatus::Confirmed);
    EXPECT_TRUE(std::abs(gmap.landmarks()[4].existence_log_odds - lane_b_log_odds) < 1.0e-12);
}

// 5. Verifies 3D projective cone-on-cone occlusion shielding vs. 3D vertical perspective separation:
//    - A Confirmed cone at (6.0, 0.0) directly behind a detected cone at (5.0, 0.0) overlaps in 3D
//      pixel space and is protected from negative decay.
//    - A Confirmed cone at (7.8, 0.0) behind a much closer low cone at (2.4, 0.0) projects well ABOVE
//      the closer cone's apex in the elevated camera image, so it IS unoccluded and pruned when absent.
void test_3d_cone_occlusion_and_perspective_vertical_separation_invariants() {
    const camera::CameraCalibration cal = make_test_calibration();

    const std::vector<std::pair<utils::Position2d, perception::ConeColor>> gate = {
        {utils::pos2d(5.2,  2.0), perception::ConeColor::Blue},
        {utils::pos2d(5.4, -2.0), perception::ConeColor::Yellow},
        {utils::pos2d(8.2,  2.1), perception::ConeColor::Blue},
        {utils::pos2d(8.4, -2.1), perception::ConeColor::Yellow}
    };
    const utils::Position2d occluder_near = utils::pos2d(5.0, 0.0);
    const utils::Position2d occluded_behind = utils::pos2d(6.0, 0.0);
    const utils::Position2d very_close_low = utils::pos2d(2.4, 0.5);
    const utils::Position2d unoccluded_high_behind = utils::pos2d(7.8, 1.85);

    // Note: camera is at (0.45, -0.04, 1.27), so ray from camera through (2.4, 0.5) has
    // delta = (1.95, 0.54) -> scaled by 3.769 gives (7.80, 1.995) along the exact same horizontal bearing!
    const Eigen::Vector2d cam_xy(0.45, -0.04);
    const Eigen::Vector2d dir = (Eigen::Vector2d(2.4, 0.5) - cam_xy).normalized();
    const utils::Position2d same_bearing_far = utils::pos2d(cam_xy + 7.2 * dir);

    mapping::GlobalConeMap gmap(cal);
    loop_closure::LoopCloser lc;
    for (uint64_t f = 1; f <= 8; ++f) {
        std::vector<tracking::ConeTrack> tracks;
        for (size_t i = 0; i < gate.size(); ++i) {
            tracks.push_back(make_track(i + 1, f, gate[i].first, gate[i].second));
        }
        tracks.push_back(make_track(5, f, occluder_near, perception::ConeColor::Orange));
        tracks.push_back(make_track(6, f, occluded_behind, perception::ConeColor::Orange));
        tracks.push_back(make_track(7, f, very_close_low, perception::ConeColor::Blue));
        tracks.push_back(make_track(8, f, same_bearing_far, perception::ConeColor::Yellow));
        (void)loop_closure::step_map_with_loop_closure(
            gmap,
            lc,
            tracks,
            make_odom(f, geometry::Pose2d::identity())
        );
    }
    EXPECT_TRUE(gmap.landmarks().size() == 8);
    const double initial_occluded_log_odds = gmap.landmarks()[5].existence_log_odds;

    // Lap 2 (frames 120..136): Gate cones + occluder_near + very_close_low are detected;
    // occluded_behind (index 5) and same_bearing_far (index 7) are absent.
    for (uint64_t f = 120; f <= 136; ++f) {
        std::vector<tracking::ConeTrack> tracks;
        for (size_t i = 0; i < gate.size(); ++i) {
            tracks.push_back(make_track(20 + i, f, gate[i].first, gate[i].second));
        }
        tracks.push_back(make_track(25, f, occluder_near, perception::ConeColor::Orange));
        tracks.push_back(make_track(27, f, very_close_low, perception::ConeColor::Blue));
        const loop_closure::MapLoopClosureStepResult res =
            loop_closure::step_map_with_loop_closure(
                gmap,
                lc,
                tracks,
                make_odom(f, geometry::Pose2d::identity())
            );
        EXPECT_TRUE(res.loop_closure.is_verified());
    }

    // Landmark 5 (6.0m behind 5.0m cone) is genuinely occluded in 3D pixel space -> 0 decay!
    EXPECT_TRUE(gmap.landmarks()[5].status == mapping::LandmarkStatus::Confirmed);
    EXPECT_TRUE(
        std::abs(gmap.landmarks()[5].existence_log_odds - initial_occluded_log_odds) < 1.0e-12
    );
    // Landmark 7 (7.65m behind 2.4m cone along identical 2D bearing) stands clearly above the 2.4m
    // cone's apex in the elevated 3D camera view -> unoccluded -> pruned to Rejected!
    EXPECT_TRUE(gmap.landmarks()[7].status == mapping::LandmarkStatus::Rejected);
    (void)unoccluded_high_behind;
}

// 6. Verifies that Confirmed landmarks projecting onto the RoiMask ego-vehicle polygon are immune
//    to negative existence decay while unmasked absent landmarks at the same range are pruned.
void test_roi_mask_ego_polygon_and_horizon_immunity() {
    const camera::CameraCalibration cal = make_test_calibration();
    const camera::GroundProjector mapper(cal);

    const utils::Position2d masked_cone_pos = utils::pos2d(5.8, -1.2);
    const utils::Position2d unmasked_cone_pos = utils::pos2d(5.8, 1.2);
    const auto masked_px =
        mapper.project_ground_to_pixel(masked_cone_pos, perception::ConeColor::Yellow);
    const auto unmasked_px =
        mapper.project_ground_to_pixel(unmasked_cone_pos, perception::ConeColor::Blue);
    EXPECT_TRUE(masked_px.has_value() && unmasked_px.has_value());

    // Build an RoiMask covering a localized roll-hoop/wing patch around masked_cone_pos's pixel.
    const auto cx = static_cast<int32_t>(std::lround(masked_px->x));
    const auto cy = static_cast<int32_t>(std::lround(masked_px->y));
    perception::RoiConfig roi_cfg{
        .width = 1920,
        .height = 1080,
        .horizon_y = 200,
        .ego_polygon = {
            cv::Point(cx - 60, cy - 60),
            cv::Point(cx + 60, cy - 60),
            cv::Point(cx + 60, cy + 60),
            cv::Point(cx - 60, cy + 60)
        }
    };
    const perception::RoiMask roi_mask(roi_cfg);
    EXPECT_TRUE(!roi_mask.is_pixel_unmasked(masked_px->x, masked_px->y, 6));
    EXPECT_TRUE(roi_mask.is_pixel_unmasked(unmasked_px->x, unmasked_px->y, 6));

    // Note: keep both test cones outside chassis_footprint_half_width (|y| = 1.45m > 1.25m) so camera
    // ROI visibility alone determines negative observability.
    const utils::Position2d masked_lateral_cone = utils::pos2d(5.8, -1.45);
    const utils::Position2d unmasked_lateral_cone = utils::pos2d(5.8, 1.45);
    const auto masked_lat_px =
        mapper.project_ground_to_pixel(masked_lateral_cone, perception::ConeColor::Yellow);
    EXPECT_TRUE(masked_lat_px.has_value());
    const auto lx = static_cast<int32_t>(std::lround(masked_lat_px->x));
    const auto ly = static_cast<int32_t>(std::lround(masked_lat_px->y));
    roi_cfg.ego_polygon = {
        cv::Point(lx - 70, ly - 90),
        cv::Point(lx + 70, ly - 90),
        cv::Point(lx + 70, ly + 70),
        cv::Point(lx - 70, ly + 70)
    };
    const perception::RoiMask lateral_roi_mask(roi_cfg);

    const std::vector<std::pair<utils::Position2d, perception::ConeColor>> gate = {
        {utils::pos2d(5.0,  2.2), perception::ConeColor::Blue},
        {utils::pos2d(5.1, -2.3), perception::ConeColor::Yellow},
        {utils::pos2d(8.3,  2.2), perception::ConeColor::Blue},
        {utils::pos2d(8.4, -2.3), perception::ConeColor::Yellow}
    };

    mapping::GlobalConeMap gmap(cal, {}, lateral_roi_mask);
    loop_closure::LoopCloser lc;
    for (uint64_t f = 1; f <= 8; ++f) {
        std::vector<tracking::ConeTrack> tracks;
        for (size_t i = 0; i < gate.size(); ++i) {
            tracks.push_back(make_track(i + 1, f, gate[i].first, gate[i].second));
        }
        tracks.push_back(make_track(5, f, masked_lateral_cone, perception::ConeColor::Yellow));
        tracks.push_back(make_track(6, f, unmasked_lateral_cone, perception::ConeColor::Blue));
        (void)loop_closure::step_map_with_loop_closure(
            gmap,
            lc,
            tracks,
            make_odom(f, geometry::Pose2d::identity())
        );
    }
    EXPECT_TRUE(gmap.landmarks().size() == 6);
    const double masked_init_log_odds = gmap.landmarks()[4].existence_log_odds;

    // Lap 2 (frames 120..135): Both lateral cones are absent; masked cone is protected by RoiMask,
    // whereas unmasked cone is pruned to Rejected!
    for (uint64_t f = 120; f <= 135; ++f) {
        std::vector<tracking::ConeTrack> tracks;
        for (size_t i = 0; i < gate.size(); ++i) {
            tracks.push_back(make_track(20 + i, f, gate[i].first, gate[i].second));
        }
        const loop_closure::MapLoopClosureStepResult res =
            loop_closure::step_map_with_loop_closure(
                gmap,
                lc,
                tracks,
                make_odom(f, geometry::Pose2d::identity())
            );
        EXPECT_TRUE(res.loop_closure.is_verified());
    }
    EXPECT_TRUE(gmap.landmarks()[4].status == mapping::LandmarkStatus::Confirmed);
    EXPECT_TRUE(std::abs(gmap.landmarks()[4].existence_log_odds - masked_init_log_odds) < 1.0e-12);
    EXPECT_TRUE(gmap.landmarks()[5].status == mapping::LandmarkStatus::Rejected);
}

// 7. Verifies SlamBackend cleanly retires a post-lap anchored Confirmed landmark that transitions
//    to Rejected on Lap 2 (both on inter-solve and optimization frames) without disturbing
//    historical Lap-1 poses or active landmarks.
void test_slam_backend_retires_cross_lap_pruned_anchored_landmarks_cleanly() {
    const camera::CameraCalibration cal = make_test_calibration();
    mapping::GlobalConeMap gmap(cal);
    loop_closure::LoopCloser lc;
    estimator::SlamBackendConfig backend_cfg{};
    backend_cfg.cadence.optimize_every_n_frames = 4;
    estimator::SlamBackend backend(backend_cfg);

    const std::vector<std::pair<utils::Position2d, perception::ConeColor>> gate = {
        {utils::pos2d(4.8,  1.8), perception::ConeColor::Blue},
        {utils::pos2d(5.0, -1.8), perception::ConeColor::Yellow},
        {utils::pos2d(8.2,  1.9), perception::ConeColor::Blue},
        {utils::pos2d(8.5, -1.7), perception::ConeColor::Yellow}
    };
    const utils::Position2d stray_cone = utils::pos2d(6.3, -1.5);

    std::vector<odometry::TrajectoryNode> raw_traj;
    auto push_odom = [&](uint64_t f, const geometry::Pose2d& pose) {
        odometry::OdometryResult ores = make_odom(f, pose);
        if (!raw_traj.empty() && ores.latest_node.has_value()) {
            ores.latest_node->relative_motion =
                geometry::Pose2d::between(raw_traj.back().world_from_vehicle, pose);
        }
        raw_traj.push_back(*ores.latest_node);
        return ores;
    };

    // Frames 1..6: Map 4 start-zone gate cones + 1 stray 5th cone on Pass 1.
    for (uint64_t f = 1; f <= 6; ++f) {
        const geometry::Pose2d pose{
            .translation = utils::pos2d(0.3 * static_cast<double>(f - 1), 0.0),
            .yaw = utils::angle(0.0)
        };
        const odometry::OdometryResult pred = backend.predict_odometry(push_odom(f, pose));
        std::vector<tracking::ConeTrack> tracks;
        for (size_t i = 0; i < gate.size(); ++i) {
            tracks.push_back(make_track(i + 1, f, pose.inverse_transform_point(gate[i].first), gate[i].second));
        }
        tracks.push_back(make_track(5, f, pose.inverse_transform_point(stray_cone), perception::ConeColor::Yellow));
        const loop_closure::MapLoopClosureStepResult mres =
            loop_closure::step_map_with_loop_closure(gmap, lc, tracks, pred);
        const estimator::SlamBackendResult sres =
            backend.update(raw_traj, gmap.landmarks(), mres.loop_closure);
        if (sres.diagnostics.optimized_this_frame) {
            gmap.sync_optimized_landmarks(sres.optimized_landmarks, sres.optimized_trajectory);
        }
    }
    const utils::LandmarkId stray_id = gmap.landmarks()[4].id;

    // Frames 7..109: Traverse a full lap excursion (> 20m arc, > 8m excursion).
    for (uint64_t f = 7; f <= 109; ++f) {
        const double progress = static_cast<double>(f - 6) / 103.0;
        const double theta = 2.0 * std::numbers::pi * progress;
        const geometry::Pose2d pose{
            .translation = utils::pos2d(
                1.5 * (1.0 - progress) + 12.0 * std::sin(theta),
                7.5 * (1.0 - std::cos(theta))
            ),
            .yaw = utils::angle(0.0)
        };
        const odometry::OdometryResult pred = backend.predict_odometry(push_odom(f, pose));
        const loop_closure::MapLoopClosureStepResult mres =
            loop_closure::step_map_with_loop_closure(gmap, lc, {}, pred);
        const estimator::SlamBackendResult sres =
            backend.update(raw_traj, gmap.landmarks(), mres.loop_closure);
        if (sres.diagnostics.optimized_this_frame) {
            gmap.sync_optimized_landmarks(sres.optimized_landmarks, sres.optimized_trajectory);
        }
    }

    // Frames 110..124: Complete Lap 1 (latching anchored landmarks in SlamBackend) while observing
    // only the 4 real gate cones so the 5th stray cone decays and transitions Confirmed -> Rejected!
    geometry::Pose2d lap1_mid_pose_snapshot{};
    bool captured_lap1_snapshot = false;
    estimator::SlamBackendResult final_sres{};
    std::vector<mapping::OptimizedLandmarkEstimate> last_opt_landmarks{};

    for (uint64_t f = 110; f <= 125; ++f) {
        const geometry::Pose2d pose = geometry::Pose2d::identity();
        const odometry::OdometryResult pred = backend.predict_odometry(push_odom(f, pose));
        std::vector<tracking::ConeTrack> tracks;
        for (size_t i = 0; i < gate.size(); ++i) {
            tracks.push_back(make_track(40 + i, f, gate[i].first, gate[i].second));
        }
        const loop_closure::MapLoopClosureStepResult mres =
            loop_closure::step_map_with_loop_closure(gmap, lc, tracks, pred);
        final_sres = backend.update(raw_traj, gmap.landmarks(), mres.loop_closure);
        if (final_sres.diagnostics.optimized_this_frame) {
            last_opt_landmarks = final_sres.optimized_landmarks;
            gmap.sync_optimized_landmarks(final_sres.optimized_landmarks, final_sres.optimized_trajectory);
        }
        if (f == 111) {
            lap1_mid_pose_snapshot = final_sres.optimized_trajectory[50].world_from_vehicle;
            captured_lap1_snapshot = true;
        }
        if (gmap.landmarks()[4].status == mapping::LandmarkStatus::Rejected) {
            // Immediately on the rejection frame (even if non-optimizing!), warm-start and any emitted
            // optimized_landmarks must omit stray_id.
            EXPECT_TRUE(!backend.warm_start_state().contains(slam::landmark_variable_id(stray_id)));
            for (const mapping::OptimizedLandmarkEstimate& opt_lm : final_sres.optimized_landmarks) {
                EXPECT_TRUE(opt_lm.id != stray_id);
            }
        }
    }

    EXPECT_TRUE(captured_lap1_snapshot);
    EXPECT_TRUE(gmap.landmarks()[4].status == mapping::LandmarkStatus::Rejected);
    EXPECT_TRUE(last_opt_landmarks.size() == 4);
    EXPECT_TRUE(
        utils::distance(
            final_sres.optimized_trajectory[50].world_from_vehicle.translation,
            lap1_mid_pose_snapshot.translation
        ) < utils::length(0.05)
    );
}

// 8. Verifies immunity against false cross-lap Confirmed pruning and post-lap duplicate spawning when:
//    (a) closed-loop tracking degrades to <= 2 or narrow-spread locks (unobservable yaw),
//    (b) active correspondences exhibit high world-frame alignment RMS residual (> max_pruning_closure_rms_residual),
//    (c) an unmatched color-compatible detection lies near the landmark's projected position, or
//    (d) post-lap tracking holds only a single 1-cone lock (yaw unobservable -> no new duplicate landmarks).
void test_degraded_cross_lap_se2_lock_and_unexplained_detection_immunity() {
    const camera::CameraCalibration cal = make_test_calibration();
    const std::vector<std::pair<utils::Position2d, perception::ConeColor>> cones = {
        {utils::pos2d(5.0,  1.9), perception::ConeColor::Blue},
        {utils::pos2d(5.2, -1.9), perception::ConeColor::Yellow},
        {utils::pos2d(8.2,  2.0), perception::ConeColor::Blue},
        {utils::pos2d(8.4, -1.8), perception::ConeColor::Yellow},
        {utils::pos2d(6.6,  1.8), perception::ConeColor::Blue}
    };

    // Part A: Degraded 2-cone Phase-2 lock after closure must NOT erode unseen Confirmed cones.
    {
        mapping::GlobalConeMap gmap(cal);
        loop_closure::LoopCloser lc;
        for (uint64_t f = 1; f <= 8; ++f) {
            std::vector<tracking::ConeTrack> tracks;
            for (size_t i = 0; i < cones.size(); ++i) {
                tracks.push_back(make_track(i + 1, f, cones[i].first, cones[i].second));
            }
            (void)loop_closure::step_map_with_loop_closure(
                gmap,
                lc,
                tracks,
                make_odom(f, geometry::Pose2d::identity())
            );
        }
        const double init_log_odds = gmap.landmarks()[4].existence_log_odds;

        // Frame 120: Establish full 4-cone closed-loop lock on tracks 30..33 (1 valid miss on cone 4).
        {
            std::vector<tracking::ConeTrack> tracks;
            for (size_t i = 0; i < 4; ++i) {
                tracks.push_back(make_track(30 + i, 120, cones[i].first, cones[i].second));
            }
            const loop_closure::MapLoopClosureStepResult r120 =
                loop_closure::step_map_with_loop_closure(
                    gmap,
                    lc,
                    tracks,
                    make_odom(120, geometry::Pose2d::identity())
                );
            EXPECT_TRUE(r120.loop_closure.is_verified());
        }
        const double log_odds_after_4cone_lock = gmap.landmarks()[4].existence_log_odds;
        EXPECT_TRUE(log_odds_after_4cone_lock < init_log_odds);

        // Frames 121..138: Drop down to only 2 locked tracks (30, 31) while cones[2..4] are unseen.
        // Because 2 tracks < min_inter_pass_matches_for_pruning (3), zero further decay may occur!
        for (uint64_t f = 121; f <= 138; ++f) {
            const std::vector<tracking::ConeTrack> two_tracks = {
                make_track(30, f, cones[0].first, cones[0].second),
                make_track(31, f, cones[1].first, cones[1].second)
            };
            const loop_closure::MapLoopClosureStepResult res =
                loop_closure::step_map_with_loop_closure(
                    gmap,
                    lc,
                    two_tracks,
                    make_odom(f, geometry::Pose2d::identity())
                );
            EXPECT_TRUE(res.loop_closure.is_verified());
            EXPECT_TRUE(res.map.diagnostics.pruned_confirmed_count == 0);
        }
        EXPECT_TRUE(gmap.landmarks()[4].status == mapping::LandmarkStatus::Confirmed);
        EXPECT_TRUE(
            std::abs(gmap.landmarks()[4].existence_log_odds - log_odds_after_4cone_lock) < 1.0e-12
        );
    }

    // Part B: Direct negative-existence invariants for (i) high alignment RMS residual and
    //         (ii) nearby unexplained compatible detection vs wrong-color unexplained detection.
    {
        const mapping::GlobalMapConfig cfg{};
        const loop_closure::LoopClosureConfig lc_cfg{};
        std::vector<mapping::GlobalLandmark> lms(1);
        lms[0].id = utils::LandmarkId{1};
        lms[0].status = mapping::LandmarkStatus::Confirmed;
        lms[0].position = utils::pos2d(6.2, 1.8);
        lms[0].color = perception::ConeColor::Blue;
        lms[0].created_frame = 1;
        lms[0].last_observed_frame = 10;
        lms[0].observation_count = 12;
        lms[0].min_observed_range = utils::length(3.0);
        lms[0].existence_log_odds = 6.0;

        const odometry::OdometryResult odom = make_odom(130, geometry::Pose2d::identity());
        loop_closure::LoopClosureResult lc{};
        lc.status = loop_closure::LoopClosureStatus::TrackingClosedLoop;
        lc.aligned_odometry = odom;
        lc.allow_inter_pass_reobservation = true;
        lc.diagnostics.active_inter_pass_matches = 3;
        lc.active_correspondences = {
            loop_closure::VerifiedLandmarkCorrespondence{
                .local_position = utils::pos2d(5.0, 2.0),
                .world_landmark_position = utils::pos2d(5.0, 2.0)
            },
            loop_closure::VerifiedLandmarkCorrespondence{
                .local_position = utils::pos2d(5.0, -2.0),
                .world_landmark_position = utils::pos2d(5.0, -2.0)
            },
            loop_closure::VerifiedLandmarkCorrespondence{
                .local_position = utils::pos2d(8.5, 2.0),
                .world_landmark_position = utils::pos2d(8.5, 2.0)
            }
        };
        const bool lc_se2_verified = loop_closure::has_observable_inter_pass_se2_lock(
            lc,
            odom.current_pose,
            cfg.existence.min_inter_pass_matches_for_pruning,
            lc_cfg.min_track_lock_kabsch_spread_m2,
            cfg.existence.max_pruning_closure_rms_residual
        );
        EXPECT_TRUE(lc_se2_verified);

        // (i) Unexplained Blue detection 1.25 m away (simulating pose/yaw slip gating out association)
        //     must shield lms[0] from negative decay.
        camera::LocalConeObservation nearby_unmatched_blue =
            make_track(99, 130, utils::pos2d(6.2, 0.55), perception::ConeColor::Blue).latest_observation;
        std::vector<camera::LocalConeObservation> all_dets = {nearby_unmatched_blue};
        std::vector<camera::LocalConeObservation> unmatched_dets = {nearby_unmatched_blue};
        std::vector<uint8_t> exempt = {0};
        mapping::GlobalMapDiagnostics diag{};

        mapping::update_negative_landmark_existence(
            lms,
            mapping::LandmarkExistenceFrameContext{
                .current_frame = 130,
                .aligned_odometry = odom,
                .cross_lap_se2_lock_verified = lc_se2_verified,
                .calibration = cal,
                .roi_mask = nullptr,
                .detected_local_cones = all_dets,
                .unmatched_local_cones = unmatched_dets,
                .exempt_landmark_mask = exempt
            },
            cfg,
            diag
        );
        EXPECT_TRUE(std::abs(lms[0].existence_log_odds - 6.0) < 1.0e-12);

        // (ii) High alignment RMS residual (0.80 m > 0.45 m) even without unmatched Blue cones
        //      must also block cross-lap negative decay.
        loop_closure::LoopClosureResult slipped_lc = lc;
        for (auto& c : slipped_lc.active_correspondences) {
            c.world_landmark_position = utils::pos2d(
                utils::siValue(utils::x(c.world_landmark_position)) + 0.80,
                utils::siValue(utils::y(c.world_landmark_position))
            );
        }
        const bool slipped_se2_verified = loop_closure::has_observable_inter_pass_se2_lock(
            slipped_lc,
            odom.current_pose,
            cfg.existence.min_inter_pass_matches_for_pruning,
            lc_cfg.min_track_lock_kabsch_spread_m2,
            cfg.existence.max_pruning_closure_rms_residual
        );
        EXPECT_TRUE(!slipped_se2_verified);
        camera::LocalConeObservation far_yellow =
            make_track(98, 130, utils::pos2d(5.0, -2.0), perception::ConeColor::Yellow).latest_observation;
        std::vector<camera::LocalConeObservation> yellow_only = {far_yellow};
        mapping::update_negative_landmark_existence(
            lms,
            mapping::LandmarkExistenceFrameContext{
                .current_frame = 130,
                .aligned_odometry = odom,
                .cross_lap_se2_lock_verified = slipped_se2_verified,
                .calibration = cal,
                .roi_mask = nullptr,
                .detected_local_cones = yellow_only,
                .unmatched_local_cones = {},
                .exempt_landmark_mask = exempt
            },
            cfg,
            diag
        );
        EXPECT_TRUE(std::abs(lms[0].existence_log_odds - 6.0) < 1.0e-12);

        // (iii) Low RMS residual AND no unexplained compatible detection nearby -> valid decay!
        mapping::update_negative_landmark_existence(
            lms,
            mapping::LandmarkExistenceFrameContext{
                .current_frame = 130,
                .aligned_odometry = odom,
                .cross_lap_se2_lock_verified = lc_se2_verified,
                .calibration = cal,
                .roi_mask = nullptr,
                .detected_local_cones = yellow_only,
                .unmatched_local_cones = {},
                .exempt_landmark_mask = exempt
            },
            cfg,
            diag
        );
        EXPECT_TRUE(std::abs(lms[0].existence_log_odds - (6.0 - cfg.existence.miss_log_odds)) < 1.0e-12);
    }

    // Part C: After lap completion, a single 1-cone lock (yaw unobservable) must NOT allow
    //         initializing drifted duplicate post-lap landmarks.
    {
        mapping::GlobalConeMap gmap(cal);
        loop_closure::LoopCloser lc;
        for (uint64_t f = 1; f <= 6; ++f) {
            std::vector<tracking::ConeTrack> tracks;
            for (size_t i = 0; i < 4; ++i) {
                tracks.push_back(make_track(i + 1, f, cones[i].first, cones[i].second));
            }
            (void)loop_closure::step_map_with_loop_closure(
                gmap,
                lc,
                tracks,
                make_odom(f, geometry::Pose2d::identity())
            );
        }
        // Traverse excursion > 20m arc, > 8m excursion across 105 frames to arm lap completion.
        for (uint64_t f = 7; f <= 112; ++f) {
            const double t = static_cast<double>(f - 6) / 106.0;
            const double ang = 2.0 * std::numbers::pi * t;
            const geometry::Pose2d p{
                .translation = utils::pos2d(12.0 * std::sin(ang), 8.0 * (1.0 - std::cos(ang))),
                .yaw = utils::angle(0.0)
            };
            (void)loop_closure::step_map_with_loop_closure(gmap, lc, {}, make_odom(f, p));
        }
        // Frame 113: Complete Lap 1 with all 4 start-zone cones.
        {
            std::vector<tracking::ConeTrack> tracks;
            for (size_t i = 0; i < 4; ++i) {
                tracks.push_back(make_track(60 + i, 113, cones[i].first, cones[i].second));
            }
            const loop_closure::MapLoopClosureStepResult r113 =
                loop_closure::step_map_with_loop_closure(
                    gmap,
                    lc,
                    tracks,
                    make_odom(113, geometry::Pose2d::identity())
                );
            EXPECT_TRUE(r113.loop_closure.diagnostics.lap_completed);
        }
        const size_t post_lap_landmark_count = gmap.landmarks().size();

        // Frame 114: Keep only 1 locked track (60) + 1 drifted unmatched track at (14.5, -3.5).
        // Because 1 cone cannot observe vehicle yaw, zero new landmarks may be spawned!
        const loop_closure::MapLoopClosureStepResult r114 =
            loop_closure::step_map_with_loop_closure(
                gmap,
                lc,
                {
                    make_track(60, 114, cones[0].first, cones[0].second),
                    make_track(99, 114, utils::pos2d(14.5, -3.5), perception::ConeColor::Yellow)
                },
                make_odom(114, geometry::Pose2d::identity())
            );
        EXPECT_TRUE(r114.loop_closure.status == loop_closure::LoopClosureStatus::TrackingClosedLoop);
        EXPECT_TRUE(r114.map.diagnostics.new_landmarks_count == 0);
        EXPECT_TRUE(gmap.landmarks().size() == post_lap_landmark_count);
    }
}

// 9. Verifies that:
//    (a) A corner-entry ghost confirmed at intermediate range (8.8m > close_corroboration_max_range = 6.5m)
//        does NOT certify Pass 1 and is refuted to Rejected on Pass 1 itself as the vehicle drives through
//        the close verification zone, whereas a real rail cone corroborated within <= 6.5m certifies Pass 1
//        and remains Confirmed through close sensor exit;
//    (b) On a verified Lap-2 revisit after a +32 deg same-corridor corner turn (> 22 deg base heading gate),
//        a landmark observed on Pass 1 only from pre-corner range 9.2m is shielded if a compatible detection
//        is physically present in detected_local_cones, and refuted to Rejected when absent, while a 180 deg
//        opposite-lane landmark stays strictly immune.
void test_uncorroborated_same_pass_and_pre_corner_cross_lap_ghost_pruning() {
    const camera::CameraCalibration cal = make_test_calibration();

    // Part A: Same-pass uncorroborated ghost (seen 5x at 8.8m) vs close-corroborated real rail cone.
    {
        mapping::GlobalConeMap gmap(cal);
        const utils::Position2d ghost_world = utils::pos2d(10.0, -0.4);
        const utils::Position2d real_rail_world = utils::pos2d(10.2, -2.1);

        // Frames 1..5: Vehicle approaches from x = 1.2m -> 1.4m; both ghost (~8.7m) and real cone (~8.9m) are seen 5 times.
        for (uint64_t f = 1; f <= 5; ++f) {
            const geometry::Pose2d pose{
                .translation = utils::pos2d(1.15 + 0.05 * static_cast<double>(f), 0.0),
                .yaw = utils::angle(0.0)
            };
            (void)gmap.update(
                {
                    make_track(1, f, pose.inverse_transform_point(ghost_world), perception::ConeColor::Yellow),
                    make_track(2, f, pose.inverse_transform_point(real_rail_world), perception::ConeColor::Yellow)
                },
                make_odom(f, pose)
            );
        }
        EXPECT_TRUE(gmap.landmarks().size() == 2);
        EXPECT_TRUE(gmap.landmarks()[0].status == mapping::LandmarkStatus::Confirmed);
        EXPECT_TRUE(gmap.landmarks()[0].current_pass_close_observations == 0);

        // Frames 6..15: Vehicle drives closer (x = 2.4m -> 6.0m). Only the real rail cone continues to be detected
        // down to ~4.7m (certifying Pass 1 with >= 2 close observations <= 6.5m), while the mid-lane ghost vanishes.
        for (uint64_t f = 6; f <= 15; ++f) {
            const geometry::Pose2d pose{
                .translation = utils::pos2d(2.0 + 0.40 * static_cast<double>(f - 5), 0.0),
                .yaw = utils::angle(0.0)
            };
            (void)gmap.update(
                {make_track(2, f, pose.inverse_transform_point(real_rail_world), perception::ConeColor::Yellow)},
                make_odom(f, pose)
            );
        }
        EXPECT_TRUE(gmap.landmarks()[0].status == mapping::LandmarkStatus::Rejected);
        EXPECT_TRUE(gmap.landmarks()[1].status == mapping::LandmarkStatus::Confirmed);
        EXPECT_TRUE(
            gmap.landmarks()[1].current_pass_close_observations >=
            mapping::LandmarkExistenceConfig{}.min_close_observations_to_certify_pass
        );

        // Frames 16..20: Real rail cone passes into close sensor exit (unseen at ~4.0m while a forward cone keeps
        // the camera channel active); certified Pass-1 immunity must preserve its log-odds with zero decay.
        const double certified_log_odds = gmap.landmarks()[1].existence_log_odds;
        const utils::Position2d forward_cone_world = utils::pos2d(14.0, 1.9);
        for (uint64_t f = 16; f <= 20; ++f) {
            const geometry::Pose2d pose{
                .translation = utils::pos2d(6.2, 0.0),
                .yaw = utils::angle(0.0)
            };
            (void)gmap.update(
                {make_track(3, f, pose.inverse_transform_point(forward_cone_world), perception::ConeColor::Blue)},
                make_odom(f, pose)
            );
        }
        EXPECT_TRUE(gmap.landmarks()[1].status == mapping::LandmarkStatus::Confirmed);
        EXPECT_TRUE(std::abs(gmap.landmarks()[1].existence_log_odds - certified_log_odds) < 1.0e-12);
    }

    // Part B: Pre-corner cross-lap curvature-consistent heading allowance (+32 deg > 22 deg base gate).
    {
        const mapping::GlobalMapConfig cfg{};
        const geometry::Pose2d lap2_corner_pose{
            .translation = utils::pos2d(4.5, 0.5),
            .yaw = utils::degAngle(32.0)
        };
        const utils::Position2d pre_corner_local_on_lap2 = utils::pos2d(5.4, -0.6);
        const utils::Position2d pre_corner_world =
            lap2_corner_pose.transform_point(pre_corner_local_on_lap2);

        mapping::LandmarkObservationRecord pass1_far_rec{};
        pass1_far_rec.pose_id = utils::PoseId{5};
        pass1_far_rec.frame_index = 5;
        pass1_far_rec.track_id = utils::TrackId{1};
        pass1_far_rec.detection_id = utils::DetectionId{1};
        pass1_far_rec.local_observation =
            make_track(1, 5, utils::pos2d(9.0, -2.0), perception::ConeColor::Yellow).latest_observation;
        pass1_far_rec.world_position = pre_corner_world;
        pass1_far_rec.vehicle_yaw = utils::degAngle(0.0);

        std::vector<mapping::GlobalLandmark> lms(2);
        lms[0].id = utils::LandmarkId{1};
        lms[0].status = mapping::LandmarkStatus::Confirmed;
        lms[0].position = pre_corner_world;
        lms[0].color = perception::ConeColor::Yellow;
        lms[0].created_frame = 1;
        lms[0].last_observed_frame = 5;
        lms[0].observation_count = 5;
        lms[0].min_observed_range = utils::length(9.22);
        lms[0].existence_log_odds = 2.25;
        lms[0].observation_history = {pass1_far_rec};

        // Second landmark is an opposite-direction (-148 deg -> 180 deg delta from +32 deg) adjacent-lane cone.
        mapping::LandmarkObservationRecord opp_lane_rec = pass1_far_rec;
        opp_lane_rec.vehicle_yaw = utils::degAngle(-148.0);
        lms[1] = lms[0];
        lms[1].id = utils::LandmarkId{2};
        lms[1].position = lap2_corner_pose.transform_point(utils::pos2d(5.6, 1.5));
        lms[1].color = perception::ConeColor::Blue;
        lms[1].observation_history = {opp_lane_rec};

        const odometry::OdometryResult odom = make_odom(140, lap2_corner_pose);
        loop_closure::LoopClosureResult lc{};
        lc.status = loop_closure::LoopClosureStatus::TrackingClosedLoop;
        lc.aligned_odometry = odom;
        lc.allow_inter_pass_reobservation = true;
        lc.diagnostics.active_inter_pass_matches = 3;
        lc.active_correspondences = {
            loop_closure::VerifiedLandmarkCorrespondence{
                .local_position = utils::pos2d(5.0, 2.0),
                .world_landmark_position = lap2_corner_pose.transform_point(utils::pos2d(5.0, 2.0))
            },
            loop_closure::VerifiedLandmarkCorrespondence{
                .local_position = utils::pos2d(5.0, -2.2),
                .world_landmark_position = lap2_corner_pose.transform_point(utils::pos2d(5.0, -2.2))
            },
            loop_closure::VerifiedLandmarkCorrespondence{
                .local_position = utils::pos2d(8.2, 2.0),
                .world_landmark_position = lap2_corner_pose.transform_point(utils::pos2d(8.2, 2.0))
            }
        };

        const std::vector<uint8_t> exempt = {0, 0};
        mapping::GlobalMapDiagnostics diag{};

        const loop_closure::LoopClosureConfig lc_cfg{};
        const bool corner_lc_verified = loop_closure::has_observable_inter_pass_se2_lock(
            lc,
            odom.current_pose,
            cfg.existence.min_inter_pass_matches_for_pruning,
            lc_cfg.min_track_lock_kabsch_spread_m2,
            cfg.existence.max_pruning_closure_rms_residual
        );
        EXPECT_TRUE(corner_lc_verified);

        // (i) When a Yellow cone IS detected right at pre_corner_local_on_lap2 (even if matched elsewhere so
        //     unmatched_local_cones is empty), protective_detections (detected_local_cones) shields lms[0].
        const camera::LocalConeObservation present_yellow =
            make_track(70, 140, pre_corner_local_on_lap2, perception::ConeColor::Yellow).latest_observation;
        const std::vector<camera::LocalConeObservation> dets_with_yellow = {present_yellow};
        mapping::update_negative_landmark_existence(
            lms,
            mapping::LandmarkExistenceFrameContext{
                .current_frame = 140,
                .aligned_odometry = odom,
                .cross_lap_se2_lock_verified = corner_lc_verified,
                .calibration = cal,
                .roi_mask = nullptr,
                .detected_local_cones = dets_with_yellow,
                .unmatched_local_cones = {},
                .exempt_landmark_mask = exempt
            },
            cfg,
            diag
        );
        EXPECT_TRUE(std::abs(lms[0].existence_log_odds - 2.25) < 1.0e-12);
        EXPECT_TRUE(std::abs(lms[1].existence_log_odds - 2.25) < 1.0e-12);

        // (ii) Across 5 localized corner frames with NO compatible detection near pre_corner_local_on_lap2,
        //      lms[0] decays to Rejected, while opposite-lane lms[1] loses zero log-odds.
        const camera::LocalConeObservation rail_yellow =
            make_track(71, 140, utils::pos2d(5.2, -2.5), perception::ConeColor::Yellow).latest_observation;
        const std::vector<camera::LocalConeObservation> dets_rail_only = {rail_yellow};
        for (uint64_t f = 141; f <= 145; ++f) {
            mapping::update_negative_landmark_existence(
                lms,
                mapping::LandmarkExistenceFrameContext{
                    .current_frame = f,
                    .aligned_odometry = make_odom(f, lap2_corner_pose),
                    .cross_lap_se2_lock_verified = corner_lc_verified,
                    .calibration = cal,
                    .roi_mask = nullptr,
                    .detected_local_cones = dets_rail_only,
                    .unmatched_local_cones = {},
                    .exempt_landmark_mask = exempt
                },
                cfg,
                diag
            );
        }
        EXPECT_TRUE(lms[0].status == mapping::LandmarkStatus::Rejected);
        EXPECT_TRUE(lms[1].status == mapping::LandmarkStatus::Confirmed);
        EXPECT_TRUE(std::abs(lms[1].existence_log_odds - 2.25) < 1.0e-12);
    }
}

} // namespace

int main() {
    test_bayesian_log_odds_clamping_and_probability_invariants();
    test_cross_lap_stray_confirmed_cone_pruning_under_verified_localization();
    test_open_loop_drift_and_camera_blackout_immunity();
    test_adjacent_opposite_lane_heading_immunity_on_cross_lap();
    test_3d_cone_occlusion_and_perspective_vertical_separation_invariants();
    test_roi_mask_ego_polygon_and_horizon_immunity();
    test_slam_backend_retires_cross_lap_pruned_anchored_landmarks_cleanly();
    test_degraded_cross_lap_se2_lock_and_unexplained_detection_immunity();
    test_uncorroborated_same_pass_and_pre_corner_cross_lap_ghost_pruning();

    if (g_failures > 0) {
        std::println(stderr, "landmark_existence_test: {} check(s) failed.", g_failures);
        return 1;
    }
    std::println("landmark_existence_test: all Bayesian existence & observability invariants passed.");
    return 0;
}
