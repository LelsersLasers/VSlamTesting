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
#include "mapping/global_cone_map.hpp"
#include "mapping/landmark_existence.hpp"
#include "mapping/local_cone_mapper.hpp"
#include "odometry/monocular_odometry.hpp"
#include "perception/cone_detector.hpp"
#include "perception/roi_mask.hpp"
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

mapping::CameraCalibration make_test_calibration() {
    const std::string yaml_path =
        std::filesystem::exists("input/bcn_trackdrive/camera_config.yaml")
            ? "input/bcn_trackdrive/camera_config.yaml"
            : "../input/bcn_trackdrive/camera_config.yaml";
    if (std::filesystem::exists(yaml_path)) {
        return mapping::load_camera_calibration(yaml_path);
    }
    return mapping::CameraCalibration{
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
    mapping::LocalConeObservation obs{
        .detection_id = utils::DetectionId{frame_index * 100 + track_id},
        .position = local_pos,
        .covariance = utils::cov2d(cov2),
        .color = color,
        .confidence = 0.94f,
        .bbox = cv::Rect(480, 420, 32, 56),
        .base_uv = cv::Point2f(496.0f, 476.0f),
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
        .last_mahalanobis = 0.2,
        .total_hits = hits,
        .consecutive_hits = hits,
        .missed_frames = 0,
        .created_frame = 1,
        .last_seen_frame = frame_index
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
    reg.covariance = step_cov;
    reg.inlier_count = 4;

    odometry::TrajectoryNode node{
        .pose_id = utils::PoseId{frame_index},
        .frame_index = frame_index,
        .timestamp = utils::duration(static_cast<double>(frame_index) / 24.0),
        .world_from_vehicle = world_from_vehicle,
        .pose_covariance = step_cov,
        .relative_motion = geometry::Pose2d::identity(),
        .relative_covariance = step_cov,
        .pose_observable = (frame_index > 1 && state == odometry::EstimatorState::Tracking),
        .estimator_state = state,
        .scale_observability = odometry::ScaleObservability::Approximate,
        .inlier_count = 4
    };
    return odometry::OdometryResult{
        .frame_index = frame_index,
        .timestamp = node.timestamp,
        .estimator_state = state,
        .scale_observability = odometry::ScaleObservability::Approximate,
        .pose_observable = node.pose_observable,
        .current_pose = world_from_vehicle,
        .current_pose_covariance = step_cov,
        .latest_registration = reg,
        .smoothed_speed = utils::speed(5.0),
        .smoothed_yaw_rate = utils::angularSpeed(0.0),
        .latest_node = node,
        .trajectory_min = world_from_vehicle.translation,
        .trajectory_max = world_from_vehicle.translation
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
    const mapping::CameraCalibration cal = make_test_calibration();
    mapping::GlobalConeMap gmap(cal);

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
        (void)gmap.update(tracks, make_odom(f, geometry::Pose2d::identity()));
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
        const mapping::GlobalMapResult res =
            gmap.update(lap2_tracks, make_odom(f, drifted_odom_pose));
        EXPECT_TRUE(res.loop_closure.is_verified());
        total_pruned_confirmed += res.diagnostics.pruned_confirmed_count;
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
    const mapping::CameraCalibration cal = make_test_calibration();

    // Part A: Open-loop Pass 2 without verified loop closure must NEVER erode Lap-1 Confirmed cones.
    {
        mapping::GlobalConeMap gmap(cal);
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
            (void)gmap.update(tracks, make_odom(f, geometry::Pose2d::identity()));
        }
        const double initial_log_odds = gmap.landmarks()[1].existence_log_odds;

        // Frames 120..145: Only 1 cone is visible (insufficient for 4-cone constellation verification),
        // so LoopClosureStatus remains unverified. None of the 3 unseen Lap-1 cones may decay!
        for (uint64_t f = 120; f <= 145; ++f) {
            const mapping::GlobalMapResult res = gmap.update(
                {make_track(50, f, cones[0].first, cones[0].second)},
                make_odom(f, geometry::Pose2d::identity())
            );
            EXPECT_TRUE(!res.loop_closure.is_verified());
            EXPECT_TRUE(res.diagnostics.pruned_confirmed_count == 0);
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
    const mapping::CameraCalibration cal = make_test_calibration();
    mapping::GlobalConeMap gmap(cal);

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
        (void)gmap.update(tracks, make_odom(f, geometry::Pose2d::identity()));
    }

    // Frames 30..35: Map an adjacent opposite-direction Lane-B cone at world (6.5, -2.2) while driving
    // West (yaw = 180 deg) from world pose (12.5, -3.5) so it sits right near Lane A's close camera view!
    const utils::Position2d lane_b_world = utils::pos2d(6.5, -2.2);
    const geometry::Pose2d west_pose{
        .translation = utils::pos2d(12.5, -3.5),
        .yaw = utils::degAngle(180.0)
    };
    for (uint64_t f = 30; f <= 35; ++f) {
        (void)gmap.update(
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
        const mapping::GlobalMapResult res =
            gmap.update(tracks, make_odom(f, geometry::Pose2d::identity()));
        EXPECT_TRUE(res.loop_closure.is_verified());
        EXPECT_TRUE(res.diagnostics.pruned_confirmed_count == 0);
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
    const mapping::CameraCalibration cal = make_test_calibration();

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
    for (uint64_t f = 1; f <= 8; ++f) {
        std::vector<tracking::ConeTrack> tracks;
        for (size_t i = 0; i < gate.size(); ++i) {
            tracks.push_back(make_track(i + 1, f, gate[i].first, gate[i].second));
        }
        tracks.push_back(make_track(5, f, occluder_near, perception::ConeColor::Orange));
        tracks.push_back(make_track(6, f, occluded_behind, perception::ConeColor::Orange));
        tracks.push_back(make_track(7, f, very_close_low, perception::ConeColor::Blue));
        tracks.push_back(make_track(8, f, same_bearing_far, perception::ConeColor::Yellow));
        (void)gmap.update(tracks, make_odom(f, geometry::Pose2d::identity()));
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
        const mapping::GlobalMapResult res =
            gmap.update(tracks, make_odom(f, geometry::Pose2d::identity()));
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
    const mapping::CameraCalibration cal = make_test_calibration();
    const mapping::LocalConeMapper mapper(cal);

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
    for (uint64_t f = 1; f <= 8; ++f) {
        std::vector<tracking::ConeTrack> tracks;
        for (size_t i = 0; i < gate.size(); ++i) {
            tracks.push_back(make_track(i + 1, f, gate[i].first, gate[i].second));
        }
        tracks.push_back(make_track(5, f, masked_lateral_cone, perception::ConeColor::Yellow));
        tracks.push_back(make_track(6, f, unmasked_lateral_cone, perception::ConeColor::Blue));
        (void)gmap.update(tracks, make_odom(f, geometry::Pose2d::identity()));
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
        const mapping::GlobalMapResult res =
            gmap.update(tracks, make_odom(f, geometry::Pose2d::identity()));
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
    const mapping::CameraCalibration cal = make_test_calibration();
    mapping::GlobalConeMap gmap(cal);
    estimator::SlamBackendConfig backend_cfg{};
    backend_cfg.optimize_every_n_frames = 4;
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
        const mapping::GlobalMapResult mres = gmap.update(tracks, pred);
        const estimator::SlamBackendResult sres =
            backend.update(raw_traj, mres.landmarks, mres.loop_closure);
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
        const mapping::GlobalMapResult mres = gmap.update({}, pred);
        const estimator::SlamBackendResult sres =
            backend.update(raw_traj, mres.landmarks, mres.loop_closure);
        if (sres.diagnostics.optimized_this_frame) {
            gmap.sync_optimized_landmarks(sres.optimized_landmarks, sres.optimized_trajectory);
        }
    }

    // Frames 110..124: Complete Lap 1 (latching anchored landmarks in SlamBackend) while observing
    // only the 4 real gate cones so the 5th stray cone decays and transitions Confirmed -> Rejected!
    geometry::Pose2d lap1_mid_pose_snapshot{};
    bool captured_lap1_snapshot = false;
    estimator::SlamBackendResult final_sres{};

    for (uint64_t f = 110; f <= 125; ++f) {
        const geometry::Pose2d pose = geometry::Pose2d::identity();
        const odometry::OdometryResult pred = backend.predict_odometry(push_odom(f, pose));
        std::vector<tracking::ConeTrack> tracks;
        for (size_t i = 0; i < gate.size(); ++i) {
            tracks.push_back(make_track(40 + i, f, gate[i].first, gate[i].second));
        }
        const mapping::GlobalMapResult mres = gmap.update(tracks, pred);
        final_sres = backend.update(raw_traj, mres.landmarks, mres.loop_closure);
        if (final_sres.diagnostics.optimized_this_frame) {
            gmap.sync_optimized_landmarks(final_sres.optimized_landmarks, final_sres.optimized_trajectory);
        }
        if (f == 111) {
            lap1_mid_pose_snapshot = final_sres.optimized_trajectory[50].world_from_vehicle;
            captured_lap1_snapshot = true;
        }
        if (gmap.landmarks()[4].status == mapping::LandmarkStatus::Rejected) {
            // Immediately on the rejection frame (even if non-optimizing!), optimized_landmarks must omit stray_id.
            for (const mapping::OptimizedLandmarkEstimate& opt_lm : final_sres.optimized_landmarks) {
                EXPECT_TRUE(opt_lm.id != stray_id);
            }
        }
    }

    EXPECT_TRUE(captured_lap1_snapshot);
    EXPECT_TRUE(gmap.landmarks()[4].status == mapping::LandmarkStatus::Rejected);
    EXPECT_TRUE(final_sres.optimized_landmarks.size() == 4);
    EXPECT_TRUE(
        utils::distance(
            final_sres.optimized_trajectory[50].world_from_vehicle.translation,
            lap1_mid_pose_snapshot.translation
        ) < utils::length(0.05)
    );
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

    if (g_failures > 0) {
        std::println(stderr, "landmark_existence_test: {} check(s) failed.", g_failures);
        return 1;
    }
    std::println("landmark_existence_test: all Bayesian existence & observability invariants passed.");
    return 0;
}
