#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <numbers>
#include <optional>
#include <print>
#include <string>
#include <unordered_set>
#include <vector>

#include <Eigen/Core>
#include <opencv2/videoio.hpp>
#include <yaml-cpp/yaml.h>

#include "estimator/slam_backend.hpp"
#include "estimator/slam_problem_builder.hpp"
#include "geometry/frames.hpp"
#include "loop_closure/loop_closer.hpp"
#include "mapping/global_cone_map.hpp"
#include "camera/camera_calibration.hpp"
#include "camera/ground_projector.hpp"
#include "config/camera_config_io.hpp"
#include "odometry/monocular_odometry.hpp"
#include "utils/cone_types.hpp"
#include "perception/roi_mask.hpp"
#include "perception/yolo_cone_detector.hpp"
#include "tracking/cone_tracker.hpp"
#include "pipeline/snapshot_builder.hpp"
#include "pipeline/vslam_pipeline.hpp"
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
#define EXPECT_NEAR(a, b, tol) check(std::abs((a) - (b)) <= (tol), #a " ~= " #b, __LINE__)

camera::CameraCalibration make_test_calibration() {
    const std::string yaml_path =
        std::filesystem::exists("input/bcn_trackdrive/camera_config.yaml")
            ? "input/bcn_trackdrive/camera_config.yaml"
            : "../input/bcn_trackdrive/camera_config.yaml";
    return config::load_camera_calibration(yaml_path);
}

tracking::ConeTrack make_test_track(
    uint64_t track_id,
    uint64_t frame_index,
    const utils::Position2d& local_pos,
    utils::ConeColor color,
    double var_m2 = 0.015,
    uint32_t hits = 4
) {
    camera::LocalConeObservation lobs{
        .detection_id = utils::DetectionId{frame_index * 100 + track_id},
        .position = local_pos,
        .covariance = utils::cov2d(var_m2 * Eigen::Matrix2d::Identity()),
        .color = color,
        .confidence = 0.94f
    };

    Eigen::Matrix4d state_cov = var_m2 * Eigen::Matrix4d::Identity();
    return tracking::ConeTrack{
        .id = utils::TrackId{track_id},
        .state = tracking::TrackState::Confirmed,
        .last_status = tracking::AssociationStatus::Matched,
        .position = local_pos,
        .velocity = utils::vel2d(-5.0, 0.0),
        .state_covariance = state_cov,
        .predicted_position = local_pos,
        .prev_matched_position = local_pos,
        .latest_observation = lobs,
        .prev_matched_observation = lobs,
        .color = color,
        .color_evidence = {1.0, 0.0, 0.0, 0.0},
        .matched_detection_id = lobs.detection_id,
        .total_hits = hits,
        .consecutive_hits = hits,
        .missed_frames = 0
    };
}

mapping::GlobalLandmark make_confirmed_landmark(
    uint64_t landmark_id,
    const utils::Position2d& world_pos,
    utils::ConeColor color,
    uint64_t created_frame = 1,
    uint64_t last_observed_frame = 5,
    double pass1_yaw_rad = 0.0
) {
    mapping::GlobalLandmark lm;
    lm.id = utils::LandmarkId{landmark_id};
    lm.status = mapping::LandmarkStatus::Confirmed;
    lm.color = color;
    lm.position = world_pos;
    lm.marginal_covariance = utils::cov2d(0.02 * Eigen::Matrix2d::Identity());
    lm.latest_observation_covariance = utils::cov2d(0.02 * Eigen::Matrix2d::Identity());
    lm.created_pose_id = utils::PoseId{created_frame};
    lm.created_frame = created_frame;
    lm.last_observed_pose_id = utils::PoseId{last_observed_frame};
    lm.last_observed_frame = last_observed_frame;
    lm.observation_count = 4;

    const geometry::Pose2d pass1_pose{
        .translation = utils::pos2d(0.0, 0.0),
        .yaw = utils::angle(pass1_yaw_rad)
    };
    const utils::Position2d local_pos = pass1_pose.inverse_transform_point(world_pos);
    lm.observation_history.push_back(mapping::LandmarkObservationRecord{
        .pose_id = utils::PoseId{created_frame},
        .frame_index = created_frame,
        .track_id = utils::TrackId{landmark_id},
        .detection_id = utils::DetectionId{landmark_id},
        .local_observation = camera::LocalConeObservation{
            .detection_id = utils::DetectionId{landmark_id},
            .position = local_pos,
            .covariance = utils::cov2d(0.02 * Eigen::Matrix2d::Identity()),
            .color = color,
            .confidence = 0.95f
        },
        .vehicle_yaw = utils::angle(pass1_yaw_rad)
    });
    return lm;
}

odometry::OdometryResult make_test_odom(
    uint64_t frame_index,
    const geometry::Pose2d& pose,
    const Eigen::Matrix3d& cov = 0.05 * Eigen::Matrix3d::Identity()
) {
    odometry::TrajectoryNode node{
        .pose_id = utils::PoseId{frame_index},
        .frame_index = utils::FrameIndex{frame_index},
        .timestamp = utils::duration(static_cast<double>(frame_index) * 0.04),
        .world_from_vehicle = pose,
        .pose_covariance = geometry::WorldPoseCovariance3d{cov},
        .relative_motion = geometry::Pose2d::identity(),
        .relative_covariance = geometry::LocalPoseCovariance3d{0.002 * Eigen::Matrix3d::Identity()},
        .pose_observable = true,
        .inlier_count = 4
    };
    return odometry::OdometryResult{
        .frame_index = utils::FrameIndex{frame_index},
        .timestamp = node.timestamp,
        .estimator_state = odometry::EstimatorState::Tracking,
        .scale_observability = odometry::ScaleObservability::Approximate,
        .pose_observable = true,
        .current_pose = pose,
        .current_pose_covariance = geometry::WorldPoseCovariance3d{cov},
        .smoothed_speed = utils::speed(6.0),
        .smoothed_yaw_rate = utils::angularSpeed(0.0),
        .latest_node = node
    };
}

// 1. Verifies revisited-place candidate generation from persistent cone arrangements + color evidence
// and weighted Kabsch SE(2) geometric verification under multi-meter translational + yaw drift.
void test_constellation_candidate_generation_and_geometric_verification() {
    // Non-periodic curved-entry cone constellation with distinct longitudinal spacings.
    const std::vector<mapping::GlobalLandmark> landmarks = {
        make_confirmed_landmark(1, utils::pos2d(4.0,  1.8), utils::ConeColor::Blue,   1, 4, 0.0),
        make_confirmed_landmark(2, utils::pos2d(4.2, -1.8), utils::ConeColor::Yellow, 1, 4, 0.0),
        make_confirmed_landmark(3, utils::pos2d(7.5,  2.0), utils::ConeColor::Blue,   2, 5, 0.0),
        make_confirmed_landmark(4, utils::pos2d(7.8, -1.6), utils::ConeColor::Yellow, 2, 5, 0.0),
        make_confirmed_landmark(5, utils::pos2d(12.2, 2.5), utils::ConeColor::Blue,   3, 6, 0.0),
        make_confirmed_landmark(6, utils::pos2d(12.6,-1.1), utils::ConeColor::Yellow, 3, 6, 0.0)
    };

    const geometry::Pose2d gt_return_pose{
        .translation = utils::pos2d(1.2, -0.15),
        .yaw = utils::degAngle(2.0)
    };
    // Drifted odometry pose (+3.1m in X, -1.7m in Y, +5.8 deg in yaw).
    const geometry::Pose2d drifted_return_pose{
        .translation = utils::pos2d(4.3, -1.85),
        .yaw = utils::degAngle(7.8)
    };

    std::vector<tracking::ConeTrack> query_tracks;
    for (size_t i = 0; i < landmarks.size(); ++i) {
        const utils::Position2d local_pos =
            gt_return_pose.inverse_transform_point(landmarks[i].position);
        query_tracks.push_back(make_test_track(
            100 + i,
            120,
            local_pos,
            landmarks[i].color
        ));
    }

    loop_closure::LoopCloser closer;
    const odometry::OdometryResult drifted_odom =
        make_test_odom(120, drifted_return_pose);
    const loop_closure::LoopClosureResult res =
        closer.evaluate(query_tracks, drifted_odom, landmarks);

    EXPECT_TRUE(res.status == loop_closure::LoopClosureStatus::Verified);
    EXPECT_TRUE(res.is_verified());
    EXPECT_TRUE(res.closure_triggered_this_frame);
    EXPECT_TRUE(res.allow_inter_pass_reobservation);
    EXPECT_TRUE(res.accepted_candidate.has_value());
    if (res.accepted_candidate.has_value()) {
        EXPECT_TRUE(res.accepted_candidate->inlier_count == 6);
        EXPECT_TRUE(res.accepted_candidate->has_blue_and_yellow);
        EXPECT_TRUE(res.accepted_candidate->has_cross_track_diversity);
        EXPECT_TRUE(res.accepted_candidate->rms_residual < utils::length(0.05));
    }

    const double pos_err_m = utils::siValue(
        utils::distance(res.aligned_odometry.current_pose.translation, gt_return_pose.translation)
    );
    const double yaw_err_deg = std::abs(utils::degValue(
        geometry::wrap_angle(res.aligned_odometry.current_pose.yaw - gt_return_pose.yaw)
    ));
    EXPECT_TRUE(pos_err_m < 0.02);
    EXPECT_TRUE(yaw_err_deg < 0.2);
    EXPECT_TRUE(res.diagnostics.pose_translation_correction > utils::length(3.0));
}

// 2. Verifies rejection of degenerate single-color colinear arrangements, repeated periodic patterns,
// and proximity-only returns with non-matching cone geometry.
void test_rejection_of_repeated_patterns_and_degenerate_arrangements() {
    loop_closure::LoopCloser closer;

    // Case A: Single-color colinear arrangement (4 Blue cones in a single straight line at y = +2.0m).
    {
        const std::vector<mapping::GlobalLandmark> single_rail_landmarks = {
            make_confirmed_landmark(1, utils::pos2d(4.0,  2.0), utils::ConeColor::Blue, 1, 4, 0.0),
            make_confirmed_landmark(2, utils::pos2d(6.8,  2.0), utils::ConeColor::Blue, 1, 4, 0.0),
            make_confirmed_landmark(3, utils::pos2d(10.3, 2.0), utils::ConeColor::Blue, 2, 5, 0.0),
            make_confirmed_landmark(4, utils::pos2d(14.5, 2.0), utils::ConeColor::Blue, 2, 5, 0.0)
        };
        const geometry::Pose2d gt_pose = geometry::Pose2d::identity();
        const geometry::Pose2d drifted_pose{
            .translation = utils::pos2d(1.4, -0.6),
            .yaw = utils::degAngle(2.5)
        };

        std::vector<tracking::ConeTrack> tracks;
        for (size_t i = 0; i < single_rail_landmarks.size(); ++i) {
            tracks.push_back(make_test_track(
                200 + i,
                120,
                gt_pose.inverse_transform_point(single_rail_landmarks[i].position),
                utils::ConeColor::Blue
            ));
        }

        const loop_closure::LoopClosureResult res = closer.evaluate(
            tracks,
            make_test_odom(120, drifted_pose),
            single_rail_landmarks
        );
        EXPECT_TRUE(res.status == loop_closure::LoopClosureStatus::RejectedDegenerateArrangement);
        EXPECT_TRUE(!res.is_verified());
        EXPECT_TRUE(!res.allow_inter_pass_reobservation);
    }

    // Case B: Periodic repeated-looking cone pattern (evenly spaced 4.0m Blue/Yellow gates along a straight).
    // Two distinct candidate poses (x = 0.0m and x = 4.0m) match the 4 observed cones with identical residual cost
    // and identical translation correction distance from drifted_pose at x = 2.0m.
    {
        closer.reset();
        const std::vector<mapping::GlobalLandmark> periodic_landmarks = {
            make_confirmed_landmark(1, utils::pos2d(4.0,  1.8), utils::ConeColor::Blue,   1, 4, 0.0),
            make_confirmed_landmark(2, utils::pos2d(4.0, -1.8), utils::ConeColor::Yellow, 1, 4, 0.0),
            make_confirmed_landmark(3, utils::pos2d(8.0,  1.8), utils::ConeColor::Blue,   2, 5, 0.0),
            make_confirmed_landmark(4, utils::pos2d(8.0, -1.8), utils::ConeColor::Yellow, 2, 5, 0.0),
            make_confirmed_landmark(5, utils::pos2d(12.0, 1.8), utils::ConeColor::Blue,   3, 6, 0.0),
            make_confirmed_landmark(6, utils::pos2d(12.0,-1.8), utils::ConeColor::Yellow, 3, 6, 0.0)
        };

        // Vehicle observes a 2-gate window at local x = 4.0m and x = 8.0m.
        const std::vector<tracking::ConeTrack> periodic_tracks = {
            make_test_track(301, 130, utils::pos2d(4.0,  1.8), utils::ConeColor::Blue),
            make_test_track(302, 130, utils::pos2d(4.0, -1.8), utils::ConeColor::Yellow),
            make_test_track(303, 130, utils::pos2d(8.0,  1.8), utils::ConeColor::Blue),
            make_test_track(304, 130, utils::pos2d(8.0, -1.8), utils::ConeColor::Yellow)
        };

        const geometry::Pose2d midpoint_drifted_pose{
            .translation = utils::pos2d(2.0, 0.0),
            .yaw = utils::angle(0.0)
        };
        const loop_closure::LoopClosureResult res = closer.evaluate(
            periodic_tracks,
            make_test_odom(130, midpoint_drifted_pose),
            periodic_landmarks
        );
        EXPECT_TRUE(res.status == loop_closure::LoopClosureStatus::RejectedAmbiguousPattern);
        EXPECT_TRUE(!res.is_verified());
        EXPECT_TRUE(!res.allow_inter_pass_reobservation);
        EXPECT_TRUE(res.diagnostics.distinct_candidates_count >= 2);
        EXPECT_TRUE(res.diagnostics.total_ambiguous_rejected >= 1);
    }

    // Case C: Proximity-only return to origin (0, 0, 0) where cone colors/positions do not match Pass 1.
    {
        closer.reset();
        const std::vector<mapping::GlobalLandmark> start_landmarks = {
            make_confirmed_landmark(1, utils::pos2d(4.0,  1.8), utils::ConeColor::Blue,   1, 4, 0.0),
            make_confirmed_landmark(2, utils::pos2d(4.2, -1.8), utils::ConeColor::Yellow, 1, 4, 0.0),
            make_confirmed_landmark(3, utils::pos2d(7.5,  2.0), utils::ConeColor::Blue,   2, 5, 0.0),
            make_confirmed_landmark(4, utils::pos2d(7.8, -1.6), utils::ConeColor::Yellow, 2, 5, 0.0)
        };

        // Colors swapped and geometry skewed -> must NOT trigger closure despite being at exact (0, 0, 0).
        const std::vector<tracking::ConeTrack> mismatched_tracks = {
            make_test_track(401, 140, utils::pos2d(4.0,  1.8), utils::ConeColor::Yellow),
            make_test_track(402, 140, utils::pos2d(4.2, -1.8), utils::ConeColor::Blue),
            make_test_track(403, 140, utils::pos2d(9.5,  3.1), utils::ConeColor::Yellow),
            make_test_track(404, 140, utils::pos2d(9.8, -3.0), utils::ConeColor::Blue)
        };

        const loop_closure::LoopClosureResult res = closer.evaluate(
            mismatched_tracks,
            make_test_odom(140, geometry::Pose2d::identity()),
            start_landmarks
        );
        EXPECT_TRUE(!res.is_verified());
        EXPECT_TRUE(!res.closure_triggered_this_frame);
        EXPECT_TRUE(!res.diagnostics.lap_completed);
    }
}

// 3. Verifies non-double-counted closure reobservations, full trajectory + map reoptimization,
// before/after LoopClosureCorrectionSnapshot accuracy, and UI SlamSnapshot publication.
void test_closed_loop_reoptimization_and_before_after_correction_snapshot() {
    const camera::CameraCalibration cal = make_test_calibration();
    mapping::GlobalConeMap global_map(cal);
    loop_closure::LoopCloser loop_closer;

    estimator::SlamBackendConfig backend_cfg;
    backend_cfg.cadence.optimize_every_n_frames = 3;
    backend_cfg.backbone.planar_arc_lateral_sigma = utils::length(0.0);
    backend_cfg.backbone.constant_velocity_lon_sigma = utils::length(0.0);
    backend_cfg.backbone.mode = estimator::BackboneMode::DifferentialBackbone;
    estimator::SlamBackend backend(backend_cfg);

    // Ground-truth start-zone landmarks (non-periodic spacing on left/right track boundaries).
    const std::vector<std::pair<utils::Position2d, utils::ConeColor>> gt_start_cones = {
        {utils::pos2d(4.0,  1.8), utils::ConeColor::Blue},
        {utils::pos2d(4.2, -1.8), utils::ConeColor::Yellow},
        {utils::pos2d(7.4,  1.9), utils::ConeColor::Blue},
        {utils::pos2d(7.7, -1.7), utils::ConeColor::Yellow},
        {utils::pos2d(11.6, 2.1), utils::ConeColor::Blue},
        {utils::pos2d(12.0,-1.5), utils::ConeColor::Yellow}
    };

    std::vector<odometry::TrajectoryNode> raw_traj;
    auto push_odom = [&](uint64_t frame_idx,
                         const geometry::Pose2d& pose,
                         double trans_var,
                         double yaw_var) {
        const geometry::Pose2d rel = raw_traj.empty()
            ? geometry::Pose2d::identity()
            : geometry::Pose2d::between(raw_traj.back().world_from_vehicle, pose);
        const Eigen::Matrix3d step_cov_mat =
            Eigen::Vector3d(trans_var, trans_var, yaw_var).asDiagonal();
        const geometry::LocalPoseCovariance3d step_cov{step_cov_mat};
        const geometry::WorldPoseCovariance3d pose_cov = raw_traj.empty()
            ? geometry::WorldPoseCovariance3d{step_cov_mat}
            : (raw_traj.back().pose_covariance + geometry::WorldPoseCovariance3d{step_cov_mat});
        odometry::TrajectoryNode node{
            .pose_id = utils::PoseId{frame_idx},
            .frame_index = utils::FrameIndex{frame_idx},
            .timestamp = utils::duration(static_cast<double>(frame_idx) * 0.04),
            .world_from_vehicle = pose,
            .pose_covariance = pose_cov,
            .relative_motion = rel,
            .relative_covariance = step_cov,
            .pose_observable = true,
            .inlier_count = 4
        };
        raw_traj.push_back(node);
        return odometry::OdometryResult{
            .frame_index = utils::FrameIndex{frame_idx},
            .timestamp = node.timestamp,
            .estimator_state = odometry::EstimatorState::Tracking,
            .scale_observability = odometry::ScaleObservability::Approximate,
            .pose_observable = true,
            .current_pose = pose,
            .current_pose_covariance = pose_cov,
            .smoothed_speed = utils::speed(6.0),
            .smoothed_yaw_rate = utils::angularSpeed(0.0),
            .latest_node = node
        };
    };

    // Pass 1 (frames 1..5): Car drives through the start zone and confirms all 6 start cones.
    for (uint64_t f = 1; f <= 5; ++f) {
        const geometry::Pose2d gt_pose{
            .translation = utils::pos2d(0.7 * static_cast<double>(f - 1), 0.0),
            .yaw = utils::angle(0.0)
        };
        const odometry::OdometryResult raw_odom = push_odom(f, gt_pose, 1.0e-4, 1.0e-5);
        const odometry::OdometryResult pred_odom = backend.predict_odometry(raw_odom);

        std::vector<tracking::ConeTrack> tracks;
        for (size_t i = 0; i < gt_start_cones.size(); ++i) {
            tracks.push_back(make_test_track(
                i + 1,
                f,
                gt_pose.inverse_transform_point(gt_start_cones[i].first),
                gt_start_cones[i].second,
                0.01
            ));
        }

        const loop_closure::MapLoopClosureStepResult mres =
            loop_closure::step_map_with_loop_closure(global_map, loop_closer, tracks, pred_odom);
        const estimator::SlamBackendResult sres =
            backend.update(raw_traj, global_map.landmarks(), mres.loop_closure);
        if (sres.diagnostics.optimized_this_frame) {
            global_map.sync_optimized_landmarks(sres.optimized_landmarks, sres.optimized_trajectory);
        }
    }
    EXPECT_TRUE(global_map.landmarks().size() == 6);

    // Traverse an oval loop (frames 6..109) reaching >14m excursion and >35m arc length,
    // while accumulating (-1.85m, +0.95m) of translational drift and +4.0 deg yaw drift.
    constexpr uint64_t loop_start_f = 6;
    constexpr uint64_t loop_end_f = 109;
    for (uint64_t f = loop_start_f; f <= loop_end_f; ++f) {
        const double progress =
            static_cast<double>(f - loop_start_f + 1) /
            static_cast<double>(loop_end_f - loop_start_f + 1);
        const double theta = 2.0 * std::numbers::pi * progress;
        // Closed oval that starts at (2.8, 0), reaches x ~ 16m, y ~ 12m, and returns to (0, 0) plus drift.
        const double true_x = 2.8 * (1.0 - progress) + 12.0 * std::sin(theta);
        const double true_y = 7.5 * (1.0 - std::cos(theta));
        const geometry::Pose2d drifted_pose{
            .translation = utils::pos2d(
                true_x - 1.85 * progress,
                true_y + 0.95 * progress
            ),
            .yaw = utils::degAngle(4.0 * progress)
        };
        const odometry::OdometryResult raw_odom = push_odom(f, drifted_pose, 0.025, 4.0e-4);
        const odometry::OdometryResult pred_odom = backend.predict_odometry(raw_odom);
        const loop_closure::MapLoopClosureStepResult mres =
            loop_closure::step_map_with_loop_closure(global_map, loop_closer, {}, pred_odom);
        const estimator::SlamBackendResult sres =
            backend.update(raw_traj, global_map.landmarks(), mres.loop_closure);
        if (sres.diagnostics.optimized_this_frame) {
            global_map.sync_optimized_landmarks(sres.optimized_landmarks, sres.optimized_trajectory);
        }
    }

    // Frames 110..112: Vehicle returns to start straight (x = 0.0 .. 1.4, y = 0.0, yaw = 0.0)
    // and reobserves the 6 start-zone landmarks under new TrackIds.
    loop_closure::MapLoopClosureStepResult final_map_res{};
    estimator::SlamBackendResult final_slam_res{};
    geometry::Pose2d final_gt_pose{};

    for (uint64_t f = 110; f <= 112; ++f) {
        final_gt_pose = geometry::Pose2d{
            .translation = utils::pos2d(0.7 * static_cast<double>(f - 110), 0.0),
            .yaw = utils::angle(0.0)
        };
        const geometry::Pose2d drifted_pose{
            .translation = utils::pos2d(
                -1.85 + 0.7 * static_cast<double>(f - 110),
                0.95
            ),
            .yaw = utils::degAngle(4.0)
        };
        const odometry::OdometryResult raw_odom = push_odom(f, drifted_pose, 0.005, 1.0e-4);
        const odometry::OdometryResult pred_odom = backend.predict_odometry(raw_odom);

        std::vector<tracking::ConeTrack> return_tracks;
        for (size_t i = 0; i < gt_start_cones.size(); ++i) {
            return_tracks.push_back(make_test_track(
                50 + i,
                f,
                final_gt_pose.inverse_transform_point(gt_start_cones[i].first),
                gt_start_cones[i].second,
                0.03
            ));
        }

        final_map_res = loop_closure::step_map_with_loop_closure(
            global_map,
            loop_closer,
            return_tracks,
            pred_odom
        );
        final_slam_res = backend.update(
            raw_traj,
            global_map.landmarks(),
            final_map_res.loop_closure
        );
        if (final_slam_res.diagnostics.optimized_this_frame) {
            global_map.sync_optimized_landmarks(
                final_slam_res.optimized_landmarks,
                final_slam_res.optimized_trajectory
            );
        }
    }

    // Verify LoopCloser verified the closure, created zero duplicate landmarks, and detected lap completion.
    EXPECT_TRUE(final_map_res.loop_closure.is_verified());
    EXPECT_TRUE(global_map.landmarks().size() == 6);
    EXPECT_TRUE(final_map_res.map.diagnostics.new_landmarks_count == 0);
    EXPECT_TRUE(final_map_res.loop_closure.diagnostics.lap_completed);
    EXPECT_TRUE(final_map_res.loop_closure.diagnostics.completed_lap_count == 1);
    EXPECT_TRUE(final_map_res.loop_closure.diagnostics.start_zone_matches == 6);

    // Verify no duplicate observations per (pose_id, landmark_id) exist in the factor graph.
    for (const mapping::GlobalLandmark& lm : global_map.landmarks()) {
        std::unordered_set<utils::PoseId> unique_poses;
        for (const mapping::LandmarkObservationRecord& rec : lm.observation_history) {
            EXPECT_TRUE(unique_poses.insert(rec.pose_id).second);
        }
    }

    // Verify closed-loop reoptimization snapped the return pose back to ground truth and populated before/after snapshot.
    const double open_loop_err_m = utils::siValue(
        utils::distance(raw_traj.back().world_from_vehicle.translation, final_gt_pose.translation)
    );
    const double closed_loop_err_m = utils::siValue(
        utils::distance(final_slam_res.current_pose.translation, final_gt_pose.translation)
    );
    EXPECT_TRUE(open_loop_err_m > 2.0);
    EXPECT_TRUE(closed_loop_err_m < 0.20);
    EXPECT_TRUE(final_slam_res.closure_correction->has_correction);
    EXPECT_TRUE(final_slam_res.closure_correction->pose_translation_correction > utils::length(1.8));
    EXPECT_TRUE(
        final_slam_res.closure_correction->before_trajectory_positions.size() ==
        final_slam_res.closure_correction->after_trajectory_positions.size()
    );

    // Verify predict_odometry synchronizes latest_node->world_from_vehicle and UI SlamSnapshot carries closure state.
    odometry::OdometryResult next_raw_odom = make_test_odom(
        113,
        raw_traj.back().world_from_vehicle
    );
    if (next_raw_odom.latest_node.has_value()) {
        next_raw_odom.latest_node->relative_motion =
            geometry::Pose2d{.translation = utils::pos2d(0.5, 0.0), .yaw = utils::angle(0.0)};
    }
    const odometry::OdometryResult next_pred_odom = backend.predict_odometry(next_raw_odom);
    EXPECT_TRUE(next_pred_odom.latest_node.has_value());
    if (next_pred_odom.latest_node.has_value()) {
        EXPECT_NEAR(
            utils::siValue(utils::distance(
                next_pred_odom.latest_node->world_from_vehicle.translation,
                next_pred_odom.current_pose.translation
            )),
            0.0,
            1.0e-12
        );
    }

    const ui::SlamFrameData snap = pipeline::build_slam_frame_data(
        112,
        backend.predict_odometry(make_test_odom(112, final_slam_res.current_pose)),
        {},
        global_map.landmarks(),
        final_map_res.map,
        final_map_res.loop_closure,
        final_slam_res,
        raw_traj
    );
    EXPECT_TRUE(snap.telemetry.total_closures_verified >= 1);
    EXPECT_TRUE(snap.telemetry.lap_completed);
    EXPECT_TRUE(snap.closure_correction->has_correction);
}

// 4. Verifies that lap completion requires BOTH full excursion away from the start zone AND verified
// correspondences with start-zone landmarks (never proximity alone).
void test_verified_lap_completion_requires_excursion_and_correspondence() {
    const std::vector<mapping::GlobalLandmark> start_landmarks = {
        make_confirmed_landmark(1, utils::pos2d(4.0,  1.8), utils::ConeColor::Blue,   1, 4, 0.0),
        make_confirmed_landmark(2, utils::pos2d(4.2, -1.8), utils::ConeColor::Yellow, 1, 4, 0.0),
        make_confirmed_landmark(3, utils::pos2d(7.5,  2.0), utils::ConeColor::Blue,   2, 5, 0.0),
        make_confirmed_landmark(4, utils::pos2d(7.8, -1.6), utils::ConeColor::Yellow, 2, 5, 0.0)
    };

    const std::vector<mapping::FrameLandmarkAssociation> verified_assocs = {
        mapping::FrameLandmarkAssociation{
            .track_id = utils::TrackId{10},
            .detection_id = utils::DetectionId{10},
            .landmark_id = utils::LandmarkId{1},
            .outcome = mapping::LandmarkAssociationOutcome::MatchedExisting,
            .mahalanobis_distance = 0.3
        },
        mapping::FrameLandmarkAssociation{
            .track_id = utils::TrackId{11},
            .detection_id = utils::DetectionId{11},
            .landmark_id = utils::LandmarkId{2},
            .outcome = mapping::LandmarkAssociationOutcome::MatchedExisting,
            .mahalanobis_distance = 0.3
        }
    };

    // Case A: Lingering near start zone without departing (>8m excursion) must NOT complete a lap.
    {
        loop_closure::LoopCloser closer;
        loop_closure::LoopClosureResult res{};
        for (uint64_t f = 1; f <= 120; ++f) {
            const geometry::Pose2d near_pose{
                .translation = utils::pos2d(2.0 * std::sin(0.1 * static_cast<double>(f)), 0.0),
                .yaw = utils::angle(0.0)
            };
            closer.update_post_association(
                f,
                near_pose,
                start_landmarks,
                verified_assocs,
                res
            );
        }
        EXPECT_TRUE(!res.diagnostics.lap_completed);
        EXPECT_TRUE(res.diagnostics.completed_lap_count == 0);
    }

    // Case B: Full excursion (>12m away, >25m arc length) returning to (0, 0, 0) with ZERO start-zone landmark
    // correspondences must NOT complete a lap (rejects proximity-only lap completion).
    {
        loop_closure::LoopCloser closer;
        loop_closure::LoopClosureResult res{};
        for (uint64_t f = 1; f <= 120; ++f) {
            const double t = static_cast<double>(f - 1) / 119.0;
            const double theta = 2.0 * std::numbers::pi * t;
            const geometry::Pose2d loop_pose{
                .translation = utils::pos2d(7.0 * std::sin(theta), 6.0 * (1.0 - std::cos(theta))),
                .yaw = utils::angle(0.0)
            };
            closer.update_post_association(
                f,
                loop_pose,
                start_landmarks,
                {},
                res
            );
        }
        EXPECT_TRUE(!res.diagnostics.lap_completed);
        EXPECT_TRUE(res.diagnostics.completed_lap_count == 0);

        // Now provide verified start-zone landmark correspondences at frame 121 -> lap completes!
        closer.update_post_association(
            121,
            geometry::Pose2d::identity(),
            start_landmarks,
            verified_assocs,
            res
        );
        EXPECT_TRUE(res.diagnostics.lap_completed);
        EXPECT_TRUE(res.diagnostics.lap_completed_this_frame);
        EXPECT_TRUE(res.diagnostics.completed_lap_count == 1);
        EXPECT_TRUE(res.diagnostics.first_lap_completion_frame.has_value());
        if (res.diagnostics.first_lap_completion_frame.has_value()) {
            EXPECT_TRUE(*res.diagnostics.first_lap_completion_frame == 121);
        }
    }
}

// 5. Verifies post-lap map anchoring, sliding-window isolation on relocalization snaps, and
// snapshot preservation: after Lap 1 closes, subsequent Verified relocalizations must NOT trigger
// unanchored full-graph solves, must NOT warp converged Lap-1 landmarks, must cleanly break the
// sliding window so drifted pre-reloc poses cannot pull the relocalized pose off-track, and must
// preserve the Lap-1 closure correction snapshot.
void test_post_lap_map_anchoring_and_sliding_window_relocalization() {
    const std::vector<std::pair<utils::Position2d, utils::ConeColor>> gt_start_cones = {
        {utils::pos2d(3.5,  1.8), utils::ConeColor::Blue},
        {utils::pos2d(3.8, -1.9), utils::ConeColor::Yellow},
        {utils::pos2d(6.8,  2.1), utils::ConeColor::Blue},
        {utils::pos2d(7.3, -1.6), utils::ConeColor::Yellow},
        {utils::pos2d(10.3, 2.5), utils::ConeColor::Blue},
        {utils::pos2d(10.9,-1.1), utils::ConeColor::Yellow}
    };

    const camera::CameraCalibration cal = make_test_calibration();
    mapping::GlobalConeMap global_map(cal);
    loop_closure::LoopCloser loop_closer;
    const estimator::SlamBackendConfig backend_cfg{};
    estimator::SlamBackend backend(backend_cfg);

    std::vector<odometry::TrajectoryNode> raw_traj;
    auto push_odom = [&](uint64_t frame_idx,
                         const geometry::Pose2d& raw_pose,
                         double trans_var,
                         double yaw_var) {
        odometry::OdometryResult ores = make_test_odom(frame_idx, raw_pose);
        if (!raw_traj.empty() && ores.latest_node.has_value()) {
            ores.latest_node->relative_motion = geometry::Pose2d::between(
                raw_traj.back().world_from_vehicle,
                raw_pose
            );
            Eigen::Matrix3d rel_cov = Eigen::Matrix3d::Zero();
            rel_cov(0, 0) = trans_var;
            rel_cov(1, 1) = trans_var;
            rel_cov(2, 2) = yaw_var;
            ores.latest_node->relative_covariance = geometry::LocalPoseCovariance3d{rel_cov};
        }
        raw_traj.push_back(*ores.latest_node);
        return ores;
    };

    // Frames 1..5: Build Pass-1 start-zone confirmed landmarks.
    for (uint64_t f = 1; f <= 5; ++f) {
        const geometry::Pose2d gt_pose{
            .translation = utils::pos2d(0.7 * static_cast<double>(f - 1), 0.0),
            .yaw = utils::angle(0.0)
        };
        const odometry::OdometryResult raw_odom = push_odom(f, gt_pose, 1.0e-4, 1.0e-5);
        const odometry::OdometryResult pred_odom = backend.predict_odometry(raw_odom);
        std::vector<tracking::ConeTrack> tracks;
        for (size_t i = 0; i < gt_start_cones.size(); ++i) {
            tracks.push_back(make_test_track(
                1 + i,
                f,
                gt_pose.inverse_transform_point(gt_start_cones[i].first),
                gt_start_cones[i].second,
                0.015
            ));
        }
        const loop_closure::MapLoopClosureStepResult mres =
            loop_closure::step_map_with_loop_closure(global_map, loop_closer, tracks, pred_odom);
        const estimator::SlamBackendResult sres =
            backend.update(raw_traj, global_map.landmarks(), mres.loop_closure);
        if (sres.diagnostics.optimized_this_frame) {
            global_map.sync_optimized_landmarks(sres.optimized_landmarks, sres.optimized_trajectory);
        }
    }

    // Frames 6..109: Drive an excursion loop with accumulating drift.
    for (uint64_t f = 6; f <= 109; ++f) {
        const double progress = static_cast<double>(f - 5) / 104.0;
        const double theta = 2.0 * std::numbers::pi * progress;
        const double true_x = 2.8 * (1.0 - progress) + 12.0 * std::sin(theta);
        const double true_y = 7.5 * (1.0 - std::cos(theta));
        const geometry::Pose2d drifted_pose{
            .translation = utils::pos2d(true_x - 2.1 * progress, true_y + 1.1 * progress),
            .yaw = utils::degAngle(4.5 * progress)
        };
        const odometry::OdometryResult raw_odom = push_odom(f, drifted_pose, 0.025, 4.0e-4);
        const odometry::OdometryResult pred_odom = backend.predict_odometry(raw_odom);
        const loop_closure::MapLoopClosureStepResult mres =
            loop_closure::step_map_with_loop_closure(global_map, loop_closer, {}, pred_odom);
        const estimator::SlamBackendResult sres =
            backend.update(raw_traj, global_map.landmarks(), mres.loop_closure);
        if (sres.diagnostics.optimized_this_frame) {
            global_map.sync_optimized_landmarks(sres.optimized_landmarks, sres.optimized_trajectory);
        }
    }

    // Frames 110..112: Complete Lap 1 via verified closure.
    estimator::SlamBackendResult lap1_slam_res{};
    for (uint64_t f = 110; f <= 112; ++f) {
        const geometry::Pose2d gt_pose{
            .translation = utils::pos2d(0.6 * static_cast<double>(f - 110), 0.0),
            .yaw = utils::angle(0.0)
        };
        const geometry::Pose2d drifted_pose{
            .translation = utils::pos2d(-2.1 + 0.6 * static_cast<double>(f - 110), 1.1),
            .yaw = utils::degAngle(4.5)
        };
        const odometry::OdometryResult raw_odom = push_odom(f, drifted_pose, 0.005, 1.0e-4);
        const odometry::OdometryResult pred_odom = backend.predict_odometry(raw_odom);
        std::vector<tracking::ConeTrack> tracks;
        for (size_t i = 0; i < gt_start_cones.size(); ++i) {
            tracks.push_back(make_test_track(
                50 + i,
                f,
                gt_pose.inverse_transform_point(gt_start_cones[i].first),
                gt_start_cones[i].second,
                0.015
            ));
        }
        const loop_closure::MapLoopClosureStepResult mres =
            loop_closure::step_map_with_loop_closure(global_map, loop_closer, tracks, pred_odom);
        lap1_slam_res = backend.update(raw_traj, global_map.landmarks(), mres.loop_closure);
        if (lap1_slam_res.diagnostics.optimized_this_frame) {
            global_map.sync_optimized_landmarks(
                lap1_slam_res.optimized_landmarks,
                lap1_slam_res.optimized_trajectory
            );
        }
    }

    EXPECT_TRUE(lap1_slam_res.closure_correction->has_correction);
    const utils::Length lap1_snapshot_trans =
        lap1_slam_res.closure_correction->pose_translation_correction;
    std::unordered_map<utils::LandmarkId, utils::Position2d> anchored_lap1_landmarks;
    for (const mapping::GlobalLandmark& lm : global_map.landmarks()) {
        if (lm.status == mapping::LandmarkStatus::Confirmed) {
            anchored_lap1_landmarks.emplace(lm.id, lm.position);
        }
    }
    EXPECT_TRUE(anchored_lap1_landmarks.size() == 6);

    // Frames 113..220: Drive Lap 2 blind so odometry drifts by ~3.5m / 6 deg, then relocalize
    // against the start-zone landmarks on frames 221..223.
    const size_t sliding_window_cap = backend_cfg.windowing.closed_loop_sliding_pose_window;
    const geometry::Pose2d lap2_raw_start = raw_traj.back().world_from_vehicle;
    for (uint64_t f = 113; f <= 220; ++f) {
        const double progress = static_cast<double>(f - 112) / 108.0;
        const double theta = 2.0 * std::numbers::pi * progress;
        const double true_x = 1.2 * (1.0 - progress) + 12.0 * std::sin(theta);
        const double true_y = 7.5 * (1.0 - std::cos(theta));
        const geometry::Pose2d lap2_raw{
            .translation = utils::pos2d(
                utils::siValue(lap2_raw_start.x()) - 1.2 + true_x - 3.5 * progress,
                utils::siValue(lap2_raw_start.y()) + true_y - 1.4 * progress
            ),
            .yaw = utils::angle(utils::siValue(lap2_raw_start.yaw) + utils::siValue(utils::degAngle(-6.0 * progress)))
        };
        const odometry::OdometryResult raw_odom = push_odom(f, lap2_raw, 0.025, 4.0e-4);
        const odometry::OdometryResult pred_odom = backend.predict_odometry(raw_odom);
        const loop_closure::MapLoopClosureStepResult mres =
            loop_closure::step_map_with_loop_closure(global_map, loop_closer, {}, pred_odom);
        const estimator::SlamBackendResult sres =
            backend.update(raw_traj, global_map.landmarks(), mres.loop_closure);
        if (sres.diagnostics.optimized_this_frame) {
            EXPECT_TRUE(sres.diagnostics.active_pose_variables <= sliding_window_cap);
            global_map.sync_optimized_landmarks(sres.optimized_landmarks, sres.optimized_trajectory);
        }
    }

    estimator::SlamBackendResult lap2_reloc_res{};
    geometry::Pose2d lap2_final_gt{};
    const geometry::Pose2d lap2_return_raw_base = raw_traj.back().world_from_vehicle;
    for (uint64_t f = 221; f <= 223; ++f) {
        lap2_final_gt = geometry::Pose2d{
            .translation = utils::pos2d(0.6 * static_cast<double>(f - 221), 0.0),
            .yaw = utils::angle(0.0)
        };
        const geometry::Pose2d lap2_drifted_raw = lap2_return_raw_base.compose(geometry::Pose2d{
            .translation = utils::pos2d(0.6 * static_cast<double>(f - 221), 0.0),
            .yaw = utils::angle(0.0)
        });
        const odometry::OdometryResult raw_odom = push_odom(f, lap2_drifted_raw, 0.005, 1.0e-4);
        const odometry::OdometryResult pred_odom = backend.predict_odometry(raw_odom);
        std::vector<tracking::ConeTrack> tracks;
        for (size_t i = 0; i < gt_start_cones.size(); ++i) {
            tracks.push_back(make_test_track(
                150 + i,
                f,
                lap2_final_gt.inverse_transform_point(gt_start_cones[i].first),
                gt_start_cones[i].second,
                0.015
            ));
        }
        const loop_closure::MapLoopClosureStepResult mres =
            loop_closure::step_map_with_loop_closure(global_map, loop_closer, tracks, pred_odom);
        lap2_reloc_res = backend.update(raw_traj, global_map.landmarks(), mres.loop_closure);
        if (lap2_reloc_res.diagnostics.optimized_this_frame) {
            // Post-lap relocalization must remain inside the bounded sliding window (never full graph).
            EXPECT_TRUE(lap2_reloc_res.diagnostics.active_pose_variables <= sliding_window_cap);
            global_map.sync_optimized_landmarks(
                lap2_reloc_res.optimized_landmarks,
                lap2_reloc_res.optimized_trajectory
            );
        }
    }

    // Relocalized vehicle pose must snap cleanly onto the track without drift pullback.
    const double reloc_err_m = utils::siValue(
        utils::distance(lap2_reloc_res.current_pose.translation, lap2_final_gt.translation)
    );
    EXPECT_TRUE(reloc_err_m < 0.15);

    // Converged Lap-1 landmarks must remain tightly anchored (< 0.08 m shift) and zero duplicates added.
    EXPECT_TRUE(global_map.landmarks().size() == 6);
    for (const mapping::GlobalLandmark& lm : global_map.landmarks()) {
        const auto it = anchored_lap1_landmarks.find(lm.id);
        EXPECT_TRUE(it != anchored_lap1_landmarks.end());
        if (it != anchored_lap1_landmarks.end()) {
            const double shift_m = utils::siValue(utils::distance(lm.position, it->second));
            EXPECT_TRUE(shift_m < 0.08);
        }
    }

    // Lap-1 closure correction snapshot must not be overwritten by Lap-2 relocalization.
    EXPECT_NEAR(
        utils::siValue(lap2_reloc_res.closure_correction->pose_translation_correction),
        utils::siValue(lap1_snapshot_trans),
        1.0e-9
    );
}

// 6. Verifies that GlobalConeMap honors LoopCloser-verified inter-pass handoffs even when
// pre-closure drift exceeds max_continuity_association_distance (3.2m), and refuses to spawn
// duplicate landmarks after lap completion when localization is not actively verified.
void test_verified_closure_handoff_under_large_drift_and_post_lap_map_protection() {
    const std::vector<std::pair<utils::Position2d, utils::ConeColor>> gt_cones = {
        {utils::pos2d(3.5,  1.8), utils::ConeColor::Blue},
        {utils::pos2d(3.8, -1.9), utils::ConeColor::Yellow},
        {utils::pos2d(6.8,  2.1), utils::ConeColor::Blue},
        {utils::pos2d(7.3, -1.6), utils::ConeColor::Yellow},
        {utils::pos2d(10.3, 2.5), utils::ConeColor::Blue},
        {utils::pos2d(10.9,-1.1), utils::ConeColor::Yellow}
    };

    const camera::CameraCalibration cal = make_test_calibration();
    mapping::GlobalConeMap global_map(cal);
    loop_closure::LoopCloser loop_closer;

    // Frames 1..5: Build Pass-1 confirmed landmarks.
    for (uint64_t f = 1; f <= 5; ++f) {
        const geometry::Pose2d pose{
            .translation = utils::pos2d(0.7 * static_cast<double>(f - 1), 0.0),
            .yaw = utils::angle(0.0)
        };
        std::vector<tracking::ConeTrack> tracks;
        for (size_t i = 0; i < gt_cones.size(); ++i) {
            tracks.push_back(make_test_track(
                1 + i,
                f,
                pose.inverse_transform_point(gt_cones[i].first),
                gt_cones[i].second,
                0.015
            ));
        }
        (void)loop_closure::step_map_with_loop_closure(
            global_map,
            loop_closer,
            tracks,
            make_test_odom(f, pose)
        );
    }
    EXPECT_TRUE(global_map.landmarks().size() == 6);

    // Frames 6..109: Excursion loop accumulating 4.5m drift (> 3.2m continuity handoff cap).
    for (uint64_t f = 6; f <= 109; ++f) {
        const double progress = static_cast<double>(f - 5) / 105.0;
        const double theta = 2.0 * std::numbers::pi * progress;
        const geometry::Pose2d pose{
            .translation = utils::pos2d(
                1.6 + 8.0 * std::sin(theta) + 4.5 * progress,
                6.5 * (1.0 - std::cos(theta)) - 0.8 * progress
            ),
            .yaw = utils::angle(0.0)
        };
        (void)loop_closure::step_map_with_loop_closure(
            global_map,
            loop_closer,
            {},
            make_test_odom(f, pose)
        );
    }

    // Frame 110: Before closure verifies (only 3 cones visible), the drifted pose spawns
    // temporary duplicate tentative landmarks ~4.6m away from the Pass-1 landmarks.
    const geometry::Pose2d gt_return_110{
        .translation = utils::pos2d(0.0, 0.0),
        .yaw = utils::angle(0.0)
    };
    const geometry::Pose2d drifted_return_110{
        .translation = utils::pos2d(4.5, -0.8),
        .yaw = utils::angle(0.0)
    };
    {
        std::vector<tracking::ConeTrack> partial_tracks;
        for (size_t i = 0; i < 3; ++i) {
            partial_tracks.push_back(make_test_track(
                50 + i,
                110,
                gt_return_110.inverse_transform_point(gt_cones[i].first),
                gt_cones[i].second,
                0.02
            ));
        }
        (void)loop_closure::step_map_with_loop_closure(
            global_map,
            loop_closer,
            partial_tracks,
            make_test_odom(110, drifted_return_110)
        );
    }

    // Frame 111: All 6 cones are visible with the same TrackIds (50..52) that already spawned
    // drifted duplicates 4.6m away. LoopCloser verifies the 4.6m closure, and GlobalConeMap MUST
    // hand off those tracks onto the Pass-1 landmarks instead of rejecting them as out-of-range!
    const geometry::Pose2d gt_return_111{
        .translation = utils::pos2d(0.5, 0.0),
        .yaw = utils::angle(0.0)
    };
    const geometry::Pose2d drifted_return_111{
        .translation = utils::pos2d(5.0, -0.8),
        .yaw = utils::angle(0.0)
    };
    std::vector<tracking::ConeTrack> full_return_tracks;
    for (size_t i = 0; i < gt_cones.size(); ++i) {
        full_return_tracks.push_back(make_test_track(
            50 + i,
            111,
            gt_return_111.inverse_transform_point(gt_cones[i].first),
            gt_cones[i].second,
            0.02
        ));
    }
    const loop_closure::MapLoopClosureStepResult handoff_res =
        loop_closure::step_map_with_loop_closure(
            global_map,
            loop_closer,
            full_return_tracks,
            make_test_odom(111, drifted_return_111)
        );
    EXPECT_TRUE(handoff_res.loop_closure.status == loop_closure::LoopClosureStatus::Verified);
    EXPECT_TRUE(handoff_res.map.diagnostics.matched_count == 6);
    EXPECT_TRUE(handoff_res.map.diagnostics.ambiguous_count == 0);
    EXPECT_TRUE(handoff_res.loop_closure.diagnostics.lap_completed);

    // Part B: After lap completion, feed unlocalized frames far off-track (no active verified
    // inter-pass correspondences). GlobalConeMap must refuse to spawn ANY new duplicate landmarks.
    const size_t landmarks_before_lost = global_map.landmarks().size();
    for (uint64_t f = 112; f <= 175; ++f) {
        const geometry::Pose2d lost_pose{
            .translation = utils::pos2d(60.0 + 0.5 * static_cast<double>(f - 112), -45.0),
            .yaw = utils::degAngle(140.0)
        };
        std::vector<tracking::ConeTrack> bogus_tracks = {
            make_test_track(300, f, utils::pos2d(4.0,  1.8), utils::ConeColor::Blue,   0.02),
            make_test_track(301, f, utils::pos2d(4.5, -1.8), utils::ConeColor::Yellow, 0.02),
            make_test_track(302, f, utils::pos2d(8.0,  2.0), utils::ConeColor::Blue,   0.02)
        };
        const loop_closure::MapLoopClosureStepResult lost_res =
            loop_closure::step_map_with_loop_closure(
                global_map,
                loop_closer,
                bogus_tracks,
                make_test_odom(f, lost_pose)
            );
        EXPECT_TRUE(lost_res.map.diagnostics.new_landmarks_count == 0);
    }
    EXPECT_TRUE(global_map.landmarks().size() == landmarks_before_lost);
}

// 7. Verifies pose-prior-free global map relocalization after lap completion and genuine
// tracking loss: requires multi-frame / multi-meter consistency (no single-frame false snaps)
// and recovers an arbitrary 30m / 135 deg kidnapped-robot error to < 0.10 m and < 1.0 deg.
void test_global_map_relocalization_recovers_from_arbitrary_pose_loss() {
    // Construct a distinct 14-cone curved corridor map across Pass 1 (frames 1..20).
    std::vector<mapping::GlobalLandmark> map_landmarks;
    const std::vector<double> arc_x = {4.0, 7.6, 11.8, 15.2, 19.6, 23.1, 27.9};
    uint64_t next_id = 1;
    for (size_t i = 0; i < arc_x.size(); ++i) {
        const double s = arc_x[i];
        // Distinct non-periodic curve so each section has unique inter-cone geometry
        // while keeping visible ahead-cones within max_verification_heading_diff (20 deg).
        const double cy = 0.008 * s * s - 0.05 * s;
        const double dy_ds = 0.016 * s - 0.05;
        const double yaw_rad = std::atan(dy_ds);
        const Eigen::Vector2d normal(-std::sin(yaw_rad), std::cos(yaw_rad));
        const double half_w = 1.9 + 0.22 * std::sin(static_cast<double>(i) * 1.1);
        const Eigen::Vector2d center(s, cy);

        const uint64_t created_f = 1 + static_cast<uint64_t>(i);
        map_landmarks.push_back(make_confirmed_landmark(
            next_id++,
            utils::pos2d(center + half_w * normal),
            utils::ConeColor::Blue,
            created_f,
            created_f + 3,
            yaw_rad
        ));
        map_landmarks.push_back(make_confirmed_landmark(
            next_id++,
            utils::pos2d(center - half_w * normal),
            utils::ConeColor::Yellow,
            created_f,
            created_f + 3,
            yaw_rad
        ));
    }

    loop_closure::LoopCloser closer;

    // Complete Lap 1 via excursion + start-zone correspondences on frames 1..121.
    loop_closure::LoopClosureResult lap_res{};
    for (uint64_t f = 1; f <= 120; ++f) {
        const double t = static_cast<double>(f - 1) / 119.0;
        const double theta = 2.0 * std::numbers::pi * t;
        const geometry::Pose2d loop_pose{
            .translation = utils::pos2d(7.0 * std::sin(theta), 6.0 * (1.0 - std::cos(theta))),
            .yaw = utils::angle(0.0)
        };
        closer.update_post_association(f, loop_pose, map_landmarks, {}, lap_res);
    }
    const std::vector<mapping::FrameLandmarkAssociation> start_assocs = {
        mapping::FrameLandmarkAssociation{
            .track_id = utils::TrackId{900},
            .detection_id = utils::DetectionId{900},
            .landmark_id = utils::LandmarkId{1},
            .outcome = mapping::LandmarkAssociationOutcome::MatchedExisting,
            .mahalanobis_distance = 0.2
        },
        mapping::FrameLandmarkAssociation{
            .track_id = utils::TrackId{901},
            .detection_id = utils::DetectionId{901},
            .landmark_id = utils::LandmarkId{2},
            .outcome = mapping::LandmarkAssociationOutcome::MatchedExisting,
            .mahalanobis_distance = 0.2
        }
    };
    closer.update_post_association(
        121,
        geometry::Pose2d::identity(),
        map_landmarks,
        start_assocs,
        lap_res
    );
    EXPECT_TRUE(closer.has_completed_lap());
    EXPECT_TRUE(closer.completed_lap_count() == 1);

    // Advance past closed_loop_hold_frames (121 + 45 = 166) so the car is genuinely lost (!in_closed_loop).
    // Inject a massive kidnapped-robot error (+30m, -25m, +135 deg) while driving along s = 4..12m.
    const geometry::Pose2d kidnap_offset{
        .translation = utils::pos2d(30.0, -25.0),
        .yaw = utils::degAngle(135.0)
    };
    bool recovered = false;
    uint64_t recovery_frame = 0;
    geometry::Pose2d recovered_pose{};
    geometry::Pose2d recovery_gt_pose{};

    for (uint64_t step = 0; step < 12; ++step) {
        const uint64_t f = 200 + step;
        const double s = 3.5 + 0.65 * static_cast<double>(step);
        const double cy = 0.008 * s * s - 0.05 * s;
        const double yaw_rad = std::atan(0.016 * s - 0.05);
        const geometry::Pose2d gt_pose{
            .translation = utils::pos2d(s, cy),
            .yaw = utils::angle(yaw_rad)
        };
        const geometry::Pose2d kidnapped_pred_pose = kidnap_offset.compose(gt_pose);

        std::vector<tracking::ConeTrack> query_tracks;
        for (size_t i = 0; i < map_landmarks.size(); ++i) {
            const utils::Position2d loc =
                gt_pose.inverse_transform_point(map_landmarks[i].position);
            const double lx = utils::siValue(loc).x();
            const double r = utils::siValue(utils::norm(loc));
            if (lx > 1.5 && r <= 14.5) {
                query_tracks.push_back(make_test_track(
                    500 + i,
                    f,
                    loc,
                    map_landmarks[i].color,
                    0.015
                ));
            }
        }

        const loop_closure::LoopClosureResult res =
            closer.evaluate(query_tracks, make_test_odom(f, kidnapped_pred_pose), map_landmarks);
        if (step == 0) {
            // Single frame must NEVER trigger an unconfirmed global teleport!
            EXPECT_TRUE(!res.is_verified());
        }
        if (res.status == loop_closure::LoopClosureStatus::Verified) {
            recovered = true;
            recovery_frame = f;
            recovered_pose = res.aligned_odometry.current_pose;
            recovery_gt_pose = gt_pose;
            break;
        }
    }

    EXPECT_TRUE(recovered);
    EXPECT_TRUE(recovery_frame >= 203); // Required >= 2.0m travel & >= 3 consistent frames.
    if (recovered) {
        const double pos_err_m = utils::siValue(
            utils::distance(recovered_pose.translation, recovery_gt_pose.translation)
        );
        const double yaw_err_deg = std::abs(
            utils::degValue(geometry::wrap_angle(recovered_pose.yaw - recovery_gt_pose.yaw))
        );
        EXPECT_TRUE(pos_err_m < 0.10);
        EXPECT_TRUE(yaw_err_deg < 1.0);
    }
}

// 8. Verifies boundary partial-overlap ambiguity rejection, monocular cross-track 2-cone depth-noise
// yaw immunity, and full-constellation closed-loop yaw recovery under kinematic drift bounds.
void test_boundary_partial_overlap_ambiguity_and_degraded_phase2_yaw_recovery() {
    // Part A: Approaching a curved start-zone map boundary where 3 non-colinear outer-rail Pass-1
    // cones match the true pre-boundary pose with zero residual while 5 cones roughly match a +3.5m
    // forward-shifted alias with ~0.38m RMS. The lower-cost 3-cone full-DOF boundary fit must flag
    // RejectedAmbiguousPattern rather than snapping +3.5m ahead onto the shifted alias.
    {
        const std::vector<mapping::GlobalLandmark> boundary_landmarks = {
            make_confirmed_landmark(1, utils::pos2d(4.2, -1.85), utils::ConeColor::Blue,   1, 4, 0.0),
            make_confirmed_landmark(2, utils::pos2d(7.7, -1.45), utils::ConeColor::Blue,   2, 5, 0.0),
            make_confirmed_landmark(3, utils::pos2d(11.2, -0.60), utils::ConeColor::Blue,  3, 6, 0.0),
            make_confirmed_landmark(4, utils::pos2d(5.0,  1.85), utils::ConeColor::Yellow, 1, 4, 0.0),
            make_confirmed_landmark(5, utils::pos2d(6.8,  2.10), utils::ConeColor::Yellow, 2, 5, 0.0),
            make_confirmed_landmark(6, utils::pos2d(11.4, 2.45), utils::ConeColor::Yellow, 3, 6, 0.0)
        };

        // True pose is (-3.5, 0.0, 0.0), 3.5m before the start boundary; drifted odometry sits near (-1.5, 0.0, 0.0).
        const std::vector<tracking::ConeTrack> pre_boundary_tracks = {
            make_test_track(401, 130, utils::pos2d(7.7, -1.85), utils::ConeColor::Blue,   0.015),
            make_test_track(402, 130, utils::pos2d(11.2,-1.45), utils::ConeColor::Blue,   0.015),
            make_test_track(403, 130, utils::pos2d(14.7,-0.60), utils::ConeColor::Blue,   0.015),
            make_test_track(404, 130, utils::pos2d(4.2, -1.47), utils::ConeColor::Blue,   0.015),
            make_test_track(405, 130, utils::pos2d(5.0,  1.47), utils::ConeColor::Yellow, 0.015),
            make_test_track(406, 130, utils::pos2d(6.8,  1.72), utils::ConeColor::Yellow, 0.015),
            make_test_track(407, 130, utils::pos2d(11.4, 2.07), utils::ConeColor::Yellow, 0.015),
            make_test_track(408, 130, utils::pos2d(3.0,  1.20), utils::ConeColor::Yellow, 0.015)
        };
        const geometry::Pose2d drifted_pre_boundary{
            .translation = utils::pos2d(-1.5, 0.0),
            .yaw = utils::angle(0.0)
        };

        loop_closure::LoopCloser closer;
        const loop_closure::LoopClosureResult pre_res = closer.evaluate(
            pre_boundary_tracks,
            make_test_odom(130, drifted_pre_boundary),
            boundary_landmarks
        );
        EXPECT_TRUE(pre_res.status == loop_closure::LoopClosureStatus::RejectedAmbiguousPattern);
        EXPECT_TRUE(!pre_res.is_verified());

        // Once the vehicle advances inside the start boundary so all 6 Pass-1 landmarks are observed,
        // constellation verification succeeds unambiguously to < 0.02 m and < 0.2 deg.
        const geometry::Pose2d gt_inside{
            .translation = utils::pos2d(0.2, -0.05),
            .yaw = utils::degAngle(1.5)
        };
        const geometry::Pose2d drifted_inside{
            .translation = utils::pos2d(2.3, 0.40),
            .yaw = utils::degAngle(-3.0)
        };
        std::vector<tracking::ConeTrack> inside_tracks;
        for (size_t i = 0; i < boundary_landmarks.size(); ++i) {
            inside_tracks.push_back(make_test_track(
                450 + i,
                135,
                gt_inside.inverse_transform_point(boundary_landmarks[i].position),
                boundary_landmarks[i].color,
                0.015
            ));
        }
        const loop_closure::LoopClosureResult inside_res = closer.evaluate(
            inside_tracks,
            make_test_odom(135, drifted_inside),
            boundary_landmarks
        );
        EXPECT_TRUE(inside_res.status == loop_closure::LoopClosureStatus::Verified);
        EXPECT_TRUE(inside_res.is_verified());
        EXPECT_TRUE(
            utils::siValue(utils::distance(inside_res.aligned_odometry.current_pose.translation, gt_inside.translation)) < 0.02
        );
    }

    // Part B1: A 2-cone cross-track locked gate at the same forward depth (lon_spread_sq < 1.0 m^2)
    // with opposite +-0.28m monocular range errors (~8.85 deg apparent gate rotation) must NOT convert
    // range noise into bogus vehicle yaw or a ~1.4m lever-arm lateral swing.
    {
        loop_closure::LoopCloser closer;
        mapping::GlobalLandmark gate_left =
            make_confirmed_landmark(1, utils::pos2d(9.0,  1.8), utils::ConeColor::Blue,   1, 135, 0.0);
        mapping::GlobalLandmark gate_right =
            make_confirmed_landmark(2, utils::pos2d(9.0, -1.8), utils::ConeColor::Yellow, 1, 135, 0.0);
        gate_left.latest_track_id = utils::TrackId{601};
        gate_right.latest_track_id = utils::TrackId{602};
        std::vector<mapping::GlobalLandmark> gate_map = {
            gate_left,
            gate_right,
            make_confirmed_landmark(3, utils::pos2d(15.0,  1.8), utils::ConeColor::Blue,   2, 6, 0.0),
            make_confirmed_landmark(4, utils::pos2d(15.0, -1.8), utils::ConeColor::Yellow, 2, 6, 0.0)
        };

        loop_closure::LoopClosureResult seed_res{};
        seed_res.closure_triggered_this_frame = true;
        const std::vector<mapping::FrameLandmarkAssociation> seed_assocs = {
            mapping::FrameLandmarkAssociation{
                .track_id = utils::TrackId{601},
                .detection_id = utils::DetectionId{601},
                .landmark_id = utils::LandmarkId{1},
                .outcome = mapping::LandmarkAssociationOutcome::MatchedExisting,
                .mahalanobis_distance = 0.1
            },
            mapping::FrameLandmarkAssociation{
                .track_id = utils::TrackId{602},
                .detection_id = utils::DetectionId{602},
                .landmark_id = utils::LandmarkId{2},
                .outcome = mapping::LandmarkAssociationOutcome::MatchedExisting,
                .mahalanobis_distance = 0.1
            }
        };
        closer.update_post_association(135, geometry::Pose2d::identity(), gate_map, seed_assocs, seed_res);

        const std::vector<tracking::ConeTrack> depth_noisy_gate = {
            make_test_track(601, 136, utils::pos2d(9.28,  1.8), utils::ConeColor::Blue,   0.12),
            make_test_track(602, 136, utils::pos2d(8.72, -1.8), utils::ConeColor::Yellow, 0.12)
        };
        const loop_closure::LoopClosureResult p2_gate_res = closer.evaluate(
            depth_noisy_gate,
            make_test_odom(136, geometry::Pose2d::identity()),
            gate_map
        );
        EXPECT_TRUE(p2_gate_res.status == loop_closure::LoopClosureStatus::TrackingClosedLoop);
        EXPECT_NEAR(utils::siValue(p2_gate_res.diagnostics.pose_yaw_correction), 0.0, 1.0e-9);
        EXPECT_NEAR(utils::siValue(p2_gate_res.aligned_odometry.current_pose.yaw), 0.0, 1.0e-9);
        EXPECT_NEAR(utils::siValue(p2_gate_res.aligned_odometry.current_pose.y()), 0.0, 1.0e-6);
    }

    // Part B2: When closed-loop tracking degrades to 1 locked cone (yaw-unobservable in Phase 2)
    // and predicted yaw slips by 14.5 deg (> 10 deg default cap) in a hairpin while a 5-cone
    // constellation is visible ahead (plus a +5.5m shifted periodic copy), Phase 1 recovers full
    // SE(2) yaw withinTrackingClosedLoop while the kinematic drift bound rejects the +5.5m teleport.
    {
        loop_closure::LoopCloser closer;
        const double pass1_corner_yaw = utils::siValue(utils::degAngle(12.0));
        std::vector<mapping::GlobalLandmark> corner_map = {
            make_confirmed_landmark(1, utils::pos2d(4.0,  1.8), utils::ConeColor::Blue,   1, 135, pass1_corner_yaw),
            make_confirmed_landmark(2, utils::pos2d(4.2, -1.7), utils::ConeColor::Yellow, 1, 5,   pass1_corner_yaw),
            make_confirmed_landmark(3, utils::pos2d(7.1,  2.3), utils::ConeColor::Blue,   2, 6,   pass1_corner_yaw),
            make_confirmed_landmark(4, utils::pos2d(7.5, -1.2), utils::ConeColor::Yellow, 2, 6,   pass1_corner_yaw),
            make_confirmed_landmark(5, utils::pos2d(10.8, 3.1), utils::ConeColor::Blue,   3, 7,   pass1_corner_yaw)
        };
        corner_map[0].latest_track_id = utils::TrackId{701};

        // Add a +5.5m shifted copy of the constellation (within 7.5m open-loop cap, outside closed-loop kinematic bound).
        for (size_t i = 0; i < 5; ++i) {
            const Eigen::Vector2d p = utils::siValue(corner_map[i].position) + Eigen::Vector2d(5.5, 0.9);
            corner_map.push_back(make_confirmed_landmark(
                10 + i,
                utils::pos2d(p),
                corner_map[i].color,
                10 + i,
                15 + i,
                pass1_corner_yaw
            ));
        }

        loop_closure::LoopClosureResult init_res{};
        init_res.closure_triggered_this_frame = true;
        const std::vector<mapping::FrameLandmarkAssociation> init_assocs = {
            mapping::FrameLandmarkAssociation{
                .track_id = utils::TrackId{701},
                .detection_id = utils::DetectionId{701},
                .landmark_id = utils::LandmarkId{1},
                .outcome = mapping::LandmarkAssociationOutcome::MatchedExisting,
                .mahalanobis_distance = 0.1
            },
            mapping::FrameLandmarkAssociation{
                .track_id = utils::TrackId{702},
                .detection_id = utils::DetectionId{702},
                .landmark_id = utils::LandmarkId{2},
                .outcome = mapping::LandmarkAssociationOutcome::MatchedExisting,
                .mahalanobis_distance = 0.1
            }
        };
        closer.update_post_association(135, geometry::Pose2d::identity(), corner_map, init_assocs, init_res);

        const geometry::Pose2d gt_corner_pose{
            .translation = utils::pos2d(0.45, 0.10),
            .yaw = utils::degAngle(14.5)
        };
        const geometry::Pose2d yaw_slipped_pred{
            .translation = utils::pos2d(0.30, -0.05),
            .yaw = utils::degAngle(0.0)
        };
        std::vector<tracking::ConeTrack> corner_tracks;
        for (size_t i = 0; i < 5; ++i) {
            corner_tracks.push_back(make_test_track(
                701 + i,
                136,
                gt_corner_pose.inverse_transform_point(corner_map[i].position),
                corner_map[i].color,
                0.015
            ));
        }

        const loop_closure::LoopClosureResult rec_res = closer.evaluate(
            corner_tracks,
            make_test_odom(136, yaw_slipped_pred),
            corner_map
        );
        EXPECT_TRUE(rec_res.status == loop_closure::LoopClosureStatus::TrackingClosedLoop);
        EXPECT_TRUE(rec_res.is_verified());
        EXPECT_TRUE(!rec_res.closure_triggered_this_frame);
        const double pos_err_m = utils::siValue(
            utils::distance(rec_res.aligned_odometry.current_pose.translation, gt_corner_pose.translation)
        );
        const double yaw_err_deg = std::abs(utils::degValue(
            geometry::wrap_angle(rec_res.aligned_odometry.current_pose.yaw - gt_corner_pose.yaw)
        ));
        EXPECT_TRUE(pos_err_m < 0.05);
        EXPECT_TRUE(yaw_err_deg < 0.5);

        // If all multi-pass locks drop out on frame 137 (0 active locks, last match at frame 135),
        // re-acquiring the constellation on frame 145 (still inside closed_loop_hold_frames = 45)
        // must publish Verified + closure_triggered_this_frame = true so SlamBackend snaps & bridges.
        corner_map[0].latest_track_id.reset();
        const loop_closure::LoopClosureResult dropout_rec_res = closer.evaluate(
            corner_tracks,
            make_test_odom(145, yaw_slipped_pred),
            corner_map
        );
        EXPECT_TRUE(dropout_rec_res.status == loop_closure::LoopClosureStatus::Verified);
        EXPECT_TRUE(dropout_rec_res.closure_triggered_this_frame);
    }
}

// 9. End-to-end real video full-lap loop closure and lap completion verification on bcn_trackdrive.
void test_real_video_full_lap_loop_closure() {
    const std::string video_path =
        std::filesystem::exists("input/bcn_trackdrive/video.mp4")
            ? "input/bcn_trackdrive/video.mp4"
            : "../input/bcn_trackdrive/video.mp4";
    const std::string config_path =
        std::filesystem::exists("input/bcn_trackdrive/camera_config.yaml")
            ? "input/bcn_trackdrive/camera_config.yaml"
            : "../input/bcn_trackdrive/camera_config.yaml";
    const std::string model_path =
        std::filesystem::exists("models/yolov9t_fsoco.onnx")
            ? "models/yolov9t_fsoco.onnx"
            : "../models/yolov9t_fsoco.onnx";

    if (!std::filesystem::exists(video_path) ||
        !std::filesystem::exists(config_path) ||
        !std::filesystem::exists(model_path)) {
        std::println("Skipping real video full-lap loop closure test (assets not found).");
        return;
    }

    const YAML::Node config_root = YAML::LoadFile(config_path);
    const perception::RoiMask roi_mask(config::load_roi_config(config_root));
    const camera::CameraCalibration cal = config::load_camera_calibration(config_root);
    const camera::GroundProjector local_mapper(cal);
    perception::YoloConeDetector detector(
        perception::YoloConeDetectorConfig{.model_path = model_path}
    );

    tracking::ConeTracker tracker(cal);
    odometry::MonocularOdometry odom(cal);
    mapping::GlobalConeMap global_map(cal, {}, roi_mask);
    loop_closure::LoopCloser loop_closer;
    estimator::SlamBackend backend;

    cv::VideoCapture cap(video_path);
    EXPECT_TRUE(cap.isOpened());
    const double fps = std::max(1.0, cap.get(cv::CAP_PROP_FPS));
    const utils::Duration dt = utils::duration(1.0 / fps);

    constexpr int32_t max_frames = 960;
    cv::Mat frame;
    loop_closure::MapLoopClosureStepResult last_map_res{};
    estimator::SlamBackendResult last_slam_res{};
    size_t verified_closure_frames = 0;
    size_t lap2_optimized_frames = 0;
    size_t lap2_total_frames = 0;
    std::vector<double> odo_map_slam_ms_samples;
    odo_map_slam_ms_samples.reserve(max_frames);
    double max_odo_map_slam_ms = 0.0;
    double max_post_lap_ms = 0.0;

    std::unordered_map<utils::LandmarkId, utils::Position2d> lap1_closed_landmarks;
    std::vector<std::vector<camera::LocalConeObservation>> cached_video_obs;
    cached_video_obs.reserve(max_frames);
    for (int32_t f = 0; f < max_frames && cap.read(frame); ++f) {
        const cv::Mat masked = roi_mask.apply(frame);
        const auto dets = detector.detect(masked);
        const auto obs = local_mapper.project(dets);
        cached_video_obs.push_back(obs);
        const auto tr =
            tracker.update(obs, utils::FrameIndex{static_cast<uint64_t>(f + 1)}, dt);

        const auto t0 = std::chrono::steady_clock::now();
        const odometry::OdometryResult raw_ores =
            odom.update(tr.tracks, utils::FrameIndex{static_cast<uint64_t>(f + 1)}, dt);
        const odometry::OdometryResult pred_ores = backend.predict_odometry(raw_ores);
        last_map_res = loop_closure::step_map_with_loop_closure(
            global_map,
            loop_closer,
            tr.tracks,
            pred_ores
        );
        if (last_map_res.loop_closure.is_verified()) {
            ++verified_closure_frames;
        }

        last_slam_res = backend.update(
            odom.trajectory(),
            global_map.landmarks(),
            last_map_res.loop_closure
        );
        if (last_slam_res.diagnostics.optimized_this_frame) {
            global_map.sync_optimized_landmarks(
                last_slam_res.optimized_landmarks,
                last_slam_res.optimized_trajectory
            );
        }
        const auto t1 = std::chrono::steady_clock::now();

        const double step_ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
        odo_map_slam_ms_samples.push_back(step_ms);
        max_odo_map_slam_ms = std::max(max_odo_map_slam_ms, step_ms);
        if (last_map_res.loop_closure.diagnostics.lap_completed) {
            if (lap1_closed_landmarks.empty()) {
                for (const mapping::GlobalLandmark& lm : global_map.landmarks()) {
                    if (lm.status == mapping::LandmarkStatus::Confirmed) {
                        lap1_closed_landmarks.emplace(lm.id, lm.position);
                    }
                }
            } else {
                // Exclude the one-shot full-lap closure solve frame (covered by max_odo_map_slam_ms)
                // so max_post_lap_ms measures steady-state Lap 2 sliding-window latency.
                max_post_lap_ms = std::max(max_post_lap_ms, step_ms);
                ++lap2_total_frames;
                if (last_slam_res.diagnostics.optimized_this_frame) {
                    ++lap2_optimized_frames;
                }
            }
        }
    }

    std::vector<double> lap2_landmark_drifts_m;
    lap2_landmark_drifts_m.reserve(lap1_closed_landmarks.size());
    for (const mapping::GlobalLandmark& lm : global_map.landmarks()) {
        if (const auto it = lap1_closed_landmarks.find(lm.id);
            it != lap1_closed_landmarks.end()) {
            lap2_landmark_drifts_m.push_back(
                utils::siValue(utils::distance(lm.position, it->second))
            );
        }
    }
    std::ranges::sort(lap2_landmark_drifts_m);
    const double lap2_map_drift_med_m = lap2_landmark_drifts_m.empty()
        ? 0.0
        : lap2_landmark_drifts_m[lap2_landmark_drifts_m.size() / 2];

    std::ranges::sort(odo_map_slam_ms_samples);
    const double p50_ms = odo_map_slam_ms_samples.empty()
        ? 0.0
        : odo_map_slam_ms_samples[odo_map_slam_ms_samples.size() / 2];
    const double p95_ms = odo_map_slam_ms_samples.empty()
        ? 0.0
        : odo_map_slam_ms_samples[(odo_map_slam_ms_samples.size() * 95) / 100];

    const auto& lcd = last_map_res.loop_closure.diagnostics;
    std::println(
        "[Video Full-Lap Loop Closure (f=0..{})] confirmed_landmarks: {} | verified_closures: {} (active frames: {}) | lap_completed: {} (laps: {}, first_frame: {}) | corr_pose: {:.2f}m / {:.1f} deg | corr_map_med/max: {:.2f}/{:.2f}m | lap2_map_drift_med: {:.3f}m | Odo/Map/SLAM p50/p95/max: {:.2f}/{:.2f}/{:.2f} ms (post-lap max: {:.2f} ms, lap2 opt: {}/{})",
        last_slam_res.optimized_trajectory.size(),
        last_map_res.map.diagnostics.confirmed_landmarks,
        lcd.total_closures_verified,
        verified_closure_frames,
        lcd.lap_completed,
        lcd.completed_lap_count,
        lcd.first_lap_completion_frame.value_or(0),
        utils::siValue(last_slam_res.closure_correction->pose_translation_correction),
        utils::degValue(last_slam_res.closure_correction->pose_yaw_correction),
        utils::siValue(last_slam_res.closure_correction->median_landmark_shift),
        utils::siValue(last_slam_res.closure_correction->max_landmark_shift),
        lap2_map_drift_med_m,
        p50_ms,
        p95_ms,
        max_odo_map_slam_ms,
        max_post_lap_ms,
        lap2_optimized_frames,
        lap2_total_frames
    );

    EXPECT_TRUE(lcd.total_closures_verified >= 1);
    EXPECT_TRUE(verified_closure_frames >= 200);
    EXPECT_TRUE(lcd.lap_completed);
    EXPECT_TRUE(lcd.completed_lap_count >= 1);
    EXPECT_TRUE(lcd.first_lap_completion_frame.has_value());
    if (lcd.first_lap_completion_frame.has_value()) {
        EXPECT_TRUE(*lcd.first_lap_completion_frame >= 400);
    }
    EXPECT_TRUE(last_slam_res.closure_correction->has_correction);
    // Verify SLAM/map quality across Lap 2: no duplicate landmark explosion and stable Pass-1 map.
    EXPECT_TRUE(last_map_res.map.diagnostics.confirmed_landmarks >= 120);
    EXPECT_TRUE(last_map_res.map.diagnostics.confirmed_landmarks <= 155);
    EXPECT_TRUE(lap2_map_drift_med_m < 0.15);
    EXPECT_TRUE(last_slam_res.diagnostics.final_cost < 250.0);
    // Verify Lap 2 obeys cadence (no every-frame solve storm) and runs strictly faster than real-time (< 25 ms max).
    EXPECT_TRUE(lap2_total_frames >= 200);
    EXPECT_TRUE(lap2_optimized_frames * 2 <= lap2_total_frames);
    EXPECT_TRUE(p95_ms < 12.0);
    EXPECT_TRUE(max_odo_map_slam_ms < 25.0);
    EXPECT_TRUE(max_post_lap_ms < 10.0);

    // Replay the exact same real-video YOLO observations through VslamPipeline with a 10-frame
    // Lap-2 blackout (frames 800..809) and verify mapped-cone recovery without landmark duplication.
    const perception::RoiConfig roi_cfg = config::load_roi_config(config_root);
    auto recovery_pipe = pipeline::VslamPipeline::create_without_detector(cal, roi_cfg);
    bool saw_lost = false;
    bool saw_relocalizing = false;
    bool recovered_on_lap2 = false;
    pipeline::PipelineStepResult last_rec_step{};
    const std::vector<camera::LocalConeObservation> empty_obs{};
    for (size_t i = 0; i < cached_video_obs.size(); ++i) {
        const uint64_t f_num = static_cast<uint64_t>(i + 1);
        const bool in_blackout = (f_num >= 800 && f_num <= 809);
        last_rec_step = recovery_pipe.step_with_observations(
            in_blackout ? empty_obs : cached_video_obs[i],
            utils::FrameIndex{f_num},
            dt,
            false
        );
        if (last_rec_step.predicted_odometry.estimator_state == odometry::EstimatorState::Lost) {
            saw_lost = true;
        }
        if (last_rec_step.loop_closure.is_relocalizing) {
            saw_relocalizing = true;
        }
        if (f_num > 809 && last_rec_step.loop_closure.relocalized_from_tracking_loss) {
            recovered_on_lap2 = true;
        }
    }
    const double final_pose_err_m = utils::siValue(utils::distance(
        last_rec_step.slam.current_pose.translation,
        last_slam_res.current_pose.translation
    ));
    std::println(
        "[Video Lap-2 Blackout Recovery (f=800..809)] saw_lost={} saw_reloc={} recovered={} confirmed_lms={} final_cost={:.1f} final_pose_err={:.3f}m",
        saw_lost,
        saw_relocalizing,
        recovered_on_lap2,
        last_rec_step.map.diagnostics.confirmed_landmarks,
        last_rec_step.slam.diagnostics.final_cost,
        final_pose_err_m
    );
    EXPECT_TRUE(saw_lost);
    EXPECT_TRUE(saw_relocalizing);
    EXPECT_TRUE(recovered_on_lap2);
    EXPECT_TRUE(last_rec_step.map.diagnostics.confirmed_landmarks <=
                last_map_res.map.diagnostics.confirmed_landmarks + 3);
    EXPECT_TRUE(last_rec_step.slam.diagnostics.final_cost < 100.0);
    EXPECT_TRUE(final_pose_err_m < 0.50);
}

} // namespace

int main() {
    test_constellation_candidate_generation_and_geometric_verification();
    test_rejection_of_repeated_patterns_and_degenerate_arrangements();
    test_closed_loop_reoptimization_and_before_after_correction_snapshot();
    test_verified_lap_completion_requires_excursion_and_correspondence();
    test_post_lap_map_anchoring_and_sliding_window_relocalization();
    test_verified_closure_handoff_under_large_drift_and_post_lap_map_protection();
    test_global_map_relocalization_recovers_from_arbitrary_pose_loss();
    test_boundary_partial_overlap_ambiguity_and_degraded_phase2_yaw_recovery();
    test_real_video_full_lap_loop_closure();

    if (g_failures > 0) {
        std::println(stderr, "{} test check(s) failed.", g_failures);
        return 1;
    }
    std::println("All loop-closure and full-lap mapping unit and video tests passed.");
    return 0;
}
