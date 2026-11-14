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
#include "mapping/local_cone_mapper.hpp"
#include "odometry/monocular_odometry.hpp"
#include "perception/cone_detector.hpp"
#include "perception/roi_mask.hpp"
#include "perception/yolo_cone_detector.hpp"
#include "tracking/cone_tracker.hpp"
#include "ui/slam_snapshot.hpp"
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

mapping::CameraCalibration make_test_calibration() {
    const std::string yaml_path =
        std::filesystem::exists("input/bcn_trackdrive/camera_config.yaml")
            ? "input/bcn_trackdrive/camera_config.yaml"
            : "../input/bcn_trackdrive/camera_config.yaml";
    return mapping::load_camera_calibration(yaml_path);
}

tracking::ConeTrack make_test_track(
    uint64_t track_id,
    uint64_t frame_index,
    const utils::Position2d& local_pos,
    perception::ConeColor color,
    double var_m2 = 0.015,
    uint32_t hits = 4
) {
    mapping::LocalConeObservation lobs{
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
        .last_mahalanobis = 0.2,
        .total_hits = hits,
        .consecutive_hits = hits,
        .missed_frames = 0,
        .created_frame = frame_index,
        .last_seen_frame = frame_index
    };
}

mapping::GlobalLandmark make_confirmed_landmark(
    uint64_t landmark_id,
    const utils::Position2d& world_pos,
    perception::ConeColor color,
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
        .local_observation = mapping::LocalConeObservation{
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
        .frame_index = frame_index,
        .timestamp = utils::duration(static_cast<double>(frame_index) * 0.04),
        .world_from_vehicle = pose,
        .pose_covariance = cov,
        .relative_motion = geometry::Pose2d::identity(),
        .relative_covariance = 0.002 * Eigen::Matrix3d::Identity(),
        .pose_observable = true,
        .estimator_state = odometry::EstimatorState::Tracking,
        .scale_observability = odometry::ScaleObservability::Approximate,
        .inlier_count = 4
    };
    return odometry::OdometryResult{
        .frame_index = frame_index,
        .timestamp = node.timestamp,
        .estimator_state = odometry::EstimatorState::Tracking,
        .scale_observability = odometry::ScaleObservability::Approximate,
        .pose_observable = true,
        .current_pose = pose,
        .current_pose_covariance = cov,
        .smoothed_speed = utils::speed(6.0),
        .smoothed_yaw_rate = utils::angularSpeed(0.0),
        .latest_node = node,
        .trajectory_min = pose.translation,
        .trajectory_max = pose.translation
    };
}

// 1. Verifies revisited-place candidate generation from persistent cone arrangements + color evidence
// and weighted Kabsch SE(2) geometric verification under multi-meter translational + yaw drift.
void test_constellation_candidate_generation_and_geometric_verification() {
    // Non-periodic curved-entry cone constellation with distinct longitudinal spacings.
    const std::vector<mapping::GlobalLandmark> landmarks = {
        make_confirmed_landmark(1, utils::pos2d(4.0,  1.8), perception::ConeColor::Blue,   1, 4, 0.0),
        make_confirmed_landmark(2, utils::pos2d(4.2, -1.8), perception::ConeColor::Yellow, 1, 4, 0.0),
        make_confirmed_landmark(3, utils::pos2d(7.5,  2.0), perception::ConeColor::Blue,   2, 5, 0.0),
        make_confirmed_landmark(4, utils::pos2d(7.8, -1.6), perception::ConeColor::Yellow, 2, 5, 0.0),
        make_confirmed_landmark(5, utils::pos2d(12.2, 2.5), perception::ConeColor::Blue,   3, 6, 0.0),
        make_confirmed_landmark(6, utils::pos2d(12.6,-1.1), perception::ConeColor::Yellow, 3, 6, 0.0)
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
            make_confirmed_landmark(1, utils::pos2d(4.0,  2.0), perception::ConeColor::Blue, 1, 4, 0.0),
            make_confirmed_landmark(2, utils::pos2d(6.8,  2.0), perception::ConeColor::Blue, 1, 4, 0.0),
            make_confirmed_landmark(3, utils::pos2d(10.3, 2.0), perception::ConeColor::Blue, 2, 5, 0.0),
            make_confirmed_landmark(4, utils::pos2d(14.5, 2.0), perception::ConeColor::Blue, 2, 5, 0.0)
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
                perception::ConeColor::Blue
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
            make_confirmed_landmark(1, utils::pos2d(4.0,  1.8), perception::ConeColor::Blue,   1, 4, 0.0),
            make_confirmed_landmark(2, utils::pos2d(4.0, -1.8), perception::ConeColor::Yellow, 1, 4, 0.0),
            make_confirmed_landmark(3, utils::pos2d(8.0,  1.8), perception::ConeColor::Blue,   2, 5, 0.0),
            make_confirmed_landmark(4, utils::pos2d(8.0, -1.8), perception::ConeColor::Yellow, 2, 5, 0.0),
            make_confirmed_landmark(5, utils::pos2d(12.0, 1.8), perception::ConeColor::Blue,   3, 6, 0.0),
            make_confirmed_landmark(6, utils::pos2d(12.0,-1.8), perception::ConeColor::Yellow, 3, 6, 0.0)
        };

        // Vehicle observes a 2-gate window at local x = 4.0m and x = 8.0m.
        const std::vector<tracking::ConeTrack> periodic_tracks = {
            make_test_track(301, 130, utils::pos2d(4.0,  1.8), perception::ConeColor::Blue),
            make_test_track(302, 130, utils::pos2d(4.0, -1.8), perception::ConeColor::Yellow),
            make_test_track(303, 130, utils::pos2d(8.0,  1.8), perception::ConeColor::Blue),
            make_test_track(304, 130, utils::pos2d(8.0, -1.8), perception::ConeColor::Yellow)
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
            make_confirmed_landmark(1, utils::pos2d(4.0,  1.8), perception::ConeColor::Blue,   1, 4, 0.0),
            make_confirmed_landmark(2, utils::pos2d(4.2, -1.8), perception::ConeColor::Yellow, 1, 4, 0.0),
            make_confirmed_landmark(3, utils::pos2d(7.5,  2.0), perception::ConeColor::Blue,   2, 5, 0.0),
            make_confirmed_landmark(4, utils::pos2d(7.8, -1.6), perception::ConeColor::Yellow, 2, 5, 0.0)
        };

        // Colors swapped and geometry skewed -> must NOT trigger closure despite being at exact (0, 0, 0).
        const std::vector<tracking::ConeTrack> mismatched_tracks = {
            make_test_track(401, 140, utils::pos2d(4.0,  1.8), perception::ConeColor::Yellow),
            make_test_track(402, 140, utils::pos2d(4.2, -1.8), perception::ConeColor::Blue),
            make_test_track(403, 140, utils::pos2d(9.5,  3.1), perception::ConeColor::Yellow),
            make_test_track(404, 140, utils::pos2d(9.8, -3.0), perception::ConeColor::Blue)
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
    const mapping::CameraCalibration cal = make_test_calibration();
    mapping::GlobalConeMap global_map(cal);

    estimator::SlamBackendConfig backend_cfg;
    backend_cfg.optimize_every_n_frames = 3;
    backend_cfg.planar_arc_lateral_sigma = utils::length(0.0);
    backend_cfg.constant_velocity_lon_sigma = utils::length(0.0);
    backend_cfg.relative_pose_policy = estimator::RelativePoseFactorPolicy::Always;
    estimator::SlamBackend backend(backend_cfg);

    // Ground-truth start-zone landmarks (non-periodic spacing on left/right track boundaries).
    const std::vector<std::pair<utils::Position2d, perception::ConeColor>> gt_start_cones = {
        {utils::pos2d(4.0,  1.8), perception::ConeColor::Blue},
        {utils::pos2d(4.2, -1.8), perception::ConeColor::Yellow},
        {utils::pos2d(7.4,  1.9), perception::ConeColor::Blue},
        {utils::pos2d(7.7, -1.7), perception::ConeColor::Yellow},
        {utils::pos2d(11.6, 2.1), perception::ConeColor::Blue},
        {utils::pos2d(12.0,-1.5), perception::ConeColor::Yellow}
    };

    std::vector<odometry::TrajectoryNode> raw_traj;
    auto push_odom = [&](uint64_t frame_idx,
                         const geometry::Pose2d& pose,
                         double trans_var,
                         double yaw_var) {
        const geometry::Pose2d rel = raw_traj.empty()
            ? geometry::Pose2d::identity()
            : geometry::Pose2d::between(raw_traj.back().world_from_vehicle, pose);
        const Eigen::Matrix3d step_cov =
            Eigen::Vector3d(trans_var, trans_var, yaw_var).asDiagonal();
        const Eigen::Matrix3d pose_cov = raw_traj.empty()
            ? step_cov
            : (raw_traj.back().pose_covariance + step_cov);
        odometry::TrajectoryNode node{
            .pose_id = utils::PoseId{frame_idx},
            .frame_index = frame_idx,
            .timestamp = utils::duration(static_cast<double>(frame_idx) * 0.04),
            .world_from_vehicle = pose,
            .pose_covariance = pose_cov,
            .relative_motion = rel,
            .relative_covariance = step_cov,
            .pose_observable = true,
            .estimator_state = odometry::EstimatorState::Tracking,
            .scale_observability = odometry::ScaleObservability::Approximate,
            .inlier_count = 4
        };
        raw_traj.push_back(node);
        return odometry::OdometryResult{
            .frame_index = frame_idx,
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

        const mapping::GlobalMapResult mres = global_map.update(tracks, pred_odom);
        const estimator::SlamBackendResult sres =
            backend.update(raw_traj, mres.landmarks, mres.loop_closure);
        if (sres.diagnostics.optimized_this_frame) {
            global_map.sync_optimized_landmarks(sres.optimized_landmarks);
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
        const mapping::GlobalMapResult mres = global_map.update({}, pred_odom);
        const estimator::SlamBackendResult sres =
            backend.update(raw_traj, mres.landmarks, mres.loop_closure);
        if (sres.diagnostics.optimized_this_frame) {
            global_map.sync_optimized_landmarks(sres.optimized_landmarks);
        }
    }

    // Frames 110..112: Vehicle returns to start straight (x = 0.0 .. 1.4, y = 0.0, yaw = 0.0)
    // and reobserves the 6 start-zone landmarks under new TrackIds.
    mapping::GlobalMapResult final_map_res{};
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

        final_map_res = global_map.update(return_tracks, pred_odom);
        final_slam_res = backend.update(
            raw_traj,
            final_map_res.landmarks,
            final_map_res.loop_closure
        );
        if (final_slam_res.diagnostics.optimized_this_frame) {
            global_map.sync_optimized_landmarks(final_slam_res.optimized_landmarks);
        }
    }

    // Verify LoopCloser verified the closure, created zero duplicate landmarks, and detected lap completion.
    EXPECT_TRUE(final_map_res.loop_closure.is_verified());
    EXPECT_TRUE(final_map_res.landmarks.size() == 6);
    EXPECT_TRUE(final_map_res.diagnostics.new_landmarks_count == 0);
    EXPECT_TRUE(final_map_res.loop_closure.diagnostics.lap_completed);
    EXPECT_TRUE(final_map_res.loop_closure.diagnostics.completed_lap_count == 1);
    EXPECT_TRUE(final_map_res.loop_closure.diagnostics.start_zone_matches == 6);

    // Verify no duplicate observations per (pose_id, landmark_id) exist in the factor graph.
    for (const mapping::GlobalLandmark& lm : final_map_res.landmarks) {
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
    EXPECT_TRUE(final_slam_res.closure_correction.has_correction);
    EXPECT_TRUE(final_slam_res.closure_correction.pose_translation_correction > utils::length(1.8));
    EXPECT_TRUE(
        final_slam_res.closure_correction.before_trajectory_positions.size() ==
        final_slam_res.closure_correction.after_trajectory_positions.size()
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

    const ui::SlamSnapshot snap = ui::build_slam_snapshot(
        112,
        2.5,
        backend.predict_odometry(make_test_odom(112, final_slam_res.current_pose)),
        {},
        final_map_res,
        final_slam_res,
        raw_traj
    );
    EXPECT_TRUE(snap.loop_closure.is_verified());
    EXPECT_TRUE(snap.loop_closure.diagnostics.lap_completed);
    EXPECT_TRUE(snap.closure_correction.has_correction);
}

// 4. Verifies that lap completion requires BOTH full excursion away from the start zone AND verified
// correspondences with start-zone landmarks (never proximity alone).
void test_verified_lap_completion_requires_excursion_and_correspondence() {
    const std::vector<mapping::GlobalLandmark> start_landmarks = {
        make_confirmed_landmark(1, utils::pos2d(4.0,  1.8), perception::ConeColor::Blue,   1, 4, 0.0),
        make_confirmed_landmark(2, utils::pos2d(4.2, -1.8), perception::ConeColor::Yellow, 1, 4, 0.0),
        make_confirmed_landmark(3, utils::pos2d(7.5,  2.0), perception::ConeColor::Blue,   2, 5, 0.0),
        make_confirmed_landmark(4, utils::pos2d(7.8, -1.6), perception::ConeColor::Yellow, 2, 5, 0.0)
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

// 5. End-to-end real video full-lap loop closure and lap completion verification on bcn_trackdrive.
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
    const perception::RoiMask roi_mask(perception::load_roi_config(config_root));
    const mapping::CameraCalibration cal = mapping::load_camera_calibration(config_root);
    const mapping::LocalConeMapper local_mapper(cal);
    perception::YoloConeDetector detector(
        perception::YoloConeDetectorConfig{.model_path = model_path}
    );

    tracking::ConeTracker tracker(cal);
    odometry::MonocularOdometry odom(cal);
    mapping::GlobalConeMap global_map(cal);
    estimator::SlamBackend backend;

    cv::VideoCapture cap(video_path);
    EXPECT_TRUE(cap.isOpened());
    const double fps = std::max(1.0, cap.get(cv::CAP_PROP_FPS));
    const utils::Duration dt = utils::duration(1.0 / fps);

    constexpr int32_t max_frames = 960;
    cv::Mat frame;
    mapping::GlobalMapResult last_map_res{};
    estimator::SlamBackendResult last_slam_res{};
    size_t verified_closure_frames = 0;
    size_t lap2_optimized_frames = 0;
    size_t lap2_total_frames = 0;
    std::vector<double> odo_map_slam_ms_samples;
    odo_map_slam_ms_samples.reserve(max_frames);
    double max_odo_map_slam_ms = 0.0;
    double max_post_lap_ms = 0.0;

    std::unordered_map<utils::LandmarkId, utils::Position2d> lap1_closed_landmarks;
    for (int32_t f = 0; f < max_frames && cap.read(frame); ++f) {
        const cv::Mat masked = roi_mask.apply(frame);
        const auto dets = detector.detect(masked);
        const auto obs = local_mapper.project(dets);
        const auto tr = tracker.update(obs, dt);

        const auto t0 = std::chrono::steady_clock::now();
        const odometry::OdometryResult raw_ores = odom.update(tr.tracks, dt);
        const odometry::OdometryResult pred_ores = backend.predict_odometry(raw_ores);
        last_map_res = global_map.update(tr.tracks, pred_ores);
        if (last_map_res.loop_closure.is_verified()) {
            ++verified_closure_frames;
        }

        last_slam_res = backend.update(
            odom.trajectory(),
            last_map_res.landmarks,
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
            }
            max_post_lap_ms = std::max(max_post_lap_ms, step_ms);
            ++lap2_total_frames;
            if (last_slam_res.diagnostics.optimized_this_frame) {
                ++lap2_optimized_frames;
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
        last_map_res.diagnostics.confirmed_landmarks,
        lcd.total_closures_verified,
        verified_closure_frames,
        lcd.lap_completed,
        lcd.completed_lap_count,
        lcd.first_lap_completion_frame.value_or(0),
        utils::siValue(last_slam_res.closure_correction.pose_translation_correction),
        utils::degValue(last_slam_res.closure_correction.pose_yaw_correction),
        utils::siValue(last_slam_res.closure_correction.median_landmark_shift),
        utils::siValue(last_slam_res.closure_correction.max_landmark_shift),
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
    EXPECT_TRUE(last_slam_res.closure_correction.has_correction);
    // Verify SLAM/map quality across Lap 2: no duplicate landmark explosion and stable Pass-1 map.
    EXPECT_TRUE(last_map_res.diagnostics.confirmed_landmarks >= 120);
    EXPECT_TRUE(last_map_res.diagnostics.confirmed_landmarks <= 155);
    EXPECT_TRUE(lap2_map_drift_med_m < 0.15);
    EXPECT_TRUE(last_slam_res.diagnostics.final_cost < 250.0);
    // Verify Lap 2 obeys cadence (no every-frame solve storm) and runs strictly faster than real-time (< 25 ms max).
    EXPECT_TRUE(lap2_total_frames >= 200);
    EXPECT_TRUE(lap2_optimized_frames * 2 <= lap2_total_frames);
    EXPECT_TRUE(p95_ms < 12.0);
    EXPECT_TRUE(max_odo_map_slam_ms < 25.0);
    EXPECT_TRUE(max_post_lap_ms < 10.0);
}

} // namespace

int main() {
    test_constellation_candidate_generation_and_geometric_verification();
    test_rejection_of_repeated_patterns_and_degenerate_arrangements();
    test_closed_loop_reoptimization_and_before_after_correction_snapshot();
    test_verified_lap_completion_requires_excursion_and_correspondence();
    test_real_video_full_lap_loop_closure();

    if (g_failures > 0) {
        std::println(stderr, "{} test check(s) failed.", g_failures);
        return 1;
    }
    std::println("All loop-closure and full-lap mapping unit and video tests passed.");
    return 0;
}
