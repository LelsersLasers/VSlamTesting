#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <numbers>
#include <optional>
#include <print>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <opencv2/videoio.hpp>
#include <yaml-cpp/yaml.h>

#include "geometry/frames.hpp"
#include "loop_closure/loop_closer.hpp"
#include "mapping/global_cone_map.hpp"
#include "camera/camera_calibration.hpp"
#include "camera/ground_projector.hpp"
#include "config/camera_config_io.hpp"
#include "perception/detection_projector.hpp"
#include "odometry/monocular_odometry.hpp"
#include "perception/cone_detector.hpp"
#include "perception/roi_mask.hpp"
#include "perception/yolo_cone_detector.hpp"
#include "slam/variable_ids.hpp"
#include "tracking/cone_tracker.hpp"
#include "pipeline/snapshot_builder.hpp"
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
    return config::load_camera_calibration(yaml_path);
}

camera::LocalConeObservation make_local_obs(
    uint64_t det_id,
    const utils::Position2d& pos_veh,
    const Eigen::Matrix2d& cov_m2,
    perception::ConeColor color = perception::ConeColor::Blue,
    float confidence = 0.92f
) {
    return camera::LocalConeObservation{
        .detection_id = utils::DetectionId{det_id},
        .position = pos_veh,
        .covariance = utils::cov2d(cov_m2),
        .color = color,
        .confidence = confidence,
        .bbox = camera::ImageRect{480, 420, 32, 56},
        .base_uv = camera::PixelPoint{496.0f, 476.0f},
        .sigma_u_px = 2.1,
        .sigma_v_px = 2.6
    };
}

tracking::ConeTrack make_matched_track(
    uint64_t track_id,
    const camera::LocalConeObservation& obs,
    tracking::TrackState state = tracking::TrackState::Confirmed,
    uint32_t hits = 3
) {
    Eigen::Matrix4d state_cov = Eigen::Matrix4d::Identity();
    state_cov.topLeftCorner<2, 2>() = utils::siValue(obs.covariance);

    return tracking::ConeTrack{
        .id = utils::TrackId{track_id},
        .state = state,
        .last_status = tracking::AssociationStatus::Matched,
        .position = obs.position,
        .velocity = utils::vel2d(-5.0, 0.0),
        .state_covariance = state_cov,
        .predicted_position = obs.position,
        .prev_matched_position = obs.position,
        .latest_observation = obs,
        .prev_matched_observation = obs,
        .color = obs.color,
        .color_evidence = {1.0, 0.0, 0.0, 0.0},
        .matched_detection_id = obs.detection_id,
        .total_hits = hits,
        .consecutive_hits = hits,
        .missed_frames = 0
    };
}

odometry::OdometryResult make_odom_result(
    uint64_t frame_index,
    const geometry::Pose2d& world_from_vehicle,
    const Eigen::Matrix3d& step_cov = 1.0e-4 * Eigen::Matrix3d::Identity(),
    odometry::EstimatorState state = odometry::EstimatorState::Tracking
) {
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
        .frames_since_valid_pose = 0,
        .current_pose = world_from_vehicle,
        .current_pose_covariance = geometry::WorldPoseCovariance3d{step_cov},
        .latest_registration = reg,
        .smoothed_speed = utils::speed(5.0),
        .smoothed_yaw_rate = utils::angularSpeed(0.0),
        .latest_node = node
    };
}

void test_point_transform_and_covariance_propagation_jacobians() {
    const geometry::Pose2d pose{
        .translation = utils::pos2d(3.8, -1.4),
        .yaw = utils::degAngle(32.0)
    };
    const utils::Position2d local_pt = utils::pos2d(8.5, 1.9);

    Eigen::Matrix<double, 2, 3> j_pose;
    Eigen::Matrix2d j_pt;
    const utils::Position2d world_pt =
        geometry::transform_point_with_jacobians(pose, local_pt, j_pose, j_pt);
    EXPECT_TRUE(
        utils::distance(world_pt, pose.transform_point(local_pt)) < utils::length(1.0e-12)
    );

    // Check analytical J_pose against central finite differences.
    constexpr double eps = 1.0e-6;
    for (int32_t col = 0; col < 3; ++col) {
        Eigen::Vector3d delta = Eigen::Vector3d::Zero();
        delta(col) = eps;
        const Eigen::Vector2d p_plus =
            utils::siValue(pose.plus(delta).transform_point(local_pt));
        const Eigen::Vector2d p_minus =
            utils::siValue(pose.plus(-delta).transform_point(local_pt));
        const Eigen::Vector2d num_col = (p_plus - p_minus) / (2.0 * eps);
        EXPECT_TRUE((j_pose.col(col) - num_col).norm() < 1.0e-6);
    }

    // Check analytical J_pt against central finite differences.
    for (int32_t col = 0; col < 2; ++col) {
        Eigen::Vector2d delta = Eigen::Vector2d::Zero();
        delta(col) = eps;
        const Eigen::Vector2d p_plus = utils::siValue(
            pose.transform_point(utils::pos2d(utils::siValue(local_pt) + delta))
        );
        const Eigen::Vector2d p_minus = utils::siValue(
            pose.transform_point(utils::pos2d(utils::siValue(local_pt) - delta))
        );
        const Eigen::Vector2d num_col = (p_plus - p_minus) / (2.0 * eps);
        EXPECT_TRUE((j_pt.col(col) - num_col).norm() < 1.0e-6);
    }

    // Verify propagate_point_covariance increases world covariance when pose yaw uncertainty is nonzero.
    Eigen::Matrix2d obs_cov_m2;
    obs_cov_m2 << 0.09, 0.01,
                  0.01, 0.02;
    Eigen::Matrix3d pose_cov = Eigen::Matrix3d::Zero();
    pose_cov(0, 0) = 0.01;
    pose_cov(1, 1) = 0.01;
    pose_cov(2, 2) = 0.0025;

    const utils::Covariance2d obs_only_world_cov =
        pose.transform_covariance(utils::cov2d(obs_cov_m2));
    const utils::Covariance2d propagated_world_cov = geometry::propagate_point_covariance(
        pose,
        pose_cov,
        local_pt,
        utils::cov2d(obs_cov_m2)
    );
    EXPECT_TRUE(
        utils::siValue(propagated_world_cov).trace() >
        utils::siValue(obs_only_world_cov).trace() + 0.15
    );

    // Verify rotate_pose_covariance_to_world rotates both translation and translation-yaw cross-covariances.
    const geometry::Pose2d pose_90{
        .translation = utils::pos2d(1.0, 2.0),
        .yaw = utils::degAngle(90.0)
    };
    Eigen::Matrix3d local_step_cov = Eigen::Matrix3d::Zero();
    local_step_cov(0, 0) = 0.04;
    local_step_cov(1, 1) = 0.01;
    local_step_cov(0, 2) = 0.005;
    local_step_cov(2, 0) = 0.005;
    local_step_cov(2, 2) = 0.002;
    const Eigen::Matrix3d world_step_cov =
        geometry::rotate_pose_covariance_to_world(pose_90, local_step_cov);
    EXPECT_TRUE(std::abs(world_step_cov(0, 0) - 0.01) < 1.0e-12);
    EXPECT_TRUE(std::abs(world_step_cov(1, 1) - 0.04) < 1.0e-12);
    EXPECT_TRUE(std::abs(world_step_cov(1, 2) - 0.005) < 1.0e-12);
    EXPECT_TRUE(std::abs(world_step_cov(2, 1) - 0.005) < 1.0e-12);

    // Verify invert_2x2_spd, mahalanobis_distance_2d, and merge_color_evidence.
    const Eigen::Matrix2d inv_obs = geometry::invert_2x2_spd(obs_cov_m2);
    EXPECT_TRUE((obs_cov_m2 * inv_obs - Eigen::Matrix2d::Identity()).norm() < 1.0e-9);
    const std::optional<double> d_maha =
        geometry::mahalanobis_distance_2d(Eigen::Vector2d(0.3, 0.0), obs_cov_m2);
    EXPECT_TRUE(d_maha.has_value() && *d_maha > 0.9);
    EXPECT_TRUE(
        !geometry::mahalanobis_distance_2d(
            Eigen::Vector2d(1.0, 0.0),
            Eigen::Matrix2d::Zero()
        ).has_value()
    );

    const perception::ColorEstimate merged_color = perception::merge_color_evidence(
        {1.2, 0.2, 0.0, 0.0},
        {0.5, 2.4, 0.0, 0.0}
    );
    EXPECT_TRUE(merged_color.dominant_color == perception::ConeColor::Yellow);
    EXPECT_TRUE(
        !perception::compute_color_match_penalty(
            perception::ConeColor::Blue,
            true,
            perception::ConeColor::Yellow,
            0.9f
        ).has_value()
    );

    // Verify shared geometry helpers and typed VariableId tag guards.
    static_assert(!slam::pose_variable_id(utils::PoseId::invalid()).is_valid());
    static_assert(!slam::pose_variable_id(utils::PoseId{slam::LANDMARK_VARIABLE_TAG}).is_valid());
    static_assert(!slam::landmark_variable_id(utils::LandmarkId::invalid()).is_valid());
    static_assert(slam::pose_variable_id(utils::PoseId{7}) != slam::landmark_variable_id(utils::LandmarkId{7}));

    Eigen::Vector3d arc_jac = Eigen::Vector3d::Zero();
    const double arc_res = geometry::planar_arc_lateral_defect(2.0, 0.15, 0.10, &arc_jac);
    EXPECT_TRUE(std::abs(arc_res - 0.05) < 1.0e-12);
    EXPECT_TRUE((arc_jac - Eigen::Vector3d(-0.05, 1.0, -1.0)).norm() < 1.0e-12);

    const std::vector<Eigen::Vector2d> spread_pts = {
        Eigen::Vector2d(-1.0, 0.0),
        Eigen::Vector2d(1.0, 0.0)
    };
    EXPECT_TRUE(std::abs(utils::siValue(geometry::compute_rms_point_spread(spread_pts)) - 1.0) < 1.0e-12);
}

void test_landmark_initialization_and_separate_track_landmark_ids() {
    static_assert(!std::is_same_v<utils::TrackId, utils::LandmarkId>);
    static_assert(!std::is_same_v<utils::PoseId, utils::LandmarkId>);

    const camera::CameraCalibration cal = make_test_calibration();
    mapping::GlobalConeMap global_map(cal);

    const utils::Position2d true_world_cone = utils::pos2d(10.0, 1.8);
    const Eigen::Matrix2d local_cov = 0.025 * Eigen::Matrix2d::Identity();

    // Frames 1..3: Vehicle advances along +X_w while observing the cone under TrackId{1}.
    for (uint64_t f = 1; f <= 3; ++f) {
        const geometry::Pose2d pose{
            .translation = utils::pos2d(0.5 * static_cast<double>(f - 1), 0.0),
            .yaw = utils::angle(0.0)
        };
        const utils::Position2d local_pos = pose.inverse_transform_point(true_world_cone);
        const camera::LocalConeObservation obs =
            make_local_obs(f, local_pos, local_cov, perception::ConeColor::Blue);
        const tracking::ConeTrack track = make_matched_track(1, obs);
        const odometry::OdometryResult odom = make_odom_result(f, pose);

        const mapping::GlobalMapResult res = global_map.update({track}, odom);
        EXPECT_TRUE(global_map.landmarks().size() == 1);
        EXPECT_TRUE(res.associations.size() == 1);
        EXPECT_TRUE(global_map.landmarks()[0].id == utils::LandmarkId{1});

        if (f == 1) {
            EXPECT_TRUE(global_map.landmarks()[0].status == mapping::LandmarkStatus::Tentative);
            EXPECT_TRUE(
                res.associations[0].outcome ==
                mapping::LandmarkAssociationOutcome::InitializedNew
            );
        } else if (f == 2) {
            EXPECT_TRUE(global_map.landmarks()[0].status == mapping::LandmarkStatus::Tentative);
            EXPECT_TRUE(
                res.associations[0].outcome ==
                mapping::LandmarkAssociationOutcome::MatchedExisting
            );
        } else {
            EXPECT_TRUE(global_map.landmarks()[0].status == mapping::LandmarkStatus::Confirmed);
            EXPECT_TRUE(res.diagnostics.confirmed_landmarks == 1);
            EXPECT_TRUE(res.diagnostics.newly_confirmed_count == 1);
        }
    }

    // Frame 7: After an occlusion/FOV exit gap, the same cone is re-detected under a brand-new TrackId{42}
    // from a rotated vehicle pose. Verify it associates with LandmarkId{1} rather than spawning LandmarkId{2}.
    const geometry::Pose2d rotated_pose{
        .translation = utils::pos2d(3.2, 0.4),
        .yaw = utils::degAngle(14.0)
    };
    const utils::Position2d reobserved_local =
        rotated_pose.inverse_transform_point(true_world_cone);
    const camera::LocalConeObservation reobs =
        make_local_obs(99, reobserved_local, local_cov, perception::ConeColor::Blue);
    const tracking::ConeTrack new_track = make_matched_track(42, reobs);
    const odometry::OdometryResult odom_f7 = make_odom_result(7, rotated_pose);

    const mapping::GlobalMapResult res_f7 = global_map.update({new_track}, odom_f7);
    EXPECT_TRUE(global_map.landmarks().size() == 1);
    EXPECT_TRUE(res_f7.diagnostics.new_landmarks_count == 0);
    EXPECT_TRUE(res_f7.diagnostics.matched_count == 1);
    EXPECT_TRUE(res_f7.associations[0].landmark_id == utils::LandmarkId{1});

    const mapping::GlobalLandmark& lm = global_map.landmarks()[0];
    EXPECT_TRUE(lm.observation_count == 4);
    EXPECT_TRUE(lm.observation_history.size() == 4);
    EXPECT_TRUE(lm.observation_history.front().track_id == utils::TrackId{1});
    EXPECT_TRUE(lm.observation_history.back().track_id == utils::TrackId{42});
    EXPECT_TRUE(lm.observation_history.back().pose_id == utils::PoseId{7});
    EXPECT_TRUE(lm.observation_history.back().detection_id == utils::DetectionId{99});
    EXPECT_TRUE(lm.observation_history.back().local_observation.sigma_u_px > 0.0);

    const ui::SlamFrameData snap = pipeline::build_slam_frame_data(
        7,
        0.8,
        odom_f7,
        {new_track},
        global_map.landmarks(),
        res_f7
    );
    EXPECT_TRUE(snap.landmarks.size() == 1);
    EXPECT_TRUE(snap.landmarks[0].id == utils::LandmarkId{1});
    EXPECT_TRUE(snap.landmarks[0].is_active());
    EXPECT_TRUE(snap.landmarks[0].observation_count == 4);
    EXPECT_TRUE(snap.telemetry.confirmed_landmarks == 1);
}

void test_probabilistic_fusion_and_covariance_distinction() {
    const camera::CameraCalibration cal = make_test_calibration();
    mapping::GlobalConeMap global_map(cal);

    const utils::Position2d true_cone_world = utils::pos2d(16.0, -1.8);

    // Frame 1: Observe from x = 0m (range ~16m) with a +0.90m longitudinal depth error and large depth variance.
    Eigen::Matrix2d far_cov;
    far_cov << 1.25, 0.00,
               0.00, 0.04;
    const camera::LocalConeObservation far_obs = make_local_obs(
        1,
        utils::pos2d(16.90, -1.80),
        far_cov,
        perception::ConeColor::Yellow
    );
    (void)global_map.update(
        {make_matched_track(1, far_obs)},
        make_odom_result(1, geometry::Pose2d::identity())
    );
    EXPECT_TRUE(global_map.landmarks().size() == 1);
    const double initial_err_m = utils::siValue(
        utils::distance(global_map.landmarks()[0].position, true_cone_world)
    );
    EXPECT_TRUE(std::abs(initial_err_m - 0.90) < 1.0e-6);

    // Frames 2..15: Car approaches from x = 1m to x = 12m; depth covariance shrinks dramatically at close range.
    for (uint64_t f = 2; f <= 15; ++f) {
        const double car_x = 0.85 * static_cast<double>(f - 1);
        const geometry::Pose2d pose{
            .translation = utils::pos2d(car_x, 0.0),
            .yaw = utils::angle(0.0)
        };
        const utils::Position2d local_true =
            pose.inverse_transform_point(true_cone_world);
        const double dist_m = std::max(3.0, utils::siValue(utils::x(local_true)));
        const double sigma_x = 0.015 * (dist_m / 4.0) * (dist_m / 4.0);
        const double sigma_y = 0.012 * (dist_m / 4.0);

        Eigen::Matrix2d obs_cov = Eigen::Matrix2d::Zero();
        obs_cov(0, 0) = std::max(0.004, sigma_x * sigma_x);
        obs_cov(1, 1) = std::max(0.002, sigma_y * sigma_y);

        const camera::LocalConeObservation obs =
            make_local_obs(f, local_true, obs_cov, perception::ConeColor::Yellow);
        (void)global_map.update(
            {make_matched_track(1, obs)},
            make_odom_result(f, pose)
        );
    }

    const mapping::GlobalLandmark& fused_lm = global_map.landmarks().front();
    const double final_err_m =
        utils::siValue(utils::distance(fused_lm.position, true_cone_world));
    EXPECT_TRUE(final_err_m < 0.03);
    EXPECT_TRUE(final_err_m < 0.04 * initial_err_m);

    // Verify observation covariance is explicitly distinguished from fused landmark marginal covariance.
    Eigen::Matrix2d noisy_obs_cov;
    noisy_obs_cov << 0.45, 0.0,
                     0.0,  0.08;
    const geometry::Pose2d last_pose{
        .translation = utils::pos2d(12.0, 0.0),
        .yaw = utils::angle(0.0)
    };
    const camera::LocalConeObservation noisy_obs = make_local_obs(
        16,
        last_pose.inverse_transform_point(true_cone_world),
        noisy_obs_cov,
        perception::ConeColor::Yellow
    );
    (void)global_map.update(
        {make_matched_track(1, noisy_obs)},
        make_odom_result(16, last_pose)
    );
    const mapping::GlobalLandmark& updated_lm = global_map.landmarks().front();
    const double marginal_trace =
        utils::siValue(updated_lm.marginal_covariance).trace();
    const double latest_obs_trace =
        utils::siValue(updated_lm.latest_observation_covariance).trace();
    EXPECT_TRUE(latest_obs_trace > 0.50);
    EXPECT_TRUE(marginal_trace < 0.05);

    // Verify shared-calibration floor prevents marginal covariance from collapsing to zero.
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> eig(
        utils::siValue(updated_lm.marginal_covariance)
    );
    const double min_expected_var = 0.04 * 0.04 * 0.99;
    EXPECT_TRUE(eig.eigenvalues()(0) >= min_expected_var);
    EXPECT_TRUE(eig.eigenvalues()(1) >= min_expected_var);
}

void test_anti_merge_false_landmark_rejection_and_deduplication() {
    const camera::CameraCalibration cal = make_test_calibration();

    // 1. Co-observed close cones (e.g., double orange gate 1.1m apart) must NEVER be merged.
    {
        mapping::GlobalConeMap gate_map(cal);
        const utils::Position2d gate_cone_1 = utils::pos2d(8.0, 1.5);
        const utils::Position2d gate_cone_2 = utils::pos2d(9.1, 1.5);
        Eigen::Matrix2d elongated_cov;
        elongated_cov << 0.25, 0.0,
                         0.0,  0.03;

        for (uint64_t f = 1; f <= 6; ++f) {
            const geometry::Pose2d pose{
                .translation = utils::pos2d(0.3 * static_cast<double>(f - 1), 0.0),
                .yaw = utils::angle(0.0)
            };
            const camera::LocalConeObservation obs1 = make_local_obs(
                1,
                pose.inverse_transform_point(gate_cone_1),
                elongated_cov,
                perception::ConeColor::Orange
            );
            const camera::LocalConeObservation obs2 = make_local_obs(
                2,
                pose.inverse_transform_point(gate_cone_2),
                elongated_cov,
                perception::ConeColor::Orange
            );
            const mapping::GlobalMapResult res = gate_map.update(
                {make_matched_track(1, obs1), make_matched_track(2, obs2)},
                make_odom_result(f, pose)
            );
            EXPECT_TRUE(res.diagnostics.deduplicated_count == 0);
        }
        EXPECT_TRUE(gate_map.landmarks().size() == 2);
        EXPECT_TRUE(gate_map.landmarks()[0].status == mapping::LandmarkStatus::Confirmed);
        EXPECT_TRUE(gate_map.landmarks()[1].status == mapping::LandmarkStatus::Confirmed);
    }

    // 2. False positive detection inside the active camera FOV must transition Tentative -> Rejected.
    {
        mapping::GlobalConeMap fp_map(cal);
        const Eigen::Matrix2d cov = 0.03 * Eigen::Matrix2d::Identity();
        const camera::LocalConeObservation real_obs =
            make_local_obs(1, utils::pos2d(9.0, 1.6), cov, perception::ConeColor::Blue);
        const camera::LocalConeObservation spurious_obs =
            make_local_obs(2, utils::pos2d(7.5, -1.0), cov, perception::ConeColor::Yellow);

        // Frame 1: Both real and spurious cones are observed.
        const mapping::GlobalMapResult f1 = fp_map.update(
            {make_matched_track(1, real_obs), make_matched_track(2, spurious_obs)},
            make_odom_result(1, geometry::Pose2d::identity())
        );
        EXPECT_TRUE(f1.diagnostics.tentative_landmarks == 2);

        // Frames 2..4: Only the real Blue cone continues to be observed while the spurious Yellow cone
        // remains well inside the camera FOV without being detected.
        mapping::GlobalMapResult latest_res{};
        for (uint64_t f = 2; f <= 4; ++f) {
            latest_res = fp_map.update(
                {make_matched_track(1, real_obs)},
                make_odom_result(f, geometry::Pose2d::identity())
            );
        }
        EXPECT_TRUE(latest_res.diagnostics.confirmed_landmarks == 1);
        EXPECT_TRUE(latest_res.diagnostics.rejected_landmarks == 1);
        EXPECT_TRUE(latest_res.diagnostics.tentative_landmarks == 0);
        EXPECT_TRUE(fp_map.landmarks()[0].status == mapping::LandmarkStatus::Confirmed);
        EXPECT_TRUE(fp_map.landmarks()[1].status == mapping::LandmarkStatus::Rejected);
    }

    // 3. Disjoint-frame duplicate landmarks that converge to the same cone must be deduplicated cleanly.
    {
        mapping::GlobalConeMap dup_map(cal);
        Eigen::Matrix2d wide_cov;
        wide_cov << 0.40, 0.0,
                    0.0,  0.08;
        Eigen::Matrix2d tight_cov = 0.02 * Eigen::Matrix2d::Identity();

        // Frame 1: Landmark 1 initialized at (10.55, 1.50) with wide depth variance under Track 1.
        (void)dup_map.update(
            {make_matched_track(
                1,
                make_local_obs(1, utils::pos2d(10.55, 1.50), wide_cov, perception::ConeColor::Blue)
            )},
            make_odom_result(1, geometry::Pose2d::identity())
        );
        // Frame 2: Track 2 spawns a separate landmark at (8.55, 1.50) outside Landmark 1's 1.85m Euclidean gate.
        (void)dup_map.update(
            {make_matched_track(
                2,
                make_local_obs(1, utils::pos2d(8.55, 1.50), wide_cov, perception::ConeColor::Blue)
            )},
            make_odom_result(2, geometry::Pose2d::identity())
        );
        EXPECT_TRUE(dup_map.landmarks().size() == 2);

        // Frame 3: Track 1 gets a closer observation at (9.80, 1.50), pulling Landmark 1 toward ~9.85m.
        (void)dup_map.update(
            {make_matched_track(
                1,
                make_local_obs(1, utils::pos2d(9.80, 1.50), tight_cov, perception::ConeColor::Blue)
            )},
            make_odom_result(3, geometry::Pose2d::identity())
        );
        // Frame 4: Track 2 gets a closer observation at (9.40, 1.50), pulling Landmark 2 within 0.50m of Landmark 1.
        const mapping::GlobalMapResult merged_res = dup_map.update(
            {make_matched_track(
                2,
                make_local_obs(1, utils::pos2d(9.40, 1.50), tight_cov, perception::ConeColor::Blue)
            )},
            make_odom_result(4, geometry::Pose2d::identity())
        );

        EXPECT_TRUE(merged_res.diagnostics.deduplicated_count == 1);
        EXPECT_TRUE(merged_res.diagnostics.confirmed_landmarks == 1);
        EXPECT_TRUE(merged_res.diagnostics.rejected_landmarks == 1);
    }

    // 4. Unobservable pose (EstimatorState::Lost) must skip map updates without corrupting landmarks.
    {
        mapping::GlobalConeMap map_guard(cal);
        const Eigen::Matrix2d cov = 0.02 * Eigen::Matrix2d::Identity();
        const camera::LocalConeObservation obs =
            make_local_obs(1, utils::pos2d(8.0, 1.5), cov, perception::ConeColor::Blue);
        const odometry::OdometryResult lost_odom = make_odom_result(
            5,
            geometry::Pose2d::identity(),
            Eigen::Matrix3d::Identity(),
            odometry::EstimatorState::Lost
        );
        const mapping::GlobalMapResult res =
            map_guard.update({make_matched_track(1, obs)}, lost_odom);
        EXPECT_TRUE(map_guard.landmarks().empty());
        EXPECT_TRUE(res.associations.size() == 1);
        EXPECT_TRUE(
            res.associations[0].outcome ==
            mapping::LandmarkAssociationOutcome::UnobservablePoseSkipped
        );
    }

    // 5. High-variance re-observation after reobservation_min_frame_gap associates and preserves
    // track continuity without corrupting the landmark's anchored position or observation history.
    {
        mapping::GlobalConeMap reobs_map(cal);
        const Eigen::Matrix2d tight_cov = 0.02 * Eigen::Matrix2d::Identity();
        for (uint64_t f = 1; f <= 3; ++f) {
            (void)reobs_map.update(
                {make_matched_track(
                    1,
                    make_local_obs(1, utils::pos2d(6.0, 1.5), tight_cov, perception::ConeColor::Blue)
                )},
                make_odom_result(f, geometry::Pose2d::identity())
            );
        }
        EXPECT_TRUE(reobs_map.landmarks().size() == 1);
        EXPECT_TRUE(reobs_map.landmarks()[0].status == mapping::LandmarkStatus::Confirmed);

        // Frame 100 (>= created_frame + 90): Far-range re-observation with local_var_trace_m2 = 2.0 > 1.5
        // and slight radial depth overshoot (+0.50m) matches L#1 and locks track continuity without shifting L#1.
        Eigen::Matrix2d far_reobs_cov;
        far_reobs_cov << 1.80, 0.0,
                         0.0,  0.20;
        const mapping::GlobalMapResult far_res = reobs_map.update(
            {make_matched_track(
                9,
                make_local_obs(2, utils::pos2d(6.5, 1.5), far_reobs_cov, perception::ConeColor::Blue)
            )},
            make_odom_result(100, geometry::Pose2d::identity())
        );
        EXPECT_TRUE(far_res.diagnostics.matched_count == 1);
        EXPECT_TRUE(far_res.diagnostics.new_landmarks_count == 0);
        EXPECT_TRUE(reobs_map.landmarks()[0].observation_count == 3);
        EXPECT_TRUE(reobs_map.landmarks()[0].latest_track_id == utils::TrackId{9});
        EXPECT_TRUE(std::abs(utils::siValue(utils::x(reobs_map.landmarks()[0].position)) - 6.0) < 1.0e-6);

        // Frame 101: Once the same track approaches within max_reobservation_fusion_variance_m2 (<= 1.5),
        // the observation fuses into L#1 and appends to observation_history.
        const Eigen::Matrix2d close_reobs_cov = 0.25 * Eigen::Matrix2d::Identity();
        const mapping::GlobalMapResult close_res = reobs_map.update(
            {make_matched_track(
                9,
                make_local_obs(3, utils::pos2d(6.1, 1.5), close_reobs_cov, perception::ConeColor::Blue)
            )},
            make_odom_result(101, geometry::Pose2d::identity())
        );
        EXPECT_TRUE(close_res.diagnostics.matched_count == 1);
        EXPECT_TRUE(reobs_map.landmarks()[0].observation_count == 4);
    }

    // 6. Symmetric active-track binding: a track that currently owns L#1 within recent_track_lock_frames
    // cannot jump to a different same-pass landmark L#2 on the next frame and pull L#2 onto L#1.
    {
        mapping::GlobalConeMap sym_map(cal);
        const Eigen::Matrix2d cov = 0.04 * Eigen::Matrix2d::Identity();
        for (uint64_t f = 1; f <= 3; ++f) {
            (void)sym_map.update(
                {
                    make_matched_track(
                        1,
                        make_local_obs(1, utils::pos2d(6.0, 1.0), cov, perception::ConeColor::Blue)
                    ),
                    make_matched_track(
                        2,
                        make_local_obs(2, utils::pos2d(6.0, 2.2), cov, perception::ConeColor::Blue)
                    )
                },
                make_odom_result(f, geometry::Pose2d::identity())
            );
        }
        EXPECT_TRUE(sym_map.landmarks().size() == 2);
        const double l2_initial_y = utils::siValue(utils::y(sym_map.landmarks()[1].position));

        // Frame 4: Track 2 disappears while Track 1 produces an observation near L#2 (6.0, 2.15).
        // Because Track 1 is bound to L#1 within recent_track_lock_frames on the same pass, it must
        // not jump to L#2 or pull L#2 toward L#1.
        (void)sym_map.update(
            {make_matched_track(
                1,
                make_local_obs(3, utils::pos2d(6.0, 2.15), cov, perception::ConeColor::Blue)
            )},
            make_odom_result(4, geometry::Pose2d::identity())
        );
        EXPECT_TRUE(sym_map.landmarks()[1].latest_track_id == utils::TrackId{2});
        EXPECT_TRUE(std::abs(utils::siValue(utils::y(sym_map.landmarks()[1].position)) - l2_initial_y) < 1.0e-9);
    }

    // 7. Inter-pass loop-closure track handoff deduplication: when a current-pass duplicate L#2 is
    // spawned by Track 9 before loop closure and Track 9 then hands off onto earlier-pass Confirmed L#1,
    // L#2 is merged into L#1 and marked Rejected without double-counting L#2's local Fisher information.
    {
        mapping::GlobalConeMap handoff_map(cal);
        const Eigen::Matrix2d tight_cov = 0.02 * Eigen::Matrix2d::Identity();
        for (uint64_t f = 1; f <= 3; ++f) {
            (void)handoff_map.update(
                {make_matched_track(
                    1,
                    make_local_obs(1, utils::pos2d(8.0, 1.5), tight_cov, perception::ConeColor::Yellow)
                )},
                make_odom_result(f, geometry::Pose2d::identity())
            );
        }
        EXPECT_TRUE(handoff_map.landmarks().size() == 1);
        EXPECT_TRUE(handoff_map.landmarks()[0].status == mapping::LandmarkStatus::Confirmed);

        // Frames 100..102 (>= created_frame + 90): Before loop closure corrects pose drift, Track 9
        // projects 1.2m away from L#1 (d_maha > 3.4 mahalanobis_gate), spawning current-pass L#2.
        const Eigen::Matrix2d pass2_cov = 0.03 * Eigen::Matrix2d::Identity();
        for (uint64_t f = 100; f <= 102; ++f) {
            (void)handoff_map.update(
                {make_matched_track(
                    9,
                    make_local_obs(2, utils::pos2d(9.2, 1.5), pass2_cov, perception::ConeColor::Yellow)
                )},
                make_odom_result(f, geometry::Pose2d::identity())
            );
        }
        EXPECT_TRUE(handoff_map.landmarks().size() == 2);
        EXPECT_TRUE(handoff_map.landmarks()[1].is_active());

        // Frame 103: Loop closure pulls Track 9's projection onto L#1 at (8.05, 1.5). Track 9 hands off
        // from L#2 to L#1 and folds L#2 into L#1.
        const mapping::GlobalMapResult handoff_res = handoff_map.update(
            {make_matched_track(
                9,
                make_local_obs(4, utils::pos2d(8.05, 1.5), pass2_cov, perception::ConeColor::Yellow)
            )},
            make_odom_result(103, geometry::Pose2d::identity())
        );
        EXPECT_TRUE(handoff_res.diagnostics.matched_count == 1);
        EXPECT_TRUE(handoff_res.diagnostics.deduplicated_count == 1);
        EXPECT_TRUE(handoff_map.landmarks()[0].status == mapping::LandmarkStatus::Confirmed);
        EXPECT_TRUE(handoff_map.landmarks()[0].latest_track_id == utils::TrackId{9});
        EXPECT_TRUE(handoff_map.landmarks()[1].status == mapping::LandmarkStatus::Rejected);
        EXPECT_TRUE(handoff_map.landmarks()[0].observation_count == 7);
    }

    // 8. Distant track-jump guard: a later-pass track that owns a landmark > max_continuity_association_distance
    // (3.20m) away from an earlier-pass landmark must not hand off or merge the distant landmark into it.
    {
        mapping::GlobalConeMap jump_map(cal);
        const Eigen::Matrix2d tight_cov = 0.02 * Eigen::Matrix2d::Identity();
        for (uint64_t f = 1; f <= 3; ++f) {
            (void)jump_map.update(
                {make_matched_track(
                    1,
                    make_local_obs(1, utils::pos2d(6.0, 1.5), tight_cov, perception::ConeColor::Blue)
                )},
                make_odom_result(f, geometry::Pose2d::identity())
            );
        }
        // Frames 100..102: Track 9 spawns L#2 at (10.5, 1.5), 4.5m away from L#1 (> 3.20m continuity bound).
        for (uint64_t f = 100; f <= 102; ++f) {
            (void)jump_map.update(
                {make_matched_track(
                    9,
                    make_local_obs(2, utils::pos2d(10.5, 1.5), tight_cov, perception::ConeColor::Blue)
                )},
                make_odom_result(f, geometry::Pose2d::identity())
            );
        }
        // Frame 104 (within recent_track_lock_frames of f=102): Track 9 jumps backward to (6.05, 1.5).
        // Because L#2 is 4.5m from L#1, Track 9 must not yield/merge L#2 into L#1.
        const mapping::GlobalMapResult jump_res = jump_map.update(
            {make_matched_track(
                9,
                make_local_obs(3, utils::pos2d(6.05, 1.5), tight_cov, perception::ConeColor::Blue)
            )},
            make_odom_result(104, geometry::Pose2d::identity())
        );
        EXPECT_TRUE(jump_res.diagnostics.deduplicated_count == 0);
        EXPECT_TRUE(jump_map.landmarks()[0].is_active());
        EXPECT_TRUE(jump_map.landmarks()[1].is_active());
        EXPECT_TRUE(std::abs(utils::siValue(utils::x(jump_map.landmarks()[0].position)) - 6.0) < 1.0e-6);
    }

    // 9. Post-lock multi-pass converged fragment deduplication: two fragments created on different frames
    // with minor transition overlap that converge within 1.0 sigma after an inter-pass re-observation
    // merge cleanly once both exit recent_track_lock_frames, deduplicating any shared frame indices.
    {
        mapping::GlobalConeMap frag_map(cal);
        const Eigen::Matrix2d cov = 0.08 * Eigen::Matrix2d::Identity();
        // L#1 created at f=1, observed at f=1..4 (4 frames).
        for (uint64_t f = 1; f <= 3; ++f) {
            (void)frag_map.update(
                {make_matched_track(
                    1,
                    make_local_obs(1, utils::pos2d(8.0, 1.5), cov, perception::ConeColor::Blue)
                )},
                make_odom_result(f, geometry::Pose2d::identity())
            );
        }
        // Frame 4: Track 1 observes L#1 at (8.0, 1.5) while Track 2 initializes L#2 at (10.0, 1.5) (1 overlapping frame).
        (void)frag_map.update(
            {
                make_matched_track(
                    1,
                    make_local_obs(1, utils::pos2d(8.0, 1.5), cov, perception::ConeColor::Blue)
                ),
                make_matched_track(
                    2,
                    make_local_obs(2, utils::pos2d(10.0, 1.5), cov, perception::ConeColor::Blue)
                )
            },
            make_odom_result(4, geometry::Pose2d::identity())
        );
        for (uint64_t f = 5; f <= 7; ++f) {
            (void)frag_map.update(
                {make_matched_track(
                    2,
                    make_local_obs(2, utils::pos2d(10.0, 1.5), cov, perception::ConeColor::Blue)
                )},
                make_odom_result(f, geometry::Pose2d::identity())
            );
        }
        // Frame 100 (>= created_frame + 90): L#1 is re-observed on Pass 2.
        (void)frag_map.update(
            {make_matched_track(
                8,
                make_local_obs(1, utils::pos2d(8.0, 1.5), cov, perception::ConeColor::Blue)
            )},
            make_odom_result(100, geometry::Pose2d::identity())
        );
        // Backend loop-closure optimization pulls L#1 and L#2 to within 0.20m (< 0.65m, maha < 1.0).
        const std::vector<mapping::OptimizedLandmarkEstimate> opt_lms = {
            mapping::OptimizedLandmarkEstimate{
                .id = frag_map.landmarks()[0].id,
                .position = utils::pos2d(8.10, 1.50),
                .marginal_covariance = utils::cov2d(0.04 * Eigen::Matrix2d::Identity())
            },
            mapping::OptimizedLandmarkEstimate{
                .id = frag_map.landmarks()[1].id,
                .position = utils::pos2d(8.25, 1.50),
                .marginal_covariance = utils::cov2d(0.04 * Eigen::Matrix2d::Identity())
            }
        };
        frag_map.sync_optimized_landmarks(opt_lms, {});

        // Frame 107 (> 100 + recent_track_lock_frames): deduplicate_converged_landmarks merges L#2 into L#1
        // and deduplicates the overlapping f=4 observation record (5 + 4 - 1 = 8 unique frames).
        const mapping::GlobalMapResult post_lock_res = frag_map.update(
            {},
            make_odom_result(107, geometry::Pose2d::identity())
        );
        EXPECT_TRUE(post_lock_res.diagnostics.deduplicated_count == 1);
        EXPECT_TRUE(frag_map.landmarks()[0].status == mapping::LandmarkStatus::Confirmed);
        EXPECT_TRUE(frag_map.landmarks()[1].status == mapping::LandmarkStatus::Rejected);
        EXPECT_TRUE(frag_map.landmarks()[0].observation_count == 8);
    }

    // 10. Opposite-heading / cross-lane re-observation guard: a landmark created with vehicle heading 0 deg
    // must NOT be matched when approached later from an opposite lane heading (~180 deg), even if world positions overlap.
    {
        mapping::GlobalConeMap heading_map(cal);
        const Eigen::Matrix2d cov = 0.03 * Eigen::Matrix2d::Identity();
        for (uint64_t f = 1; f <= 3; ++f) {
            (void)heading_map.update(
                {make_matched_track(
                    1,
                    make_local_obs(1, utils::pos2d(6.0, 1.5), cov, perception::ConeColor::Blue)
                )},
                make_odom_result(f, geometry::Pose2d::identity())
            );
        }
        EXPECT_TRUE(heading_map.landmarks().size() == 1);
        EXPECT_TRUE(heading_map.landmarks()[0].status == mapping::LandmarkStatus::Confirmed);

        // Frame 110: Vehicle drives in the opposite direction (yaw = 175 deg) at (12.0, 3.0) and observes a cone
        // that projects right onto (6.0, 1.5). Because the heading differs by 175 deg (> 22 deg gate), it must
        // not associate with L#1.
        const geometry::Pose2d opposite_pose{
            .translation = utils::pos2d(12.0, 3.0),
            .yaw = utils::degAngle(175.0)
        };
        const utils::Position2d local_from_opposite =
            opposite_pose.inverse_transform_point(utils::pos2d(6.0, 1.5));
        const mapping::GlobalMapResult opp_res = heading_map.update(
            {make_matched_track(
                9,
                make_local_obs(2, local_from_opposite, cov, perception::ConeColor::Blue)
            )},
            make_odom_result(110, opposite_pose)
        );
        EXPECT_TRUE(opp_res.diagnostics.matched_count == 0);
        EXPECT_TRUE(opp_res.diagnostics.new_landmarks_count == 1);
        EXPECT_TRUE(heading_map.landmarks().size() == 2);
    }

    // 11. Two-phase 2-color constellation loop closure under large open-loop translational drift:
    // when >= 4 Confirmed landmarks (Blue + Yellow) are revisited after reobservation_min_frame_gap with
    // 4.2m of open-loop pose drift (> 1.85m single-cone gate), constellation alignment recovers the pose
    // and matches all 4 landmarks without spawning duplicates.
    {
        mapping::GlobalConeMap const_map(cal);
        loop_closure::LoopCloser const_lc;
        const Eigen::Matrix2d cov = 0.02 * Eigen::Matrix2d::Identity();
        const std::vector<std::pair<utils::Position2d, perception::ConeColor>> gate_cones = {
            {utils::pos2d(5.0,  1.8), perception::ConeColor::Blue},
            {utils::pos2d(5.2, -1.8), perception::ConeColor::Yellow},
            {utils::pos2d(9.0,  2.0), perception::ConeColor::Blue},
            {utils::pos2d(9.3, -1.7), perception::ConeColor::Yellow}
        };
        for (uint64_t f = 1; f <= 3; ++f) {
            std::vector<tracking::ConeTrack> tracks;
            for (size_t i = 0; i < gate_cones.size(); ++i) {
                tracks.push_back(make_matched_track(
                    i + 1,
                    make_local_obs(i + 1, gate_cones[i].first, cov, gate_cones[i].second)
                ));
            }
            (void)loop_closure::step_map_with_loop_closure(
                const_map,
                const_lc,
                tracks,
                make_odom_result(f, geometry::Pose2d::identity())
            );
        }
        EXPECT_TRUE(const_map.landmarks().size() == 4);

        // Frame 105: True vehicle is at (0, 0, 0 deg), but drifted odometry reports (+3.2m, -2.5m, +4 deg) (4.06m drift).
        const geometry::Pose2d drifted_pose{
            .translation = utils::pos2d(3.2, -2.5),
            .yaw = utils::degAngle(4.0)
        };
        std::vector<tracking::ConeTrack> pass2_tracks;
        for (size_t i = 0; i < gate_cones.size(); ++i) {
            pass2_tracks.push_back(make_matched_track(
                20 + i,
                make_local_obs(20 + i, gate_cones[i].first, cov, gate_cones[i].second)
            ));
        }
        const loop_closure::MapLoopClosureStepResult loop_res =
            loop_closure::step_map_with_loop_closure(
                const_map,
                const_lc,
                pass2_tracks,
                make_odom_result(105, drifted_pose)
            );
        EXPECT_TRUE(loop_res.map.diagnostics.matched_count == 4);
        EXPECT_TRUE(loop_res.map.diagnostics.new_landmarks_count == 0);
        EXPECT_TRUE(const_map.landmarks().size() == 4);

        // Frame 106: In a tight corner immediately after loop acquisition, only 2 single-color (Blue) cones
        // are visible with fresh track IDs. Stateful closed-loop hold must keep inter-pass re-observation
        // enabled so they match the existing Pass-1 Blue landmarks without spawning duplicate ghost landmarks.
        std::vector<tracking::ConeTrack> corner_tracks = {
            make_matched_track(
                30,
                make_local_obs(30, gate_cones[0].first, cov, perception::ConeColor::Blue)
            ),
            make_matched_track(
                31,
                make_local_obs(31, gate_cones[2].first, cov, perception::ConeColor::Blue)
            )
        };
        const loop_closure::MapLoopClosureStepResult corner_res =
            loop_closure::step_map_with_loop_closure(
                const_map,
                const_lc,
                corner_tracks,
                make_odom_result(106, geometry::Pose2d::identity())
            );
        EXPECT_TRUE(corner_res.map.diagnostics.matched_count == 2);
        EXPECT_TRUE(corner_res.map.diagnostics.new_landmarks_count == 0);
        EXPECT_TRUE(const_map.landmarks().size() == 4);
    }
}

void test_video_sequence_global_map_stability() {
    const std::string video_path = "input/bcn_trackdrive/video.mp4";
    const std::string config_path = "input/bcn_trackdrive/camera_config.yaml";
    if (!std::filesystem::exists(video_path) ||
        !std::filesystem::exists(config_path) ||
        !std::filesystem::exists("models/yolov9t_fsoco.onnx")) {
        std::println("Skipping video sequence global map check (input files not found in cwd).");
        return;
    }

    const YAML::Node config_root = YAML::LoadFile(config_path);
    const perception::RoiConfig roi_config = config::load_roi_config(config_root);
    const perception::RoiMask roi_mask(roi_config);
    const camera::CameraCalibration camera_cal =
        config::load_camera_calibration(config_root);
    const camera::GroundProjector local_mapper(camera_cal);
    perception::YoloConeDetector detector;
    tracking::ConeTracker tracker(camera_cal);
    odometry::MonocularOdometry odometry_estimator(camera_cal);
    mapping::GlobalConeMap global_map(camera_cal, {}, roi_mask);

    cv::VideoCapture cap(video_path);
    EXPECT_TRUE(cap.isOpened());
    const double fps = std::max(1.0, cap.get(cv::CAP_PROP_FPS));
    const utils::Duration dt = utils::duration(1.0 / fps);

    // Record each landmark's position when it first reaches >= 5 observations (or close-range refinement)
    // and compare with its final position after the car passes it.
    std::unordered_map<utils::LandmarkId, utils::Position2d> anchor_positions;
    size_t total_matched_associations = 0;
    size_t cross_track_reassociations = 0;

    constexpr int32_t num_eval_frames = 120;
    cv::Mat frame;
    mapping::GlobalMapResult last_map_res{};

    for (int32_t f = 0; f < num_eval_frames && cap.read(frame); ++f) {
        const cv::Mat masked = roi_mask.apply(frame);
        const std::vector<perception::ConeDetection> dets = detector.detect(masked);
        const std::vector<camera::LocalConeObservation> obs = perception::project_detections_to_ground(local_mapper, dets);
        const tracking::TrackingResult tr =
            tracker.update(obs, utils::FrameIndex{static_cast<uint64_t>(f + 1)}, dt);
        const odometry::OdometryResult ores = odometry_estimator.update(
            tr.tracks,
            utils::FrameIndex{static_cast<uint64_t>(f + 1)},
            dt
        );
        last_map_res = global_map.update(tr.tracks, ores);

        total_matched_associations += last_map_res.diagnostics.matched_count;

        for (const mapping::GlobalLandmark& lm : global_map.landmarks()) {
            const Eigen::Vector2d pos_m = utils::siValue(lm.position);
            EXPECT_TRUE(std::isfinite(pos_m.x()) && std::isfinite(pos_m.y()));
            EXPECT_TRUE(utils::siValue(lm.marginal_covariance).allFinite());

            // Anchor each confirmed landmark once it has been localized within passing range (<= 10m, >= 5 obs).
            const double latest_local_range_m = lm.observation_history.empty()
                ? 100.0
                : utils::siValue(utils::norm(lm.observation_history.back().local_observation.position));
            if (lm.status == mapping::LandmarkStatus::Confirmed &&
                lm.observation_count >= 5 &&
                latest_local_range_m <= 10.0 &&
                !anchor_positions.contains(lm.id)) {
                anchor_positions.emplace(lm.id, lm.position);
            }
        }
    }

    // Check how many confirmed landmarks were observed by more than one TrackId, and measure positional stability.
    std::vector<double> position_drifts_m;
    for (const mapping::GlobalLandmark& lm : global_map.landmarks()) {
        if (lm.status != mapping::LandmarkStatus::Confirmed) {
            continue;
        }
        std::unordered_set<utils::TrackId> distinct_tracks;
        for (const mapping::LandmarkObservationRecord& rec : lm.observation_history) {
            distinct_tracks.insert(rec.track_id);
        }
        if (distinct_tracks.size() > 1) {
            ++cross_track_reassociations;
        }
        if (const auto it = anchor_positions.find(lm.id); it != anchor_positions.end()) {
            const double shift_m =
                utils::siValue(utils::distance(lm.position, it->second));
            position_drifts_m.push_back(shift_m);
        }
    }

    std::ranges::sort(position_drifts_m);
    const double median_shift_m = position_drifts_m.empty()
        ? 0.0
        : 0.5 * (position_drifts_m[(position_drifts_m.size() - 1) / 2] +
                 position_drifts_m[position_drifts_m.size() / 2]);

    std::println(
        "[Video Global Map Check (f=0..120)] confirmed: {} | tentative: {} | rejected: {} | matched obs: {} | multi-track landmarks: {} | median post-confirm shift: {:.3f}m",
        last_map_res.diagnostics.confirmed_landmarks,
        last_map_res.diagnostics.tentative_landmarks,
        last_map_res.diagnostics.rejected_landmarks,
        total_matched_associations,
        cross_track_reassociations,
        median_shift_m
    );

    EXPECT_TRUE(last_map_res.diagnostics.confirmed_landmarks >= 15);
    EXPECT_TRUE(total_matched_associations >= 650);
    EXPECT_TRUE(!position_drifts_m.empty());
    EXPECT_TRUE(median_shift_m < 0.35);

    // 2. Evaluate mid-lap cornering segment (frames 300..380) to verify landmark stability under high yaw rate.
    tracker.reset();
    odometry_estimator.reset();
    global_map.reset();
    cap.set(cv::CAP_PROP_POS_FRAMES, 300.0);

    std::unordered_map<utils::LandmarkId, utils::Position2d> corner_anchors;
    size_t corner_matched_associations = 0;
    mapping::GlobalMapResult last_corner_res{};

    for (int32_t f = 0; f < 80 && cap.read(frame); ++f) {
        const cv::Mat masked = roi_mask.apply(frame);
        const std::vector<perception::ConeDetection> dets = detector.detect(masked);
        const std::vector<camera::LocalConeObservation> obs = perception::project_detections_to_ground(local_mapper, dets);
        const tracking::TrackingResult tr =
            tracker.update(obs, utils::FrameIndex{static_cast<uint64_t>(f + 1)}, dt);
        const odometry::OdometryResult ores = odometry_estimator.update(
            tr.tracks,
            utils::FrameIndex{static_cast<uint64_t>(f + 1)},
            dt
        );
        last_corner_res = global_map.update(tr.tracks, ores);

        corner_matched_associations += last_corner_res.diagnostics.matched_count;

        for (const mapping::GlobalLandmark& lm : global_map.landmarks()) {
            const double latest_local_range_m = lm.observation_history.empty()
                ? 100.0
                : utils::siValue(utils::norm(lm.observation_history.back().local_observation.position));
            if (lm.status == mapping::LandmarkStatus::Confirmed &&
                lm.observation_count >= 5 &&
                latest_local_range_m <= 10.0 &&
                !corner_anchors.contains(lm.id)) {
                corner_anchors.emplace(lm.id, lm.position);
            }
        }
    }

    std::vector<double> corner_drifts_m;
    for (const mapping::GlobalLandmark& lm : global_map.landmarks()) {
        if (lm.status != mapping::LandmarkStatus::Confirmed) {
            continue;
        }
        if (const auto it = corner_anchors.find(lm.id); it != corner_anchors.end()) {
            corner_drifts_m.push_back(utils::siValue(utils::distance(lm.position, it->second)));
        }
    }
    std::ranges::sort(corner_drifts_m);
    const double corner_median_shift_m = corner_drifts_m.empty()
        ? 0.0
        : corner_drifts_m[corner_drifts_m.size() / 2];

    std::println(
        "[Corner Global Map Check (f=300..380)] confirmed: {} | tentative: {} | rejected: {} | matched obs: {} | median post-confirm shift: {:.3f}m",
        last_corner_res.diagnostics.confirmed_landmarks,
        last_corner_res.diagnostics.tentative_landmarks,
        last_corner_res.diagnostics.rejected_landmarks,
        corner_matched_associations,
        corner_median_shift_m
    );

    EXPECT_TRUE(last_corner_res.diagnostics.confirmed_landmarks >= 12);
    EXPECT_TRUE(corner_matched_associations >= 350);
    EXPECT_TRUE(!corner_drifts_m.empty());
    EXPECT_TRUE(corner_median_shift_m < 0.35);
}

void test_low_obs_visibility_pruning_and_high_variance_demotion() {
    const camera::CameraCalibration cal = make_test_calibration();
    mapping::GlobalMapConfig cfg;
    cfg.min_observations_to_confirm = 3;
    cfg.existence.confirmed_verification_max_range = utils::length(8.5);
    cfg.max_initialization_variance = utils::area(3.5);

    // 1. A 3-obs Confirmed phantom landmark (even observed at < 9.5m) must decay below
    //    reject_log_odds and transition Confirmed -> Rejected when the camera perception
    //    channel is active (observing another real cone) while the phantom remains absent
    //    inside the unmasked close verification window.
    mapping::GlobalConeMap gmap(cal, cfg);
    const Eigen::Matrix2d small_cov = 0.04 * Eigen::Matrix2d::Identity();
    const auto real_obs =
        make_local_obs(100, utils::pos2d(7.5, -1.8), small_cov, perception::ConeColor::Blue);
    const auto real_trk = make_matched_track(10, real_obs, tracking::TrackState::Confirmed);
    for (uint64_t f = 1; f <= 3; ++f) {
        const auto odom = make_odom_result(f, geometry::Pose2d::identity());
        const auto phantom_obs =
            make_local_obs(f, utils::pos2d(6.0, 1.5), small_cov, perception::ConeColor::Yellow);
        const auto phantom_trk = make_matched_track(1, phantom_obs, tracking::TrackState::Confirmed);
        (void)gmap.update({phantom_trk, real_trk}, odom);
    }
    EXPECT_TRUE(gmap.landmarks().size() == 2);
    EXPECT_TRUE(gmap.landmarks()[0].status == mapping::LandmarkStatus::Confirmed);

    for (uint64_t f = 4; f <= 13; ++f) {
        const auto odom = make_odom_result(f, geometry::Pose2d::identity());
        (void)gmap.update({real_trk}, odom);
    }
    EXPECT_TRUE(gmap.landmarks()[0].status == mapping::LandmarkStatus::Rejected);
    EXPECT_TRUE(gmap.landmarks()[1].status == mapping::LandmarkStatus::Confirmed);

    // 2. A 3-obs Confirmed far-field peripheral landmark (r > 9.5m, |y| = 7.5m) must be pruned
    //    when the vehicle passes it in Pass 1 without ever obtaining a close-range verification.
    mapping::GlobalConeMap gmap2(cal, cfg);
    for (uint64_t f = 1; f <= 3; ++f) {
        const auto odom = make_odom_result(f, geometry::Pose2d::identity());
        const auto obs = make_local_obs(f, utils::pos2d(8.0, -7.5), small_cov, perception::ConeColor::Yellow);
        const auto trk = make_matched_track(2, obs, tracking::TrackState::Confirmed);
        (void)gmap2.update({trk}, odom);
    }
    EXPECT_TRUE(gmap2.landmarks()[0].status == mapping::LandmarkStatus::Confirmed);
    // Vehicle drives past x = 8.0m (to x = 10.0m) after max_tentative_unseen_frames with 0 detections.
    const auto odom_past = make_odom_result(
        35,
        geometry::Pose2d{.translation = utils::pos2d(10.0, 0.0), .yaw = utils::angle(0.0)}
    );
    (void)gmap2.update({}, odom_past);
    EXPECT_TRUE(gmap2.landmarks()[0].status == mapping::LandmarkStatus::Rejected);
}

void test_sync_optimized_landmarks_preserves_local_information_against_global_drift() {
    const camera::CameraCalibration cal = make_test_calibration();
    mapping::GlobalConeMap gmap(cal);

    Eigen::Matrix2d aniso_cov = Eigen::Matrix2d::Zero();
    aniso_cov(0, 0) = 0.09; // depth variance
    aniso_cov(1, 1) = 0.01; // lateral bearing variance

    // Accumulate 10 consistent observations at world (6.0, 1.8) -> tight local_information.
    for (uint64_t f = 1; f <= 10; ++f) {
        const auto obs = make_local_obs(f, utils::pos2d(6.0, 1.8), aniso_cov, perception::ConeColor::Blue);
        const auto trk = make_matched_track(1, obs, tracking::TrackState::Confirmed);
        (void)gmap.update({trk}, make_odom_result(f, geometry::Pose2d::identity()));
    }
    EXPECT_TRUE(gmap.landmarks().size() == 1);
    const Eigen::Matrix2d info_before = gmap.landmarks()[0].local_information;
    const double trace_before = info_before.trace();
    const double det_before = info_before.determinant();
    EXPECT_TRUE(trace_before > 50.0);

    // Sync a SLAM estimate carrying large global open-loop pose covariance from T_0 (8.0 m^2 per axis)
    // and a +25 deg loop-closure heading rotation.
    const std::vector<mapping::OptimizedLandmarkEstimate> opt_ests = {
        mapping::OptimizedLandmarkEstimate{
            .id = gmap.landmarks()[0].id,
            .position = utils::pos2d(6.0, 1.8),
            .marginal_covariance = utils::cov2d(8.0 * Eigen::Matrix2d::Identity())
        }
    };
    const std::vector<odometry::TrajectoryNode> opt_traj = {
        odometry::TrajectoryNode{
            .pose_id = utils::PoseId{1},
            .frame_index = utils::FrameIndex{1},
            .world_from_vehicle = geometry::Pose2d{
                .translation = utils::pos2d(0.0, 0.0),
                .yaw = utils::degAngle(25.0)
            }
        }
    };
    gmap.sync_optimized_landmarks(opt_ests, opt_traj);

    const Eigen::Matrix2d info_after = gmap.landmarks()[0].local_information;
    // Orthogonal SO(2) similarity transform must preserve trace and determinant of local_information,
    // NEVER collapsing it to (8.0 * I_2)^{-1} (trace 0.25)!
    EXPECT_TRUE(std::abs(info_after.trace() - trace_before) < 1.0e-9);
    EXPECT_TRUE(std::abs(info_after.determinant() - det_before) < 1.0e-6);

    // A single subsequent +0.60m noisy observation on frame 11 must be heavily damped by the 10-frame
    // accumulated local Fisher information (shifting < 0.12m), rather than yanking > 0.50m!
    const auto perturbed_obs =
        make_local_obs(11, utils::pos2d(6.60, 1.8), aniso_cov, perception::ConeColor::Blue);
    const auto perturbed_trk = make_matched_track(1, perturbed_obs, tracking::TrackState::Confirmed);
    (void)gmap.update({perturbed_trk}, make_odom_result(11, geometry::Pose2d::identity()));

    const double shift_m =
        utils::siValue(utils::distance(gmap.landmarks()[0].position, utils::pos2d(6.0, 1.8)));
    EXPECT_TRUE(shift_m < 0.12);
}

} // namespace

int main() {
    test_point_transform_and_covariance_propagation_jacobians();
    test_landmark_initialization_and_separate_track_landmark_ids();
    test_probabilistic_fusion_and_covariance_distinction();
    test_anti_merge_false_landmark_rejection_and_deduplication();
    test_low_obs_visibility_pruning_and_high_variance_demotion();
    test_sync_optimized_landmarks_preserves_local_information_against_global_drift();
    test_video_sequence_global_map_stability();

    if (g_failures > 0) {
        std::println(stderr, "{} test check(s) failed.", g_failures);
        return 1;
    }
    std::println("All persistent global cone map unit and video sequence tests passed.");
    return 0;
}
