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
#include <Eigen/Eigenvalues>
#include <opencv2/videoio.hpp>
#include <yaml-cpp/yaml.h>

#include "geometry/frames.hpp"
#include "camera/camera_calibration.hpp"
#include "camera/ground_projector.hpp"
#include "config/camera_config_io.hpp"
#include "perception/detection_projector.hpp"
#include "odometry/monocular_odometry.hpp"
#include "odometry/se2_registration.hpp"
#include "perception/cone_detector.hpp"
#include "perception/roi_mask.hpp"
#include "perception/yolo_cone_detector.hpp"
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

camera::LocalConeObservation make_obs(
    uint64_t det_id,
    const utils::Position2d& pos,
    const Eigen::Matrix2d& cov_m2,
    perception::ConeColor color = perception::ConeColor::Blue
) {
    return camera::LocalConeObservation{
        .detection_id = utils::DetectionId{det_id},
        .position = pos,
        .covariance = utils::cov2d(cov_m2),
        .color = color,
        .confidence = 0.92f,
        .bbox = camera::ImageRect{400, 400, 30, 50},
        .base_uv = camera::PixelPoint{415.0f, 450.0f},
        .sigma_u_px = 2.0,
        .sigma_v_px = 2.5
    };
}

odometry::ConeCorrespondence make_correspondence(
    uint64_t track_id,
    const utils::Position2d& prev_pos,
    const utils::Position2d& curr_pos,
    const Eigen::Matrix2d& prev_cov_m2 = 0.02 * Eigen::Matrix2d::Identity(),
    const Eigen::Matrix2d& curr_cov_m2 = 0.02 * Eigen::Matrix2d::Identity()
) {
    const double trace_m2 = prev_cov_m2.trace() + curr_cov_m2.trace();
    return odometry::ConeCorrespondence{
        .track_id = utils::TrackId{track_id},
        .track_state = tracking::TrackState::Confirmed,
        .prev_observation = make_obs(track_id, prev_pos, prev_cov_m2),
        .curr_observation = make_obs(track_id, curr_pos, curr_cov_m2),
        .consensus_priority = 1.0 / std::max(1.0e-4, trace_m2)
    };
}

void test_coordinate_frames_and_se2_identities() {
    // 1. Angle wrapping into (-pi, pi].
    const utils::Angle wrapped_pi =
        geometry::wrap_angle(utils::angle(-std::numbers::pi));
    EXPECT_TRUE(std::abs(utils::siValue(wrapped_pi) - std::numbers::pi) < 1.0e-12);
    const utils::Angle wrapped_3pi =
        geometry::wrap_angle(utils::angle(3.0 * std::numbers::pi));
    EXPECT_TRUE(std::abs(utils::siValue(wrapped_3pi) - std::numbers::pi) < 1.0e-12);

    // 2. SE(2) group identities: T * T^{-1} == I and point transform roundtrips.
    const geometry::Pose2d pose_a{
        .translation = utils::pos2d(4.2, -1.7),
        .yaw = utils::degAngle(28.5)
    };
    const geometry::Pose2d pose_b{
        .translation = utils::pos2d(1.5, 0.4),
        .yaw = utils::degAngle(-12.0)
    };

    const geometry::Pose2d ident = pose_a.compose(pose_a.inverse());
    EXPECT_TRUE(utils::norm(ident.translation) < utils::length(1.0e-12));
    EXPECT_TRUE(std::abs(utils::siValue(ident.yaw)) < 1.0e-12);

    const utils::Position2d pt_local = utils::pos2d(7.5, -2.3);
    const utils::Position2d pt_world = pose_a.transform_point(pt_local);
    const utils::Position2d pt_roundtrip = pose_a.inverse_transform_point(pt_world);
    EXPECT_TRUE(utils::distance(pt_roundtrip, pt_local) < utils::length(1.0e-12));

    const geometry::Pose2d rel_ab =
        geometry::Pose2d::between(pose_a, pose_a.compose(pose_b));
    EXPECT_TRUE(utils::distance(rel_ab.translation, pose_b.translation) < utils::length(1.0e-12));
    EXPECT_TRUE(std::abs(utils::siValue(rel_ab.yaw - pose_b.yaw)) < 1.0e-12);

    // 3. Check compose_with_jacobians against central finite differences.
    Eigen::Matrix3d j_a;
    Eigen::Matrix3d j_b;
    const geometry::Pose2d composed =
        geometry::compose_with_jacobians(pose_a, pose_b, j_a, j_b);
    EXPECT_TRUE(utils::distance(composed.translation, (pose_a * pose_b).translation) < utils::length(1.0e-12));

    constexpr double eps = 1.0e-6;
    for (int32_t col = 0; col < 3; ++col) {
        Eigen::Vector3d delta = Eigen::Vector3d::Zero();
        delta(col) = eps;

        const geometry::Pose2d a_plus = pose_a.plus(delta).compose(pose_b);
        const geometry::Pose2d a_minus = pose_a.plus(-delta).compose(pose_b);
        Eigen::Vector3d num_da;
        num_da.head<2>() =
            (utils::siValue(a_plus.translation) - utils::siValue(a_minus.translation)) / (2.0 * eps);
        num_da(2) =
            utils::siValue(geometry::wrap_angle(a_plus.yaw - a_minus.yaw)) / (2.0 * eps);
        EXPECT_TRUE((j_a.col(col) - num_da).norm() < 1.0e-6);

        const geometry::Pose2d b_plus = pose_a.compose(pose_b.plus(delta));
        const geometry::Pose2d b_minus = pose_a.compose(pose_b.plus(-delta));
        Eigen::Vector3d num_db;
        num_db.head<2>() =
            (utils::siValue(b_plus.translation) - utils::siValue(b_minus.translation)) / (2.0 * eps);
        num_db(2) =
            utils::siValue(geometry::wrap_angle(b_plus.yaw - b_minus.yaw)) / (2.0 * eps);
        EXPECT_TRUE((j_b.col(col) - num_db).norm() < 1.0e-6);
    }

    // 4. SE(3) CameraToVehicleTransform point and ray roundtrips.
    const camera::CameraCalibration cal = make_test_calibration();
    const geometry::CameraToVehicleTransform cam_to_veh =
        cal.camera_to_vehicle_transform();
    const utils::Position3d pt_cam = utils::pos3d(1.2, -0.5, 9.4);
    const utils::Position3d pt_veh = cam_to_veh.camera_to_vehicle_point(pt_cam);
    const utils::Position3d pt_cam_back = cam_to_veh.vehicle_to_camera_point(pt_veh);
    EXPECT_TRUE(utils::distance(pt_cam_back, pt_cam) < utils::length(1.0e-12));

    const Eigen::Vector3d ray_cam(0.15, 0.22, 1.0);
    const Eigen::Vector3d ray_veh = cam_to_veh.camera_to_vehicle_ray(ray_cam);
    const Eigen::Vector3d ray_cam_back = cam_to_veh.vehicle_to_camera_ray(ray_veh);
    EXPECT_TRUE((ray_cam_back - ray_cam).norm() < 1.0e-12);
}

void test_baseline_kabsch_svd_solver() {
    const geometry::Pose2d true_delta{
        .translation = utils::pos2d(0.42, 0.05),
        .yaw = utils::degAngle(3.2)
    };

    const std::vector<utils::Position2d> curr_pts = {
        utils::pos2d(6.0,  1.8),
        utils::pos2d(6.5, -1.7),
        utils::pos2d(11.0, 2.0),
        utils::pos2d(12.0, -1.9)
    };

    std::vector<odometry::ConeCorrespondence> corrs;
    for (size_t i = 0; i < curr_pts.size(); ++i) {
        const utils::Position2d prev_pt = true_delta.transform_point(curr_pts[i]);
        corrs.push_back(make_correspondence(i + 1, prev_pt, curr_pts[i]));
    }

    std::vector<Eigen::Vector2d> src_pts;
    std::vector<Eigen::Vector2d> dst_pts;
    std::vector<double> weights;
    for (const odometry::ConeCorrespondence& c : corrs) {
        src_pts.push_back(utils::siValue(c.curr_observation.position));
        dst_pts.push_back(utils::siValue(c.prev_observation.position));
        weights.push_back(c.consensus_priority);
    }
    const std::optional<geometry::Pose2d> kabsch_est =
        geometry::solve_weighted_kabsch_se2(src_pts, dst_pts, weights);
    EXPECT_TRUE(kabsch_est.has_value());
    if (kabsch_est.has_value()) {
        EXPECT_TRUE(
            utils::distance(kabsch_est->translation, true_delta.translation) < utils::length(1.0e-10)
        );
        EXPECT_TRUE(
            std::abs(utils::siValue(kabsch_est->yaw - true_delta.yaw)) < 1.0e-10
        );
    }

    // Fewer than 2 correspondences must return std::nullopt.
    const std::vector<Eigen::Vector2d> one_src = {src_pts.front()};
    const std::vector<Eigen::Vector2d> one_dst = {dst_pts.front()};
    EXPECT_TRUE(!geometry::solve_weighted_kabsch_se2(one_src, one_dst).has_value());

    // Verify closed-form non-holonomic SE(2) solver recovers circular-arc vehicle motion
    // without trading yaw rotation for lateral crabbing on forward-looking cones.
    const double arc_dx = 0.36;
    const double arc_dpsi = utils::siValue(utils::degAngle(2.4));
    const geometry::Pose2d true_arc_pose{
        .translation = utils::pos2d(arc_dx, 0.5 * arc_dx * arc_dpsi),
        .yaw = utils::angle(arc_dpsi)
    };
    std::vector<odometry::ConeCorrespondence> arc_corrs;
    for (size_t i = 0; i < curr_pts.size(); ++i) {
        const utils::Position2d prev_pt = true_arc_pose.transform_point(curr_pts[i]);
        arc_corrs.push_back(make_correspondence(i + 1, prev_pt, curr_pts[i]));
    }
    const std::optional<geometry::Pose2d> nh_est =
        odometry::solve_nonholonomic_se2(arc_corrs);
    EXPECT_TRUE(nh_est.has_value());
    if (nh_est.has_value()) {
        EXPECT_TRUE(
            utils::distance(nh_est->translation, true_arc_pose.translation) <
            utils::length(1.0e-3)
        );
        EXPECT_TRUE(
            std::abs(utils::degValue(nh_est->yaw - true_arc_pose.yaw)) < 0.05
        );
    }
}

void test_analytical_jacobian_vs_finite_differences() {
    Eigen::Matrix2d cov_prev;
    cov_prev << 0.08, 0.02,
                0.02, 0.03;
    Eigen::Matrix2d cov_curr;
    cov_curr << 0.11, -0.015,
               -0.015, 0.025;

    const odometry::ConeCorrespondence corr = make_correspondence(
        1,
        utils::pos2d(9.2, -1.6),
        utils::pos2d(8.7, -1.8),
        cov_prev,
        cov_curr
    );
    const geometry::Pose2d test_pose{
        .translation = utils::pos2d(0.38, -0.04),
        .yaw = utils::degAngle(2.4)
    };

    const odometry::Se2ResidualEvaluation eval =
        odometry::evaluate_se2_residual_and_jacobian(corr, test_pose);

    constexpr double eps = 1.0e-6;
    Eigen::Matrix<double, 2, 3> num_jacobian = Eigen::Matrix<double, 2, 3>::Zero();
    for (int32_t col = 0; col < 3; ++col) {
        Eigen::Vector3d delta = Eigen::Vector3d::Zero();
        delta(col) = eps;
        const Eigen::Vector2d r_plus =
            odometry::evaluate_se2_residual_and_jacobian(corr, test_pose.plus(delta)).residual_m;
        const Eigen::Vector2d r_minus =
            odometry::evaluate_se2_residual_and_jacobian(corr, test_pose.plus(-delta)).residual_m;
        num_jacobian.col(col) = (r_plus - r_minus) / (2.0 * eps);
    }

    EXPECT_TRUE((eval.jacobian - num_jacobian).norm() < 1.0e-7);
}

void test_anisotropic_refinement_and_outlier_rejection() {
    const geometry::Pose2d true_delta{
        .translation = utils::pos2d(0.35, -0.02),
        .yaw = utils::degAngle(-2.5)
    };
    const utils::Duration dt = utils::duration(1.0 / 24.0);

    const std::vector<utils::Position2d> curr_pts = {
        utils::pos2d(5.0,  1.6),
        utils::pos2d(5.2, -1.6),
        utils::pos2d(9.5,  1.7),
        utils::pos2d(10.0, -1.7),
        utils::pos2d(15.0, 1.8)
    };

    std::vector<odometry::ConeCorrespondence> corrs;
    for (size_t i = 0; i < curr_pts.size(); ++i) {
        utils::Position2d prev_pt = true_delta.transform_point(curr_pts[i]);
        Eigen::Matrix2d cov = 0.008 * Eigen::Matrix2d::Identity();

        // Give the 5th cone an elongated longitudinal variance and inject a 0.65m longitudinal noise bias,
        // and verify that lateral observation covariance is also respected.
        if (i == 4) {
            cov(0, 0) = 1.20;
            cov(1, 1) = 0.01;
            prev_pt = utils::vector2(utils::x(prev_pt) + utils::length(0.65), utils::y(prev_pt));
        }
        corrs.push_back(make_correspondence(i + 1, prev_pt, curr_pts[i], cov, cov));
    }

    // Verify that increasing lateral observation covariance cov(1, 1) increases the evaluated residual variance S(1, 1).
    Eigen::Matrix2d high_lat_cov = 0.01 * Eigen::Matrix2d::Identity();
    high_lat_cov(1, 1) = 0.50;
    const odometry::ConeCorrespondence high_lat_corr = make_correspondence(
        10,
        curr_pts[0],
        curr_pts[0],
        high_lat_cov,
        high_lat_cov
    );
    const odometry::Se2ResidualEvaluation high_lat_eval =
        odometry::evaluate_se2_residual_and_jacobian(high_lat_corr, geometry::Pose2d::identity());
    EXPECT_TRUE(high_lat_eval.combined_covariance_m2(1, 1) >= 1.0);

    // Compare unweighted Kabsch vs. anisotropic covariance-weighted refinement.
    std::vector<Eigen::Vector2d> src_pts;
    std::vector<Eigen::Vector2d> dst_pts;
    for (odometry::ConeCorrespondence& c : corrs) {
        c.consensus_priority = 1.0;
        src_pts.push_back(utils::siValue(c.curr_observation.position));
        dst_pts.push_back(utils::siValue(c.prev_observation.position));
    }
    const std::optional<geometry::Pose2d> kabsch_pose =
        geometry::solve_weighted_kabsch_se2(src_pts, dst_pts);
    const geometry::Pose2d refined_pose = odometry::refine_weighted_se2(
        corrs,
        {0, 1, 2, 3, 4},
        *kabsch_pose
    );

    const double kabsch_err_m =
        utils::siValue(utils::distance(kabsch_pose->translation, true_delta.translation));
    const double refined_err_m =
        utils::siValue(utils::distance(refined_pose.translation, true_delta.translation));
    EXPECT_TRUE(refined_err_m < 0.25 * kabsch_err_m);
    EXPECT_TRUE(refined_err_m < 0.02);

    // Now inject a gross 4.5m outlier correspondence and verify estimate_relative_pose rejects it cleanly.
    corrs.push_back(make_correspondence(
        99,
        utils::pos2d(3.0, -5.5),
        utils::pos2d(11.0, 2.5),
        0.02 * Eigen::Matrix2d::Identity(),
        0.02 * Eigen::Matrix2d::Identity()
    ));

    const odometry::RegistrationResult reg_res =
        odometry::estimate_relative_pose(corrs, dt);
    EXPECT_TRUE(reg_res.status == odometry::RegistrationStatus::Success);
    EXPECT_TRUE(reg_res.inlier_count == 5);
    EXPECT_TRUE(reg_res.outlier_count == 1);
    EXPECT_TRUE(
        utils::distance(reg_res.relative_pose.translation, true_delta.translation) <
        utils::length(0.025)
    );
    EXPECT_TRUE(
        std::abs(utils::degValue(reg_res.relative_pose.yaw - true_delta.yaw)) < 0.25
    );
}

void test_degeneracy_and_observability_policies() {
    const utils::Duration dt = utils::duration(1.0 / 24.0);

    // 1. Insufficient correspondences (< 2 cones).
    const odometry::RegistrationResult too_few = odometry::estimate_relative_pose(
        {make_correspondence(1, utils::pos2d(6.0, 1.5), utils::pos2d(5.7, 1.5))},
        dt
    );
    EXPECT_TRUE(!too_few.is_accepted());
    EXPECT_TRUE(
        too_few.status == odometry::RegistrationStatus::InsufficientCorrespondences
    );

    // 2. Degenerate geometry (tightly clustered / coincident cones).
    const odometry::RegistrationResult degenerate = odometry::estimate_relative_pose(
        {
            make_correspondence(1, utils::pos2d(7.00, 1.50), utils::pos2d(6.70, 1.50)),
            make_correspondence(2, utils::pos2d(7.05, 1.52), utils::pos2d(6.75, 1.52)),
            make_correspondence(3, utils::pos2d(7.02, 1.48), utils::pos2d(6.72, 1.48))
        },
        dt
    );
    EXPECT_TRUE(!degenerate.is_accepted());

    // 3. Unrealistic motion step (> 35 m/s).
    const odometry::RegistrationResult unrealistic = odometry::estimate_relative_pose(
        {
            make_correspondence(1, utils::pos2d(12.0,  1.8), utils::pos2d(5.0,  1.8)),
            make_correspondence(2, utils::pos2d(12.0, -1.8), utils::pos2d(5.0, -1.8)),
            make_correspondence(3, utils::pos2d(16.0,  1.8), utils::pos2d(9.0,  1.8))
        },
        dt
    );
    EXPECT_TRUE(!unrealistic.is_accepted());
    EXPECT_TRUE(
        unrealistic.status == odometry::RegistrationStatus::UnrealisticMotion
    );

    // 4. Invalid camera metric calibration (z_m == 0) must report LOST and ScaleObservability::Unavailable.
    camera::CameraCalibration bad_cal = make_test_calibration();
    bad_cal.position = utils::pos3d(0.45, 0.0, 0.0);
    odometry::MonocularOdometry bad_odom(bad_cal);
    const odometry::OdometryResult bad_res = bad_odom.update({}, utils::FrameIndex{1}, dt);
    EXPECT_TRUE(bad_res.estimator_state == odometry::EstimatorState::Lost);
    EXPECT_TRUE(bad_res.scale_observability == odometry::ScaleObservability::Unavailable);
    EXPECT_TRUE(!bad_res.smoothed_speed.has_value());

    // 5. Full MonocularOdometry state machine: INITIALIZING -> TRACKING -> DEGRADED -> LOST -> TRACKING.
    const camera::CameraCalibration cal = make_test_calibration();
    tracking::ConeTracker tracker(cal);
    odometry::MonocularOdometry odom(cal);

    for (int32_t f = 0; f < 4; ++f) {
        const double x0 = 10.0 - 0.25 * static_cast<double>(f);
        const double x1 = 15.0 - 0.25 * static_cast<double>(f);
        const Eigen::Matrix2d cov = 0.02 * Eigen::Matrix2d::Identity();
        const tracking::TrackingResult tr = tracker.update(
            {
                make_obs(1, utils::pos2d(x0,  1.7), cov, perception::ConeColor::Blue),
                make_obs(2, utils::pos2d(x0, -1.7), cov, perception::ConeColor::Yellow),
                make_obs(3, utils::pos2d(x1,  1.7), cov, perception::ConeColor::Blue),
                make_obs(4, utils::pos2d(x1, -1.7), cov, perception::ConeColor::Yellow)
            },
            utils::FrameIndex{static_cast<uint64_t>(f + 1)},
            dt
        );
        const odometry::OdometryResult ores =
            odom.update(tr.tracks, utils::FrameIndex{static_cast<uint64_t>(f + 1)}, dt);

        if (f == 0) {
            EXPECT_TRUE(ores.estimator_state == odometry::EstimatorState::Initializing);
            EXPECT_TRUE(!ores.smoothed_speed.has_value());
        } else {
            EXPECT_TRUE(ores.estimator_state == odometry::EstimatorState::Tracking);
            EXPECT_TRUE(
                ores.scale_observability == odometry::ScaleObservability::Approximate
            );
            EXPECT_TRUE(ores.smoothed_speed.has_value());
            if (ores.smoothed_speed.has_value()) {
                EXPECT_TRUE(
                    std::abs(utils::siValue(*ores.smoothed_speed) - 6.0) < 0.25
                );
            }
        }
    }

    // Feed 4 empty frames: first 3 transition to DEGRADED, 4th transitions to LOST.
    for (int32_t miss = 1; miss <= 4; ++miss) {
        const utils::FrameIndex frame_idx{static_cast<uint64_t>(4 + miss)};
        const tracking::TrackingResult tr = tracker.update({}, frame_idx, dt);
        const odometry::OdometryResult ores = odom.update(tr.tracks, frame_idx, dt);
        if (miss <= 3) {
            EXPECT_TRUE(ores.estimator_state == odometry::EstimatorState::Degraded);
            EXPECT_TRUE(ores.frames_since_valid_pose == static_cast<uint64_t>(miss));
        } else {
            EXPECT_TRUE(ores.estimator_state == odometry::EstimatorState::Lost);
            EXPECT_TRUE(
                ores.scale_observability == odometry::ScaleObservability::Unavailable
            );
            EXPECT_TRUE(!ores.smoothed_speed.has_value());
            EXPECT_TRUE(!ores.smoothed_yaw_rate.has_value());
            EXPECT_TRUE(
                utils::siValue(odom.trajectory().back().smoothed_speed) == 0.0
            );
        }
    }

    // Feed 2 new frames with fresh cone matches after LOST and verify clean recovery to TRACKING.
    for (int32_t f = 0; f < 2; ++f) {
        const double x0 = 9.0 - 0.20 * static_cast<double>(f);
        const double x1 = 14.0 - 0.20 * static_cast<double>(f);
        const Eigen::Matrix2d cov = 0.02 * Eigen::Matrix2d::Identity();
        const tracking::TrackingResult tr = tracker.update(
            {
                make_obs(1, utils::pos2d(x0,  1.7), cov, perception::ConeColor::Blue),
                make_obs(2, utils::pos2d(x0, -1.7), cov, perception::ConeColor::Yellow),
                make_obs(3, utils::pos2d(x1,  1.7), cov, perception::ConeColor::Blue),
                make_obs(4, utils::pos2d(x1, -1.7), cov, perception::ConeColor::Yellow)
            },
            utils::FrameIndex{static_cast<uint64_t>(9 + f)},
            dt
        );
        const odometry::OdometryResult ores =
            odom.update(tr.tracks, utils::FrameIndex{static_cast<uint64_t>(9 + f)}, dt);
        if (f == 1) {
            EXPECT_TRUE(ores.estimator_state == odometry::EstimatorState::Tracking);
            EXPECT_TRUE(ores.smoothed_speed.has_value());
            if (ores.smoothed_speed.has_value()) {
                EXPECT_TRUE(
                    std::abs(utils::siValue(*ores.smoothed_speed) - 4.8) < 0.25
                );
            }
            EXPECT_TRUE(ores.latest_node.has_value());
            const ui::SlamFrameData snap =
                pipeline::build_slam_frame_data(ores.frame_index.value, 0.5, ores, tr.tracks);
            EXPECT_TRUE(snap.current_world_cones.size() == 4);
        }
    }
}

void test_pitch_decoupled_registration_rejects_braking_dive_bias() {
    // Simulate a 30 Hz braking frame with true longitudinal step dx_true = 0.60 m (18.0 m/s),
    // true yaw step dpsi = 1.5 deg, and a nose-down braking dive pitch perturbation beta_theta = 0.0022 m^-1
    // that shifts each cone's apparent ground-plane depth by +beta_theta * x_bar^2.
    const double true_dx_m = 0.60;
    const double true_dpsi_rad = utils::siValue(utils::degAngle(1.5));
    const double true_dy_m = 0.5 * true_dx_m * true_dpsi_rad;
    const geometry::Pose2d true_pose{
        .translation = utils::pos2d(true_dx_m, true_dy_m),
        .yaw = utils::angle(true_dpsi_rad)
    };
    const double beta_pitch_per_m = 0.0022;
    const utils::Duration dt = utils::duration(1.0 / 30.0);

    const std::vector<utils::Position2d> curr_pts = {
        utils::pos2d(3.0,  1.6),
        utils::pos2d(3.2, -1.6),
        utils::pos2d(6.5,  1.7),
        utils::pos2d(7.0, -1.7),
        utils::pos2d(11.0, 1.8),
        utils::pos2d(13.5, -1.8)
    };

    std::vector<odometry::ConeCorrespondence> corrs;
    for (size_t i = 0; i < curr_pts.size(); ++i) {
        const utils::Position2d rigid_prev = true_pose.transform_point(curr_pts[i]);
        const double xm = 0.5 * (utils::siValue(utils::x(curr_pts[i])) + utils::siValue(utils::x(rigid_prev)));
        const double pitch_shift_m = beta_pitch_per_m * xm * xm;
        const utils::Position2d pitched_prev = utils::vector2(
            utils::x(rigid_prev) + utils::length(pitch_shift_m),
            utils::y(rigid_prev)
        );

        // Realistic range-dependent longitudinal covariance.
        Eigen::Matrix2d cov = Eigen::Matrix2d::Zero();
        const double sigma_x = 0.025 + 0.0018 * xm * xm;
        cov(0, 0) = sigma_x * sigma_x;
        cov(1, 1) = 0.015 * 0.015;
        corrs.push_back(make_correspondence(i + 1, pitched_prev, curr_pts[i], cov, cov));
    }

    const odometry::RegistrationResult decoupled_res =
        odometry::estimate_relative_pose(corrs, dt);
    EXPECT_TRUE(decoupled_res.is_accepted());
    EXPECT_TRUE(decoupled_res.inlier_count == curr_pts.size());

    odometry::RegistrationConfig uncoupled_cfg;
    uncoupled_cfg.pitch.pitch_coupling_sigma = utils::curvature(0.0);
    const odometry::RegistrationResult uncoupled_res =
        odometry::estimate_relative_pose(corrs, dt, uncoupled_cfg);

    const double decoupled_dx_err =
        std::abs(utils::siValue(decoupled_res.relative_pose.x()) - true_dx_m);
    const double uncoupled_dx_err =
        std::abs(utils::siValue(uncoupled_res.relative_pose.x()) - true_dx_m);
    EXPECT_TRUE(decoupled_dx_err < 0.032);
    EXPECT_TRUE(decoupled_dx_err < 0.50 * uncoupled_dx_err);
}

void test_alpha_beta_speed_filter_ramp_tracking_and_spike_rejection() {
    const camera::CameraCalibration cal = make_test_calibration();
    odometry::MonocularOdometry odom(cal);

    const double dt_s = 1.0 / 30.0;
    const utils::Duration dt = utils::duration(dt_s);
    const double v0_mps = 4.0;
    const double accel_mps2 = 6.0;
    const Eigen::Matrix2d cov = 0.005 * Eigen::Matrix2d::Identity();

    double spike_frame_error_mps = 100.0;
    double final_ramp_error_mps = 100.0;

    // Synthesize 45 frames of constant 6.0 m/s^2 acceleration using persistent cone tracks,
    // injecting a single-frame +5.0 m/s longitudinal spike on frame 20.
    for (int32_t f = 0; f <= 45; ++f) {
        const double t_s = static_cast<double>(f) * dt_s;
        const double true_v_mps = v0_mps + accel_mps2 * t_s;
        double step_dx_m = true_v_mps * dt_s;
        if (f == 20) {
            step_dx_m += 5.0 * dt_s;
        }

        std::vector<tracking::ConeTrack> synth_tracks;
        const std::vector<Eigen::Vector2d> curr_positions = {
            Eigen::Vector2d(4.0,  1.6),
            Eigen::Vector2d(4.2, -1.6),
            Eigen::Vector2d(8.0,  1.7),
            Eigen::Vector2d(8.5, -1.7)
        };
        for (size_t i = 0; i < curr_positions.size(); ++i) {
            tracking::ConeTrack trk;
            trk.id = utils::TrackId{i + 1};
            trk.state = tracking::TrackState::Confirmed;
            trk.color = (i % 2 == 0) ? perception::ConeColor::Blue : perception::ConeColor::Yellow;
            trk.consecutive_hits = static_cast<uint32_t>(f + 1);
            trk.missed_frames = 0;
            trk.position = utils::pos2d(curr_positions[i]);
            trk.latest_observation = make_obs(i + 1, utils::pos2d(curr_positions[i]), cov, trk.color);
            if (f > 0) {
                const Eigen::Vector2d prev_pos =
                    curr_positions[i] + Eigen::Vector2d(step_dx_m, 0.0);
                trk.prev_matched_observation =
                    make_obs(i + 1, utils::pos2d(prev_pos), cov, trk.color);
            }
            synth_tracks.push_back(std::move(trk));
        }

        const odometry::OdometryResult ores =
            odom.update(synth_tracks, utils::FrameIndex{static_cast<uint64_t>(f + 1)}, dt);
        if (f == 20 && ores.smoothed_speed.has_value()) {
            spike_frame_error_mps =
                std::abs(utils::siValue(*ores.smoothed_speed) - true_v_mps);
        }
        if (f == 45 && ores.smoothed_speed.has_value()) {
            final_ramp_error_mps =
                std::abs(utils::siValue(*ores.smoothed_speed) - true_v_mps);
        }
    }

    EXPECT_TRUE(spike_frame_error_mps < 0.65);
    EXPECT_TRUE(final_ramp_error_mps < 0.25);
}

void test_video_sequence_odometry() {
    const std::string video_path = "input/bcn_trackdrive/video.mp4";
    const std::string config_path = "input/bcn_trackdrive/camera_config.yaml";
    if (!std::filesystem::exists(video_path) ||
        !std::filesystem::exists(config_path) ||
        !std::filesystem::exists("models/yolov9t_fsoco.onnx")) {
        std::println("Skipping video sequence odometry check (input files not found in cwd).");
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

    cv::VideoCapture cap(video_path);
    EXPECT_TRUE(cap.isOpened());
    const double fps = std::max(1.0, cap.get(cv::CAP_PROP_FPS));
    const utils::Duration dt = utils::duration(1.0 / fps);

    // 1. Evaluate 120 frames covering initial acceleration, straightaway, and first turn entry.
    constexpr int32_t num_eval_frames = 120;
    cv::Mat frame;
    size_t accepted_registrations = 0;
    size_t tracking_frames = 0;
    double max_speed_mps = 0.0;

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

        if (ores.latest_registration.is_accepted()) {
            ++accepted_registrations;
        }
        if (ores.estimator_state == odometry::EstimatorState::Tracking) {
            ++tracking_frames;
        }
        if (ores.smoothed_speed.has_value()) {
            max_speed_mps = std::max(max_speed_mps, utils::siValue(*ores.smoothed_speed));
        }

        const Eigen::Vector2d world_pos_m =
            utils::siValue(ores.current_pose.translation);
        EXPECT_TRUE(std::isfinite(world_pos_m.x()) && std::isfinite(world_pos_m.y()));
        EXPECT_TRUE(ores.current_pose_covariance.all_finite());
    }

    const std::vector<odometry::TrajectoryNode>& traj = odometry_estimator.trajectory();
    EXPECT_TRUE(traj.size() == static_cast<size_t>(num_eval_frames));
    const odometry::TrajectoryNode& final_node = traj.back();
    const double final_x_m = utils::siValue(final_node.world_from_vehicle.x());
    const double final_y_m = utils::siValue(final_node.world_from_vehicle.y());
    const double final_yaw_deg = utils::degValue(final_node.world_from_vehicle.yaw);

    std::println(
        "[Video Odometry Check (f=0..120)] accepted: {}/{} | tracking: {} | end pose: ({:.2f}m, {:.2f}m, {:+.1f} deg) | max speed: {:.2f} m/s",
        accepted_registrations,
        num_eval_frames - 1,
        tracking_frames,
        final_x_m,
        final_y_m,
        final_yaw_deg,
        max_speed_mps
    );

    EXPECT_TRUE(accepted_registrations >= 110);
    EXPECT_TRUE(tracking_frames >= 110);
    EXPECT_TRUE(final_y_m > 18.0);
    EXPECT_TRUE(final_yaw_deg > 90.0);
    EXPECT_TRUE(utils::norm(final_node.world_from_vehicle.translation) > utils::length(20.0));
    EXPECT_TRUE(max_speed_mps > 4.0 && max_speed_mps < 25.0);

    // 2. Evaluate a mid-lap cornering segment (frames 300..380) to verify yaw rate and corner tracking.
    tracker.reset();
    odometry_estimator.reset();
    cap.set(cv::CAP_PROP_POS_FRAMES, 300.0);

    size_t corner_accepted = 0;
    double max_abs_yaw_rate_rads = 0.0;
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

        if (ores.latest_registration.is_accepted()) {
            ++corner_accepted;
        }
        if (ores.smoothed_yaw_rate.has_value()) {
            max_abs_yaw_rate_rads = std::max(
                max_abs_yaw_rate_rads,
                std::abs(utils::siValue(*ores.smoothed_yaw_rate))
            );
        }
    }

    const odometry::TrajectoryNode& corner_end =
        odometry_estimator.trajectory().back();
    std::println(
        "[Corner Odometry Check (f=300..380)] accepted: {}/79 | end pose: ({:.2f}m, {:.2f}m, {:+.1f} deg) | peak |yaw_rate|: {:.2f} rad/s",
        corner_accepted,
        utils::siValue(corner_end.world_from_vehicle.x()),
        utils::siValue(corner_end.world_from_vehicle.y()),
        utils::degValue(corner_end.world_from_vehicle.yaw),
        max_abs_yaw_rate_rads
    );

    EXPECT_TRUE(corner_accepted >= 65);
    EXPECT_TRUE(max_abs_yaw_rate_rads > 0.15);
}

void test_odometry_safety_and_filter_invariants() {
    // 1. Non-positive dt must be safely clamped (producing UnrealisticMotion for a 0.3 m step over 1 ms, not Inf/NaN bypass).
    const std::vector<odometry::ConeCorrespondence> corrs = {
        make_correspondence(1, utils::pos2d(6.3,  1.8), utils::pos2d(6.0,  1.8)),
        make_correspondence(2, utils::pos2d(6.3, -1.8), utils::pos2d(6.0, -1.8)),
        make_correspondence(3, utils::pos2d(10.3, 1.8), utils::pos2d(10.0, 1.8)),
        make_correspondence(4, utils::pos2d(10.3,-1.8), utils::pos2d(10.0,-1.8))
    };
    const odometry::RegistrationResult neg_dt_res =
        odometry::estimate_relative_pose(corrs, utils::duration(-0.04));
    EXPECT_TRUE(neg_dt_res.status == odometry::RegistrationStatus::UnrealisticMotion);
    const odometry::RegistrationResult zero_dt_res =
        odometry::estimate_relative_pose(corrs, utils::duration(0.0));
    EXPECT_TRUE(zero_dt_res.status == odometry::RegistrationStatus::UnrealisticMotion);

    // 2. Lost-state covariance must grow linearly (constant step increment), not cubically.
    const camera::CameraCalibration cal = make_test_calibration();
    tracking::ConeTracker tracker(cal);
    odometry::OdometryConfig cfg;
    cfg.max_degraded_frames = 2;
    odometry::MonocularOdometry odom(cal, cfg);
    const utils::Duration dt = utils::duration(1.0 / 30.0);

    const Eigen::Matrix2d cov = 0.02 * Eigen::Matrix2d::Identity();
    const auto tr0 = tracker.update(
        {
            make_obs(1, utils::pos2d(6.0,  1.8), cov, perception::ConeColor::Blue),
            make_obs(2, utils::pos2d(6.0, -1.8), cov, perception::ConeColor::Yellow),
            make_obs(3, utils::pos2d(10.0, 1.8), cov, perception::ConeColor::Blue),
            make_obs(4, utils::pos2d(10.0,-1.8), cov, perception::ConeColor::Yellow)
        },
        utils::FrameIndex{1},
        dt
    );
    (void)odom.update(tr0.tracks, utils::FrameIndex{1}, dt);
    const auto tr1 = tracker.update(
        {
            make_obs(1, utils::pos2d(5.8,  1.8), cov, perception::ConeColor::Blue),
            make_obs(2, utils::pos2d(5.8, -1.8), cov, perception::ConeColor::Yellow),
            make_obs(3, utils::pos2d(9.8,  1.8), cov, perception::ConeColor::Blue),
            make_obs(4, utils::pos2d(9.8, -1.8), cov, perception::ConeColor::Yellow)
        },
        utils::FrameIndex{2},
        dt
    );
    const auto r_track = odom.update(tr1.tracks, utils::FrameIndex{2}, dt);
    EXPECT_TRUE(r_track.estimator_state == odometry::EstimatorState::Tracking);

    // Trigger Lost state (> max_degraded_frames empty updates) and verify constant per-frame variance increment.
    double prev_trace = 0.0;
    double inc_a = 0.0;
    double inc_b = 0.0;
    for (int i = 0; i < 6; ++i) {
        const auto r = odom.update({}, utils::FrameIndex{static_cast<uint64_t>(3 + i)}, dt);
        const double tr = r.current_pose_covariance.trace();
        if (i == 4) {
            inc_a = tr - prev_trace;
        } else if (i == 5) {
            inc_b = tr - prev_trace;
        }
        prev_trace = tr;
    }
    EXPECT_TRUE(inc_a > 0.0 && std::abs(inc_b - inc_a) < 1.0e-9);
}

} // namespace

int main() {
    test_coordinate_frames_and_se2_identities();
    test_baseline_kabsch_svd_solver();
    test_analytical_jacobian_vs_finite_differences();
    test_anisotropic_refinement_and_outlier_rejection();
    test_degeneracy_and_observability_policies();
    test_pitch_decoupled_registration_rejects_braking_dive_bias();
    test_alpha_beta_speed_filter_ramp_tracking_and_spike_rejection();
    test_odometry_safety_and_filter_invariants();
    test_video_sequence_odometry();

    if (g_failures > 0) {
        std::println(stderr, "{} test check(s) failed.", g_failures);
        return 1;
    }
    std::println("All monocular relative pose estimation and trajectory tests passed.");
    return 0;
}
