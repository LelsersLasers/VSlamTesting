#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <numbers>
#include <optional>
#include <print>
#include <random>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <opencv2/videoio.hpp>
#include <yaml-cpp/yaml.h>

#include "estimator/slam_backend.hpp"
#include "estimator/slam_problem_builder.hpp"
#include "geometry/frames.hpp"
#include "mapping/global_cone_map.hpp"
#include "camera/camera_calibration.hpp"
#include "camera/ground_projector.hpp"
#include "config/camera_config_io.hpp"
#include "perception/detection_projector.hpp"
#include "odometry/monocular_odometry.hpp"
#include "perception/cone_detector.hpp"
#include "perception/roi_mask.hpp"
#include "perception/yolo_cone_detector.hpp"
#include "slam/factor.hpp"
#include "slam/factor_graph.hpp"
#include "slam/factors.hpp"
#include "slam/jacobian_checker.hpp"
#include "slam/marginal_covariance.hpp"
#include "slam/optimizer.hpp"
#include "slam/robust_loss.hpp"
#include "slam/state.hpp"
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
#define EXPECT_NEAR(a, b, tol) check(std::abs((a) - (b)) <= (tol), #a " ~= " #b, __LINE__)

struct SyntheticSlamDataset {
    std::vector<utils::VariableId> pose_ids{};
    std::vector<geometry::Pose2d> gt_poses{};
    std::vector<geometry::Pose2d> drifted_poses{};

    std::vector<utils::VariableId> landmark_ids{};
    std::vector<utils::Position2d> gt_landmarks{};
    std::vector<utils::Position2d> drifted_landmarks{};

    struct Observation {
        size_t pose_idx{0};
        size_t landmark_idx{0};
        utils::Position2d measured_local{utils::pos2d(0.0, 0.0)};
        Eigen::Matrix2d covariance{Eigen::Matrix2d::Identity()};
    };
    std::vector<Observation> observations{};
};

SyntheticSlamDataset make_curved_track_dataset(uint32_t seed = 42) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> std_norm(0.0, 1.0);

    SyntheticSlamDataset data;
    constexpr size_t num_poses = 20;
    geometry::Pose2d cur_gt = geometry::Pose2d::identity();
    geometry::Pose2d cur_drifted = geometry::Pose2d::identity();

    const geometry::Pose2d true_step{
        .translation = utils::pos2d(1.35, 0.03),
        .yaw = utils::angle(0.065)
    };
    // Open-loop odometry with systematic yaw + longitudinal drift.
    const geometry::Pose2d drifted_step{
        .translation = utils::pos2d(1.44, -0.02),
        .yaw = utils::angle(0.085)
    };

    for (size_t k = 0; k < num_poses; ++k) {
        data.pose_ids.push_back(utils::VariableId{static_cast<uint64_t>(k + 1)});
        data.gt_poses.push_back(cur_gt);
        data.drifted_poses.push_back(cur_drifted);
        cur_gt = cur_gt.compose(true_step);
        cur_drifted = cur_drifted.compose(drifted_step);
    }

    // Place left and right track-boundary cones along the curved corridor (including ahead of final pose).
    geometry::Pose2d cone_pose = geometry::Pose2d::identity();
    for (size_t s = 0; s < num_poses + 6; ++s) {
        if (s % 2 == 0) {
            const utils::Position2d left_cone =
                cone_pose.transform_point(utils::pos2d(4.0, 2.0));
            const utils::Position2d right_cone =
                cone_pose.transform_point(utils::pos2d(4.0, -2.0));

            data.landmark_ids.push_back(
                utils::VariableId{static_cast<uint64_t>(1000 + data.gt_landmarks.size() + 1)}
            );
            data.gt_landmarks.push_back(left_cone);

            data.landmark_ids.push_back(
                utils::VariableId{static_cast<uint64_t>(1000 + data.gt_landmarks.size() + 1)}
            );
            data.gt_landmarks.push_back(right_cone);
        }
        cone_pose = cone_pose.compose(true_step);
    }

    // Generate anisotropic vehicle-frame cone measurements within [1.0m, 14.0m] forward FOV.
    data.drifted_landmarks.assign(data.gt_landmarks.size(), utils::pos2d(0.0, 0.0));
    std::vector<bool> lm_initialized(data.gt_landmarks.size(), false);

    for (size_t i = 0; i < data.gt_poses.size(); ++i) {
        for (size_t j = 0; j < data.gt_landmarks.size(); ++j) {
            const Eigen::Vector2d true_local = utils::siValue(
                data.gt_poses[i].inverse_transform_point(data.gt_landmarks[j])
            );
            const double range_m = true_local.norm();
            if (true_local.x() < 1.0 || range_m > 14.0 ||
                std::abs(std::atan2(true_local.y(), true_local.x())) > 0.78) {
                continue;
            }

            // Anisotropic covariance aligned with camera viewing ray (larger depth sigma than bearing sigma).
            const double bearing = std::atan2(true_local.y(), true_local.x());
            Eigen::Matrix2d r_ray;
            r_ray << std::cos(bearing), -std::sin(bearing),
                     std::sin(bearing),  std::cos(bearing);
            const double sigma_depth = 0.03 + 0.008 * range_m;
            const double sigma_lat = 0.02 + 0.002 * range_m;
            const Eigen::Vector2d std_devs(sigma_depth, sigma_lat);
            const Eigen::Matrix2d cov =
                r_ray * std_devs.array().square().matrix().asDiagonal() * r_ray.transpose();

            const Eigen::Vector2d z_noise(std_norm(rng) * sigma_depth, std_norm(rng) * sigma_lat);
            const utils::Position2d meas_local =
                utils::pos2d(true_local + r_ray * z_noise);

            data.observations.push_back(SyntheticSlamDataset::Observation{
                .pose_idx = i,
                .landmark_idx = j,
                .measured_local = meas_local,
                .covariance = cov
            });

            if (!lm_initialized[j]) {
                data.drifted_landmarks[j] =
                    data.drifted_poses[i].transform_point(meas_local);
                lm_initialized[j] = true;
            }
        }
    }

    return data;
}

double compute_pose_rmse(
    const slam::State& state,
    const std::vector<utils::VariableId>& pose_ids,
    const std::vector<geometry::Pose2d>& gt_poses
) {
    double sum_sq = 0.0;
    for (size_t i = 0; i < pose_ids.size(); ++i) {
        const Eigen::Vector2d err =
            utils::siValue(state.pose(pose_ids[i]).translation) -
            utils::siValue(gt_poses[i].translation);
        sum_sq += err.squaredNorm();
    }
    return std::sqrt(sum_sq / static_cast<double>(pose_ids.size()));
}

double compute_landmark_rmse(
    const slam::State& state,
    const std::vector<utils::VariableId>& landmark_ids,
    const std::vector<utils::Position2d>& gt_landmarks
) {
    double sum_sq = 0.0;
    for (size_t j = 0; j < landmark_ids.size(); ++j) {
        const Eigen::Vector2d err =
            utils::siValue(state.landmark(landmark_ids[j])) -
            utils::siValue(gt_landmarks[j]);
        sum_sq += err.squaredNorm();
    }
    return std::sqrt(sum_sq / static_cast<double>(landmark_ids.size()));
}

void test_state_blocks_and_manifold_wrapping() {
    // Verify bijective pose_variable_id and landmark_variable_id domain & overflow rejection.
    const utils::VariableId pv = slam::pose_variable_id(utils::PoseId{42});
    const utils::VariableId lv = slam::landmark_variable_id(utils::LandmarkId{42});
    EXPECT_TRUE(pv.is_valid());
    EXPECT_TRUE(lv.is_valid());
    EXPECT_TRUE(pv != lv);
    EXPECT_TRUE(pv < lv);
    EXPECT_TRUE(slam::is_pose_variable(pv));
    EXPECT_TRUE(!slam::is_landmark_variable(pv));
    EXPECT_TRUE(slam::is_landmark_variable(lv));
    EXPECT_TRUE(!slam::is_pose_variable(lv));
    EXPECT_TRUE(slam::decode_pose_id(pv) == utils::PoseId{42});
    EXPECT_TRUE(slam::decode_landmark_id(lv) == utils::LandmarkId{42});
    EXPECT_TRUE(!slam::pose_variable_id(utils::PoseId{slam::LANDMARK_VARIABLE_TAG | 42}).is_valid());
    EXPECT_TRUE(!slam::pose_variable_id(utils::PoseId{(uint64_t{1} << 63) | 42}).is_valid());
    EXPECT_TRUE(!slam::landmark_variable_id(utils::LandmarkId{slam::LANDMARK_VARIABLE_TAG | 42}).is_valid());

    slam::State state;
    const utils::VariableId p1{1};
    const utils::VariableId l1{101};

    state.set_pose(p1, geometry::Pose2d{
        .translation = utils::pos2d(3.5, -1.2),
        .yaw = utils::angle(3.10)
    });
    state.set_landmark(l1, utils::pos2d(12.0, 4.5));

    EXPECT_TRUE(state.size() == 2);
    EXPECT_TRUE(state.total_tangent_dim() == 5);
    EXPECT_TRUE(state.contains(p1));
    EXPECT_TRUE(state.contains(l1));

    // Verify deep copy semantics isolate trial increments from original State.
    slam::State trial = state;
    Eigen::Vector3d pose_step(0.5, -0.3, 0.15);
    trial.apply_increment(p1, pose_step);

    Eigen::Vector2d lm_step(-0.25, 0.75);
    trial.apply_increment(l1, lm_step);

    EXPECT_TRUE(std::abs(utils::siValue(state.pose(p1).yaw) - 3.10) < 1.0e-12);
    EXPECT_TRUE(std::abs(utils::siValue(trial.pose(p1).x()) - 4.0) < 1.0e-12);
    EXPECT_TRUE(std::abs(utils::siValue(trial.pose(p1).y()) - (-1.5)) < 1.0e-12);

    const double wrapped_yaw = utils::siValue(trial.pose(p1).yaw);
    EXPECT_TRUE(wrapped_yaw > -std::numbers::pi && wrapped_yaw <= std::numbers::pi);
    EXPECT_TRUE(
        std::abs(wrapped_yaw - (3.25 - 2.0 * std::numbers::pi)) < 1.0e-12
    );

    EXPECT_TRUE(std::abs(utils::siValue(utils::x(trial.landmark(l1))) - 11.75) < 1.0e-12);
    EXPECT_TRUE(std::abs(utils::siValue(utils::y(trial.landmark(l1))) - 5.25) < 1.0e-12);
}

void test_robust_loss_derivatives() {
    const slam::TrivialLoss trivial;
    const slam::HuberLoss huber(1.8);
    const slam::CauchyLoss cauchy(2.2);

    constexpr double eps = 1.0e-6;
    for (double s : {0.4, 3.2, 4.5, 16.0}) {
        const slam::RobustLossEval tr_eval = trivial.evaluate(s);
        EXPECT_TRUE(std::abs(tr_eval.rho - s) < 1.0e-12);
        EXPECT_TRUE(std::abs(tr_eval.first_deriv - 1.0) < 1.0e-12);

        const double h_num_d1 =
            (huber.evaluate(s + eps).rho - huber.evaluate(s - eps).rho) / (2.0 * eps);
        const slam::RobustLossEval h_eval = huber.evaluate(s);
        EXPECT_TRUE(std::abs(h_eval.first_deriv - h_num_d1) < 1.0e-7);
        EXPECT_TRUE(h_eval.first_deriv > 0.0 && h_eval.first_deriv <= 1.0);

        const double c_num_d1 =
            (cauchy.evaluate(s + eps).rho - cauchy.evaluate(s - eps).rho) / (2.0 * eps);
        const slam::RobustLossEval c_eval = cauchy.evaluate(s);
        EXPECT_TRUE(std::abs(c_eval.first_deriv - c_num_d1) < 1.0e-7);
        EXPECT_TRUE(c_eval.first_deriv > 0.0 && c_eval.first_deriv < 1.0);
    }
}

void test_analytical_vs_numerical_jacobians() {
    slam::State state;
    const utils::VariableId p0{1};
    const utils::VariableId p1{2};
    const utils::VariableId p_wrap{3};
    const utils::VariableId l0{10};

    state.set_pose(p0, geometry::Pose2d{
        .translation = utils::pos2d(2.4, -1.7),
        .yaw = utils::angle(0.68)
    });
    state.set_pose(p1, geometry::Pose2d{
        .translation = utils::pos2d(7.1, 1.9),
        .yaw = utils::angle(-0.42)
    });
    state.set_pose(p_wrap, geometry::Pose2d{
        .translation = utils::pos2d(-3.2, 4.8),
        .yaw = utils::angle(3.11)
    });
    state.set_landmark(l0, utils::pos2d(14.5, 3.2));

    Eigen::Matrix3d cov3;
    cov3 <<  0.09,  0.02, -0.005,
             0.02,  0.05,  0.003,
            -0.005, 0.003, 0.012;

    Eigen::Matrix2d cov2;
    cov2 << 0.42, -0.11,
           -0.11,  0.08;

    const slam::PosePriorFactor prior_factor(
        p_wrap,
        geometry::Pose2d{
            .translation = utils::pos2d(-3.0, 5.0),
            .yaw = utils::angle(-3.10)
        },
        cov3
    );
    EXPECT_TRUE(slam::check_factor_jacobians(prior_factor, state, 1.0e-6, 1.0e-7).passed);
    EXPECT_TRUE(
        (prior_factor.sqrt_information().transpose() * prior_factor.sqrt_information() - cov3.inverse())
            .norm() < 1.0e-11
    );

    for (utils::VariableId pid : {p0, p1, p_wrap}) {
        const slam::ConeObservationFactor cone_factor(
            pid,
            l0,
            utils::pos2d(9.2, -2.1),
            cov2,
            std::make_shared<slam::HuberLoss>(2.0)
        );
        EXPECT_TRUE(slam::check_factor_jacobians(cone_factor, state, 1.0e-6, 1.0e-7).passed);

        Eigen::VectorXd whitened_res;
        slam::JacobianBlocks cone_jacs;
        cone_factor.evaluate(state, whitened_res, cone_jacs);
        const Eigen::Vector2d pred_local =
            utils::siValue(state.pose(pid).inverse_transform_point(state.landmark(l0)));
        const Eigen::Vector2d raw_res = pred_local - Eigen::Vector2d(9.2, -2.1);
        const double expected_maha_sq = raw_res.transpose() * cov2.inverse() * raw_res;
        EXPECT_TRUE(std::abs(whitened_res.squaredNorm() - expected_maha_sq) < 1.0e-10);
    }

    const slam::RelativePoseFactor rel_factor_a(
        p0,
        p1,
        geometry::Pose2d{
            .translation = utils::pos2d(5.1, 0.4),
            .yaw = utils::angle(-1.05)
        },
        cov3
    );
    EXPECT_TRUE(slam::check_factor_jacobians(rel_factor_a, state, 1.0e-6, 1.0e-7).passed);

    const slam::RelativePoseFactor rel_factor_wrap(
        p_wrap,
        p1,
        geometry::Pose2d{
            .translation = utils::pos2d(-8.0, -4.0),
            .yaw = utils::angle(2.70)
        },
        cov3
    );
    EXPECT_TRUE(slam::check_factor_jacobians(rel_factor_wrap, state, 1.0e-6, 1.0e-7).passed);

    const slam::PlanarArcMotionFactor arc_factor_a(p0, p1, utils::length(0.05));
    EXPECT_TRUE(slam::check_factor_jacobians(arc_factor_a, state, 1.0e-6, 1.0e-7).passed);

    const slam::PlanarArcMotionFactor arc_factor_wrap(p_wrap, p1, utils::length(0.05));
    EXPECT_TRUE(slam::check_factor_jacobians(arc_factor_wrap, state, 1.0e-6, 1.0e-7).passed);

    const slam::ConstantVelocityMotionFactor cv_factor_a(
        p0,
        p1,
        p_wrap,
        utils::length(0.08),
        utils::degAngle(2.5)
    );
    EXPECT_TRUE(slam::check_factor_jacobians(cv_factor_a, state, 1.0e-6, 1.0e-7).passed);

    const slam::ConstantVelocityMotionFactor cv_factor_wrap(
        p1,
        p_wrap,
        p0,
        utils::length(0.08),
        utils::degAngle(2.5)
    );
    EXPECT_TRUE(slam::check_factor_jacobians(cv_factor_wrap, state, 1.0e-6, 1.0e-7).passed);
}

void test_gauge_freedom_and_sparse_normal_assembly() {
    slam::State state;
    const utils::VariableId p0{1};
    const utils::VariableId p1{2};
    const utils::VariableId l0{101};
    const utils::VariableId l1{102};

    state.set_pose(p0, geometry::Pose2d{
        .translation = utils::pos2d(0.1, -0.05),
        .yaw = utils::angle(0.03)
    });
    state.set_pose(p1, geometry::Pose2d{
        .translation = utils::pos2d(2.1, 0.25),
        .yaw = utils::angle(0.12)
    });
    state.set_landmark(l0, utils::pos2d(5.0, 2.0));
    state.set_landmark(l1, utils::pos2d(5.2, -1.8));

    const auto huber = std::make_shared<slam::HuberLoss>(1.5);
    const Eigen::Matrix2d cov2 = 0.04 * Eigen::Matrix2d::Identity();

    // 1. Graph without PosePriorFactor has a 3-DOF SE(2) gauge nullspace.
    slam::FactorGraph unanchored_graph;
    unanchored_graph.emplace_factor<slam::ConeObservationFactor>(p0, l0, utils::pos2d(4.9, 1.9), cov2, huber);
    unanchored_graph.emplace_factor<slam::ConeObservationFactor>(p0, l1, utils::pos2d(5.1, -1.9), cov2, huber);
    unanchored_graph.emplace_factor<slam::ConeObservationFactor>(p1, l0, utils::pos2d(3.0, 1.5), cov2, huber);
    unanchored_graph.emplace_factor<slam::ConeObservationFactor>(p1, l1, utils::pos2d(2.9, -2.3), cov2, huber);

    const slam::LinearizedSystem unanchored_sys =
        slam::assemble_linear_system(unanchored_graph, state);
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> unanchored_eig(
        Eigen::MatrixXd(unanchored_sys.hessian)
    );
    EXPECT_TRUE(unanchored_eig.eigenvalues()(0) < 1.0e-10);
    EXPECT_TRUE(unanchored_eig.eigenvalues()(2) < 1.0e-10);
    EXPECT_TRUE(unanchored_eig.eigenvalues()(3) > 1.0e-2);

    // 2. Adding PosePriorFactor removes global gauge freedom and yields strictly SPD Hessian.
    unanchored_graph.emplace_factor<slam::PosePriorFactor>(
        p0,
        geometry::Pose2d::identity(),
        1.0e-6 * Eigen::Matrix3d::Identity()
    );
    const slam::LinearizedSystem anchored_sys =
        slam::assemble_linear_system(unanchored_graph, state);
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> anchored_eig(
        Eigen::MatrixXd(anchored_sys.hessian)
    );
    EXPECT_TRUE(anchored_eig.eigenvalues()(0) > 1.0e-2);

    // 3. Verify assembled gradient matches central finite-difference gradient of $F(\mathbf{x})$ exactly!
    constexpr double eps = 1.0e-6;
    Eigen::VectorXd num_grad(anchored_sys.layout.total_tangent_dim);
    for (Eigen::Index k = 0; k < anchored_sys.layout.total_tangent_dim; ++k) {
        slam::State s_plus = state;
        Eigen::VectorXd step_p = Eigen::VectorXd::Zero(anchored_sys.layout.total_tangent_dim);
        step_p(k) = eps;
        slam::apply_state_increment(s_plus, anchored_sys.layout, step_p);

        slam::State s_minus = state;
        Eigen::VectorXd step_m = Eigen::VectorXd::Zero(anchored_sys.layout.total_tangent_dim);
        step_m(k) = -eps;
        slam::apply_state_increment(s_minus, anchored_sys.layout, step_m);

        num_grad(k) =
            (unanchored_graph.evaluate_cost(s_plus) - unanchored_graph.evaluate_cost(s_minus)) /
            (2.0 * eps);
    }
    EXPECT_TRUE((anchored_sys.gradient - num_grad).cwiseAbs().maxCoeff() < 1.0e-5);
}

void test_joint_optimization_gauss_newton_and_levenberg_marquardt() {
    const SyntheticSlamDataset data = make_curved_track_dataset(42);

    slam::State initial_state;
    for (size_t i = 0; i < data.pose_ids.size(); ++i) {
        initial_state.set_pose(data.pose_ids[i], data.drifted_poses[i]);
    }
    for (size_t j = 0; j < data.landmark_ids.size(); ++j) {
        initial_state.set_landmark(data.landmark_ids[j], data.drifted_landmarks[j]);
    }

    slam::FactorGraph graph;
    graph.emplace_factor<slam::PosePriorFactor>(
        data.pose_ids.front(),
        data.gt_poses.front(),
        1.0e-8 * Eigen::Matrix3d::Identity()
    );
    for (const auto& obs : data.observations) {
        graph.emplace_factor<slam::ConeObservationFactor>(
            data.pose_ids[obs.pose_idx],
            data.landmark_ids[obs.landmark_idx],
            obs.measured_local,
            obs.covariance
        );
    }

    const double init_pose_rmse =
        compute_pose_rmse(initial_state, data.pose_ids, data.gt_poses);
    const double init_lm_rmse =
        compute_landmark_rmse(initial_state, data.landmark_ids, data.gt_landmarks);
    EXPECT_TRUE(init_pose_rmse > 1.2);
    EXPECT_TRUE(init_lm_rmse > 1.0);

    // 1. Optimize with Levenberg-Marquardt.
    slam::State lm_state = initial_state;
    slam::OptimizerConfig lm_cfg;
    lm_cfg.method = slam::SolverMethod::LevenbergMarquardt;
    lm_cfg.max_iterations = 25;
    const slam::OptimizationSummary lm_sum = slam::optimize(graph, lm_state, lm_cfg);
    EXPECT_TRUE(lm_sum.succeeded());
    EXPECT_TRUE(lm_sum.final_cost < 0.02 * lm_sum.initial_cost);

    const double lm_pose_rmse =
        compute_pose_rmse(lm_state, data.pose_ids, data.gt_poses);
    const double lm_landmark_rmse =
        compute_landmark_rmse(lm_state, data.landmark_ids, data.gt_landmarks);
    std::println(
        "[GN/LM Check] init_pose_rmse={:.4f}m -> lm={:.4f}m | init_lm_rmse={:.4f}m -> lm={:.4f}m | cost: {:.2f} -> {:.2f}",
        init_pose_rmse,
        lm_pose_rmse,
        init_lm_rmse,
        lm_landmark_rmse,
        lm_sum.initial_cost,
        lm_sum.final_cost
    );
    EXPECT_TRUE(lm_pose_rmse < 0.12);
    EXPECT_TRUE(lm_landmark_rmse < 0.20);

    // 2. Optimize with Gauss-Newton and verify convergence to the same global optimum.
    slam::State gn_state = initial_state;
    slam::OptimizerConfig gn_cfg;
    gn_cfg.method = slam::SolverMethod::GaussNewton;
    gn_cfg.max_iterations = 25;
    const slam::OptimizationSummary gn_sum = slam::optimize(graph, gn_state, gn_cfg);
    EXPECT_TRUE(gn_sum.succeeded());
    EXPECT_TRUE(std::abs(gn_sum.final_cost - lm_sum.final_cost) < 1.0e-5);

    const double gn_pose_rmse =
        compute_pose_rmse(gn_state, data.pose_ids, data.gt_poses);
    EXPECT_TRUE(std::abs(gn_pose_rmse - lm_pose_rmse) < 1.0e-4);
}

void test_robust_loss_outlier_rejection() {
    const SyntheticSlamDataset data = make_curved_track_dataset(99);

    slam::State seed_state;
    for (size_t i = 0; i < data.pose_ids.size(); ++i) {
        seed_state.set_pose(data.pose_ids[i], data.drifted_poses[i]);
    }
    for (size_t j = 0; j < data.landmark_ids.size(); ++j) {
        seed_state.set_landmark(data.landmark_ids[j], data.drifted_landmarks[j]);
    }

    auto run_with_loss = [&](std::shared_ptr<const slam::RobustLoss> loss) -> slam::State {
        slam::FactorGraph graph;
        graph.emplace_factor<slam::PosePriorFactor>(
            data.pose_ids.front(),
            data.gt_poses.front(),
            1.0e-8 * Eigen::Matrix3d::Identity()
        );
        for (const auto& obs : data.observations) {
            graph.emplace_factor<slam::ConeObservationFactor>(
                data.pose_ids[obs.pose_idx],
                data.landmark_ids[obs.landmark_idx],
                obs.measured_local,
                obs.covariance,
                loss
            );
        }
        // Inject 6 severe outlier / misassociated detections (6..9m error).
        const Eigen::Matrix2d outlier_cov = 0.04 * Eigen::Matrix2d::Identity();
        for (size_t k = 0; k < 6; ++k) {
            const size_t p_idx = 3 + k * 2;
            const size_t l_idx = (k * 3) % data.landmark_ids.size();
            const Eigen::Vector2d true_local = utils::siValue(
                data.gt_poses[p_idx].inverse_transform_point(data.gt_landmarks[l_idx])
            );
            const Eigen::Vector2d corrupted =
                true_local + Eigen::Vector2d(6.5, (k % 2 == 0) ? 5.5 : -5.5);
            graph.emplace_factor<slam::ConeObservationFactor>(
                data.pose_ids[p_idx],
                data.landmark_ids[l_idx],
                utils::pos2d(corrupted),
                outlier_cov,
                loss
            );
        }

        slam::State st = seed_state;
        slam::OptimizerConfig cfg;
        cfg.max_iterations = 35;
        const slam::OptimizationSummary sum = slam::optimize(graph, st, cfg);
        EXPECT_TRUE(sum.succeeded());
        return st;
    };

    const slam::State l2_state = run_with_loss(nullptr);
    const slam::State huber_state = run_with_loss(std::make_shared<slam::HuberLoss>(1.8));
    const slam::State cauchy_state = run_with_loss(std::make_shared<slam::CauchyLoss>(1.8));

    const double l2_pose_rmse =
        compute_pose_rmse(l2_state, data.pose_ids, data.gt_poses);
    const double huber_pose_rmse =
        compute_pose_rmse(huber_state, data.pose_ids, data.gt_poses);
    const double cauchy_pose_rmse =
        compute_pose_rmse(cauchy_state, data.pose_ids, data.gt_poses);

    const double l2_lm_rmse =
        compute_landmark_rmse(l2_state, data.landmark_ids, data.gt_landmarks);
    const double huber_lm_rmse =
        compute_landmark_rmse(huber_state, data.landmark_ids, data.gt_landmarks);
    const double cauchy_lm_rmse =
        compute_landmark_rmse(cauchy_state, data.landmark_ids, data.gt_landmarks);

    std::println(
        "[Robust Check] pose_rmse: L2={:.4f}m, Huber={:.4f}m, Cauchy={:.4f}m | lm_rmse: L2={:.4f}m, Huber={:.4f}m, Cauchy={:.4f}m",
        l2_pose_rmse,
        huber_pose_rmse,
        cauchy_pose_rmse,
        l2_lm_rmse,
        huber_lm_rmse,
        cauchy_lm_rmse
    );
    EXPECT_TRUE(l2_pose_rmse > 0.18);
    EXPECT_TRUE(huber_pose_rmse < 0.40 * l2_pose_rmse);
    EXPECT_TRUE(cauchy_pose_rmse < 0.35 * l2_pose_rmse);
    EXPECT_TRUE(huber_lm_rmse < 0.70 * l2_lm_rmse);
    EXPECT_TRUE(cauchy_lm_rmse < 0.45 * l2_lm_rmse);
}

void test_exact_marginal_covariances_vs_dense_inverse() {
    const SyntheticSlamDataset data = make_curved_track_dataset(7);

    slam::State state;
    for (size_t i = 0; i < data.pose_ids.size(); ++i) {
        state.set_pose(data.pose_ids[i], data.drifted_poses[i]);
    }
    for (size_t j = 0; j < data.landmark_ids.size(); ++j) {
        state.set_landmark(data.landmark_ids[j], data.drifted_landmarks[j]);
    }

    slam::FactorGraph graph;
    graph.emplace_factor<slam::PosePriorFactor>(
        data.pose_ids.front(),
        data.gt_poses.front(),
        1.0e-6 * Eigen::Matrix3d::Identity()
    );
    for (const auto& obs : data.observations) {
        graph.emplace_factor<slam::ConeObservationFactor>(
            data.pose_ids[obs.pose_idx],
            data.landmark_ids[obs.landmark_idx],
            obs.measured_local,
            obs.covariance,
            std::make_shared<slam::HuberLoss>(2.2)
        );
    }

    const slam::OptimizationSummary sum = slam::optimize(graph, state);
    EXPECT_TRUE(sum.succeeded());

    constexpr double reg = 1.0e-9;
    const std::optional<slam::MarginalCovariances> marginals =
        slam::compute_marginal_covariances(graph, state, reg);
    EXPECT_TRUE(marginals.has_value());

    // Assemble dense $(H + \epsilon I)^{-1}$ reference and verify every pose and landmark block.
    slam::LinearizedSystem sys = slam::assemble_linear_system(graph, state);
    Eigen::MatrixXd dense_h = Eigen::MatrixXd(sys.hessian);
    dense_h.diagonal().array() += reg;
    const Eigen::MatrixXd dense_cov = dense_h.inverse();

    const std::optional<slam::MarginalCovariances> marginals_from_sys =
        slam::compute_marginal_covariances(sys, reg);
    EXPECT_TRUE(marginals_from_sys.has_value());

    for (const slam::VariableLayoutEntry& entry : sys.layout.entries) {
        const Eigen::MatrixXd* sparse_blk = marginals->find_block(entry.variable_id);
        const Eigen::MatrixXd* reused_blk = marginals_from_sys->find_block(entry.variable_id);
        EXPECT_TRUE(sparse_blk != nullptr && reused_blk != nullptr);
        const auto dim = static_cast<Eigen::Index>(entry.tangent_dim);
        const Eigen::MatrixXd expected_blk =
            dense_cov.block(entry.col_offset, entry.col_offset, dim, dim);
        const double err = (*sparse_blk - expected_blk).cwiseAbs().maxCoeff();
        EXPECT_TRUE(err < 1.0e-11);
        EXPECT_TRUE((*sparse_blk - *reused_blk).cwiseAbs().maxCoeff() < 1.0e-14);
    }

    // Verify anchor pose marginal variance is tightly pinned while final pose marginal variance is larger.
    const std::optional<Eigen::Matrix3d> anchor_cov =
        marginals->pose_covariance(data.pose_ids.front());
    const std::optional<Eigen::Matrix3d> tail_cov =
        marginals->pose_covariance(data.pose_ids.back());
    EXPECT_TRUE(anchor_cov.has_value() && tail_cov.has_value());
    EXPECT_TRUE(anchor_cov->trace() < 1.0e-5);
    EXPECT_TRUE(tail_cov->trace() > anchor_cov->trace() * 100.0);
}

void test_anti_double_counting_and_bridge_relative_pose_policy() {
    // Construct 3 poses: P1 shares 3 wide-spread multi-view landmarks with P0,
    // while P2 is a coasting bridge step with 0 shared landmarks.
    const geometry::Pose2d gt_p0 = geometry::Pose2d::identity();
    const geometry::Pose2d gt_p1{
        .translation = utils::pos2d(2.0, 0.1),
        .yaw = utils::angle(0.08)
    };
    const geometry::Pose2d gt_p2 = gt_p1.compose(geometry::Pose2d{
        .translation = utils::pos2d(1.8, 0.0),
        .yaw = utils::angle(0.04)
    });

    odometry::TrajectoryNode n0{
        .pose_id = utils::PoseId{1},
        .frame_index = utils::FrameIndex{1},
        .world_from_vehicle = gt_p0,
        .pose_observable = true,
        .inlier_count = 0
    };
    odometry::TrajectoryNode n1{
        .pose_id = utils::PoseId{2},
        .frame_index = utils::FrameIndex{2},
        .world_from_vehicle = geometry::Pose2d{
            .translation = utils::pos2d(2.25, -0.08),
            .yaw = utils::angle(0.11)
        },
        .relative_motion = geometry::Pose2d{
            .translation = utils::pos2d(2.25, -0.08),
            .yaw = utils::angle(0.11)
        },
        .relative_covariance = geometry::LocalPoseCovariance3d{0.01 * Eigen::Matrix3d::Identity()},
        .pose_observable = true,
        .inlier_count = 3
    };
    odometry::TrajectoryNode n2{
        .pose_id = utils::PoseId{3},
        .frame_index = utils::FrameIndex{3},
        .world_from_vehicle = n1.world_from_vehicle.compose(geometry::Pose2d{
            .translation = utils::pos2d(1.8, 0.0),
            .yaw = utils::angle(0.04)
        }),
        .relative_motion = geometry::Pose2d{
            .translation = utils::pos2d(1.8, 0.0),
            .yaw = utils::angle(0.04)
        },
        .relative_covariance = geometry::LocalPoseCovariance3d{0.04 * Eigen::Matrix3d::Identity()},
        .pose_observable = false,
        .inlier_count = 0
    };

    const std::vector<utils::Position2d> gt_cones = {
        utils::pos2d(6.0,  2.2),
        utils::pos2d(6.5, -2.1),
        utils::pos2d(9.5,  1.8)
    };
    const Eigen::Matrix2d obs_cov = 0.04 * Eigen::Matrix2d::Identity();

    std::vector<mapping::GlobalLandmark> landmarks;
    for (size_t i = 0; i < gt_cones.size(); ++i) {
        mapping::GlobalLandmark lm;
        lm.id = utils::LandmarkId{static_cast<uint64_t>(i + 1)};
        lm.status = mapping::LandmarkStatus::Confirmed;
        lm.position = gt_cones[i];
        lm.marginal_covariance = utils::cov2d(obs_cov);

        for (const auto& [pose_id, frame_idx, gt_pose] : {
                 std::tuple{utils::PoseId{1}, uint64_t{1}, gt_p0},
                 std::tuple{utils::PoseId{2}, uint64_t{2}, gt_p1}
             }) {
            camera::LocalConeObservation local_obs;
            local_obs.detection_id = utils::DetectionId{frame_idx * 10 + i};
            local_obs.position = gt_pose.inverse_transform_point(gt_cones[i]);
            local_obs.covariance = utils::cov2d(obs_cov);

            lm.observation_history.push_back(mapping::LandmarkObservationRecord{
                .pose_id = pose_id,
                .frame_index = frame_idx,
                .track_id = utils::TrackId{static_cast<uint64_t>(i + 1)},
                .detection_id = local_obs.detection_id,
                .local_observation = local_obs,
                .world_position = gt_cones[i],
                .world_observation_covariance = utils::cov2d(obs_cov)
            });
        }
        lm.observation_count = 2;
        landmarks.push_back(std::move(lm));
    }

    estimator::SlamBackendConfig pure_cfg;
    pure_cfg.backbone.planar_arc_lateral_sigma = utils::length(0.0);
    pure_cfg.backbone.constant_velocity_lon_sigma = utils::length(0.0);
    pure_cfg.observation.cone_longitudinal_sigma_floor = utils::length(0.0);
    pure_cfg.observation.cone_lateral_sigma_floor = utils::length(0.0);
    pure_cfg.observation.depth_correlation_rho = 0.0;
    pure_cfg.observation.min_landmark_positional_sigma = utils::length(0.0);
    pure_cfg.observation.repeated_observation_information_gain = 1.0;
    pure_cfg.observation.huber_cone_threshold = 0.0;
    pure_cfg.backbone.huber_relative_pose_threshold = 0.0;

    // 1. Two-pose problem [P0, P1]: UnconstrainedOnly must NOT add a RelativePoseFactor.
    const std::vector<odometry::TrajectoryNode> two_poses = {n0, n1};
    const estimator::BuiltSlamProblem no_double_prob =
        estimator::build_slam_problem(two_poses, landmarks, pure_cfg);
    EXPECT_TRUE(no_double_prob.relative_pose_factor_count == 0);
    EXPECT_TRUE(no_double_prob.cone_factor_count == 6);

    // Explicit `BackboneMode::UnconstrainedOnly` must also skip RelativePoseFactor when depth_correlation_rho > 0.
    estimator::SlamBackendConfig explicit_non_backbone_cfg = pure_cfg;
    explicit_non_backbone_cfg.observation.depth_correlation_rho = 1.0;
    explicit_non_backbone_cfg.backbone.mode = estimator::BackboneMode::UnconstrainedOnly;
    const estimator::BuiltSlamProblem explicit_no_rel_prob =
        estimator::build_slam_problem(two_poses, landmarks, explicit_non_backbone_cfg);
    EXPECT_TRUE(explicit_no_rel_prob.relative_pose_factor_count == 0);

    estimator::SlamBackendConfig double_counted_cfg = pure_cfg;
    double_counted_cfg.backbone.mode = estimator::BackboneMode::AlwaysRaw;
    const estimator::BuiltSlamProblem double_prob =
        estimator::build_slam_problem(two_poses, landmarks, double_counted_cfg);
    EXPECT_TRUE(double_prob.relative_pose_factor_count == 1);

    slam::State state_clean = no_double_prob.initial_state;
    EXPECT_TRUE(slam::optimize(no_double_prob.graph, state_clean).succeeded());
    const auto marg_clean = slam::compute_marginal_covariances(no_double_prob.graph, state_clean);
    EXPECT_TRUE(marg_clean.has_value());

    slam::State state_double = double_prob.initial_state;
    EXPECT_TRUE(slam::optimize(double_prob.graph, state_double).succeeded());
    const auto marg_double = slam::compute_marginal_covariances(double_prob.graph, state_double);
    EXPECT_TRUE(marg_double.has_value());

    // Without double counting, P1 converges to exact ground truth gt_p1; double counting pulls P1 toward drifted n1,
    // and double counting artificially shrinks P1's marginal covariance trace below the true Fisher bound.
    const Eigen::Vector2d clean_err =
        utils::siValue(state_clean.pose(slam::pose_variable_id(n1.pose_id)).translation) -
        utils::siValue(gt_p1.translation);
    const Eigen::Vector2d double_err =
        utils::siValue(state_double.pose(slam::pose_variable_id(n1.pose_id)).translation) -
        utils::siValue(gt_p1.translation);
    EXPECT_TRUE(clean_err.norm() < 1.0e-5);
    EXPECT_TRUE(double_err.norm() > 0.05);

    const Eigen::Matrix3d cov_p1_clean =
        *marg_clean->pose_covariance(slam::pose_variable_id(n1.pose_id));
    const Eigen::Matrix3d cov_p1_double =
        *marg_double->pose_covariance(slam::pose_variable_id(n1.pose_id));
    EXPECT_TRUE(cov_p1_double.trace() < 0.65 * cov_p1_clean.trace());

    // 2. Three-pose problem [P0, P1, P2]: UnconstrainedPosesOnly adds exactly 1 RelativePoseFactor bridging (P1, P2).
    const std::vector<odometry::TrajectoryNode> three_poses = {n0, n1, n2};
    const estimator::BuiltSlamProblem bridge_prob =
        estimator::build_slam_problem(three_poses, landmarks, pure_cfg);
    EXPECT_TRUE(bridge_prob.relative_pose_factor_count == 1);

    estimator::SlamBackend backend(pure_cfg);
    const estimator::SlamBackendResult bridge_res = backend.update(three_poses, landmarks);
    EXPECT_TRUE(bridge_res.diagnostics.optimized_this_frame);
    const Eigen::Vector2d p2_err =
        utils::siValue(bridge_res.current_pose.translation) -
        utils::siValue(gt_p2.translation);
    EXPECT_TRUE(p2_err.norm() < 1.0e-4);
    EXPECT_TRUE(bridge_res.current_pose_covariance.all_finite());
    EXPECT_TRUE(bridge_res.current_pose_covariance.trace() > cov_p1_clean.trace());
}

// Adversarial test factor with non-zero linear gradient at the origin $(0, 0)$ whose true nonlinear cost
// strictly increases for every non-zero step $\Delta\mathbf{x} \neq \mathbf{0}$, forcing LM trial rejections.
class AdversarialStallFactor final : public slam::SizedFactor<1, 1> {
public:
    explicit AdversarialStallFactor(utils::VariableId lm_id)
        : slam::SizedFactor<1, 1>({lm_id}) {}

    void evaluate(
        const slam::State& state,
        Eigen::VectorXd& residual,
        slam::JacobianBlocks* jacobians = nullptr
    ) const override {
        const Eigen::Vector2d p = utils::siValue(state.landmark(this->variables()[0]));
        residual.resize(1);
        residual(0) = 1.0 + 4.0 * std::sqrt(p.squaredNorm());

        if (jacobians != nullptr) {
            jacobians->resize(1);
            (*jacobians)[0].variable_id = this->variables()[0];
            (*jacobians)[0].matrix.resize(1, 2);
            (*jacobians)[0].matrix << 2.0, 0.0;
        }
    }
};

void test_lm_rejected_step_stall_guard() {
    slam::State state;
    const utils::VariableId l0{101};
    state.set_landmark(l0, utils::pos2d(0.0, 0.0));

    slam::FactorGraph graph;
    graph.emplace_factor<AdversarialStallFactor>(l0);

    slam::OptimizerConfig cfg;
    cfg.method = slam::SolverMethod::LevenbergMarquardt;
    cfg.initial_lambda = 1.0e-2;
    cfg.max_lambda = 1.0e8;
    cfg.max_lm_trials = 30;
    cfg.step_norm_tol = 1.0e-5;
    cfg.gradient_inf_tol = 1.0e-7;

    slam::LinearizedSystem final_sys;
    const slam::OptimizationSummary sum = slam::optimize(graph, state, cfg, &final_sys);
    EXPECT_TRUE(sum.succeeded());
    EXPECT_TRUE(sum.accepted_steps == 0);
    EXPECT_TRUE(sum.final_gradient_inf_norm > 1.0);
    // Must NOT falsely report ConvergedStepNorm or LinearSolverFailure when lambda inflation shrinks trials!
    EXPECT_TRUE(sum.status == slam::OptimizationStatus::MaxIterationsReached);
    EXPECT_TRUE(final_sys.layout.total_tangent_dim == 2);
}

void test_variable_dt_constant_velocity_motion_factor() {
    const utils::VariableId p0{1};
    const utils::VariableId p1{2};
    const utils::VariableId p2{3};

    const utils::Duration dt_prev = utils::duration(0.04);
    const utils::Duration dt_curr = utils::duration(0.12);
    const double speed_mps = 8.0;
    const double yaw_rate_rps = 0.35;

    const double dx1 = speed_mps * utils::siValue(dt_prev);
    const double dpsi1 = yaw_rate_rps * utils::siValue(dt_prev);
    const geometry::Pose2d step1{
        .translation = utils::pos2d(dx1, 0.5 * dx1 * dpsi1),
        .yaw = utils::angle(dpsi1)
    };

    const double dx2 = speed_mps * utils::siValue(dt_curr);
    const double dpsi2 = yaw_rate_rps * utils::siValue(dt_curr);
    const geometry::Pose2d step2{
        .translation = utils::pos2d(dx2, 0.5 * dx2 * dpsi2),
        .yaw = utils::angle(dpsi2)
    };

    const geometry::Pose2d pose0{
        .translation = utils::pos2d(1.5, -0.8),
        .yaw = utils::angle(3.10)
    };
    const geometry::Pose2d pose1 = pose0.compose(step1);
    const geometry::Pose2d pose2 = pose1.compose(step2);

    slam::State steady_state;
    steady_state.set_pose(p0, pose0);
    steady_state.set_pose(p1, pose1);
    steady_state.set_pose(p2, pose2);

    const slam::ConstantVelocityMotionFactor cv_var_dt(
        p0,
        p1,
        p2,
        dt_prev,
        dt_curr,
        utils::length(0.05),
        utils::degAngle(1.5)
    );
    Eigen::VectorXd res;
    cv_var_dt.evaluate(steady_state, res, nullptr);
    EXPECT_TRUE(res.norm() < 1.0e-12);
    EXPECT_TRUE(slam::check_factor_jacobians(cv_var_dt, steady_state, 1.0e-6, 1.0e-7).passed);

    // Perturb middle pose and verify Jacobians remain exact at non-zero residual across +/-pi wrap.
    steady_state.set_pose(p1, pose1.plus(Eigen::Vector3d(0.12, -0.07, -0.09)));
    EXPECT_TRUE(slam::check_factor_jacobians(cv_var_dt, steady_state, 1.0e-6, 1.0e-7).passed);

    // Verify build_slam_problem inserts ConstantVelocityMotionFactor across non-uniform node timestamps.
    const std::vector<odometry::TrajectoryNode> uneven_traj = {
        odometry::TrajectoryNode{.pose_id = utils::PoseId{1}, .frame_index = utils::FrameIndex{1}, .timestamp = utils::duration(0.00), .world_from_vehicle = pose0},
        odometry::TrajectoryNode{.pose_id = utils::PoseId{2}, .frame_index = utils::FrameIndex{2}, .timestamp = utils::duration(0.04), .world_from_vehicle = pose1, .relative_motion = step1},
        odometry::TrajectoryNode{.pose_id = utils::PoseId{3}, .frame_index = utils::FrameIndex{5}, .timestamp = utils::duration(0.16), .world_from_vehicle = pose2, .relative_motion = step2}
    };
    estimator::SlamBackendConfig cfg;
    cfg.backbone.planar_arc_lateral_sigma = utils::length(0.0);
    cfg.backbone.mode = estimator::BackboneMode::None;
    const estimator::BuiltSlamProblem prob = estimator::build_slam_problem(uneven_traj, {}, cfg);
    // 1 PosePriorFactor + 1 ConstantVelocityMotionFactor = 2 factors, with zero cost on steady-velocity arc.
    EXPECT_TRUE(prob.graph.size() == 2);
    EXPECT_TRUE(prob.graph.evaluate_cost(prob.initial_state) < 1.0e-20);
}

void test_first_observation_high_variance_gate() {
    const geometry::Pose2d p0 = geometry::Pose2d::identity();
    const geometry::Pose2d p1{.translation = utils::pos2d(2.0, 0.0), .yaw = utils::angle(0.0)};
    const geometry::Pose2d p2{.translation = utils::pos2d(4.0, 0.0), .yaw = utils::angle(0.0)};
    const std::vector<odometry::TrajectoryNode> traj = {
        odometry::TrajectoryNode{.pose_id = utils::PoseId{1}, .frame_index = utils::FrameIndex{1}, .timestamp = utils::duration(0.0), .world_from_vehicle = p0, .pose_observable = true},
        odometry::TrajectoryNode{.pose_id = utils::PoseId{2}, .frame_index = utils::FrameIndex{2}, .timestamp = utils::duration(0.1), .world_from_vehicle = p1, .relative_motion = p1, .pose_observable = true},
        odometry::TrajectoryNode{.pose_id = utils::PoseId{3}, .frame_index = utils::FrameIndex{3}, .timestamp = utils::duration(0.2), .world_from_vehicle = p2, .relative_motion = p1, .pose_observable = true}
    };

    const utils::Position2d true_cone = utils::pos2d(10.0, 1.5);
    mapping::GlobalLandmark lm;
    lm.id = utils::LandmarkId{1};
    lm.status = mapping::LandmarkStatus::Confirmed;
    lm.position = utils::pos2d(14.0, 1.5);

    auto make_rec = [&](utils::PoseId pid, uint64_t frame_idx, const utils::Position2d& local_pos, double var_m2) {
        camera::LocalConeObservation lobs;
        lobs.detection_id = utils::DetectionId{frame_idx};
        lobs.position = local_pos;
        lobs.covariance = utils::cov2d(var_m2 * Eigen::Matrix2d::Identity());
        return mapping::LandmarkObservationRecord{
            .pose_id = pid,
            .frame_index = frame_idx,
            .track_id = utils::TrackId{1},
            .detection_id = lobs.detection_id,
            .local_observation = lobs,
            .world_position = true_cone,
            .world_observation_covariance = lobs.covariance
        };
    };

    // First observation has huge variance (trace = 24.0 > 6.25) and +4.5m depth corruption; next two are clean.
    lm.observation_history = {
        make_rec(utils::PoseId{1}, 1, utils::pos2d(14.5, 1.5), 12.0),
        make_rec(utils::PoseId{2}, 2, p1.inverse_transform_point(true_cone), 0.03),
        make_rec(utils::PoseId{3}, 3, p2.inverse_transform_point(true_cone), 0.03)
    };
    lm.observation_count = 3;

    estimator::SlamBackendConfig cfg;
    cfg.observation.max_cone_factor_variance = utils::area(6.25);
    cfg.observation.huber_cone_threshold = 0.0;
    const estimator::BuiltSlamProblem prob = estimator::build_slam_problem(traj, {lm}, cfg);
    EXPECT_TRUE(prob.cone_factor_count == 2);

    slam::State solved = prob.initial_state;
    EXPECT_TRUE(slam::optimize(prob.graph, solved).succeeded());
    const utils::Position2d opt_lm = solved.landmark(slam::landmark_variable_id(lm.id));
    EXPECT_TRUE(utils::distance(opt_lm, true_cone) < utils::length(1.0e-3));

    // Fallback check: when ALL observations exceed max_cone_factor_variance_m2, retain the single lowest-variance one.
    mapping::GlobalLandmark noisy_only_lm = lm;
    noisy_only_lm.observation_history = {
        make_rec(utils::PoseId{1}, 1, utils::pos2d(14.5, 1.5), 10.0),
        make_rec(utils::PoseId{2}, 2, p1.inverse_transform_point(true_cone), 4.0)
    };
    const estimator::BuiltSlamProblem fallback_prob =
        estimator::build_slam_problem(traj, {noisy_only_lm}, cfg);
    EXPECT_TRUE(fallback_prob.cone_factor_count == 1);
}

void test_high_drift_landmark_confirmation_and_loop_reassociation() {
    const std::string yaml_path =
        std::filesystem::exists("input/bcn_trackdrive/camera_config.yaml")
            ? "input/bcn_trackdrive/camera_config.yaml"
            : "../input/bcn_trackdrive/camera_config.yaml";
    const camera::CameraCalibration cal = config::load_camera_calibration(yaml_path);

    mapping::GlobalConeMap global_map(cal);
    estimator::SlamBackendConfig backend_cfg;
    backend_cfg.cadence.optimize_every_n_frames = 2;
    backend_cfg.backbone.planar_arc_lateral_sigma = utils::length(0.0);
    backend_cfg.backbone.constant_velocity_lon_sigma = utils::length(0.0);
    backend_cfg.backbone.mode = estimator::BackboneMode::DifferentialBackbone;
    estimator::SlamBackend backend(backend_cfg);

    auto make_track = [](uint64_t tid, uint64_t f, const utils::Position2d& local_pos, double var_m2) {
        camera::LocalConeObservation lobs{
            .detection_id = utils::DetectionId{f * 10 + tid},
            .position = local_pos,
            .covariance = utils::cov2d(var_m2 * Eigen::Matrix2d::Identity()),
            .color = perception::ConeColor::Blue,
            .confidence = 0.92f
        };
        return tracking::ConeTrack{
            .id = utils::TrackId{tid},
            .state = tracking::TrackState::Confirmed,
            .last_status = tracking::AssociationStatus::Matched,
            .position = local_pos,
            .state_covariance = var_m2 * Eigen::Matrix4d::Identity(),
            .latest_observation = lobs,
            .prev_matched_observation = lobs,
            .color = perception::ConeColor::Blue,
            .matched_detection_id = lobs.detection_id,
            .total_hits = 3,
            .consecutive_hits = 3,
            .missed_frames = 0
        };
    };

    std::vector<odometry::TrajectoryNode> raw_traj;
    auto push_pose = [&](uint64_t f, const geometry::Pose2d& pose, double rel_trans_var_m2) {
        const geometry::Pose2d rel = raw_traj.empty()
            ? geometry::Pose2d::identity()
            : geometry::Pose2d::between(raw_traj.back().world_from_vehicle, pose);
        Eigen::Matrix3d step_cov = Eigen::Matrix3d::Zero();
        step_cov(0, 0) = rel_trans_var_m2;
        step_cov(1, 1) = rel_trans_var_m2;
        step_cov(2, 2) = 1.0e-4;
        odometry::TrajectoryNode node{
            .pose_id = utils::PoseId{f},
            .frame_index = utils::FrameIndex{f},
            .timestamp = utils::duration(static_cast<double>(f) * 0.04),
            .world_from_vehicle = pose,
            .pose_covariance = geometry::WorldPoseCovariance3d{step_cov},
            .relative_motion = rel,
            .relative_covariance = geometry::LocalPoseCovariance3d{step_cov},
            .pose_observable = (f > 1),
            .inlier_count = 3
        };
        raw_traj.push_back(node);
        return odometry::OdometryResult{
            .frame_index = utils::FrameIndex{f},
            .timestamp = node.timestamp,
            .estimator_state = odometry::EstimatorState::Tracking,
            .scale_observability = odometry::ScaleObservability::Approximate,
            .pose_observable = (f > 1),
            .current_pose = pose,
            .current_pose_covariance = geometry::WorldPoseCovariance3d{step_cov},
            .latest_node = node
        };
    };

    // Frame 1: Anchor pose T_0, then Frame 2 steps 40m away with 2.0 m^2 relative variance (global trace > 4.0 m^2 >> 0.45 m^2).
    (void)global_map.update({}, push_pose(1, geometry::Pose2d::identity(), 1.0e-6));
    (void)backend.update(raw_traj, global_map.landmarks());

    const utils::Position2d far_cone = utils::pos2d(48.0, 2.0);
    for (uint64_t f = 2; f <= 4; ++f) {
        const geometry::Pose2d pose{
            .translation = utils::pos2d(40.0 + 0.5 * static_cast<double>(f - 2), 0.0),
            .yaw = utils::angle(0.0)
        };
        const double rel_var = (f == 2) ? 2.0 : 1.0e-3;
        const odometry::OdometryResult raw_odom = push_pose(f, pose, rel_var);
        const odometry::OdometryResult pred_odom = backend.predict_odometry(raw_odom);
        (void)global_map.update(
            {make_track(1, f, pose.inverse_transform_point(far_cone), 0.02)},
            pred_odom
        );
        const estimator::SlamBackendResult sres = backend.update(raw_traj, global_map.landmarks());
        if (sres.diagnostics.optimized_this_frame) {
            global_map.sync_optimized_landmarks(sres.optimized_landmarks, sres.optimized_trajectory);
        }
    }

    // Despite global marginal covariance trace > 4.0 m^2 (far above max_confirmation_variance_m2 = 0.45),
    // local triangulation precision promotes the cone to Confirmed, preventing mass rejection later!
    EXPECT_TRUE(global_map.landmarks().size() == 1);
    EXPECT_TRUE(global_map.landmarks()[0].status == mapping::LandmarkStatus::Confirmed);
    // And after SLAM sync on Frame 4, the unobserved historical landmark carries global marginal uncertainty (> 3.0 m^2),
    // allowing long-term loop-closure re-association across ~1.2m of open-loop drift!
    EXPECT_TRUE(utils::siValue(global_map.landmarks()[0].marginal_covariance).trace() > 3.0);

    // Advance 30 empty frames past max_tentative_unseen_frames (24): Confirmed landmark must stay Confirmed, never Rejected!
    for (uint64_t f = 5; f <= 35; ++f) {
        const geometry::Pose2d pose{
            .translation = utils::pos2d(60.0 + 0.5 * static_cast<double>(f - 5), 0.0),
            .yaw = utils::angle(0.0)
        };
        const odometry::OdometryResult raw_odom = push_pose(f, pose, 1.0e-3);
        (void)global_map.update({}, backend.predict_odometry(raw_odom));
    }
    EXPECT_TRUE(global_map.landmarks()[0].status == mapping::LandmarkStatus::Confirmed);

    // Re-approach at Frame 36 with 1.15m of open-loop drift: must re-associate to Landmark #1 instead of spawning a duplicate!
    const geometry::Pose2d drifted_return_pose{.translation = utils::pos2d(41.15, 0.0), .yaw = utils::angle(0.0)};
    const utils::Position2d true_local_from_40 =
        geometry::Pose2d{.translation = utils::pos2d(40.0, 0.0), .yaw = utils::angle(0.0)}.inverse_transform_point(far_cone);
    const odometry::OdometryResult return_odom = push_pose(36, drifted_return_pose, 1.0e-3);
    const mapping::GlobalMapResult loop_mres = global_map.update(
        {make_track(9, 36, true_local_from_40, 0.03)},
        return_odom
    );
    EXPECT_TRUE(global_map.landmarks().size() == 1);
    EXPECT_TRUE(loop_mres.diagnostics.matched_count == 1);
    EXPECT_TRUE(loop_mres.diagnostics.new_landmarks_count == 0);
}

void test_loop_closure_snaps_late_pose_without_dragging_origin_landmarks() {
    const std::string yaml_path =
        std::filesystem::exists("input/bcn_trackdrive/camera_config.yaml")
            ? "input/bcn_trackdrive/camera_config.yaml"
            : "../input/bcn_trackdrive/camera_config.yaml";
    const camera::CameraCalibration cal = config::load_camera_calibration(yaml_path);

    mapping::GlobalConeMap global_map(cal);
    estimator::SlamBackendConfig backend_cfg;
    backend_cfg.cadence.optimize_every_n_frames = 1;
    backend_cfg.backbone.planar_arc_lateral_sigma = utils::length(0.0);
    backend_cfg.backbone.constant_velocity_lon_sigma = utils::length(0.0);
    backend_cfg.backbone.mode = estimator::BackboneMode::DifferentialBackbone;
    estimator::SlamBackend backend(backend_cfg);
    std::vector<odometry::TrajectoryNode> raw_traj;

    auto make_track = [](uint64_t tid,
                         uint64_t f,
                         const utils::Position2d& local_pos,
                         double var_m2,
                         perception::ConeColor color) {
        camera::LocalConeObservation lobs{
            .detection_id = utils::DetectionId{f * 10 + tid},
            .position = local_pos,
            .covariance = utils::cov2d(var_m2 * Eigen::Matrix2d::Identity()),
            .color = color,
            .confidence = 0.92f
        };
        return tracking::ConeTrack{
            .id = utils::TrackId{tid},
            .state = tracking::TrackState::Confirmed,
            .last_status = tracking::AssociationStatus::Matched,
            .position = local_pos,
            .state_covariance = var_m2 * Eigen::Matrix4d::Identity(),
            .latest_observation = lobs,
            .prev_matched_observation = lobs,
            .color = color,
            .matched_detection_id = lobs.detection_id,
            .total_hits = 3,
            .consecutive_hits = 3,
            .missed_frames = 0
        };
    };

    auto push_pose = [&](uint64_t frame_idx,
                         const geometry::Pose2d& pose,
                         double rel_trans_var_m2,
                         double rel_yaw_var_rad2) {
        const geometry::Pose2d rel = raw_traj.empty()
            ? geometry::Pose2d::identity()
            : geometry::Pose2d::between(raw_traj.back().world_from_vehicle, pose);
        const Eigen::Matrix3d step_cov_mat = Eigen::Vector3d(
            rel_trans_var_m2,
            rel_trans_var_m2,
            rel_yaw_var_rad2
        ).asDiagonal();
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
            .inlier_count = 3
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
            .latest_node = node
        };
    };

    const utils::Position2d gt_left_cone = utils::pos2d(6.0, 1.8);
    const utils::Position2d gt_right_cone = utils::pos2d(6.5, -1.8);

    // Pass 0 (frames 1..4): Car starts at origin and observes both start-line cones cleanly.
    for (uint64_t f = 1; f <= 4; ++f) {
        const geometry::Pose2d gt_pose{
            .translation = utils::pos2d(0.8 * static_cast<double>(f - 1), 0.0),
            .yaw = utils::angle(0.0)
        };
        const odometry::OdometryResult raw_odom = push_pose(f, gt_pose, 1.0e-4, 1.0e-5);
        const odometry::OdometryResult pred_odom = backend.predict_odometry(raw_odom);
        (void)global_map.update(
            {
                make_track(1, f * 10 + 1, gt_pose.inverse_transform_point(gt_left_cone), 0.01, perception::ConeColor::Blue),
                make_track(2, f * 10 + 2, gt_pose.inverse_transform_point(gt_right_cone), 0.01, perception::ConeColor::Yellow)
            },
            pred_odom
        );
        const estimator::SlamBackendResult sres = backend.update(raw_traj, global_map.landmarks());
        if (sres.diagnostics.optimized_this_frame) {
            global_map.sync_optimized_landmarks(sres.optimized_landmarks, sres.optimized_trajectory);
        }
    }

    // Traverse an open-loop circuit (frames 5..99) that accumulates (-0.75m, +0.35m) of translational drift.
    for (uint64_t f = 5; f <= 99; ++f) {
        const double progress = static_cast<double>(f - 4) / 95.0;
        const geometry::Pose2d drifted_pose{
            .translation = utils::pos2d(
                2.4 * (1.0 - progress) - 0.75 * progress,
                0.35 * progress
            ),
            .yaw = utils::angle(0.0)
        };
        const odometry::OdometryResult raw_odom = push_pose(f, drifted_pose, 0.02, 1.0e-3);
        (void)global_map.update({}, backend.predict_odometry(raw_odom));
    }

    // Frame 100..102: True vehicle returns to (0.0..1.6, 0.0), while raw odometry is drifted by (-0.75, +0.35).
    estimator::SlamBackendResult final_slam_res{};
    geometry::Pose2d final_gt_pose{};
    for (uint64_t f = 100; f <= 102; ++f) {
        final_gt_pose = geometry::Pose2d{
            .translation = utils::pos2d(0.8 * static_cast<double>(f - 100), 0.0),
            .yaw = utils::angle(0.0)
        };
        const geometry::Pose2d drifted_return_pose{
            .translation = utils::pos2d(-0.75 + 0.8 * static_cast<double>(f - 100), 0.35),
            .yaw = utils::angle(0.0)
        };
        const odometry::OdometryResult raw_odom = push_pose(f, drifted_return_pose, 1.0e-3, 1.0e-4);
        const odometry::OdometryResult pred_odom = backend.predict_odometry(raw_odom);
        (void)global_map.update(
            {
                make_track(11, f, final_gt_pose.inverse_transform_point(gt_left_cone), 0.08, perception::ConeColor::Blue),
                make_track(12, f, final_gt_pose.inverse_transform_point(gt_right_cone), 0.08, perception::ConeColor::Yellow)
            },
            pred_odom
        );
        final_slam_res = backend.update(raw_traj, global_map.landmarks());
        if (final_slam_res.diagnostics.optimized_this_frame) {
            global_map.sync_optimized_landmarks(
                final_slam_res.optimized_landmarks,
                final_slam_res.optimized_trajectory
            );
        }
    }

    // Origin landmarks must stay anchored within 0.10m of ground truth while the return pose snaps to final_gt_pose
    // without spurious lever-arm yaw twisting.
    EXPECT_TRUE(
        utils::siValue(utils::distance(global_map.landmarks()[0].position, gt_left_cone)) < 0.10
    );
    EXPECT_TRUE(
        utils::siValue(utils::distance(global_map.landmarks()[1].position, gt_right_cone)) < 0.10
    );
    EXPECT_TRUE(
        utils::siValue(utils::distance(final_slam_res.current_pose.translation, final_gt_pose.translation)) < 0.15
    );
    EXPECT_TRUE(
        std::abs(utils::degValue(geometry::wrap_angle(final_slam_res.current_pose.yaw - final_gt_pose.yaw))) < 1.0
    );

    // Multi-lap raw-odometry yaw drift guard: if open-loop raw odometry yaw has drifted by +50 deg on Lap 3
    // while the SLAM-aligned observation record yaw (vehicle_yaw) matches Pass 1 (0 deg), build_slam_problem
    // must retain the multi-pass ConeObservationFactors rather than dropping them due to raw odometry drift.
    std::vector<odometry::TrajectoryNode> drifted_yaw_traj = raw_traj;
    drifted_yaw_traj.back().world_from_vehicle.yaw = utils::degAngle(50.0);
    const estimator::BuiltSlamProblem built_with_raw_yaw_drift = estimator::build_slam_problem(
        drifted_yaw_traj,
        global_map.landmarks(),
        backend_cfg,
        estimator::SlamBuildContext{.warm_start_state = &backend.warm_start_state()}
    );
    EXPECT_TRUE(built_with_raw_yaw_drift.cone_factor_count == final_slam_res.diagnostics.cone_factors);
}

void test_video_sequence_factor_graph_slam() {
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
        std::println("Skipping video sequence SLAM test (assets not found).");
        return;
    }

    const YAML::Node config_root = YAML::LoadFile(config_path);
    const perception::RoiMask roi_mask(config::load_roi_config(config_root));
    const camera::CameraCalibration cal = config::load_camera_calibration(config_root);
    const camera::GroundProjector local_mapper(cal);
    perception::YoloConeDetector detector(
        perception::YoloConeDetectorConfig{.model_path = model_path}
    );

    cv::VideoCapture cap(video_path);
    EXPECT_TRUE(cap.isOpened());
    const double fps = std::max(1.0, cap.get(cv::CAP_PROP_FPS));
    const utils::Duration dt = utils::duration(1.0 / fps);

    // 1. Run 100 frames of frontend-only trajectory + global map, then verify batch graph initialization + optimization
    // strictly reduces observation inconsistency and produces valid pose/landmark marginal covariances.
    tracking::ConeTracker batch_tracker(cal);
    odometry::MonocularOdometry batch_odom(cal);
    mapping::GlobalConeMap batch_map(cal, {}, roi_mask);

    cv::Mat frame;
    for (int32_t f = 0; f < 100 && cap.read(frame); ++f) {
        const cv::Mat masked = roi_mask.apply(frame);
        const auto dets = detector.detect(masked);
        const auto obs = perception::project_detections_to_ground(local_mapper, dets);
        const auto tr =
            batch_tracker.update(obs, utils::FrameIndex{static_cast<uint64_t>(f + 1)}, dt);
        const auto ores = batch_odom.update(tr.tracks, utils::FrameIndex{static_cast<uint64_t>(f + 1)}, dt);
        (void)batch_map.update(tr.tracks, ores);
    }

    estimator::BuiltSlamProblem batch_problem =
        estimator::build_slam_problem(batch_odom.trajectory(), batch_map.landmarks());
    EXPECT_TRUE(batch_problem.pose_variable_count == batch_odom.trajectory().size());
    EXPECT_TRUE(batch_problem.landmark_variable_count >= 15);
    EXPECT_TRUE(batch_problem.cone_factor_count >= 400);

    slam::State batch_state = std::move(batch_problem.initial_state);
    const slam::OptimizationSummary batch_summary =
        slam::optimize(batch_problem.graph, batch_state);
    EXPECT_TRUE(batch_summary.succeeded());
    EXPECT_TRUE(batch_summary.final_cost < batch_summary.initial_cost);

    const auto batch_marginals =
        slam::compute_marginal_covariances(batch_problem.graph, batch_state);
    EXPECT_TRUE(batch_marginals.has_value());

    // Verify batch optimization preserves physical corner rotation (~+124 deg) without lateral hovercraft crabbing.
    const geometry::Pose2d& batch_end_pose = batch_state.pose(
        slam::pose_variable_id(batch_odom.trajectory().back().pose_id)
    );
    const geometry::Pose2d& raw_batch_end_pose =
        batch_odom.trajectory().back().world_from_vehicle;
    const double batch_yaw_diff_deg = std::abs(
        utils::degValue(geometry::wrap_angle(batch_end_pose.yaw - raw_batch_end_pose.yaw))
    );
    EXPECT_TRUE(batch_yaw_diff_deg < 10.0);
    EXPECT_TRUE(
        utils::siValue(utils::distance(batch_end_pose.translation, raw_batch_end_pose.translation)) < 6.0
    );

    std::println(
        "[Video Batch SLAM (f=0..100)] poses: {} | landmarks: {} | cone_factors: {} | rel_factors: {} | cost: {:.2f} -> {:.2f} ({} iters)",
        batch_problem.pose_variable_count,
        batch_problem.landmark_variable_count,
        batch_problem.cone_factor_count,
        batch_problem.relative_pose_factor_count,
        batch_summary.initial_cost,
        batch_summary.final_cost,
        batch_summary.iterations
    );

    // 2. Run online SlamBackend + GlobalConeMap landmark sync on high-yaw cornering segment (f=300..380).
    tracking::ConeTracker online_tracker(cal);
    odometry::MonocularOdometry online_odom(cal);
    mapping::GlobalConeMap online_map(cal, {}, roi_mask);
    estimator::SlamBackend online_backend;

    cap.set(cv::CAP_PROP_POS_FRAMES, 300.0);
    double max_backend_ms = 0.0;
    estimator::SlamBackendResult last_slam_res{};
    std::vector<mapping::OptimizedLandmarkEstimate> last_opt_landmarks{};

    for (int32_t f = 0; f < 80 && cap.read(frame); ++f) {
        const cv::Mat masked = roi_mask.apply(frame);
        const auto dets = detector.detect(masked);
        const auto obs = perception::project_detections_to_ground(local_mapper, dets);
        const auto tr =
            online_tracker.update(obs, utils::FrameIndex{static_cast<uint64_t>(f + 1)}, dt);

        const odometry::OdometryResult raw_ores =
            online_odom.update(tr.tracks, utils::FrameIndex{static_cast<uint64_t>(f + 1)}, dt);
        const odometry::OdometryResult pred_ores = online_backend.predict_odometry(raw_ores);
        (void)online_map.update(tr.tracks, pred_ores);

        const auto t0 = std::chrono::steady_clock::now();
        last_slam_res = online_backend.update(online_odom.trajectory(), online_map.landmarks());
        if (last_slam_res.diagnostics.optimized_this_frame) {
            last_opt_landmarks = last_slam_res.optimized_landmarks;
            online_map.sync_optimized_landmarks(
                last_slam_res.optimized_landmarks,
                last_slam_res.optimized_trajectory
            );
        }
        const auto t1 = std::chrono::steady_clock::now();

        const double elapsed_ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
        max_backend_ms = std::max(max_backend_ms, elapsed_ms);
    }

    EXPECT_TRUE(last_slam_res.optimized_trajectory.size() == 80);
    EXPECT_TRUE(last_opt_landmarks.size() >= 12);
    EXPECT_TRUE(last_slam_res.current_pose_covariance.all_finite());
    EXPECT_TRUE(last_slam_res.current_pose_covariance.trace() > 0.0);

    // Verify online cornering SLAM tracks the ~100 deg hairpin turn closely without yaw under-rotation or scale blowup.
    const geometry::Pose2d& raw_corner_end =
        online_odom.trajectory().back().world_from_vehicle;
    const double corner_yaw_diff_deg = std::abs(
        utils::degValue(geometry::wrap_angle(last_slam_res.current_pose.yaw - raw_corner_end.yaw))
    );
    EXPECT_TRUE(corner_yaw_diff_deg < 10.0);
    EXPECT_TRUE(
        utils::siValue(utils::distance(last_slam_res.current_pose.translation, raw_corner_end.translation)) < 5.0
    );

    for (const mapping::OptimizedLandmarkEstimate& lm_est : last_opt_landmarks) {
        const Eigen::Vector2d pos_m = utils::siValue(lm_est.position);
        const Eigen::Matrix2d cov_m2 = utils::siValue(lm_est.marginal_covariance);
        EXPECT_TRUE(pos_m.allFinite());
        EXPECT_TRUE(cov_m2.allFinite());
        EXPECT_TRUE(cov_m2(0, 0) > 0.0 && cov_m2(1, 1) > 0.0);
    }

    std::println(
        "[Video Online Corner SLAM (f=300..380)] poses: {} | opt_landmarks: {} | cone_factors: {} | rel_factors: {} | max_backend_ms: {:.2f} ms",
        last_slam_res.diagnostics.total_trajectory_poses,
        last_opt_landmarks.size(),
        last_slam_res.diagnostics.cone_factors,
        last_slam_res.diagnostics.relative_pose_factors,
        max_backend_ms
    );

    // 3. Extended 360-frame online sequence check (f=0..360): verify cadence adherence (no +90 frame solve storm),
    // sub-20ms p95 latency, and worst-case latency within the 24 FPS (41.7 ms) frame budget.
    tracking::ConeTracker ext_tracker(cal);
    odometry::MonocularOdometry ext_odom(cal);
    mapping::GlobalConeMap ext_map(cal, {}, roi_mask);
    estimator::SlamBackend ext_backend;

    cap.set(cv::CAP_PROP_POS_FRAMES, 0.0);
    size_t optimized_frame_count = 0;
    std::vector<double> ext_backend_ms_samples;
    ext_backend_ms_samples.reserve(360);
    double max_ext_backend_ms = 0.0;
    estimator::SlamBackendResult ext_last_res{};
    size_t ext_last_opt_landmark_count = 0;

    for (int32_t f = 0; f < 360 && cap.read(frame); ++f) {
        const cv::Mat masked = roi_mask.apply(frame);
        const auto dets = detector.detect(masked);
        const auto obs = perception::project_detections_to_ground(local_mapper, dets);
        const auto tr =
            ext_tracker.update(obs, utils::FrameIndex{static_cast<uint64_t>(f + 1)}, dt);

        const odometry::OdometryResult raw_ores =
            ext_odom.update(tr.tracks, utils::FrameIndex{static_cast<uint64_t>(f + 1)}, dt);
        const odometry::OdometryResult pred_ores = ext_backend.predict_odometry(raw_ores);
        (void)ext_map.update(tr.tracks, pred_ores);

        const auto t0 = std::chrono::steady_clock::now();
        ext_last_res = ext_backend.update(ext_odom.trajectory(), ext_map.landmarks());
        if (ext_last_res.diagnostics.optimized_this_frame) {
            ext_last_opt_landmark_count = ext_last_res.optimized_landmarks.size();
            ext_map.sync_optimized_landmarks(
                ext_last_res.optimized_landmarks,
                ext_last_res.optimized_trajectory
            );
            ++optimized_frame_count;
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double step_ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
        ext_backend_ms_samples.push_back(step_ms);
        max_ext_backend_ms = std::max(max_ext_backend_ms, step_ms);
        EXPECT_TRUE(ext_last_res.diagnostics.total_trajectory_poses == ext_odom.trajectory().size());
    }

    std::ranges::sort(ext_backend_ms_samples);
    const double p95_ext_backend_ms = ext_backend_ms_samples.empty()
        ? 0.0
        : ext_backend_ms_samples[std::min(
              ext_backend_ms_samples.size() - 1,
              (ext_backend_ms_samples.size() * 95) / 100
          )];

    std::println(
        "[Video Extended Scaling & Cadence (f=0..360)] poses: {} | optimized_frames: {}/360 | opt_landmarks: {} | p95_backend_ms: {:.2f} ms | max_backend_ms: {:.2f} ms",
        ext_last_res.optimized_trajectory.size(),
        optimized_frame_count,
        ext_last_opt_landmark_count,
        p95_ext_backend_ms,
        max_ext_backend_ms
    );

    EXPECT_TRUE(ext_last_res.optimized_trajectory.size() == 360);
    // Cadence = every 3 frames (+ initial 2 frames + occasional >=90-frame re-observations) must stay far below 360!
    EXPECT_TRUE(optimized_frame_count >= 118 && optimized_frame_count <= 135);
    EXPECT_TRUE(p95_ext_backend_ms < 20.0);
    EXPECT_TRUE(max_ext_backend_ms < 41.7);
}

void test_post_lap_relocalization_bridges_dropout_trajectory_span() {
    estimator::SlamBackendConfig cfg;
    cfg.cadence.optimize_every_n_frames = 3;
    estimator::SlamBackend backend(cfg);

    const std::vector<utils::Position2d> gt_cones = {
        utils::pos2d(5.0,  1.8),
        utils::pos2d(5.0, -1.8),
        utils::pos2d(16.0, 1.8),
        utils::pos2d(16.0,-1.8)
    };
    const Eigen::Matrix2d obs_cov = 0.02 * Eigen::Matrix2d::Identity();

    std::vector<mapping::GlobalLandmark> landmarks;
    for (size_t i = 0; i < gt_cones.size(); ++i) {
        mapping::GlobalLandmark lm;
        lm.id = utils::LandmarkId{static_cast<uint64_t>(i + 1)};
        lm.status = mapping::LandmarkStatus::Confirmed;
        lm.position = gt_cones[i];
        lm.marginal_covariance = utils::cov2d(obs_cov);
        lm.created_pose_id = utils::PoseId{1};
        lm.created_frame = 1;
        lm.last_observed_pose_id = utils::PoseId{2};
        lm.last_observed_frame = 2;
        lm.observation_count = 2;
        landmarks.push_back(std::move(lm));
    }

    std::vector<odometry::TrajectoryNode> raw_traj;
    auto append_raw_step = [&](uint64_t frame_idx, const geometry::Pose2d& rel_step) {
        const geometry::Pose2d world_pose = raw_traj.empty()
            ? rel_step
            : raw_traj.back().world_from_vehicle.compose(rel_step);
        const Eigen::Matrix3d step_cov =
            Eigen::Vector3d(0.01, 0.01, 4.0e-4).asDiagonal();
        raw_traj.push_back(odometry::TrajectoryNode{
            .pose_id = utils::PoseId{frame_idx},
            .frame_index = utils::FrameIndex{frame_idx},
            .timestamp = utils::duration(static_cast<double>(frame_idx) * 0.04),
            .world_from_vehicle = world_pose,
            .pose_covariance = geometry::WorldPoseCovariance3d{step_cov},
            .relative_motion = raw_traj.empty() ? geometry::Pose2d::identity() : rel_step,
            .relative_covariance = geometry::LocalPoseCovariance3d{step_cov},
            .pose_observable = true,
            .inlier_count = 4
        });
    };

    auto add_obs = [&](size_t lm_idx, uint64_t frame_idx, const geometry::Pose2d& gt_pose) {
        mapping::GlobalLandmark& lm = landmarks[lm_idx];
        camera::LocalConeObservation lobs{
            .detection_id = utils::DetectionId{frame_idx * 10 + lm_idx},
            .position = gt_pose.inverse_transform_point(gt_cones[lm_idx]),
            .covariance = utils::cov2d(obs_cov)
        };
        lm.observation_history.push_back(mapping::LandmarkObservationRecord{
            .pose_id = utils::PoseId{frame_idx},
            .frame_index = frame_idx,
            .track_id = utils::TrackId{static_cast<uint64_t>(lm_idx + 1)},
            .detection_id = lobs.detection_id,
            .local_observation = lobs,
            .world_position = gt_cones[lm_idx],
            .world_observation_covariance = utils::cov2d(obs_cov),
            .vehicle_yaw = gt_pose.yaw
        });
        lm.last_observed_pose_id = utils::PoseId{frame_idx};
        lm.last_observed_frame = frame_idx;
        ++lm.observation_count;
    };

    // Frames 1..3: Pass-1 start observations.
    for (uint64_t f = 1; f <= 3; ++f) {
        const geometry::Pose2d gt_pose{
            .translation = utils::pos2d(static_cast<double>(f - 1), 0.0),
            .yaw = utils::angle(0.0)
        };
        append_raw_step(
            f,
            (f == 1)
                ? gt_pose
                : geometry::Pose2d{.translation = utils::pos2d(1.0, 0.0), .yaw = utils::angle(0.0)}
        );
        for (size_t i = 0; i < 4; ++i) {
            add_obs(i, f, gt_pose);
        }
        (void)backend.update(raw_traj, landmarks);
    }

    // Pre-lap standstill guard: even if start-zone landmarks (created_frame = 1) are re-verified
    // after > 90 frames while still sitting on the start grid (!lap_completed), SlamBackend must NOT
    // prematurely latch post-lap sliding-window anchoring before Lap 1 actually completes.
    {
        estimator::SlamBackendConfig tiny_win_cfg = cfg;
        tiny_win_cfg.windowing.closed_loop_sliding_pose_window = 2;
        estimator::SlamBackend grid_backend(tiny_win_cfg);
        (void)grid_backend.update(raw_traj, landmarks);

        std::vector<odometry::TrajectoryNode> grid_traj = raw_traj;
        grid_traj.push_back(odometry::TrajectoryNode{
            .pose_id = utils::PoseId{95},
            .frame_index = utils::FrameIndex{95},
            .timestamp = utils::duration(95.0 * 0.04),
            .world_from_vehicle = grid_traj.back().world_from_vehicle,
            .pose_covariance = geometry::WorldPoseCovariance3d{0.01 * Eigen::Matrix3d::Identity()},
            .relative_motion = geometry::Pose2d::identity(),
            .relative_covariance = geometry::LocalPoseCovariance3d{0.01 * Eigen::Matrix3d::Identity()},
            .pose_observable = true,
            .inlier_count = 4
        });
        loop_closure::LoopClosureResult grid_lc{};
        grid_lc.status = loop_closure::LoopClosureStatus::Verified;
        grid_lc.closure_triggered_this_frame = true;
        grid_lc.earliest_matched_frame = 1;
        grid_lc.aligned_odometry.frame_index = utils::FrameIndex{95};
        grid_lc.aligned_odometry.current_pose = grid_traj.back().world_from_vehicle;
        grid_lc.diagnostics.lap_completed = false;
        grid_lc.diagnostics.active_inter_pass_matches = 4;
        (void)grid_backend.update(grid_traj, landmarks, grid_lc);

        grid_traj.push_back(odometry::TrajectoryNode{
            .pose_id = utils::PoseId{96},
            .frame_index = utils::FrameIndex{96},
            .timestamp = utils::duration(96.0 * 0.04),
            .world_from_vehicle = grid_traj.back().world_from_vehicle,
            .pose_covariance = geometry::WorldPoseCovariance3d{0.01 * Eigen::Matrix3d::Identity()},
            .relative_motion = geometry::Pose2d::identity(),
            .relative_covariance = geometry::LocalPoseCovariance3d{0.01 * Eigen::Matrix3d::Identity()},
            .pose_observable = true,
            .inlier_count = 4
        });
        const estimator::SlamBackendResult after_grid = grid_backend.update(grid_traj, landmarks);
        EXPECT_TRUE(after_grid.diagnostics.optimized_this_frame);
        EXPECT_TRUE(after_grid.diagnostics.active_pose_variables == grid_traj.size());
    }

    // Frame 100: Complete Lap 1 back at origin (latches full_lap_closure_optimized_).
    append_raw_step(
        100,
        geometry::Pose2d{.translation = utils::pos2d(-2.0, 0.0), .yaw = utils::angle(0.0)}
    );
    const geometry::Pose2d gt_100 = geometry::Pose2d::identity();
    add_obs(0, 100, gt_100);
    add_obs(1, 100, gt_100);
    loop_closure::LoopClosureResult lap1_lc{};
    lap1_lc.status = loop_closure::LoopClosureStatus::Verified;
    lap1_lc.closure_triggered_this_frame = true;
    lap1_lc.earliest_matched_frame = 1;
    lap1_lc.aligned_odometry.frame_index = utils::FrameIndex{100};
    lap1_lc.aligned_odometry.current_pose = gt_100;
    lap1_lc.diagnostics.lap_completed = true;
    lap1_lc.diagnostics.completed_lap_count = 1;
    lap1_lc.diagnostics.active_inter_pass_matches = 2;
    const estimator::SlamBackendResult lap1_res = backend.update(raw_traj, landmarks, lap1_lc);

    // Frame 101 (pose index 4): Verified closed-loop step at x = 1.0 m.
    const geometry::Pose2d gt_101{
        .translation = utils::pos2d(1.0, 0.0),
        .yaw = utils::angle(0.0)
    };
    append_raw_step(
        101,
        geometry::Pose2d{.translation = utils::pos2d(1.0, 0.0), .yaw = utils::angle(0.0)}
    );
    add_obs(0, 101, gt_101);
    add_obs(1, 101, gt_101);
    loop_closure::LoopClosureResult track_lc{};
    track_lc.status = loop_closure::LoopClosureStatus::TrackingClosedLoop;
    track_lc.aligned_odometry.frame_index = utils::FrameIndex{101};
    track_lc.aligned_odometry.current_pose = gt_101;
    track_lc.diagnostics.lap_completed = true;
    track_lc.diagnostics.completed_lap_count = 1;
    track_lc.diagnostics.active_inter_pass_matches = 2;
    (void)backend.update(raw_traj, landmarks, track_lc);

    // Frames 102..111 (pose indices 5..14): 10-frame unlocalized open-loop dropout where raw
    // odometry drifts +2.0 deg/step (+20 deg total, ~1.57 m lateral excursion at frame 111).
    // Include hold-window coasting frames (TrackingClosedLoop with 0/1 active_inter_pass_matches)
    // to verify they never overwrite last_verified_pose_index_ before relocalization.
    estimator::SlamBackendResult pre_reloc_res{};
    for (uint64_t f = 102; f <= 111; ++f) {
        append_raw_step(
            f,
            geometry::Pose2d{
                .translation = utils::pos2d(1.0, 0.0),
                .yaw = utils::degAngle(2.0)
            }
        );
        loop_closure::LoopClosureResult lost_lc{};
        lost_lc.status = (f <= 107)
            ? loop_closure::LoopClosureStatus::TrackingClosedLoop
            : loop_closure::LoopClosureStatus::RejectedInsufficientInliers;
        lost_lc.diagnostics.lap_completed = true;
        lost_lc.diagnostics.completed_lap_count = 1;
        lost_lc.diagnostics.active_inter_pass_matches = (f == 103) ? 1 : 0;
        pre_reloc_res = backend.update(raw_traj, landmarks, lost_lc);
    }
    // Before relocalization, the tail pose has drifted > 1.2 m laterally off y = 0.
    EXPECT_TRUE(std::abs(utils::siValue(pre_reloc_res.current_pose.y())) > 1.20);

    // Frame 112 (pose index 15): Post-lap Verified relocalization back onto true pose (12.0, 0.0, 0.0).
    const geometry::Pose2d gt_112{
        .translation = utils::pos2d(12.0, 0.0),
        .yaw = utils::angle(0.0)
    };
    append_raw_step(
        112,
        geometry::Pose2d{
            .translation = utils::pos2d(1.0, 0.0),
            .yaw = utils::degAngle(2.0)
        }
    );
    add_obs(2, 112, gt_112);
    add_obs(3, 112, gt_112);
    loop_closure::LoopClosureResult reloc_lc{};
    reloc_lc.status = loop_closure::LoopClosureStatus::Verified;
    reloc_lc.closure_triggered_this_frame = true;
    reloc_lc.earliest_matched_frame = 1;
    reloc_lc.aligned_odometry.frame_index = utils::FrameIndex{112};
    reloc_lc.aligned_odometry.current_pose = gt_112;
    reloc_lc.diagnostics.lap_completed = true;
    reloc_lc.diagnostics.completed_lap_count = 1;
    reloc_lc.diagnostics.active_inter_pass_matches = 2;
    const estimator::SlamBackendResult reloc_res = backend.update(raw_traj, landmarks, reloc_lc);

    // 1. Relocalized tail pose aligns to ground truth (12.0, 0.0, 0.0).
    EXPECT_TRUE(utils::siValue(utils::distance(reloc_res.current_pose.translation, gt_112.translation)) < 0.05);
    EXPECT_TRUE(std::abs(utils::degValue(reloc_res.current_pose.yaw)) < 0.5);

    // 2. Intermediate unlocalized dropout poses [5..14] (frames 102..111) are smoothly SE(2)-bridged
    // without leaving a 1.4m spike or a discontinuous step cliff at frame 112.
    for (size_t k = 5; k <= 14; ++k) {
        const double expected_x = static_cast<double>(k - 3);
        const geometry::Pose2d& bridged = reloc_res.optimized_trajectory[k].world_from_vehicle;
        EXPECT_TRUE(std::abs(utils::siValue(bridged.x()) - expected_x) < 0.12);
        EXPECT_TRUE(std::abs(utils::siValue(bridged.y())) < 0.08);
    }
    for (size_t k = 4; k < 15; ++k) {
        const double step_m = utils::siValue(utils::distance(
            reloc_res.optimized_trajectory[k].world_from_vehicle.translation,
            reloc_res.optimized_trajectory[k + 1].world_from_vehicle.translation
        ));
        EXPECT_TRUE(step_m > 0.85 && step_m < 1.15);
    }

    // 3. Earlier converged Lap-1 poses [0..3] remain invariant, and a subsequent non-optimizing step
    // (frame 113) preserves the bridged poses in warm_start_state().
    for (size_t k = 0; k <= 3; ++k) {
        const double hist_shift_m = utils::siValue(utils::distance(
            reloc_res.optimized_trajectory[k].world_from_vehicle.translation,
            lap1_res.optimized_trajectory[k].world_from_vehicle.translation
        ));
        EXPECT_TRUE(hist_shift_m < 1.0e-3);
    }

    append_raw_step(
        113,
        geometry::Pose2d{.translation = utils::pos2d(1.0, 0.0), .yaw = utils::angle(0.0)}
    );
    loop_closure::LoopClosureResult next_lc = track_lc;
    next_lc.aligned_odometry.frame_index = utils::FrameIndex{113};
    next_lc.aligned_odometry.current_pose =
        geometry::Pose2d{.translation = utils::pos2d(13.0, 0.0), .yaw = utils::angle(0.0)};
    const estimator::SlamBackendResult next_res = backend.update(raw_traj, landmarks, next_lc);
    for (size_t k = 5; k <= 14; ++k) {
        const double persist_shift_m = utils::siValue(utils::distance(
            next_res.optimized_trajectory[k].world_from_vehicle.translation,
            reloc_res.optimized_trajectory[k].world_from_vehicle.translation
        ));
        EXPECT_TRUE(persist_shift_m < 1.0e-9);
    }
}

void test_slam_snapshot_retroactive_publication() {
    odometry::TrajectoryNode raw_n0{
        .pose_id = utils::PoseId{1},
        .frame_index = utils::FrameIndex{1},
        .world_from_vehicle = geometry::Pose2d::identity(),
        .smoothed_speed = utils::speed(4.0),
        .pose_observable = true
    };
    odometry::TrajectoryNode raw_n1{
        .pose_id = utils::PoseId{2},
        .frame_index = utils::FrameIndex{2},
        .world_from_vehicle = geometry::Pose2d{
            .translation = utils::pos2d(2.6, -0.5),
            .yaw = utils::angle(-0.12)
        },
        .smoothed_speed = utils::speed(5.5),
        .pose_observable = true
    };
    const std::vector<odometry::TrajectoryNode> raw_traj = {raw_n0, raw_n1};

    odometry::TrajectoryNode opt_n0 = raw_n0;
    odometry::TrajectoryNode opt_n1 = raw_n1;
    opt_n1.world_from_vehicle = geometry::Pose2d{
        .translation = utils::pos2d(2.0, 0.1),
        .yaw = utils::angle(0.05)
    };
    opt_n1.pose_covariance = geometry::WorldPoseCovariance3d{0.02 * Eigen::Matrix3d::Identity()};
    opt_n1.smoothed_speed = utils::speed(4.2);

    mapping::GlobalLandmark raw_lm;
    raw_lm.id = utils::LandmarkId{7};
    raw_lm.status = mapping::LandmarkStatus::Confirmed;
    raw_lm.color = perception::ConeColor::Blue;
    raw_lm.position = utils::pos2d(7.8, 1.9);
    raw_lm.marginal_covariance = utils::cov2d(0.25 * Eigen::Matrix2d::Identity());
    raw_lm.latest_observation_covariance = utils::cov2d(0.60 * Eigen::Matrix2d::Identity());
    raw_lm.last_observed_frame = 2;
    raw_lm.observation_count = 4;

    const std::vector<mapping::GlobalLandmark> map_landmarks = {raw_lm};
    mapping::GlobalMapResult map_res;
    map_res.diagnostics.confirmed_landmarks = 1;

    estimator::SlamBackendResult slam_res;
    slam_res.optimized_trajectory = {opt_n0, opt_n1};
    slam_res.current_pose = opt_n1.world_from_vehicle;
    slam_res.current_pose_covariance = opt_n1.pose_covariance;
    slam_res.optimized_landmarks.push_back(mapping::OptimizedLandmarkEstimate{
        .id = utils::LandmarkId{7},
        .position = utils::pos2d(7.1, 2.3),
        .marginal_covariance = utils::cov2d(0.03 * Eigen::Matrix2d::Identity())
    });
    slam_res.diagnostics = estimator::SlamOptimizationDiagnostics{
        .optimized_this_frame = true,
        .status = slam::OptimizationStatus::ConvergedStepNorm,
        .active_pose_variables = 2,
        .total_trajectory_poses = 2,
        .landmark_variables = 1,
        .cone_factors = 2,
        .relative_pose_factors = 0,
        .iterations = 4,
        .initial_cost = 14.0,
        .final_cost = 0.4
    };

    odometry::OdometryResult odom_res;
    odom_res.frame_index = utils::FrameIndex{2};
    odom_res.current_pose = raw_n1.world_from_vehicle;
    odom_res.smoothed_speed = raw_n1.smoothed_speed;
    odom_res.latest_node = raw_n1;

    tracking::ConeTrack active_track;
    active_track.id = utils::TrackId{3};
    active_track.state = tracking::TrackState::Confirmed;
    active_track.color = perception::ConeColor::Blue;
    active_track.position = utils::pos2d(5.0, 2.0);
    active_track.state_covariance = 0.05 * Eigen::Matrix4d::Identity();

    const ui::SlamFrameData snap = pipeline::build_slam_frame_data(
        2,
        3.5,
        odom_res,
        {active_track},
        map_landmarks,
        map_res,
        {},
        slam_res,
        raw_traj
    );

    EXPECT_TRUE(snap.optimized_trajectory.size() == 2);
    EXPECT_TRUE(snap.raw_odometry_positions.size() == 2);
    EXPECT_NEAR(
        utils::siValue(snap.optimized_trajectory[1].world_from_vehicle.x()),
        2.0,
        1.0e-12
    );
    EXPECT_NEAR(
        utils::siValue(utils::x(snap.raw_odometry_positions[1])),
        2.6,
        1.0e-12
    );
    EXPECT_NEAR(utils::siValue(snap.current_pose.x()), 2.0, 1.0e-12);
    EXPECT_NEAR(snap.current_pose_covariance(0, 0), 0.02, 1.0e-12);
    EXPECT_TRUE(snap.telemetry.smoothed_speed.has_value());
    if (snap.telemetry.smoothed_speed.has_value()) {
        EXPECT_NEAR(utils::siValue(*snap.telemetry.smoothed_speed), 4.2, 1.0e-12);
    }

    EXPECT_TRUE(snap.landmarks.size() == 1);
    EXPECT_NEAR(utils::siValue(utils::x(snap.landmarks[0].position)), 7.1, 1.0e-12);
    EXPECT_NEAR(utils::siValue(utils::y(snap.landmarks[0].position)), 2.3, 1.0e-12);
    EXPECT_NEAR(
        utils::siValue(snap.landmarks[0].marginal_covariance)(0, 0),
        0.03,
        1.0e-12
    );
    EXPECT_NEAR(
        utils::siValue(snap.landmarks[0].latest_observation_covariance)(0, 0),
        0.60,
        1.0e-12
    );
    EXPECT_TRUE(snap.landmarks[0].is_observed_in_frame(snap.frame_index));
    EXPECT_TRUE(!snap.landmarks[0].is_observed_in_frame(snap.frame_index + 1));
    ui::UiLandmark rejected_lm = snap.landmarks[0];
    rejected_lm.status = ui::UiLandmarkStatus::Rejected;
    EXPECT_TRUE(!rejected_lm.is_observed_in_frame(snap.frame_index));
    // Redundant current_world_cones projection is skipped when global landmarks already exist.
    EXPECT_TRUE(snap.current_world_cones.empty());

    // Cold-start fallback (no global landmarks yet): active local track must project from the optimized pose.
    const ui::SlamFrameData cold_snap = pipeline::build_slam_frame_data(
        2,
        3.5,
        odom_res,
        {active_track},
        {},
        map_res,
        {},
        slam_res,
        raw_traj
    );
    const utils::Position2d expected_world_cone =
        opt_n1.world_from_vehicle.transform_point(active_track.position);
    EXPECT_TRUE(cold_snap.current_world_cones.size() == 1);
    EXPECT_NEAR(
        utils::siValue(utils::distance(cold_snap.current_world_cones[0].world_position, expected_world_cone)),
        0.0,
        1.0e-12
    );
}

} // namespace

int main() {
    test_state_blocks_and_manifold_wrapping();
    test_robust_loss_derivatives();
    test_analytical_vs_numerical_jacobians();
    test_gauge_freedom_and_sparse_normal_assembly();
    test_joint_optimization_gauss_newton_and_levenberg_marquardt();
    test_robust_loss_outlier_rejection();
    test_exact_marginal_covariances_vs_dense_inverse();
    test_anti_double_counting_and_bridge_relative_pose_policy();
    test_lm_rejected_step_stall_guard();
    test_variable_dt_constant_velocity_motion_factor();
    test_first_observation_high_variance_gate();
    test_high_drift_landmark_confirmation_and_loop_reassociation();
    test_loop_closure_snaps_late_pose_without_dragging_origin_landmarks();
    test_post_lap_relocalization_bridges_dropout_trajectory_span();
    test_slam_snapshot_retroactive_publication();
    test_video_sequence_factor_graph_slam();

    if (g_failures > 0) {
        std::println(stderr, "{} test check(s) failed.", g_failures);
        return 1;
    }
    std::println("All generic factor-graph SLAM unit, snapshot, and video sequence tests passed.");
    return 0;
}
