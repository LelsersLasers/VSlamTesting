#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numbers>
#include <optional>
#include <print>
#include <random>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/LU>

#include "geometry/frames.hpp"
#include "slam/factor.hpp"
#include "slam/factor_graph.hpp"
#include "slam/factors.hpp"
#include "slam/jacobian_checker.hpp"
#include "slam/marginal_covariance.hpp"
#include "slam/optimizer.hpp"
#include "slam/robust_loss.hpp"
#include "slam/state.hpp"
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
    trial.block(p1).apply_increment(pose_step);

    Eigen::Vector2d lm_step(-0.25, 0.75);
    trial.block(l1).apply_increment(lm_step);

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
        const double c_num_d2 =
            (cauchy.evaluate(s + eps).first_deriv - cauchy.evaluate(s - eps).first_deriv) / (2.0 * eps);
        const slam::RobustLossEval c_eval = cauchy.evaluate(s);
        EXPECT_TRUE(std::abs(c_eval.first_deriv - c_num_d1) < 1.0e-7);
        EXPECT_TRUE(std::abs(c_eval.second_deriv - c_num_d2) < 1.0e-7);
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

    const slam::PosePriorFactor prior_from_info =
        slam::PosePriorFactor::from_information(
            p_wrap,
            prior_factor.prior_pose(),
            cov3.inverse()
        );
    Eigen::VectorXd res_cov;
    Eigen::VectorXd res_info;
    slam::JacobianBlocks jac_cov;
    slam::JacobianBlocks jac_info;
    prior_factor.evaluate(state, res_cov, jac_cov);
    prior_from_info.evaluate(state, res_info, jac_info);
    EXPECT_TRUE((res_cov - res_info).norm() < 1.0e-11);
    EXPECT_TRUE((jac_cov[0].matrix - jac_info[0].matrix).norm() < 1.0e-11);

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
    const slam::LinearizedSystem sys = slam::assemble_linear_system(graph, state);
    Eigen::MatrixXd dense_h = Eigen::MatrixXd(sys.hessian);
    dense_h.diagonal().array() += reg;
    const Eigen::MatrixXd dense_cov = dense_h.inverse();

    for (const slam::VariableLayoutEntry& entry : sys.layout.entries) {
        const Eigen::MatrixXd* sparse_blk = marginals->find_block(entry.variable_id);
        EXPECT_TRUE(sparse_blk != nullptr);
        const auto dim = static_cast<Eigen::Index>(entry.tangent_dim);
        const Eigen::MatrixXd expected_blk =
            dense_cov.block(entry.col_offset, entry.col_offset, dim, dim);
        const double err = (*sparse_blk - expected_blk).cwiseAbs().maxCoeff();
        EXPECT_TRUE(err < 1.0e-11);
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

} // namespace

int main() {
    test_state_blocks_and_manifold_wrapping();
    test_robust_loss_derivatives();
    test_analytical_vs_numerical_jacobians();
    test_gauge_freedom_and_sparse_normal_assembly();
    test_joint_optimization_gauss_newton_and_levenberg_marquardt();
    test_robust_loss_outlier_rejection();
    test_exact_marginal_covariances_vs_dense_inverse();

    if (g_failures > 0) {
        std::println(stderr, "{} test check(s) failed.", g_failures);
        return 1;
    }
    std::println("All generic factor-graph core, solver, robust loss, and marginal covariance tests passed.");
    return 0;
}
