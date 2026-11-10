#include <cmath>
#include <cstdint>
#include <memory>
#include <numbers>
#include <print>

#include <Eigen/Core>
#include <Eigen/LU>

#include "geometry/frames.hpp"
#include "slam/factor.hpp"
#include "slam/factors.hpp"
#include "slam/jacobian_checker.hpp"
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
    Eigen::Vector3d pose_step(0.5, -0.3, 0.15); // Crosses $+\pi$ boundary: $3.10 + 0.15 = 3.25 \to -3.033$.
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

    // Full non-diagonal SPD 3x3 and 2x2 covariances.
    Eigen::Matrix3d cov3;
    cov3 <<  0.09,  0.02, -0.005,
             0.02,  0.05,  0.003,
            -0.005, 0.003, 0.012;

    Eigen::Matrix2d cov2;
    cov2 << 0.42, -0.11,
           -0.11,  0.08;

    // 1. PosePriorFactor (including wrap-around yaw residual near $\pm\pi$).
    const slam::PosePriorFactor prior_factor(
        p_wrap,
        geometry::Pose2d{
            .translation = utils::pos2d(-3.0, 5.0),
            .yaw = utils::angle(-3.10)
        },
        cov3
    );
    const slam::JacobianCheckResult prior_chk =
        slam::check_factor_jacobians(prior_factor, state, 1.0e-6, 1.0e-7);
    EXPECT_TRUE(prior_chk.passed);

    // Check covariance vs. information construction equivalence.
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

    // 2. ConeObservationFactor across multiple poses.
    for (utils::VariableId pid : {p0, p1, p_wrap}) {
        const slam::ConeObservationFactor cone_factor(
            pid,
            l0,
            utils::pos2d(9.2, -2.1),
            cov2,
            std::make_shared<slam::HuberLoss>(2.0)
        );
        const slam::JacobianCheckResult cone_chk =
            slam::check_factor_jacobians(cone_factor, state, 1.0e-6, 1.0e-7);
        EXPECT_TRUE(cone_chk.passed);

        // Verify $\|\mathbf{e}\|_2^2 = \mathbf{r}_{\text{raw}}^\top \Sigma^{-1} \mathbf{r}_{\text{raw}}$.
        Eigen::VectorXd whitened_res;
        slam::JacobianBlocks cone_jacs;
        cone_factor.evaluate(state, whitened_res, cone_jacs);
        const Eigen::Vector2d pred_local =
            utils::siValue(state.pose(pid).inverse_transform_point(state.landmark(l0)));
        const Eigen::Vector2d raw_res = pred_local - Eigen::Vector2d(9.2, -2.1);
        const double expected_maha_sq = raw_res.transpose() * cov2.inverse() * raw_res;
        EXPECT_TRUE(std::abs(whitened_res.squaredNorm() - expected_maha_sq) < 1.0e-10);
    }

    // 3. RelativePoseFactor across general and $\pm\pi$-wrapping pose pairs.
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

} // namespace

int main() {
    test_state_blocks_and_manifold_wrapping();
    test_robust_loss_derivatives();
    test_analytical_vs_numerical_jacobians();

    if (g_failures > 0) {
        std::println(stderr, "{} test check(s) failed.", g_failures);
        return 1;
    }
    std::println("Factor-graph state, robust loss, and Jacobian checks passed.");
    return 0;
}
