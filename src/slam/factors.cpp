#include "slam/factors.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

#include <Eigen/Eigenvalues>

namespace slam {

namespace {

template <int32_t Dim>
[[nodiscard]] Eigen::Matrix<double, Dim, Dim> compute_sqrt_info_from_cov(
    const Eigen::Matrix<double, Dim, Dim>& covariance,
    double min_variance
) noexcept {
    using Mat = Eigen::Matrix<double, Dim, Dim>;
    using Vec = Eigen::Matrix<double, Dim, 1>;

    const double floor_var = std::max(1.0e-15, min_variance);
    const Mat sym = 0.5 * (covariance + covariance.transpose());
    const Eigen::SelfAdjointEigenSolver<Mat> solver(sym);
    if (solver.info() != Eigen::Success) {
        return (1.0 / std::sqrt(floor_var)) * Mat::Identity();
    }

    Vec inv_sqrt_evals;
    for (int32_t i = 0; i < Dim; ++i) {
        const double clamped_var = std::max(floor_var, solver.eigenvalues()(i));
        inv_sqrt_evals(i) = 1.0 / std::sqrt(clamped_var);
    }

    const Mat& evecs = solver.eigenvectors();
    return (evecs * inv_sqrt_evals.asDiagonal() * evecs.transpose()).eval();
}

} // namespace

Eigen::Matrix2d sqrt_information_from_covariance_2d(
    const Eigen::Matrix2d& covariance,
    double min_variance
) noexcept {
    return compute_sqrt_info_from_cov<2>(covariance, min_variance);
}

Eigen::Matrix3d sqrt_information_from_covariance_3d(
    const Eigen::Matrix3d& covariance,
    double min_variance
) noexcept {
    return compute_sqrt_info_from_cov<3>(covariance, min_variance);
}

RelativeSe2Kinematics evaluate_relative_se2_kinematics(
    const geometry::Pose2d& pose_from,
    const geometry::Pose2d& pose_to,
    bool compute_jacobians
) noexcept {
    const double psi_from = utils::siValue(pose_from.yaw);
    const double c = std::cos(psi_from);
    const double s = std::sin(psi_from);

    const Eigen::Vector2d diff_w =
        utils::siValue(pose_to.translation) - utils::siValue(pose_from.translation);
    const double dx =  c * diff_w.x() + s * diff_w.y();
    const double dy = -s * diff_w.x() + c * diff_w.y();
    const double dpsi = utils::siValue(geometry::wrap_angle(pose_to.yaw - pose_from.yaw));

    RelativeSe2Kinematics out;
    out.local_delta = Eigen::Vector3d(dx, dy, dpsi);
    if (compute_jacobians) {
        out.j_from << -c,  -s,  dy,
                       s,  -c, -dx,
                      0.0, 0.0, -1.0;
        out.j_to <<   c,   s,  0.0,
                     -s,   c,  0.0,
                    0.0, 0.0,  1.0;
    }
    return out;
}

PosePriorFactor::PosePriorFactor(
    utils::VariableId pose_id,
    const geometry::Pose2d& prior_pose,
    const Eigen::Matrix3d& covariance,
    std::shared_ptr<const RobustLoss> loss
) noexcept
    : SizedFactor({pose_id}, std::move(loss)),
      prior_pose_(prior_pose),
      sqrt_info_(sqrt_information_from_covariance_3d(covariance)) {}

void PosePriorFactor::evaluate(
    const State& state,
    Eigen::VectorXd& residual,
    JacobianBlocks* jacobians
) const {
    const auto& ids = this->var_ids();
    const geometry::Pose2d& pose = state.pose(ids[0]);
    const Eigen::Vector2d dt_m =
        utils::siValue(pose.translation) - utils::siValue(this->prior_pose_.translation);
    const double dpsi_rad =
        utils::siValue(geometry::wrap_angle(pose.yaw - this->prior_pose_.yaw));

    const Eigen::Vector3d raw_res(dt_m.x(), dt_m.y(), dpsi_rad);
    residual = this->sqrt_info_ * raw_res;

    if (jacobians != nullptr) {
        jacobians->resize(1);
        (*jacobians)[0].variable_id = ids[0];
        (*jacobians)[0].matrix = this->sqrt_info_;
    }
}

LandmarkPriorFactor::LandmarkPriorFactor(
    utils::VariableId landmark_id,
    const utils::Position2d& prior_position,
    const Eigen::Matrix2d& covariance,
    std::shared_ptr<const RobustLoss> loss
) noexcept
    : SizedFactor({landmark_id}, std::move(loss)),
      prior_pos_(prior_position),
      sqrt_info_(sqrt_information_from_covariance_2d(covariance)) {}

void LandmarkPriorFactor::evaluate(
    const State& state,
    Eigen::VectorXd& residual,
    JacobianBlocks* jacobians
) const {
    const auto& ids = this->var_ids();
    const utils::Position2d& pos = state.landmark(ids[0]);
    const Eigen::Vector2d dp_m =
        utils::siValue(pos) - utils::siValue(this->prior_pos_);

    residual = this->sqrt_info_ * dp_m;

    if (jacobians != nullptr) {
        jacobians->resize(1);
        (*jacobians)[0].variable_id = ids[0];
        (*jacobians)[0].matrix = this->sqrt_info_;
    }
}

Pose2dPoint2dFactor::Pose2dPoint2dFactor(
    utils::VariableId pose_id,
    utils::VariableId landmark_id,
    const utils::Position2d& measured_local_position,
    const Eigen::Matrix2d& covariance,
    std::shared_ptr<const RobustLoss> loss
) noexcept
    : SizedFactor({pose_id, landmark_id}, std::move(loss)),
      measured_local_pos_(measured_local_position),
      sqrt_info_(sqrt_information_from_covariance_2d(covariance)) {}

void Pose2dPoint2dFactor::evaluate(
    const State& state,
    Eigen::VectorXd& residual,
    JacobianBlocks* jacobians
) const {
    const auto& ids = this->var_ids();
    const geometry::Pose2d& pose = state.pose(ids[0]);
    const utils::Position2d& landmark = state.landmark(ids[1]);

    const double psi = utils::siValue(pose.yaw);
    const double c = std::cos(psi);
    const double s = std::sin(psi);

    Eigen::Matrix2d r_transpose;
    r_transpose <<  c, s,
                   -s, c;

    const Eigen::Vector2d diff_w =
        utils::siValue(landmark) - utils::siValue(pose.translation);
    const Eigen::Vector2d pred_local = r_transpose * diff_w;
    const Eigen::Vector2d raw_res =
        pred_local - utils::siValue(this->measured_local_pos_);

    residual = this->sqrt_info_ * raw_res;

    if (jacobians != nullptr) {
        Eigen::Matrix<double, 2, 3> j_raw_pose;
        j_raw_pose << -c, -s,  pred_local.y(),
                       s, -c, -pred_local.x();

        jacobians->resize(2);
        (*jacobians)[0].variable_id = ids[0];
        (*jacobians)[0].matrix = this->sqrt_info_ * j_raw_pose;
        (*jacobians)[1].variable_id = ids[1];
        (*jacobians)[1].matrix = this->sqrt_info_ * r_transpose;
    }
}

RelativePoseFactor::RelativePoseFactor(
    utils::VariableId from_pose_id,
    utils::VariableId to_pose_id,
    const geometry::Pose2d& measured_relative_pose,
    const Eigen::Matrix3d& covariance,
    std::shared_ptr<const RobustLoss> loss
) noexcept
    : SizedFactor({from_pose_id, to_pose_id}, std::move(loss)),
      measured_rel_pose_(measured_relative_pose),
      sqrt_info_(sqrt_information_from_covariance_3d(covariance)) {}

void RelativePoseFactor::evaluate(
    const State& state,
    Eigen::VectorXd& residual,
    JacobianBlocks* jacobians
) const {
    const auto& ids = this->var_ids();
    const geometry::Pose2d& pose_from = state.pose(ids[0]);
    const geometry::Pose2d& pose_to = state.pose(ids[1]);

    const RelativeSe2Kinematics kin =
        evaluate_relative_se2_kinematics(pose_from, pose_to, jacobians != nullptr);

    const Eigen::Vector2d dt_err =
        kin.local_delta.head<2>() - utils::siValue(this->measured_rel_pose_.translation);
    const double dpsi_err = utils::siValue(
        geometry::wrap_angle(utils::angle(kin.local_delta.z()) - this->measured_rel_pose_.yaw)
    );

    const Eigen::Vector3d raw_res(dt_err.x(), dt_err.y(), dpsi_err);
    residual = this->sqrt_info_ * raw_res;

    if (jacobians != nullptr) {
        jacobians->resize(2);
        (*jacobians)[0].variable_id = ids[0];
        (*jacobians)[0].matrix = this->sqrt_info_ * kin.j_from;
        (*jacobians)[1].variable_id = ids[1];
        (*jacobians)[1].matrix = this->sqrt_info_ * kin.j_to;
    }
}

} // namespace slam
