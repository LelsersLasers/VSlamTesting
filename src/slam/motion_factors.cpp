#include "slam/motion_factors.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

#include "slam/factors.hpp"

namespace slam {

PlanarArcMotionFactor::PlanarArcMotionFactor(
    utils::VariableId from_pose_id,
    utils::VariableId to_pose_id,
    utils::Length lateral_sigma,
    std::shared_ptr<const RobustLoss> loss
) noexcept
    : SizedFactor({from_pose_id, to_pose_id}, std::move(loss)),
      inv_sigma_(1.0 / std::max(1.0e-5, utils::siValue(lateral_sigma))) {}

void PlanarArcMotionFactor::evaluate(
    const State& state,
    Eigen::VectorXd& residual,
    JacobianBlocks* jacobians
) const {
    const auto& ids = this->var_ids();
    const geometry::Pose2d& pose_from = state.pose(ids[0]);
    const geometry::Pose2d& pose_to = state.pose(ids[1]);

    const RelativeSe2Kinematics kin =
        evaluate_relative_se2_kinematics(pose_from, pose_to, jacobians != nullptr);

    Eigen::Vector3d local_grad = Eigen::Vector3d::Zero();
    const double arc_defect = geometry::planar_arc_lateral_defect(
        kin.local_delta.x(),
        kin.local_delta.y(),
        kin.local_delta.z(),
        jacobians != nullptr ? &local_grad : nullptr
    );

    residual.resize(1);
    residual(0) = this->inv_sigma_ * arc_defect;

    if (jacobians != nullptr) {
        const Eigen::RowVector3d weighted_grad =
            this->inv_sigma_ * local_grad.transpose();

        jacobians->resize(2);
        (*jacobians)[0].variable_id = ids[0];
        (*jacobians)[0].matrix = weighted_grad * kin.j_from;
        (*jacobians)[1].variable_id = ids[1];
        (*jacobians)[1].matrix = weighted_grad * kin.j_to;
    }
}

ConstantVelocityMotionFactor::ConstantVelocityMotionFactor(
    utils::VariableId prev_pose_id,
    utils::VariableId curr_pose_id,
    utils::VariableId next_pose_id,
    utils::Duration dt_prev,
    utils::Duration dt_curr,
    utils::Length longitudinal_step_sigma,
    utils::Angle yaw_step_sigma,
    std::shared_ptr<const RobustLoss> loss
) noexcept
    : SizedFactor({prev_pose_id, curr_pose_id, next_pose_id}, std::move(loss)),
      inv_lon_sigma_(1.0 / std::max(1.0e-5, utils::siValue(longitudinal_step_sigma))),
      inv_yaw_sigma_(1.0 / std::max(1.0e-5, utils::siValue(yaw_step_sigma))) {
    const double safe_dt_prev = std::max(1.0e-6, utils::siValue(dt_prev));
    const double safe_dt_curr = std::max(1.0e-6, utils::siValue(dt_curr));
    const double mean_dt = 0.5 * (safe_dt_prev + safe_dt_curr);
    this->weight_prev_ = mean_dt / safe_dt_prev;
    this->weight_curr_ = mean_dt / safe_dt_curr;
}

ConstantVelocityMotionFactor::ConstantVelocityMotionFactor(
    utils::VariableId prev_pose_id,
    utils::VariableId curr_pose_id,
    utils::VariableId next_pose_id,
    utils::Length longitudinal_step_sigma,
    utils::Angle yaw_step_sigma,
    std::shared_ptr<const RobustLoss> loss
) noexcept
    : ConstantVelocityMotionFactor(
          prev_pose_id,
          curr_pose_id,
          next_pose_id,
          utils::duration(1.0),
          utils::duration(1.0),
          longitudinal_step_sigma,
          yaw_step_sigma,
          std::move(loss)
      ) {}

void ConstantVelocityMotionFactor::evaluate(
    const State& state,
    Eigen::VectorXd& residual,
    JacobianBlocks* jacobians
) const {
    const auto& ids = this->var_ids();
    const geometry::Pose2d& p_i = state.pose(ids[0]);
    const geometry::Pose2d& p_j = state.pose(ids[1]);
    const geometry::Pose2d& p_k = state.pose(ids[2]);

    const double psi_i = utils::siValue(p_i.yaw);
    const double c_i = std::cos(psi_i);
    const double s_i = std::sin(psi_i);

    const double psi_j = utils::siValue(p_j.yaw);
    const double c_j = std::cos(psi_j);
    const double s_j = std::sin(psi_j);

    const Eigen::Vector2d d_ij =
        utils::siValue(p_j.translation) - utils::siValue(p_i.translation);
    const double dx_ij =  c_i * d_ij.x() + s_i * d_ij.y();
    const double dy_ij = -s_i * d_ij.x() + c_i * d_ij.y();

    const Eigen::Vector2d d_jk =
        utils::siValue(p_k.translation) - utils::siValue(p_j.translation);
    const double dx_jk =  c_j * d_jk.x() + s_j * d_jk.y();
    const double dy_jk = -s_j * d_jk.x() + c_j * d_jk.y();

    const double dpsi_ij = utils::siValue(geometry::wrap_angle(p_j.yaw - p_i.yaw));
    const double dpsi_jk = utils::siValue(geometry::wrap_angle(p_k.yaw - p_j.yaw));

    residual.resize(2);
    residual(0) = this->inv_lon_sigma_ *
        (this->weight_curr_ * dx_jk - this->weight_prev_ * dx_ij);
    residual(1) = this->inv_yaw_sigma_ *
        (this->weight_curr_ * dpsi_jk - this->weight_prev_ * dpsi_ij);

    if (jacobians != nullptr) {
        const double w_ij = this->weight_prev_;
        const double w_jk = this->weight_curr_;

        Eigen::Matrix<double, 2, 3> j_i;
        j_i <<  this->inv_lon_sigma_ * w_ij * c_i,
                this->inv_lon_sigma_ * w_ij * s_i,
               -this->inv_lon_sigma_ * w_ij * dy_ij,
                0.0, 0.0, this->inv_yaw_sigma_ * w_ij;

        Eigen::Matrix<double, 2, 3> j_j;
        j_j << -this->inv_lon_sigma_ * (w_jk * c_j + w_ij * c_i),
               -this->inv_lon_sigma_ * (w_jk * s_j + w_ij * s_i),
                this->inv_lon_sigma_ * w_jk * dy_jk,
                0.0, 0.0, -this->inv_yaw_sigma_ * (w_jk + w_ij);

        Eigen::Matrix<double, 2, 3> j_k;
        j_k << this->inv_lon_sigma_ * w_jk * c_j,
               this->inv_lon_sigma_ * w_jk * s_j,
               0.0,
               0.0, 0.0, this->inv_yaw_sigma_ * w_jk;

        jacobians->resize(3);
        (*jacobians)[0].variable_id = ids[0];
        (*jacobians)[0].matrix = j_i;
        (*jacobians)[1].variable_id = ids[1];
        (*jacobians)[1].matrix = j_j;
        (*jacobians)[2].variable_id = ids[2];
        (*jacobians)[2].matrix = j_k;
    }
}

} // namespace slam
