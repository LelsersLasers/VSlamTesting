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

template <int32_t Dim>
[[nodiscard]] Eigen::Matrix<double, Dim, Dim> compute_sqrt_info_from_info(
    const Eigen::Matrix<double, Dim, Dim>& information,
    double min_info
) noexcept {
    using Mat = Eigen::Matrix<double, Dim, Dim>;
    using Vec = Eigen::Matrix<double, Dim, 1>;

    const double floor_info = std::max(1.0e-15, min_info);
    const Mat sym = 0.5 * (information + information.transpose());
    const Eigen::SelfAdjointEigenSolver<Mat> solver(sym);
    if (solver.info() != Eigen::Success) {
        return std::sqrt(floor_info) * Mat::Identity();
    }

    Vec sqrt_evals;
    for (int32_t i = 0; i < Dim; ++i) {
        const double clamped_info = std::max(floor_info, solver.eigenvalues()(i));
        sqrt_evals(i) = std::sqrt(clamped_info);
    }

    const Mat& evecs = solver.eigenvectors();
    return (evecs * sqrt_evals.asDiagonal() * evecs.transpose()).eval();
}

} // namespace

Eigen::Matrix2d sqrt_information_from_covariance_2d(
    const Eigen::Matrix2d& covariance,
    double min_variance
) noexcept {
    return compute_sqrt_info_from_cov<2>(covariance, min_variance);
}

Eigen::Matrix2d sqrt_information_from_information_2d(
    const Eigen::Matrix2d& information,
    double min_info
) noexcept {
    return compute_sqrt_info_from_info<2>(information, min_info);
}

Eigen::Matrix3d sqrt_information_from_covariance_3d(
    const Eigen::Matrix3d& covariance,
    double min_variance
) noexcept {
    return compute_sqrt_info_from_cov<3>(covariance, min_variance);
}

Eigen::Matrix3d sqrt_information_from_information_3d(
    const Eigen::Matrix3d& information,
    double min_info
) noexcept {
    return compute_sqrt_info_from_info<3>(information, min_info);
}

PosePriorFactor::PosePriorFactor(
    SqrtInfoTag,
    utils::VariableId pose_id,
    const geometry::Pose2d& prior_pose,
    const Eigen::Matrix3d& sqrt_info,
    std::shared_ptr<const RobustLoss> loss
) noexcept
    : vars_{pose_id},
      prior_pose_(prior_pose),
      sqrt_info_(sqrt_info),
      loss_(std::move(loss)) {}

PosePriorFactor::PosePriorFactor(
    utils::VariableId pose_id,
    const geometry::Pose2d& prior_pose,
    const Eigen::Matrix3d& covariance,
    std::shared_ptr<const RobustLoss> loss
) noexcept
    : PosePriorFactor(
          SqrtInfoTag{},
          pose_id,
          prior_pose,
          sqrt_information_from_covariance_3d(covariance),
          std::move(loss)
      ) {}

PosePriorFactor PosePriorFactor::from_information(
    utils::VariableId pose_id,
    const geometry::Pose2d& prior_pose,
    const Eigen::Matrix3d& information,
    std::shared_ptr<const RobustLoss> loss
) noexcept {
    return PosePriorFactor(
        SqrtInfoTag{},
        pose_id,
        prior_pose,
        sqrt_information_from_information_3d(information),
        std::move(loss)
    );
}

void PosePriorFactor::evaluate(
    const State& state,
    Eigen::VectorXd& residual,
    JacobianBlocks& jacobians
) const {
    const geometry::Pose2d& pose = state.pose(this->vars_[0]);
    const Eigen::Vector2d dt_m =
        utils::siValue(pose.translation) - utils::siValue(this->prior_pose_.translation);
    const double dpsi_rad =
        utils::siValue(geometry::wrap_angle(pose.yaw - this->prior_pose_.yaw));

    const Eigen::Vector3d raw_res(dt_m.x(), dt_m.y(), dpsi_rad);
    residual = this->sqrt_info_ * raw_res;

    jacobians.resize(1);
    jacobians[0] = JacobianBlock{
        .variable_id = this->vars_[0],
        .matrix = this->sqrt_info_
    };
}

ConeObservationFactor::ConeObservationFactor(
    SqrtInfoTag,
    utils::VariableId pose_id,
    utils::VariableId landmark_id,
    const utils::Position2d& measured_local_position,
    const Eigen::Matrix2d& sqrt_info,
    std::shared_ptr<const RobustLoss> loss
) noexcept
    : vars_{pose_id, landmark_id},
      measured_local_pos_(measured_local_position),
      sqrt_info_(sqrt_info),
      loss_(std::move(loss)) {}

ConeObservationFactor::ConeObservationFactor(
    utils::VariableId pose_id,
    utils::VariableId landmark_id,
    const utils::Position2d& measured_local_position,
    const Eigen::Matrix2d& covariance,
    std::shared_ptr<const RobustLoss> loss
) noexcept
    : ConeObservationFactor(
          SqrtInfoTag{},
          pose_id,
          landmark_id,
          measured_local_position,
          sqrt_information_from_covariance_2d(covariance),
          std::move(loss)
      ) {}

ConeObservationFactor ConeObservationFactor::from_information(
    utils::VariableId pose_id,
    utils::VariableId landmark_id,
    const utils::Position2d& measured_local_position,
    const Eigen::Matrix2d& information,
    std::shared_ptr<const RobustLoss> loss
) noexcept {
    return ConeObservationFactor(
        SqrtInfoTag{},
        pose_id,
        landmark_id,
        measured_local_position,
        sqrt_information_from_information_2d(information),
        std::move(loss)
    );
}

void ConeObservationFactor::evaluate(
    const State& state,
    Eigen::VectorXd& residual,
    JacobianBlocks& jacobians
) const {
    const geometry::Pose2d& pose = state.pose(this->vars_[0]);
    const utils::Position2d& landmark = state.landmark(this->vars_[1]);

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

    // Analytical Jacobian w.r.t. pose $(\delta x_w, \delta y_w, \delta\psi)$:
    // $\frac{\partial (R^\top (\mathbf{l} - \mathbf{t}))}{\partial \psi} = (p_{v,y},\; -p_{v,x})^\top$.
    Eigen::Matrix<double, 2, 3> j_raw_pose;
    j_raw_pose << -c, -s,  pred_local.y(),
                   s, -c, -pred_local.x();

    residual = this->sqrt_info_ * raw_res;

    jacobians.resize(2);
    jacobians[0] = JacobianBlock{
        .variable_id = this->vars_[0],
        .matrix = this->sqrt_info_ * j_raw_pose
    };
    jacobians[1] = JacobianBlock{
        .variable_id = this->vars_[1],
        .matrix = this->sqrt_info_ * r_transpose
    };
}

RelativePoseFactor::RelativePoseFactor(
    SqrtInfoTag,
    utils::VariableId from_pose_id,
    utils::VariableId to_pose_id,
    const geometry::Pose2d& measured_relative_pose,
    const Eigen::Matrix3d& sqrt_info,
    std::shared_ptr<const RobustLoss> loss
) noexcept
    : vars_{from_pose_id, to_pose_id},
      measured_rel_pose_(measured_relative_pose),
      sqrt_info_(sqrt_info),
      loss_(std::move(loss)) {}

RelativePoseFactor::RelativePoseFactor(
    utils::VariableId from_pose_id,
    utils::VariableId to_pose_id,
    const geometry::Pose2d& measured_relative_pose,
    const Eigen::Matrix3d& covariance,
    std::shared_ptr<const RobustLoss> loss
) noexcept
    : RelativePoseFactor(
          SqrtInfoTag{},
          from_pose_id,
          to_pose_id,
          measured_relative_pose,
          sqrt_information_from_covariance_3d(covariance),
          std::move(loss)
      ) {}

RelativePoseFactor RelativePoseFactor::from_information(
    utils::VariableId from_pose_id,
    utils::VariableId to_pose_id,
    const geometry::Pose2d& measured_relative_pose,
    const Eigen::Matrix3d& information,
    std::shared_ptr<const RobustLoss> loss
) noexcept {
    return RelativePoseFactor(
        SqrtInfoTag{},
        from_pose_id,
        to_pose_id,
        measured_relative_pose,
        sqrt_information_from_information_3d(information),
        std::move(loss)
    );
}

void RelativePoseFactor::evaluate(
    const State& state,
    Eigen::VectorXd& residual,
    JacobianBlocks& jacobians
) const {
    const geometry::Pose2d& pose_from = state.pose(this->vars_[0]);
    const geometry::Pose2d& pose_to = state.pose(this->vars_[1]);

    const double psi_from = utils::siValue(pose_from.yaw);
    const double c = std::cos(psi_from);
    const double s = std::sin(psi_from);

    const Eigen::Vector2d diff_w =
        utils::siValue(pose_to.translation) - utils::siValue(pose_from.translation);
    const Eigen::Vector2d pred_rel_t(
         c * diff_w.x() + s * diff_w.y(),
        -s * diff_w.x() + c * diff_w.y()
    );

    const Eigen::Vector2d dt_err =
        pred_rel_t - utils::siValue(this->measured_rel_pose_.translation);
    const double dpsi_err = utils::siValue(
        geometry::wrap_angle((pose_to.yaw - pose_from.yaw) - this->measured_rel_pose_.yaw)
    );

    const Eigen::Vector3d raw_res(dt_err.x(), dt_err.y(), dpsi_err);

    Eigen::Matrix3d j_raw_from;
    j_raw_from << -c,  -s,  pred_rel_t.y(),
                   s,  -c, -pred_rel_t.x(),
                  0.0, 0.0, -1.0;

    Eigen::Matrix3d j_raw_to;
    j_raw_to <<   c,   s,  0.0,
                 -s,   c,  0.0,
                0.0, 0.0,  1.0;

    residual = this->sqrt_info_ * raw_res;

    jacobians.resize(2);
    jacobians[0] = JacobianBlock{
        .variable_id = this->vars_[0],
        .matrix = this->sqrt_info_ * j_raw_from
    };
    jacobians[1] = JacobianBlock{
        .variable_id = this->vars_[1],
        .matrix = this->sqrt_info_ * j_raw_to
    };
}

} // namespace slam
