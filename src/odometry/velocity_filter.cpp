#include "odometry/velocity_filter.hpp"

#include <algorithm>
#include <cmath>

#include "utils/robust_math.hpp"

namespace odometry {

namespace {

// Computes signed forward planar speed from a relative translation $(\Delta x, \Delta y)$ over $\Delta t$,
// avoiding discontinuous sign chattering at standstill ($|\Delta x| < 1\text{ mm}$).
[[nodiscard]] utils::Speed compute_signed_planar_speed(
    const geometry::Pose2d& relative_pose,
    utils::Duration dt,
    utils::Length standstill_deadband
) noexcept {
    const double dx_m = utils::siValue(relative_pose.x());
    if (std::abs(dx_m) < utils::siValue(standstill_deadband)) {
        return utils::length(dx_m) / dt;
    }
    const double sign = (dx_m >= 0.0) ? 1.0 : -1.0;
    return sign * (utils::norm(relative_pose.translation) / dt);
}

} // namespace

VelocityFilter::VelocityFilter(const VelocityFilterConfig& config) noexcept
    : config_(config) {}

void VelocityFilter::reset() noexcept {
    this->initialized_ = false;
    this->filtered_speed_ = utils::speed(0.0);
    this->filtered_longitudinal_accel_ = utils::acceleration(0.0);
    this->filtered_yaw_rate_ = utils::angularSpeed(0.0);
    this->latest_speed_sigma_ = utils::speed(0.0);
    this->latest_yaw_rate_sigma_ = utils::angularSpeed(0.0);
}

VelocityMeasurementOutput VelocityFilter::update_measurement(
    const geometry::Pose2d& relative_step,
    const geometry::LocalPoseCovariance3d& step_covariance,
    utils::Duration step_dt,
    bool strong_geometry
) noexcept {
    const double clamped_dt_s = utils::siValue(step_dt);
    const utils::Speed inst_speed = compute_signed_planar_speed(
        relative_step,
        step_dt,
        this->config_.standstill_deadband
    );
    const utils::AngularSpeed inst_yaw_rate = relative_step.yaw / step_dt;

    const double sigma_x_m = std::sqrt(std::max(0.0, step_covariance(0, 0)));
    const double sigma_psi_rad = std::sqrt(std::max(0.0, step_covariance(2, 2)));
    const utils::Speed step_speed_sigma = utils::length(sigma_x_m) / step_dt;
    const utils::AngularSpeed step_yaw_rate_sigma = utils::angle(sigma_psi_rad) / step_dt;

    const double quality_weight = strong_geometry
        ? 1.0
        : this->config_.weak_geometry_smoothing_factor;
    const double alpha_w = std::clamp(
        quality_weight *
            (clamped_dt_s / (utils::siValue(this->config_.yaw_rate_smoothing_tau) + clamped_dt_s)),
        1.0e-3,
        1.0
    );

    if (!this->initialized_) {
        this->filtered_speed_ = inst_speed;
        this->filtered_longitudinal_accel_ = utils::acceleration(0.0);
        this->filtered_yaw_rate_ = inst_yaw_rate;
        this->latest_speed_sigma_ = step_speed_sigma;
        this->latest_yaw_rate_sigma_ = step_yaw_rate_sigma;
        this->initialized_ = true;
        return VelocityMeasurementOutput{
            .instantaneous_speed = inst_speed,
            .instantaneous_yaw_rate = inst_yaw_rate
        };
    }

    // Scale alpha-beta gains and acceleration damping to be invariant to video frame rate
    // relative to nominal frame rate ($\Delta t_{\text{ref}} = 1/f_{\text{nom}}$), with $\beta \propto \Delta t^2$.
    const double nominal_dt_s = 1.0 / std::max(1.0, this->config_.nominal_frame_rate_hz);
    const double dt_ratio = clamped_dt_s / nominal_dt_s;
    const double gamma_a = std::pow(
        std::clamp(this->config_.accel_damping, 1.0e-3, 1.0),
        dt_ratio
    );
    const double base_alpha = std::clamp(
        1.0 - std::pow(1.0 - std::clamp(this->config_.speed_filter_alpha, 1.0e-3, 0.999), dt_ratio),
        1.0e-3,
        0.999
    );
    const double base_beta = std::clamp(
        this->config_.speed_filter_beta * dt_ratio * dt_ratio,
        0.0,
        0.999
    );

    const double prev_v_mps = utils::siValue(this->filtered_speed_);
    const double prev_a_mps2 = utils::siValue(this->filtered_longitudinal_accel_);
    const double a_pred_mps2 = gamma_a * prev_a_mps2;
    const double v_pred_mps = prev_v_mps + a_pred_mps2 * clamped_dt_s;
    const double v_inst_mps = utils::siValue(inst_speed);
    const double innovation_mps = v_inst_mps - v_pred_mps;

    const double huber_thresh_mps =
        std::max(1.0e-3, utils::siValue(this->config_.speed_innovation_huber));
    const double huber_w = utils::huber_weight(innovation_mps, huber_thresh_mps);

    const double eff_alpha = std::clamp(
        quality_weight * huber_w * base_alpha,
        1.0e-3,
        0.999
    );
    const double eff_beta = std::clamp(
        quality_weight * huber_w * huber_w * base_beta,
        0.0,
        0.999
    );
    const double max_a_mps2 =
        std::max(0.1, utils::siValue(this->config_.max_longitudinal_accel));

    const double updated_v_mps = v_pred_mps + eff_alpha * innovation_mps;
    const double updated_a_mps2 = std::clamp(
        a_pred_mps2 + (eff_beta / clamped_dt_s) * innovation_mps,
        -max_a_mps2,
        max_a_mps2
    );

    this->filtered_speed_ = utils::speed(updated_v_mps);
    this->filtered_longitudinal_accel_ = utils::acceleration(updated_a_mps2);
    this->filtered_yaw_rate_ =
        (1.0 - alpha_w) * this->filtered_yaw_rate_ + alpha_w * inst_yaw_rate;

    // Exact 2nd-order alpha-beta steady-state noise gain, inflated when Huber/quality downweights the measurement:
    // $$ g_{\alpha\beta} = \sqrt{\frac{2\alpha^2 + \beta(2 - 3\alpha)}{\alpha(4 - 2\alpha - \beta)}} $$
    const double ab_num = std::max(
        1.0e-6,
        2.0 * base_alpha * base_alpha + base_beta * (2.0 - 3.0 * base_alpha)
    );
    const double ab_den = std::max(
        1.0e-6,
        base_alpha * (4.0 - 2.0 * base_alpha - base_beta)
    );
    const double outlier_inflation =
        1.0 / std::sqrt(std::max(1.0e-3, quality_weight * huber_w));
    this->latest_speed_sigma_ =
        std::sqrt(ab_num / ab_den) * outlier_inflation * step_speed_sigma;
    this->latest_yaw_rate_sigma_ =
        std::sqrt(alpha_w / (2.0 - alpha_w)) * step_yaw_rate_sigma;

    return VelocityMeasurementOutput{
        .instantaneous_speed = inst_speed,
        .instantaneous_yaw_rate = inst_yaw_rate
    };
}

geometry::Pose2d VelocityFilter::coast(
    utils::Duration step_dt,
    const geometry::LocalPoseCovariance3d& coast_covariance
) noexcept {
    this->filtered_speed_ =
        this->config_.coasting_velocity_damping * this->filtered_speed_;
    this->filtered_longitudinal_accel_ =
        this->config_.coasting_velocity_damping * this->filtered_longitudinal_accel_;
    this->filtered_yaw_rate_ =
        this->config_.coasting_velocity_damping * this->filtered_yaw_rate_;

    const utils::Length dx_coast = this->filtered_speed_ * step_dt;
    const utils::Angle dpsi_coast =
        geometry::wrap_angle(this->filtered_yaw_rate_ * step_dt);
    const geometry::Pose2d coast_step =
        geometry::make_circular_arc_step(dx_coast, dpsi_coast);

    this->latest_speed_sigma_ =
        utils::length(std::sqrt(std::max(0.0, coast_covariance(0, 0)))) / step_dt;
    this->latest_yaw_rate_sigma_ =
        utils::angle(std::sqrt(std::max(0.0, coast_covariance(2, 2)))) / step_dt;
    return coast_step;
}

} // namespace odometry
