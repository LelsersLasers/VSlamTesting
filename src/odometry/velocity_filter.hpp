#pragma once

#include "geometry/se2.hpp"
#include "utils/quantities.hpp"

namespace odometry {

// Parameters for the FPS-invariant Huber alpha-beta longitudinal speed filter and yaw-rate EMA.
struct VelocityFilterConfig {
    double coasting_velocity_damping{0.85};
    utils::Duration yaw_rate_smoothing_tau{utils::duration(0.15)};
    double weak_geometry_smoothing_factor{0.45};

    // Zero-lag Huber-gated alpha-beta kinematic filter parameters for longitudinal speed:
    double speed_filter_alpha{0.28};
    double speed_filter_beta{0.045};
    double accel_damping{0.90};
    utils::Acceleration max_longitudinal_accel{utils::acceleration(12.0)};
    utils::Speed speed_innovation_huber{utils::speed(1.8)};

    utils::Length standstill_deadband{utils::length(1.0e-3)};
    double nominal_frame_rate_hz{30.0};
};

// Instantaneous kinematic quantities derived from a single relative SE(2) step.
struct VelocityMeasurementOutput {
    utils::Speed instantaneous_speed{utils::speed(0.0)};
    utils::AngularSpeed instantaneous_yaw_rate{utils::angularSpeed(0.0)};
};

// Stateful FPS-invariant Huber-gated alpha-beta speed filter and quality-weighted yaw-rate EMA.
class VelocityFilter {
public:
    explicit VelocityFilter(const VelocityFilterConfig& config = {}) noexcept;

    void reset() noexcept;

    // Updates speed, longitudinal acceleration, and yaw-rate estimates from an accepted relative SE(2) step.
    [[nodiscard]] VelocityMeasurementOutput update_measurement(
        const geometry::Pose2d& relative_step,
        const geometry::LocalPoseCovariance3d& step_covariance,
        utils::Duration step_dt,
        bool strong_geometry
    ) noexcept;

    // Applies coasting damping for a degraded frame and returns the predicted circular-arc SE(2) step.
    [[nodiscard]] geometry::Pose2d coast(
        utils::Duration step_dt,
        const geometry::LocalPoseCovariance3d& coast_covariance
    ) noexcept;

    [[nodiscard]] bool is_initialized() const noexcept { return this->initialized_; }
    [[nodiscard]] utils::Speed speed() const noexcept { return this->filtered_speed_; }
    [[nodiscard]] utils::AngularSpeed yaw_rate() const noexcept { return this->filtered_yaw_rate_; }
    [[nodiscard]] utils::Speed speed_sigma() const noexcept { return this->latest_speed_sigma_; }
    [[nodiscard]] utils::AngularSpeed yaw_rate_sigma() const noexcept { return this->latest_yaw_rate_sigma_; }

private:
    VelocityFilterConfig config_{};
    bool initialized_{false};
    utils::Speed filtered_speed_{utils::speed(0.0)};
    utils::Acceleration filtered_longitudinal_accel_{utils::acceleration(0.0)};
    utils::AngularSpeed filtered_yaw_rate_{utils::angularSpeed(0.0)};
    utils::Speed latest_speed_sigma_{utils::speed(0.0)};
    utils::AngularSpeed latest_yaw_rate_sigma_{utils::angularSpeed(0.0)};
};

} // namespace odometry
