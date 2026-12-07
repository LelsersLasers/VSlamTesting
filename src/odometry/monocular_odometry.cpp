#include "odometry/monocular_odometry.hpp"

#include <algorithm>
#include <cmath>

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

// Builds a diagonal $3 \times 3$ relative pose covariance matrix for a coasting frame,
// capping the per-frame multiplier at `max_degraded_frames + 1` so prolonged `Lost` covariance grows linearly.
[[nodiscard]] Eigen::Matrix3d build_coasting_covariance(
    uint32_t consecutive_failures,
    const OdometryConfig& config
) noexcept {
    const uint32_t capped_failures = std::min(
        std::max(1u, consecutive_failures),
        config.max_degraded_frames + 1u
    );
    const double scale = static_cast<double>(capped_failures);
    const double sigma_xy_m =
        scale * utils::siValue(config.coasting_trans_sigma_per_frame);
    const double sigma_psi_rad =
        scale * utils::siValue(config.coasting_yaw_sigma_per_frame);

    Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
    cov(0, 0) = sigma_xy_m * sigma_xy_m;
    cov(1, 1) = sigma_xy_m * sigma_xy_m;
    cov(2, 2) = sigma_psi_rad * sigma_psi_rad;
    return cov;
}

// Determines ScaleObservability from camera calibration validity and current EstimatorState.
[[nodiscard]] ScaleObservability classify_scale_observability(
    const mapping::CameraCalibration& calibration,
    EstimatorState state
) noexcept {
    if (!calibration.has_observable_metric_scale() ||
        state == EstimatorState::Initializing ||
        state == EstimatorState::Lost) {
        return ScaleObservability::Unavailable;
    }
    return calibration.metric_scale_verified
        ? ScaleObservability::Calibrated
        : ScaleObservability::Approximate;
}

} // namespace

const char* estimator_state_to_label(EstimatorState state) noexcept {
    switch (state) {
        case EstimatorState::Initializing:
            return "INITIALIZING";
        case EstimatorState::Tracking:
            return "TRACKING";
        case EstimatorState::Degraded:
            return "DEGRADED";
        case EstimatorState::Lost:
            return "LOST";
    }
    return "INITIALIZING";
}

const char* scale_observability_to_label(ScaleObservability scale_obs) noexcept {
    switch (scale_obs) {
        case ScaleObservability::Calibrated:
            return "CALIBRATED";
        case ScaleObservability::Approximate:
            return "APPROX";
        case ScaleObservability::Unavailable:
            return "UNAVAILABLE";
    }
    return "UNAVAILABLE";
}

MonocularOdometry::MonocularOdometry(
    const mapping::CameraCalibration& calibration,
    const OdometryConfig& config
)
    : calibration(calibration),
      config(config) {}

void MonocularOdometry::reset() noexcept {
    this->trajectory_nodes.clear();
    this->frame_counter = 0;
    this->elapsed_time = utils::duration(0.0);
    this->current_state = EstimatorState::Initializing;
    this->has_received_valid_update = false;
    this->velocity_filter_initialized = false;
    this->consecutive_failures = 0;
    this->last_valid_frame = 0;
    this->last_valid_timestamp = utils::duration(0.0);
    this->filtered_speed = utils::speed(0.0);
    this->filtered_longitudinal_accel = utils::acceleration(0.0);
    this->filtered_yaw_rate = utils::angularSpeed(0.0);
    this->latest_speed_sigma = utils::speed(0.0);
    this->latest_yaw_rate_sigma = utils::angularSpeed(0.0);
    this->accumulated_distance = utils::length(0.0);
    this->min_trajectory_pos = utils::pos2d(0.0, 0.0);
    this->max_trajectory_pos = utils::pos2d(0.0, 0.0);
}

OdometryResult MonocularOdometry::update(
    const std::vector<tracking::ConeTrack>& tracks,
    utils::Duration dt
) {
    ++this->frame_counter;
    const uint64_t current_frame = this->frame_counter;
    const double clamped_dt_s = std::clamp(
        utils::siValue(dt),
        utils::siValue(this->config.min_step_dt),
        utils::siValue(this->config.max_step_dt)
    );
    const utils::Duration step_dt = utils::duration(clamped_dt_s);

    if (current_frame > 1) {
        this->elapsed_time += step_dt;
    }

    // 1. If metric ground projection is unobservable due to invalid camera height/focal length,
    // report LOST / UNAVAILABLE immediately rather than inventing estimates.
    if (!this->calibration.has_observable_metric_scale()) {
        this->current_state = EstimatorState::Lost;
        return OdometryResult{
            .frame_index = current_frame,
            .timestamp = this->elapsed_time,
            .estimator_state = EstimatorState::Lost,
            .scale_observability = ScaleObservability::Unavailable,
            .pose_observable = false,
            .frames_since_valid_pose = current_frame - this->last_valid_frame,
            .data_age = this->elapsed_time - this->last_valid_timestamp,
            .current_pose = geometry::Pose2d::identity(),
            .current_pose_covariance = Eigen::Matrix3d::Zero(),
            .latest_registration = {},
            .smoothed_speed = std::nullopt,
            .smoothed_yaw_rate = std::nullopt,
            .speed_sigma = utils::speed(0.0),
            .yaw_rate_sigma = utils::angularSpeed(0.0),
            .total_distance = this->accumulated_distance,
            .latest_node = std::nullopt,
            .trajectory_min = this->min_trajectory_pos,
            .trajectory_max = this->max_trajectory_pos
        };
    }

    // 2. Anchor the initial trajectory node at the world origin $T_{w \leftarrow v_0} = (0, 0, 0)$ on Frame 1.
    if (this->trajectory_nodes.empty()) {
        this->current_state = EstimatorState::Initializing;
        this->last_valid_frame = current_frame;
        this->last_valid_timestamp = this->elapsed_time;

        TrajectoryNode anchor_node{
            .pose_id = utils::PoseId{this->next_pose_id++},
            .frame_index = current_frame,
            .timestamp = this->elapsed_time,
            .world_from_vehicle = geometry::Pose2d::identity(),
            .pose_covariance = Eigen::Matrix3d::Zero(),
            .relative_motion = geometry::Pose2d::identity(),
            .relative_covariance = Eigen::Matrix3d::Zero(),
            .instantaneous_speed = utils::speed(0.0),
            .smoothed_speed = utils::speed(0.0),
            .instantaneous_yaw_rate = utils::angularSpeed(0.0),
            .smoothed_yaw_rate = utils::angularSpeed(0.0),
            .pose_observable = false,
            .estimator_state = EstimatorState::Initializing,
            .scale_observability = ScaleObservability::Unavailable,
            .inlier_count = 0
        };
        this->trajectory_nodes.push_back(anchor_node);
        this->min_trajectory_pos = anchor_node.world_from_vehicle.translation;
        this->max_trajectory_pos = anchor_node.world_from_vehicle.translation;

        return OdometryResult{
            .frame_index = current_frame,
            .timestamp = this->elapsed_time,
            .estimator_state = EstimatorState::Initializing,
            .scale_observability = ScaleObservability::Unavailable,
            .pose_observable = false,
            .frames_since_valid_pose = 0,
            .data_age = utils::duration(0.0),
            .current_pose = anchor_node.world_from_vehicle,
            .current_pose_covariance = anchor_node.pose_covariance,
            .latest_registration = {},
            .smoothed_speed = std::nullopt,
            .smoothed_yaw_rate = std::nullopt,
            .speed_sigma = utils::speed(0.0),
            .yaw_rate_sigma = utils::angularSpeed(0.0),
            .total_distance = this->accumulated_distance,
            .latest_node = anchor_node,
            .trajectory_min = this->min_trajectory_pos,
            .trajectory_max = this->max_trajectory_pos
        };
    }

    // 3. Extract consecutive-frame cone correspondences and solve relative SE(2) registration.
    const ExtractedCorrespondences extracted =
        extract_correspondences(tracks, this->config.registration);
    const RegistrationResult reg_res = estimate_relative_pose(
        extracted.correspondences,
        step_dt,
        this->config.registration,
        extracted.near_horizon_rejected_count
    );

    const TrajectoryNode& prev_node = this->trajectory_nodes.back();
    geometry::Pose2d next_world_pose = prev_node.world_from_vehicle;
    Eigen::Matrix3d next_world_cov = prev_node.pose_covariance;
    geometry::Pose2d step_motion = geometry::Pose2d::identity();
    Eigen::Matrix3d step_cov = Eigen::Matrix3d::Zero();
    utils::Speed inst_speed = utils::speed(0.0);
    utils::AngularSpeed inst_yaw_rate = utils::angularSpeed(0.0);
    bool pose_observable = false;

    if (reg_res.is_accepted()) {
        // Accepted registration: update world pose, covariance, and smoothed velocities.
        this->consecutive_failures = 0;
        this->last_valid_frame = current_frame;
        this->last_valid_timestamp = this->elapsed_time;
        pose_observable = true;

        this->has_received_valid_update = true;
        if (reg_res.status == RegistrationStatus::Success) {
            this->current_state = EstimatorState::Tracking;
        } else {
            this->current_state = EstimatorState::Degraded;
        }

        step_motion = reg_res.relative_pose;
        step_cov = reg_res.covariance;
        next_world_pose = prev_node.world_from_vehicle.compose(step_motion);
        next_world_cov = geometry::propagate_pose_covariance(
            prev_node.world_from_vehicle,
            prev_node.pose_covariance,
            step_motion,
            step_cov
        );

        this->accumulated_distance += utils::norm(step_motion.translation);

        inst_speed = compute_signed_planar_speed(
            step_motion,
            step_dt,
            this->config.standstill_deadband
        );
        inst_yaw_rate = step_motion.yaw / step_dt;

        const double sigma_x_m = std::sqrt(std::max(0.0, step_cov(0, 0)));
        const double sigma_psi_rad = std::sqrt(std::max(0.0, step_cov(2, 2)));
        const utils::Speed step_speed_sigma = utils::length(sigma_x_m) / step_dt;
        const utils::AngularSpeed step_yaw_rate_sigma =
            utils::angle(sigma_psi_rad) / step_dt;

        // Apply zero-lag Huber-gated alpha-beta kinematic filter for longitudinal speed
        // and quality-weighted EMA filter for yaw rate:
        // $$ \hat{v}_{k\mid k-1} = \hat{v}_{k-1} + \gamma_a \hat{a}_{k-1}\Delta t, \quad r_v = v_k - \hat{v}_{k\mid k-1} $$
        // $$ \hat{v}_k = \hat{v}_{k\mid k-1} + (q w_H \alpha)\,r_v, \quad \hat{a}_k = \gamma_a \hat{a}_{k-1} + \frac{q w_H^2 \beta}{\Delta t}\,r_v $$
        const double quality_weight = (reg_res.status == RegistrationStatus::Success)
            ? 1.0
            : this->config.weak_geometry_smoothing_factor;
        const double alpha_w = std::clamp(
            quality_weight *
                (clamped_dt_s / (utils::siValue(this->config.yaw_rate_smoothing_tau) + clamped_dt_s)),
            1.0e-3,
            1.0
        );

        if (!this->velocity_filter_initialized) {
            this->filtered_speed = inst_speed;
            this->filtered_longitudinal_accel = utils::acceleration(0.0);
            this->filtered_yaw_rate = inst_yaw_rate;
            this->latest_speed_sigma = step_speed_sigma;
            this->latest_yaw_rate_sigma = step_yaw_rate_sigma;
            this->velocity_filter_initialized = true;
        } else {
            // Scale alpha-beta gains and acceleration damping to be invariant to video frame rate
            // relative to nominal frame rate ($\Delta t_{\text{ref}} = 1/f_{\text{nom}}$), with $\beta \propto \Delta t^2$.
            const double nominal_dt_s = 1.0 / std::max(1.0, this->config.nominal_frame_rate_hz);
            const double dt_ratio = clamped_dt_s / nominal_dt_s;
            const double gamma_a = std::pow(
                std::clamp(this->config.accel_damping, 1.0e-3, 1.0),
                dt_ratio
            );
            const double base_alpha = std::clamp(
                1.0 - std::pow(1.0 - std::clamp(this->config.speed_filter_alpha, 1.0e-3, 0.999), dt_ratio),
                1.0e-3,
                0.999
            );
            const double base_beta = std::clamp(
                this->config.speed_filter_beta * dt_ratio * dt_ratio,
                0.0,
                0.999
            );

            const double prev_v_mps = utils::siValue(this->filtered_speed);
            const double prev_a_mps2 = utils::siValue(this->filtered_longitudinal_accel);
            const double a_pred_mps2 = gamma_a * prev_a_mps2;
            const double v_pred_mps = prev_v_mps + a_pred_mps2 * clamped_dt_s;
            const double v_inst_mps = utils::siValue(inst_speed);
            const double innovation_mps = v_inst_mps - v_pred_mps;

            const double huber_thresh_mps =
                std::max(1.0e-3, utils::siValue(this->config.speed_innovation_huber));
            const double abs_innov = std::abs(innovation_mps);
            const double huber_w = (abs_innov <= huber_thresh_mps)
                ? 1.0
                : (huber_thresh_mps / abs_innov);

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
                std::max(0.1, utils::siValue(this->config.max_longitudinal_accel));

            const double updated_v_mps = v_pred_mps + eff_alpha * innovation_mps;
            const double updated_a_mps2 = std::clamp(
                a_pred_mps2 + (eff_beta / clamped_dt_s) * innovation_mps,
                -max_a_mps2,
                max_a_mps2
            );

            this->filtered_speed = utils::speed(updated_v_mps);
            this->filtered_longitudinal_accel = utils::acceleration(updated_a_mps2);
            this->filtered_yaw_rate =
                (1.0 - alpha_w) * this->filtered_yaw_rate + alpha_w * inst_yaw_rate;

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
            this->latest_speed_sigma =
                std::sqrt(ab_num / ab_den) * outlier_inflation * step_speed_sigma;
            this->latest_yaw_rate_sigma =
                std::sqrt(alpha_w / (2.0 - alpha_w)) * step_yaw_rate_sigma;
        }
    } else if (!this->has_received_valid_update) {
        // Still waiting for the first valid registration since initialization/reset.
        this->current_state = EstimatorState::Initializing;
    } else {
        // Registration failed after previously tracking.
        ++this->consecutive_failures;
        if (this->consecutive_failures <= this->config.max_degraded_frames) {
            this->current_state = EstimatorState::Degraded;
            this->filtered_speed =
                this->config.coasting_velocity_damping * this->filtered_speed;
            this->filtered_longitudinal_accel =
                this->config.coasting_velocity_damping * this->filtered_longitudinal_accel;
            this->filtered_yaw_rate =
                this->config.coasting_velocity_damping * this->filtered_yaw_rate;

            const utils::Length dx_coast = this->filtered_speed * step_dt;
            const utils::Angle dpsi_coast =
                geometry::wrap_angle(this->filtered_yaw_rate * step_dt);
            const utils::Length dy_coast =
                0.5 * utils::siValue(dpsi_coast) * dx_coast;
            step_motion = geometry::Pose2d{
                .translation = utils::vector2(dx_coast, dy_coast),
                .yaw = dpsi_coast
            };
            step_cov = build_coasting_covariance(this->consecutive_failures, this->config);
            next_world_pose = prev_node.world_from_vehicle.compose(step_motion);
            next_world_cov = geometry::propagate_pose_covariance(
                prev_node.world_from_vehicle,
                prev_node.pose_covariance,
                step_motion,
                step_cov
            );
            this->accumulated_distance += utils::norm(step_motion.translation);

            inst_speed = this->filtered_speed;
            inst_yaw_rate = this->filtered_yaw_rate;
            this->latest_speed_sigma =
                utils::length(std::sqrt(step_cov(0, 0))) / step_dt;
            this->latest_yaw_rate_sigma =
                utils::angle(std::sqrt(step_cov(2, 2))) / step_dt;
        } else {
            // Prolonged tracking loss: freeze pose, reset velocity filter, and mark motion unobservable.
            this->current_state = EstimatorState::Lost;
            this->velocity_filter_initialized = false;
            this->filtered_speed = utils::speed(0.0);
            this->filtered_longitudinal_accel = utils::acceleration(0.0);
            this->filtered_yaw_rate = utils::angularSpeed(0.0);
            this->latest_speed_sigma = utils::speed(0.0);
            this->latest_yaw_rate_sigma = utils::angularSpeed(0.0);
            step_cov = build_coasting_covariance(this->consecutive_failures, this->config);
            next_world_cov = prev_node.pose_covariance +
                geometry::rotate_pose_covariance_to_world(prev_node.world_from_vehicle, step_cov);
        }
    }

    const ScaleObservability scale_obs =
        classify_scale_observability(this->calibration, this->current_state);

    TrajectoryNode node{
        .pose_id = utils::PoseId{this->next_pose_id++},
        .frame_index = current_frame,
        .timestamp = this->elapsed_time,
        .world_from_vehicle = next_world_pose,
        .pose_covariance = next_world_cov,
        .relative_motion = step_motion,
        .relative_covariance = step_cov,
        .instantaneous_speed = inst_speed,
        .smoothed_speed = this->filtered_speed,
        .instantaneous_yaw_rate = inst_yaw_rate,
        .smoothed_yaw_rate = this->filtered_yaw_rate,
        .pose_observable = pose_observable,
        .estimator_state = this->current_state,
        .scale_observability = scale_obs,
        .inlier_count = reg_res.inlier_count
    };
    this->trajectory_nodes.push_back(node);
    this->min_trajectory_pos = utils::vector2(
        std::min(utils::x(this->min_trajectory_pos), next_world_pose.x()),
        std::min(utils::y(this->min_trajectory_pos), next_world_pose.y())
    );
    this->max_trajectory_pos = utils::vector2(
        std::max(utils::x(this->max_trajectory_pos), next_world_pose.x()),
        std::max(utils::y(this->max_trajectory_pos), next_world_pose.y())
    );

    const bool velocity_available =
        (this->current_state == EstimatorState::Tracking ||
         this->current_state == EstimatorState::Degraded) &&
        this->velocity_filter_initialized;

    return OdometryResult{
        .frame_index = current_frame,
        .timestamp = this->elapsed_time,
        .estimator_state = this->current_state,
        .scale_observability = scale_obs,
        .pose_observable = pose_observable,
        .frames_since_valid_pose = current_frame - this->last_valid_frame,
        .data_age = this->elapsed_time - this->last_valid_timestamp,
        .current_pose = next_world_pose,
        .current_pose_covariance = next_world_cov,
        .latest_registration = reg_res,
        .smoothed_speed = velocity_available
            ? std::optional<utils::Speed>(this->filtered_speed)
            : std::nullopt,
        .smoothed_yaw_rate = velocity_available
            ? std::optional<utils::AngularSpeed>(this->filtered_yaw_rate)
            : std::nullopt,
        .speed_sigma = this->latest_speed_sigma,
        .yaw_rate_sigma = this->latest_yaw_rate_sigma,
        .total_distance = this->accumulated_distance,
        .latest_node = node,
        .trajectory_min = this->min_trajectory_pos,
        .trajectory_max = this->max_trajectory_pos
    };
}

} // namespace odometry
