#include "odometry/monocular_odometry.hpp"

#include <algorithm>
#include <cmath>

namespace odometry {

namespace {

// Builds a diagonal $3 \times 3$ local relative pose covariance matrix for a coasting frame,
// capping the per-frame multiplier at `max_degraded_frames + 1` so prolonged `Lost` covariance grows linearly.
[[nodiscard]] geometry::LocalPoseCovariance3d build_coasting_covariance(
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
    return geometry::LocalPoseCovariance3d{cov};
}

// Determines ScaleObservability from camera calibration validity and current EstimatorState.
[[nodiscard]] ScaleObservability classify_scale_observability(
    const camera::CameraCalibration& calibration,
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

[[nodiscard]] uint64_t frame_delta(
    utils::FrameIndex current_frame,
    utils::FrameIndex earlier_frame
) noexcept {
    return (current_frame.value >= earlier_frame.value)
        ? (current_frame.value - earlier_frame.value)
        : 0;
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
    const camera::CameraCalibration& calibration,
    const OdometryConfig& config
)
    : calibration(calibration),
      config(config),
      velocity_filter(config.velocity) {}

void MonocularOdometry::reset() noexcept {
    this->trajectory_nodes.clear();
    this->has_started_ = false;
    this->elapsed_time = utils::duration(0.0);
    this->current_state = EstimatorState::Initializing;
    this->has_received_valid_update = false;
    this->consecutive_failures = 0;
    this->last_valid_frame = utils::FrameIndex{};
    this->velocity_filter.reset();
}

void MonocularOdometry::mark_latest_node_unlocalized() noexcept {
    this->current_state = EstimatorState::Lost;
    if (this->trajectory_nodes.empty()) {
        return;
    }
    TrajectoryNode& node = this->trajectory_nodes.back();
    node.estimator_state = EstimatorState::Lost;
    node.pose_observable = false;
    node.odometry_chain_broken = true;
}

void MonocularOdometry::apply_relocalized_pose(
    const geometry::Pose2d& world_pose,
    const geometry::WorldPoseCovariance3d& world_cov
) noexcept {
    this->current_state = EstimatorState::Tracking;
    this->consecutive_failures = 0;
    this->has_received_valid_update = true;
    if (this->trajectory_nodes.empty()) {
        return;
    }
    TrajectoryNode& node = this->trajectory_nodes.back();
    node.world_from_vehicle = world_pose;
    node.pose_covariance = world_cov;
    node.estimator_state = EstimatorState::Tracking;
    node.pose_observable = true;
    node.odometry_chain_broken = true;
    this->last_valid_frame = node.frame_index;
}

OdometryResult MonocularOdometry::handle_unobservable_scale(
    utils::FrameIndex frame_index
) noexcept {
    this->current_state = EstimatorState::Lost;
    return OdometryResult{
        .frame_index = frame_index,
        .timestamp = this->elapsed_time,
        .estimator_state = EstimatorState::Lost,
        .scale_observability = ScaleObservability::Unavailable,
        .pose_observable = false,
        .frames_since_valid_pose = frame_delta(frame_index, this->last_valid_frame),
        .current_pose = geometry::Pose2d::identity(),
        .current_pose_covariance = geometry::WorldPoseCovariance3d::zero(),
        .latest_registration = {},
        .smoothed_speed = std::nullopt,
        .smoothed_yaw_rate = std::nullopt,
        .speed_sigma = utils::speed(0.0),
        .yaw_rate_sigma = utils::angularSpeed(0.0),
        .latest_node = std::nullopt
    };
}

OdometryResult MonocularOdometry::handle_initial_frame(
    utils::FrameIndex frame_index
) {
    this->current_state = EstimatorState::Initializing;
    this->last_valid_frame = frame_index;

    TrajectoryNode anchor_node{
        .pose_id = utils::PoseId{this->next_pose_id++},
        .frame_index = frame_index,
        .timestamp = this->elapsed_time,
        .world_from_vehicle = geometry::Pose2d::identity(),
        .pose_covariance = geometry::WorldPoseCovariance3d::zero(),
        .relative_motion = geometry::Pose2d::identity(),
        .relative_covariance = geometry::LocalPoseCovariance3d::zero(),
        .instantaneous_speed = utils::speed(0.0),
        .smoothed_speed = utils::speed(0.0),
        .instantaneous_yaw_rate = utils::angularSpeed(0.0),
        .smoothed_yaw_rate = utils::angularSpeed(0.0),
        .pose_observable = false,
        .estimator_state = EstimatorState::Initializing,
        .odometry_chain_broken = false,
        .inlier_count = 0
    };
    this->trajectory_nodes.push_back(anchor_node);

    return OdometryResult{
        .frame_index = frame_index,
        .timestamp = this->elapsed_time,
        .estimator_state = EstimatorState::Initializing,
        .scale_observability = ScaleObservability::Unavailable,
        .pose_observable = false,
        .frames_since_valid_pose = 0,
        .current_pose = anchor_node.world_from_vehicle,
        .current_pose_covariance = anchor_node.pose_covariance,
        .latest_registration = {},
        .smoothed_speed = std::nullopt,
        .smoothed_yaw_rate = std::nullopt,
        .speed_sigma = utils::speed(0.0),
        .yaw_rate_sigma = utils::angularSpeed(0.0),
        .latest_node = anchor_node
    };
}

MonocularOdometry::StepTransition MonocularOdometry::step_accepted_registration(
    const TrajectoryNode& prev_node,
    const RegistrationResult& reg_res,
    utils::FrameIndex frame_index,
    utils::Duration step_dt
) noexcept {
    this->consecutive_failures = 0;
    this->last_valid_frame = frame_index;
    this->has_received_valid_update = true;
    const bool strong_geometry = (reg_res.status == RegistrationStatus::Success);
    this->current_state = strong_geometry
        ? EstimatorState::Tracking
        : EstimatorState::Degraded;

    const geometry::Pose2d& step_motion = reg_res.relative_pose;
    const geometry::LocalPoseCovariance3d& step_cov = reg_res.covariance;
    const geometry::Pose2d next_world_pose =
        prev_node.world_from_vehicle.compose(step_motion);
    const geometry::WorldPoseCovariance3d next_world_cov =
        geometry::propagate_pose_covariance(
            prev_node.world_from_vehicle,
            prev_node.pose_covariance,
            step_motion,
            step_cov
        );

    const VelocityMeasurementOutput vel_out = this->velocity_filter.update_measurement(
        step_motion,
        step_cov,
        step_dt,
        strong_geometry
    );

    return StepTransition{
        .world_pose = next_world_pose,
        .world_cov = next_world_cov,
        .step_motion = step_motion,
        .step_cov = step_cov,
        .inst_speed = vel_out.instantaneous_speed,
        .inst_yaw_rate = vel_out.instantaneous_yaw_rate,
        .pose_observable = true
    };
}

MonocularOdometry::StepTransition MonocularOdometry::step_coasting_or_lost(
    const TrajectoryNode& prev_node,
    utils::Duration step_dt
) noexcept {
    StepTransition out{
        .world_pose = prev_node.world_from_vehicle,
        .world_cov = prev_node.pose_covariance
    };

    if (!this->has_received_valid_update) {
        this->current_state = EstimatorState::Initializing;
        return out;
    }

    ++this->consecutive_failures;
    out.step_cov = build_coasting_covariance(this->consecutive_failures, this->config);

    if (this->consecutive_failures <= this->config.max_degraded_frames) {
        this->current_state = EstimatorState::Degraded;
        out.step_motion = this->velocity_filter.coast(step_dt, out.step_cov);
        out.world_pose = prev_node.world_from_vehicle.compose(out.step_motion);
        out.world_cov = geometry::propagate_pose_covariance(
            prev_node.world_from_vehicle,
            prev_node.pose_covariance,
            out.step_motion,
            out.step_cov
        );
        out.inst_speed = this->velocity_filter.speed();
        out.inst_yaw_rate = this->velocity_filter.yaw_rate();
    } else {
        // Prolonged tracking loss: freeze pose, reset velocity filter, and mark motion unobservable.
        this->current_state = EstimatorState::Lost;
        this->velocity_filter.reset();
        out.world_cov = prev_node.pose_covariance +
            geometry::rotate_pose_covariance_to_world(prev_node.world_from_vehicle, out.step_cov);
    }

    return out;
}

OdometryResult MonocularOdometry::make_result(
    utils::FrameIndex frame_index,
    const RegistrationResult& reg_res,
    const TrajectoryNode& node
) const noexcept {
    const ScaleObservability scale_obs =
        classify_scale_observability(this->calibration, this->current_state);
    const bool velocity_available =
        (this->current_state == EstimatorState::Tracking ||
         this->current_state == EstimatorState::Degraded) &&
        this->velocity_filter.is_initialized();

    return OdometryResult{
        .frame_index = frame_index,
        .timestamp = this->elapsed_time,
        .estimator_state = this->current_state,
        .scale_observability = scale_obs,
        .pose_observable = node.pose_observable,
        .frames_since_valid_pose = frame_delta(frame_index, this->last_valid_frame),
        .current_pose = node.world_from_vehicle,
        .current_pose_covariance = node.pose_covariance,
        .latest_registration = reg_res,
        .smoothed_speed = velocity_available
            ? std::optional<utils::Speed>(this->velocity_filter.speed())
            : std::nullopt,
        .smoothed_yaw_rate = velocity_available
            ? std::optional<utils::AngularSpeed>(this->velocity_filter.yaw_rate())
            : std::nullopt,
        .speed_sigma = this->velocity_filter.speed_sigma(),
        .yaw_rate_sigma = this->velocity_filter.yaw_rate_sigma(),
        .latest_node = node
    };
}

OdometryResult MonocularOdometry::update(
    const std::vector<tracking::ConeTrack>& tracks,
    utils::FrameIndex frame_index,
    utils::Duration dt
) {
    const double clamped_dt_s = std::clamp(
        utils::siValue(dt),
        utils::siValue(this->config.min_step_dt),
        utils::siValue(this->config.max_step_dt)
    );
    const utils::Duration step_dt = utils::duration(clamped_dt_s);

    if (this->has_started_) {
        this->elapsed_time += step_dt;
    }
    this->has_started_ = true;

    if (!this->calibration.has_observable_metric_scale()) {
        return this->handle_unobservable_scale(frame_index);
    }
    if (this->trajectory_nodes.empty()) {
        return this->handle_initial_frame(frame_index);
    }

    const ExtractedCorrespondences extracted =
        extract_correspondences(tracks, this->config.registration);
    const RegistrationResult reg_res = estimate_relative_pose(
        extracted.correspondences,
        step_dt,
        this->config.registration,
        extracted.near_horizon_rejected_count
    );

    const TrajectoryNode& prev_node = this->trajectory_nodes.back();
    const StepTransition step = reg_res.is_accepted()
        ? this->step_accepted_registration(prev_node, reg_res, frame_index, step_dt)
        : this->step_coasting_or_lost(prev_node, step_dt);

    TrajectoryNode node{
        .pose_id = utils::PoseId{this->next_pose_id++},
        .frame_index = frame_index,
        .timestamp = this->elapsed_time,
        .world_from_vehicle = step.world_pose,
        .pose_covariance = step.world_cov,
        .relative_motion = step.step_motion,
        .relative_covariance = step.step_cov,
        .instantaneous_speed = step.inst_speed,
        .smoothed_speed = this->velocity_filter.speed(),
        .instantaneous_yaw_rate = step.inst_yaw_rate,
        .smoothed_yaw_rate = this->velocity_filter.yaw_rate(),
        .pose_observable = step.pose_observable,
        .estimator_state = this->current_state,
        .odometry_chain_broken = (this->current_state == EstimatorState::Lost),
        .inlier_count = reg_res.inlier_count
    };
    this->trajectory_nodes.push_back(node);

    return this->make_result(frame_index, reg_res, node);
}

} // namespace odometry
