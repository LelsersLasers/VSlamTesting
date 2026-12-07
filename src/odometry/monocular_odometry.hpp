#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include <Eigen/Core>

#include "geometry/frames.hpp"
#include "mapping/local_cone_mapper.hpp"
#include "odometry/se2_registration.hpp"
#include "tracking/cone_tracker.hpp"
#include "utils/ids.hpp"
#include "utils/quantities.hpp"

namespace odometry {

// High-level observability and tracking state of the monocular pose estimator.
enum class EstimatorState : uint8_t {
    Initializing = 0,
    Tracking = 1,
    Degraded = 2,
    Lost = 3
};

// Metric scale observability classification for scale-dependent quantities (speed, distance).
enum class ScaleObservability : uint8_t {
    Calibrated = 0,
    Approximate = 1,
    Unavailable = 2
};

// Configuration for trajectory propagation, velocity smoothing, and degraded/lost transitions.
struct OdometryConfig {
    RegistrationConfig registration{};

    uint32_t max_degraded_frames{3};
    double coasting_velocity_damping{0.85};
    utils::Length coasting_trans_sigma_per_frame{utils::length(0.25)};
    utils::Angle coasting_yaw_sigma_per_frame{utils::degAngle(3.5)};

    utils::Duration yaw_rate_smoothing_tau{utils::duration(0.15)};
    double weak_geometry_smoothing_factor{0.45};

    // Zero-lag Huber-gated alpha-beta kinematic filter parameters for longitudinal speed:
    double speed_filter_alpha{0.28};
    double speed_filter_beta{0.045};
    double accel_damping{0.90};
    utils::Acceleration max_longitudinal_accel{utils::acceleration(12.0)};
    utils::Speed speed_innovation_huber{utils::speed(1.8)};

    utils::Duration min_step_dt{utils::duration(1.0e-3)};
    utils::Duration max_step_dt{utils::duration(0.5)};
    utils::Length standstill_deadband{utils::length(1.0e-3)};
    double nominal_frame_rate_hz{30.0};
};

// Single timestamped pose node along the vehicle trajectory in the world frame $\mathcal{F}_w$.
struct TrajectoryNode {
    utils::PoseId pose_id{};
    uint64_t frame_index{0};
    utils::Duration timestamp{utils::duration(0.0)};

    geometry::Pose2d world_from_vehicle{geometry::Pose2d::identity()};
    Eigen::Matrix3d pose_covariance{Eigen::Matrix3d::Zero()};

    geometry::Pose2d relative_motion{geometry::Pose2d::identity()};
    Eigen::Matrix3d relative_covariance{Eigen::Matrix3d::Zero()};

    utils::Speed instantaneous_speed{utils::speed(0.0)};
    utils::Speed smoothed_speed{utils::speed(0.0)};
    utils::AngularSpeed instantaneous_yaw_rate{utils::angularSpeed(0.0)};
    utils::AngularSpeed smoothed_yaw_rate{utils::angularSpeed(0.0)};

    bool pose_observable{false};
    EstimatorState estimator_state{EstimatorState::Initializing};
    ScaleObservability scale_observability{ScaleObservability::Unavailable};
    size_t inlier_count{0};
};

// Output of a single MonocularOdometry update step.
struct OdometryResult {
    uint64_t frame_index{0};
    utils::Duration timestamp{utils::duration(0.0)};

    EstimatorState estimator_state{EstimatorState::Initializing};
    ScaleObservability scale_observability{ScaleObservability::Unavailable};
    bool pose_observable{false};

    uint64_t frames_since_valid_pose{0};
    utils::Duration data_age{utils::duration(0.0)};

    geometry::Pose2d current_pose{geometry::Pose2d::identity()};
    Eigen::Matrix3d current_pose_covariance{Eigen::Matrix3d::Zero()};
    RegistrationResult latest_registration{};

    std::optional<utils::Speed> smoothed_speed{};
    std::optional<utils::AngularSpeed> smoothed_yaw_rate{};
    utils::Speed speed_sigma{utils::speed(0.0)};
    utils::AngularSpeed yaw_rate_sigma{utils::angularSpeed(0.0)};

    utils::Length total_distance{utils::length(0.0)};
    std::optional<TrajectoryNode> latest_node{};
    utils::Position2d trajectory_min{utils::pos2d(0.0, 0.0)};
    utils::Position2d trajectory_max{utils::pos2d(0.0, 0.0)};
};

// Maps an EstimatorState enum value to a short human-readable string label.
[[nodiscard]] const char* estimator_state_to_label(EstimatorState state) noexcept;

// Maps a ScaleObservability enum value to a short human-readable string label.
[[nodiscard]] const char* scale_observability_to_label(
    ScaleObservability scale_obs
) noexcept;

// Stateful monocular visual odometry estimator propagating relative SE(2) poses into a world trajectory.
class MonocularOdometry {
public:
    explicit MonocularOdometry(
        const mapping::CameraCalibration& calibration,
        const OdometryConfig& config = {}
    );

    // Estimates relative SE(2) motion from tracked cones, updates estimator state, and appends to trajectory.
    [[nodiscard]] OdometryResult update(
        const std::vector<tracking::ConeTrack>& tracks,
        utils::Duration dt
    );

    // Resets the trajectory and estimator state back to the initial world origin.
    void reset() noexcept;

    // Returns the full sequence of historical trajectory nodes anchored at $T_{w \leftarrow v_0} = (0, 0, 0)$.
    [[nodiscard]] const std::vector<TrajectoryNode>& trajectory() const noexcept {
        return this->trajectory_nodes;
    }

    // Returns the current estimator state.
    [[nodiscard]] EstimatorState state() const noexcept {
        return this->current_state;
    }

private:
    mapping::CameraCalibration calibration;
    OdometryConfig config;

    std::vector<TrajectoryNode> trajectory_nodes{};
    uint64_t next_pose_id{1};
    uint64_t frame_counter{0};
    utils::Duration elapsed_time{utils::duration(0.0)};

    EstimatorState current_state{EstimatorState::Initializing};
    bool has_received_valid_update{false};
    bool velocity_filter_initialized{false};
    uint32_t consecutive_failures{0};
    uint64_t last_valid_frame{0};
    utils::Duration last_valid_timestamp{utils::duration(0.0)};

    utils::Speed filtered_speed{utils::speed(0.0)};
    utils::Acceleration filtered_longitudinal_accel{utils::acceleration(0.0)};
    utils::AngularSpeed filtered_yaw_rate{utils::angularSpeed(0.0)};
    utils::Speed latest_speed_sigma{utils::speed(0.0)};
    utils::AngularSpeed latest_yaw_rate_sigma{utils::angularSpeed(0.0)};
    utils::Length accumulated_distance{utils::length(0.0)};
    utils::Position2d min_trajectory_pos{utils::pos2d(0.0, 0.0)};
    utils::Position2d max_trajectory_pos{utils::pos2d(0.0, 0.0)};
};

} // namespace odometry
