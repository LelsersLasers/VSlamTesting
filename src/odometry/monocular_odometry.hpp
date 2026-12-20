#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "camera/camera_calibration.hpp"
#include "geometry/se2.hpp"
#include "odometry/se2_registration.hpp"
#include "odometry/velocity_filter.hpp"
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
    VelocityFilterConfig velocity{};

    uint32_t max_degraded_frames{3};
    utils::Length coasting_trans_sigma_per_frame{utils::length(0.25)};
    utils::Angle coasting_yaw_sigma_per_frame{utils::degAngle(3.5)};

    utils::Duration min_step_dt{utils::duration(1.0e-3)};
    utils::Duration max_step_dt{utils::duration(0.5)};
};

// Single timestamped pose node along the vehicle trajectory in the world frame $\mathcal{F}_w$.
struct TrajectoryNode {
    utils::PoseId pose_id{};
    utils::FrameIndex frame_index{};
    utils::Duration timestamp{utils::duration(0.0)};

    geometry::Pose2d world_from_vehicle{geometry::Pose2d::identity()};
    geometry::WorldPoseCovariance3d pose_covariance{geometry::WorldPoseCovariance3d::zero()};

    geometry::Pose2d relative_motion{geometry::Pose2d::identity()};
    geometry::LocalPoseCovariance3d relative_covariance{geometry::LocalPoseCovariance3d::zero()};

    utils::Speed instantaneous_speed{utils::speed(0.0)};
    utils::Speed smoothed_speed{utils::speed(0.0)};
    utils::AngularSpeed instantaneous_yaw_rate{utils::angularSpeed(0.0)};
    utils::AngularSpeed smoothed_yaw_rate{utils::angularSpeed(0.0)};

    bool pose_observable{false};
    EstimatorState estimator_state{EstimatorState::Initializing};
    bool odometry_chain_broken{false};
    size_t inlier_count{0};
};

// Output of a single MonocularOdometry update step.
struct OdometryResult {
    utils::FrameIndex frame_index{};
    utils::Duration timestamp{utils::duration(0.0)};

    EstimatorState estimator_state{EstimatorState::Initializing};
    ScaleObservability scale_observability{ScaleObservability::Unavailable};
    bool pose_observable{false};

    uint64_t frames_since_valid_pose{0};

    geometry::Pose2d current_pose{geometry::Pose2d::identity()};
    geometry::WorldPoseCovariance3d current_pose_covariance{geometry::WorldPoseCovariance3d::zero()};
    RegistrationResult latest_registration{};

    std::optional<utils::Speed> smoothed_speed{};
    std::optional<utils::AngularSpeed> smoothed_yaw_rate{};
    utils::Speed speed_sigma{utils::speed(0.0)};
    utils::AngularSpeed yaw_rate_sigma{utils::angularSpeed(0.0)};

    std::optional<TrajectoryNode> latest_node{};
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
        const camera::CameraCalibration& calibration,
        const OdometryConfig& config = {}
    );

    // Estimates relative SE(2) motion from tracked cones, updates estimator state, and appends to trajectory.
    [[nodiscard]] OdometryResult update(
        const std::vector<tracking::ConeTrack>& tracks,
        utils::FrameIndex frame_index,
        utils::Duration dt
    );

    // Resets the trajectory and estimator state back to the initial world origin.
    void reset() noexcept;

    // Marks the latest trajectory node as globally unlocalized while awaiting map relocalization
    // (preserving relative_motion/velocity filter updates for local motion propagation).
    void mark_latest_node_unlocalized() noexcept;

    // Re-anchors the latest trajectory node to a verified map-relocalized SE(2) pose and
    // marks an odometry-chain discontinuity across the preceding lost span.
    void apply_relocalized_pose(
        const geometry::Pose2d& world_pose,
        const geometry::WorldPoseCovariance3d& world_cov
    ) noexcept;

    // Returns the full sequence of historical trajectory nodes anchored at $T_{w \leftarrow v_0} = (0, 0, 0)$.
    [[nodiscard]] const std::vector<TrajectoryNode>& trajectory() const noexcept {
        return this->trajectory_nodes;
    }

    // Returns the current estimator state.
    [[nodiscard]] EstimatorState state() const noexcept {
        return this->current_state;
    }

private:
    struct StepTransition {
        geometry::Pose2d world_pose{geometry::Pose2d::identity()};
        geometry::WorldPoseCovariance3d world_cov{geometry::WorldPoseCovariance3d::zero()};
        geometry::Pose2d step_motion{geometry::Pose2d::identity()};
        geometry::LocalPoseCovariance3d step_cov{geometry::LocalPoseCovariance3d::zero()};
        utils::Speed inst_speed{utils::speed(0.0)};
        utils::AngularSpeed inst_yaw_rate{utils::angularSpeed(0.0)};
        bool pose_observable{false};
    };

    [[nodiscard]] OdometryResult handle_unobservable_scale(
        utils::FrameIndex frame_index
    ) noexcept;
    [[nodiscard]] OdometryResult handle_initial_frame(
        utils::FrameIndex frame_index
    );
    [[nodiscard]] StepTransition step_accepted_registration(
        const TrajectoryNode& prev_node,
        const RegistrationResult& reg_res,
        utils::FrameIndex frame_index,
        utils::Duration step_dt
    ) noexcept;
    [[nodiscard]] StepTransition step_coasting_or_lost(
        const TrajectoryNode& prev_node,
        utils::Duration step_dt
    ) noexcept;
    [[nodiscard]] OdometryResult make_result(
        utils::FrameIndex frame_index,
        const RegistrationResult& reg_res,
        const TrajectoryNode& node
    ) const noexcept;

    camera::CameraCalibration calibration;
    OdometryConfig config;
    VelocityFilter velocity_filter;

    std::vector<TrajectoryNode> trajectory_nodes{};
    uint64_t next_pose_id{1};
    bool has_started_{false};
    utils::Duration elapsed_time{utils::duration(0.0)};

    EstimatorState current_state{EstimatorState::Initializing};
    bool has_received_valid_update{false};
    uint32_t consecutive_failures{0};
    utils::FrameIndex last_valid_frame{};
};

} // namespace odometry
