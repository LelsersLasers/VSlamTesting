#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <opencv2/core.hpp>

#include "geometry/frames.hpp"
#include "utils/cone_types.hpp"
#include "utils/ids.hpp"
#include "utils/latency_stats.hpp"
#include "utils/quantities.hpp"

namespace ui {

// Lifecycle state of a local cone track for UI visualization.
enum class UiTrackState : uint8_t {
    Tentative = 0,
    Confirmed,
    Lost
};

// Lightweight UI-only DTO for a vehicle-frame tracked cone.
struct UiTrack {
    utils::TrackId id{};
    UiTrackState state{UiTrackState::Tentative};
    utils::ConeColor color{utils::ConeColor::Unknown};
    utils::Position2d position{utils::pos2d(0.0, 0.0)};
    utils::Position2d current_display_position{utils::pos2d(0.0, 0.0)};
    utils::Covariance2d position_covariance{utils::cov2d(Eigen::Matrix2d::Identity())};
    utils::Covariance2d current_display_covariance{utils::cov2d(Eigen::Matrix2d::Identity())};
    std::optional<utils::Position2d> prev_matched_position{};
    uint32_t missed_frames{0};
};

// Lightweight UI-only DTO for an ambiguous local observation marker.
struct UiAmbiguousObservation {
    utils::Position2d position{utils::pos2d(0.0, 0.0)};
};

// Active cone track projected into the world frame $\mathcal{F}_w$ (populated only when global landmarks are empty).
struct UiWorldCone {
    utils::TrackId track_id{};
    UiTrackState state{UiTrackState::Tentative};
    utils::ConeColor color{utils::ConeColor::Unknown};
    utils::Position2d world_position{utils::pos2d(0.0, 0.0)};
    utils::Covariance2d world_covariance{utils::cov2d(Eigen::Matrix2d::Identity())};
    bool is_registration_inlier{false};
};

// Lifecycle state of a persistent global landmark for UI visualization.
enum class UiLandmarkStatus : uint8_t {
    Tentative = 0,
    Confirmed,
    Rejected
};

// Lightweight UI-only DTO for a persistent global map landmark.
struct UiLandmark {
    utils::LandmarkId id{};
    UiLandmarkStatus status{UiLandmarkStatus::Tentative};
    utils::ConeColor color{utils::ConeColor::Unknown};
    utils::Position2d position{utils::pos2d(0.0, 0.0)};
    utils::Covariance2d marginal_covariance{utils::cov2d(Eigen::Matrix2d::Identity())};
    utils::Covariance2d latest_observation_covariance{utils::cov2d(Eigen::Matrix2d::Identity())};
    uint64_t last_observed_frame{0};
    uint32_t observation_count{0};

    [[nodiscard]] constexpr bool is_active() const noexcept {
        return this->status != UiLandmarkStatus::Rejected;
    }

    [[nodiscard]] constexpr bool is_observed_in_frame(uint64_t frame_index) const noexcept {
        return this->is_active() && this->last_observed_frame == frame_index;
    }
};

// Lightweight UI-only DTO for an optimized trajectory pose node.
struct UiTrajectoryNode {
    utils::PoseId pose_id{};
    uint64_t frame_index{0};
    geometry::Pose2d world_from_vehicle{geometry::Pose2d::identity()};
    utils::Speed smoothed_speed{utils::speed(0.0)};
    bool pose_observable{false};
};

// Evaluated loop-closure candidate pose for UI visualization.
struct UiClosureCandidate {
    geometry::Pose2d candidate_pose{geometry::Pose2d::identity()};
    bool accepted{false};
    bool ambiguous_pattern{false};
};

// Active verified Pass-1 landmark correspondence for UI visualization.
struct UiClosureCorrespondence {
    utils::Position2d world_landmark_position{utils::pos2d(0.0, 0.0)};
    utils::Position2d projected_world_position{utils::pos2d(0.0, 0.0)};
};

// Before/after shift vector of a single landmark corrected by loop closure.
struct UiLandmarkShift {
    utils::Position2d before_position{utils::pos2d(0.0, 0.0)};
    utils::Position2d after_position{utils::pos2d(0.0, 0.0)};
};

// Immutable before/after loop-closure correction overlay snapshot shared across frames.
struct UiClosureCorrection {
    bool has_correction{false};
    uint64_t closure_frame_index{0};
    utils::Length pose_translation_correction{utils::length(0.0)};
    utils::Angle pose_yaw_correction{utils::angle(0.0)};
    std::vector<utils::Position2d> before_trajectory_positions{};
    std::vector<UiLandmarkShift> landmark_corrections{};
};

[[nodiscard]] inline std::shared_ptr<const UiClosureCorrection> empty_ui_closure_correction() {
    static const auto kEmpty = std::make_shared<const UiClosureCorrection>();
    return kEmpty;
}

// Single sample along the smooth left/right boundary corridor spline.
struct UiTrackCorridorSample {
    utils::Position2d left_position{utils::pos2d(0.0, 0.0)};
    utils::Position2d right_position{utils::pos2d(0.0, 0.0)};
    bool left_gap_bridged{false};
    bool right_gap_bridged{false};
};

// Single sample along the fitted centerline cubic spline.
struct UiTrackSplineSample {
    utils::Position2d position{utils::pos2d(0.0, 0.0)};
    utils::Length arc_length{utils::length(0.0)};
    utils::Angle heading{utils::angle(0.0)};
};

// Matched left/right boundary cone gate pair.
struct UiTrackGate {
    utils::Position2d left_position{utils::pos2d(0.0, 0.0)};
    utils::Position2d right_position{utils::pos2d(0.0, 0.0)};
};

// Pure UI-only DTO for reconstructed track geometry, decoupling UI rendering from planning headers.
struct UiTrackRenderData {
    bool is_closed_loop{false};
    utils::Length total_arc_length{utils::length(0.0)};
    size_t local_extension_cones_count{0};

    std::vector<utils::Position2d> left_boundary{};
    std::vector<utils::Position2d> right_boundary{};
    std::vector<utils::Position2d> outlier_positions{};
    std::vector<utils::Position2d> centerline_points{};
    std::vector<UiTrackGate> gates{};
    std::vector<UiTrackCorridorSample> corridor_samples{};
    std::vector<UiTrackSplineSample> spline_samples{};

    [[nodiscard]] bool has_valid_spline() const noexcept {
        return this->spline_samples.size() >= 2;
    }

    [[nodiscard]] bool has_valid_boundary_corridor() const noexcept {
        return this->corridor_samples.size() >= 2;
    }
};

// High-level odometry estimator state for color-coded UI telemetry.
enum class UiEstimatorStateKind : uint8_t {
    Initializing = 0,
    Tracking,
    Degraded,
    Lost
};

// Compact scalar telemetry summary for dashboard headers, legends, and footers.
struct UiTelemetrySummary {
    UiEstimatorStateKind estimator_state{UiEstimatorStateKind::Initializing};
    std::string estimator_state_label{"INITIALIZING"};
    std::string registration_status_label{"Initializing"};
    std::string loop_closure_status_label{"Idle"};
    std::string track_status_label{"InsufficientCones"};
    std::string slam_status_label{"Skipped"};

    size_t slam_cone_factors{0};
    size_t slam_relative_pose_factors{0};
    double slam_initial_cost{0.0};
    double slam_final_cost{0.0};

    bool scale_is_approx{false};
    bool scale_is_unavailable{true};
    std::optional<utils::Speed> smoothed_speed{};
    utils::Speed speed_sigma{utils::speed(0.0)};
    std::optional<utils::AngularSpeed> smoothed_yaw_rate{};
    utils::AngularSpeed yaw_rate_sigma{utils::angularSpeed(0.0)};

    size_t inlier_count{0};
    size_t candidate_count{0};
    utils::Length rms_residual{utils::length(0.0)};

    size_t confirmed_landmarks{0};
    size_t tentative_landmarks{0};
    size_t rejected_landmarks{0};

    size_t active_inter_pass_matches{0};
    size_t total_closures_verified{0};
    bool lap_completed{false};
    uint32_t completed_lap_count{0};
    utils::Length total_distance{utils::length(0.0)};
    utils::Length current_lap_distance{utils::length(0.0)};

    size_t left_boundary_cones_count{0};
    size_t right_boundary_cones_count{0};
    size_t boundary_outliers_rejected{0};
    utils::Length spline_arc_length{utils::length(0.0)};
    utils::Length estimated_nominal_width{utils::length(0.0)};
    utils::Length left_boundary_rms_residual{utils::length(0.0)};
    utils::Length right_boundary_rms_residual{utils::length(0.0)};
    utils::Curvature max_abs_curvature{utils::curvature(0.0)};
};

// Rolling-window and cumulative pipeline latency telemetry published to the UI.
struct UiLatencySnapshot {
    utils::LatencyStats detection{};
    utils::LatencyStats tracking_association{};
    utils::LatencyStats map_association{};
    utils::LatencyStats association{};
    utils::LatencyStats odometry{};
    utils::LatencyStats optimization_all{};
    utils::LatencyStats optimization_solve{};
    utils::LatencyStats planning{};
    utils::LatencyStats pipeline_e2e{};

    double overlay_and_snapshot_ms{0.0};
    double frame_budget_ms{0.0};
    bool optimized_this_frame{false};
    bool reconstructed_track_this_frame{false};
    uint64_t total_frames{0};
    size_t window_frames{0};
    uint64_t window_overrun_count{0};
    uint64_t total_overrun_count{0};
    uint64_t latest_optimized_frame{0};
    uint64_t latest_planned_frame{0};

    [[nodiscard]] constexpr double effective_fps() const noexcept {
        if (this->pipeline_e2e.window_mean_ms <= 0.0) {
            return 0.0;
        }
        return 1000.0 / this->pipeline_e2e.window_mean_ms;
    }
};

// Immutable, versioned per-frame snapshot of video frames and local tracks published to the UI.
struct VisionFrameData {
    uint64_t sequence{0};
    uint64_t frame_index{0};
    utils::SteadyTimePoint frame_captured_at{};
    utils::SteadyTimePoint published_at{};
    double worker_end_to_end_ms{0.0};
    bool has_capture_timestamp{false};

    cv::Mat original_bgr{};
    cv::Mat detections_bgr{};

    std::vector<UiTrack> tracks{};
    std::vector<UiAmbiguousObservation> ambiguous_observations{};
    size_t confirmed_tracks{0};
    size_t tentative_tracks{0};
    size_t coasting_count{0};
    size_t matched_count{0};
    size_t ambiguous_count{0};
};

// Immutable, versioned per-frame snapshot of SLAM trajectory, global map, loop closure, and track planning.
struct SlamFrameData {
    uint64_t sequence{0};
    uint64_t frame_index{0};
    UiLatencySnapshot latency{};

    geometry::Pose2d current_pose{geometry::Pose2d::identity()};
    geometry::WorldPoseCovariance3d current_pose_covariance{
        geometry::WorldPoseCovariance3d::zero()
    };

    std::vector<UiTrajectoryNode> optimized_trajectory{};
    std::vector<utils::Position2d> raw_odometry_positions{};
    std::vector<UiWorldCone> current_world_cones{};
    std::vector<UiLandmark> landmarks{};

    std::vector<UiClosureCandidate> closure_candidates{};
    std::optional<geometry::Pose2d> accepted_closure_pose{};
    std::vector<UiClosureCorrespondence> active_correspondences{};
    std::shared_ptr<const UiClosureCorrection> closure_correction{empty_ui_closure_correction()};

    UiTrackRenderData track{};
    UiTelemetrySummary telemetry{};
};

} // namespace ui
