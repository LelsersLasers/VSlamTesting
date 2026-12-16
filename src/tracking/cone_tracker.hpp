#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

#include <Eigen/Core>
#include <opencv2/core.hpp>

#include "mapping/local_cone_mapper.hpp"
#include "perception/cone_detector.hpp"
#include "utils/ids.hpp"
#include "utils/quantities.hpp"

namespace tracking {

// Lifecycle state of a temporal local cone track.
enum class TrackState : uint8_t {
    Tentative = 0,
    Confirmed = 1,
    Lost = 2
};

// Per-frame data association outcome for a track or observation.
enum class AssociationStatus : uint8_t {
    Matched = 0,
    NewTrack = 1,
    AmbiguousRejected = 2,
    Coasting = 3,
    OutOfFov = 4
};

// Tunable parameters for temporal cone tracking and covariance-aware data association.
struct ConeTrackerConfig {
    double mahalanobis_gate{3.5};
    utils::Length max_association_distance{utils::length(3.2)};
    double ambiguous_mahalanobis_margin{0.60};
    utils::Length min_ambiguous_observation_separation{utils::length(0.15)};

    double unknown_color_penalty{0.35};
    double orange_variant_penalty{0.20};
    double low_confidence_color_mismatch_penalty{2.0};
    float confident_color_threshold{0.50f};
    double min_color_evidence_weight{0.10};
    double tentative_state_cost_bias{0.12};
    double lost_state_cost_bias{0.25};

    uint32_t min_hits_to_confirm{3};
    uint32_t min_hits_for_initial_velocity{2};
    uint32_t max_tentative_misses{1};
    uint32_t misses_to_lost{2};
    uint32_t max_lost_misses{6};
    uint32_t max_out_of_fov_misses{2};

    utils::Speed default_ego_forward_speed{utils::speed(5.0)};
    utils::Speed initial_velocity_sigma{utils::speed(6.0)};
    utils::Acceleration longitudinal_accel_sigma{utils::acceleration(8.0)};
    utils::Acceleration lateral_accel_sigma{utils::acceleration(8.0)};
    utils::AngularAcceleration yaw_accel_sigma{utils::angularAcceleration(2.5)};
    utils::AngularSpeed yaw_rate_sigma{utils::angularSpeed(0.30)};
    utils::Duration maneuver_correlation_time{utils::duration(0.20)};
    utils::Area position_process_variance_floor{utils::area(1.0e-3)};
    double cross_ray_variance_fraction{0.045};
    utils::Length cone_base_sigma_floor{utils::length(0.03)};
    double coasting_velocity_damping{0.92};

    utils::Duration min_prediction_dt{utils::duration(1.0e-3)};
    utils::Duration max_prediction_dt{utils::duration(0.5)};

    utils::Length fov_min_x_margin{utils::length(0.25)};
    utils::Angle fov_half_angle_margin{utils::degAngle(6.0)};
};

// Temporal cone track maintained in the ISO 8855 vehicle ground frame.
struct ConeTrack {
    utils::TrackId id{};
    TrackState state{TrackState::Tentative};
    AssociationStatus last_status{AssociationStatus::NewTrack};

    utils::Position2d position{utils::pos2d(0.0, 0.0)};
    utils::Velocity2d velocity{utils::vel2d(0.0, 0.0)};
    Eigen::Matrix4d state_covariance{Eigen::Matrix4d::Identity()};

    utils::Position2d predicted_position{utils::pos2d(0.0, 0.0)};
    std::optional<utils::Position2d> prev_matched_position{};

    mapping::LocalConeObservation latest_observation{};
    std::optional<mapping::LocalConeObservation> prev_matched_observation{};

    perception::ConeColor color{perception::ConeColor::Unknown};
    std::array<double, 4> color_evidence{0.0, 0.0, 0.0, 0.0};

    std::optional<utils::DetectionId> matched_detection_id{};
    double last_mahalanobis{0.0};

    uint32_t total_hits{1};
    uint32_t consecutive_hits{1};
    uint32_t missed_frames{0};
    uint64_t created_frame{0};
    uint64_t last_seen_frame{0};

    // Extracts the marginal 2x2 position covariance from the 4D state covariance matrix.
    [[nodiscard]] utils::Covariance2d position_covariance() const noexcept {
        return utils::cov2d(this->state_covariance.topLeftCorner<2, 2>());
    }

    // Returns the current-frame projective ground observation when matched on this frame,
    // falling back to the Kalman state estimate for coasting or synthetic tracks.
    [[nodiscard]] utils::Position2d current_observation_or_state_position() const noexcept {
        return (this->missed_frames == 0 && this->matched_detection_id.has_value())
            ? this->latest_observation.position
            : this->position;
    }

    // Returns the current-frame projective observation covariance when matched on this frame,
    // falling back to the marginal Kalman position covariance otherwise.
    [[nodiscard]] utils::Covariance2d current_observation_or_state_covariance() const noexcept {
        return (this->missed_frames == 0 && this->matched_detection_id.has_value())
            ? this->latest_observation.covariance
            : this->position_covariance();
    }
};

// Diagnostic record linking a single current-frame observation to its association outcome.
struct ObservationAssociation {
    mapping::LocalConeObservation observation{};
    std::optional<utils::TrackId> track_id{};
    TrackState track_state{TrackState::Tentative};
    perception::ConeColor track_color{perception::ConeColor::Unknown};
    AssociationStatus status{AssociationStatus::NewTrack};
    double mahalanobis_distance{0.0};
    std::optional<utils::Position2d> predicted_track_position{};
};

// Aggregate per-frame tracking and data association diagnostics.
struct TrackingDiagnostics {
    uint64_t frame_index{0};
    size_t confirmed_tracks{0};
    size_t tentative_tracks{0};
    size_t lost_tracks{0};
    size_t matched_count{0};
    size_t ambiguous_count{0};
    size_t new_tracks_count{0};
    size_t coasting_count{0};
    size_t out_of_fov_count{0};
    size_t pruned_count{0};
};

// Result of a single temporal tracking step.
struct TrackingResult {
    std::vector<ConeTrack> tracks{};
    std::vector<ObservationAssociation> observation_associations{};
    TrackingDiagnostics diagnostics{};
};

// Maps a TrackState enum value to a short human-readable string label.
[[nodiscard]] const char* track_state_to_label(TrackState state) noexcept;

// Maps an AssociationStatus enum value to a short human-readable string label.
[[nodiscard]] const char* association_status_to_label(AssociationStatus status) noexcept;

// Multi-frame cone tracker using a 4D constant-velocity Kalman filter, covariance-aware
// Mahalanobis gating, Hungarian assignment, and ambiguity rejection.
class ConeTracker {
public:
    explicit ConeTracker(
        const mapping::CameraCalibration& calibration,
        const ConeTrackerConfig& config = {}
    );

    // Advances track states by dt, associates new local cone observations, and updates track lifecycles.
    [[nodiscard]] TrackingResult update(
        const std::vector<mapping::LocalConeObservation>& observations,
        utils::Duration dt
    );

    // Clears all active tracks and resets frame counters (while keeping TrackId monotonic).
    void reset() noexcept;

    // Returns the current list of active tracks.
    [[nodiscard]] const std::vector<ConeTrack>& tracks() const noexcept;

private:
    mapping::CameraCalibration calibration;
    ConeTrackerConfig config;
    std::vector<ConeTrack> active_tracks{};
    uint64_t next_track_id{1};
    uint64_t frame_counter{0};
};

} // namespace tracking
