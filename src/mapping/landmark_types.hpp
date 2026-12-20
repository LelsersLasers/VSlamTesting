#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include "camera/camera_calibration.hpp"
#include "geometry/covariance.hpp"
#include "geometry/se2.hpp"
#include "mapping/landmark_existence.hpp"
#include "odometry/monocular_odometry.hpp"
#include "tracking/cone_tracker.hpp"
#include "utils/cone_types.hpp"
#include "utils/ids.hpp"
#include "utils/quantities.hpp"

namespace mapping {

// Lifecycle state of a persistent world-frame cone landmark.
enum class LandmarkStatus : uint8_t {
    Tentative = 0,
    Confirmed = 1,
    Rejected = 2
};

// Per-frame association outcome for a local cone observation evaluated against the global map.
enum class LandmarkAssociationOutcome : uint8_t {
    MatchedExisting = 0,
    InitializedNew = 1,
    AmbiguousRejected = 2,
    OutOfInitializationRange = 3,
    UnobservablePoseSkipped = 4
};

// Tunable parameters for persistent global cone mapping, uncertainty fusion, and landmark hygiene.
struct GlobalMapConfig {
    double mahalanobis_gate{3.4};
    double continuity_mahalanobis_gate{4.5};
    utils::Length max_association_distance{utils::length(1.85)};
    utils::Length max_continuity_association_distance{utils::length(3.20)};
    double ambiguous_mahalanobis_margin{0.55};
    utils::Length min_ambiguous_separation{utils::length(0.20)};
    utils::Length min_distinct_cone_separation{utils::length(0.85)};

    double track_continuity_cost_bonus{0.55};
    uint64_t recent_track_lock_frames{5};
    double huber_mahalanobis_threshold{1.5};

    utils::ColorMatchConfig color_match{};
    double tentative_landmark_cost_bias{0.15};

    uint32_t min_track_hits_to_initialize{2};
    uint32_t min_observations_to_confirm{3};
    utils::Area max_confirmation_variance{utils::area(0.45)};
    utils::Length max_initialization_range{utils::length(18.0)};
    utils::Area max_initialization_variance{utils::area(3.5)};

    utils::ConeGeometryConfig cone_geometry{};
    LandmarkExistenceConfig existence{};

    // Correlation discount, cross-ray variance floor, and physical cone-base floor preventing
    // narrow-baseline ray-triangulation overshoot and overconfident covariance collapse.
    double repeated_observation_information_gain{0.65};
    double cross_ray_variance_fraction{0.045};
    utils::Length cone_base_sigma_floor{utils::length(0.03)};
    utils::Length min_landmark_positional_sigma{utils::length(0.04)};

    utils::Length max_local_pose_trans_sigma{utils::length(0.35)};
    utils::Angle max_local_pose_yaw_sigma{utils::degAngle(3.0)};
    utils::Length drift_sigma_per_missed_frame{utils::length(0.04)};
    uint64_t max_drift_missed_frames{25};
    uint64_t reobservation_min_frame_gap{90};
    utils::Area max_reobservation_fusion_variance{utils::area(1.5)};
    double reobservation_continuity_mahalanobis_gate{1.5};
    utils::Angle max_reobservation_yaw_difference{utils::degAngle(22.0)};
    utils::Angle max_inter_pass_heading_diff{utils::degAngle(35.0)};
    utils::Length max_reobservation_association_range{utils::length(9.0)};
    utils::Length corridor_max_initialization_range{utils::length(9.0)};
    utils::Length corridor_min_distinct_separation{utils::length(1.60)};
    utils::Length inter_pass_handoff_max_distance{utils::length(1.45)};
    size_t post_lap_new_landmark_min_matches{2};
    uint64_t closed_loop_hold_frames{45};
    size_t min_sparse_map_landmarks{8};

    utils::Length duplicate_merge_max_distance{utils::length(0.65)};
    double duplicate_merge_mahalanobis_gate{3.0};
    double dedup_max_frame_overlap_ratio{0.5};
    double dedup_overlapping_mahalanobis_gate{1.0};
};

// Single historical observation linking a trajectory pose, local track, and raw measurement to a global landmark.
struct LandmarkObservationRecord {
    utils::PoseId pose_id{};
    uint64_t frame_index{0};
    utils::TrackId track_id{};
    utils::DetectionId detection_id{};
    camera::LocalConeObservation local_observation{};
    utils::Position2d world_position{utils::pos2d(0.0, 0.0)};
    utils::Covariance2d world_observation_covariance{utils::cov2d(Eigen::Matrix2d::Identity())};
    std::optional<utils::Angle> vehicle_yaw{};

    [[nodiscard]] constexpr utils::Angle vehicle_yaw_or_zero() const noexcept {
        return this->vehicle_yaw.value_or(utils::angle(0.0));
    }
};

// Persistent 2D cone landmark maintained in the world coordinate frame $\mathcal{F}_w$.
struct GlobalLandmark {
    utils::LandmarkId id{};
    LandmarkStatus status{LandmarkStatus::Tentative};

    utils::Position2d position{utils::pos2d(0.0, 0.0)};
    utils::Covariance2d marginal_covariance{utils::cov2d(Eigen::Matrix2d::Identity())};
    utils::Covariance2d latest_observation_covariance{utils::cov2d(Eigen::Matrix2d::Identity())};

    // Cumulative local measurement Fisher information $\Lambda_{\text{local}}$ (uncontaminated by global pose drift from $T_0$).
    Eigen::Matrix2d local_information{Eigen::Matrix2d::Identity()};

    utils::ConeColor color{utils::ConeColor::Unknown};
    utils::ColorEvidence color_evidence{0.0, 0.0, 0.0, 0.0};

    std::vector<LandmarkObservationRecord> observation_history{};
    std::optional<utils::TrackId> latest_track_id{};

    utils::PoseId created_pose_id{};
    utils::PoseId last_observed_pose_id{};
    uint64_t created_frame{0};
    uint64_t last_observed_frame{0};

    double existence_log_odds{0.0};
    utils::Length min_observed_range{utils::length(std::numeric_limits<double>::infinity())};
    uint32_t observation_count{0};
    uint32_t current_pass_observations{0};
    uint32_t current_pass_close_observations{0};
    uint32_t consecutive_misses{0};

    // Returns true when the landmark is active for data association and optimization (Tentative or Confirmed).
    [[nodiscard]] constexpr bool is_active() const noexcept {
        return this->status != LandmarkStatus::Rejected;
    }

    // Returns the Bayesian existence probability $P(E = 1) = \frac{1}{1 + e^{-L}} \in (0, 1)$.
    [[nodiscard]] double existence_probability() const noexcept {
        return 1.0 / (1.0 + std::exp(-this->existence_log_odds));
    }

    // Returns the final frame index of Pass 1 (before the first frame gap >= reobservation_min_frame_gap).
    [[nodiscard]] uint64_t pass1_last_frame(
        uint64_t reobservation_min_frame_gap
    ) const noexcept {
        if (this->observation_history.empty()) {
            return 0;
        }
        uint64_t last_f = this->observation_history.front().frame_index;
        for (size_t j = 1; j < this->observation_history.size(); ++j) {
            const uint64_t f_j = this->observation_history[j].frame_index;
            if (reobservation_min_frame_gap > 0 &&
                f_j > last_f &&
                (f_j - last_f) >= reobservation_min_frame_gap) {
                break;
            }
            last_f = f_j;
        }
        return last_f;
    }

    // Returns the Pass-1 observation record whose vehicle-frame range is closest to obs_range_m,
    // or nullptr when observation_history is empty.
    [[nodiscard]] const LandmarkObservationRecord* find_pass1_observation_at_range(
        double obs_range_m,
        uint64_t reobservation_min_frame_gap
    ) const noexcept {
        if (this->observation_history.empty()) {
            return nullptr;
        }
        const uint64_t p1_last = this->pass1_last_frame(reobservation_min_frame_gap);
        const LandmarkObservationRecord* best_rec = &this->observation_history.front();
        double best_dr = std::numeric_limits<double>::infinity();
        for (const LandmarkObservationRecord& rec : this->observation_history) {
            if (rec.frame_index > p1_last) {
                break;
            }
            const double r = utils::siValue(rec.local_observation.position).norm();
            const double dr = std::abs(r - obs_range_m);
            if (dr < best_dr) {
                best_dr = dr;
                best_rec = &rec;
            }
        }
        return best_rec;
    }

    // Returns the Pass-1 vehicle heading recorded at the closest local range to obs_range_m (in radians).
    [[nodiscard]] double find_pass1_vehicle_yaw_at_range(
        double obs_range_m,
        uint64_t reobservation_min_frame_gap
    ) const noexcept {
        if (const LandmarkObservationRecord* rec =
                this->find_pass1_observation_at_range(obs_range_m, reobservation_min_frame_gap)) {
            return utils::siValue(rec->vehicle_yaw_or_zero());
        }
        return 0.0;
    }
};

// Diagnostic record linking a current-frame local cone observation to its global landmark outcome.
struct FrameLandmarkAssociation {
    utils::TrackId track_id{};
    utils::DetectionId detection_id{};
    std::optional<utils::LandmarkId> landmark_id{};
    LandmarkStatus landmark_status{LandmarkStatus::Tentative};
    LandmarkAssociationOutcome outcome{LandmarkAssociationOutcome::InitializedNew};
    utils::Position2d world_observation_position{utils::pos2d(0.0, 0.0)};
    utils::Covariance2d world_observation_covariance{utils::cov2d(Eigen::Matrix2d::Identity())};
    double mahalanobis_distance{0.0};
};

// Aggregate per-frame and cumulative persistent global cone map statistics.
struct GlobalMapDiagnostics {
    utils::FrameIndex frame_index{};
    size_t confirmed_landmarks{0};
    size_t tentative_landmarks{0};
    size_t rejected_landmarks{0};
    size_t matched_count{0};
    size_t new_landmarks_count{0};
    size_t ambiguous_count{0};
    size_t newly_confirmed_count{0};
    size_t newly_rejected_count{0};
    size_t pruned_confirmed_count{0};
    size_t deduplicated_count{0};
};

// Cycle-free alignment context supplied by the caller (e.g. LoopCloser or open-loop odometry) into GlobalConeMap.
struct MapAlignmentContext {
    odometry::OdometryResult aligned_odometry{};
    bool allow_inter_pass_reobservation{true};
    bool allow_tracking_loss_reassociation{false};
    bool in_mapped_corridor{false};
    bool lap_completed{false};
    bool allow_post_lap_new_landmarks{true};
    std::vector<std::pair<utils::TrackId, utils::LandmarkId>> verified_track_to_landmark{};
};

// Optimized world-frame landmark position and marginal covariance produced by the SLAM backend.
struct OptimizedLandmarkEstimate {
    utils::LandmarkId id{};
    utils::Position2d position{utils::pos2d(0.0, 0.0)};
    utils::Covariance2d marginal_covariance{utils::cov2d(Eigen::Matrix2d::Identity())};
};

// Active current-frame cone observation paired with its world-frame projection.
struct ProjectedFrameObservation {
    utils::TrackId track_id{};
    tracking::TrackState track_state{tracking::TrackState::Tentative};
    uint32_t track_hits{1};
    LandmarkObservationRecord record{};
};

// Enforces a rotationally invariant cross-ray variance floor $\lambda_{\min} \ge \eta_{\text{cross}}\,\lambda_{\max}$
// and positional variance floor $\lambda \ge \sigma_{\min}^2$ in the $2 \times 2$ covariance eigenbasis.
[[nodiscard]] Eigen::Matrix2d condition_cone_covariance_2d(
    const Eigen::Matrix2d& raw_cov_m2,
    utils::Length min_positional_sigma,
    double cross_ray_variance_fraction
) noexcept;

// Maps a LandmarkStatus enum value to a short human-readable string label.
[[nodiscard]] const char* landmark_status_to_label(LandmarkStatus status) noexcept;

// Maps a LandmarkAssociationOutcome enum value to a short human-readable string label.
[[nodiscard]] const char* landmark_association_outcome_to_label(
    LandmarkAssociationOutcome outcome
) noexcept;

// Extracts a bounded world-frame $3 \times 3$ local pose covariance for cone-to-map association and observability.
// Uses bounded per-step relative covariance rotated into the world frame so shared global pose-landmark
// drift relative to $T_0$ is not double-counted in the local innovation covariance.
[[nodiscard]] geometry::WorldPoseCovariance3d extract_bounded_world_pose_covariance(
    const odometry::OdometryResult& odometry,
    const GlobalMapConfig& config
) noexcept;

// Projects a vehicle-frame LocalConeObservation into the world frame $\mathcal{F}_w$ using $T_{w \leftarrow v}$
// and propagates both local observation covariance and bounded world-frame pose covariance.
[[nodiscard]] LandmarkObservationRecord project_observation_to_world(
    const camera::LocalConeObservation& local_obs,
    utils::TrackId track_id,
    utils::PoseId pose_id,
    uint64_t frame_index,
    const geometry::Pose2d& world_from_vehicle,
    const geometry::WorldPoseCovariance3d& world_pose_covariance,
    utils::Length cone_base_sigma_floor = utils::length(0.03)
) noexcept;

// Looks up an optimized trajectory pose by PoseId in O(1) for sequential pose IDs (with O(log N) fallback).
[[nodiscard]] const geometry::Pose2d* find_trajectory_pose(
    std::span<const odometry::TrajectoryNode> optimized_trajectory,
    utils::PoseId pose_id,
    bool is_sorted_by_pose_id
) noexcept;

// Counts the number of video frames in which both landmarks were observed using a sorted two-pointer scan.
[[nodiscard]] size_t count_overlapping_observation_frames(
    const GlobalLandmark& a,
    const GlobalLandmark& b
) noexcept;

// Returns true if two landmarks have ever been observed in the same video frame.
[[nodiscard]] bool have_overlapping_observation_frames(
    const GlobalLandmark& a,
    const GlobalLandmark& b
) noexcept;

// Returns true if two landmarks have compatible colors for duplicate resolution or handoff.
[[nodiscard]] bool have_compatible_landmark_colors(
    const GlobalLandmark& a,
    const GlobalLandmark& b
) noexcept;

// Computes additive cost penalty for color compatibility between a landmark and observation,
// or std::nullopt when colors conflict with high confidence.
[[nodiscard]] std::optional<double> compute_landmark_color_penalty(
    const GlobalLandmark& landmark,
    const camera::LocalConeObservation& obs,
    const GlobalMapConfig& config
) noexcept;

// Enforces unseen-frame re-observation dead-zone, constellation readiness, and range-matched Pass-1 vehicle heading compatibility.
[[nodiscard]] bool is_compatible_reobservation_frame_and_heading(
    const GlobalLandmark& lm,
    double obs_range_m,
    uint64_t current_frame,
    double current_yaw_rad,
    bool is_same_recent_track,
    bool allow_inter_pass_reobs,
    size_t total_landmarks_count,
    const GlobalMapConfig& config,
    bool allow_tracking_loss_reassociation = false
) noexcept;

// Returns true if current_pass_lm is a single-track later-pass duplicate that can hand off to and merge
// into earlier_pass_lm when the shared local track associates with earlier_pass_lm.
[[nodiscard]] bool is_valid_inter_pass_track_handoff(
    const GlobalLandmark& earlier_pass_lm,
    const GlobalLandmark& current_pass_lm,
    utils::TrackId track_id,
    bool allow_inter_pass_reobs,
    const GlobalMapConfig& config,
    bool verified_by_loop_closure = false
) noexcept;

} // namespace mapping
