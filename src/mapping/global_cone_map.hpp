#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <vector>

#include <Eigen/Core>

#include "geometry/frames.hpp"
#include "loop_closure/loop_closer.hpp"
#include "mapping/local_cone_mapper.hpp"
#include "odometry/monocular_odometry.hpp"
#include "perception/cone_detector.hpp"
#include "tracking/cone_tracker.hpp"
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

    double unknown_color_penalty{0.35};
    double orange_variant_penalty{0.20};
    double low_confidence_color_mismatch_penalty{2.0};
    float confident_color_threshold{0.50f};
    double min_color_evidence_weight{0.10};
    double tentative_landmark_cost_bias{0.15};

    uint32_t min_track_hits_to_initialize{2};
    uint32_t min_observations_to_confirm{3};
    utils::Area max_confirmation_variance{utils::area(0.45)};
    uint32_t max_tentative_in_fov_misses{3};
    uint64_t max_tentative_unseen_frames{24};

    utils::Length max_initialization_range{utils::length(18.0)};
    utils::Area max_initialization_variance{utils::area(3.5)};

    utils::Length expected_visibility_min_x{utils::length(1.5)};
    utils::Length expected_visibility_max_range{utils::length(14.0)};
    utils::Angle expected_visibility_fov_margin{utils::degAngle(-4.0)};

    // Negative-visibility verification for low-observation or far-only Confirmed landmarks.
    uint32_t max_observations_for_visibility_pruning{4};
    utils::Length close_verification_max_range{utils::length(8.5)};
    utils::Length far_only_landmark_min_range{utils::length(9.5)};
    uint32_t max_unverified_close_fov_misses{5};
    utils::Length swept_chassis_min_x{utils::length(-0.5)};
    utils::Length swept_chassis_max_x{utils::length(6.5)};
    utils::Length swept_chassis_half_width{utils::length(1.25)};
    utils::Length far_only_low_obs_pass_lat_limit{utils::length(12.0)};
    utils::Length far_only_pass_lat_limit{utils::length(6.5)};
    utils::Length far_only_pass_x_threshold{utils::length(1.0)};
    uint32_t low_obs_prune_miss_ratio{3};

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
    uint64_t closed_loop_hold_frames{45};

    utils::Length duplicate_merge_max_distance{utils::length(0.65)};
    double duplicate_merge_mahalanobis_gate{3.0};
    double dedup_max_frame_overlap_ratio{0.5};
    double dedup_overlapping_mahalanobis_gate{1.0};

    loop_closure::LoopClosureConfig loop_closure{};
};

// Single historical observation linking a trajectory pose, local track, and raw measurement to a global landmark.
struct LandmarkObservationRecord {
    utils::PoseId pose_id{};
    uint64_t frame_index{0};
    utils::TrackId track_id{};
    utils::DetectionId detection_id{};
    LocalConeObservation local_observation{};
    utils::Position2d world_position{utils::pos2d(0.0, 0.0)};
    utils::Covariance2d world_observation_covariance{utils::cov2d(Eigen::Matrix2d::Identity())};
    utils::Angle vehicle_yaw{utils::angle(0.0)};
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

    perception::ConeColor color{perception::ConeColor::Unknown};
    perception::ColorEvidence color_evidence{0.0, 0.0, 0.0, 0.0};

    std::vector<LandmarkObservationRecord> observation_history{};
    std::optional<utils::TrackId> latest_track_id{};

    utils::PoseId created_pose_id{};
    utils::PoseId last_observed_pose_id{};
    uint64_t created_frame{0};
    uint64_t last_observed_frame{0};

    uint32_t observation_count{0};
    uint32_t expected_in_fov_misses{0};

    // Returns true when the landmark is active for data association and optimization (Tentative or Confirmed).
    [[nodiscard]] constexpr bool is_active() const noexcept {
        return this->status != LandmarkStatus::Rejected;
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
    uint64_t frame_index{0};
    size_t confirmed_landmarks{0};
    size_t tentative_landmarks{0};
    size_t rejected_landmarks{0};
    size_t matched_count{0};
    size_t new_landmarks_count{0};
    size_t ambiguous_count{0};
    size_t newly_confirmed_count{0};
    size_t newly_rejected_count{0};
    size_t deduplicated_count{0};
};

// Output of a single GlobalConeMap update step.
struct GlobalMapResult {
    std::vector<GlobalLandmark> landmarks{};
    std::vector<FrameLandmarkAssociation> associations{};
    GlobalMapDiagnostics diagnostics{};
    loop_closure::LoopClosureResult loop_closure{};
};

// Optimized world-frame landmark position and marginal covariance produced by the SLAM backend.
struct OptimizedLandmarkEstimate {
    utils::LandmarkId id{};
    utils::Position2d position{utils::pos2d(0.0, 0.0)};
    utils::Covariance2d marginal_covariance{utils::cov2d(Eigen::Matrix2d::Identity())};
    std::optional<utils::Angle> optimized_created_yaw{};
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

// Projects a vehicle-frame LocalConeObservation into the world frame $\mathcal{F}_w$ using $T_{w \leftarrow v}$
// and propagates both local observation covariance and bounded pose covariance.
[[nodiscard]] LandmarkObservationRecord project_observation_to_world(
    const LocalConeObservation& local_obs,
    utils::TrackId track_id,
    utils::PoseId pose_id,
    uint64_t frame_index,
    const geometry::Pose2d& world_from_vehicle,
    const Eigen::Matrix3d& local_pose_covariance,
    utils::Length cone_base_sigma_floor = utils::length(0.03)
) noexcept;

// Stateful persistent world-frame cone map performing covariance-aware data association,
// canonical information fusion, false-landmark rejection, and safe duplicate handling.
class GlobalConeMap {
public:
    explicit GlobalConeMap(
        const CameraCalibration& calibration,
        const GlobalMapConfig& config = {}
    );

    // Associates active current-frame cone observations with persistent landmarks, fuses repeated
    // measurements, initializes new tentative landmarks, and updates landmark statuses.
    [[nodiscard]] GlobalMapResult update(
        const std::vector<tracking::ConeTrack>& tracks,
        const odometry::OdometryResult& odometry
    );

    // Clears all stored landmarks and resets counters while keeping LandmarkId assignment monotonic.
    void reset() noexcept;

    // Synchronizes active landmarks with optimized positions, marginal covariances, and per-frame vehicle yaws.
    void sync_optimized_landmarks(
        std::span<const OptimizedLandmarkEstimate> optimized_landmarks,
        std::span<const odometry::TrajectoryNode> optimized_trajectory = {}
    );

    // Returns the full list of stored landmarks (Tentative, Confirmed, and Rejected).
    [[nodiscard]] const std::vector<GlobalLandmark>& landmarks() const noexcept {
        return this->stored_landmarks;
    }

    // Returns the internal LoopCloser tracking closed-loop state and lap completion.
    [[nodiscard]] const loop_closure::LoopCloser& loop_closer() const noexcept {
        return this->loop_closer_;
    }

private:
    CameraCalibration calibration;
    GlobalMapConfig config;
    std::vector<GlobalLandmark> stored_landmarks{};
    uint64_t next_landmark_id{1};
    loop_closure::LoopCloser loop_closer_;
};

} // namespace mapping
