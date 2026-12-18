#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "geometry/se2.hpp"
#include "mapping/global_cone_map.hpp"
#include "odometry/monocular_odometry.hpp"
#include "tracking/cone_tracker.hpp"
#include "utils/cone_types.hpp"
#include "utils/ids.hpp"
#include "utils/quantities.hpp"

namespace loop_closure {

// Outcome classification for loop-closure candidate generation and geometric verification.
enum class LoopClosureStatus : uint8_t {
    Inactive = 0,
    TrackingClosedLoop = 1,
    Verified = 2,
    RejectedInsufficientInliers = 3,
    RejectedDegenerateArrangement = 4,
    RejectedHighResidual = 5,
    RejectedAmbiguousPattern = 6
};

// Maps a LoopClosureStatus enum value to a short human-readable diagnostic label.
[[nodiscard]] const char* loop_closure_status_to_label(
    LoopClosureStatus status
) noexcept;

// Configuration parameters for constellation candidate generation, geometric verification,
// repeated-pattern ambiguity rejection, and verified lap completion detection.
struct LoopClosureConfig {
    uint64_t reobservation_min_frame_gap{90};
    uint64_t closed_loop_hold_frames{45};
    uint64_t recent_track_lock_frames{5};

    // Query local track filtering and historical landmark search neighborhood.
    uint32_t min_query_track_hits{2};
    utils::Length max_query_cone_range{utils::length(15.0)};
    double max_query_cone_variance_m2{3.5};
    utils::Length candidate_search_radius{utils::length(22.0)};
    utils::Angle max_candidate_heading_diff{utils::degAngle(35.0)};
    size_t min_constellation_landmarks{4};
    size_t min_sparse_map_landmarks{8};
    size_t corridor_min_historical_landmarks{3};

    // Pairwise baseline matching and SE(2) pose hypothesis bounds.
    utils::Length min_pair_baseline{utils::length(1.50)};
    utils::Length max_pair_distance_mismatch{utils::length(0.55)};
    utils::Length max_pose_translation_correction{utils::length(7.50)};
    utils::Angle max_pose_yaw_correction{utils::degAngle(10.0)};
    utils::Length max_track_lock_translation_correction{utils::length(6.00)};
    utils::Length hypothesis_cluster_radius{utils::length(0.75)};
    utils::Angle hypothesis_cluster_yaw{utils::degAngle(6.0)};
    size_t max_published_candidates{6};
    double open_loop_trans_drift_per_m{0.035};
    double open_loop_yaw_drift_deg_per_m{0.045};
    double max_drift_search_radius_fraction{0.65};
    double closed_loop_base_trans_inlier_scale{2.5};
    double track_lock_anchor_consistency_inlier_scale{2.0};

    // Global full-map relocalization fallback parameters (active ONLY once a full lap has
    // completed and local closed-loop tracking has genuinely lost lock).
    size_t global_reloc_min_inliers{5};
    utils::Length global_reloc_max_rms_residual{utils::length(0.35)};
    utils::Length global_reloc_max_pair_distance_mismatch{utils::length(0.40)};
    double global_reloc_ambiguous_cost_ratio_margin{1.50};
    size_t global_reloc_max_query_cones{6};
    size_t global_reloc_max_clusters{6};
    size_t global_max_pre_score_clusters{16};
    utils::Length global_nominal_lookup_range{utils::length(6.0)};
    utils::Length global_local_range_margin{utils::length(3.0)};
    uint32_t global_reloc_min_consistent_frames{3};
    utils::Length global_reloc_min_confirmation_travel{utils::length(2.00)};
    size_t global_reloc_min_unique_landmarks{6};
    uint32_t global_reloc_max_consecutive_misses{2};
    uint64_t global_reloc_temporal_max_frame_gap{5};
    utils::Length global_reloc_temporal_trans_tol{utils::length(1.00)};
    utils::Angle global_reloc_temporal_yaw_tol{utils::degAngle(10.0)};
    utils::Length global_reloc_local_refine_trans_limit{utils::length(1.50)};
    utils::Angle global_reloc_local_refine_yaw_limit{utils::degAngle(12.0)};

    // Geometric verification, arrangement diversity, and repeated-pattern ambiguity gates.
    utils::Length verification_inlier_radius{utils::length(0.65)};
    double verification_mahalanobis_gate{3.8};
    utils::Angle max_verification_heading_diff{utils::degAngle(20.0)};
    size_t min_verified_inliers{4};
    size_t min_inlier_numerator{3};
    size_t min_inlier_denominator{5};
    utils::Length min_constellation_spread{utils::length(0.75)};
    utils::Length min_lateral_span{utils::length(1.10)};
    utils::Length max_verified_rms_residual{utils::length(0.45)};
    utils::Length distinct_hypothesis_separation{utils::length(1.20)};
    double ambiguous_cost_ratio_margin{1.35};
    double min_competing_candidate_cost{0.02};
    double competing_candidate_min_overlap_ratio{0.5};
    size_t competing_candidate_inlier_margin{1};
    size_t min_competing_candidate_inliers{3};

    // Correspondence cost weighting, color evidence penalties, and Kabsch conditioning.
    double unknown_color_evidence_penalty{0.15};
    double uninformative_color_mismatch_penalty{0.10};
    double max_color_cosine_penalty{0.25};
    double correspondence_cov_diagonal_floor_m2{0.01};
    double correspondence_mahalanobis_weight{0.05};
    double correspondence_max_color_cost_allowance{0.50};
    double kabsch_min_point_variance_m2{0.02};
    double min_track_lock_kabsch_spread_m2{2.0};
    size_t min_track_lock_full_bearing_cones{3};
    double min_track_lock_lon_spread_ratio{0.5};

    // Lap completion verification parameters.
    uint64_t start_zone_max_frame{60};
    utils::Length start_zone_landmark_radius{utils::length(18.0)};
    utils::Length min_lap_arc_length{utils::length(20.0)};
    utils::Length min_lap_excursion_distance{utils::length(8.0)};
    uint64_t min_lap_frames{90};
    utils::Length start_finish_gate_radius{utils::length(12.0)};
    utils::Angle max_start_heading_diff{utils::degAngle(35.0)};
    size_t min_lap_completion_landmarks{2};
    utils::Length max_valid_odometry_step{utils::length(5.0)};
    double start_departure_min_arc_fraction{0.5};
    utils::Length reloc_jump_arc_skip_threshold{utils::length(0.5)};
};

// Single verified correspondence linking a current-frame local cone track to an earlier-pass global landmark.
struct VerifiedLandmarkCorrespondence {
    utils::TrackId track_id{};
    utils::DetectionId detection_id{};
    utils::LandmarkId landmark_id{};
    utils::PoseId landmark_created_pose_id{};
    uint64_t landmark_created_frame{0};
    utils::ConeColor color{utils::ConeColor::Unknown};
    utils::Position2d local_position{utils::pos2d(0.0, 0.0)};
    utils::Position2d world_landmark_position{utils::pos2d(0.0, 0.0)};
    utils::Position2d projected_world_position{utils::pos2d(0.0, 0.0)};
    utils::Length residual_distance{utils::length(0.0)};
    double mahalanobis_distance{0.0};
};

// Candidate SE(2) vehicle pose alignment evaluated during revisited-place verification.
struct LoopClosureCandidate {
    geometry::Pose2d candidate_pose{geometry::Pose2d::identity()};
    geometry::Pose2d pose_correction{geometry::Pose2d::identity()};
    std::vector<VerifiedLandmarkCorrespondence> correspondences{};
    size_t inlier_count{0};
    utils::Length rms_residual{utils::length(0.0)};
    double mean_mahalanobis{0.0};
    double total_cost{0.0};
    utils::Length spatial_spread{utils::length(0.0)};
    utils::Length lateral_span{utils::length(0.0)};
    bool has_blue_and_yellow{false};
    bool has_cross_track_diversity{false};
    bool accepted{false};
    LoopClosureStatus status{LoopClosureStatus::Inactive};
};

// Cumulative and per-frame loop-closure and lap-completion telemetry.
struct LoopClosureDiagnostics {
    utils::FrameIndex frame_index{};
    LoopClosureStatus status{LoopClosureStatus::Inactive};
    size_t candidate_landmarks_count{0};
    size_t query_cones_count{0};
    size_t raw_pair_hypotheses_count{0};
    size_t distinct_candidates_count{0};
    size_t verified_inlier_count{0};
    size_t active_inter_pass_matches{0};
    size_t start_zone_matches{0};

    utils::Length pose_translation_correction{utils::length(0.0)};
    utils::Angle pose_yaw_correction{utils::angle(0.0)};
    utils::Length verified_rms_residual{utils::length(0.0)};

    bool lap_completed{false};
    bool lap_completed_this_frame{false};
    uint32_t completed_lap_count{0};
    std::optional<uint64_t> first_lap_completion_frame{};
    utils::Length current_lap_distance{utils::length(0.0)};
    utils::Length total_distance{utils::length(0.0)};

    size_t total_candidates_evaluated{0};
    size_t total_closures_verified{0};
    size_t total_ambiguous_rejected{0};
};

// Output of a LoopCloser evaluation step.
struct LoopClosureResult {
    LoopClosureStatus status{LoopClosureStatus::Inactive};
    odometry::OdometryResult aligned_odometry{};
    bool allow_inter_pass_reobservation{true};
    bool in_mapped_corridor{false};
    bool closure_triggered_this_frame{false};

    std::optional<utils::PoseId> earliest_matched_pose_id{};
    uint64_t earliest_matched_frame{0};

    std::vector<LoopClosureCandidate> candidates{};
    std::optional<LoopClosureCandidate> accepted_candidate{};
    std::vector<VerifiedLandmarkCorrespondence> active_correspondences{};

    LoopClosureDiagnostics diagnostics{};

    [[nodiscard]] constexpr bool is_verified() const noexcept {
        return this->status == LoopClosureStatus::Verified ||
               this->status == LoopClosureStatus::TrackingClosedLoop;
    }
};

// Returns true when active inter-pass correspondences provide a full-DOF SE(2) pose lock
// (sufficient match count, non-degenerate Kabsch spatial spread for yaw observability, and
// bounded world-frame RMS alignment residual).
[[nodiscard]] bool has_observable_inter_pass_se2_lock(
    const LoopClosureResult& loop_closure,
    const geometry::Pose2d& world_from_vehicle,
    size_t min_correspondences,
    double min_spread_sq_m2,
    utils::Length max_rms_residual
) noexcept;

// Combined output of stepping LoopCloser + GlobalConeMap together for a single frame.
struct MapLoopClosureStepResult {
    mapping::GlobalMapResult map{};
    LoopClosureResult loop_closure{};
};

// Executes the complete acyclic per-frame LoopCloser <-> GlobalConeMap coordination:
// 1) loop_closer.evaluate(...) -> 2) global_map.associate_and_fuse(...) ->
// 3) loop_closer.update_post_association(...) -> 4) global_map.finalize_frame(...).
[[nodiscard]] MapLoopClosureStepResult step_map_with_loop_closure(
    mapping::GlobalConeMap& global_map,
    class LoopCloser& loop_closer,
    const std::vector<tracking::ConeTrack>& tracks,
    const odometry::OdometryResult& predicted_odometry
);

// Stateful loop-closure detector and verifier generating revisited-place candidates from persistent
// cone arrangements and color evidence, verifying 2D rigid geometry, rejecting ambiguous/repeated
// patterns, and detecting full-lap completion from verified start-zone map correspondences.
class LoopCloser {
public:
    explicit LoopCloser(const LoopClosureConfig& config = {});

    // Resets stateful closed-loop tracking and lap-completion counters.
    void reset() noexcept;

    // Generates revisited-place candidates, geometrically verifies them against Confirmed landmarks,
    // rejects ambiguous/repeated patterns, and returns the aligned odometry pose for map association.
    [[nodiscard]] LoopClosureResult evaluate(
        std::span<const tracking::ConeTrack> tracks,
        const odometry::OdometryResult& predicted_odometry,
        std::span<const mapping::GlobalLandmark> landmarks
    );

    // Finalizes inter-pass match state and evaluates verified lap completion after GlobalConeMap
    // completes current-frame data association.
    void update_post_association(
        uint64_t current_frame,
        const geometry::Pose2d& current_pose,
        std::span<const mapping::GlobalLandmark> landmarks,
        std::span<const mapping::FrameLandmarkAssociation> associations,
        LoopClosureResult& result
    );

    [[nodiscard]] const LoopClosureConfig& config() const noexcept {
        return this->config_;
    }

    [[nodiscard]] uint32_t completed_lap_count() const noexcept {
        return this->completed_lap_count_;
    }

    [[nodiscard]] bool has_completed_lap() const noexcept {
        return this->completed_lap_count_ > 0;
    }

private:
    struct PendingGlobalRelocalization {
        uint64_t last_verified_frame{0};
        geometry::Pose2d last_predicted_pose{geometry::Pose2d::identity()};
        geometry::Pose2d last_candidate_pose{geometry::Pose2d::identity()};
        double accumulated_travel_m{0.0};
        uint32_t consistent_frames{0};
        uint32_t consecutive_misses{0};
        std::vector<utils::LandmarkId> confirmed_landmark_ids{};
    };

    LoopClosureConfig config_{};
    std::optional<uint64_t> last_inter_pass_match_frame_{};
    std::optional<PendingGlobalRelocalization> pending_global_reloc_{};

    bool lap_tracking_initialized_{false};
    uint64_t initial_start_frame_{1};
    uint64_t current_lap_start_frame_{1};
    geometry::Pose2d start_pose_{geometry::Pose2d::identity()};
    geometry::Pose2d prev_pose_{geometry::Pose2d::identity()};
    double total_arc_length_m_{0.0};
    double current_lap_arc_length_m_{0.0};
    double last_full_se2_arc_length_m_{0.0};
    bool has_full_se2_lock_history_{false};
    double max_excursion_from_start_m_{0.0};
    bool departed_start_zone_{false};
    uint32_t completed_lap_count_{0};
    std::optional<uint64_t> first_lap_completion_frame_{};

    size_t total_candidates_evaluated_{0};
    size_t total_closures_verified_{0};
    size_t total_ambiguous_rejected_{0};
};

} // namespace loop_closure
