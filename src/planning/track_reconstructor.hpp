#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include <Eigen/Core>

#include "loop_closure/loop_closer.hpp"
#include "mapping/global_cone_map.hpp"
#include "odometry/monocular_odometry.hpp"
#include "perception/cone_detector.hpp"
#include "planning/boundary_corridor.hpp"
#include "planning/cubic_spline.hpp"
#include "planning/delaunay.hpp"
#include "tracking/cone_tracker.hpp"
#include "utils/ids.hpp"
#include "utils/quantities.hpp"

namespace planning {

// Probable track boundary side classification for a mapped cone.
enum class BoundarySide : uint8_t {
    Left = 0,
    Right = 1,
    Unknown = 2
};

// High-level status of the track reconstruction and spline fitting pass.
enum class TrackReconstructionStatus : uint8_t {
    InsufficientCones = 0,
    PartialTrack = 1,
    ClosedLoopTrack = 2
};

// Maps a BoundarySide enum value to a short human-readable string label.
[[nodiscard]] const char* boundary_side_to_label(BoundarySide side) noexcept;

// Maps a TrackReconstructionStatus enum value to a short human-readable string label.
[[nodiscard]] const char* track_reconstruction_status_to_label(
    TrackReconstructionStatus status
) noexcept;

// Fine-grained parameters for trajectory abeam/pre-abeam evidence, local 2D rail-and-gate
// neighborhood geometry, and color-reclassification conflict resolution.
struct BoundaryClassifierConfig {
    utils::Length abeam_max_x{utils::length(2.5)};
    double abeam_longitudinal_weight{2.0};
    double abeam_lateral_weight{0.5};
    utils::Length pre_abeam_min_x{utils::length(0.2)};
    double pre_abeam_distance_decay{0.35};
    double pre_abeam_position_weight_scale{0.5};

    utils::Length neighborhood_min_dist{utils::length(0.75)};
    double neighborhood_prior_color_weight{0.6};
    double neighborhood_prior_pos_weight{0.6};
    utils::Length neighborhood_interior_max_dist{utils::length(5.5)};
    utils::Length neighborhood_endpoint_min_step{utils::length(0.8)};
    utils::Length neighborhood_endpoint_max_dist{utils::length(4.8)};
    double neighborhood_min_collinear_cos{0.72};
    utils::Length neighborhood_opposite_min_width{utils::length(2.0)};
    utils::Length neighborhood_opposite_max_width{utils::length(5.8)};
    double neighborhood_max_along_fraction{0.78};
    double neighborhood_along_weight_decay{0.5};
    double neighborhood_perp_quality_offset{0.3};
    double neighborhood_contrast_quality_offset{0.35};
    double neighborhood_min_contrast{0.14};
    double neighborhood_same_rail_blend{0.62};
    double neighborhood_prob_clamp_min{0.08};
    double neighborhood_prob_clamp_max{0.92};

    double nominal_width_min_cross_prob{0.58};
    size_t nominal_width_min_edges{3};
    utils::Length nominal_width_clamp_min{utils::length(2.50)};
    utils::Length nominal_width_clamp_max{utils::length(4.80)};

    size_t min_confirmed_landmarks_before_fallback{4};
    double confident_raw_color_upper{0.70};
    double confident_raw_color_lower{0.30};
    double pos_corroboration_upper{0.55};
    double pos_corroboration_lower{0.45};
    double strong_conflict_neigh_lower{0.25};
    double strong_conflict_neigh_upper{0.75};
    double strong_conflict_color_weight{0.25};
    double strong_conflict_neigh_boost{1.85};
    double gate_resolved_unknown_probability{0.78};
    size_t cold_start_min_confirmed_landmarks{4};
};

// Fine-grained scoring weights and normalization constants for centerline candidates.
struct CenterlineScoringConfig {
    double single_gate_fallback_score{0.5};
    double single_gate_total_penalty{0.15};
    double step_regularization_sigma_scale{1.4};
    double crossing_rail_penalty{0.25};
    double geom_align0_weight{0.42};
    double geom_align1_weight{0.42};
    double geom_step_reg_weight{0.16};
    double width_continuity_variance_m2{1.2};
    double two_gate_continuity_fallback{0.85};
    double turn_continuity_decay{0.85};
    double width_score_proximity_weight{0.65};
    double coverage_saturation_gates{5.0};
    double closed_loop_score_bonus{1.06};
    double trajectory_candidate_geom_bonus{0.08};
    double trajectory_candidate_total_bonus{0.12};
    double min_relative_coverage_scale{0.15};
};

// Fine-grained beam-search, trajectory-corridor, and loop-certification heuristics.
struct CenterlineSearchHeuristicConfig {
    double transition_delaunay_bonus{0.35};
    double transition_align_weight{0.35};
    double transition_quality_weight{0.30};
    double transition_distance_penalty_per_m{0.08};
    size_t max_transitions_per_gate{5};

    utils::Length seed_max_start_distance{utils::length(12.0)};
    double seed_min_dir_align{0.10};
    double seed_color_weight{0.45};
    double seed_width_weight{0.35};
    double seed_align_weight{0.30};
    double seed_distance_penalty_per_m{0.06};
    size_t reduced_beam_pose_threshold{25};
    size_t reduced_beam_width{4};
    size_t max_beam_depth{256};

    utils::Length lookahead_min_forward_range{utils::length(16.0)};
    utils::Length lookahead_max_lateral_offset{utils::length(10.0)};
    utils::Length lookahead_bend_blend_min_fwd{utils::length(2.5)};
    double lookahead_heading_blend_weight{0.45};
    double lookahead_min_align_cos{0.45};
    utils::Length lookahead_min_lr_projection{utils::length(0.35)};
    utils::Length corridor_min_lr_projection{utils::length(0.75)};
    utils::Length corridor_max_cone_intrusion{utils::length(0.35)};
    utils::Length corridor_max_midpoint_lateral{utils::length(2.40)};
    double lookahead_min_color_score{0.35};
    double min_station_advance_ratio{0.65};
    utils::Length local_kink_window_ds{utils::length(4.0)};
    utils::Length local_kink_window_dist{utils::length(5.5)};
    utils::Length backward_step_dot_threshold{utils::length(-0.10)};
    double sharp_kink_min_cos{0.20};
    utils::Length adjacent_crossover_max_dist{utils::length(8.0)};
    size_t max_forward_delaunay_steps{6};
    utils::Length forward_ext_min_ahead_dot{utils::length(-0.5)};
    double forward_ext_min_smooth_cos{0.78};
    utils::Length closed_lap_trim_max_gap{utils::length(16.0)};
    utils::Length closed_lap_trim_dot_threshold{utils::length(0.45)};
    utils::Length slam_closed_max_gate_gap{utils::length(18.0)};
    utils::Angle slam_closed_max_heading_diff{utils::degAngle(68.0)};
    double slam_closed_min_close_dot{-0.15};
    double map_only_min_close_dot{0.15};
    double smoothing_max_offset_width_fraction{0.38};
};

// Fine-grained interior and forward virtual-bridge parameters for missing-cone gap handling.
struct VirtualBridgeConfig {
    utils::Length min_cone_dist{utils::length(0.5)};
    utils::Length max_cone_dist{utils::length(5.2)};
    utils::Length min_gap_length_floor{utils::length(4.0)};
    double min_gap_width_multiplier{1.15};
    double interior_proj_t_min{0.12};
    double interior_proj_t_max{0.88};
    double inward_offset_blend_weight{0.65};
    utils::Length merge_spacing{utils::length(1.8)};
    utils::Length tail_heading_blend_max_dist{utils::length(12.0)};
    double tail_heading_blend_min_cos{0.25};
    size_t max_forward_steps{6};
    utils::Length fwd_min_station{utils::length(0.50)};
    utils::Length fwd_max_station{utils::length(8.5)};
    utils::Length fwd_max_dist{utils::length(9.0)};
    utils::Length fwd_min_lateral{utils::length(0.25)};
    utils::Length fwd_max_lateral{utils::length(5.0)};
    utils::Length fwd_rail_min_step{utils::length(0.85)};
    utils::Length fwd_rail_max_step{utils::length(8.0)};
    double fwd_rail_min_cos{0.78};
    utils::Length fwd_virt_min_step{utils::length(0.80)};
    utils::Length fwd_virt_max_step{utils::length(8.0)};
    double fwd_virt_min_cos{0.82};
    utils::Length fwd_pair_max_stagger{utils::length(2.8)};
    double fwd_pair_tan_blend_old{0.4};
};

// Tunable parameters for boundary cone separation, Delaunay cross-track gate extraction,
// candidate centerline path scoring, missing-cone handling, and cubic spline fitting.
struct TrackReconstructorConfig {
    // Boundary probability fusion parameters.
    double color_dirichlet_prior{0.25};
    double default_color_confidence{0.88};
    utils::Length trajectory_lateral_scale{utils::length(0.85)};
    utils::Length max_trajectory_association_dist{utils::length(8.0)};
    double color_logit_weight{1.15};
    double position_logit_weight{1.10};
    double neighborhood_logit_weight{1.35};
    double confident_side_probability_threshold{0.55};
    utils::Length max_reliable_longitudinal_range{utils::length(4.50)};
    uint64_t pass1_entry_window_frames{90};

    // Plausible cross-track gate geometry and width bounds.
    utils::Length min_track_width{utils::length(1.80)};
    utils::Length nominal_track_width{utils::length(3.50)};
    utils::Length max_track_width{utils::length(6.80)};
    utils::Length track_width_sigma{utils::length(1.10)};
    uint64_t max_cross_leg_frame_gap{120};
    uint64_t max_segment_projection_frame_gap{140};

    // Candidate centerline graph search and transition gates.
    utils::Length min_gate_step_length{utils::length(0.35)};
    utils::Length nominal_gate_step_length{utils::length(2.80)};
    utils::Length max_gate_step_length{utils::length(9.00)};
    utils::Length max_corridor_gate_distance{utils::length(4.80)};
    utils::Angle max_step_heading_change{utils::degAngle(68.0)};
    utils::Angle max_gate_normal_misalignment{utils::degAngle(68.0)};
    size_t beam_width{12};
    size_t max_candidate_paths{8};

    // Candidate scoring weights (geometry, continuity, track width, color evidence).
    double geometry_score_weight{0.32};
    double continuity_score_weight{0.26};
    double track_width_score_weight{0.22};
    double color_score_weight{0.20};

    // Closed-loop verification criteria.
    size_t min_closed_loop_gates{6};
    utils::Length min_closed_loop_arc_length{utils::length(18.0)};
    utils::Length min_closed_loop_excursion{utils::length(5.5)};
    utils::Length max_loop_closure_gate_gap{utils::length(7.5)};
    utils::Angle max_loop_closure_heading_diff{utils::degAngle(50.0)};

    // Centerline knot spacing, midpoint relaxation, and spline sampling.
    utils::Length min_knot_spacing{utils::length(0.85)};
    double midpoint_smoothing_alpha{0.38};
    uint32_t midpoint_smoothing_passes{2};
    utils::Length spline_sample_step{DEFAULT_SPLINE_SAMPLE_STEP};

    // Local cone lookahead extension and cold-start bootstrap parameters (open/partial tracks only).
    bool enable_local_cone_extension{true};
    utils::Length max_local_extension_range{utils::length(26.0)};
    utils::Length min_local_extension_x{utils::length(0.30)};
    utils::Length local_cone_dedup_radius{utils::length(1.15)};
    uint32_t min_local_hits_for_extension{2};

    // Frenet-coupled boundary spline and Huber-IRLS outlier rejection parameters.
    BoundaryCorridorConfig boundary_corridor{};
    BoundaryClassifierConfig classifier{};
    CenterlineScoringConfig scoring{};
    CenterlineSearchHeuristicConfig search{};
    VirtualBridgeConfig virtual_bridge{};
};

// Mapped cone annotated with left/right boundary probabilities and final assigned boundary rail.
struct BoundaryCone {
    utils::LandmarkId landmark_id{};
    utils::Position2d position{utils::pos2d(0.0, 0.0)};
    perception::ConeColor raw_color{perception::ConeColor::Unknown};
    BoundarySide assigned_side{BoundarySide::Unknown};
    double left_probability{0.5};
    double right_probability{0.5};
    bool color_reclassified{false};
    bool is_local_extension{false};
    bool is_boundary_outlier{false};
    utils::Length spline_station_s{utils::length(0.0)};
    utils::Length lateral_residual{utils::length(0.0)};
    uint64_t created_frame{0};
    uint64_t last_observed_frame{0};
};

// Plausible cross-track Delaunay edge connecting two mapped cones across the track corridor.
struct CrossTrackEdge {
    size_t edge_index{0};
    size_t cone_u{0};
    size_t cone_v{0};
    utils::LandmarkId landmark_u{};
    utils::LandmarkId landmark_v{};
    utils::Position2d pos_u{utils::pos2d(0.0, 0.0)};
    utils::Position2d pos_v{utils::pos2d(0.0, 0.0)};
    utils::Position2d midpoint{utils::pos2d(0.0, 0.0)};
    utils::Length width{DEFAULT_NOMINAL_TRACK_WIDTH};
    // Unit forward normal when cone_u is on the Left boundary and cone_v is on the Right boundary.
    Eigen::Vector2d forward_normal_u_left{Eigen::Vector2d::UnitX()};
    double width_score{0.0};
    double color_score_u_left{0.0};
    double color_score_v_left{0.0};
};

// Score breakdown for a candidate centerline path across the 4 evaluation criteria.
struct CenterlineScoreBreakdown {
    double geometry_score{0.0};
    double continuity_score{0.0};
    double track_width_score{0.0};
    double color_score{0.0};
    double total_score{0.0};
};

// Single ordered centerline waypoint along a candidate path, optionally backed by a cross-track gate
// or synthesized as a virtual midpoint across a missing-cone / single-rail section.
struct CenterlineWaypoint {
    utils::Position2d position{utils::pos2d(0.0, 0.0)};
    utils::Length track_width{DEFAULT_NOMINAL_TRACK_WIDTH};
    std::optional<utils::LandmarkId> left_landmark_id{};
    std::optional<utils::LandmarkId> right_landmark_id{};
    std::optional<utils::Position2d> left_cone_position{};
    std::optional<utils::Position2d> right_cone_position{};
    bool is_virtual_bridge{false};
};

// Candidate centerline path generated from cross-track edges with its multi-objective score breakdown.
struct CenterlineCandidate {
    std::vector<size_t> cross_track_edge_indices{};
    std::vector<CenterlineWaypoint> waypoints{};
    CenterlineScoreBreakdown score{};
    utils::Length arc_length{utils::length(0.0)};
    bool is_closed_loop{false};
};

// Telemetry and quality summary of a track reconstruction pass.
struct TrackReconstructionDiagnostics {
    TrackReconstructionStatus status{TrackReconstructionStatus::InsufficientCones};
    size_t input_landmarks_count{0};
    size_t local_extension_cones_count{0};
    size_t left_boundary_cones_count{0};
    size_t right_boundary_cones_count{0};
    size_t reclassified_cones_count{0};
    size_t delaunay_triangles_count{0};
    size_t delaunay_edges_count{0};
    size_t plausible_cross_track_edges_count{0};
    size_t candidate_paths_count{0};
    size_t selected_waypoints_count{0};
    size_t bridged_missing_cone_gaps{0};
    size_t boundary_outliers_rejected{0};
    bool is_closed_loop{false};
    utils::Length estimated_nominal_width{DEFAULT_NOMINAL_TRACK_WIDTH};
    utils::Length spline_arc_length{utils::length(0.0)};
    utils::Curvature max_abs_curvature{utils::curvature(0.0)};
    utils::Curvature rms_curvature{utils::curvature(0.0)};
    utils::Length left_boundary_rms_residual{utils::length(0.0)};
    utils::Length right_boundary_rms_residual{utils::length(0.0)};
    double bridged_boundary_fraction{0.0};
    double best_candidate_score{0.0};
    double compute_ms{0.0};
};

// Complete output of track reconstruction and cubic spline generation.
struct TrackReconstructionResult {
    TrackReconstructionStatus status{TrackReconstructionStatus::InsufficientCones};
    bool is_closed_loop{false};

    std::vector<BoundaryCone> boundary_cones{};
    std::vector<BoundaryCone> left_boundary{};
    std::vector<BoundaryCone> right_boundary{};
    std::vector<BoundaryCone> outlier_cones{};

    DelaunayMesh delaunay_mesh{};
    std::vector<CrossTrackEdge> cross_track_edges{};
    std::vector<CenterlineCandidate> candidates{};

    std::vector<CenterlineWaypoint> selected_waypoints{};
    std::vector<utils::Position2d> centerline_points{};
    CubicSpline2d spline{};
    TrackBoundaryCorridor boundary_corridor{};

    TrackReconstructionDiagnostics diagnostics{};

    [[nodiscard]] constexpr bool has_valid_spline() const noexcept {
        return this->spline.valid();
    }

    [[nodiscard]] constexpr bool has_valid_boundary_corridor() const noexcept {
        return this->boundary_corridor.valid();
    }
};

// Computes initial probable left/right boundary assignments and probabilities for mapped cones
// by fusing Dirichlet-smoothed color probabilities, trajectory/observation lateral offsets, and local rail geometry.
[[nodiscard]] std::vector<BoundaryCone> separate_boundary_cones(
    std::span<const mapping::GlobalLandmark> landmarks,
    std::span<const odometry::TrajectoryNode> trajectory = {},
    const TrackReconstructorConfig& config = {}
);

// Stateful/stateless track reconstructor building a Delaunay triangulation of mapped cones,
// generating and scoring candidate centerline paths, handling missing/misclassified cones,
// ordering boundaries, and fitting a nonperiodic or periodic cubic spline.
class TrackReconstructor {
public:
    explicit TrackReconstructor(const TrackReconstructorConfig& config = {});

    void reset() noexcept;

    [[nodiscard]] TrackReconstructionResult reconstruct(
        std::span<const mapping::GlobalLandmark> landmarks,
        std::span<const odometry::TrajectoryNode> trajectory = {},
        const loop_closure::LoopClosureResult& loop_closure = {},
        std::span<const tracking::ConeTrack> local_tracks = {},
        const std::optional<geometry::Pose2d>& current_pose = std::nullopt
    );

    [[nodiscard]] const TrackReconstructorConfig& config() const noexcept {
        return this->config_;
    }

    [[nodiscard]] const TrackReconstructionResult& latest_result() const noexcept {
        return this->latest_result_;
    }

private:
    TrackReconstructorConfig config_{};
    TrackReconstructionResult latest_result_{};
};

} // namespace planning
