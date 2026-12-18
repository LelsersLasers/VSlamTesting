#include "planning/track_reconstructor.hpp"
#include "planning/track_reconstructor_internal.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <utility>
#include <vector>

#include "geometry/frames.hpp"

namespace planning {

namespace {

// Ephemeral planning landmark set combining persistent global landmarks with deduplicated local lookahead tracks.
struct AugmentedPlanningLandmarks {
    std::vector<mapping::GlobalLandmark> landmarks{};
    uint64_t synthetic_id_threshold{0};
    size_t local_added_count{0};
};

// Projects active local cone tracks into the world frame and appends deduplicated ephemeral landmarks
// for open-track forward lookahead and cold-start spline bootstrapping.
[[nodiscard]] AugmentedPlanningLandmarks build_augmented_planning_landmarks(
    std::span<const mapping::GlobalLandmark> global_landmarks,
    std::span<const odometry::TrajectoryNode> trajectory,
    std::span<const tracking::ConeTrack> local_tracks,
    const std::optional<geometry::Pose2d>& current_pose,
    const TrackReconstructorConfig& config
) {
    AugmentedPlanningLandmarks out;

    size_t confirmed_global_count = 0;
    uint64_t max_global_id = 0;
    for (const mapping::GlobalLandmark& lm : global_landmarks) {
        if (lm.status == mapping::LandmarkStatus::Confirmed) {
            ++confirmed_global_count;
        }
        max_global_id = std::max(max_global_id, lm.id.value);
    }

    const bool cold_start =
        (confirmed_global_count < config.classifier.cold_start_min_confirmed_landmarks);
    const uint32_t min_hits = cold_start
        ? 1u
        : std::max(1u, config.min_local_hits_for_extension);
    const geometry::Pose2d pose = current_pose.has_value()
        ? *current_pose
        : (trajectory.empty()
            ? geometry::Pose2d::identity()
            : trajectory.back().world_from_vehicle);
    const uint64_t current_frame =
        trajectory.empty() ? 0 : trajectory.back().frame_index.value;

    out.synthetic_id_threshold = max_global_id + 1'000'000ULL;
    out.landmarks.reserve(global_landmarks.size() + local_tracks.size());
    out.landmarks.assign(global_landmarks.begin(), global_landmarks.end());

    // Collect world positions of global landmarks that separate_boundary_cones will select,
    // so local tracks near an existing global landmark are deduplicated cleanly.
    std::vector<utils::Position2d> occupied_positions;
    occupied_positions.reserve(global_landmarks.size() + local_tracks.size());
    for (const mapping::GlobalLandmark& lm : global_landmarks) {
        const bool selected = cold_start
            ? lm.is_active()
            : (lm.status == mapping::LandmarkStatus::Confirmed);
        if (selected) {
            occupied_positions.push_back(lm.position);
        }
    }

    const double min_x_m = utils::siValue(config.min_local_extension_x);
    const double max_range_m = utils::siValue(config.max_local_extension_range);
    const utils::Length dedup_radius = config.local_cone_dedup_radius;
    uint64_t next_synthetic_id = out.synthetic_id_threshold;

    for (const tracking::ConeTrack& track : local_tracks) {
        if (track.missed_frames > 0 || track.total_hits < min_hits) {
            continue;
        }
        const utils::Position2d local_pos = track.current_observation_or_state_position();
        const double x_v = utils::siValue(utils::x(local_pos));
        const double range_m = utils::siValue(utils::norm(local_pos));
        if (x_v < min_x_m || range_m > max_range_m) {
            continue;
        }

        const utils::Position2d world_pos = pose.transform_point(local_pos);
        bool near_existing = false;
        for (const utils::Position2d& existing_pos : occupied_positions) {
            if (utils::distance(world_pos, existing_pos) <= dedup_radius) {
                near_existing = true;
                break;
            }
        }
        if (near_existing) {
            continue;
        }

        mapping::GlobalLandmark ephemeral;
        ephemeral.id = utils::LandmarkId{next_synthetic_id++};
        // Keep cold-start local extensions Tentative so separate_boundary_cones does not exceed
        // min_confirmed_landmarks_before_fallback and drop tentative global landmarks that already
        // deduplicated nearby local tracks.
        ephemeral.status = cold_start
            ? mapping::LandmarkStatus::Tentative
            : mapping::LandmarkStatus::Confirmed;
        ephemeral.position = world_pos;
        ephemeral.color = track.color;
        ephemeral.color_evidence = track.color_evidence;
        ephemeral.created_frame = current_frame;
        ephemeral.last_observed_frame = current_frame;
        ephemeral.observation_count = track.total_hits;
        ephemeral.observation_history.push_back(mapping::LandmarkObservationRecord{
            .frame_index = current_frame,
            .track_id = track.id,
            .local_observation = track.latest_observation,
            .world_position = world_pos,
            .vehicle_yaw = pose.yaw
        });

        occupied_positions.push_back(world_pos);
        out.landmarks.push_back(std::move(ephemeral));
        ++out.local_added_count;
    }

    return out;
}

} // namespace

const char* boundary_side_to_label(BoundarySide side) noexcept {
    switch (side) {
        case BoundarySide::Left:
            return "LEFT";
        case BoundarySide::Right:
            return "RIGHT";
        case BoundarySide::Unknown:
            return "UNKNOWN";
    }
    return "UNKNOWN";
}

const char* track_reconstruction_status_to_label(
    TrackReconstructionStatus status
) noexcept {
    switch (status) {
        case TrackReconstructionStatus::InsufficientCones:
            return "INSUFFICIENT_CONES";
        case TrackReconstructionStatus::PartialTrack:
            return "PARTIAL_SPLINE";
        case TrackReconstructionStatus::ClosedLoopTrack:
            return "CLOSED_PERIODIC_SPLINE";
    }
    return "INSUFFICIENT_CONES";
}

TrackReconstructor::TrackReconstructor(const TrackReconstructorConfig& config)
    : config_(config) {}

void TrackReconstructor::reset() noexcept {
    this->latest_result_ = TrackReconstructionResult{};
}

TrackReconstructionResult TrackReconstructor::reconstruct(
    std::span<const mapping::GlobalLandmark> landmarks,
    std::span<const odometry::TrajectoryNode> trajectory,
    const loop_closure::LoopClosureResult& loop_closure,
    std::span<const tracking::ConeTrack> local_tracks,
    const std::optional<geometry::Pose2d>& current_pose
) {
    const auto t0 = std::chrono::steady_clock::now();

    TrackReconstructionResult res;
    res.diagnostics.input_landmarks_count = landmarks.size();

    // 1. Optionally augment open-track landmarks with deduplicated active local tracks for
    // forward lookahead and cold-start bootstrapping, then separate left/right boundary cones.
    const bool use_local_extension =
        this->config_.enable_local_cone_extension &&
        !loop_closure.diagnostics.lap_completed &&
        !local_tracks.empty();

    std::optional<AugmentedPlanningLandmarks> augmented;
    std::span<const mapping::GlobalLandmark> effective_landmarks = landmarks;
    if (use_local_extension) {
        augmented = build_augmented_planning_landmarks(
            landmarks,
            trajectory,
            local_tracks,
            current_pose,
            this->config_
        );
        effective_landmarks = augmented->landmarks;
        res.diagnostics.local_extension_cones_count = augmented->local_added_count;
    }

    res.boundary_cones = separate_boundary_cones(effective_landmarks, trajectory, this->config_);
    if (augmented.has_value() && augmented->local_added_count > 0) {
        for (BoundaryCone& bc : res.boundary_cones) {
            bc.is_local_extension = (bc.landmark_id.value >= augmented->synthetic_id_threshold);
        }
    }
    if (res.boundary_cones.size() < 2) {
        const auto t1 = std::chrono::steady_clock::now();
        res.diagnostics.compute_ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
        this->latest_result_ = res;
        return res;
    }

    // 2. Build 2D Delaunay triangulation of active mapped cones.
    std::vector<utils::Position2d> cone_positions;
    std::vector<Eigen::Vector2d> cone_coords_m;
    cone_positions.reserve(res.boundary_cones.size());
    cone_coords_m.reserve(res.boundary_cones.size());
    for (const BoundaryCone& bc : res.boundary_cones) {
        cone_positions.push_back(bc.position);
        cone_coords_m.push_back(utils::siValue(bc.position));
    }

    res.delaunay_mesh = compute_delaunay_triangulation(cone_positions);
    res.diagnostics.delaunay_triangles_count = res.delaunay_mesh.triangles.size();
    res.diagnostics.delaunay_edges_count = res.delaunay_mesh.edges.size();

    // 3. Estimate nominal track width and extract plausible cross-track edges.
    const utils::Length nominal_width = detail::estimate_nominal_track_width(
        res.delaunay_mesh,
        res.boundary_cones,
        this->config_
    );
    res.diagnostics.estimated_nominal_width = nominal_width;

    res.cross_track_edges = detail::extract_plausible_cross_track_edges(
        res.delaunay_mesh,
        res.boundary_cones,
        nominal_width,
        loop_closure.diagnostics.lap_completed,
        this->config_
    );
    res.diagnostics.plausible_cross_track_edges_count = res.cross_track_edges.size();

    // 4. Generate and score candidate centerline paths.
    const detail::SingleLapTrajectory single_lap =
        detail::extract_single_lap_trajectory_poses(trajectory, loop_closure, this->config_);

    res.candidates = detail::generate_centerline_candidates(
        res.delaunay_mesh,
        res.cross_track_edges,
        res.boundary_cones,
        cone_coords_m,
        single_lap.poses,
        single_lap.frames,
        loop_closure.diagnostics.lap_completed,
        this->config_
    );
    res.diagnostics.candidate_paths_count = res.candidates.size();

    if (res.candidates.empty() || res.candidates.front().waypoints.size() < 2) {
        const auto t1 = std::chrono::steady_clock::now();
        res.diagnostics.compute_ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
        this->latest_result_ = res;
        return res;
    }

    // 5. Select the best candidate centerline path, bridge missing-cone gaps, and order boundaries.
    const CenterlineCandidate& best_cand = res.candidates.front();
    res.is_closed_loop = best_cand.is_closed_loop;
    res.diagnostics.best_candidate_score = best_cand.score.total_score;

    std::vector<CenterlineWaypoint> raw_waypoints = best_cand.waypoints;
    res.diagnostics.bridged_missing_cone_gaps = detail::insert_virtual_bridges_for_unmatched_cones(
        raw_waypoints,
        res.boundary_cones,
        single_lap.poses,
        nominal_width,
        res.is_closed_loop,
        this->config_
    );

    // Update cone boundary side classifications from the ordered cross-track gates.
    auto find_boundary_cone = [&](utils::LandmarkId id) -> BoundaryCone* {
        for (BoundaryCone& bc : res.boundary_cones) {
            if (bc.landmark_id == id) {
                return &bc;
            }
        }
        return nullptr;
    };

    const double gate_resolved_prob =
        this->config_.classifier.gate_resolved_unknown_probability;
    for (const CenterlineWaypoint& wp : raw_waypoints) {
        if (wp.left_landmark_id.has_value()) {
            if (BoundaryCone* bc = find_boundary_cone(*wp.left_landmark_id);
                bc != nullptr && bc->assigned_side == BoundarySide::Unknown) {
                bc->assigned_side = BoundarySide::Left;
                bc->left_probability = std::max(bc->left_probability, gate_resolved_prob);
                bc->right_probability = 1.0 - bc->left_probability;
                bc->color_reclassified =
                    detail::does_raw_color_conflict_with_side(bc->raw_color, BoundarySide::Left);
            }
        }
        if (wp.right_landmark_id.has_value()) {
            if (BoundaryCone* bc = find_boundary_cone(*wp.right_landmark_id);
                bc != nullptr && bc->assigned_side == BoundarySide::Unknown) {
                bc->assigned_side = BoundarySide::Right;
                bc->right_probability = std::max(bc->right_probability, gate_resolved_prob);
                bc->left_probability = 1.0 - bc->right_probability;
                bc->color_reclassified =
                    detail::does_raw_color_conflict_with_side(bc->raw_color, BoundarySide::Right);
            }
        }
    }

    // 6. Relax staggered midpoints and fit nonperiodic (partial track) or periodic (closed track) centerline spline.
    res.selected_waypoints = detail::smooth_and_downsample_waypoints(
        std::move(raw_waypoints),
        res.is_closed_loop,
        this->config_
    );

    if (res.is_closed_loop && res.selected_waypoints.size() < 3) {
        res.is_closed_loop = false;
    }

    res.centerline_points.reserve(res.selected_waypoints.size());
    std::vector<utils::Length> knot_widths;
    knot_widths.reserve(res.selected_waypoints.size());
    for (const CenterlineWaypoint& wp : res.selected_waypoints) {
        res.centerline_points.push_back(wp.position);
        knot_widths.push_back(wp.track_width);
    }

    if (res.is_closed_loop) {
        res.spline = fit_periodic_cubic_spline(
            res.centerline_points,
            knot_widths,
            this->config_.spline_sample_step
        );
        res.status = TrackReconstructionStatus::ClosedLoopTrack;
    } else {
        res.spline = fit_nonperiodic_cubic_spline(
            res.centerline_points,
            knot_widths,
            this->config_.spline_sample_step
        );
        res.status = res.spline.valid()
            ? TrackReconstructionStatus::PartialTrack
            : TrackReconstructionStatus::InsufficientCones;
    }

    // 7. Fit Frenet-coupled $C^2$ left/right boundary splines, reject Huber-IRLS rail outliers,
    // and order accepted boundary cones by exact centerline arc length $s$.
    if (res.spline.valid()) {
        detail::BoundaryCorridorFitResult corridor_fit = detail::fit_boundary_corridor(
            res.boundary_cones,
            res.selected_waypoints,
            res.spline,
            nominal_width,
            this->config_
        );
        res.boundary_corridor = std::move(corridor_fit.corridor);
        res.left_boundary = std::move(corridor_fit.left_boundary);
        res.right_boundary = std::move(corridor_fit.right_boundary);
        res.outlier_cones = std::move(corridor_fit.outlier_cones);

        if (res.boundary_corridor.samples.size() == res.spline.samples.size() &&
            !res.boundary_corridor.samples.empty()) {
            const auto& corr_samples = res.boundary_corridor.samples;
            const size_t n_corr = corr_samples.size();
            for (size_t i = 0; i < n_corr; ++i) {
                res.spline.samples[i].track_width =
                    corr_samples[i].left_half_width + corr_samples[i].right_half_width;
            }
            const double domain_len_m = utils::siValue(res.spline.total_arc_length);
            auto interp_width_at = [&](double s_m) noexcept -> utils::Length {
                if (res.spline.periodic && domain_len_m > 1.0e-6) {
                    s_m = std::fmod(s_m, domain_len_m);
                    if (s_m < 0.0) {
                        s_m += domain_len_m;
                    }
                } else {
                    s_m = std::clamp(s_m, 0.0, domain_len_m);
                }
                const auto it = std::ranges::lower_bound(
                    corr_samples,
                    s_m,
                    {},
                    [](const CorridorSamplePoint& p) { return utils::siValue(p.arc_length); }
                );
                if (it == corr_samples.begin()) {
                    return corr_samples.front().left_half_width +
                           corr_samples.front().right_half_width;
                }
                if (it == corr_samples.end()) {
                    return corr_samples.back().left_half_width +
                           corr_samples.back().right_half_width;
                }
                const size_t i1 = static_cast<size_t>(std::distance(corr_samples.begin(), it));
                const size_t i0 = i1 - 1;
                const double s0 = utils::siValue(corr_samples[i0].arc_length);
                const double s1 = utils::siValue(corr_samples[i1].arc_length);
                const double alpha = (s1 > s0 + 1.0e-9)
                    ? std::clamp((s_m - s0) / (s1 - s0), 0.0, 1.0)
                    : 0.0;
                const double w0 = utils::siValue(
                    corr_samples[i0].left_half_width + corr_samples[i0].right_half_width
                );
                const double w1 = utils::siValue(
                    corr_samples[i1].left_half_width + corr_samples[i1].right_half_width
                );
                return utils::length((1.0 - alpha) * w0 + alpha * w1);
            };
            for (CubicSplineSegment2d& seg : res.spline.segments) {
                seg.start_width = interp_width_at(utils::siValue(seg.arc_s0));
                seg.end_width = interp_width_at(utils::siValue(seg.arc_s0 + seg.arc_length));
            }
        }
    }

    size_t reclassified_count = 0;
    for (const BoundaryCone& bc : res.boundary_cones) {
        if (bc.color_reclassified) {
            ++reclassified_count;
        }
    }
    res.diagnostics.reclassified_cones_count = reclassified_count;
    res.diagnostics.left_boundary_cones_count = res.left_boundary.size();
    res.diagnostics.right_boundary_cones_count = res.right_boundary.size();
    res.diagnostics.boundary_outliers_rejected = res.outlier_cones.size();
    res.diagnostics.left_boundary_rms_residual = res.boundary_corridor.left_rms_residual;
    res.diagnostics.right_boundary_rms_residual = res.boundary_corridor.right_rms_residual;
    res.diagnostics.bridged_boundary_fraction = res.boundary_corridor.bridged_boundary_fraction;

    res.diagnostics.status = res.status;
    res.diagnostics.is_closed_loop = res.is_closed_loop;
    res.diagnostics.selected_waypoints_count = res.selected_waypoints.size();
    res.diagnostics.spline_arc_length = res.spline.total_arc_length;
    res.diagnostics.max_abs_curvature = res.spline.max_abs_curvature;
    res.diagnostics.rms_curvature = res.spline.rms_curvature;

    const auto t1 = std::chrono::steady_clock::now();
    res.diagnostics.compute_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();

    this->latest_result_ = res;
    return res;
}

} // namespace planning
