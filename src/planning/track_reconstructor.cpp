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

    const bool cold_start = (confirmed_global_count < 4);
    const uint32_t min_hits = cold_start
        ? 1u
        : std::max(1u, config.min_local_hits_for_extension);
    const geometry::Pose2d pose = current_pose.has_value()
        ? *current_pose
        : (trajectory.empty()
            ? geometry::Pose2d::identity()
            : trajectory.back().world_from_vehicle);
    const uint64_t current_frame = trajectory.empty() ? 0 : trajectory.back().frame_index;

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
        const double x_v = utils::siValue(utils::x(track.position));
        const double range_m = utils::siValue(utils::norm(track.position));
        if (x_v < min_x_m || range_m > max_range_m) {
            continue;
        }

        const utils::Position2d world_pos = pose.transform_point(track.position);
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
        ephemeral.status = mapping::LandmarkStatus::Confirmed;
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

    // Update cone boundary side classifications from the ordered cross-track gates and centerline geometry.
    auto find_boundary_cone = [&](utils::LandmarkId id) -> BoundaryCone* {
        for (BoundaryCone& bc : res.boundary_cones) {
            if (bc.landmark_id == id) {
                return &bc;
            }
        }
        return nullptr;
    };

    for (const CenterlineWaypoint& wp : raw_waypoints) {
        if (wp.left_landmark_id.has_value()) {
            if (BoundaryCone* bc = find_boundary_cone(*wp.left_landmark_id);
                bc != nullptr && bc->assigned_side == BoundarySide::Unknown) {
                bc->assigned_side = BoundarySide::Left;
                bc->left_probability = std::max(bc->left_probability, 0.78);
                bc->right_probability = 1.0 - bc->left_probability;
                bc->color_reclassified =
                    detail::does_raw_color_conflict_with_side(bc->raw_color, BoundarySide::Left);
            }
        }
        if (wp.right_landmark_id.has_value()) {
            if (BoundaryCone* bc = find_boundary_cone(*wp.right_landmark_id);
                bc != nullptr && bc->assigned_side == BoundarySide::Unknown) {
                bc->assigned_side = BoundarySide::Right;
                bc->right_probability = std::max(bc->right_probability, 0.78);
                bc->left_probability = 1.0 - bc->right_probability;
                bc->color_reclassified =
                    detail::does_raw_color_conflict_with_side(bc->raw_color, BoundarySide::Right);
            }
        }
    }

    // Project all boundary cones onto the reconstructed centerline corridor so every mapped cone
    // along the left and right rails is included in monotonic arc-length order.
    const size_t n_raw = raw_waypoints.size();
    const size_t n_raw_segs = res.is_closed_loop ? n_raw : (n_raw - 1);
    std::vector<double> raw_cum_s(n_raw + 1, 0.0);
    std::vector<uint64_t> raw_wp_frame(n_raw, 0);
    uint64_t max_raw_wp_frame = 0;
    for (size_t k = 0; k < n_raw; ++k) {
        uint64_t f_est = 0;
        if (raw_waypoints[k].left_landmark_id.has_value()) {
            if (const BoundaryCone* bc = find_boundary_cone(*raw_waypoints[k].left_landmark_id)) {
                f_est = bc->created_frame;
            }
        }
        if (raw_waypoints[k].right_landmark_id.has_value()) {
            if (const BoundaryCone* bc = find_boundary_cone(*raw_waypoints[k].right_landmark_id)) {
                f_est = (f_est > 0 && bc->created_frame > 0)
                    ? std::min(f_est, bc->created_frame)
                    : std::max(f_est, bc->created_frame);
            }
        }
        raw_wp_frame[k] = f_est;
        max_raw_wp_frame = std::max(max_raw_wp_frame, f_est);
    }
    for (size_t k = 0; k < n_raw_segs; ++k) {
        const Eigen::Vector2d a = utils::siValue(raw_waypoints[k].position);
        const Eigen::Vector2d b = utils::siValue(raw_waypoints[(k + 1) % n_raw].position);
        raw_cum_s[k + 1] = raw_cum_s[k] + (b - a).norm();
    }

    struct OrderedBoundaryCone {
        double station_s{0.0};
        BoundaryCone cone{};
    };
    std::vector<OrderedBoundaryCone> ordered_left;
    std::vector<OrderedBoundaryCone> ordered_right;
    ordered_left.reserve(res.boundary_cones.size());
    ordered_right.reserve(res.boundary_cones.size());

    const double max_corridor_half_w = std::max(3.8, 0.95 * utils::siValue(nominal_width));

    for (BoundaryCone& bc : res.boundary_cones) {
        const Eigen::Vector2d p_c = utils::siValue(bc.position);
        double best_dist_m = 1.0e30;
        double best_station_s = 0.0;
        double best_signed_lat = 0.0;
        bool valid_proj = false;

        for (size_t k = 0; k < n_raw_segs; ++k) {
            if (bc.created_frame > 0 && bc.created_frame <= max_raw_wp_frame) {
                const uint64_t seg_f = (raw_wp_frame[k] > 0)
                    ? raw_wp_frame[k]
                    : raw_wp_frame[(k + 1) % n_raw];
                if (seg_f > 0) {
                    const uint64_t d_create = (seg_f > bc.created_frame)
                        ? (seg_f - bc.created_frame)
                        : (bc.created_frame - seg_f);
                    const bool closing_seam = res.is_closed_loop && (k + 1 == n_raw_segs) &&
                        (bc.created_frame <= this->config_.max_cross_leg_frame_gap ||
                         bc.created_frame + this->config_.max_cross_leg_frame_gap >= max_raw_wp_frame);
                    if (d_create > this->config_.max_segment_projection_frame_gap && !closing_seam) {
                        continue;
                    }
                }
            }
            const Eigen::Vector2d a = utils::siValue(raw_waypoints[k].position);
            const Eigen::Vector2d b = utils::siValue(raw_waypoints[(k + 1) % n_raw].position);
            const Eigen::Vector2d ab = b - a;
            const double len = ab.norm();
            if (len <= 1.0e-4) {
                continue;
            }
            const double t = (p_c - a).dot(ab) / (len * len);
            if (!res.is_closed_loop && k == 0 && t < -0.25) {
                continue;
            }
            if (!res.is_closed_loop && k + 1 == n_raw_segs && t > 1.15) {
                continue;
            }
            const double clamped_t = std::clamp(t, 0.0, 1.0);
            const Eigen::Vector2d proj = a + clamped_t * ab;
            const double dist = (p_c - proj).norm();
            if (dist < best_dist_m) {
                best_dist_m = dist;
                Eigen::Vector2d tan_dir = ab / len;
                if (t < 0.0 && (res.is_closed_loop || k > 0)) {
                    const size_t prev_k = (k + n_raw_segs - 1) % n_raw_segs;
                    const Eigen::Vector2d prev_ab =
                        a - utils::siValue(raw_waypoints[prev_k].position);
                    const double prev_len = prev_ab.norm();
                    if (prev_len > 1.0e-4) {
                        const Eigen::Vector2d avg_tan = tan_dir + (prev_ab / prev_len);
                        if (avg_tan.norm() > 1.0e-4) {
                            tan_dir = avg_tan.normalized();
                        }
                    }
                    const double along = std::clamp((p_c - proj).dot(tan_dir), -0.45 * len, 0.45 * len);
                    best_station_s = raw_cum_s[k] + along;
                } else if (t > 1.0 && (res.is_closed_loop || k + 1 < n_raw_segs)) {
                    const size_t next_k = (k + 1) % n_raw_segs;
                    const Eigen::Vector2d next_ab =
                        utils::siValue(raw_waypoints[(next_k + 1) % n_raw].position) - b;
                    const double next_len = next_ab.norm();
                    if (next_len > 1.0e-4) {
                        const Eigen::Vector2d avg_tan = tan_dir + (next_ab / next_len);
                        if (avg_tan.norm() > 1.0e-4) {
                            tan_dir = avg_tan.normalized();
                        }
                    }
                    const double along = std::clamp((p_c - proj).dot(tan_dir), -0.45 * len, 0.45 * len);
                    best_station_s = raw_cum_s[k + 1] + along;
                } else {
                    best_station_s = raw_cum_s[k] + clamped_t * len;
                }
                const Eigen::Vector2d left_normal(-tan_dir.y(), tan_dir.x());
                best_signed_lat = (p_c - proj).dot(left_normal);
                valid_proj = true;
            }
        }

        if (!valid_proj || best_dist_m > max_corridor_half_w || best_dist_m < 0.35) {
            continue;
        }

        if (bc.assigned_side == BoundarySide::Unknown) {
            bc.assigned_side = (best_signed_lat >= 0.0)
                ? BoundarySide::Left
                : BoundarySide::Right;
            if (bc.assigned_side == BoundarySide::Left) {
                bc.left_probability = std::max(bc.left_probability, 0.72);
                bc.right_probability = 1.0 - bc.left_probability;
            } else {
                bc.right_probability = std::max(bc.right_probability, 0.72);
                bc.left_probability = 1.0 - bc.right_probability;
            }
            bc.color_reclassified =
                detail::does_raw_color_conflict_with_side(bc.raw_color, bc.assigned_side);
        }

        if (bc.assigned_side == BoundarySide::Left && best_signed_lat >= 0.15) {
            ordered_left.push_back(OrderedBoundaryCone{
                .station_s = best_station_s,
                .cone = bc
            });
        } else if (bc.assigned_side == BoundarySide::Right && best_signed_lat <= -0.15) {
            ordered_right.push_back(OrderedBoundaryCone{
                .station_s = best_station_s,
                .cone = bc
            });
        }
    }

    std::ranges::sort(ordered_left, [](const OrderedBoundaryCone& a, const OrderedBoundaryCone& b) {
        return a.station_s < b.station_s;
    });
    std::ranges::sort(ordered_right, [](const OrderedBoundaryCone& a, const OrderedBoundaryCone& b) {
        return a.station_s < b.station_s;
    });

    auto append_clean_rail = [](const std::vector<OrderedBoundaryCone>& ordered,
                                std::vector<BoundaryCone>& out_rail) {
        out_rail.reserve(ordered.size());
        for (size_t i = 0; i < ordered.size(); ++i) {
            const BoundaryCone& cand = ordered[i].cone;
            if (cand.color_reclassified) {
                bool near_consistent_cone = false;
                for (size_t j = 0; j < ordered.size(); ++j) {
                    if (i == j || ordered[j].cone.color_reclassified) {
                        continue;
                    }
                    if (utils::siValue(utils::distance(cand.position, ordered[j].cone.position)) < 1.2) {
                        near_consistent_cone = true;
                        break;
                    }
                }
                if (near_consistent_cone) {
                    continue;
                }
            }
            out_rail.push_back(cand);
        }
    };
    append_clean_rail(ordered_left, res.left_boundary);
    append_clean_rail(ordered_right, res.right_boundary);

    size_t reclassified_count = 0;
    for (const BoundaryCone& bc : res.boundary_cones) {
        if (bc.color_reclassified) {
            ++reclassified_count;
        }
    }
    res.diagnostics.reclassified_cones_count = reclassified_count;
    res.diagnostics.left_boundary_cones_count = res.left_boundary.size();
    res.diagnostics.right_boundary_cones_count = res.right_boundary.size();

    // 6. Relax staggered midpoints and fit nonperiodic (partial track) or periodic (closed track) cubic spline.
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
