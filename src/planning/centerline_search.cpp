#include "planning/centerline_search.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <utility>
#include <vector>

#include "planning/centerline_scorer.hpp"
#include "planning/cross_track_gates.hpp"

namespace planning::detail {

namespace {

// Builds a trajectory-corridor-ordered sequence of OrientedGate indices when a vehicle trajectory is available,
// and extends forward through Delaunay-connected gates ahead of the current vehicle pose on partial laps.
[[nodiscard]] std::vector<size_t> build_trajectory_guided_gate_sequence(
    std::span<const OrientedGate> oriented_gates,
    std::span<const CrossTrackEdge> gates,
    std::span<const BoundaryCone> cones,
    std::span<const std::vector<size_t>> transitions,
    std::span<const geometry::Pose2d> single_lap_poses,
    std::span<const uint64_t> single_lap_frames,
    bool slam_lap_completed,
    const TrackReconstructorConfig& config
) {
    if (single_lap_poses.size() < 2 || oriented_gates.empty()) {
        return {};
    }

    // Precompute cumulative arc length along single_lap_poses.
    std::vector<double> pose_s(single_lap_poses.size(), 0.0);
    for (size_t i = 1; i < single_lap_poses.size(); ++i) {
        const Eigen::Vector2d p0 = utils::siValue(single_lap_poses[i - 1].translation);
        const Eigen::Vector2d p1 = utils::siValue(single_lap_poses[i].translation);
        pose_s[i] = pose_s[i - 1] + (p1 - p0).norm();
    }

    struct MatchedGate {
        size_t og_idx{0};
        size_t edge_idx{0};
        double station_s{0.0};
        double quality{0.0};
    };

    const double max_corridor_dist_m =
        std::max(1.5, utils::siValue(config.max_corridor_gate_distance));
    const size_t last_pose_idx = single_lap_poses.size() - 1;
    const Eigen::Vector2d last_t_w = utils::siValue(single_lap_poses[last_pose_idx].translation);
    const double last_yaw_rad = utils::siValue(single_lap_poses[last_pose_idx].yaw);
    const Eigen::Vector2d last_heading(std::cos(last_yaw_rad), std::sin(last_yaw_rad));
    const Eigen::Vector2d last_left_normal(-last_heading.y(), last_heading.x());

    std::vector<MatchedGate> matched;
    matched.reserve(gates.size());

    for (size_t e_idx = 0; e_idx < gates.size(); ++e_idx) {
        const Eigen::Vector2d mid = utils::siValue(gates[e_idx].midpoint);
        const Eigen::Vector2d pu = utils::siValue(gates[e_idx].pos_u);
        const Eigen::Vector2d pv = utils::siValue(gates[e_idx].pos_v);
        const BoundaryCone& cu = cones[gates[e_idx].cone_u];
        const BoundaryCone& cv = cones[gates[e_idx].cone_v];
        const uint64_t gate_created_frame = (cu.created_frame > 0 && cv.created_frame > 0)
            ? std::min(cu.created_frame, cv.created_frame)
            : std::max(cu.created_frame, cv.created_frame);
        const uint64_t lap1_max_frame = single_lap_frames.empty() ? 0 : single_lap_frames.back();

        double best_dist_sq = max_corridor_dist_m * max_corridor_dist_m;
        size_t best_pose_idx = single_lap_poses.size();

        for (size_t p_idx = 0; p_idx < single_lap_poses.size(); ++p_idx) {
            if (p_idx < single_lap_frames.size() &&
                single_lap_frames[p_idx] > 0 &&
                gate_created_frame > 0 &&
                gate_created_frame <= lap1_max_frame) {
                const uint64_t pf = single_lap_frames[p_idx];
                const uint64_t d_create = (pf > gate_created_frame)
                    ? (pf - gate_created_frame)
                    : (gate_created_frame - pf);
                if (d_create > config.max_cross_leg_frame_gap) {
                    continue;
                }
            }
            const Eigen::Vector2d t_w = utils::siValue(single_lap_poses[p_idx].translation);
            const double d_sq = (mid - t_w).squaredNorm();
            if (d_sq < best_dist_sq) {
                best_dist_sq = d_sq;
                best_pose_idx = p_idx;
            }
        }

        const CenterlineSearchHeuristicConfig& sh = config.search;
        // Also match gates visible ahead of the current vehicle pose on partial tracks.
        bool is_forward_lookahead = false;
        if (best_pose_idx >= single_lap_poses.size() && !slam_lap_completed) {
            const double max_lookahead_fwd_m = std::max(
                utils::siValue(sh.lookahead_min_forward_range),
                utils::siValue(config.max_local_extension_range)
            );
            const Eigen::Vector2d rel_last = mid - last_t_w;
            const double fwd_m = rel_last.dot(last_heading);
            const double lat_m = std::abs(rel_last.dot(last_left_normal));
            if (fwd_m >= 0.0 &&
                fwd_m <= max_lookahead_fwd_m &&
                lat_m <= utils::siValue(sh.lookahead_max_lateral_offset)) {
                best_pose_idx = last_pose_idx;
                is_forward_lookahead = true;
            }
        }

        if (best_pose_idx >= single_lap_poses.size()) {
            continue;
        }

        const double yaw_rad = utils::siValue(single_lap_poses[best_pose_idx].yaw);
        Eigen::Vector2d heading_dir(std::cos(yaw_rad), std::sin(yaw_rad));
        const Eigen::Vector2d t_w = utils::siValue(single_lap_poses[best_pose_idx].translation);

        // For gates ahead of the current pose around a bend, blend vehicle heading with chord direction.
        if (is_forward_lookahead ||
            (best_pose_idx == last_pose_idx &&
             (mid - t_w).dot(heading_dir) > utils::siValue(sh.lookahead_bend_blend_min_fwd))) {
            const Eigen::Vector2d chord = mid - t_w;
            const double chord_len = chord.norm();
            if (chord_len > 1.0) {
                const double w_h = sh.lookahead_heading_blend_weight;
                heading_dir = (w_h * heading_dir + (1.0 - w_h) * (chord / chord_len)).normalized();
            }
        }

        // Pick the orientation whose forward_normal aligns with heading_dir.
        const size_t og0 = 2 * e_idx;
        const size_t og1 = 2 * e_idx + 1;
        const double dot0 = oriented_gates[og0].forward_normal.dot(heading_dir);
        const size_t chosen_og = (dot0 >= 0.0) ? og0 : og1;
        const OrientedGate& og = oriented_gates[chosen_og];

        const BoundaryCone& left_bc = (og.left_cone == gates[e_idx].cone_u) ? cu : cv;
        const BoundaryCone& right_bc = (og.left_cone == gates[e_idx].cone_u) ? cv : cu;
        if (!is_forward_lookahead &&
            (left_bc.assigned_side == BoundarySide::Right ||
             right_bc.assigned_side == BoundarySide::Left)) {
            continue;
        }

        const double align = og.forward_normal.dot(heading_dir);
        const double min_align = is_forward_lookahead
            ? sh.lookahead_min_align_cos
            : std::cos(utils::siValue(config.max_gate_normal_misalignment));
        if (align < min_align) {
            continue;
        }

        // Verify that the left cone is on the left side and the right cone is on the right side of the trajectory corridor.
        const Eigen::Vector2d left_normal(-heading_dir.y(), heading_dir.x());
        const Eigen::Vector2d& p_left = (og.left_cone == gates[e_idx].cone_u) ? pu : pv;
        const Eigen::Vector2d& p_right = (og.left_cone == gates[e_idx].cone_u) ? pv : pu;
        const double min_lr_proj = is_forward_lookahead
            ? utils::siValue(sh.lookahead_min_lr_projection)
            : utils::siValue(sh.corridor_min_lr_projection);
        if ((p_left - p_right).dot(left_normal) < min_lr_proj) {
            continue;
        }
        if (!is_forward_lookahead) {
            const double y_left_m = (p_left - t_w).dot(left_normal);
            const double y_right_m = (p_right - t_w).dot(left_normal);
            const double mid_lat_m = (mid - t_w).dot(left_normal);
            const double max_intrusion = utils::siValue(sh.corridor_max_cone_intrusion);
            const double max_mid_lat = utils::siValue(sh.corridor_max_midpoint_lateral);
            if (y_left_m < -max_intrusion ||
                y_right_m > max_intrusion ||
                std::abs(mid_lat_m) > max_mid_lat) {
                continue;
            }
        } else if (og.color_score < sh.lookahead_min_color_score) {
            continue;
        }

        const double station = (best_pose_idx == last_pose_idx && (mid - t_w).dot(last_heading) > 0.0)
            ? (pose_s[last_pose_idx] + (mid - t_w).norm())
            : (pose_s[best_pose_idx] + (mid - t_w).dot(heading_dir));
        const double q = align * (0.5 * og.width_score + 0.5 * og.color_score);
        matched.push_back(MatchedGate{
            .og_idx = chosen_og,
            .edge_idx = e_idx,
            .station_s = station,
            .quality = q
        });
    }

    if (matched.empty()) {
        return {};
    }

    std::ranges::sort(matched, [](const MatchedGate& a, const MatchedGate& b) {
        return a.station_s < b.station_s;
    });

    // Greedily filter out redundant overlapping gates while never blocking forward station progress.
    std::vector<size_t> sequence;
    sequence.reserve(matched.size() + 8);
    const CenterlineSearchHeuristicConfig& sh = config.search;
    const double min_step_m = std::max(0.45, utils::siValue(config.min_gate_step_length));
    const double kink_ds_m = utils::siValue(sh.local_kink_window_ds);
    const double kink_dist_m = utils::siValue(sh.local_kink_window_dist);
    const double back_dot_m = utils::siValue(sh.backward_step_dot_threshold);
    const double crossover_dist_m = utils::siValue(sh.adjacent_crossover_max_dist);
    double last_station_s = -1.0e30;
    double last_quality = -1.0e30;

    for (const MatchedGate& mg : matched) {
        if (sequence.empty()) {
            sequence.push_back(mg.og_idx);
            last_station_s = mg.station_s;
            last_quality = mg.quality;
            continue;
        }
        const OrientedGate& prev_og = oriented_gates[sequence.back()];
        const OrientedGate& curr_og = oriented_gates[mg.og_idx];
        const Eigen::Vector2d delta = curr_og.midpoint_m - prev_og.midpoint_m;
        const double dist_m = delta.norm();
        const double ds = mg.station_s - last_station_s;

        if (dist_m < min_step_m || ds < min_step_m * sh.min_station_advance_ratio) {
            if (mg.quality > last_quality) {
                sequence.back() = mg.og_idx;
                last_station_s = mg.station_s;
                last_quality = mg.quality;
            }
            continue;
        }
        // Only reject local backward jitter or sharp kinks within a short station window;
        // never block forward station progress around tight hairpins or across sparse-cone gaps.
        if (ds < kink_ds_m && dist_m < kink_dist_m) {
            if (delta.dot(prev_og.forward_normal) < back_dot_m ||
                delta.dot(curr_og.forward_normal) < back_dot_m) {
                continue;
            }
            if (sequence.size() >= 2) {
                const Eigen::Vector2d prev_step =
                    (prev_og.midpoint_m -
                     oriented_gates[sequence[sequence.size() - 2]].midpoint_m).normalized();
                const Eigen::Vector2d curr_step = delta / dist_m;
                if (prev_step.dot(curr_step) < sh.sharp_kink_min_cos) {
                    continue;
                }
            }
        }
        // Avoid left/right cross-over on adjacent gates.
        if (dist_m < crossover_dist_m &&
            (prev_og.left_cone == curr_og.right_cone || prev_og.right_cone == curr_og.left_cone)) {
            continue;
        }
        sequence.push_back(mg.og_idx);
        last_station_s = mg.station_s;
        last_quality = mg.quality;
    }

    // Extend forward from sequence.back() along Delaunay transitions for gates curving ahead of the vehicle.
    if (!slam_lap_completed && !sequence.empty()) {
        const double min_ahead_m = utils::siValue(sh.forward_ext_min_ahead_dot);
        for (size_t fwd_step = 0; fwd_step < sh.max_forward_delaunay_steps; ++fwd_step) {
            const size_t tail_og = sequence.back();
            std::optional<size_t> best_next_og;
            for (size_t cand_og_idx : transitions[tail_og]) {
                const OrientedGate& cand_og = oriented_gates[cand_og_idx];
                bool already_used = false;
                for (size_t existing_og : sequence) {
                    const OrientedGate& ex = oriented_gates[existing_og];
                    if (ex.gate_idx == cand_og.gate_idx ||
                        ex.left_cone == cand_og.right_cone ||
                        ex.right_cone == cand_og.left_cone ||
                        (ex.left_cone == cand_og.left_cone && ex.right_cone == cand_og.right_cone)) {
                        already_used = true;
                        break;
                    }
                }
                if (already_used) {
                    continue;
                }
                // Ensure the gate is ahead of the vehicle and continues smoothly along the previous step tangent.
                if ((cand_og.midpoint_m - last_t_w).dot(last_heading) < min_ahead_m) {
                    continue;
                }
                if (sequence.size() >= 2) {
                    const Eigen::Vector2d prev_step =
                        (oriented_gates[tail_og].midpoint_m -
                         oriented_gates[sequence[sequence.size() - 2]].midpoint_m).normalized();
                    const Eigen::Vector2d curr_step =
                        (cand_og.midpoint_m - oriented_gates[tail_og].midpoint_m).normalized();
                    if (prev_step.dot(curr_step) < sh.forward_ext_min_smooth_cos) {
                        continue;
                    }
                }
                best_next_og = cand_og_idx;
                break;
            }
            if (!best_next_og.has_value()) {
                break;
            }
            sequence.push_back(*best_next_og);
        }
    }

    // When a full lap is completed, trim any trailing gates that have wrapped past the first gate.
    const double trim_max_gap_m = utils::siValue(sh.closed_lap_trim_max_gap);
    const double trim_dot_m = utils::siValue(sh.closed_lap_trim_dot_threshold);
    while (slam_lap_completed && sequence.size() > config.min_closed_loop_gates) {
        const OrientedGate& g_start = oriented_gates[sequence.front()];
        const OrientedGate& g_end = oriented_gates[sequence.back()];
        const Eigen::Vector2d diff = g_start.midpoint_m - g_end.midpoint_m;
        const double gap_m = diff.norm();
        if (gap_m <= trim_max_gap_m && diff.dot(g_start.forward_normal) < trim_dot_m) {
            sequence.pop_back();
        } else {
            break;
        }
    }

    return sequence;
}

} // namespace

SingleLapTrajectory extract_single_lap_trajectory_poses(
    std::span<const TrajectoryPose> trajectory,
    const LapContext& lap,
    const TrackReconstructorConfig& config
) {
    SingleLapTrajectory out;
    if (trajectory.empty()) {
        return out;
    }

    const std::optional<uint64_t> lap1_end_frame = lap.first_lap_completion_frame;

    out.poses.reserve(trajectory.size());
    out.frames.reserve(trajectory.size());
    const Eigen::Vector2d start_xy = utils::siValue(trajectory.front().world_from_vehicle.translation);
    const double start_yaw = utils::siValue(trajectory.front().world_from_vehicle.yaw);
    const Eigen::Vector2d start_dir(std::cos(start_yaw), std::sin(start_yaw));
    double cum_arc_m = 0.0;
    double max_excursion_m = 0.0;
    const double min_lap_arc_m = utils::siValue(config.min_closed_loop_arc_length);
    const double min_excursion_m = utils::siValue(config.min_closed_loop_excursion);

    for (size_t i = 0; i < trajectory.size(); ++i) {
        const TrajectoryPose& node = trajectory[i];
        out.poses.push_back(node.world_from_vehicle);
        out.frames.push_back(node.frame_index.value);

        if (lap1_end_frame.has_value() && node.frame_index.value >= *lap1_end_frame) {
            break;
        }

        const Eigen::Vector2d xy = utils::siValue(node.world_from_vehicle.translation);
        if (i > 0) {
            const Eigen::Vector2d prev_xy =
                utils::siValue(trajectory[i - 1].world_from_vehicle.translation);
            cum_arc_m += (xy - prev_xy).norm();
        }
        const double exc_m = (xy - start_xy).norm();
        max_excursion_m = std::max(max_excursion_m, exc_m);

        // Stop as soon as the vehicle returns to and crosses the start line after a full lap excursion.
        if (cum_arc_m >= min_lap_arc_m &&
            max_excursion_m >= min_excursion_m &&
            exc_m <= 5.5 &&
            (xy - start_xy).dot(start_dir) >= -0.20) {
            break;
        }
    }
    return out;
}

std::vector<CenterlineCandidate> generate_centerline_candidates(
    const DelaunayMesh& mesh,
    std::span<const CrossTrackEdge> gates,
    std::span<const BoundaryCone> cones,
    std::span<const Eigen::Vector2d> cone_coords_m,
    std::span<const geometry::Pose2d> single_lap_poses,
    std::span<const uint64_t> single_lap_frames,
    bool slam_lap_completed,
    const TrackReconstructorConfig& config
) {
    if (gates.empty()) {
        return {};
    }

    const std::vector<OrientedGate> oriented_gates = build_oriented_gates(gates);
    const std::vector<std::vector<size_t>> transitions =
        build_gate_transition_graph(mesh, gates, oriented_gates, cone_coords_m, config);

    const size_t n_og = oriented_gates.size();
    const double min_turn_cos = std::cos(utils::siValue(config.max_step_heading_change));

    // Select seed OrientedGates near the start pose (or highest-scoring gates when no trajectory is provided).
    Eigen::Vector2d ref_start_pos(0.0, 0.0);
    Eigen::Vector2d ref_start_dir(1.0, 0.0);
    if (!single_lap_poses.empty()) {
        ref_start_pos = utils::siValue(single_lap_poses.front().translation);
        const double yaw0 = utils::siValue(single_lap_poses.front().yaw);
        ref_start_dir = Eigen::Vector2d(std::cos(yaw0), std::sin(yaw0));
    } else if (!cones.empty()) {
        double best_seed_val = -1.0e30;
        for (const OrientedGate& og : oriented_gates) {
            const double origin_dist = og.midpoint_m.norm();
            const double forward_bias = (og.forward_normal.x() >= -0.2) ? 0.3 : 0.0;
            const double val =
                og.color_score + og.width_score + forward_bias - 0.08 * origin_dist;
            if (val > best_seed_val) {
                best_seed_val = val;
                ref_start_pos = og.midpoint_m;
                ref_start_dir = og.forward_normal;
            }
        }
    }

    const CenterlineSearchHeuristicConfig& sh = config.search;
    const double seed_max_dist_m = utils::siValue(sh.seed_max_start_distance);
    struct SeedRank {
        size_t og_idx{0};
        double rank_score{0.0};
    };
    std::vector<SeedRank> seed_ranks;
    seed_ranks.reserve(n_og);
    for (size_t i = 0; i < n_og; ++i) {
        const OrientedGate& og = oriented_gates[i];
        const double dist_start = (og.midpoint_m - ref_start_pos).norm();
        const double dir_align = og.forward_normal.dot(ref_start_dir);
        if (dist_start <= seed_max_dist_m && dir_align >= sh.seed_min_dir_align) {
            seed_ranks.push_back(SeedRank{
                .og_idx = i,
                .rank_score =
                    sh.seed_color_weight * og.color_score +
                    sh.seed_width_weight * og.width_score +
                    sh.seed_align_weight * dir_align -
                    sh.seed_distance_penalty_per_m * dist_start
            });
        }
    }
    if (seed_ranks.empty()) {
        for (size_t i = 0; i < n_og; ++i) {
            const OrientedGate& og = oriented_gates[i];
            seed_ranks.push_back(SeedRank{
                .og_idx = i,
                .rank_score = 0.5 * og.color_score + 0.5 * og.width_score
            });
        }
    }
    std::ranges::sort(seed_ranks, [](const SeedRank& a, const SeedRank& b) {
        return a.rank_score > b.rank_score;
    });

    const size_t active_beam_width =
        (single_lap_poses.size() >= sh.reduced_beam_pose_threshold)
            ? std::min<size_t>(sh.reduced_beam_width, config.beam_width)
            : config.beam_width;
    const size_t num_seeds = std::min<size_t>(active_beam_width, seed_ranks.size());
    struct BeamState {
        std::vector<size_t> path{};
        double score{0.0};
        bool finished{false};
        bool closed_loop{false};
    };

    std::vector<BeamState> beam;
    beam.reserve(active_beam_width * 2);
    for (size_t s = 0; s < num_seeds; ++s) {
        const size_t og_idx = seed_ranks[s].og_idx;
        const OrientedGate& og = oriented_gates[og_idx];
        BeamState st;
        st.path = {og_idx};
        st.score = 0.5 * (og.color_score + og.width_score);
        beam.push_back(std::move(st));
    }

    const size_t max_steps = std::min<size_t>(gates.size(), sh.max_beam_depth);
    for (size_t step = 0; step < max_steps; ++step) {
        std::vector<BeamState> next_beam;
        next_beam.reserve(beam.size() * 4);
        bool any_expanded = false;

        for (const BeamState& st : beam) {
            if (st.finished) {
                next_beam.push_back(st);
                continue;
            }

            const size_t tail_og = st.path.back();
            const size_t head_og = st.path.front();
            bool expanded_this = false;

            for (size_t next_og : transitions[tail_og]) {
                if (next_og == head_og && st.path.size() >= config.min_closed_loop_gates) {
                    if (verify_closed_loop_gate_sequence(
                            st.path,
                            oriented_gates,
                            slam_lap_completed,
                            !single_lap_poses.empty(),
                            config
                        )) {
                        BeamState closed_st = st;
                        closed_st.finished = true;
                        closed_st.closed_loop = true;
                        closed_st.score = score_oriented_gate_sequence(
                            closed_st.path,
                            oriented_gates,
                            cone_coords_m,
                            true,
                            config
                        ).total_score;
                        next_beam.push_back(std::move(closed_st));
                        expanded_this = true;
                        any_expanded = true;
                    }
                    continue;
                }

                const OrientedGate& cand_og = oriented_gates[next_og];
                bool edge_used = false;
                bool left_used = false;
                bool right_used = false;
                for (size_t prev_og_idx : st.path) {
                    const OrientedGate& prev_og = oriented_gates[prev_og_idx];
                    if (prev_og.gate_idx == cand_og.gate_idx) {
                        edge_used = true;
                        break;
                    }
                    if (prev_og.left_cone == cand_og.left_cone) {
                        left_used = true;
                    }
                    if (prev_og.right_cone == cand_og.right_cone) {
                        right_used = true;
                    }
                }
                if (edge_used || (left_used && right_used)) {
                    continue;
                }

                // Prevent turning sharply backward relative to the previous step.
                if (st.path.size() >= 2) {
                    const Eigen::Vector2d prev_step =
                        (oriented_gates[tail_og].midpoint_m -
                         oriented_gates[st.path[st.path.size() - 2]].midpoint_m).normalized();
                    const Eigen::Vector2d curr_step =
                        (cand_og.midpoint_m - oriented_gates[tail_og].midpoint_m).normalized();
                    if (prev_step.dot(curr_step) < min_turn_cos) {
                        continue;
                    }
                }

                BeamState child = st;
                child.path.push_back(next_og);
                child.score = score_oriented_gate_sequence(
                    child.path,
                    oriented_gates,
                    cone_coords_m,
                    false,
                    config
                ).total_score;
                next_beam.push_back(std::move(child));
                expanded_this = true;
                any_expanded = true;
            }

            if (!expanded_this) {
                BeamState finished_st = st;
                finished_st.finished = true;
                finished_st.closed_loop = verify_closed_loop_gate_sequence(
                    finished_st.path,
                    oriented_gates,
                    slam_lap_completed,
                    !single_lap_poses.empty(),
                    config
                );
                finished_st.score = score_oriented_gate_sequence(
                    finished_st.path,
                    oriented_gates,
                    cone_coords_m,
                    finished_st.closed_loop,
                    config
                ).total_score;
                next_beam.push_back(std::move(finished_st));
            }
        }

        std::ranges::sort(next_beam, [](const BeamState& a, const BeamState& b) {
            return a.score > b.score;
        });
        if (next_beam.size() > active_beam_width) {
            next_beam.resize(active_beam_width);
        }
        beam = std::move(next_beam);
        if (!any_expanded) {
            break;
        }
    }

    std::vector<CenterlineCandidate> candidates;
    candidates.reserve(beam.size() + 1);

    // If a vehicle trajectory is available, also evaluate the trajectory-guided gate sequence.
    double traj_cand_arc_m = 0.0;
    if (!single_lap_poses.empty()) {
        const std::vector<size_t> traj_seq = build_trajectory_guided_gate_sequence(
            oriented_gates,
            gates,
            cones,
            transitions,
            single_lap_poses,
            single_lap_frames,
            slam_lap_completed,
            config
        );
        if (traj_seq.size() >= 2) {
            const bool is_closed = verify_closed_loop_gate_sequence(
                traj_seq,
                oriented_gates,
                slam_lap_completed,
                true,
                config
            );
            CenterlineCandidate traj_cand = build_candidate_from_oriented_gates(
                traj_seq,
                oriented_gates,
                gates,
                cone_coords_m,
                is_closed,
                config
            );
            traj_cand_arc_m = utils::siValue(traj_cand.arc_length);
            traj_cand.score.geometry_score = std::min(
                1.0,
                traj_cand.score.geometry_score + config.scoring.trajectory_candidate_geom_bonus
            );
            traj_cand.score.total_score += config.scoring.trajectory_candidate_total_bonus;
            candidates.push_back(std::move(traj_cand));
        }
    }

    double best_cand_arc_m = traj_cand_arc_m;
    for (const BeamState& st : beam) {
        const bool is_closed = st.closed_loop || verify_closed_loop_gate_sequence(
            st.path,
            oriented_gates,
            slam_lap_completed,
            !single_lap_poses.empty(),
            config
        );
        CenterlineCandidate beam_cand = build_candidate_from_oriented_gates(
            st.path,
            oriented_gates,
            gates,
            cone_coords_m,
            is_closed,
            config
        );
        best_cand_arc_m = std::max(best_cand_arc_m, utils::siValue(beam_cand.arc_length));
        candidates.push_back(std::move(beam_cand));
    }

    if (best_cand_arc_m > 1.0) {
        const double min_rel_cov = std::clamp(config.scoring.min_relative_coverage_scale, 0.01, 1.0);
        for (CenterlineCandidate& cand : candidates) {
            const double rel_coverage = std::clamp(
                utils::siValue(cand.arc_length) / best_cand_arc_m,
                min_rel_cov,
                1.0
            );
            cand.score.total_score *= rel_coverage;
        }
    }

    std::ranges::sort(
        candidates,
        [](const CenterlineCandidate& a, const CenterlineCandidate& b) {
            return a.score.total_score > b.score.total_score;
        }
    );
    if (candidates.size() > config.max_candidate_paths) {
        candidates.resize(config.max_candidate_paths);
    }

    return candidates;
}

} // namespace planning::detail
