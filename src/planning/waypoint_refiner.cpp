#include "planning/waypoint_refiner.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <unordered_set>
#include <utility>

#include <Eigen/Core>

namespace planning::detail {

size_t insert_virtual_bridges_for_unmatched_cones(
    std::vector<CenterlineWaypoint>& waypoints,
    std::span<const BoundaryCone> cones,
    std::span<const geometry::Pose2d> single_lap_poses,
    utils::Length nominal_width,
    bool is_closed_loop,
    const TrackReconstructorConfig& config
) {
    if (waypoints.size() < 2) {
        return 0;
    }

    std::unordered_set<utils::LandmarkId> matched_ids;
    matched_ids.reserve(cones.size());
    for (const CenterlineWaypoint& wp : waypoints) {
        if (wp.left_landmark_id.has_value()) {
            matched_ids.insert(*wp.left_landmark_id);
        }
        if (wp.right_landmark_id.has_value()) {
            matched_ids.insert(*wp.right_landmark_id);
        }
    }

    const double half_w_m = 0.5 * utils::siValue(nominal_width);
    size_t bridged_count = 0;

    // 1. Interior single-rail gaps: group unmatched cones by their closest segment $[k, k + 1]$,
    // sort them by longitudinal parameter $t \in [0.12, 0.88]$, and insert from back to front.
    const size_t n_wp = waypoints.size();
    const size_t n_segs = is_closed_loop ? n_wp : (n_wp - 1);
    std::vector<uint64_t> wp_frames(n_wp, 0);
    uint64_t max_wp_frame = 0;
    for (size_t k = 0; k < n_wp; ++k) {
        for (const BoundaryCone& bc : cones) {
            if (waypoints[k].left_landmark_id == bc.landmark_id ||
                waypoints[k].right_landmark_id == bc.landmark_id) {
                wp_frames[k] = (wp_frames[k] > 0 && bc.created_frame > 0)
                    ? std::min(wp_frames[k], bc.created_frame)
                    : std::max(wp_frames[k], bc.created_frame);
            }
        }
        max_wp_frame = std::max(max_wp_frame, wp_frames[k]);
    }

    struct SegmentInsertion {
        double proj_t{0.0};
        CenterlineWaypoint waypoint{};
    };
    std::vector<std::vector<SegmentInsertion>> per_seg_insertions(n_segs);

    for (const BoundaryCone& cone : cones) {
        if (matched_ids.contains(cone.landmark_id) ||
            cone.assigned_side == BoundarySide::Unknown) {
            continue;
        }

        const Eigen::Vector2d p_c = utils::siValue(cone.position);

        double best_dist_m = 1.0e30;
        size_t best_seg = n_segs;
        double best_proj_t = 0.5;
        Eigen::Vector2d best_tangent = Eigen::Vector2d::UnitX();

        for (size_t k = 0; k < n_segs; ++k) {
            if (cone.created_frame > 0 && cone.created_frame <= max_wp_frame) {
                const uint64_t seg_f = (wp_frames[k] > 0) ? wp_frames[k] : wp_frames[(k + 1) % n_wp];
                if (seg_f > 0) {
                    const uint64_t d_create = (seg_f > cone.created_frame)
                        ? (seg_f - cone.created_frame)
                        : (cone.created_frame - seg_f);
                    const bool closing_seam = is_closed_loop && (k + 1 == n_segs) &&
                        (cone.created_frame <= config.max_cross_leg_frame_gap ||
                         cone.created_frame + config.max_cross_leg_frame_gap >= max_wp_frame);
                    if (d_create > config.max_segment_projection_frame_gap && !closing_seam) {
                        continue;
                    }
                }
            }
            const Eigen::Vector2d a = utils::siValue(waypoints[k].position);
            const Eigen::Vector2d b = utils::siValue(waypoints[(k + 1) % n_wp].position);
            const Eigen::Vector2d ab = b - a;
            const double len = ab.norm();
            if (len <= 1.0e-4) {
                continue;
            }
            const double t = (p_c - a).dot(ab) / (len * len);
            const double clamped_t = std::clamp(t, -0.25, 1.25);
            const Eigen::Vector2d closest = a + clamped_t * ab;
            const double dist = (p_c - closest).norm();
            if (dist < best_dist_m) {
                best_dist_m = dist;
                best_seg = k;
                best_proj_t = t;
                best_tangent = ab / len;
            }
        }

        const VirtualBridgeConfig& vb = config.virtual_bridge;
        if (best_seg >= n_segs ||
            best_dist_m > utils::siValue(vb.max_cone_dist) ||
            best_dist_m < utils::siValue(vb.min_cone_dist)) {
            continue;
        }

        const size_t next_wp_idx = (best_seg + 1) % n_wp;
        const Eigen::Vector2d a = utils::siValue(waypoints[best_seg].position);
        const Eigen::Vector2d b = utils::siValue(waypoints[next_wp_idx].position);
        const double seg_len_m = (b - a).norm();
        // Only insert interior virtual bridges across genuine missing-cone gaps (not normal 2.2-3.5m gate spacing),
        // and offset inward using the locally interpolated gate width so bridges never introduce lateral steps.
        const double min_gap_to_bridge_m = std::max(
            utils::siValue(vb.min_gap_length_floor),
            vb.min_gap_width_multiplier * utils::siValue(nominal_width)
        );
        if (best_proj_t >= vb.interior_proj_t_min &&
            best_proj_t <= vb.interior_proj_t_max &&
            seg_len_m >= min_gap_to_bridge_m) {
            const Eigen::Vector2d left_normal(-best_tangent.y(), best_tangent.x());
            const double signed_lat_m = (p_c - a).dot(left_normal);
            const bool is_left = (signed_lat_m >= 0.0);
            const BoundarySide geom_side = is_left ? BoundarySide::Left : BoundarySide::Right;
            if (cone.assigned_side != geom_side) {
                continue;
            }
            const double clamped_t = std::clamp(best_proj_t, 0.15, 0.85);
            const double w_a = utils::siValue(waypoints[best_seg].track_width);
            const double w_b = utils::siValue(waypoints[next_wp_idx].track_width);
            const double local_w_m = (w_a > 0.5 && w_b > 0.5)
                ? ((1.0 - clamped_t) * w_a + clamped_t * w_b)
                : utils::siValue(nominal_width);
            const double local_half_w_m = 0.5 * local_w_m;
            const Eigen::Vector2d inward_offset = is_left
                ? (-local_half_w_m * left_normal)
                : ( local_half_w_m * left_normal);
            const double w_inward = vb.inward_offset_blend_weight;
            const Eigen::Vector2d virt_mid =
                w_inward * (p_c + inward_offset) +
                (1.0 - w_inward) * (a + clamped_t * (b - a));

            CenterlineWaypoint virt_wp{
                .position = utils::pos2d(virt_mid),
                .track_width = utils::length(local_w_m),
                .left_landmark_id = is_left ? std::optional(cone.landmark_id) : std::nullopt,
                .right_landmark_id = is_left ? std::nullopt : std::optional(cone.landmark_id),
                .left_cone_position = is_left ? std::optional(cone.position) : std::nullopt,
                .right_cone_position = is_left ? std::nullopt : std::optional(cone.position),
                .is_virtual_bridge = true
            };
            per_seg_insertions[best_seg].push_back(SegmentInsertion{
                .proj_t = best_proj_t,
                .waypoint = std::move(virt_wp)
            });
            matched_ids.insert(cone.landmark_id);
            ++bridged_count;
        }
    }

    for (size_t seg_rev = n_segs; seg_rev > 0; --seg_rev) {
        const size_t k = seg_rev - 1;
        auto& ins = per_seg_insertions[k];
        if (ins.empty()) {
            continue;
        }
        std::ranges::sort(ins, [](const SegmentInsertion& lhs, const SegmentInsertion& rhs) {
            return lhs.proj_t < rhs.proj_t;
        });

        const Eigen::Vector2d a = utils::siValue(waypoints[k].position);
        const Eigen::Vector2d b = utils::siValue(waypoints[(k + 1) % n_wp].position);
        const double seg_len_m = (b - a).norm();

        const double merge_spacing_m = utils::siValue(config.virtual_bridge.merge_spacing);
        std::vector<SegmentInsertion> merged;
        merged.reserve(ins.size());
        for (const SegmentInsertion& item : ins) {
            if (!merged.empty() &&
                (item.proj_t - merged.back().proj_t) * seg_len_m < merge_spacing_m) {
                CenterlineWaypoint& prev_wp = merged.back().waypoint;
                const Eigen::Vector2d avg_pos = 0.5 * (
                    utils::siValue(prev_wp.position) +
                    utils::siValue(item.waypoint.position)
                );
                prev_wp.position = utils::pos2d(avg_pos);
                if (!prev_wp.left_landmark_id.has_value()) {
                    prev_wp.left_landmark_id = item.waypoint.left_landmark_id;
                    prev_wp.left_cone_position = item.waypoint.left_cone_position;
                }
                if (!prev_wp.right_landmark_id.has_value()) {
                    prev_wp.right_landmark_id = item.waypoint.right_landmark_id;
                    prev_wp.right_cone_position = item.waypoint.right_cone_position;
                }
                continue;
            }
            merged.push_back(item);
        }

        for (size_t idx = merged.size(); idx > 0; --idx) {
            waypoints.insert(
                waypoints.begin() + static_cast<std::ptrdiff_t>(k + 1),
                merged[idx - 1].waypoint
            );
        }
    }

    // 2. Forward extension ahead of waypoints.back() on partial tracks:
    if (!is_closed_loop && waypoints.size() >= 2) {
        const VirtualBridgeConfig& vb = config.virtual_bridge;
        const double min_track_w_m = utils::siValue(config.min_track_width);
        const double max_track_w_m = utils::siValue(config.max_track_width);
        Eigen::Vector2d curr_end = utils::siValue(waypoints.back().position);
        Eigen::Vector2d prev_end = utils::siValue(waypoints[waypoints.size() - 2].position);
        Eigen::Vector2d curr_tan = (curr_end - prev_end).norm() > 1.0e-4
            ? Eigen::Vector2d((curr_end - prev_end).normalized())
            : Eigen::Vector2d(1.0, 0.0);

        if (!single_lap_poses.empty()) {
            const Eigen::Vector2d veh_t = utils::siValue(single_lap_poses.back().translation);
            const double veh_yaw = utils::siValue(single_lap_poses.back().yaw);
            const Eigen::Vector2d veh_dir(std::cos(veh_yaw), std::sin(veh_yaw));
            if ((veh_t - curr_end).norm() <= utils::siValue(vb.tail_heading_blend_max_dist) &&
                curr_tan.dot(veh_dir) >= vb.tail_heading_blend_min_cos) {
                curr_tan = (0.5 * curr_tan + 0.5 * veh_dir).normalized();
            }
        }

        std::optional<Eigen::Vector2d> last_left_pos;
        std::optional<Eigen::Vector2d> last_right_pos;
        for (const CenterlineWaypoint& wp : waypoints) {
            if (wp.left_cone_position.has_value()) {
                last_left_pos = utils::siValue(*wp.left_cone_position);
            }
            if (wp.right_cone_position.has_value()) {
                last_right_pos = utils::siValue(*wp.right_cone_position);
            }
        }

        const double fwd_min_s = utils::siValue(vb.fwd_min_station);
        const double fwd_max_s = utils::siValue(vb.fwd_max_station);
        const double fwd_max_d = utils::siValue(vb.fwd_max_dist);
        const double fwd_min_lat = utils::siValue(vb.fwd_min_lateral);
        const double fwd_max_lat = utils::siValue(vb.fwd_max_lateral);
        const double rail_min_step = utils::siValue(vb.fwd_rail_min_step);
        const double rail_max_step = utils::siValue(vb.fwd_rail_max_step);
        const double virt_min_step = utils::siValue(vb.fwd_virt_min_step);
        const double virt_max_step = utils::siValue(vb.fwd_virt_max_step);
        const double pair_max_stagger = utils::siValue(vb.fwd_pair_max_stagger);

        for (size_t step = 0; step < vb.max_forward_steps; ++step) {
            const BoundaryCone* best_left_cone = nullptr;
            Eigen::Vector2d best_left_virt = Eigen::Vector2d::Zero();
            Eigen::Vector2d best_left_tan = curr_tan;
            double best_left_score = 1.0e30;
            double best_left_fwd = 0.0;

            const BoundaryCone* best_right_cone = nullptr;
            Eigen::Vector2d best_right_virt = Eigen::Vector2d::Zero();
            Eigen::Vector2d best_right_tan = curr_tan;
            double best_right_score = 1.0e30;
            double best_right_fwd = 0.0;

            for (const BoundaryCone& cone : cones) {
                if (matched_ids.contains(cone.landmark_id) ||
                    cone.assigned_side == BoundarySide::Unknown ||
                    cone.color_reclassified) {
                    continue;
                }
                const Eigen::Vector2d p_c = utils::siValue(cone.position);
                const Eigen::Vector2d rel_end = p_c - curr_end;
                const double fwd_m = rel_end.dot(curr_tan);
                const double dist_end_m = rel_end.norm();
                if (fwd_m < fwd_min_s || fwd_m > fwd_max_s || dist_end_m > fwd_max_d) {
                    continue;
                }

                const Eigen::Vector2d curr_left_normal(-curr_tan.y(), curr_tan.x());
                const double signed_lat_m = rel_end.dot(curr_left_normal);
                const bool is_left = (cone.assigned_side == BoundarySide::Left);
                if (is_left && (signed_lat_m < fwd_min_lat || signed_lat_m > fwd_max_lat)) {
                    continue;
                }
                if (!is_left && (signed_lat_m > -fwd_min_lat || signed_lat_m < -fwd_max_lat)) {
                    continue;
                }

                Eigen::Vector2d rail_tan = curr_tan;
                double rail_step_m = dist_end_m;

                if (is_left && last_left_pos.has_value()) {
                    const Eigen::Vector2d d_rail = p_c - *last_left_pos;
                    rail_step_m = d_rail.norm();
                    if (rail_step_m < rail_min_step || rail_step_m > rail_max_step) {
                        continue;
                    }
                    rail_tan = d_rail / rail_step_m;
                    if (rail_tan.dot(curr_tan) < vb.fwd_rail_min_cos) {
                        continue;
                    }
                } else if (!is_left && last_right_pos.has_value()) {
                    const Eigen::Vector2d d_rail = p_c - *last_right_pos;
                    rail_step_m = d_rail.norm();
                    if (rail_step_m < rail_min_step || rail_step_m > rail_max_step) {
                        continue;
                    }
                    rail_tan = d_rail / rail_step_m;
                    if (rail_tan.dot(curr_tan) < vb.fwd_rail_min_cos) {
                        continue;
                    }
                }

                const Eigen::Vector2d left_normal(-rail_tan.y(), rail_tan.x());
                const Eigen::Vector2d inward_offset = is_left
                    ? (-half_w_m * left_normal)
                    : ( half_w_m * left_normal);
                const Eigen::Vector2d virt_pos = p_c + inward_offset;
                const Eigen::Vector2d step_vec = virt_pos - curr_end;
                const double step_len = step_vec.norm();
                if (step_len < virt_min_step || step_len > virt_max_step ||
                    (step_vec / step_len).dot(curr_tan) < vb.fwd_virt_min_cos) {
                    continue;
                }

                if (is_left && rail_step_m < best_left_score) {
                    best_left_score = rail_step_m;
                    best_left_cone = &cone;
                    best_left_virt = virt_pos;
                    best_left_tan = rail_tan;
                    best_left_fwd = fwd_m;
                } else if (!is_left && rail_step_m < best_right_score) {
                    best_right_score = rail_step_m;
                    best_right_cone = &cone;
                    best_right_virt = virt_pos;
                    best_right_tan = rail_tan;
                    best_right_fwd = fwd_m;
                }
            }

            if (best_left_cone == nullptr && best_right_cone == nullptr) {
                break;
            }

            // If both Left and Right cones exist at comparable forward station, pair them as a gate midpoint.
            if (best_left_cone != nullptr && best_right_cone != nullptr &&
                std::abs(best_left_fwd - best_right_fwd) <= pair_max_stagger) {
                const Eigen::Vector2d p_l = utils::siValue(best_left_cone->position);
                const Eigen::Vector2d p_r = utils::siValue(best_right_cone->position);
                const double gate_w = (p_l - p_r).norm();
                if (gate_w >= min_track_w_m && gate_w <= max_track_w_m) {
                    const Eigen::Vector2d mid_pos = 0.5 * (p_l + p_r);
                    const Eigen::Vector2d step_vec = mid_pos - curr_end;
                    const double step_len = step_vec.norm();
                    if (step_len >= virt_min_step &&
                        (step_vec / step_len).dot(curr_tan) >= vb.fwd_rail_min_cos) {
                        waypoints.push_back(CenterlineWaypoint{
                            .position = utils::pos2d(mid_pos),
                            .track_width = utils::length(gate_w),
                            .left_landmark_id = best_left_cone->landmark_id,
                            .right_landmark_id = best_right_cone->landmark_id,
                            .left_cone_position = best_left_cone->position,
                            .right_cone_position = best_right_cone->position,
                            .is_virtual_bridge = false
                        });
                        matched_ids.insert(best_left_cone->landmark_id);
                        matched_ids.insert(best_right_cone->landmark_id);
                        ++bridged_count;
                        const double w_old = vb.fwd_pair_tan_blend_old;
                        curr_tan = (w_old * curr_tan + (1.0 - w_old) * (step_vec / step_len)).normalized();
                        curr_end = mid_pos;
                        last_left_pos = p_l;
                        last_right_pos = p_r;
                        continue;
                    }
                }
            }

            const bool use_left = (best_left_cone != nullptr) &&
                (best_right_cone == nullptr || best_left_score <= best_right_score);
            const BoundaryCone* chosen = use_left ? best_left_cone : best_right_cone;
            const Eigen::Vector2d chosen_virt = use_left ? best_left_virt : best_right_virt;
            const Eigen::Vector2d chosen_tan = use_left ? best_left_tan : best_right_tan;

            waypoints.push_back(CenterlineWaypoint{
                .position = utils::pos2d(chosen_virt),
                .track_width = nominal_width,
                .left_landmark_id = use_left ? std::optional(chosen->landmark_id) : std::nullopt,
                .right_landmark_id = use_left ? std::nullopt : std::optional(chosen->landmark_id),
                .left_cone_position = use_left ? std::optional(chosen->position) : std::nullopt,
                .right_cone_position = use_left ? std::nullopt : std::optional(chosen->position),
                .is_virtual_bridge = true
            });
            matched_ids.insert(chosen->landmark_id);
            ++bridged_count;

            curr_tan = (0.5 * curr_tan + 0.5 * chosen_tan).normalized();
            curr_end = chosen_virt;
            if (use_left) {
                last_left_pos = utils::siValue(chosen->position);
            } else {
                last_right_pos = utils::siValue(chosen->position);
            }
        }
    }

    return bridged_count;
}

std::vector<CenterlineWaypoint> smooth_and_downsample_waypoints(
    std::vector<CenterlineWaypoint> waypoints,
    bool is_closed_loop,
    const TrackReconstructorConfig& config
) {
    if (waypoints.size() < 2) {
        return waypoints;
    }

    // 1. Downsample consecutive waypoints closer than min_knot_spacing.
    const double min_spacing_m = std::max(0.25, utils::siValue(config.min_knot_spacing));
    std::vector<CenterlineWaypoint> filtered;
    filtered.reserve(waypoints.size());
    for (const CenterlineWaypoint& wp : waypoints) {
        if (filtered.empty()) {
            filtered.push_back(wp);
            continue;
        }
        const double d_m = utils::siValue(utils::distance(wp.position, filtered.back().position));
        if (d_m < min_spacing_m) {
            const Eigen::Vector2d avg_m =
                0.5 * (utils::siValue(filtered.back().position) + utils::siValue(wp.position));
            filtered.back().position = utils::pos2d(avg_m);
            if (!filtered.back().left_landmark_id.has_value()) {
                filtered.back().left_landmark_id = wp.left_landmark_id;
                filtered.back().left_cone_position = wp.left_cone_position;
            }
            if (!filtered.back().right_landmark_id.has_value()) {
                filtered.back().right_landmark_id = wp.right_landmark_id;
                filtered.back().right_cone_position = wp.right_cone_position;
            }
            continue;
        }
        filtered.push_back(wp);
    }

    while (is_closed_loop && filtered.size() >= 4) {
        const double wrap_d_m = utils::siValue(
            utils::distance(filtered.back().position, filtered.front().position)
        );
        if (wrap_d_m < min_spacing_m) {
            filtered.pop_back();
        } else {
            break;
        }
    }

    // 2. Corridor-bounded Laplacian smoothing to remove staggered-cone and diagonal-gate zig-zag.
    const size_t n = filtered.size();
    if (n >= 3) {
        const double alpha = std::clamp(config.midpoint_smoothing_alpha, 0.0, 0.65);
        std::vector<Eigen::Vector2d> orig_pts(n);
        for (size_t i = 0; i < n; ++i) {
            orig_pts[i] = utils::siValue(filtered[i].position);
        }

        std::vector<Eigen::Vector2d> curr_pts = orig_pts;
        std::vector<Eigen::Vector2d> next_pts = curr_pts;
        for (uint32_t pass = 0; pass < config.midpoint_smoothing_passes; ++pass) {
            for (size_t i = 0; i < n; ++i) {
                if (!is_closed_loop && (i == 0 || i + 1 == n)) {
                    next_pts[i] = curr_pts[i];
                    continue;
                }
                const size_t prev_i = (i + n - 1) % n;
                const size_t next_i = (i + 1) % n;
                Eigen::Vector2d candidate =
                    (1.0 - alpha) * curr_pts[i] + 0.5 * alpha * (curr_pts[prev_i] + curr_pts[next_i]);

                const double max_offset_m =
                    config.search.smoothing_max_offset_width_fraction *
                    std::max(2.0, utils::siValue(filtered[i].track_width));
                const Eigen::Vector2d delta = candidate - orig_pts[i];
                const double delta_norm = delta.norm();
                if (delta_norm > max_offset_m) {
                    candidate = orig_pts[i] + (max_offset_m / delta_norm) * delta;
                }
                next_pts[i] = candidate;
            }
            curr_pts = next_pts;
        }

        for (size_t i = 0; i < n; ++i) {
            filtered[i].position = utils::pos2d(curr_pts[i]);
        }
    }

    // 3. Post-smoothing spacing pass in case relaxation moved adjacent knots closer than min_knot_spacing.
    std::vector<CenterlineWaypoint> post_filtered;
    post_filtered.reserve(filtered.size());
    for (const CenterlineWaypoint& wp : filtered) {
        if (post_filtered.empty()) {
            post_filtered.push_back(wp);
            continue;
        }
        const double d_m =
            utils::siValue(utils::distance(wp.position, post_filtered.back().position));
        if (d_m < min_spacing_m) {
            continue;
        }
        post_filtered.push_back(wp);
    }
    while (is_closed_loop && post_filtered.size() >= 4) {
        const double wrap_d_m = utils::siValue(
            utils::distance(post_filtered.back().position, post_filtered.front().position)
        );
        if (wrap_d_m < min_spacing_m) {
            post_filtered.pop_back();
        } else {
            break;
        }
    }

    return post_filtered;
}

} // namespace planning::detail
