#include "ui/global_map_overlays.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <format>
#include <string>
#include <vector>

#include <Eigen/Core>

namespace ui {

namespace {

[[nodiscard]] ImVec4 estimator_state_color(UiEstimatorStateKind state) noexcept {
    switch (state) {
        case UiEstimatorStateKind::Initializing:
            return ImVec4(0.55f, 0.75f, 1.00f, 1.0f);
        case UiEstimatorStateKind::Tracking:
            return ImVec4(0.20f, 0.92f, 0.65f, 1.0f);
        case UiEstimatorStateKind::Degraded:
            return ImVec4(1.00f, 0.78f, 0.20f, 1.0f);
        case UiEstimatorStateKind::Lost:
            return ImVec4(1.00f, 0.32f, 0.32f, 1.0f);
    }
    return ImVec4(0.75f, 0.75f, 0.75f, 1.0f);
}

} // namespace

bool is_closure_correction_overlay_active(
    const SlamFrameData& snapshot,
    uint64_t display_frames
) noexcept {
    if (!snapshot.closure_correction || !snapshot.closure_correction->has_correction) {
        return false;
    }
    if (snapshot.frame_index < snapshot.closure_correction->closure_frame_index) {
        return false;
    }
    return (snapshot.frame_index - snapshot.closure_correction->closure_frame_index) <=
           display_frames;
}

void draw_reconstructed_track_and_spline_2d(
    ImDrawList* draw_list,
    const MapViewport& viewport,
    const UiTrackRenderData& track,
    bool show_track_edges,
    bool use_spline_boundaries,
    bool show_raw_chords,
    bool show_spline,
    utils::Length max_rail_segment_length,
    bool show_details
) {
    if ((!show_track_edges && !show_spline) || !track.has_valid_spline()) {
        return;
    }

    if (show_track_edges) {
        const bool render_splines = use_spline_boundaries && track.has_valid_boundary_corridor();

        if (render_splines && track.corridor_samples.size() >= 2) {
            const ImU32 corridor_fill = IM_COL32(75, 165, 210, 14);
            const std::vector<UiTrackCorridorSample>& cs = track.corridor_samples;
            for (size_t i = 1; i < cs.size(); ++i) {
                draw_list->AddQuadFilled(
                    viewport.to_screen(cs[i - 1].left_position),
                    viewport.to_screen(cs[i].left_position),
                    viewport.to_screen(cs[i].right_position),
                    viewport.to_screen(cs[i - 1].right_position),
                    corridor_fill
                );
            }
        }

        if (show_details) {
            const ImU32 gate_col = IM_COL32(125, 155, 195, 58);
            for (const UiTrackGate& g : track.gates) {
                draw_list->AddLine(
                    viewport.to_screen(g.left_position),
                    viewport.to_screen(g.right_position),
                    gate_col,
                    1.0f
                );
            }
        }

        auto draw_boundary_polyline = [&](const std::vector<utils::Position2d>& boundary,
                                          ImU32 line_col,
                                          float width_px) {
            if (boundary.size() < 2) {
                return;
            }
            for (size_t i = 1; i < boundary.size(); ++i) {
                if (utils::distance(boundary[i - 1], boundary[i]) > max_rail_segment_length) {
                    continue;
                }
                draw_list->AddLine(
                    viewport.to_screen(boundary[i - 1]),
                    viewport.to_screen(boundary[i]),
                    line_col,
                    width_px
                );
            }
            if (track.is_closed_loop &&
                boundary.size() >= 3 &&
                utils::distance(boundary.back(), boundary.front()) <= max_rail_segment_length) {
                draw_list->AddLine(
                    viewport.to_screen(boundary.back()),
                    viewport.to_screen(boundary.front()),
                    line_col,
                    width_px
                );
            }
        };

        if (!render_splines || show_raw_chords) {
            const uint8_t alpha = render_splines ? 80 : 185;
            const float width_px = render_splines ? 1.1f : 1.8f;
            draw_boundary_polyline(
                track.left_boundary,
                cone_color_to_imgui(utils::ConeColor::Blue, alpha),
                width_px
            );
            draw_boundary_polyline(
                track.right_boundary,
                cone_color_to_imgui(utils::ConeColor::Yellow, alpha),
                width_px
            );
        }

        if (render_splines && track.corridor_samples.size() >= 2) {
            const std::vector<UiTrackCorridorSample>& cs = track.corridor_samples;
            const ImU32 left_solid = cone_color_to_imgui(utils::ConeColor::Blue, 225);
            const ImU32 left_bridged = cone_color_to_imgui(utils::ConeColor::Blue, 130);
            const ImU32 right_solid = cone_color_to_imgui(utils::ConeColor::Yellow, 225);
            const ImU32 right_bridged = cone_color_to_imgui(utils::ConeColor::Yellow, 130);
            const float rail_w = std::clamp(0.28f * viewport.px_per_m, 1.5f, 2.3f);

            for (size_t i = 1; i < cs.size(); ++i) {
                const bool dash_on = ((i / 2) % 2) == 0;
                const bool l_gap = cs[i - 1].left_gap_bridged || cs[i].left_gap_bridged;
                if (!l_gap || dash_on) {
                    draw_list->AddLine(
                        viewport.to_screen(cs[i - 1].left_position),
                        viewport.to_screen(cs[i].left_position),
                        l_gap ? left_bridged : left_solid,
                        l_gap ? std::max(1.2f, rail_w * 0.75f) : rail_w
                    );
                }
                const bool r_gap = cs[i - 1].right_gap_bridged || cs[i].right_gap_bridged;
                if (!r_gap || dash_on) {
                    draw_list->AddLine(
                        viewport.to_screen(cs[i - 1].right_position),
                        viewport.to_screen(cs[i].right_position),
                        r_gap ? right_bridged : right_solid,
                        r_gap ? std::max(1.2f, rail_w * 0.75f) : rail_w
                    );
                }
            }
        }

        if (show_details) {
            for (const utils::Position2d& outlier_pos : track.outlier_positions) {
                draw_list->AddCircle(
                    viewport.to_screen(outlier_pos),
                    7.0f,
                    IM_COL32(255, 135, 55, 200),
                    16,
                    1.5f
                );
            }
        }
    }

    if (!show_spline) {
        return;
    }

    if (show_details && track.centerline_points.size() >= 2) {
        const ImU32 center_col = IM_COL32(180, 215, 240, 95);
        for (size_t i = 1; i < track.centerline_points.size(); ++i) {
            draw_list->AddLine(
                viewport.to_screen(track.centerline_points[i - 1]),
                viewport.to_screen(track.centerline_points[i]),
                center_col,
                1.2f
            );
        }
        if (track.is_closed_loop && track.centerline_points.size() >= 3) {
            draw_list->AddLine(
                viewport.to_screen(track.centerline_points.back()),
                viewport.to_screen(track.centerline_points.front()),
                center_col,
                1.2f
            );
        }
        for (const utils::Position2d& cpt : track.centerline_points) {
            draw_list->AddCircleFilled(
                viewport.to_screen(cpt),
                2.2f,
                IM_COL32(200, 235, 255, 145),
                8
            );
        }
    }

    const std::vector<UiTrackSplineSample>& samples = track.spline_samples;
    if (samples.size() >= 2) {
        const ImU32 spline_col = track.is_closed_loop
            ? IM_COL32(85, 255, 190, 230)
            : IM_COL32(145, 235, 255, 215);
        const float spline_w = track.is_closed_loop ? 2.6f : 2.1f;

        for (size_t i = 1; i < samples.size(); ++i) {
            draw_list->AddLine(
                viewport.to_screen(samples[i - 1].position),
                viewport.to_screen(samples[i].position),
                spline_col,
                spline_w
            );
        }

        double next_chevron_s_m = 3.0;
        constexpr double chevron_step_m = 6.0;
        for (const UiTrackSplineSample& sp : samples) {
            const double s_m = utils::siValue(sp.arc_length);
            if (s_m + 1.0e-3 < next_chevron_s_m) {
                continue;
            }
            next_chevron_s_m = s_m + chevron_step_m;

            const double psi = utils::siValue(sp.heading);
            const Eigen::Vector2d fwd(std::cos(psi), std::sin(psi));
            const Eigen::Vector2d left(-fwd.y(), fwd.x());
            const Eigen::Vector2d tip_m = utils::siValue(sp.position) + 0.45 * fwd;
            const Eigen::Vector2d wing_l_m = utils::siValue(sp.position) - 0.35 * fwd + 0.32 * left;
            const Eigen::Vector2d wing_r_m = utils::siValue(sp.position) - 0.35 * fwd - 0.32 * left;

            const ImVec2 tip_px = viewport.to_screen(utils::pos2d(tip_m));
            draw_list->AddLine(viewport.to_screen(utils::pos2d(wing_l_m)), tip_px, spline_col, 1.6f);
            draw_list->AddLine(viewport.to_screen(utils::pos2d(wing_r_m)), tip_px, spline_col, 1.6f);
        }
    }
}

void draw_before_after_closure_correction_2d(
    ImDrawList* draw_list,
    const MapViewport& viewport,
    const SlamFrameData& snapshot,
    const GlobalMapUiConfig& gm_cfg
) {
    const uint64_t display_frames = std::max<uint64_t>(1, gm_cfg.closure_overlay_display_frames);
    if (!is_closure_correction_overlay_active(snapshot, display_frames)) {
        return;
    }

    const UiClosureCorrection& correction = *snapshot.closure_correction;
    const uint64_t age_frames = snapshot.frame_index - correction.closure_frame_index;
    const double fade = std::clamp(
        1.0 - 0.65 * (static_cast<double>(age_frames) / static_cast<double>(display_frames)),
        0.35,
        1.0
    );

    if (correction.before_trajectory_positions.size() >= 2) {
        const auto line_alpha = static_cast<uint8_t>(std::lround(145.0 * fade));
        const ImU32 before_col = IM_COL32(255, 140, 90, line_alpha);
        for (size_t i = 1; i < correction.before_trajectory_positions.size(); ++i) {
            draw_list->AddLine(
                viewport.to_screen(correction.before_trajectory_positions[i - 1]),
                viewport.to_screen(correction.before_trajectory_positions[i]),
                before_col,
                1.8f
            );
        }
    }

    const double min_visible_shift_m = utils::siValue(gm_cfg.min_visible_shift);
    const auto ghost_alpha = static_cast<uint8_t>(std::lround(135.0 * fade));
    const auto arrow_alpha = static_cast<uint8_t>(std::lround(180.0 * fade));
    const ImU32 ghost_col = IM_COL32(255, 150, 100, ghost_alpha);
    const ImU32 arrow_col = IM_COL32(255, 175, 115, arrow_alpha);
    for (const UiLandmarkShift& lmc : correction.landmark_corrections) {
        const double shift_m =
            (utils::siValue(lmc.after_position) - utils::siValue(lmc.before_position)).norm();
        if (shift_m < min_visible_shift_m) {
            continue;
        }
        const ImVec2 before_px = viewport.to_screen(lmc.before_position);
        const ImVec2 after_px = viewport.to_screen(lmc.after_position);
        draw_list->AddCircle(before_px, 3.2f, ghost_col, 12, 1.1f);
        draw_list->AddLine(before_px, after_px, arrow_col, 1.3f);
    }
}

void draw_loop_closure_overlays_2d(
    ImDrawList* draw_list,
    const MapViewport& viewport,
    const SlamFrameData& snapshot
) {
    for (const UiClosureCandidate& cand : snapshot.closure_candidates) {
        if (cand.accepted) {
            continue;
        }
        const ImVec2 cand_px = viewport.to_screen(cand.candidate_pose.translation);
        const ImU32 cand_col = cand.ambiguous_pattern
            ? IM_COL32(245, 110, 200, 185)
            : IM_COL32(235, 145, 95, 155);
        draw_list->AddCircle(cand_px, 5.2f, cand_col, 12, 1.5f);

        const double yaw_rad = utils::siValue(cand.candidate_pose.yaw);
        const utils::Position2d heading_tip = utils::pos2d(
            utils::siValue(cand.candidate_pose.x()) + 1.2 * std::cos(yaw_rad),
            utils::siValue(cand.candidate_pose.y()) + 1.2 * std::sin(yaw_rad)
        );
        draw_list->AddLine(cand_px, viewport.to_screen(heading_tip), cand_col, 1.4f);
    }

    if (snapshot.accepted_closure_pose.has_value()) {
        const ImVec2 acc_px = viewport.to_screen(snapshot.accepted_closure_pose->translation);
        draw_list->AddCircle(acc_px, 8.5f, IM_COL32(55, 255, 155, 225), 18, 2.0f);
    }

    const ImVec2 vehicle_px = viewport.to_screen(snapshot.current_pose.translation);
    for (const UiClosureCorrespondence& corr : snapshot.active_correspondences) {
        const ImVec2 lm_px = viewport.to_screen(corr.world_landmark_position);
        const ImVec2 proj_px = viewport.to_screen(corr.projected_world_position);
        draw_list->AddLine(vehicle_px, lm_px, IM_COL32(55, 255, 160, 145), 1.6f);
        draw_list->AddLine(proj_px, lm_px, IM_COL32(110, 255, 195, 210), 1.8f);
        draw_list->AddCircle(lm_px, 8.2f, IM_COL32(55, 255, 155, 235), 16, 1.8f);
    }
}

void draw_global_map_status_legend(
    ImDrawList* draw_list,
    ImVec2 canvas_min,
    ImVec2 canvas_max,
    const SlamFrameData& snapshot,
    uint64_t closure_overlay_display_frames
) {
    const UiTelemetrySummary& tel = snapshot.telemetry;
    const UiTrackRenderData& track = snapshot.track;

    constexpr float box_w = 192.0f;
    constexpr float box_h = 142.0f;
    const float x0 = canvas_max.x - box_w - 10.0f;
    const float y0 = canvas_min.y + 10.0f;

    draw_list->AddRectFilled(
        ImVec2(x0, y0),
        ImVec2(x0 + box_w, y0 + box_h),
        IM_COL32(16, 20, 28, 215),
        4.0f
    );
    draw_list->AddRect(
        ImVec2(x0, y0),
        ImVec2(x0 + box_w, y0 + box_h),
        IM_COL32(60, 72, 88, 180),
        4.0f
    );

    const float marker_x = x0 + 14.0f;
    const float text_x = x0 + 28.0f;

    const float y_conf = y0 + 14.0f;
    draw_list->AddCircleFilled(ImVec2(marker_x, y_conf), 4.2f, IM_COL32(65, 165, 255, 250), 14);
    draw_list->AddCircle(ImVec2(marker_x, y_conf), 5.0f, IM_COL32(245, 250, 255, 225), 14, 1.2f);
    const std::string conf_str = std::format("Confirmed ({})", tel.confirmed_landmarks);
    draw_list->AddText(ImVec2(text_x, y_conf - 7.0f), IM_COL32(235, 242, 252, 235), conf_str.c_str());

    const float y_tent = y0 + 33.0f;
    draw_list->AddCircle(ImVec2(marker_x, y_tent), 4.2f, IM_COL32(255, 215, 70, 235), 14, 1.8f);
    draw_list->AddCircleFilled(ImVec2(marker_x, y_tent), 1.6f, IM_COL32(255, 215, 70, 220), 10);
    const std::string tent_str = std::format("Tentative ({})", tel.tentative_landmarks);
    draw_list->AddText(ImVec2(text_x, y_tent - 7.0f), IM_COL32(235, 215, 155, 225), tent_str.c_str());

    const float y_rej = y0 + 52.0f;
    constexpr float cr = 3.5f;
    const ImU32 rej_col = IM_COL32(225, 95, 95, 200);
    draw_list->AddLine(ImVec2(marker_x - cr, y_rej - cr), ImVec2(marker_x + cr, y_rej + cr), rej_col, 1.5f);
    draw_list->AddLine(ImVec2(marker_x - cr, y_rej + cr), ImVec2(marker_x + cr, y_rej - cr), rej_col, 1.5f);
    const std::string rej_str = std::format("Rejected ({})", tel.rejected_landmarks);
    draw_list->AddText(ImVec2(text_x, y_rej - 7.0f), IM_COL32(215, 115, 115, 205), rej_str.c_str());

    const bool show_closure_ref =
        is_closure_correction_overlay_active(snapshot, closure_overlay_display_frames);
    const float y_raw = y0 + 71.0f;
    draw_list->AddLine(
        ImVec2(marker_x - 6.0f, y_raw),
        ImVec2(marker_x + 6.0f, y_raw),
        show_closure_ref ? IM_COL32(255, 145, 95, 200) : IM_COL32(150, 165, 190, 150),
        1.8f
    );
    draw_list->AddText(
        ImVec2(text_x, y_raw - 7.0f),
        show_closure_ref ? IM_COL32(255, 175, 130, 230) : IM_COL32(165, 178, 198, 210),
        show_closure_ref ? "Pre-Closure Ref" : "Raw Odom Ref"
    );

    const float y_lc = y0 + 90.0f;
    draw_list->AddCircle(ImVec2(marker_x, y_lc), 4.6f, IM_COL32(60, 255, 165, 235), 14, 1.6f);
    const std::string lc_str = std::format(
        "Closure ({}/{})",
        tel.active_inter_pass_matches,
        tel.total_closures_verified
    );
    draw_list->AddText(ImVec2(text_x, y_lc - 7.0f), IM_COL32(140, 255, 200, 235), lc_str.c_str());

    const float y_lap = y0 + 109.0f;
    const ImU32 lap_col = tel.lap_completed
        ? IM_COL32(55, 255, 155, 245)
        : IM_COL32(165, 185, 210, 215);
    draw_list->AddCircleFilled(ImVec2(marker_x, y_lap), 3.8f, lap_col, 12);
    const std::string lap_str = tel.lap_completed
        ? std::format("LAP #{} COMPLETE", tel.completed_lap_count)
        : std::format("Lap 1 ({:.0f}m)", utils::siValue(tel.current_lap_distance));
    draw_list->AddText(ImVec2(text_x, y_lap - 7.0f), lap_col, lap_str.c_str());

    const float y_sp = y0 + 128.0f;
    const ImU32 sp_col = track.is_closed_loop
        ? IM_COL32(95, 255, 195, 245)
        : (track.has_valid_spline()
            ? IM_COL32(155, 235, 255, 230)
            : IM_COL32(135, 145, 165, 180));
    draw_list->AddLine(ImVec2(marker_x - 6.0f, y_sp), ImVec2(marker_x + 6.0f, y_sp), sp_col, 2.2f);
    const std::string sp_str = track.is_closed_loop
        ? std::format("Closed Spline ({:.0f}m)", utils::siValue(track.total_arc_length))
        : (track.has_valid_spline()
            ? (track.local_extension_cones_count > 0
                ? std::format(
                      "Partial ({:.0f}m, +{}L)",
                      utils::siValue(track.total_arc_length),
                      track.local_extension_cones_count
                  )
                : std::format("Partial Spline ({:.0f}m)", utils::siValue(track.total_arc_length)))
            : std::string("Spline (Waiting)"));
    draw_list->AddText(ImVec2(text_x, y_sp - 7.0f), sp_col, sp_str.c_str());
}

void draw_speed_color_legend(
    ImDrawList* draw_list,
    ImVec2 canvas_max,
    utils::Speed max_color_speed
) {
    constexpr float bar_w = 120.0f;
    constexpr float bar_h = 8.0f;
    const float x0 = canvas_max.x - bar_w - 14.0f;
    const float y0 = canvas_max.y - 26.0f;

    draw_list->AddRectFilled(
        ImVec2(x0 - 8.0f, y0 - 18.0f),
        ImVec2(x0 + bar_w + 8.0f, y0 + bar_h + 6.0f),
        IM_COL32(16, 20, 28, 215),
        4.0f
    );

    constexpr int32_t num_steps = 16;
    const float step_w = bar_w / static_cast<float>(num_steps);
    for (int32_t i = 0; i < num_steps; ++i) {
        const double frac = (static_cast<double>(i) + 0.5) / static_cast<double>(num_steps);
        const utils::Speed s = frac * max_color_speed;
        const float sx0 = x0 + static_cast<float>(i) * step_w;
        draw_list->AddRectFilled(
            ImVec2(sx0, y0),
            ImVec2(sx0 + step_w + 0.5f, y0 + bar_h),
            speed_to_color(s, 255, max_color_speed)
        );
    }

    const std::string label = std::format(
        "Speed: 0 .. {:.0f}+ m/s",
        utils::siValue(max_color_speed)
    );
    draw_list->AddText(
        ImVec2(x0, y0 - 15.0f),
        IM_COL32(195, 205, 220, 230),
        label.c_str()
    );
}

namespace {

struct WorkspaceTelemetryLines {
    ImVec4 state_color{0.75f, 0.75f, 0.75f, 1.0f};
    std::string state_line{};
    std::string pose_line{};
    std::string graph_line{};
    std::string closure_line{};
    std::string track_line{};
};

[[nodiscard]] WorkspaceTelemetryLines format_workspace_telemetry_lines(
    const SlamFrameData& snapshot
) {
    const UiTelemetrySummary& tel = snapshot.telemetry;
    const char* approx_prefix = tel.scale_is_approx ? "~" : "";

    std::string speed_str;
    if (!tel.smoothed_speed.has_value() || tel.scale_is_unavailable) {
        speed_str = "N/A (Unobservable)";
    } else {
        speed_str = std::format(
            "{}{:.2f} m/s (+/-{:.2f}){}",
            approx_prefix,
            utils::siValue(*tel.smoothed_speed),
            utils::siValue(tel.speed_sigma),
            tel.scale_is_approx ? " [APPROX]" : ""
        );
    }

    std::string yaw_rate_str;
    if (!tel.smoothed_yaw_rate.has_value()) {
        yaw_rate_str = "N/A";
    } else {
        yaw_rate_str = std::format(
            "{:+.2f} rad/s ({:+.1f} deg/s, +/-{:.2f})",
            utils::siValue(*tel.smoothed_yaw_rate),
            utils::degPerSecValue(*tel.smoothed_yaw_rate),
            utils::siValue(tel.yaw_rate_sigma)
        );
    }

    const double pose_x_m = utils::siValue(snapshot.current_pose.x());
    const double pose_y_m = utils::siValue(snapshot.current_pose.y());
    const double pose_yaw_deg = utils::degValue(snapshot.current_pose.yaw);
    const double sig_x_m = std::sqrt(std::max(0.0, snapshot.current_pose_covariance(0, 0)));
    const double sig_y_m = std::sqrt(std::max(0.0, snapshot.current_pose_covariance(1, 1)));
    const double sig_yaw_deg = utils::degValue(
        utils::angle(std::sqrt(std::max(0.0, snapshot.current_pose_covariance(2, 2))))
    );

    const UiClosureCorrection& corr = *snapshot.closure_correction;
    const std::string lap_label = tel.lap_completed
        ? std::format(
              "COMPLETE (Lap #{}, {:.1f}m)",
              tel.completed_lap_count,
              utils::siValue(tel.total_distance)
          )
        : std::format("In Progress ({:.1f}m)", utils::siValue(tel.current_lap_distance));

    WorkspaceTelemetryLines lines;
    lines.state_color = estimator_state_color(tel.estimator_state);
    lines.state_line = std::format(
        "State: {} ({}) | Speed: {} | Yaw Rate: {}",
        tel.estimator_state_label,
        tel.registration_status_label,
        speed_str,
        yaw_rate_str
    );
    lines.pose_line = std::format(
        "Pose: ({}{:.1f}m, {}{:.1f}m, {:+.1f} deg) +/- ({:.2f}m, {:.2f}m, {:.1f} deg) | Inliers: {}/{} (RMS {:.2f}m)",
        approx_prefix,
        pose_x_m,
        approx_prefix,
        pose_y_m,
        pose_yaw_deg,
        sig_x_m,
        sig_y_m,
        sig_yaw_deg,
        tel.inlier_count,
        tel.candidate_count,
        utils::siValue(tel.rms_residual)
    );
    lines.graph_line = std::format(
        "Graph: {} poses, {}C/{}T/{}R | {}+{} factors, cost {:.1f}->{:.1f} ({})",
        snapshot.optimized_trajectory.size(),
        tel.confirmed_landmarks,
        tel.tentative_landmarks,
        tel.rejected_landmarks,
        tel.slam_cone_factors,
        tel.slam_relative_pose_factors,
        tel.slam_initial_cost,
        tel.slam_final_cost,
        tel.slam_status_label
    );
    lines.closure_line = std::format(
        "Loop Closure: {} ({} inliers, {} verified, {} reloc) | Correction: {:.2f}m / {:.1f} deg | Lap: {}",
        tel.loop_closure_status_label,
        tel.active_inter_pass_matches,
        tel.total_closures_verified,
        tel.total_relocalizations_verified,
        utils::siValue(corr.pose_translation_correction),
        utils::degValue(corr.pose_yaw_correction),
        lap_label
    );
    lines.track_line = std::format(
        "Track: {} ({}L/{}R, {} out) | L={:.1f}m, w={:.1f}m | Rail RMS: {:.2f}/{:.2f}m | |k|<={:.2f}/m",
        tel.track_status_label,
        tel.left_boundary_cones_count,
        tel.right_boundary_cones_count,
        tel.boundary_outliers_rejected,
        utils::siValue(tel.spline_arc_length),
        utils::siValue(tel.estimated_nominal_width),
        utils::siValue(tel.left_boundary_rms_residual),
        utils::siValue(tel.right_boundary_rms_residual),
        utils::siValue(tel.max_abs_curvature)
    );
    return lines;
}

} // namespace

float compute_workspace_telemetry_bar_height(
    const SlamFrameData& snapshot,
    bool expanded,
    float bar_width
) noexcept {
    const float item_sp = ImGui::GetStyle().ItemSpacing.y;
    const float header_h = ImGui::GetFrameHeight() + item_sp + 4.0f;
    if (!expanded) {
        return header_h;
    }

    const WorkspaceTelemetryLines lines = format_workspace_telemetry_lines(snapshot);
    const float col_w = std::max(120.0f, 0.5f * bar_width - 16.0f);
    const float left_h =
        ImGui::CalcTextSize(lines.state_line.c_str(), nullptr, false, col_w).y +
        ImGui::CalcTextSize(lines.pose_line.c_str(), nullptr, false, col_w).y +
        ImGui::CalcTextSize(lines.graph_line.c_str(), nullptr, false, col_w).y +
        2.0f * item_sp;
    const float right_h =
        ImGui::CalcTextSize(lines.closure_line.c_str(), nullptr, false, col_w).y +
        ImGui::CalcTextSize(lines.track_line.c_str(), nullptr, false, col_w).y +
        item_sp;
    return header_h + std::max(left_h, right_h) + item_sp + 4.0f;
}

void draw_workspace_telemetry_bar(
    const SlamFrameData& snapshot,
    bool& telemetry_expanded,
    bool& latency_expanded
) {
    const UiTelemetrySummary& tel = snapshot.telemetry;
    const std::string speed_str = (!tel.smoothed_speed.has_value() || tel.scale_is_unavailable)
        ? std::string("   N/A  ")
        : std::format("{:4.1f} m/s", utils::siValue(*tel.smoothed_speed));
    const std::string yaw_str = !tel.smoothed_yaw_rate.has_value()
        ? std::string("     N/A    ")
        : std::format("{:+6.1f} deg/s", utils::degPerSecValue(*tel.smoothed_yaw_rate));
    const std::string lap_str = tel.lap_completed
        ? std::format("Lap #{:<2} ({:4.0f}m)", tel.completed_lap_count, utils::siValue(tel.total_distance))
        : std::format("Lap 1   ({:4.0f}m)", utils::siValue(tel.current_lap_distance));

    if (ImGui::SmallButton(telemetry_expanded ? "Telemetry -" : "Telemetry +")) {
        telemetry_expanded = !telemetry_expanded;
    }
    ImGui::SameLine(0.0f, 6.0f);
    if (ImGui::SmallButton(latency_expanded ? "Latency -" : "Latency +")) {
        latency_expanded = !latency_expanded;
    }
    ImGui::SameLine(0.0f, 10.0f);
    ImGui::PushStyleColor(ImGuiCol_Text, estimator_state_color(tel.estimator_state));
    ImGui::Text("%-12s", tel.estimator_state_label.c_str());
    ImGui::PopStyleColor();
    ImGui::SameLine(0.0f, 8.0f);
    ImGui::Text(
        "| Speed %s | Yaw %s | Pose (%+6.1f, %+6.1f, %+4.0f deg) | Cones %3zuC/%2zuT | %s | Closures %2zu | Track %4.0fm | Graph %5zu poses",
        speed_str.c_str(),
        yaw_str.c_str(),
        utils::siValue(snapshot.current_pose.x()),
        utils::siValue(snapshot.current_pose.y()),
        utils::degValue(snapshot.current_pose.yaw),
        tel.confirmed_landmarks,
        tel.tentative_landmarks,
        lap_str.c_str(),
        tel.total_closures_verified,
        utils::siValue(tel.spline_arc_length),
        snapshot.optimized_trajectory.size()
    );

    if (!telemetry_expanded) {
        return;
    }

    const WorkspaceTelemetryLines lines = format_workspace_telemetry_lines(snapshot);
    constexpr ImGuiTableFlags tbl_flags =
        ImGuiTableFlags_BordersInnerV | ImGuiTableFlags_SizingStretchSame;
    if (ImGui::BeginTable("##WorkspaceTelemetryDetails", 2, tbl_flags)) {
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        ImGui::PushTextWrapPos(0.0f);
        ImGui::PushStyleColor(ImGuiCol_Text, lines.state_color);
        ImGui::TextUnformatted(lines.state_line.c_str());
        ImGui::PopStyleColor();
        ImGui::TextUnformatted(lines.pose_line.c_str());
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.72f, 0.78f, 0.86f, 1.0f));
        ImGui::TextUnformatted(lines.graph_line.c_str());
        ImGui::PopStyleColor();
        ImGui::PopTextWrapPos();

        ImGui::TableSetColumnIndex(1);
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextUnformatted(lines.closure_line.c_str());
        ImGui::TextUnformatted(lines.track_line.c_str());
        ImGui::PopTextWrapPos();
        ImGui::EndTable();
    }
}

} // namespace ui
