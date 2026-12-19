#include "ui/local_map_panel.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <string>
#include <vector>

#include <Eigen/Core>

#include "ui/map_canvas.hpp"

namespace ui {

namespace {

inline constexpr double VIEWPORT_CULL_MARGIN_M = 4.0;

[[nodiscard]] bool is_point_near_local_bounds(
    const utils::Position2d& pos_veh,
    const LocalMapUiConfig& cfg,
    double margin_m = VIEWPORT_CULL_MARGIN_M
) noexcept {
    const double x_m = utils::siValue(utils::x(pos_veh));
    const double y_m = utils::siValue(utils::y(pos_veh));
    const double min_x_m = utils::siValue(cfg.min_x) - margin_m;
    const double max_x_m = utils::siValue(cfg.max_x) + margin_m;
    const double half_y_m = utils::siValue(cfg.half_y) + margin_m;
    return std::isfinite(x_m) && std::isfinite(y_m) &&
           x_m >= min_x_m && x_m <= max_x_m &&
           std::abs(y_m) <= half_y_m;
}

void draw_outlined_line(
    ImDrawList* draw_list,
    ImVec2 p0,
    ImVec2 p1,
    ImU32 col,
    float width_px,
    bool draw_outline
) {
    if (draw_outline) {
        draw_list->AddLine(p0, p1, IM_COL32(8, 10, 14, 165), width_px + 1.8f);
    }
    draw_list->AddLine(p0, p1, col, width_px);
}

// Draws canvas backdrop, optional post-mask BEV camera projection, metric grid, distance labels, and camera FOV.
void draw_map_background(
    ImDrawList* draw_list,
    ImVec2 canvas_min,
    ImVec2 canvas_max,
    const MapViewport& tf,
    const FrameTexture& bev_tex,
    bool show_camera_projection,
    const camera::CameraCalibration& calibration,
    const LocalMapUiConfig& cfg
) {
    draw_list->AddRectFilled(
        canvas_min,
        canvas_max,
        IM_COL32(12, 15, 20, 255),
        4.0f
    );

    const bool has_bev_image =
        show_camera_projection &&
        bev_tex.id != 0 &&
        bev_tex.width > 0 &&
        bev_tex.height > 0;
    if (has_bev_image) {
        const ImVec2 bev_min = tf.to_screen(utils::vector2(cfg.max_x, cfg.half_y));
        const ImVec2 bev_max = tf.to_screen(utils::vector2(cfg.min_x, -cfg.half_y));
        draw_list->AddImage(
            static_cast<ImTextureID>(bev_tex.id),
            bev_min,
            bev_max,
            ImVec2(0.0f, 0.0f),
            ImVec2(1.0f, 1.0f),
            IM_COL32(255, 255, 255, 205)
        );
    }

    const ImU32 grid_col = has_bev_image
        ? IM_COL32(65, 76, 92, 125)
        : IM_COL32(42, 48, 58, 255);
    const ImU32 axis_col = has_bev_image
        ? IM_COL32(105, 120, 142, 180)
        : IM_COL32(75, 85, 100, 255);
    const ImU32 text_col = IM_COL32(175, 188, 205, 230);

    const utils::Length safe_grid_step = std::max(utils::length(0.25), cfg.grid_step);

    for (utils::Length x_line = utils::length(0.0);
         x_line <= cfg.max_x;
         x_line += safe_grid_step) {
        const ImVec2 left_pt = tf.to_screen(utils::vector2(x_line, cfg.half_y));
        const ImVec2 right_pt = tf.to_screen(utils::vector2(x_line, -cfg.half_y));
        const ImU32 col = (x_line == utils::length(0.0)) ? axis_col : grid_col;
        draw_list->AddLine(left_pt, right_pt, col, 1.0f);

        if (x_line > utils::length(0.0)) {
            const std::string label = std::format("{:.0f}m", utils::siValue(x_line));
            draw_list->AddText(
                ImVec2(right_pt.x - 34.0f, right_pt.y - 15.0f),
                text_col,
                label.c_str()
            );
        }
    }

    for (utils::Length y_line = -cfg.half_y;
         y_line <= cfg.half_y;
         y_line += safe_grid_step) {
        const ImVec2 bottom_pt = tf.to_screen(utils::vector2(cfg.min_x, y_line));
        const ImVec2 top_pt = tf.to_screen(utils::vector2(cfg.max_x, y_line));
        const ImU32 col = (y_line == utils::length(0.0)) ? axis_col : grid_col;
        draw_list->AddLine(bottom_pt, top_pt, col, 1.0f);
    }

    const utils::Length cam_x = utils::x(calibration.position);
    const utils::Length cam_y = utils::y(calibration.position);
    const utils::Length dx_fov = cfg.max_x - cam_x;
    const double yaw_rad = utils::siValue(calibration.yaw);
    const double half_fov_rad = 0.5 * utils::siValue(calibration.hfov);

    const utils::Length fov_left_y = cam_y + dx_fov * std::tan(yaw_rad + half_fov_rad);
    const utils::Length fov_right_y = cam_y + dx_fov * std::tan(yaw_rad - half_fov_rad);

    const ImVec2 cam_origin_pt = tf.to_screen(utils::vector2(cam_x, cam_y));
    const ImVec2 fov_left_pt = tf.to_screen(utils::vector2(cfg.max_x, fov_left_y));
    const ImVec2 fov_right_pt = tf.to_screen(utils::vector2(cfg.max_x, fov_right_y));
    const ImU32 fov_col = IM_COL32(80, 175, 165, 130);
    draw_list->AddLine(cam_origin_pt, fov_left_pt, fov_col, 1.2f);
    draw_list->AddLine(cam_origin_pt, fov_right_pt, fov_col, 1.2f);
}

// Renders reconstructed track edges (left/right rails) and centerline cubic spline in the vehicle frame.
void draw_local_track_overlays(
    ImDrawList* draw_list,
    const MapViewport& tf,
    const SlamFrameData& slam_snapshot,
    const LocalMapDisplayOptions& options,
    const UiConfig& ui_config
) {
    const UiTrackRenderData& track = slam_snapshot.track;
    const geometry::Pose2d& current_pose = slam_snapshot.current_pose;
    const LocalMapUiConfig& lm_cfg = ui_config.local_map;
    const bool draw_outline = options.show_camera_projection;

    auto draw_world_segment = [&](const utils::Position2d& p0_w,
                                  const utils::Position2d& p1_w,
                                  ImU32 col,
                                  float width_px) {
        const utils::Position2d p0_v = current_pose.inverse_transform_point(p0_w);
        const utils::Position2d p1_v = current_pose.inverse_transform_point(p1_w);
        if (!is_point_near_local_bounds(p0_v, lm_cfg) &&
            !is_point_near_local_bounds(p1_v, lm_cfg)) {
            return;
        }
        draw_outlined_line(
            draw_list,
            tf.to_screen(p0_v),
            tf.to_screen(p1_v),
            col,
            width_px,
            draw_outline
        );
    };

    if (options.show_track_edges) {
        const bool render_splines =
            options.spline_boundaries && track.has_valid_boundary_corridor();

        if (render_splines) {
            const std::vector<UiTrackCorridorSample>& cs = track.corridor_samples;
            const ImU32 left_solid = cone_color_to_imgui(utils::ConeColor::Blue, 230);
            const ImU32 left_bridged = cone_color_to_imgui(utils::ConeColor::Blue, 145);
            const ImU32 right_solid = cone_color_to_imgui(utils::ConeColor::Yellow, 230);
            const ImU32 right_bridged = cone_color_to_imgui(utils::ConeColor::Yellow, 145);

            for (size_t i = 1; i < cs.size(); ++i) {
                const bool dash_on = ((i / 2) % 2) == 0;
                const bool l_gap = cs[i - 1].left_gap_bridged || cs[i].left_gap_bridged;
                if (!l_gap || dash_on) {
                    draw_world_segment(
                        cs[i - 1].left_position,
                        cs[i].left_position,
                        l_gap ? left_bridged : left_solid,
                        l_gap ? 1.6f : 2.2f
                    );
                }
                const bool r_gap = cs[i - 1].right_gap_bridged || cs[i].right_gap_bridged;
                if (!r_gap || dash_on) {
                    draw_world_segment(
                        cs[i - 1].right_position,
                        cs[i].right_position,
                        r_gap ? right_bridged : right_solid,
                        r_gap ? 1.6f : 2.2f
                    );
                }
            }
        } else {
            auto draw_raw_boundary = [&](const std::vector<utils::Position2d>& boundary,
                                         ImU32 line_col) {
                if (boundary.size() < 2) {
                    return;
                }
                for (size_t i = 1; i < boundary.size(); ++i) {
                    if (utils::distance(boundary[i - 1], boundary[i]) >
                        ui_config.max_rail_segment_length) {
                        continue;
                    }
                    draw_world_segment(boundary[i - 1], boundary[i], line_col, 2.0f);
                }
                if (track.is_closed_loop &&
                    boundary.size() >= 3 &&
                    utils::distance(boundary.back(), boundary.front()) <=
                        ui_config.max_rail_segment_length) {
                    draw_world_segment(boundary.back(), boundary.front(), line_col, 2.0f);
                }
            };

            draw_raw_boundary(
                track.left_boundary,
                cone_color_to_imgui(utils::ConeColor::Blue, 210)
            );
            draw_raw_boundary(
                track.right_boundary,
                cone_color_to_imgui(utils::ConeColor::Yellow, 210)
            );
        }
    }

    if (options.show_spline && track.has_valid_spline()) {
        const std::vector<UiTrackSplineSample>& samples = track.spline_samples;
        const ImU32 spline_col = track.is_closed_loop
            ? IM_COL32(85, 255, 190, 240)
            : IM_COL32(145, 235, 255, 230);
        const float spline_w = track.is_closed_loop ? 2.5f : 2.1f;

        for (size_t i = 1; i < samples.size(); ++i) {
            draw_world_segment(
                samples[i - 1].position,
                samples[i].position,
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
            const Eigen::Vector2d center_m = utils::siValue(sp.position);
            const utils::Position2d tip_w = utils::pos2d(center_m + 0.35 * fwd);
            const utils::Position2d wing_l_w =
                utils::pos2d(center_m - 0.25 * fwd + 0.24 * left);
            const utils::Position2d wing_r_w =
                utils::pos2d(center_m - 0.25 * fwd - 0.24 * left);

            draw_world_segment(wing_l_w, tip_w, spline_col, 1.6f);
            draw_world_segment(wing_r_w, tip_w, spline_col, 1.6f);
        }
    }
}

// Renders persistent global SLAM landmarks transformed into the vehicle frame $\mathcal{F}_v$.
void draw_global_landmarks_local(
    ImDrawList* draw_list,
    const MapViewport& tf,
    const SlamFrameData& slam_snapshot,
    const LocalMapDisplayOptions& options,
    const UiConfig& ui_config
) {
    const geometry::Pose2d& current_pose = slam_snapshot.current_pose;
    const double neg_yaw = -utils::siValue(current_pose.yaw);
    const double c = std::cos(neg_yaw);
    const double s = std::sin(neg_yaw);
    Eigen::Matrix2d rot_veh_from_world;
    rot_veh_from_world << c, -s, s, c;

    for (const UiLandmark& lm : slam_snapshot.landmarks) {
        if (!lm.is_active()) {
            continue;
        }
        const utils::Position2d pos_veh = current_pose.inverse_transform_point(lm.position);
        if (!is_point_near_local_bounds(pos_veh, ui_config.local_map)) {
            continue;
        }

        const bool is_confirmed = (lm.status == UiLandmarkStatus::Confirmed);
        const bool observed_now = lm.is_observed_in_frame(slam_snapshot.frame_index);

        if (options.show_ellipses) {
            const Eigen::Matrix2d cov_veh =
                rot_veh_from_world * utils::siValue(lm.marginal_covariance) *
                rot_veh_from_world.transpose();
            const uint8_t fill_a = is_confirmed
                ? (observed_now ? 45 : 22)
                : (observed_now ? 26 : 12);
            const uint8_t stroke_a = is_confirmed
                ? (observed_now ? 215 : 135)
                : (observed_now ? 165 : 95);
            draw_covariance_ellipse(
                draw_list,
                tf,
                pos_veh,
                cov_veh,
                ui_config.ellipse_sigma,
                cone_color_to_imgui(lm.color, fill_a),
                cone_color_to_imgui(lm.color, stroke_a),
                is_confirmed ? 1.4f : 1.0f
            );
        }

        const ImVec2 pt_px = tf.to_screen(pos_veh);
        if (is_confirmed) {
            draw_list->AddCircleFilled(
                pt_px,
                4.8f,
                cone_color_to_imgui(lm.color, observed_now ? 255 : 195),
                16
            );
            draw_list->AddCircle(
                pt_px,
                5.6f,
                IM_COL32(245, 250, 255, observed_now ? 245 : 155),
                16,
                1.3f
            );
        } else {
            draw_list->AddCircle(
                pt_px,
                4.3f,
                cone_color_to_imgui(lm.color, observed_now ? 235 : 155),
                16,
                1.6f
            );
            draw_list->AddCircleFilled(
                pt_px,
                1.7f,
                cone_color_to_imgui(lm.color, observed_now ? 235 : 145),
                10
            );
        }

        if (options.show_labels) {
            const std::string label = is_confirmed
                ? std::format("L#{}", lm.id)
                : std::format("L#{}?", lm.id);
            draw_list->AddText(
                ImVec2(pt_px.x + 7.5f, pt_px.y + 1.0f),
                observed_now ? IM_COL32(235, 245, 255, 235) : IM_COL32(190, 202, 218, 180),
                label.c_str()
            );
        }
    }
}

// Renders a single UiTrack's optional $k\sigma$ covariance ellipse, displacement vector, and TrackId badge.
void draw_tracked_cone(
    ImDrawList* draw_list,
    const MapViewport& tf,
    const UiTrack& track,
    const LocalMapDisplayOptions& options,
    const UiConfig& ui_config
) {
    const bool is_coasting = (track.missed_frames > 0);
    if (is_coasting && track.missed_frames > ui_config.max_coasting_frames) {
        return;
    }

    const bool is_confirmed = (track.state == UiTrackState::Confirmed);
    const uint8_t fill_alpha = is_coasting ? 18 : (is_confirmed ? 50 : 28);
    const uint8_t stroke_alpha = is_coasting ? 110 : (is_confirmed ? 225 : 150);
    const ImU32 fill_col = cone_color_to_imgui(track.color, fill_alpha);
    const ImU32 stroke_col = cone_color_to_imgui(track.color, stroke_alpha);
    const ImU32 center_col = cone_color_to_imgui(track.color, is_coasting ? 160 : 255);

    if (options.show_ellipses) {
        draw_covariance_ellipse(
            draw_list,
            tf,
            track.position,
            utils::siValue(track.position_covariance),
            ui_config.ellipse_sigma,
            fill_col,
            stroke_col,
            is_confirmed ? 1.6f : 1.0f
        );
    }

    const ImVec2 center_px = tf.to_screen(track.position);
    if (!is_coasting && track.prev_matched_position.has_value()) {
        const ImVec2 prev_px = tf.to_screen(*track.prev_matched_position);
        draw_list->AddLine(prev_px, center_px, IM_COL32(200, 220, 240, 155), 1.3f);
    }

    if (is_coasting) {
        draw_list->AddCircle(center_px, 4.5f, center_col, 16, 1.5f);
    } else {
        draw_list->AddCircleFilled(center_px, is_confirmed ? 4.4f : 3.4f, center_col, 16);
        if (options.show_global_cones) {
            draw_list->AddCircle(
                center_px,
                6.4f,
                IM_COL32(85, 245, 255, is_confirmed ? 225 : 155),
                16,
                1.4f
            );
        }
    }

    if (options.show_labels) {
        const std::string id_label = is_coasting
            ? std::format("#{}~", track.id)
            : (is_confirmed ? std::format("#{}", track.id) : std::format("#{}?", track.id));
        draw_list->AddText(
            ImVec2(center_px.x + 7.0f, center_px.y - 11.0f),
            is_coasting ? IM_COL32(180, 195, 210, 185) : IM_COL32(190, 245, 255, 240),
            id_label.c_str()
        );
    }
}

// Highlights observations flagged as AmbiguousRejected with a bright magenta warning ring.
void draw_ambiguous_observations(
    ImDrawList* draw_list,
    const MapViewport& tf,
    const std::vector<UiAmbiguousObservation>& ambiguous
) {
    const ImU32 amb_col = IM_COL32(255, 50, 220, 240);
    for (const UiAmbiguousObservation& obs : ambiguous) {
        const ImVec2 pt_px = tf.to_screen(obs.position);
        draw_list->AddCircle(pt_px, 7.5f, amb_col, 16, 2.0f);
        draw_list->AddText(ImVec2(pt_px.x + 8.0f, pt_px.y - 7.0f), amb_col, "AMB!");
    }
}

} // namespace

void draw_local_map_panel(
    const char* panel_id,
    const char* title,
    const FrameTexture& bev_tex,
    const VisionFrameData& vision_snapshot,
    const SlamFrameData& slam_snapshot,
    const camera::CameraCalibration& calibration,
    ImVec2 panel_size,
    LocalMapDisplayOptions& options,
    const UiConfig& ui_config
) {
    if (ImGui::BeginChild(panel_id, panel_size, ImGuiChildFlags_Borders)) {
        ImGui::TextUnformatted(title);
        draw_wrapping_checkbox("Camera", &options.show_camera_projection, 10.0f);
        draw_wrapping_checkbox("Local", &options.show_local_cones, 8.0f);
        draw_wrapping_checkbox("Global", &options.show_global_cones, 8.0f);
        draw_wrapping_checkbox("Ellipses", &options.show_ellipses, 8.0f);
        draw_wrapping_checkbox("Edges", &options.show_track_edges, 8.0f);
        draw_wrapping_checkbox("Smooth", &options.spline_boundaries, 8.0f);
        draw_wrapping_checkbox("Spline", &options.show_spline, 8.0f);
        draw_wrapping_checkbox("IDs", &options.show_labels, 8.0f);
        ImGui::Separator();

        const ImVec2 avail = ImGui::GetContentRegionAvail();
        if (avail.x > 10.0f && avail.y > 10.0f) {
            const ImVec2 canvas_min = ImGui::GetCursorScreenPos();
            const ImVec2 canvas_max(canvas_min.x + avail.x, canvas_min.y + avail.y);

            const LocalMapUiConfig& lm_cfg = ui_config.local_map;
            const double span_x_m = utils::siValue(lm_cfg.max_x - lm_cfg.min_x);
            const double span_y_m = utils::siValue(2.0 * lm_cfg.half_y);
            const float pad_px = 12.0f;
            const float usable_w = std::max(1.0f, avail.x - 2.0f * pad_px);
            const float usable_h = std::max(1.0f, avail.y - 2.0f * pad_px);
            const float px_per_m = std::min(
                usable_w / static_cast<float>(span_y_m),
                usable_h / static_cast<float>(span_x_m)
            );

            const float bottom_margin_m = static_cast<float>(utils::siValue(-lm_cfg.min_x));
            const MapViewport tf{
                .origin_px = ImVec2(
                    canvas_min.x + avail.x * 0.5f,
                    canvas_max.y - pad_px - bottom_margin_m * px_per_m
                ),
                .px_per_m = px_per_m
            };

            ImDrawList* draw_list = ImGui::GetWindowDrawList();
            draw_list->PushClipRect(canvas_min, canvas_max, true);

            draw_map_background(
                draw_list,
                canvas_min,
                canvas_max,
                tf,
                bev_tex,
                options.show_camera_projection,
                calibration,
                lm_cfg
            );

            if (options.show_track_edges || options.show_spline) {
                draw_local_track_overlays(
                    draw_list,
                    tf,
                    slam_snapshot,
                    options,
                    ui_config
                );
            }

            if (options.show_global_cones) {
                draw_global_landmarks_local(
                    draw_list,
                    tf,
                    slam_snapshot,
                    options,
                    ui_config
                );
            }

            if (options.show_local_cones) {
                for (const UiTrack& track : vision_snapshot.tracks) {
                    draw_tracked_cone(draw_list, tf, track, options, ui_config);
                }
                draw_ambiguous_observations(
                    draw_list,
                    tf,
                    vision_snapshot.ambiguous_observations
                );
            }

            draw_vehicle_marker(draw_list, tf);

            draw_list->PopClipRect();
            ImGui::Dummy(avail);
        }
    }
    ImGui::EndChild();
}

} // namespace ui
