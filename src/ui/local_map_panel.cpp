#include "ui/local_map_panel.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <format>
#include <string>

#include "ui/map_canvas.hpp"

namespace ui {

// Draws metric grid lines, distance labels, calibrated camera FOV frustum, and the ego vehicle marker.
static void draw_map_background(
    ImDrawList* draw_list,
    ImVec2 canvas_min,
    ImVec2 canvas_max,
    const MapViewport& tf,
    const mapping::CameraCalibration& calibration,
    const LocalMapUiConfig& cfg
) {
    // Fill dark background for the 2D map viewport.
    draw_list->AddRectFilled(
        canvas_min,
        canvas_max,
        IM_COL32(12, 15, 20, 255),
        4.0f
    );

    const ImU32 grid_col = IM_COL32(42, 48, 58, 255);
    const ImU32 axis_col = IM_COL32(75, 85, 100, 255);
    const ImU32 text_col = IM_COL32(150, 160, 175, 220);

    const utils::Length safe_grid_step = std::max(utils::length(0.25), cfg.grid_step);

    // Draw horizontal grid lines at longitudinal increments along $+X_v$.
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

    // Draw vertical grid lines at lateral increments along $+Y_v$ (left) and $-Y_v$ (right).
    for (utils::Length y_line = -cfg.half_y;
         y_line <= cfg.half_y;
         y_line += safe_grid_step) {
        const ImVec2 bottom_pt = tf.to_screen(utils::vector2(cfg.min_x, y_line));
        const ImVec2 top_pt = tf.to_screen(utils::vector2(cfg.max_x, y_line));
        const ImU32 col = (y_line == utils::length(0.0)) ? axis_col : grid_col;
        draw_list->AddLine(bottom_pt, top_pt, col, 1.0f);
    }

    // Draw calibrated camera horizontal FOV boundary rays from $(X_{\text{cam}}, Y_{\text{cam}})$:
    // $$ \psi_{\pm} = \psi_{\text{cam}} \pm \frac{\text{HFOV}}{2}, \quad Y_{\pm}(X_{\max}) = Y_{\text{cam}} + (X_{\max} - X_{\text{cam}})\tan(\psi_{\pm}) $$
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
    const ImU32 fov_col = IM_COL32(80, 150, 140, 90);
    draw_list->AddLine(cam_origin_pt, fov_left_pt, fov_col, 1.2f);
    draw_list->AddLine(cam_origin_pt, fov_right_pt, fov_col, 1.2f);

    draw_vehicle_marker(draw_list, tf);
}

// Renders a single ConeTrack's $k\sigma$ covariance ellipse, displacement vector, and TrackId badge.
static void draw_tracked_cone(
    ImDrawList* draw_list,
    const MapViewport& tf,
    const tracking::ConeTrack& track,
    const UiConfig& ui_config
) {
    const bool is_coasting = (track.missed_frames > 0);
    if (is_coasting && track.missed_frames > ui_config.max_coasting_frames) {
        return;
    }

    const bool is_confirmed = (track.state == tracking::TrackState::Confirmed);
    const uint8_t fill_alpha = is_coasting ? 18 : (is_confirmed ? 50 : 28);
    const uint8_t stroke_alpha = is_coasting ? 110 : (is_confirmed ? 225 : 150);
    const ImU32 fill_col = cone_color_to_imgui(track.color, fill_alpha);
    const ImU32 stroke_col = cone_color_to_imgui(track.color, stroke_alpha);
    const ImU32 center_col = cone_color_to_imgui(track.color, is_coasting ? 160 : 255);

    draw_covariance_ellipse(
        draw_list,
        tf,
        track.position,
        utils::siValue(track.position_covariance()),
        ui_config.ellipse_sigma,
        fill_col,
        stroke_col,
        is_confirmed ? 1.6f : 1.0f
    );

    const ImVec2 center_px = tf.to_screen(track.position);

    // Draw inter-frame displacement trail for matched tracks.
    if (!is_coasting && track.prev_matched_position.has_value()) {
        const ImVec2 prev_px = tf.to_screen(*track.prev_matched_position);
        draw_list->AddLine(prev_px, center_px, IM_COL32(200, 220, 240, 140), 1.3f);
    }

    if (is_coasting) {
        draw_list->AddCircle(center_px, 4.5f, center_col, 16, 1.5f);
    } else {
        draw_list->AddCircleFilled(center_px, is_confirmed ? 4.8f : 3.6f, center_col, 16);
    }

    const std::string id_label = is_coasting
        ? std::format("#{}~", track.id)
        : (is_confirmed
            ? std::format("#{}", track.id)
            : std::format("#{}?", track.id));
    draw_list->AddText(
        ImVec2(center_px.x + 6.0f, center_px.y - 7.0f),
        is_coasting ? IM_COL32(180, 195, 210, 185) : IM_COL32(235, 240, 250, 235),
        id_label.c_str()
    );
}

// Highlights observations flagged as AmbiguousRejected with a bright magenta warning ring.
static void draw_ambiguous_observations(
    ImDrawList* draw_list,
    const MapViewport& tf,
    const std::vector<tracking::ObservationAssociation>& associations
) {
    const ImU32 amb_col = IM_COL32(255, 50, 220, 240);
    for (const tracking::ObservationAssociation& assoc : associations) {
        if (assoc.status != tracking::AssociationStatus::AmbiguousRejected) {
            continue;
        }
        const ImVec2 pt_px = tf.to_screen(assoc.observation.position);
        draw_list->AddCircle(pt_px, 7.5f, amb_col, 16, 2.0f);
        draw_list->AddText(
            ImVec2(pt_px.x + 8.0f, pt_px.y - 7.0f),
            amb_col,
            "AMB!"
        );
    }
}

void draw_local_map_panel(
    const char* panel_id,
    const char* title,
    const std::vector<tracking::ConeTrack>& tracks,
    const std::vector<tracking::ObservationAssociation>& associations,
    const tracking::TrackingDiagnostics& diagnostics,
    const mapping::CameraCalibration& calibration,
    ImVec2 panel_size,
    const UiConfig& ui_config
) {
    if (ImGui::BeginChild(panel_id, panel_size, ImGuiChildFlags_Borders)) {
        ImGui::Text(
            "%s (%zu confirmed, %zu tentative)",
            title,
            diagnostics.confirmed_tracks,
            diagnostics.tentative_tracks
        );
        ImGui::Separator();

        const ImVec2 avail = ImGui::GetContentRegionAvail();
        if (avail.x > 10.0f && avail.y > 10.0f) {
            const ImVec2 canvas_min = ImGui::GetCursorScreenPos();
            const ImVec2 canvas_max(
                canvas_min.x + avail.x,
                canvas_min.y + avail.y
            );

            // Compute uniform pixels-per-meter scale preserving aspect ratio:
            // $$ s = \min\left(\frac{W_{\text{usable}}}{2 Y_{\text{half}}},\; \frac{H_{\text{usable}}}{X_{\max} - X_{\min}}\right) $$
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

            // Place vehicle $(0, 0)$ horizontally centered and offset from the bottom by $-X_{\min}$.
            const float bottom_margin_m = static_cast<float>(
                utils::siValue(-lm_cfg.min_x)
            );
            const MapViewport tf{
                .origin_px = ImVec2(
                    canvas_min.x + avail.x * 0.5f,
                    canvas_max.y - pad_px - bottom_margin_m * px_per_m
                ),
                .px_per_m = px_per_m
            };

            ImDrawList* draw_list = ImGui::GetWindowDrawList();
            draw_list->PushClipRect(canvas_min, canvas_max, true);

            draw_map_background(draw_list, canvas_min, canvas_max, tf, calibration, lm_cfg);
            for (const tracking::ConeTrack& track : tracks) {
                draw_tracked_cone(draw_list, tf, track, ui_config);
            }
            draw_ambiguous_observations(draw_list, tf, associations);

            draw_list->PopClipRect();
            ImGui::Dummy(avail);
        }
    }
    ImGui::EndChild();
}

} // namespace ui
