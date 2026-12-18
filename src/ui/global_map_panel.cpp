#include "ui/global_map_panel.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <format>
#include <string>

#include "ui/map_canvas.hpp"

namespace ui {

namespace {

// Holds the 2D world viewport transform and visible coordinate bounds in meters.
struct WorldViewportTransform {
    MapViewport viewport{};
    double min_x_m{-5.0};
    double max_x_m{25.0};
    double min_y_m{-15.0};
    double max_y_m{15.0};
};

// Number of frames (~3s at 30 FPS) to display the transient before/after loop-closure correction overlay.
// Returns true when the transient before/after loop-closure trajectory and landmark shift overlay should be shown.
[[nodiscard]] bool is_closure_correction_overlay_active(
    const SlamSnapshot& snapshot,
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

// Computes an auto-framing WorldViewportTransform that encompasses the trajectory and confirmed/inlier cones,
// quantizing span steps so transient far-field detections do not cause viewport zoom jitter.
[[nodiscard]] WorldViewportTransform compute_world_viewport(
    ImVec2 canvas_min,
    ImVec2 canvas_max,
    const SlamSnapshot& snapshot,
    const GlobalMapUiConfig& gm_cfg
) noexcept {
    double min_x = -2.0;
    double max_x = 18.0;
    double min_y = -10.0;
    double max_y = 10.0;

    auto expand_bounds = [&](const utils::Position2d& pt) {
        const double x = utils::siValue(utils::x(pt));
        const double y = utils::siValue(utils::y(pt));
        if (std::isfinite(x) && std::isfinite(y)) {
            min_x = std::min(min_x, x);
            max_x = std::max(max_x, x);
            min_y = std::min(min_y, y);
            max_y = std::max(max_y, y);
        }
    };

    expand_bounds(snapshot.odometry.current_pose.translation);
    for (const UiTrajectoryNode& opt_node : snapshot.optimized_trajectory) {
        expand_bounds(opt_node.world_from_vehicle.translation);
    }
    for (const utils::Position2d& raw_pt : snapshot.raw_odometry_positions) {
        expand_bounds(raw_pt);
    }
    if (is_closure_correction_overlay_active(snapshot, gm_cfg.closure_overlay_display_frames)) {
        for (const utils::Position2d& pre_pt :
             snapshot.closure_correction->before_trajectory_positions) {
            expand_bounds(pre_pt);
        }
    }
    for (const UiLandmark& lm : snapshot.landmarks) {
        if (lm.is_active()) {
            expand_bounds(lm.position);
        }
    }
    for (const planning::SplineSamplePoint& sp :
         snapshot.track_reconstruction.spline.samples) {
        expand_bounds(sp.position);
    }
    if (snapshot.landmarks.empty()) {
        for (const WorldProjectedCone& cone : snapshot.current_world_cones) {
            if (cone.is_registration_inlier ||
                cone.state == tracking::TrackState::Confirmed) {
                expand_bounds(cone.world_position);
            }
        }
    }
    expand_bounds(snapshot.odometry.current_pose.translation);

    const double margin_m = utils::siValue(gm_cfg.margin);
    min_x -= margin_m;
    max_x += margin_m;
    min_y -= margin_m;
    max_y += margin_m;

    // Quantize spans upward to 4m increments to prevent frame-to-frame zoom jitter.
    constexpr double quant_step_m = 4.0;
    const double min_span_m = utils::siValue(gm_cfg.min_span);
    const double span_x = std::ceil(std::max(min_span_m, max_x - min_x) / quant_step_m) * quant_step_m;
    const double span_y = std::ceil(std::max(min_span_m, max_y - min_y) / quant_step_m) * quant_step_m;
    const double center_x = 0.5 * (min_x + max_x);
    const double center_y = 0.5 * (min_y + max_y);

    const float pad_px = 10.0f;
    const float avail_w = std::max(1.0f, (canvas_max.x - canvas_min.x) - 2.0f * pad_px);
    const float avail_h = std::max(1.0f, (canvas_max.y - canvas_min.y) - 2.0f * pad_px);
    const float px_per_m = std::min(
        avail_w / static_cast<float>(span_y),
        avail_h / static_cast<float>(span_x)
    );

    const float screen_center_x = 0.5f * (canvas_min.x + canvas_max.x);
    const float screen_center_y = 0.5f * (canvas_min.y + canvas_max.y);

    // Since $u_s = u_0 - s Y_w$ and $v_s = v_0 - s X_w$, placing $(center_x, center_y)$ at screen center yields:
    const ImVec2 origin_px(
        screen_center_x + static_cast<float>(center_y) * px_per_m,
        screen_center_y + static_cast<float>(center_x) * px_per_m
    );

    const double half_vis_y = static_cast<double>(avail_w) / (2.0 * static_cast<double>(px_per_m));
    const double half_vis_x = static_cast<double>(avail_h) / (2.0 * static_cast<double>(px_per_m));

    return WorldViewportTransform{
        .viewport = MapViewport{
            .origin_px = origin_px,
            .px_per_m = px_per_m
        },
        .min_x_m = center_x - half_vis_x,
        .max_x_m = center_x + half_vis_x,
        .min_y_m = center_y - half_vis_y,
        .max_y_m = center_y + half_vis_y
    };
}

// Selects a clean metric grid spacing (5m, 10m, 25m) based on viewport span.
[[nodiscard]] double choose_grid_step_m(const WorldViewportTransform& tf) noexcept {
    const double max_span = std::max(tf.max_x_m - tf.min_x_m, tf.max_y_m - tf.min_y_m);
    if (max_span > 160.0) {
        return 25.0;
    }
    if (max_span > 75.0) {
        return 10.0;
    }
    return 5.0;
}

// Draws the dark map background, adaptive metric grid lines, and world origin axes.
void draw_world_grid(
    ImDrawList* draw_list,
    ImVec2 canvas_min,
    ImVec2 canvas_max,
    const WorldViewportTransform& tf
) {
    draw_list->AddRectFilled(
        canvas_min,
        canvas_max,
        IM_COL32(10, 13, 18, 255),
        4.0f
    );

    const double step_m = choose_grid_step_m(tf);
    const ImU32 grid_col = IM_COL32(36, 42, 52, 255);
    const ImU32 axis_col = IM_COL32(70, 82, 98, 255);
    const ImU32 text_col = IM_COL32(135, 145, 160, 200);

    const double first_x = std::floor(tf.min_x_m / step_m) * step_m;
    for (double x_m = first_x; x_m <= tf.max_x_m; x_m += step_m) {
        const bool is_origin = (std::abs(x_m) < 1.0e-3);
        const ImVec2 p0 = tf.viewport.to_screen(utils::pos2d(x_m, tf.max_y_m));
        const ImVec2 p1 = tf.viewport.to_screen(utils::pos2d(x_m, tf.min_y_m));
        draw_list->AddLine(p0, p1, is_origin ? axis_col : grid_col, 1.0f);

        if (!is_origin) {
            const std::string label = std::format("{:.0f}m", x_m);
            draw_list->AddText(
                ImVec2(canvas_min.x + 6.0f, p0.y - 14.0f),
                text_col,
                label.c_str()
            );
        }
    }

    const double first_y = std::floor(tf.min_y_m / step_m) * step_m;
    for (double y_m = first_y; y_m <= tf.max_y_m; y_m += step_m) {
        const bool is_origin = (std::abs(y_m) < 1.0e-3);
        const ImVec2 p0 = tf.viewport.to_screen(utils::pos2d(tf.min_x_m, y_m));
        const ImVec2 p1 = tf.viewport.to_screen(utils::pos2d(tf.max_x_m, y_m));
        draw_list->AddLine(p0, p1, is_origin ? axis_col : grid_col, 1.0f);
    }
}

// Draws currently observed cones projected into the world frame with their world uncertainty ellipses.
void draw_world_cones(
    ImDrawList* draw_list,
    const MapViewport& viewport,
    const std::vector<WorldProjectedCone>& world_cones,
    double ellipse_sigma
) {
    for (const WorldProjectedCone& cone : world_cones) {
        const uint8_t fill_a = cone.is_registration_inlier ? 45 : 22;
        const uint8_t stroke_a = cone.is_registration_inlier ? 215 : 120;

        draw_covariance_ellipse(
            draw_list,
            viewport,
            cone.world_position,
            utils::siValue(cone.world_covariance),
            ellipse_sigma,
            cone_color_to_imgui(cone.color, fill_a),
            cone_color_to_imgui(cone.color, stroke_a),
            cone.is_registration_inlier ? 1.5f : 1.0f
        );

        const ImVec2 pt_px = viewport.to_screen(cone.world_position);
        draw_list->AddCircleFilled(
            pt_px,
            cone.is_registration_inlier ? 4.2f : 3.2f,
            cone_color_to_imgui(cone.color, 245),
            14
        );
        draw_list->AddCircle(
            pt_px,
            6.2f,
            IM_COL32(120, 245, 255, 220),
            16,
            1.4f
        );

        const std::string label = std::format("T#{}", cone.track_id);
        draw_list->AddText(
            ImVec2(pt_px.x + 7.0f, pt_px.y - 7.0f),
            IM_COL32(235, 242, 252, 235),
            label.c_str()
        );
    }
}

// Renders a single Rejected landmark with a muted red 'X' marker and optional recent-rejection ellipse.
void draw_rejected_landmark(
    ImDrawList* draw_list,
    const MapViewport& viewport,
    const UiLandmark& lm,
    uint64_t current_frame,
    const UiConfig& ui_config
) {
    const bool recently_rejected =
        (current_frame <= lm.last_observed_frame + ui_config.global_map.recent_rejection_display_frames);
    if (recently_rejected) {
        draw_covariance_ellipse(
            draw_list,
            viewport,
            lm.position,
            utils::siValue(lm.marginal_covariance),
            ui_config.ellipse_sigma,
            IM_COL32(175, 75, 75, 14),
            IM_COL32(205, 95, 95, 65),
            1.0f
        );
    }

    const ImVec2 pt_px = viewport.to_screen(lm.position);
    constexpr float cross_r = 3.2f;
    const ImU32 rej_col = recently_rejected
        ? IM_COL32(225, 95, 95, 185)
        : IM_COL32(195, 85, 85, 120);
    draw_list->AddLine(
        ImVec2(pt_px.x - cross_r, pt_px.y - cross_r),
        ImVec2(pt_px.x + cross_r, pt_px.y + cross_r),
        rej_col,
        1.4f
    );
    draw_list->AddLine(
        ImVec2(pt_px.x - cross_r, pt_px.y + cross_r),
        ImVec2(pt_px.x + cross_r, pt_px.y - cross_r),
        rej_col,
        1.4f
    );
}

// Renders a single Tentative landmark with a hollow ring, marginal covariance ellipse,
// and an outer detection ring + 'L#<id>?' label when actively observed in the current frame.
void draw_tentative_landmark(
    ImDrawList* draw_list,
    const MapViewport& viewport,
    const UiLandmark& lm,
    ImVec2 vehicle_px,
    uint64_t current_frame,
    double ellipse_sigma
) {
    const bool observed_now = lm.is_observed_in_frame(current_frame);
    const ImVec2 pt_px = viewport.to_screen(lm.position);
    if (observed_now) {
        draw_list->AddLine(
            vehicle_px,
            pt_px,
            cone_color_to_imgui(lm.color, 95),
            1.2f
        );
    }

    draw_covariance_ellipse(
        draw_list,
        viewport,
        lm.position,
        utils::siValue(lm.marginal_covariance),
        ellipse_sigma,
        cone_color_to_imgui(lm.color, observed_now ? 32 : 14),
        cone_color_to_imgui(lm.color, observed_now ? 185 : 100),
        observed_now ? 1.3f : 1.0f
    );

    draw_list->AddCircle(
        pt_px,
        4.6f,
        cone_color_to_imgui(lm.color, observed_now ? 245 : 145),
        16,
        1.8f
    );
    draw_list->AddCircleFilled(
        pt_px,
        1.8f,
        cone_color_to_imgui(lm.color, observed_now ? 235 : 135),
        10
    );

    if (observed_now) {
        draw_list->AddCircle(
            pt_px,
            6.8f,
            IM_COL32(120, 245, 255, 215),
            16,
            1.4f
        );
        const std::string label =
            std::format("L#{}? ({})", lm.id, lm.observation_count);
        draw_list->AddText(
            ImVec2(pt_px.x + 8.0f, pt_px.y - 7.0f),
            IM_COL32(235, 215, 155, 235),
            label.c_str()
        );
    }
}

// Renders a single Confirmed landmark with a solid marker, white ring, marginal covariance ellipse,
// and an outer detection highlight ring, sightline ray, and 'L#<id>' label when actively observed in the current frame.
void draw_confirmed_landmark(
    ImDrawList* draw_list,
    const MapViewport& viewport,
    const UiLandmark& lm,
    ImVec2 vehicle_px,
    uint64_t current_frame,
    double ellipse_sigma
) {
    const bool observed_now = lm.is_observed_in_frame(current_frame);
    const ImVec2 pt_px = viewport.to_screen(lm.position);

    if (observed_now) {
        draw_list->AddLine(
            vehicle_px,
            pt_px,
            cone_color_to_imgui(lm.color, 110),
            1.3f
        );
        draw_covariance_ellipse(
            draw_list,
            viewport,
            lm.position,
            utils::siValue(lm.latest_observation_covariance),
            ellipse_sigma,
            IM_COL32(0, 0, 0, 0),
            cone_color_to_imgui(lm.color, 75),
            0.9f
        );
    }

    draw_covariance_ellipse(
        draw_list,
        viewport,
        lm.position,
        utils::siValue(lm.marginal_covariance),
        ellipse_sigma,
        cone_color_to_imgui(lm.color, observed_now ? 55 : 24),
        cone_color_to_imgui(lm.color, observed_now ? 235 : 135),
        observed_now ? 1.7f : 1.2f
    );

    draw_list->AddCircleFilled(
        pt_px,
        4.8f,
        cone_color_to_imgui(lm.color, observed_now ? 255 : 175),
        16
    );
    draw_list->AddCircle(
        pt_px,
        5.5f,
        IM_COL32(245, 250, 255, observed_now ? 245 : 130),
        16,
        1.2f
    );

    if (observed_now) {
        draw_list->AddCircle(
            pt_px,
            7.2f,
            IM_COL32(120, 245, 255, 230),
            16,
            1.5f
        );
        const std::string label = std::format("L#{}", lm.id);
        draw_list->AddText(
            ImVec2(pt_px.x + 8.5f, pt_px.y - 7.0f),
            IM_COL32(235, 242, 252, 245),
            label.c_str()
        );
    }
}

// Draws persistent global landmarks layered so historical landmarks are drawn first and currently observed landmarks on top.
void draw_persistent_landmarks(
    ImDrawList* draw_list,
    const MapViewport& viewport,
    const SlamSnapshot& snapshot,
    const UiConfig& ui_config
) {
    if (snapshot.landmarks.empty()) {
        draw_world_cones(
            draw_list,
            viewport,
            snapshot.current_world_cones,
            ui_config.ellipse_sigma
        );
        return;
    }

    const ImVec2 vehicle_px =
        viewport.to_screen(snapshot.odometry.current_pose.translation);

    for (const UiLandmark& lm : snapshot.landmarks) {
        if (lm.status == mapping::LandmarkStatus::Rejected) {
            draw_rejected_landmark(draw_list, viewport, lm, snapshot.frame_index, ui_config);
        }
    }
    for (const UiLandmark& lm : snapshot.landmarks) {
        if (lm.status == mapping::LandmarkStatus::Tentative &&
            !lm.is_observed_in_frame(snapshot.frame_index)) {
            draw_tentative_landmark(
                draw_list,
                viewport,
                lm,
                vehicle_px,
                snapshot.frame_index,
                ui_config.ellipse_sigma
            );
        }
    }
    for (const UiLandmark& lm : snapshot.landmarks) {
        if (lm.status == mapping::LandmarkStatus::Confirmed &&
            !lm.is_observed_in_frame(snapshot.frame_index)) {
            draw_confirmed_landmark(
                draw_list,
                viewport,
                lm,
                vehicle_px,
                snapshot.frame_index,
                ui_config.ellipse_sigma
            );
        }
    }
    for (const UiLandmark& lm : snapshot.landmarks) {
        if (lm.status == mapping::LandmarkStatus::Tentative &&
            lm.is_observed_in_frame(snapshot.frame_index)) {
            draw_tentative_landmark(
                draw_list,
                viewport,
                lm,
                vehicle_px,
                snapshot.frame_index,
                ui_config.ellipse_sigma
            );
        }
    }
    for (const UiLandmark& lm : snapshot.landmarks) {
        if (lm.status == mapping::LandmarkStatus::Confirmed &&
            lm.is_observed_in_frame(snapshot.frame_index)) {
            draw_confirmed_landmark(
                draw_list,
                viewport,
                lm,
                vehicle_px,
                snapshot.frame_index,
                ui_config.ellipse_sigma
            );
        }
    }
}

// Draws a compact legend in the top-right corner of the global map canvas showing LandmarkStatus symbols,
// loop-closure overlays, and lap completion status.
void draw_landmark_status_legend(
    ImDrawList* draw_list,
    ImVec2 canvas_min,
    ImVec2 canvas_max,
    const SlamSnapshot& snapshot,
    uint64_t closure_overlay_display_frames
) {
    const mapping::GlobalMapDiagnostics& diag = snapshot.map_diagnostics;
    const loop_closure::LoopClosureDiagnostics& lcdiag = snapshot.loop_closure.diagnostics;
    const planning::TrackReconstructionResult& recon = snapshot.track_reconstruction;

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

    // Row 1: Confirmed
    const float y_conf = y0 + 14.0f;
    draw_list->AddCircleFilled(ImVec2(marker_x, y_conf), 4.2f, IM_COL32(65, 165, 255, 250), 14);
    draw_list->AddCircle(ImVec2(marker_x, y_conf), 5.0f, IM_COL32(245, 250, 255, 225), 14, 1.2f);
    const std::string conf_str = std::format("Confirmed ({})", diag.confirmed_landmarks);
    draw_list->AddText(ImVec2(text_x, y_conf - 7.0f), IM_COL32(235, 242, 252, 235), conf_str.c_str());

    // Row 2: Tentative
    const float y_tent = y0 + 33.0f;
    draw_list->AddCircle(ImVec2(marker_x, y_tent), 4.2f, IM_COL32(255, 215, 70, 235), 14, 1.8f);
    draw_list->AddCircleFilled(ImVec2(marker_x, y_tent), 1.6f, IM_COL32(255, 215, 70, 220), 10);
    const std::string tent_str = std::format("Tentative ({})", diag.tentative_landmarks);
    draw_list->AddText(ImVec2(text_x, y_tent - 7.0f), IM_COL32(235, 215, 155, 225), tent_str.c_str());

    // Row 3: Rejected
    const float y_rej = y0 + 52.0f;
    constexpr float cr = 3.5f;
    const ImU32 rej_col = IM_COL32(225, 95, 95, 200);
    draw_list->AddLine(ImVec2(marker_x - cr, y_rej - cr), ImVec2(marker_x + cr, y_rej + cr), rej_col, 1.5f);
    draw_list->AddLine(ImVec2(marker_x - cr, y_rej + cr), ImVec2(marker_x + cr, y_rej - cr), rej_col, 1.5f);
    const std::string rej_str = std::format("Rejected ({})", diag.rejected_landmarks);
    draw_list->AddText(ImVec2(text_x, y_rej - 7.0f), IM_COL32(215, 115, 115, 205), rej_str.c_str());

    // Row 4: Pre-Closure / Raw Odom Reference (mutually exclusive so only one reference line is shown at a time).
    const bool show_closure_ref =
        is_closure_correction_overlay_active(snapshot, closure_overlay_display_frames);
    const float y_raw = y0 + 71.0f;
    draw_list->AddLine(
        ImVec2(marker_x - 6.0f, y_raw),
        ImVec2(marker_x + 6.0f, y_raw),
        show_closure_ref
            ? IM_COL32(255, 145, 95, 200)
            : IM_COL32(150, 165, 190, 150),
        1.8f
    );
    draw_list->AddText(
        ImVec2(text_x, y_raw - 7.0f),
        show_closure_ref
            ? IM_COL32(255, 175, 130, 230)
            : IM_COL32(165, 178, 198, 210),
        show_closure_ref ? "Pre-Closure Ref" : "Raw Odom Ref"
    );

    // Row 5: Loop Closure Correspondences
    const float y_lc = y0 + 90.0f;
    draw_list->AddCircle(ImVec2(marker_x, y_lc), 4.6f, IM_COL32(60, 255, 165, 235), 14, 1.6f);
    const std::string lc_str = std::format(
        "Closure ({}/{})",
        lcdiag.active_inter_pass_matches,
        lcdiag.total_closures_verified
    );
    draw_list->AddText(ImVec2(text_x, y_lc - 7.0f), IM_COL32(140, 255, 200, 235), lc_str.c_str());

    // Row 6: Lap Completion Status
    const float y_lap = y0 + 109.0f;
    const ImU32 lap_col = lcdiag.lap_completed
        ? IM_COL32(55, 255, 155, 245)
        : IM_COL32(165, 185, 210, 215);
    draw_list->AddCircleFilled(ImVec2(marker_x, y_lap), 3.8f, lap_col, 12);
    const std::string lap_str = lcdiag.lap_completed
        ? std::format("LAP #{} COMPLETE", lcdiag.completed_lap_count)
        : std::format("Lap 1 ({:.0f}m)", utils::siValue(lcdiag.current_lap_distance));
    draw_list->AddText(ImVec2(text_x, y_lap - 7.0f), lap_col, lap_str.c_str());

    // Row 7: Reconstructed Track & Spline Status
    const float y_sp = y0 + 128.0f;
    const ImU32 sp_col = recon.is_closed_loop
        ? IM_COL32(95, 255, 195, 245)
        : (recon.has_valid_spline()
            ? IM_COL32(155, 235, 255, 230)
            : IM_COL32(135, 145, 165, 180));
    draw_list->AddLine(
        ImVec2(marker_x - 6.0f, y_sp),
        ImVec2(marker_x + 6.0f, y_sp),
        sp_col,
        2.2f
    );
    const std::string sp_str = recon.is_closed_loop
        ? std::format("Closed Spline ({:.0f}m)", utils::siValue(recon.spline.total_arc_length))
        : (recon.has_valid_spline()
            ? (recon.diagnostics.local_extension_cones_count > 0
                ? std::format(
                      "Partial ({:.0f}m, +{}L)",
                      utils::siValue(recon.spline.total_arc_length),
                      recon.diagnostics.local_extension_cones_count
                  )
                : std::format("Partial Spline ({:.0f}m)", utils::siValue(recon.spline.total_arc_length)))
            : std::string("Spline (Waiting)"));
    draw_list->AddText(ImVec2(text_x, y_sp - 7.0f), sp_col, sp_str.c_str());
}

// Draws reconstructed left/right track boundaries (smooth $C^2$ corridor splines or raw cone chords),
// drivable corridor ribbon, outlier cone markers, cross-track gates, discrete centerline, and fitted cubic spline.
void draw_reconstructed_track_and_spline(
    ImDrawList* draw_list,
    const MapViewport& viewport,
    const planning::TrackReconstructionResult& recon,
    bool use_spline_boundaries,
    bool show_raw_chords,
    utils::Length max_rail_segment_length
) {
    if (!recon.has_valid_spline()) {
        return;
    }

    const bool render_splines = use_spline_boundaries && recon.has_valid_boundary_corridor();

    // 0. Subtle translucent drivable corridor fill between left and right boundary splines.
    if (render_splines && recon.boundary_corridor.samples.size() >= 2) {
        const ImU32 corridor_fill = IM_COL32(75, 165, 210, 18);
        const std::vector<planning::CorridorSamplePoint>& cs = recon.boundary_corridor.samples;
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

    // 1. Subtle cross-track gate rungs connecting matched Left and Right boundary cones.
    const ImU32 gate_col = IM_COL32(125, 155, 195, 58);
    for (const planning::CenterlineWaypoint& wp : recon.selected_waypoints) {
        if (wp.left_cone_position.has_value() && wp.right_cone_position.has_value()) {
            draw_list->AddLine(
                viewport.to_screen(*wp.left_cone_position),
                viewport.to_screen(*wp.right_cone_position),
                gate_col,
                1.0f
            );
        }
    }

    // 2. Ordered Left (Blue) and Right (Yellow) track boundary polylines (primary when splines off, faint when A/B overlaid).
    auto draw_boundary_polyline = [&](const std::vector<planning::BoundaryCone>& boundary,
                                      ImU32 line_col,
                                      float width_px) {
        if (boundary.size() < 2) {
            return;
        }
        for (size_t i = 1; i < boundary.size(); ++i) {
            if (utils::distance(boundary[i - 1].position, boundary[i].position) >
                max_rail_segment_length) {
                continue;
            }
            draw_list->AddLine(
                viewport.to_screen(boundary[i - 1].position),
                viewport.to_screen(boundary[i].position),
                line_col,
                width_px
            );
        }
        if (recon.is_closed_loop &&
            boundary.size() >= 3 &&
            utils::distance(boundary.back().position, boundary.front().position) <=
                max_rail_segment_length) {
            draw_list->AddLine(
                viewport.to_screen(boundary.back().position),
                viewport.to_screen(boundary.front().position),
                line_col,
                width_px
            );
        }
    };

    if (!render_splines || show_raw_chords) {
        const uint8_t alpha = render_splines ? 80 : 185;
        const float width_px = render_splines ? 1.1f : 2.0f;
        draw_boundary_polyline(
            recon.left_boundary,
            cone_color_to_imgui(perception::ConeColor::Blue, alpha),
            width_px
        );
        draw_boundary_polyline(
            recon.right_boundary,
            cone_color_to_imgui(perception::ConeColor::Yellow, alpha),
            width_px
        );
    }

    // 2b. Smooth $C^2$ left/right boundary splines (dashed + softer alpha across bridged missing-cone gaps).
    if (render_splines && recon.boundary_corridor.samples.size() >= 2) {
        const std::vector<planning::CorridorSamplePoint>& cs = recon.boundary_corridor.samples;
        const ImU32 left_solid = cone_color_to_imgui(perception::ConeColor::Blue, 215);
        const ImU32 left_bridged = cone_color_to_imgui(perception::ConeColor::Blue, 130);
        const ImU32 right_solid = cone_color_to_imgui(perception::ConeColor::Yellow, 215);
        const ImU32 right_bridged = cone_color_to_imgui(perception::ConeColor::Yellow, 130);

        for (size_t i = 1; i < cs.size(); ++i) {
            const bool dash_on = ((i / 2) % 2) == 0;
            const bool l_gap = cs[i - 1].left_gap_bridged || cs[i].left_gap_bridged;
            if (!l_gap || dash_on) {
                draw_list->AddLine(
                    viewport.to_screen(cs[i - 1].left_position),
                    viewport.to_screen(cs[i].left_position),
                    l_gap ? left_bridged : left_solid,
                    l_gap ? 1.6f : 2.2f
                );
            }
            const bool r_gap = cs[i - 1].right_gap_bridged || cs[i].right_gap_bridged;
            if (!r_gap || dash_on) {
                draw_list->AddLine(
                    viewport.to_screen(cs[i - 1].right_position),
                    viewport.to_screen(cs[i].right_position),
                    r_gap ? right_bridged : right_solid,
                    r_gap ? 1.6f : 2.2f
                );
            }
        }
    }

    // 2c. Highlight cones rejected as boundary spline outliers with a subtle amber ring.
    for (const planning::BoundaryCone& outlier : recon.outlier_cones) {
        draw_list->AddCircle(
            viewport.to_screen(outlier.position),
            8.0f,
            IM_COL32(255, 135, 55, 200),
            16,
            1.6f
        );
    }

    // 3. Discrete centerline polyline and gate midpoint nodes.
    if (recon.centerline_points.size() >= 2) {
        const ImU32 center_col = IM_COL32(180, 215, 240, 95);
        for (size_t i = 1; i < recon.centerline_points.size(); ++i) {
            draw_list->AddLine(
                viewport.to_screen(recon.centerline_points[i - 1]),
                viewport.to_screen(recon.centerline_points[i]),
                center_col,
                1.2f
            );
        }
        if (recon.is_closed_loop && recon.centerline_points.size() >= 3) {
            draw_list->AddLine(
                viewport.to_screen(recon.centerline_points.back()),
                viewport.to_screen(recon.centerline_points.front()),
                center_col,
                1.2f
            );
        }
        for (const utils::Position2d& cpt : recon.centerline_points) {
            draw_list->AddCircleFilled(
                viewport.to_screen(cpt),
                2.2f,
                IM_COL32(200, 235, 255, 145),
                8
            );
        }
    }

    // 4. Fitted cubic spline curve and periodic/nonperiodic directional heading chevrons.
    const std::vector<planning::SplineSamplePoint>& samples = recon.spline.samples;
    if (samples.size() >= 2) {
        const ImU32 spline_col = recon.is_closed_loop
            ? IM_COL32(85, 255, 190, 230)
            : IM_COL32(145, 235, 255, 215);
        const float spline_w = recon.is_closed_loop ? 2.6f : 2.1f;

        for (size_t i = 1; i < samples.size(); ++i) {
            draw_list->AddLine(
                viewport.to_screen(samples[i - 1].position),
                viewport.to_screen(samples[i].position),
                spline_col,
                spline_w
            );
        }

        // Draw heading chevrons spaced every ~6m along the spline arc length.
        double next_chevron_s_m = 3.0;
        constexpr double chevron_step_m = 6.0;
        for (const planning::SplineSamplePoint& sp : samples) {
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
            draw_list->AddLine(
                viewport.to_screen(utils::pos2d(wing_l_m)),
                tip_px,
                spline_col,
                1.6f
            );
            draw_list->AddLine(
                viewport.to_screen(utils::pos2d(wing_r_m)),
                tip_px,
                spline_col,
                1.6f
            );
        }
    }
}

// Draws before/after map and trajectory correction overlays during the transient highlight window after loop closure.
void draw_before_after_closure_correction(
    ImDrawList* draw_list,
    const MapViewport& viewport,
    const SlamSnapshot& snapshot,
    const GlobalMapUiConfig& gm_cfg
) {
    const uint64_t display_frames = std::max<uint64_t>(1, gm_cfg.closure_overlay_display_frames);
    if (!is_closure_correction_overlay_active(snapshot, display_frames)) {
        return;
    }

    const estimator::LoopClosureCorrectionSnapshot& correction = *snapshot.closure_correction;
    const uint64_t age_frames = snapshot.frame_index - correction.closure_frame_index;
    const double fade = std::clamp(
        1.0 - 0.65 * (static_cast<double>(age_frames) /
                      static_cast<double>(display_frames)),
        0.35,
        1.0
    );

    // 1. Pre-closure trajectory path (warm coral reference curve behind the optimized path).
    if (correction.before_trajectory_positions.size() >= 2) {
        const auto line_alpha = static_cast<uint8_t>(std::lround(145.0 * fade));
        const ImU32 before_col = IM_COL32(255, 140, 90, line_alpha);
        for (size_t i = 1; i < correction.before_trajectory_positions.size(); ++i) {
            const ImVec2 p0 = viewport.to_screen(correction.before_trajectory_positions[i - 1]);
            const ImVec2 p1 = viewport.to_screen(correction.before_trajectory_positions[i]);
            draw_list->AddLine(p0, p1, before_col, 1.8f);
        }
    }

    // 2. Landmark shift vectors from pre-closure position to post-closure optimized position.
    const double min_visible_shift_m = utils::siValue(gm_cfg.min_visible_shift);
    const auto ghost_alpha = static_cast<uint8_t>(std::lround(135.0 * fade));
    const auto arrow_alpha = static_cast<uint8_t>(std::lround(180.0 * fade));
    const ImU32 ghost_col = IM_COL32(255, 150, 100, ghost_alpha);
    const ImU32 arrow_col = IM_COL32(255, 175, 115, arrow_alpha);
    for (const estimator::LandmarkCorrectionVector& lmc : correction.landmark_corrections) {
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

// Draws evaluated loop-closure candidate poses (rejected vs accepted) and active Pass-1 landmark correspondence rays.
void draw_loop_closure_candidates_and_correspondences(
    ImDrawList* draw_list,
    const MapViewport& viewport,
    const loop_closure::LoopClosureResult& lc,
    const geometry::Pose2d& current_pose
) {
    // 1. Draw rejected candidate poses evaluated in the current frame.
    for (const loop_closure::LoopClosureCandidate& cand : lc.candidates) {
        if (cand.accepted) {
            continue;
        }
        const ImVec2 cand_px = viewport.to_screen(cand.candidate_pose.translation);
        const ImU32 cand_col =
            (cand.status == loop_closure::LoopClosureStatus::RejectedAmbiguousPattern)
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

    // 2. Draw accepted candidate pose marker and active verified Pass-1 landmark correspondences.
    if (lc.accepted_candidate.has_value()) {
        const ImVec2 acc_px =
            viewport.to_screen(lc.accepted_candidate->candidate_pose.translation);
        draw_list->AddCircle(acc_px, 8.5f, IM_COL32(55, 255, 155, 225), 18, 2.0f);
    }

    const ImVec2 vehicle_px = viewport.to_screen(current_pose.translation);
    for (const loop_closure::VerifiedLandmarkCorrespondence& corr :
         lc.active_correspondences) {
        const ImVec2 lm_px = viewport.to_screen(corr.world_landmark_position);
        const ImVec2 proj_px = viewport.to_screen(corr.projected_world_position);
        draw_list->AddLine(vehicle_px, lm_px, IM_COL32(55, 255, 160, 145), 1.6f);
        draw_list->AddLine(proj_px, lm_px, IM_COL32(110, 255, 195, 210), 1.8f);
        draw_list->AddCircle(lm_px, 8.2f, IM_COL32(55, 255, 155, 235), 16, 1.8f);
    }
}

// Draws the unoptimized dead-reckoned odometry trajectory as a faint reference line behind the SLAM-optimized path.
void draw_raw_odometry_reference(
    ImDrawList* draw_list,
    const MapViewport& viewport,
    const std::vector<utils::Position2d>& raw_positions
) {
    if (raw_positions.size() < 2) {
        return;
    }
    const ImU32 ref_col = IM_COL32(150, 165, 190, 95);
    for (size_t i = 1; i < raw_positions.size(); ++i) {
        const ImVec2 p0 = viewport.to_screen(raw_positions[i - 1]);
        const ImVec2 p1 = viewport.to_screen(raw_positions[i]);
        draw_list->AddLine(p0, p1, ref_col, 1.3f);
    }
}

// Draws the SLAM-optimized vehicle trajectory colored by estimated speed, plus start marker.
void draw_speed_colored_trajectory(
    ImDrawList* draw_list,
    const MapViewport& viewport,
    const std::vector<UiTrajectoryNode>& trajectory,
    utils::Speed max_color_speed
) {
    if (trajectory.empty()) {
        return;
    }

    // Draw segments colored by smoothed speed (or muted grey when coasting/unobservable).
    for (size_t i = 1; i < trajectory.size(); ++i) {
        const UiTrajectoryNode& prev = trajectory[i - 1];
        const UiTrajectoryNode& curr = trajectory[i];

        const ImVec2 p0 = viewport.to_screen(prev.world_from_vehicle.translation);
        const ImVec2 p1 = viewport.to_screen(curr.world_from_vehicle.translation);

        const ImU32 seg_col = curr.pose_observable
            ? speed_to_color(curr.smoothed_speed, 240, max_color_speed)
            : IM_COL32(160, 165, 175, 145);
        const float thickness = curr.pose_observable ? 3.2f : 1.8f;
        draw_list->AddLine(p0, p1, seg_col, thickness);
    }

    // Draw anchor marker at the initial world pose $T_{w \leftarrow v_0} = (0, 0, 0)$.
    const ImVec2 start_px =
        viewport.to_screen(trajectory.front().world_from_vehicle.translation);
    draw_list->AddCircleFilled(start_px, 4.5f, IM_COL32(230, 240, 255, 230), 16);
    draw_list->AddText(
        ImVec2(start_px.x + 6.0f, start_px.y - 7.0f),
        IM_COL32(190, 205, 225, 215),
        "START"
    );
}

// Draws the ego vehicle chassis icon oriented at current world pose $\psi_w$ and its $k\sigma$ pose ellipse.
void draw_world_vehicle_pose(
    ImDrawList* draw_list,
    const MapViewport& viewport,
    const geometry::Pose2d& current_pose,
    const Eigen::Matrix3d& pose_cov,
    double ellipse_sigma
) {
    draw_covariance_ellipse(
        draw_list,
        viewport,
        current_pose.translation,
        pose_cov.topLeftCorner<2, 2>(),
        ellipse_sigma,
        IM_COL32(0, 210, 175, 38),
        IM_COL32(80, 255, 220, 190),
        1.4f
    );
    draw_vehicle_marker(draw_list, viewport, current_pose);
}

// Draws a compact speed color-scale legend in the bottom-right corner of the global map canvas.
void draw_speed_legend(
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

// Returns an ImGui color corresponding to the current EstimatorState.
[[nodiscard]] ImVec4 estimator_state_color(odometry::EstimatorState state) noexcept {
    switch (state) {
        case odometry::EstimatorState::Initializing:
            return ImVec4(0.55f, 0.75f, 1.00f, 1.0f);
        case odometry::EstimatorState::Tracking:
            return ImVec4(0.20f, 0.92f, 0.65f, 1.0f);
        case odometry::EstimatorState::Degraded:
            return ImVec4(1.00f, 0.78f, 0.20f, 1.0f);
        case odometry::EstimatorState::Lost:
            return ImVec4(1.00f, 0.32f, 0.32f, 1.0f);
    }
    return ImVec4(0.75f, 0.75f, 0.75f, 1.0f);
}

// Pre-formatted telemetry lines for the bottom footer of the global map panel, allowing exact wrapped height calculation.
struct TelemetryFooterLines {
    ImVec4 state_color{0.75f, 0.75f, 0.75f, 1.0f};
    std::string state_line{};
    std::string pose_line{};
    std::string closure_line{};
    std::string track_line{};
};

// Formats all global map telemetry footer lines once per frame.
[[nodiscard]] TelemetryFooterLines format_telemetry_footer_lines(const SlamSnapshot& snapshot) {
    const odometry::OdometryResult& odom = snapshot.odometry;
    const odometry::RegistrationResult& reg = odom.latest_registration;

    const bool is_approx_scale =
        (odom.scale_observability == odometry::ScaleObservability::Approximate);
    const char* approx_prefix = is_approx_scale ? "~" : "";

    std::string speed_str;
    if (!odom.smoothed_speed.has_value() ||
        odom.scale_observability == odometry::ScaleObservability::Unavailable) {
        speed_str = "N/A (Unobservable)";
    } else {
        speed_str = std::format(
            "{}{:.2f} m/s (+/-{:.2f}){}",
            approx_prefix,
            utils::siValue(*odom.smoothed_speed),
            utils::siValue(odom.speed_sigma),
            is_approx_scale ? " [APPROX]" : ""
        );
    }

    std::string yaw_rate_str;
    if (!odom.smoothed_yaw_rate.has_value()) {
        yaw_rate_str = "N/A (Unobservable)";
    } else {
        yaw_rate_str = std::format(
            "{:+.2f} rad/s ({:+.1f} deg/s, +/-{:.2f})",
            utils::siValue(*odom.smoothed_yaw_rate),
            utils::degPerSecValue(*odom.smoothed_yaw_rate),
            utils::siValue(odom.yaw_rate_sigma)
        );
    }

    const double pose_x_m = utils::siValue(odom.current_pose.x());
    const double pose_y_m = utils::siValue(odom.current_pose.y());
    const double pose_yaw_deg = utils::degValue(odom.current_pose.yaw);
    const double sig_x_m = std::sqrt(std::max(0.0, odom.current_pose_covariance(0, 0)));
    const double sig_y_m = std::sqrt(std::max(0.0, odom.current_pose_covariance(1, 1)));
    const double sig_yaw_deg = utils::degValue(
        utils::angle(std::sqrt(std::max(0.0, odom.current_pose_covariance(2, 2))))
    );

    const loop_closure::LoopClosureDiagnostics& lcdiag = snapshot.loop_closure.diagnostics;
    const estimator::LoopClosureCorrectionSnapshot& corr = *snapshot.closure_correction;
    const std::string lap_label = lcdiag.lap_completed
        ? std::format(
              "COMPLETE (Lap #{}, {:.1f}m)",
              lcdiag.completed_lap_count,
              utils::siValue(lcdiag.total_distance)
          )
        : std::format("In Progress ({:.1f}m)", utils::siValue(lcdiag.current_lap_distance));
    const planning::TrackReconstructionDiagnostics& tdiag =
        snapshot.track_reconstruction.diagnostics;

    TelemetryFooterLines lines;
    lines.state_color = estimator_state_color(odom.estimator_state);
    lines.state_line = std::format(
        "State: {} ({}) | Speed: {} | Yaw Rate: {}",
        odometry::estimator_state_to_label(odom.estimator_state),
        odometry::registration_status_to_label(reg.status),
        speed_str,
        yaw_rate_str
    );
    lines.pose_line = std::format(
        "Pose: ({}{:.1f}m, {}{:.1f}m, {:+.1f} deg) +/- ({:.2f}m, {:.2f}m, {:.1f} deg) | Inliers: {}/{} (RMS {:.2f}m) | Odo/Map/SLAM: {:.2f} ms",
        approx_prefix,
        pose_x_m,
        approx_prefix,
        pose_y_m,
        pose_yaw_deg,
        sig_x_m,
        sig_y_m,
        sig_yaw_deg,
        reg.inlier_count,
        reg.candidate_count,
        utils::siValue(reg.rms_residual),
        snapshot.compute_ms
    );
    lines.closure_line = std::format(
        "Loop Closure: {} ({} inliers, {} verified) | Correction: {:.2f}m / {:.1f} deg | Lap: {}",
        loop_closure::loop_closure_status_to_label(snapshot.loop_closure.status),
        lcdiag.active_inter_pass_matches,
        lcdiag.total_closures_verified,
        utils::siValue(corr.pose_translation_correction),
        utils::degValue(corr.pose_yaw_correction),
        lap_label
    );
    lines.track_line = std::format(
        "Track: {} ({}L/{}R, {} out) | L={:.1f}m, w={:.1f}m | Rail RMS: {:.2f}/{:.2f}m | |k|<={:.2f}/m",
        planning::track_reconstruction_status_to_label(tdiag.status),
        tdiag.left_boundary_cones_count,
        tdiag.right_boundary_cones_count,
        tdiag.boundary_outliers_rejected,
        utils::siValue(tdiag.spline_arc_length),
        utils::siValue(tdiag.estimated_nominal_width),
        utils::siValue(tdiag.left_boundary_rms_residual),
        utils::siValue(tdiag.right_boundary_rms_residual),
        utils::siValue(tdiag.max_abs_curvature)
    );
    return lines;
}

// Computes exact wrapped vertical height of the telemetry footer for the given panel content width.
[[nodiscard]] float compute_telemetry_footer_height(
    const TelemetryFooterLines& lines,
    float wrap_width
) noexcept {
    const float w = std::max(80.0f, wrap_width);
    const float item_sp = ImGui::GetStyle().ItemSpacing.y;
    const float h1 = ImGui::CalcTextSize(lines.state_line.c_str(), nullptr, false, w).y;
    const float h2 = ImGui::CalcTextSize(lines.pose_line.c_str(), nullptr, false, w).y;
    const float h3 = ImGui::CalcTextSize(lines.closure_line.c_str(), nullptr, false, w).y;
    const float h4 = ImGui::CalcTextSize(lines.track_line.c_str(), nullptr, false, w).y;
    return h1 + h2 + h3 + h4 + 4.0f * item_sp + 6.0f;
}

// Renders the wrapped bottom telemetry strip without horizontal clipping.
void draw_telemetry_footer(const TelemetryFooterLines& lines) {
    ImGui::PushTextWrapPos(0.0f);
    ImGui::PushStyleColor(ImGuiCol_Text, lines.state_color);
    ImGui::TextUnformatted(lines.state_line.c_str());
    ImGui::PopStyleColor();
    ImGui::TextUnformatted(lines.pose_line.c_str());
    ImGui::TextUnformatted(lines.closure_line.c_str());
    ImGui::TextUnformatted(lines.track_line.c_str());
    ImGui::PopTextWrapPos();
}

} // namespace

void draw_global_map_panel(
    const char* panel_id,
    const char* title,
    const SlamSnapshot& slam_snapshot,
    ImVec2 panel_size,
    GlobalMapDisplayOptions& options,
    const UiConfig& ui_config
) {
    bool& use_spline_boundaries = options.use_spline_boundaries;
    bool& show_raw_chords = options.show_raw_chords;

    if (ImGui::BeginChild(panel_id, panel_size, ImGuiChildFlags_Borders)) {
        const estimator::SlamOptimizationDiagnostics& sdiag = slam_snapshot.slam_diagnostics;

        // Row 1: Panel title + wrapping boundary mode toggles so checkboxes never clip off-screen.
        ImGui::TextUnformatted(title);
        draw_wrapping_checkbox("SplineEdges", &use_spline_boundaries, 12.0f);
        draw_wrapping_checkbox("RawChords", &show_raw_chords, 8.0f);

        // Row 2: Compact wrapped SLAM graph telemetry subtitle.
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.72f, 0.78f, 0.86f, 1.0f));
        ImGui::TextWrapped(
            "Graph: %zu poses, %zuC/%zuT/%zuR | %zu+%zu factors, cost %.1f->%.1f (%s)",
            slam_snapshot.optimized_trajectory.size(),
            slam_snapshot.map_diagnostics.confirmed_landmarks,
            slam_snapshot.map_diagnostics.tentative_landmarks,
            slam_snapshot.map_diagnostics.rejected_landmarks,
            sdiag.cone_factors,
            sdiag.relative_pose_factors,
            sdiag.initial_cost,
            sdiag.final_cost,
            slam::optimization_status_to_label(sdiag.status)
        );
        ImGui::PopStyleColor();
        ImGui::Separator();

        const ImVec2 avail = ImGui::GetContentRegionAvail();
        const TelemetryFooterLines footer_lines = format_telemetry_footer_lines(slam_snapshot);
        const float footer_height = compute_telemetry_footer_height(footer_lines, avail.x);
        const ImVec2 map_size(
            avail.x,
            std::max(10.0f, avail.y - footer_height)
        );

        if (map_size.x > 10.0f && map_size.y > 10.0f) {
            const ImVec2 canvas_min = ImGui::GetCursorScreenPos();
            const ImVec2 canvas_max(
                canvas_min.x + map_size.x,
                canvas_min.y + map_size.y
            );

            const WorldViewportTransform tf = compute_world_viewport(
                canvas_min,
                canvas_max,
                slam_snapshot,
                ui_config.global_map
            );

            ImDrawList* draw_list = ImGui::GetWindowDrawList();
            draw_list->PushClipRect(canvas_min, canvas_max, true);

            draw_world_grid(draw_list, canvas_min, canvas_max, tf);
            if (is_closure_correction_overlay_active(
                    slam_snapshot,
                    ui_config.global_map.closure_overlay_display_frames
                )) {
                draw_before_after_closure_correction(
                    draw_list,
                    tf.viewport,
                    slam_snapshot,
                    ui_config.global_map
                );
            } else {
                draw_raw_odometry_reference(
                    draw_list,
                    tf.viewport,
                    slam_snapshot.raw_odometry_positions
                );
            }
            draw_reconstructed_track_and_spline(
                draw_list,
                tf.viewport,
                slam_snapshot.track_reconstruction,
                use_spline_boundaries,
                show_raw_chords,
                ui_config.max_rail_segment_length
            );
            draw_persistent_landmarks(draw_list, tf.viewport, slam_snapshot, ui_config);
            draw_loop_closure_candidates_and_correspondences(
                draw_list,
                tf.viewport,
                slam_snapshot.loop_closure,
                slam_snapshot.odometry.current_pose
            );
            draw_speed_colored_trajectory(
                draw_list,
                tf.viewport,
                slam_snapshot.optimized_trajectory,
                ui_config.max_color_speed
            );
            draw_world_vehicle_pose(
                draw_list,
                tf.viewport,
                slam_snapshot.odometry.current_pose,
                slam_snapshot.odometry.current_pose_covariance.matrix,
                ui_config.ellipse_sigma
            );
            draw_landmark_status_legend(
                draw_list,
                canvas_min,
                canvas_max,
                slam_snapshot,
                ui_config.global_map.closure_overlay_display_frames
            );
            draw_speed_legend(draw_list, canvas_max, ui_config.max_color_speed);

            draw_list->PopClipRect();
            ImGui::Dummy(map_size);
        }

        ImGui::Separator();
        draw_telemetry_footer(footer_lines);
    }
    ImGui::EndChild();
}

} // namespace ui
