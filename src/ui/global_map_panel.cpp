#include "ui/global_map_panel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <format>
#include <string>
#include <vector>

#include "ui/global_map_overlays.hpp"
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

// Computes an auto-framing WorldViewportTransform that encompasses the trajectory and confirmed/inlier cones,
// quantizing span steps so transient far-field detections do not cause viewport zoom jitter.
[[nodiscard]] WorldViewportTransform compute_world_viewport(
    ImVec2 canvas_min,
    ImVec2 canvas_max,
    const SlamFrameData& snapshot,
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

    expand_bounds(snapshot.current_pose.translation);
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
    for (const UiTrackSplineSample& sp : snapshot.track.spline_samples) {
        expand_bounds(sp.position);
    }
    if (snapshot.landmarks.empty()) {
        for (const UiWorldCone& cone : snapshot.current_world_cones) {
            if (cone.is_registration_inlier || cone.state == UiTrackState::Confirmed) {
                expand_bounds(cone.world_position);
            }
        }
    }

    const double margin_m = utils::siValue(gm_cfg.margin);
    min_x -= margin_m;
    max_x += margin_m;
    min_y -= margin_m;
    max_y += margin_m;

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

void draw_world_grid(
    ImDrawList* draw_list,
    ImVec2 canvas_min,
    ImVec2 canvas_max,
    const WorldViewportTransform& tf
) {
    draw_list->AddRectFilled(canvas_min, canvas_max, IM_COL32(10, 13, 18, 255), 4.0f);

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
            draw_list->AddText(ImVec2(canvas_min.x + 6.0f, p0.y - 14.0f), text_col, label.c_str());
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

void draw_world_cones(
    ImDrawList* draw_list,
    const MapViewport& viewport,
    const std::vector<UiWorldCone>& world_cones,
    double ellipse_sigma,
    bool show_ellipses,
    bool show_labels
) {
    for (const UiWorldCone& cone : world_cones) {
        if (show_ellipses) {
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
        }

        const ImVec2 pt_px = viewport.to_screen(cone.world_position);
        draw_list->AddCircleFilled(
            pt_px,
            cone.is_registration_inlier ? 4.2f : 3.2f,
            cone_color_to_imgui(cone.color, 245),
            14
        );
        draw_list->AddCircle(pt_px, 6.2f, IM_COL32(120, 245, 255, 220), 16, 1.4f);

        if (show_labels) {
            const std::string label = std::format("T#{}", cone.track_id);
            draw_list->AddText(
                ImVec2(pt_px.x + 7.0f, pt_px.y - 7.0f),
                IM_COL32(235, 242, 252, 235),
                label.c_str()
            );
        }
    }
}

void draw_rejected_landmark(
    ImDrawList* draw_list,
    const MapViewport& viewport,
    const UiLandmark& lm,
    uint64_t current_frame,
    bool show_ellipses,
    const UiConfig& ui_config
) {
    const bool recently_rejected =
        (current_frame <= lm.last_observed_frame + ui_config.global_map.recent_rejection_display_frames);
    if (show_ellipses && recently_rejected) {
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

void draw_tentative_landmark(
    ImDrawList* draw_list,
    const MapViewport& viewport,
    const UiLandmark& lm,
    ImVec2 vehicle_px,
    bool observed_now,
    double ellipse_sigma,
    bool show_ellipses,
    bool show_labels
) {
    const ImVec2 pt_px = viewport.to_screen(lm.position);
    if (observed_now) {
        draw_list->AddLine(vehicle_px, pt_px, cone_color_to_imgui(lm.color, 95), 1.2f);
    }

    if (show_ellipses) {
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
    }

    draw_list->AddCircle(pt_px, 4.6f, cone_color_to_imgui(lm.color, observed_now ? 245 : 145), 16, 1.8f);
    draw_list->AddCircleFilled(pt_px, 1.8f, cone_color_to_imgui(lm.color, observed_now ? 235 : 135), 10);

    if (observed_now) {
        draw_list->AddCircle(pt_px, 6.8f, IM_COL32(120, 245, 255, 215), 16, 1.4f);
        if (show_labels) {
            const std::string label = std::format("L#{}? ({})", lm.id, lm.observation_count);
            draw_list->AddText(
                ImVec2(pt_px.x + 8.0f, pt_px.y - 7.0f),
                IM_COL32(235, 215, 155, 235),
                label.c_str()
            );
        }
    }
}

void draw_confirmed_landmark(
    ImDrawList* draw_list,
    const MapViewport& viewport,
    const UiLandmark& lm,
    ImVec2 vehicle_px,
    bool observed_now,
    double ellipse_sigma,
    bool show_ellipses,
    bool show_labels
) {
    const ImVec2 pt_px = viewport.to_screen(lm.position);
    if (observed_now) {
        draw_list->AddLine(vehicle_px, pt_px, cone_color_to_imgui(lm.color, 110), 1.3f);
        if (show_ellipses) {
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
    }

    if (show_ellipses) {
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
    }

    draw_list->AddCircleFilled(pt_px, 4.8f, cone_color_to_imgui(lm.color, observed_now ? 255 : 175), 16);
    draw_list->AddCircle(pt_px, 5.5f, IM_COL32(245, 250, 255, observed_now ? 245 : 130), 16, 1.2f);

    if (observed_now) {
        draw_list->AddCircle(pt_px, 7.2f, IM_COL32(120, 245, 255, 230), 16, 1.5f);
        if (show_labels) {
            const std::string label = std::format("L#{}", lm.id);
            draw_list->AddText(
                ImVec2(pt_px.x + 8.5f, pt_px.y - 7.0f),
                IM_COL32(235, 242, 252, 245),
                label.c_str()
            );
        }
    }
}

// Single-pass bucketing renders Rejected -> historical Tentative -> historical Confirmed ->
// active Tentative -> active Confirmed without scanning the landmark array 5 times.
void draw_persistent_landmarks(
    ImDrawList* draw_list,
    const MapViewport& viewport,
    const SlamFrameData& snapshot,
    const GlobalMapDisplayOptions& options,
    const UiConfig& ui_config
) {
    if (snapshot.landmarks.empty()) {
        draw_world_cones(
            draw_list,
            viewport,
            snapshot.current_world_cones,
            ui_config.ellipse_sigma,
            options.show_ellipses,
            options.show_labels
        );
        return;
    }

    enum Bucket : size_t {
        kRejected = 0,
        kHistTentative = 1,
        kHistConfirmed = 2,
        kActiveTentative = 3,
        kActiveConfirmed = 4,
        kNumBuckets = 5
    };
    std::array<std::vector<const UiLandmark*>, kNumBuckets> buckets{};
    for (const UiLandmark& lm : snapshot.landmarks) {
        if (lm.status == UiLandmarkStatus::Rejected) {
            buckets[kRejected].push_back(&lm);
            continue;
        }
        const bool obs_now = lm.is_observed_in_frame(snapshot.frame_index);
        if (lm.status == UiLandmarkStatus::Tentative) {
            buckets[obs_now ? kActiveTentative : kHistTentative].push_back(&lm);
        } else {
            buckets[obs_now ? kActiveConfirmed : kHistConfirmed].push_back(&lm);
        }
    }

    const ImVec2 vehicle_px = viewport.to_screen(snapshot.current_pose.translation);
    for (const UiLandmark* lm : buckets[kRejected]) {
        draw_rejected_landmark(
            draw_list,
            viewport,
            *lm,
            snapshot.frame_index,
            options.show_ellipses,
            ui_config
        );
    }
    for (const UiLandmark* lm : buckets[kHistTentative]) {
        draw_tentative_landmark(
            draw_list,
            viewport,
            *lm,
            vehicle_px,
            false,
            ui_config.ellipse_sigma,
            options.show_ellipses,
            options.show_labels
        );
    }
    for (const UiLandmark* lm : buckets[kHistConfirmed]) {
        draw_confirmed_landmark(
            draw_list,
            viewport,
            *lm,
            vehicle_px,
            false,
            ui_config.ellipse_sigma,
            options.show_ellipses,
            options.show_labels
        );
    }
    for (const UiLandmark* lm : buckets[kActiveTentative]) {
        draw_tentative_landmark(
            draw_list,
            viewport,
            *lm,
            vehicle_px,
            true,
            ui_config.ellipse_sigma,
            options.show_ellipses,
            options.show_labels
        );
    }
    for (const UiLandmark* lm : buckets[kActiveConfirmed]) {
        draw_confirmed_landmark(
            draw_list,
            viewport,
            *lm,
            vehicle_px,
            true,
            ui_config.ellipse_sigma,
            options.show_ellipses,
            options.show_labels
        );
    }
}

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
        draw_list->AddLine(
            viewport.to_screen(raw_positions[i - 1]),
            viewport.to_screen(raw_positions[i]),
            ref_col,
            1.3f
        );
    }
}

void draw_speed_colored_trajectory(
    ImDrawList* draw_list,
    const MapViewport& viewport,
    const std::vector<UiTrajectoryNode>& trajectory,
    utils::Speed max_color_speed
) {
    if (trajectory.empty()) {
        return;
    }

    for (size_t i = 1; i < trajectory.size(); ++i) {
        const UiTrajectoryNode& prev = trajectory[i - 1];
        const UiTrajectoryNode& curr = trajectory[i];

        const ImU32 seg_col = curr.pose_observable
            ? speed_to_color(curr.smoothed_speed, 240, max_color_speed)
            : IM_COL32(160, 165, 175, 145);
        draw_list->AddLine(
            viewport.to_screen(prev.world_from_vehicle.translation),
            viewport.to_screen(curr.world_from_vehicle.translation),
            seg_col,
            curr.pose_observable ? 3.2f : 1.8f
        );
    }

    const ImVec2 start_px = viewport.to_screen(trajectory.front().world_from_vehicle.translation);
    draw_list->AddCircleFilled(start_px, 4.5f, IM_COL32(230, 240, 255, 230), 16);
    draw_list->AddText(
        ImVec2(start_px.x + 6.0f, start_px.y - 7.0f),
        IM_COL32(190, 205, 225, 215),
        "START"
    );
}

void draw_world_vehicle_pose(
    ImDrawList* draw_list,
    const MapViewport& viewport,
    const geometry::Pose2d& current_pose,
    const Eigen::Matrix3d& current_pose_cov,
    double ellipse_sigma,
    bool show_ellipses
) {
    if (show_ellipses) {
        draw_covariance_ellipse(
            draw_list,
            viewport,
            current_pose.translation,
            current_pose_cov.topLeftCorner<2, 2>(),
            ellipse_sigma,
            IM_COL32(0, 210, 175, 38),
            IM_COL32(80, 255, 220, 190),
            1.4f
        );
    }
    draw_vehicle_marker(draw_list, viewport, current_pose);
}

} // namespace

void draw_global_map_panel(
    const char* panel_id,
    const char* title,
    const SlamFrameData& slam_snapshot,
    ImVec2 panel_size,
    GlobalMapDisplayOptions& options,
    const UiConfig& ui_config
) {
    if (ImGui::BeginChild(panel_id, panel_size, ImGuiChildFlags_Borders)) {
        const UiTelemetrySummary& tel = slam_snapshot.telemetry;

        ImGui::TextUnformatted(title);
        draw_wrapping_checkbox("Cones", &options.show_landmarks, 12.0f);
        draw_wrapping_checkbox("Ellipses", &options.show_ellipses, 8.0f);
        draw_wrapping_checkbox("Edges", &options.show_track_edges, 8.0f);
        draw_wrapping_checkbox("Smooth", &options.use_spline_boundaries, 8.0f);
        draw_wrapping_checkbox("RawChords", &options.show_raw_chords, 8.0f);
        draw_wrapping_checkbox("Spline", &options.show_spline, 8.0f);
        draw_wrapping_checkbox("Path", &options.show_trajectory, 8.0f);
        draw_wrapping_checkbox("Closures", &options.show_closures, 8.0f);
        draw_wrapping_checkbox("IDs", &options.show_labels, 8.0f);

        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.72f, 0.78f, 0.86f, 1.0f));
        ImGui::TextWrapped(
            "Graph: %zu poses, %zuC/%zuT/%zuR | %zu+%zu factors, cost %.1f->%.1f (%s)",
            slam_snapshot.optimized_trajectory.size(),
            tel.confirmed_landmarks,
            tel.tentative_landmarks,
            tel.rejected_landmarks,
            tel.slam_cone_factors,
            tel.slam_relative_pose_factors,
            tel.slam_initial_cost,
            tel.slam_final_cost,
            tel.slam_status_label.c_str()
        );
        ImGui::PopStyleColor();
        ImGui::Separator();

        const ImVec2 avail = ImGui::GetContentRegionAvail();
        const TelemetryFooterLines footer_lines = format_telemetry_footer_lines(slam_snapshot);
        const float footer_height = compute_telemetry_footer_height(footer_lines, avail.x);
        const ImVec2 map_size(avail.x, std::max(10.0f, avail.y - footer_height));

        if (map_size.x > 10.0f && map_size.y > 10.0f) {
            const ImVec2 canvas_min = ImGui::GetCursorScreenPos();
            const ImVec2 canvas_max(canvas_min.x + map_size.x, canvas_min.y + map_size.y);

            const WorldViewportTransform tf = compute_world_viewport(
                canvas_min,
                canvas_max,
                slam_snapshot,
                ui_config.global_map
            );

            ImDrawList* draw_list = ImGui::GetWindowDrawList();
            draw_list->PushClipRect(canvas_min, canvas_max, true);

            draw_world_grid(draw_list, canvas_min, canvas_max, tf);
            const bool closure_active = is_closure_correction_overlay_active(
                slam_snapshot,
                ui_config.global_map.closure_overlay_display_frames
            );
            if (options.show_closures && closure_active) {
                draw_before_after_closure_correction_2d(
                    draw_list,
                    tf.viewport,
                    slam_snapshot,
                    ui_config.global_map
                );
            } else if (options.show_trajectory) {
                draw_raw_odometry_reference(
                    draw_list,
                    tf.viewport,
                    slam_snapshot.raw_odometry_positions
                );
            }
            if (options.show_track_edges || options.show_spline) {
                draw_reconstructed_track_and_spline_2d(
                    draw_list,
                    tf.viewport,
                    slam_snapshot.track,
                    options.show_track_edges,
                    options.use_spline_boundaries,
                    options.show_raw_chords,
                    options.show_spline,
                    ui_config.max_rail_segment_length
                );
            }
            if (options.show_landmarks) {
                draw_persistent_landmarks(
                    draw_list,
                    tf.viewport,
                    slam_snapshot,
                    options,
                    ui_config
                );
            }
            if (options.show_closures) {
                draw_loop_closure_overlays_2d(draw_list, tf.viewport, slam_snapshot);
            }
            if (options.show_trajectory) {
                draw_speed_colored_trajectory(
                    draw_list,
                    tf.viewport,
                    slam_snapshot.optimized_trajectory,
                    ui_config.max_color_speed
                );
            }
            draw_world_vehicle_pose(
                draw_list,
                tf.viewport,
                slam_snapshot.current_pose,
                slam_snapshot.current_pose_covariance.matrix,
                ui_config.ellipse_sigma,
                options.show_ellipses
            );
            draw_global_map_status_legend(
                draw_list,
                canvas_min,
                canvas_max,
                slam_snapshot,
                ui_config.global_map.closure_overlay_display_frames
            );
            if (options.show_trajectory) {
                draw_speed_color_legend(draw_list, canvas_max, ui_config.max_color_speed);
            }

            draw_list->PopClipRect();
            ImGui::Dummy(map_size);
        }

        ImGui::Separator();
        draw_telemetry_footer(footer_lines);
    }
    ImGui::EndChild();
}

} // namespace ui
