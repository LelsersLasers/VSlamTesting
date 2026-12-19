#include "ui/track_3d_panel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <string>
#include <vector>

#include <Eigen/Core>

#include "ui/map_canvas.hpp"
#include "ui/perspective_viewport.hpp"
#include "ui/solid_3d_renderer.hpp"
#include "ui/track_render_shared.hpp"
#include "utils/cone_types.hpp"

namespace ui {

namespace {

void draw_sky_and_ground_background(
    ImDrawList* draw_list,
    ImVec2 canvas_min,
    ImVec2 canvas_max,
    const PerspectiveViewport& viewport
) {
    const float horizon_y = viewport.horizon_screen_y();

    draw_list->AddRectFilled(
        canvas_min,
        ImVec2(canvas_max.x, horizon_y),
        IM_COL32(7, 9, 14, 255)
    );

    const float glow_top = std::max(canvas_min.y, horizon_y - 26.0f);
    const float glow_bottom = std::min(canvas_max.y, horizon_y + 34.0f);
    draw_list->AddRectFilledMultiColor(
        ImVec2(canvas_min.x, glow_top),
        ImVec2(canvas_max.x, horizon_y),
        IM_COL32(7, 9, 14, 255),
        IM_COL32(7, 9, 14, 255),
        IM_COL32(18, 34, 54, 255),
        IM_COL32(18, 34, 54, 255)
    );
    draw_list->AddRectFilledMultiColor(
        ImVec2(canvas_min.x, horizon_y),
        ImVec2(canvas_max.x, glow_bottom),
        IM_COL32(18, 34, 54, 255),
        IM_COL32(18, 34, 54, 255),
        IM_COL32(10, 13, 20, 255),
        IM_COL32(10, 13, 20, 255)
    );

    if (glow_bottom < canvas_max.y) {
        draw_list->AddRectFilled(
            ImVec2(canvas_min.x, glow_bottom),
            canvas_max,
            IM_COL32(10, 13, 20, 255)
        );
    }
}

void draw_world_ground_grid(
    ImDrawList* draw_list,
    const PerspectiveViewport& viewport,
    const geometry::Pose2d& current_pose,
    const Track3dUiConfig& cfg
) {
    const double step_m = utils::siValue(cfg.grid_step);
    const double half_span_m = utils::siValue(cfg.grid_half_span);
    if (!std::isfinite(step_m) || step_m <= 1.0e-3 || !std::isfinite(half_span_m) || half_span_m <= 0.0) {
        return;
    }
    const double veh_x_m = utils::siValue(current_pose.x());
    const double veh_y_m = utils::siValue(current_pose.y());

    const double min_x_m = std::floor((veh_x_m - half_span_m) / step_m) * step_m;
    const double max_x_m = std::ceil((veh_x_m + half_span_m) / step_m) * step_m;
    const double min_y_m = std::floor((veh_y_m - half_span_m) / step_m) * step_m;
    const double max_y_m = std::ceil((veh_y_m + half_span_m) / step_m) * step_m;

    auto draw_faded_grid_segment = [&](const utils::Position2d& w0,
                                       const utils::Position2d& w1,
                                       bool is_origin_axis) {
        const utils::Position3d c0 = viewport.world_to_camera(w0);
        const utils::Position3d c1 = viewport.world_to_camera(w1);
        const auto seg = viewport.clip_and_project_camera_segment(c0, c1);
        if (!seg.has_value()) {
            return;
        }

        const double mean_z = 0.5 * (
            std::max(0.0, utils::siValue(utils::z(c0))) +
            std::max(0.0, utils::siValue(utils::z(c1)))
        );
        const double fade = std::clamp(1.0 - (mean_z / viewport.far_z_m()), 0.12, 1.0);
        const auto alpha = static_cast<uint8_t>(
            std::lround((is_origin_axis ? 155.0 : 95.0) * fade)
        );
        const ImU32 col = is_origin_axis
            ? IM_COL32(72, 96, 128, alpha)
            : IM_COL32(38, 48, 66, alpha);
        draw_list->AddLine(seg->first, seg->second, col, is_origin_axis ? 1.4f : 1.0f);
    };

    constexpr double chunk_m = 4.0;
    for (double x_m = min_x_m; x_m <= max_x_m + 1.0e-3; x_m += step_m) {
        const bool is_origin = (std::abs(x_m) < 1.0e-3);
        for (double y_m = min_y_m; y_m < max_y_m - 1.0e-3; y_m += chunk_m) {
            draw_faded_grid_segment(
                utils::pos2d(x_m, y_m),
                utils::pos2d(x_m, std::min(max_y_m, y_m + chunk_m)),
                is_origin
            );
        }
    }

    for (double y_m = min_y_m; y_m <= max_y_m + 1.0e-3; y_m += step_m) {
        const bool is_origin = (std::abs(y_m) < 1.0e-3);
        for (double x_m = min_x_m; x_m < max_x_m - 1.0e-3; x_m += chunk_m) {
            draw_faded_grid_segment(
                utils::pos2d(x_m, y_m),
                utils::pos2d(std::min(max_x_m, x_m + chunk_m), y_m),
                is_origin
            );
        }
    }
}

void draw_world_ground_ellipse(
    ImDrawList* draw_list,
    const PerspectiveViewport& viewport,
    const utils::Position2d& center_world,
    const Eigen::Matrix2d& cov_world_m2,
    double sigma_scale,
    ImU32 fill_col,
    ImU32 stroke_col,
    float stroke_width
) {
    const auto pts_world = sample_covariance_ellipse_points(center_world, cov_world_m2, sigma_scale);
    if (!pts_world.has_value()) {
        return;
    }

    std::array<Eigen::Vector3d, DEFAULT_ELLIPSE_SEGMENTS> poly_cam{};
    for (size_t i = 0; i < pts_world->size(); ++i) {
        poly_cam[i] = utils::siValue(viewport.world_to_camera((*pts_world)[i]));
    }
    draw_clipped_camera_polygon(draw_list, viewport, poly_cam, fill_col, stroke_col, stroke_width);
}

void draw_vehicle_ground_ellipse(
    ImDrawList* draw_list,
    const PerspectiveViewport& viewport,
    const utils::Position2d& center_veh,
    const Eigen::Matrix2d& cov_veh_m2,
    double sigma_scale,
    ImU32 fill_col,
    ImU32 stroke_col,
    float stroke_width
) {
    const auto pts_veh = sample_covariance_ellipse_points(center_veh, cov_veh_m2, sigma_scale);
    if (!pts_veh.has_value()) {
        return;
    }

    std::array<Eigen::Vector3d, DEFAULT_ELLIPSE_SEGMENTS> poly_cam{};
    for (size_t i = 0; i < pts_veh->size(); ++i) {
        const utils::Position2d& pt_v = (*pts_veh)[i];
        const utils::Position3d pt3_v = utils::pos3d(
            utils::siValue(utils::x(pt_v)),
            utils::siValue(utils::y(pt_v)),
            0.0
        );
        poly_cam[i] = utils::siValue(viewport.vehicle_to_camera(pt3_v));
    }
    draw_clipped_camera_polygon(draw_list, viewport, poly_cam, fill_col, stroke_col, stroke_width);
}

void draw_all_uncertainty_ellipses(
    ImDrawList* draw_list,
    const PerspectiveViewport& viewport,
    const std::vector<UiTrack>& local_tracks,
    const SlamFrameData& slam_snapshot,
    const Track3dDisplayOptions& options,
    const UiConfig& ui_config
) {
    if (!options.show_ellipses) {
        return;
    }

    draw_world_ground_ellipse(
        draw_list,
        viewport,
        slam_snapshot.current_pose.translation,
        slam_snapshot.current_pose_covariance.matrix.topLeftCorner<2, 2>(),
        ui_config.ellipse_sigma,
        IM_COL32(30, 225, 95, 38),
        IM_COL32(95, 255, 145, 195),
        1.5f
    );

    if (options.show_global_cones) {
        for (const UiLandmark& lm : slam_snapshot.landmarks) {
            if (!lm.is_active()) {
                continue;
            }
            const bool observed_now = lm.is_observed_in_frame(slam_snapshot.frame_index);
            const bool is_confirmed = (lm.status == UiLandmarkStatus::Confirmed);

            if (observed_now && is_confirmed) {
                draw_world_ground_ellipse(
                    draw_list,
                    viewport,
                    lm.position,
                    utils::siValue(lm.latest_observation_covariance),
                    ui_config.ellipse_sigma,
                    IM_COL32(0, 0, 0, 0),
                    cone_color_to_imgui(lm.color, 85),
                    1.0f
                );
            }

            const uint8_t fill_a = is_confirmed
                ? (observed_now ? 62 : 34)
                : (observed_now ? 36 : 18);
            const uint8_t stroke_a = is_confirmed
                ? (observed_now ? 240 : 155)
                : (observed_now ? 185 : 110);
            draw_world_ground_ellipse(
                draw_list,
                viewport,
                lm.position,
                utils::siValue(lm.marginal_covariance),
                ui_config.ellipse_sigma,
                cone_color_to_imgui(lm.color, fill_a),
                cone_color_to_imgui(lm.color, stroke_a),
                observed_now ? 1.8f : 1.2f
            );
        }
    }

    if (options.show_local_cones) {
        for (const UiTrack& track : local_tracks) {
            if (track.missed_frames > 0) {
                continue;
            }
            const bool is_confirmed = (track.state == UiTrackState::Confirmed);
            draw_vehicle_ground_ellipse(
                draw_list,
                viewport,
                track.current_display_position,
                utils::siValue(track.current_display_covariance),
                ui_config.ellipse_sigma,
                cone_color_to_imgui(track.color, is_confirmed ? 38 : 22),
                IM_COL32(95, 235, 255, is_confirmed ? 210 : 145),
                is_confirmed ? 1.5f : 1.0f
            );
        }
    }
}

void draw_3d_trajectories(
    ImDrawList* draw_list,
    const PerspectiveViewport& viewport,
    const SlamFrameData& slam_snapshot,
    const UiConfig& ui_config
) {
    if (slam_snapshot.raw_odometry_positions.size() >= 2) {
        const ImU32 raw_col = IM_COL32(140, 155, 180, 90);
        for (size_t i = 1; i < slam_snapshot.raw_odometry_positions.size(); ++i) {
            const auto seg = viewport.clip_and_project_camera_segment(
                viewport.world_to_camera(slam_snapshot.raw_odometry_positions[i - 1]),
                viewport.world_to_camera(slam_snapshot.raw_odometry_positions[i])
            );
            if (seg.has_value()) {
                draw_list->AddLine(seg->first, seg->second, raw_col, 1.3f);
            }
        }
    }

    const std::vector<UiTrajectoryNode>& traj = slam_snapshot.optimized_trajectory;
    if (traj.size() >= 2) {
        for (size_t i = 1; i < traj.size(); ++i) {
            const UiTrajectoryNode& prev = traj[i - 1];
            const UiTrajectoryNode& curr = traj[i];

            const auto seg_speed = viewport.clip_and_project_camera_segment(
                viewport.world_to_camera(prev.world_from_vehicle.translation, utils::length(0.01)),
                viewport.world_to_camera(curr.world_from_vehicle.translation, utils::length(0.01))
            );
            if (seg_speed.has_value()) {
                const ImU32 speed_col = curr.pose_observable
                    ? speed_to_color(curr.smoothed_speed, 235, ui_config.max_color_speed)
                    : IM_COL32(155, 165, 180, 150);
                draw_list->AddLine(
                    seg_speed->first,
                    seg_speed->second,
                    speed_col,
                    curr.pose_observable ? 2.6f : 1.5f
                );
            }

            const utils::Position2d r0_w =
                prev.world_from_vehicle.transform_point(utils::pos2d(0.0, -0.09));
            const utils::Position2d r1_w =
                curr.world_from_vehicle.transform_point(utils::pos2d(0.0, -0.09));
            const auto seg_red = viewport.clip_and_project_camera_segment(
                viewport.world_to_camera(r0_w, utils::length(0.015)),
                viewport.world_to_camera(r1_w, utils::length(0.015))
            );
            if (seg_red.has_value()) {
                draw_list->AddLine(seg_red->first, seg_red->second, IM_COL32(245, 25, 25, 245), 3.2f);
            }
        }
    }

    const utils::Position2d veh_w = slam_snapshot.current_pose.translation;
    for (const UiClosureCorrespondence& corr : slam_snapshot.active_correspondences) {
        const auto ray = viewport.clip_and_project_camera_segment(
            viewport.world_to_camera(veh_w, utils::length(0.02)),
            viewport.world_to_camera(corr.world_landmark_position, utils::length(0.02))
        );
        if (ray.has_value()) {
            draw_list->AddLine(ray->first, ray->second, IM_COL32(55, 255, 160, 155), 1.6f);
        }
    }
}

void draw_3d_reconstructed_track(
    ImDrawList* draw_list,
    const PerspectiveViewport& viewport,
    const SlamFrameData& slam_snapshot,
    const Track3dDisplayOptions& options,
    const UiConfig& ui_config
) {
    const UiTrackRenderData& track = slam_snapshot.track;
    if (!options.show_track) {
        return;
    }

    const GroundSegmentStyle gate_style{
        .rgb = utils::RgbColor{125, 160, 200},
        .base_alpha = 85,
        .width_px = 1.1f
    };
    for (const UiTrackGate& g : track.gates) {
        draw_world_ground_segment(
            draw_list,
            viewport,
            g.left_position,
            g.right_position,
            utils::length(0.005),
            gate_style
        );
    }

    draw_track_boundaries_3d(
        draw_list,
        viewport,
        track,
        utils::length(0.015),
        2.4f,
        false,
        options.spline_boundaries,
        false,
        ui_config.max_rail_segment_length
    );

    if (track.centerline_points.size() >= 2) {
        const GroundSegmentStyle center_style{
            .rgb = utils::RgbColor{185, 220, 245},
            .base_alpha = 115,
            .width_px = 1.3f
        };
        for (size_t i = 1; i < track.centerline_points.size(); ++i) {
            draw_world_ground_segment(
                draw_list,
                viewport,
                track.centerline_points[i - 1],
                track.centerline_points[i],
                utils::length(0.018),
                center_style
            );
        }
        if (track.is_closed_loop && track.centerline_points.size() >= 3) {
            draw_world_ground_segment(
                draw_list,
                viewport,
                track.centerline_points.back(),
                track.centerline_points.front(),
                utils::length(0.018),
                center_style
            );
        }
    }

    draw_track_spline_3d(draw_list, viewport, track, utils::length(0.022), false);
}

void draw_3d_legend_overlay(
    ImDrawList* draw_list,
    ImVec2 canvas_min,
    ImVec2 canvas_max,
    const std::vector<UiTrack>& local_tracks,
    const SlamFrameData& slam_snapshot
) {
    size_t active_local_count = 0;
    for (const UiTrack& t : local_tracks) {
        if (t.missed_frames == 0) {
            ++active_local_count;
        }
    }

    constexpr float box_w = 192.0f;
    constexpr float box_h = 105.0f;
    const float x0 = canvas_max.x - box_w - 10.0f;
    const float y0 = canvas_min.y + 10.0f;

    draw_list->AddRectFilled(
        ImVec2(x0, y0),
        ImVec2(x0 + box_w, y0 + box_h),
        IM_COL32(14, 18, 26, 210),
        4.0f
    );
    draw_list->AddRect(
        ImVec2(x0, y0),
        ImVec2(x0 + box_w, y0 + box_h),
        IM_COL32(60, 72, 88, 175),
        4.0f
    );

    const float marker_x = x0 + 14.0f;
    const float text_x = x0 + 28.0f;

    const float y1 = y0 + 14.0f;
    draw_list->AddRectFilled(
        ImVec2(marker_x - 5.0f, y1 - 4.0f),
        ImVec2(marker_x + 5.0f, y1 + 4.0f),
        IM_COL32(25, 225, 45, 245),
        1.5f
    );
    draw_list->AddText(ImVec2(text_x, y1 - 7.0f), IM_COL32(225, 240, 230, 235), "Ego Car (Follow Cam)");

    const float y2 = y0 + 33.0f;
    draw_list->AddRectFilled(
        ImVec2(marker_x - 4.5f, y2 - 4.5f),
        ImVec2(marker_x + 4.5f, y2 + 4.5f),
        IM_COL32(255, 225, 20, 245),
        1.0f
    );
    const std::string global_str = std::format(
        "Global Cones ({}C/{}T)",
        slam_snapshot.telemetry.confirmed_landmarks,
        slam_snapshot.telemetry.tentative_landmarks
    );
    draw_list->AddText(ImVec2(text_x, y2 - 7.0f), IM_COL32(235, 242, 252, 235), global_str.c_str());

    const float y3 = y0 + 52.0f;
    draw_list->AddRect(
        ImVec2(marker_x - 4.5f, y3 - 4.5f),
        ImVec2(marker_x + 4.5f, y3 + 4.5f),
        IM_COL32(95, 245, 255, 235),
        1.0f,
        0,
        1.5f
    );
    const std::string local_str = std::format("Local Cones ({})", active_local_count);
    draw_list->AddText(ImVec2(text_x, y3 - 7.0f), IM_COL32(185, 245, 255, 235), local_str.c_str());

    const float y4 = y0 + 71.0f;
    draw_list->AddCircle(ImVec2(marker_x, y4), 4.8f, IM_COL32(65, 165, 255, 220), 14, 1.4f);
    draw_list->AddText(ImVec2(text_x, y4 - 7.0f), IM_COL32(195, 210, 230, 225), "2-Sigma Ellipses");

    const UiTrackRenderData& track = slam_snapshot.track;
    const float y5 = y0 + 90.0f;
    const ImU32 sp_col = track.is_closed_loop
        ? IM_COL32(85, 255, 190, 245)
        : (track.has_valid_spline()
            ? IM_COL32(145, 235, 255, 235)
            : IM_COL32(135, 145, 165, 185));
    draw_list->AddLine(ImVec2(marker_x - 6.0f, y5), ImVec2(marker_x + 6.0f, y5), sp_col, 2.2f);
    const std::string sp_str = track.is_closed_loop
        ? std::format("Closed Spline ({:.0f}m)", utils::siValue(track.total_arc_length))
        : (track.has_valid_spline()
            ? std::format("Partial Spline ({:.0f}m)", utils::siValue(track.total_arc_length))
            : std::string("Spline (Waiting)"));
    draw_list->AddText(ImVec2(text_x, y5 - 7.0f), sp_col, sp_str.c_str());
}

} // namespace

void draw_track_3d_panel(
    const char* panel_id,
    const char* title,
    const VisionFrameData& vision_snapshot,
    const SlamFrameData& slam_snapshot,
    ImVec2 panel_size,
    Track3dDisplayOptions& options,
    const UiConfig& ui_config
) {
    if (ImGui::BeginChild(panel_id, panel_size, ImGuiChildFlags_Borders)) {
        ImGui::TextUnformatted(title);
        draw_wrapping_checkbox("Global", &options.show_global_cones, 14.0f);
        draw_wrapping_checkbox("Local", &options.show_local_cones, 10.0f);
        draw_wrapping_checkbox("Ellipses", &options.show_ellipses, 10.0f);
        draw_wrapping_checkbox("Track", &options.show_track, 10.0f);
        draw_wrapping_checkbox("SplineEdges", &options.spline_boundaries, 10.0f);
        draw_wrapping_checkbox("IDs", &options.show_labels, 10.0f);
        ImGui::Separator();

        const ImVec2 avail = ImGui::GetContentRegionAvail();
        if (avail.x > 10.0f && avail.y > 10.0f) {
            const ImVec2 canvas_min = ImGui::GetCursorScreenPos();
            const ImVec2 canvas_max(canvas_min.x + avail.x, canvas_min.y + avail.y);

            const PerspectiveViewport viewport = PerspectiveViewport::from_chase_camera(
                canvas_min,
                canvas_max,
                slam_snapshot.current_pose,
                ui_config.track_3d.chase_camera
            );

            ImDrawList* draw_list = ImGui::GetWindowDrawList();
            draw_list->PushClipRect(canvas_min, canvas_max, true);

            draw_sky_and_ground_background(draw_list, canvas_min, canvas_max, viewport);
            draw_world_ground_grid(
                draw_list,
                viewport,
                slam_snapshot.current_pose,
                ui_config.track_3d
            );
            draw_all_uncertainty_ellipses(
                draw_list,
                viewport,
                vision_snapshot.tracks,
                slam_snapshot,
                options,
                ui_config
            );
            draw_3d_reconstructed_track(draw_list, viewport, slam_snapshot, options, ui_config);
            draw_3d_trajectories(draw_list, viewport, slam_snapshot, ui_config);
            draw_3d_cones_and_car(
                draw_list,
                viewport,
                vision_snapshot.tracks,
                slam_snapshot,
                options.show_global_cones,
                options.show_local_cones,
                options.show_labels,
                ui_config
            );
            draw_3d_legend_overlay(
                draw_list,
                canvas_min,
                canvas_max,
                vision_snapshot.tracks,
                slam_snapshot
            );

            draw_list->PopClipRect();
            ImGui::Dummy(avail);
        }
    }
    ImGui::EndChild();
}

} // namespace ui
