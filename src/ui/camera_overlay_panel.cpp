#include "ui/camera_overlay_panel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <optional>
#include <vector>

#include <Eigen/Core>

#include "perception/cone_detector.hpp"
#include "ui/map_canvas.hpp"
#include "ui/perspective_3d.hpp"
#include "utils/quantities.hpp"

namespace ui {

namespace {

inline constexpr size_t CONE_RING_SEGMENTS = 8;

// Single 3D cone instance in the vehicle frame $\mathcal{F}_v$ queued for painter-sorted AR rendering.
struct ConeOverlayItem {
    utils::Position2d pos_veh{utils::pos2d(0.0, 0.0)};
    perception::ConeColor color{perception::ConeColor::Unknown};
    bool is_local{false};
    bool is_confirmed{false};
    bool is_highlighted{false};
    double camera_depth_m{0.0};
};

// Projected 8-sided base and top rings of a true-scale 3D physical cone frustum.
struct ProjectedConeFrustum {
    std::array<Eigen::Vector3d, CONE_RING_SEGMENTS> base_cam{};
    std::array<Eigen::Vector3d, CONE_RING_SEGMENTS> top_cam{};
    std::array<ImVec2, CONE_RING_SEGMENTS> base_px{};
    std::array<ImVec2, CONE_RING_SEGMENTS> top_px{};
};

// Projects a true-scale physical cone frustum seated on $Z_v = 0$ into camera and screen space,
// returning std::nullopt if any vertex is behind the near plane or all vertices lie off-screen.
[[nodiscard]] std::optional<ProjectedConeFrustum> project_cone_frustum(
    const PerspectiveViewport& viewport,
    const utils::Position2d& pos_veh,
    perception::ConeColor color,
    const UiConfig& ui_config
) noexcept {
    const double cx = utils::siValue(utils::x(pos_veh));
    const double cy = utils::siValue(utils::y(pos_veh));
    const double base_r = utils::siValue(ui_config.cone_geometry.base_radius_for(color));
    const double top_r = ui_config.camera_overlay.cone_top_radius_ratio * base_r;
    const double height = utils::siValue(ui_config.cone_geometry.height_for(color));
    const float cull_margin_px = ui_config.camera_overlay.screen_cull_margin_px;

    ProjectedConeFrustum out{};
    bool any_on_screen = false;

    for (size_t i = 0; i < CONE_RING_SEGMENTS; ++i) {
        const double theta =
            (2.0 * std::numbers::pi * static_cast<double>(i)) /
            static_cast<double>(CONE_RING_SEGMENTS);
        const double cos_t = std::cos(theta);
        const double sin_t = std::sin(theta);

        const utils::Position3d base_c = viewport.vehicle_to_camera(
            utils::pos3d(cx + base_r * cos_t, cy + base_r * sin_t, 0.0)
        );
        const utils::Position3d top_c = viewport.vehicle_to_camera(
            utils::pos3d(cx + top_r * cos_t, cy + top_r * sin_t, height)
        );

        out.base_cam[i] = utils::siValue(base_c);
        out.top_cam[i] = utils::siValue(top_c);

        if (out.base_cam[i].z() < viewport.near_z_m() ||
            out.top_cam[i].z() < viewport.near_z_m()) {
            return std::nullopt;
        }

        const auto base_proj = viewport.project_camera_point(base_c);
        const auto top_proj = viewport.project_camera_point(top_c);
        if (!base_proj.has_value() || !top_proj.has_value()) {
            return std::nullopt;
        }

        out.base_px[i] = *base_proj;
        out.top_px[i] = *top_proj;
        if (viewport.is_near_canvas(*base_proj, cull_margin_px) ||
            viewport.is_near_canvas(*top_proj, cull_margin_px)) {
            any_on_screen = true;
        }
    }

    if (!any_on_screen) {
        return std::nullopt;
    }
    return out;
}

// Renders a single global SLAM landmark as a translucent 3D shaded cone frustum so the underlying video cone stays visible.
void draw_global_cone_3d(
    ImDrawList* draw_list,
    const ProjectedConeFrustum& frustum,
    const ConeOverlayItem& item,
    double depth_fade
) {
    const perception::RgbColor rgb = perception::cone_color_to_rgb(item.color);
    const double base_fill_alpha = item.is_confirmed
        ? (item.is_highlighted ? 110.0 : 85.0)
        : (item.is_highlighted ? 65.0 : 45.0);
    const auto fill_alpha = static_cast<uint8_t>(std::lround(base_fill_alpha * depth_fade));

    // Sort side quads back-to-front by distance from camera optical center.
    struct SideQuad {
        size_t i0;
        size_t i1;
        double dist_sq;
        double brightness;
    };
    std::array<SideQuad, CONE_RING_SEGMENTS> quads{};
    for (size_t i = 0; i < CONE_RING_SEGMENTS; ++i) {
        const size_t next = (i + 1) % CONE_RING_SEGMENTS;
        const Eigen::Vector3d centroid = 0.25 * (
            frustum.base_cam[i] + frustum.base_cam[next] +
            frustum.top_cam[i] + frustum.top_cam[next]
        );
        // Subtle directional shading around the cone perimeter for 3D depth legibility.
        const double angle =
            (2.0 * std::numbers::pi * static_cast<double>(i)) /
            static_cast<double>(CONE_RING_SEGMENTS);
        const double brightness = 0.85 + 0.15 * std::cos(angle - 0.6);
        quads[i] = SideQuad{i, next, centroid.squaredNorm(), brightness};
    }
    std::ranges::sort(quads, [](const SideQuad& a, const SideQuad& b) {
        return a.dist_sq > b.dist_sq;
    });

    for (const SideQuad& q : quads) {
        draw_list->AddQuadFilled(
            frustum.base_px[q.i0],
            frustum.base_px[q.i1],
            frustum.top_px[q.i1],
            frustum.top_px[q.i0],
            scale_rgb(rgb, q.brightness, fill_alpha)
        );
    }

    // Crisp ground base ring and top cap ring.
    const auto ring_alpha = static_cast<uint8_t>(
        std::lround((item.is_confirmed ? 235.0 : 165.0) * depth_fade)
    );
    const ImU32 base_ring_col = item.is_highlighted
        ? IM_COL32(245, 252, 255, ring_alpha)
        : cone_color_to_imgui(item.color, ring_alpha);
    const ImU32 outline_col = cone_color_to_imgui(item.color, ring_alpha);

    draw_list->AddPolyline(
        frustum.base_px.data(),
        static_cast<int32_t>(CONE_RING_SEGMENTS),
        base_ring_col,
        ImDrawFlags_Closed,
        item.is_highlighted ? 1.8f : 1.3f
    );
    draw_list->AddPolyline(
        frustum.top_px.data(),
        static_cast<int32_t>(CONE_RING_SEGMENTS),
        outline_col,
        ImDrawFlags_Closed,
        1.1f
    );

    // Draw 2 opposite outer silhouette edges (leftmost and rightmost base vertices in screen space).
    size_t min_x_idx = 0;
    size_t max_x_idx = 0;
    for (size_t i = 1; i < CONE_RING_SEGMENTS; ++i) {
        if (frustum.base_px[i].x < frustum.base_px[min_x_idx].x) {
            min_x_idx = i;
        }
        if (frustum.base_px[i].x > frustum.base_px[max_x_idx].x) {
            max_x_idx = i;
        }
    }
    draw_list->AddLine(frustum.base_px[min_x_idx], frustum.top_px[min_x_idx], outline_col, 1.3f);
    draw_list->AddLine(frustum.base_px[max_x_idx], frustum.top_px[max_x_idx], outline_col, 1.3f);
}

// Renders a single current-frame local detected cone as a crisp cyan-accented 3D wireframe frustum.
void draw_local_cone_3d(
    ImDrawList* draw_list,
    const ProjectedConeFrustum& frustum,
    const ConeOverlayItem& item,
    double depth_fade
) {
    const double base_alpha = item.is_confirmed ? 235.0 : 180.0;
    const auto wire_alpha = static_cast<uint8_t>(std::lround(base_alpha * depth_fade));
    const ImU32 cyan_col = IM_COL32(85, 245, 255, wire_alpha);
    const float stroke_w = item.is_confirmed ? 1.5f : 1.1f;

    // Ground base ring and top ring.
    draw_list->AddPolyline(
        frustum.base_px.data(),
        static_cast<int32_t>(CONE_RING_SEGMENTS),
        cyan_col,
        ImDrawFlags_Closed,
        stroke_w
    );
    draw_list->AddPolyline(
        frustum.top_px.data(),
        static_cast<int32_t>(CONE_RING_SEGMENTS),
        cyan_col,
        ImDrawFlags_Closed,
        1.0f
    );

    // 4 evenly spaced vertical ribs connecting base ring to top ring in 3D perspective.
    for (size_t i = 0; i < CONE_RING_SEGMENTS; i += 2) {
        draw_list->AddLine(
            frustum.base_px[i],
            frustum.top_px[i],
            cyan_col,
            1.1f
        );
    }
}

// Collects visible global landmarks and active local tracks, sorts them back-to-front by camera depth $Z_c$,
// and renders them at 1:1 physical cone dimensions.
void collect_and_draw_cones_3d(
    ImDrawList* draw_list,
    const PerspectiveViewport& viewport,
    const std::vector<tracking::ConeTrack>& local_tracks,
    const SlamSnapshot& slam_snapshot,
    const CameraOverlayOptions& options,
    const UiConfig& ui_config
) {
    if (!options.show_global_cones && !options.show_local_cones) {
        return;
    }

    std::vector<ConeOverlayItem> items;
    items.reserve(slam_snapshot.landmarks.size() + local_tracks.size());

    if (options.show_global_cones) {
        for (const UiLandmark& lm : slam_snapshot.landmarks) {
            if (!lm.is_active()) {
                continue;
            }
            const utils::Position2d pos_veh =
                slam_snapshot.odometry.current_pose.inverse_transform_point(lm.position);
            const double half_h =
                0.5 * utils::siValue(ui_config.cone_geometry.height_for(lm.color));
            const utils::Position3d center_cam = viewport.vehicle_to_camera(utils::pos3d(
                utils::siValue(utils::x(pos_veh)),
                utils::siValue(utils::y(pos_veh)),
                half_h
            ));
            const double z_cam = utils::siValue(utils::z(center_cam));
            if (z_cam < viewport.near_z_m() || z_cam > viewport.far_z_m()) {
                continue;
            }

            items.push_back(ConeOverlayItem{
                .pos_veh = pos_veh,
                .color = lm.color,
                .is_local = false,
                .is_confirmed = (lm.status == mapping::LandmarkStatus::Confirmed),
                .is_highlighted = lm.is_observed_in_frame(slam_snapshot.frame_index),
                .camera_depth_m = z_cam
            });
        }
    }

    if (options.show_local_cones) {
        for (const tracking::ConeTrack& track : local_tracks) {
            if (track.missed_frames > 0) {
                continue;
            }
            const utils::Position2d local_pos = track.current_observation_or_state_position();
            const double half_h =
                0.5 * utils::siValue(ui_config.cone_geometry.height_for(track.color));
            const utils::Position3d center_cam = viewport.vehicle_to_camera(utils::pos3d(
                utils::siValue(utils::x(local_pos)),
                utils::siValue(utils::y(local_pos)),
                half_h
            ));
            const double z_cam = utils::siValue(utils::z(center_cam));
            if (z_cam < viewport.near_z_m() || z_cam > viewport.far_z_m()) {
                continue;
            }

            items.push_back(ConeOverlayItem{
                .pos_veh = local_pos,
                .color = track.color,
                .is_local = true,
                .is_confirmed = (track.state == tracking::TrackState::Confirmed),
                .is_highlighted = false,
                .camera_depth_m = z_cam
            });
        }
    }

    // Painter's algorithm: farthest cones first; quantize depth to millimeter buckets for strict weak ordering
    // so equal-depth cones deterministically draw global fill before local wireframe.
    std::ranges::sort(items, [](const ConeOverlayItem& a, const ConeOverlayItem& b) {
        const auto depth_bucket = [](double d) noexcept -> int64_t {
            return static_cast<int64_t>(std::llround(d * 1000.0));
        };
        const int64_t bucket_a = depth_bucket(a.camera_depth_m);
        const int64_t bucket_b = depth_bucket(b.camera_depth_m);
        if (bucket_a != bucket_b) {
            return bucket_a > bucket_b;
        }
        return !a.is_local && b.is_local;
    });

    for (const ConeOverlayItem& item : items) {
        const auto frustum = project_cone_frustum(viewport, item.pos_veh, item.color, ui_config);
        if (!frustum.has_value()) {
            continue;
        }
        const double depth_fade = std::clamp(
            1.0 - 0.55 * (item.camera_depth_m / viewport.far_z_m()),
            0.35,
            1.0
        );
        if (item.is_local) {
            draw_local_cone_3d(draw_list, *frustum, item, depth_fade);
        } else {
            draw_global_cone_3d(draw_list, *frustum, item, depth_fade);
        }
    }
}

} // namespace

void draw_camera_overlay_panel(
    const char* panel_id,
    const char* title,
    const FrameTexture& tex,
    const std::vector<tracking::ConeTrack>& local_tracks,
    const SlamSnapshot& slam_snapshot,
    const camera::CameraCalibration& calibration,
    ImVec2 panel_size,
    CameraOverlayOptions& options,
    const UiConfig& ui_config
) {
    if (ImGui::BeginChild(panel_id, panel_size, ImGuiChildFlags_Borders)) {
        ImGui::TextUnformatted(title);
        draw_wrapping_checkbox("Local", &options.show_local_cones, 12.0f);
        draw_wrapping_checkbox("Global", &options.show_global_cones, 8.0f);
        draw_wrapping_checkbox("Edges", &options.show_track_edges, 8.0f);
        draw_wrapping_checkbox("Smooth", &options.spline_boundaries, 8.0f);
        draw_wrapping_checkbox("Spline", &options.show_spline, 8.0f);
        ImGui::Separator();

        if (tex.width > 0 && tex.height > 0) {
            const ImVec2 avail = ImGui::GetContentRegionAvail();
            const ImVec2 img_size = compute_aspect_fit_size(
                static_cast<float>(tex.width),
                static_cast<float>(tex.height),
                avail
            );
            const ImVec2 img_min = ImGui::GetCursorScreenPos();
            const ImVec2 img_max(img_min.x + img_size.x, img_min.y + img_size.y);

            ImGui::Image(static_cast<ImTextureID>(tex.id), img_size);

            if (calibration.has_observable_metric_scale() &&
                img_size.x > 1.0f && img_size.y > 1.0f) {
                const CameraOverlayUiConfig& co_cfg = ui_config.camera_overlay;
                const PerspectiveViewport viewport =
                    PerspectiveViewport::from_calibrated_camera(
                        img_min,
                        img_max,
                        tex.width,
                        tex.height,
                        slam_snapshot.odometry.current_pose,
                        calibration,
                        co_cfg.near_clip_z,
                        co_cfg.far_clip_z
                    );

                ImDrawList* draw_list = ImGui::GetWindowDrawList();
                draw_list->PushClipRect(img_min, img_max, true);

                // Layer 1 & 2: Ground-plane track edges and centerline spline beneath cones.
                if (options.show_track_edges) {
                    draw_track_boundaries_3d(
                        draw_list,
                        viewport,
                        slam_snapshot.track_reconstruction,
                        co_cfg.track_boundary_z_offset,
                        2.4f,
                        true,
                        options.spline_boundaries,
                        false,
                        ui_config.max_rail_segment_length
                    );
                }
                if (options.show_spline) {
                    draw_track_spline_3d(
                        draw_list,
                        viewport,
                        slam_snapshot.track_reconstruction,
                        co_cfg.track_spline_z_offset,
                        true
                    );
                }

                // Layer 3: Depth-sorted true-scale 3D global and local cones.
                collect_and_draw_cones_3d(
                    draw_list,
                    viewport,
                    local_tracks,
                    slam_snapshot,
                    options,
                    ui_config
                );

                draw_list->PopClipRect();
            }
        } else {
            ImGui::TextDisabled("Waiting for video frame...");
        }
    }
    ImGui::EndChild();
}

} // namespace ui
