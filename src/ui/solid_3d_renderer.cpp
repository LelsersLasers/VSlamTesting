#include "ui/solid_3d_renderer.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <format>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include "ui/map_canvas.hpp"

namespace ui {

namespace {

// Constructs the 3D ego car block/wedge in $\mathcal{F}_v$ centered at $(0, 0, 0)$.
[[nodiscard]] SolidMesh3d build_ego_car_mesh(const PerspectiveViewport& viewport) noexcept {
    constexpr double x_front =  1.20;
    constexpr double x_rear  = -0.60;
    constexpr double y_half  =  0.46;
    constexpr double z_base  =  0.02;
    constexpr double z_front =  0.40;
    constexpr double z_rear  =  0.52;

    const utils::Position3d center_cam =
        viewport.vehicle_to_camera(utils::pos3d(0.30, 0.0, 0.25));

    return SolidMesh3d{
        .vertices_veh = {
            utils::pos3d(x_front, -y_half, z_base),
            utils::pos3d(x_front,  y_half, z_base),
            utils::pos3d(x_rear,   y_half, z_base),
            utils::pos3d(x_rear,  -y_half, z_base),
            utils::pos3d(x_front, -y_half * 0.88, z_front),
            utils::pos3d(x_front,  y_half * 0.88, z_front),
            utils::pos3d(x_rear,   y_half, z_rear),
            utils::pos3d(x_rear,  -y_half, z_rear)
        },
        .base_rgb = utils::RgbColor{25, 225, 45},
        .face_alpha = 245,
        .edge_color = IM_COL32(135, 255, 150, 230),
        .edge_width = 1.4f,
        .has_base_highlight_ring = false,
        .base_ring_color = 0,
        .label = {},
        .label_color = 0,
        .camera_depth_m = utils::siValue(utils::z(center_cam))
    };
}

// Constructs a 3D cone frustum/block in $\mathcal{F}_v$ around a vehicle-frame ground position $(X_v, Y_v)$.
[[nodiscard]] SolidMesh3d build_cone_mesh(
    const PerspectiveViewport& viewport,
    const utils::Position2d& pos_veh,
    utils::ConeColor color,
    uint8_t face_alpha,
    ImU32 edge_color,
    float edge_width,
    bool has_base_ring,
    ImU32 base_ring_color,
    std::string label,
    ImU32 label_color,
    const UiConfig& ui_config
) noexcept {
    const double cx = utils::siValue(utils::x(pos_veh));
    const double cy = utils::siValue(utils::y(pos_veh));
    const double visual_scale = ui_config.track_3d.cone_visual_scale;
    const double base_half =
        visual_scale * utils::siValue(ui_config.cone_geometry.base_radius_for(color));
    const double top_half = 0.72 * base_half;
    const double height =
        visual_scale * utils::siValue(ui_config.cone_geometry.height_for(color));

    const utils::Position3d center_cam =
        viewport.vehicle_to_camera(utils::pos3d(cx, cy, 0.5 * height));

    return SolidMesh3d{
        .vertices_veh = {
            utils::pos3d(cx + base_half, cy - base_half, 0.0),
            utils::pos3d(cx + base_half, cy + base_half, 0.0),
            utils::pos3d(cx - base_half, cy + base_half, 0.0),
            utils::pos3d(cx - base_half, cy - base_half, 0.0),
            utils::pos3d(cx + top_half,  cy - top_half,  height),
            utils::pos3d(cx + top_half,  cy + top_half,  height),
            utils::pos3d(cx - top_half,  cy + top_half,  height),
            utils::pos3d(cx - top_half,  cy - top_half,  height)
        },
        .base_rgb = utils::cone_color_to_rgb(color),
        .face_alpha = face_alpha,
        .edge_color = edge_color,
        .edge_width = edge_width,
        .has_base_highlight_ring = has_base_ring,
        .base_ring_color = base_ring_color,
        .label = std::move(label),
        .label_color = label_color,
        .camera_depth_m = utils::siValue(utils::z(center_cam))
    };
}

} // namespace

void draw_solid_mesh_3d(
    ImDrawList* draw_list,
    const PerspectiveViewport& viewport,
    const SolidMesh3d& mesh,
    bool show_labels,
    double label_max_depth_m
) {
    std::array<Eigen::Vector3d, 8> cam_pts{};
    std::array<ImVec2, 8> screen_pts{};
    for (size_t i = 0; i < 8; ++i) {
        const utils::Position3d pt_c = viewport.vehicle_to_camera(mesh.vertices_veh[i]);
        cam_pts[i] = utils::siValue(pt_c);
        if (cam_pts[i].z() < viewport.near_z_m() || cam_pts[i].z() > viewport.far_z_m()) {
            return;
        }
        const auto proj = viewport.project_camera_point(pt_c);
        if (!proj.has_value()) {
            return;
        }
        screen_pts[i] = *proj;
    }

    if (mesh.has_base_highlight_ring) {
        const std::array<ImVec2, 4> base_quad = {
            screen_pts[0], screen_pts[1], screen_pts[2], screen_pts[3]
        };
        draw_list->AddPolyline(
            base_quad.data(),
            4,
            mesh.base_ring_color,
            ImDrawFlags_Closed,
            2.0f
        );
    }

    struct QuadFace {
        std::array<size_t, 4> idx;
        double brightness;
        double centroid_dist_sq;
    };

    std::array<QuadFace, 5> faces = {{
        {{0, 1, 5, 4}, 0.82, 0.0}, // Front (+X)
        {{2, 3, 7, 6}, 0.90, 0.0}, // Rear  (-X, facing chase camera)
        {{3, 0, 4, 7}, 0.74, 0.0}, // Right (-Y)
        {{1, 2, 6, 5}, 0.78, 0.0}, // Left  (+Y)
        {{4, 5, 6, 7}, 1.08, 0.0}  // Top   (+Z)
    }};

    for (QuadFace& face : faces) {
        const Eigen::Vector3d centroid = 0.25 * (
            cam_pts[face.idx[0]] +
            cam_pts[face.idx[1]] +
            cam_pts[face.idx[2]] +
            cam_pts[face.idx[3]]
        );
        face.centroid_dist_sq = centroid.squaredNorm();
    }

    std::ranges::sort(faces, [](const QuadFace& a, const QuadFace& b) {
        return a.centroid_dist_sq > b.centroid_dist_sq;
    });

    for (const QuadFace& face : faces) {
        const ImVec2& p0 = screen_pts[face.idx[0]];
        const ImVec2& p1 = screen_pts[face.idx[1]];
        const ImVec2& p2 = screen_pts[face.idx[2]];
        const ImVec2& p3 = screen_pts[face.idx[3]];

        if (mesh.face_alpha > 0) {
            const ImU32 fill_col = scale_rgb(
                mesh.base_rgb,
                face.brightness,
                mesh.face_alpha
            );
            draw_list->AddQuadFilled(p0, p1, p2, p3, fill_col);
        }

        if ((mesh.edge_color >> IM_COL32_A_SHIFT) > 0 && mesh.edge_width > 0.0f) {
            const std::array<ImVec2, 4> quad_pts = {p0, p1, p2, p3};
            draw_list->AddPolyline(
                quad_pts.data(),
                4,
                mesh.edge_color,
                ImDrawFlags_Closed,
                mesh.edge_width
            );
        }
    }

    if (show_labels && !mesh.label.empty() && mesh.camera_depth_m <= label_max_depth_m) {
        const ImVec2 top_center(
            0.25f * (screen_pts[4].x + screen_pts[5].x + screen_pts[6].x + screen_pts[7].x),
            0.25f * (screen_pts[4].y + screen_pts[5].y + screen_pts[6].y + screen_pts[7].y)
        );
        draw_list->AddText(
            ImVec2(top_center.x + 5.0f, top_center.y - 14.0f),
            mesh.label_color,
            mesh.label.c_str()
        );
    }
}

void draw_3d_cones_and_car(
    ImDrawList* draw_list,
    const PerspectiveViewport& viewport,
    const std::vector<UiTrack>& local_tracks,
    const SlamFrameData& slam_snapshot,
    bool show_global_cones,
    bool show_local_cones,
    bool show_labels,
    const UiConfig& ui_config
) {
    std::vector<SolidMesh3d> meshes;
    meshes.reserve(slam_snapshot.landmarks.size() + local_tracks.size() + 1);

    meshes.push_back(build_ego_car_mesh(viewport));

    if (show_global_cones) {
        for (const UiLandmark& lm : slam_snapshot.landmarks) {
            if (!lm.is_active()) {
                continue;
            }
            const utils::Position2d pos_veh =
                slam_snapshot.current_pose.inverse_transform_point(lm.position);
            const bool observed_now = lm.is_observed_in_frame(slam_snapshot.frame_index);
            const bool is_confirmed = (lm.status == UiLandmarkStatus::Confirmed);

            const uint8_t face_alpha = is_confirmed
                ? (observed_now ? 255 : 225)
                : (observed_now ? 165 : 115);
            const ImU32 edge_col = is_confirmed
                ? IM_COL32(245, 250, 255, observed_now ? 225 : 140)
                : cone_color_to_imgui(lm.color, observed_now ? 240 : 170);
            const float edge_w = observed_now ? 1.4f : 1.0f;

            std::string label;
            if (show_labels) {
                label = is_confirmed
                    ? std::format("L#{}", lm.id)
                    : std::format("L#{}?", lm.id);
            }

            meshes.push_back(build_cone_mesh(
                viewport,
                pos_veh,
                lm.color,
                face_alpha,
                edge_col,
                edge_w,
                observed_now,
                IM_COL32(120, 245, 255, 230),
                std::move(label),
                is_confirmed
                    ? IM_COL32(235, 242, 252, 240)
                    : IM_COL32(235, 215, 155, 225),
                ui_config
            ));
        }
    }

    if (show_local_cones) {
        const bool global_empty =
            !show_global_cones || slam_snapshot.landmarks.empty();
        for (const UiTrack& track : local_tracks) {
            if (track.missed_frames > 0) {
                continue;
            }
            const bool is_confirmed = (track.state == UiTrackState::Confirmed);
            const uint8_t face_alpha = global_empty
                ? (is_confirmed ? 235 : 165)
                : (is_confirmed ? 95  : 65);
            const ImU32 edge_col = IM_COL32(95, 245, 255, 225);

            std::string label;
            if (show_labels) {
                label = is_confirmed
                    ? std::format("T#{}", track.id)
                    : std::format("T#{}?", track.id);
            }

            meshes.push_back(build_cone_mesh(
                viewport,
                track.current_display_position,
                track.color,
                face_alpha,
                edge_col,
                1.3f,
                true,
                IM_COL32(95, 245, 255, 230),
                std::move(label),
                IM_COL32(175, 245, 255, 235),
                ui_config
            ));
        }
    }

    std::ranges::sort(meshes, [](const SolidMesh3d& a, const SolidMesh3d& b) {
        return a.camera_depth_m > b.camera_depth_m;
    });

    const double label_max_depth_m = utils::siValue(ui_config.track_3d.label_max_depth);
    for (const SolidMesh3d& mesh : meshes) {
        if (mesh.camera_depth_m >= viewport.near_z_m() &&
            mesh.camera_depth_m <= viewport.far_z_m()) {
            draw_solid_mesh_3d(draw_list, viewport, mesh, show_labels, label_max_depth_m);
        }
    }
}

} // namespace ui
