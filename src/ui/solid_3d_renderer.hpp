#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include <imgui.h>

#include "ui/frame_snapshot.hpp"
#include "ui/perspective_viewport.hpp"
#include "ui/ui_config.hpp"
#include "utils/cone_types.hpp"
#include "utils/quantities.hpp"

namespace ui {

// 8-vertex 3D tapered hexahedron (box/frustum/wedge) in the vehicle frame $\mathcal{F}_v$.
// Bottom vertices 0..3: $(+x, -y), (+x, +y), (-x, +y), (-x, -y)$ at $z_{\text{bottom}}$.
// Top vertices    4..7: $(+x, -y), (+x, +y), (-x, +y), (-x, -y)$ at $z_{\text{top}}$.
struct SolidMesh3d {
    std::array<utils::Position3d, 8> vertices_veh{};
    utils::RgbColor base_rgb{200, 200, 200};
    uint8_t face_alpha{255};
    ImU32 edge_color{IM_COL32(255, 255, 255, 200)};
    float edge_width{1.2f};
    bool has_base_highlight_ring{false};
    ImU32 base_ring_color{IM_COL32(120, 245, 255, 220)};
    std::string label{};
    ImU32 label_color{IM_COL32(235, 242, 252, 235)};
    double camera_depth_m{0.0};
};

// Projects and draws a single SolidMesh3d with painter-sorted quad faces and directional shading.
void draw_solid_mesh_3d(
    ImDrawList* draw_list,
    const PerspectiveViewport& viewport,
    const SolidMesh3d& mesh,
    bool show_labels,
    double label_max_depth_m
);

// Collects all visible 3D global landmarks, local cone tracks, and the ego car,
// sorts them back-to-front by camera depth $Z_c$, and renders them.
void draw_3d_cones_and_car(
    ImDrawList* draw_list,
    const PerspectiveViewport& viewport,
    const std::vector<UiTrack>& local_tracks,
    const SlamFrameData& slam_snapshot,
    bool show_global_cones,
    bool show_local_cones,
    bool show_labels,
    const UiConfig& ui_config
);

} // namespace ui
