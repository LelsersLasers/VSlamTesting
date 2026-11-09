#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <optional>
#include <print>
#include <string>
#include <utility>
#include <vector>

#include <GLFW/glfw3.h>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "ui/gl_helpers.hpp"

// Interactive polygon editor state for authoring ego-vehicle ROI masks.
struct EditorState {
    std::vector<cv::Point> points{};
    int32_t frame_index{0};
    int32_t total_frames{1};
    bool solid_mask_preview{false};
    bool dirty_render{true};
};

// Prints the current ego-vehicle polygon vertices in YAML format to stdout.
static void print_points_to_terminal(const std::vector<cv::Point>& points) {
    std::println("ego_polygon:");
    for (const cv::Point& pt : points) {
        std::println(
            "  - [{}, {}]",
            pt.x,
            pt.y
        );
    }
    std::println("");
}

// Returns a new vertex list with the polygon vertex nearest to click_pt removed:
// $$ i^* = \arg\min_i \left((x_i - x_c)^2 + (y_i - y_c)^2\right) $$
[[nodiscard]] static std::vector<cv::Point> without_nearest_point(
    const std::vector<cv::Point>& points,
    cv::Point click_pt
) {
    if (points.empty()) {
        return {};
    }

    size_t best_idx = 0;
    int64_t best_dist_sq = std::numeric_limits<int64_t>::max();

    for (size_t i = 0; i < points.size(); ++i) {
        const int64_t dx = static_cast<int64_t>(points[i].x) - click_pt.x;
        const int64_t dy = static_cast<int64_t>(points[i].y) - click_pt.y;
        const int64_t dist_sq = dx * dx + dy * dy;
        if (dist_sq < best_dist_sq) {
            best_dist_sq = dist_sq;
            best_idx = i;
        }
    }

    std::vector<cv::Point> updated;
    updated.reserve(points.size() - 1);
    for (size_t i = 0; i < points.size(); ++i) {
        if (i != best_idx) {
            updated.push_back(points[i]);
        }
    }
    return updated;
}

// Renders the current polygon overlay and vertex handles onto a copy of base_bgr.
static cv::Mat render_annotated_bgr(
    const cv::Mat& base_bgr,
    const EditorState& state
) {
    if (base_bgr.empty()) {
        return {};
    }

    cv::Mat canvas = base_bgr.clone();

    if (state.points.size() >= 3) {
        const std::vector<std::vector<cv::Point>> polygons{state.points};
        if (state.solid_mask_preview) {
            cv::fillPoly(
                canvas,
                polygons,
                cv::Scalar(0, 0, 0)
            );
        } else {
            // Alpha-blend translucent red fill over the masked polygon region:
            // $$ I_{\text{out}} = \alpha I_{\text{overlay}} + (1 - \alpha) I_{\text{canvas}}, \quad \alpha = 0.4 $$
            cv::Mat overlay = canvas.clone();
            cv::fillPoly(
                overlay,
                polygons,
                cv::Scalar(0, 0, 200)
            );
            cv::addWeighted(
                overlay,
                0.4,
                canvas,
                0.6,
                0.0,
                canvas
            );
        }
    }

    if (state.points.size() >= 2) {
        const bool is_closed = state.points.size() >= 3;
        cv::polylines(
            canvas,
            state.points,
            is_closed,
            cv::Scalar(0, 255, 255),
            2,
            cv::LINE_AA
        );
    }

    for (const cv::Point& pt : state.points) {
        cv::circle(
            canvas,
            pt,
            6,
            cv::Scalar(0, 255, 0),
            cv::FILLED,
            cv::LINE_AA
        );
        cv::circle(
            canvas,
            pt,
            6,
            cv::Scalar(0, 0, 0),
            1,
            cv::LINE_AA
        );
    }

    return canvas;
}

// Maps mouse clicks on the aspect-fitted image widget back to video pixel coordinates:
// $$ u = \text{clamp}\left(\text{round}\left(\frac{u_m - u_{\min}}{W_{\text{img}}} W_{\text{tex}}\right), 0, W_{\text{tex}} - 1\right) $$
static void handle_canvas_clicks(
    EditorState& state,
    const ui::FrameTexture& tex,
    ImVec2 img_min,
    ImVec2 img_size
) {
    if (!ImGui::IsItemHovered() ||
        img_size.x <= 0.0f ||
        img_size.y <= 0.0f ||
        tex.width <= 0 ||
        tex.height <= 0) {
        return;
    }

    const ImVec2 mouse = ImGui::GetMousePos();
    const float norm_x = (mouse.x - img_min.x) / img_size.x;
    const float norm_y = (mouse.y - img_min.y) / img_size.y;

    const int32_t px_x = std::clamp(
        static_cast<int32_t>(std::lround(norm_x * static_cast<float>(tex.width))),
        int32_t{0},
        tex.width - 1
    );
    const int32_t px_y = std::clamp(
        static_cast<int32_t>(std::lround(norm_y * static_cast<float>(tex.height))),
        int32_t{0},
        tex.height - 1
    );

    ImGui::SetTooltip("Pixel: [%d, %d]", px_x, px_y);

    if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
        state.points.emplace_back(px_x, px_y);
        state.dirty_render = true;
        print_points_to_terminal(state.points);
    } else if (ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
        state.points = without_nearest_point(
            state.points,
            cv::Point(px_x, px_y)
        );
        state.dirty_render = true;
        print_points_to_terminal(state.points);
    }
}

// Draws the top toolbar with frame scrubber and polygon editing actions.
static bool draw_controls_bar(EditorState& state) {
    bool frame_changed = false;

    ImGui::Text(
        "Left-Click: Add point | Right-Click: Remove nearest point | Points: %zu",
        state.points.size()
    );

    if (state.total_frames > 1) {
        if (ImGui::SliderInt("Frame", &state.frame_index, 0, state.total_frames - 1)) {
            frame_changed = true;
            state.dirty_render = true;
        }
    }

    if (ImGui::Button("Undo Last")) {
        if (!state.points.empty()) {
            state.points.pop_back();
            state.dirty_render = true;
            print_points_to_terminal(state.points);
        }
    }
    ImGui::SameLine();

    if (ImGui::Button("Clear All")) {
        state.points.clear();
        state.dirty_render = true;
        print_points_to_terminal(state.points);
    }
    ImGui::SameLine();

    if (ImGui::Button("Print Points")) {
        print_points_to_terminal(state.points);
    }
    ImGui::SameLine();

    if (ImGui::Checkbox("Solid Black Mask Preview", &state.solid_mask_preview)) {
        state.dirty_render = true;
    }

    ImGui::Separator();
    return frame_changed;
}

// Draws the full-window ROI generator ImGui workspace.
static bool draw_workspace(
    EditorState& state,
    const ui::FrameTexture& tex
) {
    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();

    const ImGuiViewport* viewport = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(viewport->WorkPos);
    ImGui::SetNextWindowSize(viewport->WorkSize);
    constexpr ImGuiWindowFlags host_flags =
        ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
        ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoBringToFrontOnFocus;

    bool frame_changed = false;

    if (ImGui::Begin("ROI Generator Workspace", nullptr, host_flags)) {
        frame_changed = draw_controls_bar(state);

        if (tex.width > 0 && tex.height > 0) {
            const ImVec2 avail = ImGui::GetContentRegionAvail();
            const ImVec2 img_size = ui::compute_aspect_fit_size(
                static_cast<float>(tex.width),
                static_cast<float>(tex.height),
                avail
            );

            ImGui::Image(static_cast<ImTextureID>(tex.id), img_size);
            const ImVec2 img_min = ImGui::GetItemRectMin();
            handle_canvas_clicks(
                state,
                tex,
                img_min,
                img_size
            );
        }
    }
    ImGui::End();

    return frame_changed;
}

// Resolves the default test video path from either the repository root or a subdirectory.
static std::string resolve_video_path(int32_t argc, char** argv) {
    if (argc > 1) {
        return argv[1];
    }
    if (std::filesystem::exists("input/bcn_trackdrive/video.mp4")) {
        return "input/bcn_trackdrive/video.mp4";
    }
    return "../../input/bcn_trackdrive/video.mp4";
}

// Seeks the video capture to frame_index and decodes a single BGR frame.
[[nodiscard]] static std::optional<cv::Mat> load_frame_at_index(
    cv::VideoCapture& cap,
    int32_t frame_index
) {
    cap.set(cv::CAP_PROP_POS_FRAMES, static_cast<double>(frame_index));
    cv::Mat frame;
    if (!cap.read(frame) || frame.empty()) {
        return std::nullopt;
    }
    return frame;
}

int32_t main(int32_t argc, char** argv) {
    const std::string video_path = resolve_video_path(argc, argv);

    cv::VideoCapture cap(video_path);
    if (!cap.isOpened()) {
        std::println(stderr, "Failed to open video: {}", video_path);
        return 1;
    }

    cv::Mat current_frame;
    if (!cap.read(current_frame) || current_frame.empty()) {
        std::println(stderr, "Failed to read initial frame from: {}", video_path);
        return 1;
    }

    GLFWwindow* window = ui::init_window(1400, 900, "ROI Ego Mask Generator");
    if (window == nullptr) {
        return 1;
    }

    ui::init_imgui(window);
    ui::FrameTexture tex = ui::create_frame_texture();

    EditorState state;
    state.total_frames = std::max(
        int32_t{1},
        static_cast<int32_t>(cap.get(cv::CAP_PROP_FRAME_COUNT))
    );

    while (!glfwWindowShouldClose(window)) {
        glfwPollEvents();

        if (state.dirty_render && !current_frame.empty()) {
            const cv::Mat annotated_bgr = render_annotated_bgr(current_frame, state);
            ui::upload_bgr_to_texture(tex, annotated_bgr);
            state.dirty_render = false;
        }

        const bool frame_changed = draw_workspace(state, tex);
        if (frame_changed) {
            if (std::optional<cv::Mat> loaded = load_frame_at_index(cap, state.frame_index)) {
                current_frame = std::move(*loaded);
            }
        }

        ui::present_frame(window);
    }

    if (!state.points.empty()) {
        std::println("\n--- Final Ego Mask Points ---");
        print_points_to_terminal(state.points);
    }

    ui::destroy_frame_texture(tex);
    ui::shutdown_imgui_and_window(window);
    return 0;
}
