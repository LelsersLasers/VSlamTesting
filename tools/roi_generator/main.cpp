#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <print>
#include <string>
#include <vector>

#include <GLFW/glfw3.h>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

struct FrameTexture {
    uint32_t id{0};
    int32_t width{0};
    int32_t height{0};
};

struct EditorState {
    std::vector<cv::Point> points{};
    int32_t frame_index{0};
    int32_t total_frames{1};
    bool solid_mask_preview{false};
    bool dirty_render{true};
};

static void glfw_error_callback(int32_t error, const char* description) {
    std::println(stderr, "[GLFW Error {}]: {}", error, description);
}

static GLFWwindow* init_window() {
    glfwSetErrorCallback(glfw_error_callback);
    glfwInitHint(GLFW_WAYLAND_LIBDECOR, GLFW_WAYLAND_DISABLE_LIBDECOR);
    if (!glfwInit()) {
        std::println(stderr, "[roi_generator] Failed to initialize GLFW");
        return nullptr;
    }

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);

    GLFWwindow* window = glfwCreateWindow(
        1400,
        900,
        "ROI Ego Mask Generator",
        nullptr,
        nullptr
    );
    if (window == nullptr) {
        std::println(stderr, "[roi_generator] Failed to create GLFW window");
        glfwTerminate();
        return nullptr;
    }

    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);
    return window;
}

static void init_imgui(GLFWwindow* window) {
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    ImGui::StyleColorsDark();

    ImGui_ImplGlfw_InitForOpenGL(window, true);
    ImGui_ImplOpenGL3_Init("#version 330");
}

static FrameTexture create_frame_texture() {
    FrameTexture tex;
    glGenTextures(1, &tex.id);
    glBindTexture(GL_TEXTURE_2D, tex.id);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glBindTexture(GL_TEXTURE_2D, 0);
    return tex;
}

static void destroy_frame_texture(FrameTexture& tex) {
    if (tex.id != 0) {
        glDeleteTextures(1, &tex.id);
        tex.id = 0;
    }
}

static void upload_rgba_to_texture(FrameTexture& tex, const cv::Mat& rgba) {
    if (rgba.empty()) {
        return;
    }

    glBindTexture(GL_TEXTURE_2D, tex.id);
    glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
    if (rgba.cols != tex.width || rgba.rows != tex.height) {
        tex.width = rgba.cols;
        tex.height = rgba.rows;
        glTexImage2D(
            GL_TEXTURE_2D,
            0,
            GL_RGBA,
            tex.width,
            tex.height,
            0,
            GL_RGBA,
            GL_UNSIGNED_BYTE,
            rgba.data
        );
    } else {
        glTexSubImage2D(
            GL_TEXTURE_2D,
            0,
            0,
            0,
            tex.width,
            tex.height,
            GL_RGBA,
            GL_UNSIGNED_BYTE,
            rgba.data
        );
    }
    glBindTexture(GL_TEXTURE_2D, 0);
}

static ImVec2 compute_aspect_fit_size(float tex_w, float tex_h, ImVec2 avail) {
    if (tex_w <= 0.0f || tex_h <= 0.0f || avail.x <= 0.0f || avail.y <= 0.0f) {
        return ImVec2(0.0f, 0.0f);
    }
    const float scale = std::min(avail.x / tex_w, avail.y / tex_h);
    return ImVec2(tex_w * scale, tex_h * scale);
}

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

static void remove_nearest_point(
    std::vector<cv::Point>& points,
    cv::Point click_pt
) {
    if (points.empty()) {
        return;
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

    points.erase(points.begin() + static_cast<ptrdiff_t>(best_idx));
}

static cv::Mat render_annotated_rgba(
    const cv::Mat& base_bgr,
    const EditorState& state
) {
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

    for (size_t i = 0; i < state.points.size(); ++i) {
        cv::circle(
            canvas,
            state.points[i],
            6,
            cv::Scalar(0, 255, 0),
            cv::FILLED,
            cv::LINE_AA
        );
        cv::circle(
            canvas,
            state.points[i],
            6,
            cv::Scalar(0, 0, 0),
            1,
            cv::LINE_AA
        );
    }

    cv::Mat rgba;
    cv::cvtColor(canvas, rgba, cv::COLOR_BGR2RGBA);
    return rgba;
}

static void handle_canvas_clicks(
    EditorState& state,
    const FrameTexture& tex,
    ImVec2 img_min,
    ImVec2 img_size
) {
    if (!ImGui::IsItemHovered() || img_size.x <= 0.0f || img_size.y <= 0.0f) {
        return;
    }

    const ImVec2 mouse = ImGui::GetMousePos();
    const float norm_x = (mouse.x - img_min.x) / img_size.x;
    const float norm_y = (mouse.y - img_min.y) / img_size.y;

    const int32_t px_x = std::clamp(
        static_cast<int32_t>(std::lround(norm_x * static_cast<float>(tex.width))),
        int32_t{0},
        tex.width
    );
    const int32_t px_y = std::clamp(
        static_cast<int32_t>(std::lround(norm_y * static_cast<float>(tex.height))),
        int32_t{0},
        tex.height
    );

    ImGui::SetTooltip("Pixel: [%d, %d]", px_x, px_y);

    if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
        state.points.emplace_back(px_x, px_y);
        state.dirty_render = true;
        print_points_to_terminal(state.points);
    } else if (ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
        remove_nearest_point(
            state.points,
            cv::Point(px_x, px_y)
        );
        state.dirty_render = true;
        print_points_to_terminal(state.points);
    }
}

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

static bool draw_workspace(
    EditorState& state,
    const FrameTexture& tex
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
            const ImVec2 img_size = compute_aspect_fit_size(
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

static void present_frame(GLFWwindow* window) {
    ImGui::Render();
    int32_t display_w = 0;
    int32_t display_h = 0;
    glfwGetFramebufferSize(window, &display_w, &display_h);
    glViewport(0, 0, display_w, display_h);
    glClearColor(0.05f, 0.06f, 0.08f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
    glfwSwapBuffers(window);
}

static void shutdown_ui(GLFWwindow* window, FrameTexture& tex) {
    destroy_frame_texture(tex);

    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();

    glfwDestroyWindow(window);
    glfwTerminate();
}

static std::string resolve_video_path(int32_t argc, char** argv) {
    if (argc > 1) {
        return argv[1];
    }
    if (std::filesystem::exists("input/bcn_trackdrive/video.mp4")) {
        return "input/bcn_trackdrive/video.mp4";
    }
    return "../../input/bcn_trackdrive/video.mp4";
}

static bool load_frame_at_index(
    cv::VideoCapture& cap,
    int32_t frame_index,
    cv::Mat& out_frame
) {
    cap.set(cv::CAP_PROP_POS_FRAMES, static_cast<double>(frame_index));
    return cap.read(out_frame) && !out_frame.empty();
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

    GLFWwindow* window = init_window();
    if (window == nullptr) {
        return 1;
    }

    init_imgui(window);
    FrameTexture tex = create_frame_texture();

    EditorState state;
    state.total_frames = std::max(
        int32_t{1},
        static_cast<int32_t>(cap.get(cv::CAP_PROP_FRAME_COUNT))
    );

    while (!glfwWindowShouldClose(window)) {
        glfwPollEvents();

        if (state.dirty_render) {
            const cv::Mat rgba = render_annotated_rgba(current_frame, state);
            upload_rgba_to_texture(tex, rgba);
            state.dirty_render = false;
        }

        const bool frame_changed = draw_workspace(state, tex);
        if (frame_changed) {
            load_frame_at_index(
                cap,
                state.frame_index,
                current_frame
            );
        }

        present_frame(window);
    }

    if (!state.points.empty()) {
        std::println("\n--- Final Ego Mask Points ---");
        print_points_to_terminal(state.points);
    }

    shutdown_ui(window, tex);
    return 0;
}
