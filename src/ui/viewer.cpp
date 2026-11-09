#include "ui/viewer.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <print>
#include <vector>

#include <GLFW/glfw3.h>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>
#include <opencv2/imgproc.hpp>

#include "ui/local_map_panel.hpp"

namespace ui {

// Logs GLFW error codes and descriptions to stderr.
static void glfw_error_callback(int32_t error, const char* description) {
    std::println(stderr, "[GLFW Error {}]: {}", error, description);
}

// Computes the largest 2D size that fits inside avail while preserving aspect ratio.
static ImVec2 compute_aspect_fit_size(float tex_w, float tex_h, ImVec2 avail) {
    if (tex_w <= 0.0f || tex_h <= 0.0f || avail.x <= 0.0f || avail.y <= 0.0f) {
        return ImVec2(0.0f, 0.0f);
    }
    const float scale = std::min(avail.x / tex_w, avail.y / tex_h);
    return ImVec2(tex_w * scale, tex_h * scale);
}

// Initializes GLFW and creates the OpenGL 3.3 window context.
static GLFWwindow* init_window() {
    // Configure GLFW error reporting and disable Wayland libdecor plugin warnings.
    glfwSetErrorCallback(glfw_error_callback);
    glfwInitHint(GLFW_WAYLAND_LIBDECOR, GLFW_WAYLAND_DISABLE_LIBDECOR);
    if (!glfwInit()) {
        std::println(stderr, "[ui::Viewer] Failed to initialize GLFW");
        return nullptr;
    }

    // Request an OpenGL 3.3 Core Profile context.
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);

    GLFWwindow* window = glfwCreateWindow(
        1440,
        960,
        "VSLAM Testing",
        nullptr,
        nullptr
    );
    if (window == nullptr) {
        std::println(stderr, "[ui::Viewer] Failed to create GLFW window");
        glfwTerminate();
        return nullptr;
    }

    // Bind OpenGL context to this render thread and enable vsync.
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);
    return window;
}

// Initializes Dear ImGui context and binds GLFW + OpenGL3 backends.
static void init_imgui(GLFWwindow* window) {
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    // Disable imgui.ini file generation on disk.
    io.IniFilename = nullptr;
    ImGui::StyleColorsDark();

    ImGui_ImplGlfw_InitForOpenGL(window, true);
    ImGui_ImplOpenGL3_Init("#version 330");
}

// Allocates and configures a 2D OpenGL texture for video frame display.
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

// Releases an OpenGL texture handle if allocated.
static void destroy_frame_texture(FrameTexture& tex) {
    if (tex.id != 0) {
        glDeleteTextures(1, &tex.id);
        tex.id = 0;
    }
}

// Uploads an RGBA cv::Mat buffer into an OpenGL texture.
static void upload_rgba_to_texture(FrameTexture& tex, const cv::Mat& rgba) {
    if (rgba.empty()) {
        return;
    }

    glBindTexture(GL_TEXTURE_2D, tex.id);
    glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
    // Reallocate texture storage if dimensions changed, otherwise update in place.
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

// Draws a bordered ImGui child panel containing a titled, aspect-fitted video texture.
static void draw_frame_panel(
    const char* panel_id,
    const char* title,
    const FrameTexture& tex,
    ImVec2 panel_size
) {
    if (ImGui::BeginChild(panel_id, panel_size, ImGuiChildFlags_Borders)) {
        ImGui::TextUnformatted(title);
        ImGui::Separator();

        // Render aspect-fitted image when valid texture data is present.
        if (tex.width > 0 && tex.height > 0) {
            const ImVec2 avail = ImGui::GetContentRegionAvail();
            const ImVec2 img_size = compute_aspect_fit_size(
                static_cast<float>(tex.width),
                static_cast<float>(tex.height),
                avail
            );
            ImGui::Image(static_cast<ImTextureID>(tex.id), img_size);
        } else {
            ImGui::TextDisabled("Waiting for video frame...");
        }
    }
    ImGui::EndChild();
}

// Builds the full-window 2x2 ImGui workspace with playback controls, detector selector, and four panels.
static void draw_workspace(
    const FrameTexture& original_tex,
    const FrameTexture& masked_tex,
    const FrameTexture& detections_tex,
    const std::vector<mapping::LocalConeObservation>& local_cones,
    std::atomic<bool>& paused,
    std::atomic<size_t>& detector_index,
    double compute_ms
) {
    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();

    // Pin the host ImGui window to cover the entire GLFW viewport.
    const ImGuiViewport* viewport = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(viewport->WorkPos);
    ImGui::SetNextWindowSize(viewport->WorkSize);
    constexpr ImGuiWindowFlags host_flags =
        ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
        ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoBringToFrontOnFocus;

    if (ImGui::Begin("VSLAM Workspace", nullptr, host_flags)) {
        // Render pause/resume button and handle Spacebar shortcut.
        bool is_paused = paused.load(std::memory_order_relaxed);
        const char* pause_label = is_paused ? "Resume (Space)" : "Pause (Space)";
        if (ImGui::Button(pause_label, ImVec2(130.0f, 0.0f)) ||
            ImGui::IsKeyPressed(ImGuiKey_Space, false)) {
            is_paused = !is_paused;
            paused.store(is_paused, std::memory_order_relaxed);
        }
        ImGui::SameLine(0.0f, 16.0f);

        // Render radio buttons allowing live switching between cone detectors.
        ImGui::TextUnformatted("Cone Detector:");
        ImGui::SameLine();
        size_t active_idx = detector_index.load(std::memory_order_relaxed);
        if (ImGui::RadioButton("YOLOv9t (FSOCO ONNX Runtime)", active_idx == 0)) {
            detector_index.store(0, std::memory_order_relaxed);
        }
        ImGui::SameLine();
        if (ImGui::RadioButton("Classic CV (HSV + Stripe Pairing)", active_idx == 1)) {
            detector_index.store(1, std::memory_order_relaxed);
        }
        ImGui::SameLine(0.0f, 24.0f);
        ImGui::Text("Compute Time: %.3f ms", compute_ms);
        ImGui::Separator();

        // Split workspace into a symmetric 2x2 grid.
        const ImVec2 avail = ImGui::GetContentRegionAvail();
        const float spacing_x = ImGui::GetStyle().ItemSpacing.x;
        const float spacing_y = ImGui::GetStyle().ItemSpacing.y;
        const float row_height = std::max(0.0f, (avail.y - spacing_y) * 0.5f);
        const float col_width = std::max(0.0f, (avail.x - spacing_x) * 0.5f);

        // Top row: 1. Original Frame (left) and 2. ROI Masked Frame (right).
        draw_frame_panel(
            "OriginalFramePanel",
            "1. Original Frame (Raw Video)",
            original_tex,
            ImVec2(col_width, row_height)
        );
        ImGui::SameLine();
        draw_frame_panel(
            "MaskedFramePanel",
            "2. ROI Masked Frame",
            masked_tex,
            ImVec2(0.0f, row_height)
        );

        // Bottom row: 3. Cone Detections (left) and 4. Local Cone Map (right).
        draw_frame_panel(
            "DetectionsFramePanel",
            "3. Cone Detections (Bounding Boxes + Ground Base Keypoints)",
            detections_tex,
            ImVec2(col_width, 0.0f)
        );
        ImGui::SameLine();
        draw_local_map_panel(
            "LocalMapPanel",
            "4. Local Cone Map (Top-Down 2D + Uncertainty)",
            local_cones,
            ImVec2(0.0f, 0.0f)
        );
    }
    ImGui::End();
}

// Clears the OpenGL framebuffer, renders ImGui draw data, and swaps window buffers.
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

// Destroys OpenGL textures, shuts down ImGui backends, and terminates GLFW.
static void shutdown_ui(
    GLFWwindow* window,
    FrameTexture& original_tex,
    FrameTexture& masked_tex,
    FrameTexture& detections_tex
) {
    destroy_frame_texture(original_tex);
    destroy_frame_texture(masked_tex);
    destroy_frame_texture(detections_tex);

    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();

    glfwDestroyWindow(window);
    glfwTerminate();
}

Viewer::Viewer()
    : render_thread([this](std::stop_token stop_token) { this->render_loop(stop_token); }) {}

Viewer::~Viewer() {
    this->stop();
}

void Viewer::update_frames(
    const cv::Mat& original_bgr,
    const cv::Mat& masked_bgr,
    const cv::Mat& detections_bgr,
    const std::vector<mapping::LocalConeObservation>& local_cones,
    double compute_ms
) {
    if (original_bgr.empty() || masked_bgr.empty() || detections_bgr.empty()) {
        return;
    }

    // Store latest per-frame perception compute latency in milliseconds.
    this->latest_compute_ms.store(compute_ms, std::memory_order_relaxed);

    // Convert BGR frames to RGBA outside the mutex lock.
    cv::Mat original_rgba;
    cv::Mat masked_rgba;
    cv::Mat detections_rgba;
    cv::cvtColor(original_bgr, original_rgba, cv::COLOR_BGR2RGBA);
    cv::cvtColor(masked_bgr, masked_rgba, cv::COLOR_BGR2RGBA);
    cv::cvtColor(detections_bgr, detections_rgba, cv::COLOR_BGR2RGBA);

    // Swap latest frame buffers and local cone observations under lock.
    std::scoped_lock lock(this->frame_mutex);
    this->latest_original_rgba = std::move(original_rgba);
    this->latest_masked_rgba = std::move(masked_rgba);
    this->latest_detections_rgba = std::move(detections_rgba);
    this->latest_local_cones = local_cones;
    ++this->frame_sequence;
}

size_t Viewer::active_detector_index() const noexcept {
    return this->detector_index.load(std::memory_order_relaxed);
}

bool Viewer::is_paused() const noexcept {
    return this->paused.load(std::memory_order_relaxed);
}

bool Viewer::is_running() const noexcept {
    return this->running.load(std::memory_order_relaxed);
}

void Viewer::stop() {
    this->running.store(false, std::memory_order_relaxed);
    if (this->render_thread.joinable()) {
        this->render_thread.request_stop();
        this->render_thread.join();
    }
}

void Viewer::sync_frame_textures(
    FrameTexture& original_tex,
    FrameTexture& masked_tex,
    FrameTexture& detections_tex,
    std::vector<mapping::LocalConeObservation>& local_cones
) {
    cv::Mat local_original_rgba;
    cv::Mat local_masked_rgba;
    cv::Mat local_detections_rgba;
    {
        // Copy shallow cv::Mat headers and local cones under lock when sequence advances.
        std::scoped_lock lock(this->frame_mutex);
        if (this->frame_sequence == original_tex.sequence || this->latest_original_rgba.empty()) {
            return;
        }
        local_original_rgba = this->latest_original_rgba;
        local_masked_rgba = this->latest_masked_rgba;
        local_detections_rgba = this->latest_detections_rgba;
        local_cones = this->latest_local_cones;
        original_tex.sequence = this->frame_sequence;
        masked_tex.sequence = this->frame_sequence;
        detections_tex.sequence = this->frame_sequence;
    }
    // Upload pixel data to GPU textures after releasing the mutex.
    upload_rgba_to_texture(original_tex, local_original_rgba);
    upload_rgba_to_texture(masked_tex, local_masked_rgba);
    upload_rgba_to_texture(detections_tex, local_detections_rgba);
}

void Viewer::render_loop(std::stop_token stop_token) {
    // Initialize window, OpenGL context, and ImGui on the render thread.
    GLFWwindow* window = init_window();
    if (window == nullptr) {
        this->running.store(false, std::memory_order_relaxed);
        return;
    }

    init_imgui(window);
    FrameTexture original_tex = create_frame_texture();
    FrameTexture masked_tex = create_frame_texture();
    FrameTexture detections_tex = create_frame_texture();
    std::vector<mapping::LocalConeObservation> local_cones;

    // Poll events, upload new video frames, and render UI until stopped or closed.
    while (!stop_token.stop_requested() && !glfwWindowShouldClose(window)) {
        glfwPollEvents();
        this->sync_frame_textures(
            original_tex,
            masked_tex,
            detections_tex,
            local_cones
        );
        draw_workspace(
            original_tex,
            masked_tex,
            detections_tex,
            local_cones,
            this->paused,
            this->detector_index,
            this->latest_compute_ms.load(std::memory_order_relaxed)
        );
        present_frame(window);
    }

    this->running.store(false, std::memory_order_relaxed);
    shutdown_ui(
        window,
        original_tex,
        masked_tex,
        detections_tex
    );
}

} // namespace ui
