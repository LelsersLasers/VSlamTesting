#include "ui/viewer.hpp"

#include <algorithm>
#include <print>

#include <GLFW/glfw3.h>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>
#include <opencv2/imgproc.hpp>

namespace ui {

namespace {

void glfw_error_callback(int error, const char* description) {
    std::println(stderr, "[GLFW Error {}]: {}", error, description);
}

ImVec2 compute_aspect_fit_size(float tex_w, float tex_h, ImVec2 avail) {
    if (tex_w <= 0.0f || tex_h <= 0.0f || avail.x <= 0.0f || avail.y <= 0.0f) {
        return ImVec2(0.0f, 0.0f);
    }
    const float scale = std::min(avail.x / tex_w, avail.y / tex_h);
    return ImVec2(tex_w * scale, tex_h * scale);
}

} // namespace

Viewer::Viewer()
    : render_thread_([this](std::stop_token stop_token) { render_loop(stop_token); }) {}

Viewer::~Viewer() {
    stop();
}

void Viewer::update_frame(const cv::Mat& bgr_frame) {
    if (bgr_frame.empty()) {
        return;
    }

    cv::Mat rgba;
    cv::cvtColor(bgr_frame, rgba, cv::COLOR_BGR2RGBA);

    std::scoped_lock lock(frame_mutex_);
    latest_rgba_frame_ = std::move(rgba);
    ++frame_sequence_;
}

bool Viewer::is_running() const noexcept {
    return running_.load(std::memory_order_relaxed);
}

void Viewer::stop() {
    running_.store(false, std::memory_order_relaxed);
    if (render_thread_.joinable()) {
        render_thread_.request_stop();
        render_thread_.join();
    }
}

void Viewer::render_loop(std::stop_token stop_token) {
    glfwSetErrorCallback(glfw_error_callback);
    glfwInitHint(GLFW_WAYLAND_LIBDECOR, GLFW_WAYLAND_DISABLE_LIBDECOR);
    if (!glfwInit()) {
        std::println(stderr, "[ui::Viewer] Failed to initialize GLFW");
        running_.store(false, std::memory_order_relaxed);
        return;
    }

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);

    GLFWwindow* window = glfwCreateWindow(1280, 720, "VSLAM Testing", nullptr, nullptr);
    if (window == nullptr) {
        std::println(stderr, "[ui::Viewer] Failed to create GLFW window");
        glfwTerminate();
        running_.store(false, std::memory_order_relaxed);
        return;
    }

    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    ImGui::StyleColorsDark();

    ImGui_ImplGlfw_InitForOpenGL(window, true);
    ImGui_ImplOpenGL3_Init("#version 330");

    GLuint frame_texture = 0;
    glGenTextures(1, &frame_texture);
    glBindTexture(GL_TEXTURE_2D, frame_texture);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glBindTexture(GL_TEXTURE_2D, 0);

    int tex_width = 0;
    int tex_height = 0;
    std::uint64_t uploaded_sequence = 0;
    cv::Mat local_rgba;

    while (!stop_token.stop_requested() && !glfwWindowShouldClose(window)) {
        glfwPollEvents();

        bool has_new_frame = false;
        {
            std::scoped_lock lock(frame_mutex_);
            if (frame_sequence_ != uploaded_sequence && !latest_rgba_frame_.empty()) {
                local_rgba = latest_rgba_frame_;
                uploaded_sequence = frame_sequence_;
                has_new_frame = true;
            }
        }

        if (has_new_frame) {
            glBindTexture(GL_TEXTURE_2D, frame_texture);
            glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
            if (local_rgba.cols != tex_width || local_rgba.rows != tex_height) {
                tex_width = local_rgba.cols;
                tex_height = local_rgba.rows;
                glTexImage2D(GL_TEXTURE_2D,
                             0,
                             GL_RGBA,
                             tex_width,
                             tex_height,
                             0,
                             GL_RGBA,
                             GL_UNSIGNED_BYTE,
                             local_rgba.data);
            } else {
                glTexSubImage2D(GL_TEXTURE_2D,
                                0,
                                0,
                                0,
                                tex_width,
                                tex_height,
                                GL_RGBA,
                                GL_UNSIGNED_BYTE,
                                local_rgba.data);
            }
            glBindTexture(GL_TEXTURE_2D, 0);
        }

        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();

        const ImGuiViewport* viewport = ImGui::GetMainViewport();
        ImGui::SetNextWindowPos(viewport->WorkPos);
        ImGui::SetNextWindowSize(viewport->WorkSize);
        constexpr ImGuiWindowFlags host_flags =
            ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
            ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoBringToFrontOnFocus;

        if (ImGui::Begin("VSLAM Workspace", nullptr, host_flags)) {
            ImGui::Text("1. Original Frame (Raw Video)");
            ImGui::Separator();

            if (tex_width > 0 && tex_height > 0) {
                const ImVec2 avail = ImGui::GetContentRegionAvail();
                const ImVec2 img_size = compute_aspect_fit_size(
                    static_cast<float>(tex_width), static_cast<float>(tex_height), avail);
                ImGui::Image(static_cast<ImTextureID>(frame_texture), img_size);
            } else {
                ImGui::TextDisabled("Waiting for video frame...");
            }
        }
        ImGui::End();

        ImGui::Render();
        int display_w = 0;
        int display_h = 0;
        glfwGetFramebufferSize(window, &display_w, &display_h);
        glViewport(0, 0, display_w, display_h);
        glClearColor(0.05f, 0.06f, 0.08f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
        glfwSwapBuffers(window);
    }

    running_.store(false, std::memory_order_relaxed);

    if (frame_texture != 0) {
        glDeleteTextures(1, &frame_texture);
    }

    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();

    glfwDestroyWindow(window);
    glfwTerminate();
}

} // namespace ui
