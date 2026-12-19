#include "ui/gl_helpers.hpp"

#include <algorithm>
#include <cstdint>
#include <print>

#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>

namespace ui {

// Logs GLFW error codes and descriptions to stderr.
static void glfw_error_callback(int32_t error, const char* description) {
    std::println(stderr, "[GLFW Error {}]: {}", error, description);
}

GLFWwindow* init_window(
    int32_t width,
    int32_t height,
    const char* title
) {
    // Configure GLFW error reporting and disable Wayland libdecor plugin warnings.
    glfwSetErrorCallback(glfw_error_callback);
    glfwInitHint(GLFW_WAYLAND_LIBDECOR, GLFW_WAYLAND_DISABLE_LIBDECOR);
    if (!glfwInit()) {
        std::println(stderr, "[ui] Failed to initialize GLFW");
        return nullptr;
    }

    // Request an OpenGL 3.3 Core Profile context.
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);

    GLFWwindow* window = glfwCreateWindow(
        width,
        height,
        title,
        nullptr,
        nullptr
    );
    if (window == nullptr) {
        std::println(stderr, "[ui] Failed to create GLFW window");
        glfwTerminate();
        return nullptr;
    }

    // Bind OpenGL context to the calling thread and enable vsync.
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);
    return window;
}

void init_imgui(GLFWwindow* window) {
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    // Disable imgui.ini file generation on disk.
    io.IniFilename = nullptr;
    ImGui::StyleColorsDark();

    ImGui_ImplGlfw_InitForOpenGL(window, true);
    ImGui_ImplOpenGL3_Init("#version 330");
}

FrameTexture create_frame_texture() {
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

void destroy_frame_texture(FrameTexture& tex) {
    if (tex.id != 0) {
        glDeleteTextures(1, &tex.id);
        tex.id = 0;
    }
}

void upload_bgr_to_texture(FrameTexture& tex, const cv::Mat& bgr) {
    if (bgr.empty() || bgr.type() != CV_8UC3) {
        return;
    }

    glBindTexture(GL_TEXTURE_2D, tex.id);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glPixelStorei(
        GL_UNPACK_ROW_LENGTH,
        static_cast<GLint>(bgr.step / bgr.elemSize())
    );

    // Reallocate texture storage if dimensions changed, otherwise update in place using GL_BGR.
    if (bgr.cols != tex.width || bgr.rows != tex.height) {
        tex.width = bgr.cols;
        tex.height = bgr.rows;
        glTexImage2D(
            GL_TEXTURE_2D,
            0,
            GL_RGB8,
            tex.width,
            tex.height,
            0,
            GL_BGR,
            GL_UNSIGNED_BYTE,
            bgr.data
        );
    } else {
        glTexSubImage2D(
            GL_TEXTURE_2D,
            0,
            0,
            0,
            tex.width,
            tex.height,
            GL_BGR,
            GL_UNSIGNED_BYTE,
            bgr.data
        );
    }

    glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
    glBindTexture(GL_TEXTURE_2D, 0);
}

void upload_bgra_to_texture(FrameTexture& tex, const cv::Mat& bgra) {
    if (bgra.empty() || bgra.type() != CV_8UC4) {
        return;
    }

    glBindTexture(GL_TEXTURE_2D, tex.id);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glPixelStorei(
        GL_UNPACK_ROW_LENGTH,
        static_cast<GLint>(bgra.step / bgra.elemSize())
    );

    if (bgra.cols != tex.width || bgra.rows != tex.height) {
        tex.width = bgra.cols;
        tex.height = bgra.rows;
        glTexImage2D(
            GL_TEXTURE_2D,
            0,
            GL_RGBA8,
            tex.width,
            tex.height,
            0,
            GL_BGRA,
            GL_UNSIGNED_BYTE,
            bgra.data
        );
    } else {
        glTexSubImage2D(
            GL_TEXTURE_2D,
            0,
            0,
            0,
            tex.width,
            tex.height,
            GL_BGRA,
            GL_UNSIGNED_BYTE,
            bgra.data
        );
    }

    glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
    glBindTexture(GL_TEXTURE_2D, 0);
}

ImVec2 compute_aspect_fit_size(
    float tex_w,
    float tex_h,
    ImVec2 avail
) noexcept {
    if (tex_w <= 0.0f || tex_h <= 0.0f || avail.x <= 0.0f || avail.y <= 0.0f) {
        return ImVec2(0.0f, 0.0f);
    }
    const float scale = std::min(avail.x / tex_w, avail.y / tex_h);
    return ImVec2(tex_w * scale, tex_h * scale);
}

void present_frame(GLFWwindow* window) {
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

void shutdown_imgui_and_window(GLFWwindow* window) {
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();

    glfwDestroyWindow(window);
    glfwTerminate();
}

} // namespace ui
