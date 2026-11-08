#include <print>

#include <Eigen/Dense>
#include <imgui.h>
#include <mp-units/systems/si.h>
#include <opencv2/opencv.hpp>

int main() {
    // 1. mp-units check
    constexpr mp_units::quantity distance = 15.0 * mp_units::si::unit_symbols::m;
    constexpr mp_units::quantity duration = 1.5 * mp_units::si::unit_symbols::s;
    constexpr mp_units::quantity speed = distance / duration;
    std::println("[mp-units] Distance: {}, Duration: {}, Speed: {}", distance, duration, speed);

    // 2. Eigen check
    Eigen::Vector2d cone_local(distance.numerical_value_in(mp_units::si::unit_symbols::m), 2.5);
    Eigen::Rotation2Dd yaw(0.1);
    Eigen::Vector2d cone_rotated = yaw * cone_local;
    std::println("[Eigen]    Cone local: ({:.2f}, {:.2f}) -> rotated: ({:.2f}, {:.2f})",
                 cone_local.x(), cone_local.y(), cone_rotated.x(), cone_rotated.y());

    // 3. OpenCV check
    cv::Mat frame = cv::Mat::zeros(480, 640, CV_8UC3);
    cv::circle(frame, cv::Point(320, 240), 25, cv::Scalar(0, 165, 255), -1);
    cv::Mat gray;
    cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
    int non_zero = cv::countNonZero(gray);
    std::println("[OpenCV]   Version: {}, Frame: {}x{}, Non-zero pixels: {}",
                 CV_VERSION, frame.cols, frame.rows, non_zero);

    // 4. ImGui check
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.DisplaySize = ImVec2(640.0f, 480.0f);
    unsigned char* pixels = nullptr;
    int width = 0, height = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);

    ImGui::NewFrame();
    ImGui::SetNextWindowSize(ImVec2(200.0f, 100.0f));
    ImGui::Begin("VSLAM Dependency Check");
    ImGui::Text("Speed: %.2f m/s",
                speed.numerical_value_in(mp_units::si::unit_symbols::m / mp_units::si::unit_symbols::s));
    ImGui::End();
    ImGui::Render();

    ImDrawData* draw_data = ImGui::GetDrawData();
    std::println("[ImGui]    Version: {}, DrawLists generated: {}, Total Vtx: {}",
                 IMGUI_VERSION,
                 draw_data ? draw_data->CmdLists.Size : 0,
                 draw_data ? draw_data->TotalVtxCount : 0);
    ImGui::DestroyContext();

    return 0;
}
