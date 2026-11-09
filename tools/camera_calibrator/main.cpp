#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <numbers>
#include <print>
#include <string>
#include <vector>

#include <Eigen/Dense>
#include <opencv2/videoio.hpp>

#include "perception/cone_detector.hpp"
#include "perception/yolo_cone_detector.hpp"
#include "utils/quantities.hpp"

// Standard Formula Student small cone physical height (325 mm).
inline constexpr utils::Length SMALL_CONE_HEIGHT = utils::length(0.325);

// Default horizontal field of view for onboard action/machine-vision cameras.
inline constexpr utils::DegAngle DEFAULT_HFOV_DEG = utils::degAngle(90.0);

// Single 2D cone sample used for projective geometry calibration.
struct ConeSample {
    double u_px{0.0};
    double v_px{0.0};
    double height_px{0.0};
    perception::ConeColor color{perception::ConeColor::Unknown};
    int32_t frame_index{0};
};

// Estimated camera intrinsics, extrinsics, and horizon row solved from cone detections.
struct EstimatedCameraConfig {
    std::string video_filename{"video.mp4"};
    int32_t width_px{1920};
    int32_t height_px{1080};
    double fps{24.0};

    double fx_px{960.0};
    double fy_px{960.0};
    double cx_px{960.0};
    double cy_px{540.0};
    utils::DegAngle hfov_deg{DEFAULT_HFOV_DEG};
    utils::DegAngle vfov_deg{utils::degAngle(58.7)};

    utils::Length x_m{utils::length(0.45)};
    utils::Length y_m{utils::length(0.0)};
    utils::Length z_m{utils::length(1.12)};
    utils::DegAngle roll_deg{utils::degAngle(0.0)};
    utils::DegAngle pitch_deg{utils::degAngle(15.0)};
    utils::DegAngle yaw_deg{utils::degAngle(0.0)};

    int32_t horizon_y_px{250};
    size_t num_inliers{0};
};

// Locates the YOLO ONNX model whether invoked from repo root or tools/camera_calibrator.
static std::string resolve_model_path() {
    const std::vector<std::string> candidates = {
        "models/yolov9t_fsoco.onnx",
        "../../models/yolov9t_fsoco.onnx",
        "../models/yolov9t_fsoco.onnx"
    };
    for (const std::string& path : candidates) {
        if (std::filesystem::exists(path)) {
            return path;
        }
    }
    return "models/yolov9t_fsoco.onnx";
}

// Estimates camera yaw from the straightest frame's left/right boundary vanishing point.
static utils::DegAngle estimate_yaw_from_straight_frame(
    const std::vector<ConeSample>& samples,
    double v_horizon_px,
    double cx_px,
    double fx_px
) {
    // Group samples by frame index and find the frame where left/right boundaries are straightest.
    int32_t max_frame = 0;
    for (const ConeSample& s : samples) {
        max_frame = std::max(max_frame, s.frame_index);
    }

    double best_rms_px = std::numeric_limits<double>::infinity();
    double best_u_vanish_px = cx_px;
    bool found_straight = false;

    for (int32_t f = 0; f <= max_frame; ++f) {
        std::vector<const ConeSample*> blue_pts;
        std::vector<const ConeSample*> yellow_pts;
        for (const ConeSample& s : samples) {
            if (s.frame_index != f) {
                continue;
            }
            if (s.color == perception::ConeColor::Blue) {
                blue_pts.push_back(&s);
            } else if (s.color == perception::ConeColor::Yellow) {
                yellow_pts.push_back(&s);
            }
        }

        if (blue_pts.size() < 3 || yellow_pts.size() < 3) {
            continue;
        }

        // Jointly fit u = u_vanish + m_blue * (v - v_hor) and u = u_vanish + m_yellow * (v - v_hor).
        const size_t n_pts = blue_pts.size() + yellow_pts.size();
        Eigen::MatrixXd mat_a(static_cast<Eigen::Index>(n_pts), 3);
        Eigen::VectorXd vec_u(static_cast<Eigen::Index>(n_pts));
        Eigen::Index r = 0;

        for (const ConeSample* s : blue_pts) {
            mat_a(r, 0) = 1.0;
            mat_a(r, 1) = s->v_px - v_horizon_px;
            mat_a(r, 2) = 0.0;
            vec_u(r) = s->u_px;
            ++r;
        }
        for (const ConeSample* s : yellow_pts) {
            mat_a(r, 0) = 1.0;
            mat_a(r, 1) = 0.0;
            mat_a(r, 2) = s->v_px - v_horizon_px;
            vec_u(r) = s->u_px;
            ++r;
        }

        const Eigen::Vector3d sol = mat_a.colPivHouseholderQr().solve(vec_u);
        const double u_vanish = sol(0);
        const double m_blue = sol(1);
        const double m_yellow = sol(2);

        // Require left boundary to slope left (m_blue < 0) and right boundary to slope right (m_yellow > 0).
        if (m_blue >= -0.2 || m_yellow <= 0.2) {
            continue;
        }

        const Eigen::VectorXd res = mat_a * sol - vec_u;
        const double rms_px = std::sqrt(res.squaredNorm() / static_cast<double>(n_pts));
        if (rms_px < best_rms_px) {
            best_rms_px = rms_px;
            best_u_vanish_px = u_vanish;
            found_straight = true;
        }
    }

    if (!found_straight) {
        return utils::degAngle(0.0);
    }

    const double yaw_rad = -std::atan((best_u_vanish_px - cx_px) / fx_px);
    if (std::abs(yaw_rad) > (15.0 * std::numbers::pi / 180.0)) {
        return utils::degAngle(0.0);
    }
    return utils::degAngle(yaw_rad * 180.0 / std::numbers::pi);
}

// Fits the perspective scale relation h = k * (v_b - v_hor) and solves camera extrinsics.
static EstimatedCameraConfig solve_camera_config(
    const std::string& video_path,
    int32_t width_px,
    int32_t height_px,
    double fps,
    const std::vector<ConeSample>& samples
) {
    EstimatedCameraConfig out;
    out.video_filename = std::filesystem::path(video_path).filename().string();
    out.width_px = width_px;
    out.height_px = height_px;
    out.fps = fps;
    out.cx_px = 0.5 * static_cast<double>(width_px);
    out.cy_px = 0.5 * static_cast<double>(height_px);

    // Compute focal length and vertical FOV from horizontal FOV and image dimensions.
    const utils::Angle hfov_rad = out.hfov_deg;
    out.fx_px = out.cx_px / std::tan(0.5 * utils::siValue(hfov_rad));
    out.fy_px = out.fx_px;
    const double vfov_rad = 2.0 * std::atan(out.cy_px / out.fy_px);
    out.vfov_deg = utils::degAngle(vfov_rad * 180.0 / std::numbers::pi);

    if (samples.size() < 6) {
        return out;
    }

    // Perform 2-pass least-squares regression of h_i = k * v_i + c using relative error gating.
    std::vector<uint8_t> inlier_mask(samples.size(), 1);
    double slope_k = 0.25;
    double intercept_c = -60.0;

    for (int32_t pass = 0; pass < 2; ++pass) {
        size_t active_count = 0;
        for (uint8_t keep : inlier_mask) {
            if (keep != 0) {
                ++active_count;
            }
        }
        if (active_count < 6) {
            break;
        }

        Eigen::MatrixXd mat_a(static_cast<Eigen::Index>(active_count), 2);
        Eigen::VectorXd vec_b(static_cast<Eigen::Index>(active_count));
        Eigen::Index row = 0;
        for (size_t i = 0; i < samples.size(); ++i) {
            if (inlier_mask[i] == 0) {
                continue;
            }
            mat_a(row, 0) = samples[i].v_px;
            mat_a(row, 1) = 1.0;
            vec_b(row) = samples[i].height_px;
            ++row;
        }

        const Eigen::Vector2d sol = mat_a.colPivHouseholderQr().solve(vec_b);
        slope_k = std::max(1.0e-4, sol(0));
        intercept_c = sol(1);

        // Reject clear outliers whose relative height error exceeds 25%.
        size_t new_inliers = 0;
        for (size_t i = 0; i < samples.size(); ++i) {
            const double pred_h = std::max(5.0, slope_k * samples[i].v_px + intercept_c);
            const double rel_err = std::abs(samples[i].height_px - pred_h) / pred_h;
            inlier_mask[i] = (rel_err <= 0.25) ? 1 : 0;
            if (inlier_mask[i] != 0) {
                ++new_inliers;
            }
        }
        out.num_inliers = new_inliers;
    }

    // Horizon row is where cone pixel height vanishes: slope_k * v_hor + c = 0.
    const double v_horizon_px = -intercept_c / slope_k;
    out.horizon_y_px = std::clamp(
        static_cast<int32_t>(std::lround(v_horizon_px)),
        int32_t{0},
        height_px - 1
    );

    // Solve camera pitch from horizon vertical offset and z_m from slope_k.
    const double pitch_rad = std::atan((out.cy_px - v_horizon_px) / out.fy_px);
    out.pitch_deg = utils::degAngle(pitch_rad * 180.0 / std::numbers::pi);
    out.z_m = SMALL_CONE_HEIGHT / (slope_k * std::cos(pitch_rad));

    // Estimate camera yaw from the straightest track frame's vanishing point.
    out.yaw_deg = estimate_yaw_from_straight_frame(
        samples,
        v_horizon_px,
        out.cx_px,
        out.fx_px
    );

    return out;
}

// Standalone tool that estimates camera_config.yaml parameters directly from a track video.
int main(int argc, char** argv) {
    const std::string video_path =
        (argc > 1) ? argv[1] : "../../input/bcn_trackdrive/video.mp4";
    const int32_t max_sampled_frames =
        (argc > 2) ? std::max(5, std::stoi(argv[2])) : 35;

    cv::VideoCapture cap(video_path);
    if (!cap.isOpened()) {
        std::println(stderr, "Failed to open video: {}", video_path);
        return 1;
    }

    const int32_t width_px = static_cast<int32_t>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    const int32_t height_px = static_cast<int32_t>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    const double fps = cap.get(cv::CAP_PROP_FPS);
    const int32_t total_frames = std::max(
        1,
        static_cast<int32_t>(cap.get(cv::CAP_PROP_FRAME_COUNT))
    );
    const int32_t frame_stride = std::max(1, total_frames / max_sampled_frames);

    std::println(
        "[camera_calibrator] Scanning {} ({}x{} @ {:.3f} FPS, {} total frames, stride {})...",
        video_path,
        width_px,
        height_px,
        fps,
        total_frames,
        frame_stride
    );

    perception::YoloConeDetector detector(
        perception::YoloConeDetectorConfig{
            .model_path = resolve_model_path()
        }
    );

    std::vector<ConeSample> samples;
    cv::Mat frame;
    int32_t sampled_count = 0;

    for (int32_t f = 0; f < total_frames && cap.read(frame); ++f) {
        if (f % frame_stride != 0) {
            continue;
        }
        ++sampled_count;

        const std::vector<perception::ConeDetection> detections = detector.detect(frame);
        for (const perception::ConeDetection& det : detections) {
            // Keep high-confidence small cones not clipped by the bottom image border.
            if (det.color != perception::ConeColor::Blue &&
                det.color != perception::ConeColor::Yellow) {
                continue;
            }
            if (det.confidence < 0.70f ||
                det.bbox.height < 20 ||
                det.bbox.y + det.bbox.height >= height_px - 6) {
                continue;
            }

            const cv::Point2f base_pt = det.base_center();
            samples.push_back(ConeSample{
                .u_px = static_cast<double>(base_pt.x),
                .v_px = static_cast<double>(base_pt.y),
                .height_px = static_cast<double>(det.bbox.height),
                .color = det.color,
                .frame_index = f
            });
        }
    }

    const EstimatedCameraConfig est = solve_camera_config(
        video_path,
        width_px,
        height_px,
        fps,
        samples
    );

    std::println(
        "[camera_calibrator] Fitted {} inlier cones out of {} detections across {} frames.\n",
        est.num_inliers,
        samples.size(),
        sampled_count
    );

    // Output a ready-to-paste camera_config.yaml to stdout.
    std::println("# Auto-generated camera configuration from {}", video_path);
    std::println("video:");
    std::println("  file: \"{}\"", est.video_filename);
    std::println("  width: {}", est.width_px);
    std::println("  height: {}", est.height_px);
    std::println("  fps: {:.3f}\n", est.fps);

    std::println("intrinsics:");
    std::println("  fx: {:.1f}", est.fx_px);
    std::println("  fy: {:.1f}", est.fy_px);
    std::println("  cx: {:.1f}", est.cx_px);
    std::println("  cy: {:.1f}", est.cy_px);
    std::println("  hfov_deg: {:.1f}", utils::siValue(est.hfov_deg));
    std::println("  vfov_deg: {:.1f}\n", utils::siValue(est.vfov_deg));

    std::println("# Vehicle frame (ISO 8855): +X forward, +Y left, +Z up");
    std::println("extrinsics:");
    std::println("  x_m: {:.2f}", utils::siValue(est.x_m));
    std::println("  y_m: {:.2f}", utils::siValue(est.y_m));
    std::println("  z_m: {:.2f}", utils::siValue(est.z_m));
    std::println("  roll_deg: {:.2f}", utils::siValue(est.roll_deg));
    std::println("  pitch_deg: {:.2f}", utils::siValue(est.pitch_deg));
    std::println("  yaw_deg: {:.2f}\n", utils::siValue(est.yaw_deg));

    std::println("roi:");
    std::println("  horizon_y: {}", est.horizon_y_px);
    std::println("  ego_polygon: [] # Use tools/roi_generator to place ego mask vertices");

    return 0;
}
