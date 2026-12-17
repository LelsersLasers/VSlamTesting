#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <optional>
#include <print>
#include <string>
#include <vector>

#include <Eigen/Dense>
#include <opencv2/videoio.hpp>

#include "perception/cone_detector.hpp"
#include "perception/yolo_cone_detector.hpp"
#include "utils/quantities.hpp"

inline constexpr size_t MIN_CALIBRATION_INLIERS = 6;
inline constexpr double INLIER_RELATIVE_ERROR_LIMIT = 0.25;

// Single 2D cone sample used for projective geometry calibration.
struct ConeSample {
    double v_px{0.0};
    double height_px{0.0};
};

// Focal-length-independent camera and projective geometry parameters solved from video + cones.
struct ComputedCameraMetrics {
    int32_t width_px{0};
    int32_t height_px{0};
    double fps{0.0};
    double cx_px{0.0};
    double cy_px{0.0};

    double slope_dh_dv{0.0};
    double horizon_y_px{0.0};
    double rmse_height_px{0.0};
    utils::Length z_first_order{utils::length(0.0)};
    size_t num_inliers{0};
    std::vector<ConeSample> inlier_samples{};
};

// Camera intrinsics and extrinsics derived once a horizontal field of view is specified.
struct HfovDerivedMetrics {
    utils::Angle hfov{utils::angle(0.0)};
    utils::Angle vfov{utils::angle(0.0)};
    double fx_px{0.0};
    double fy_px{0.0};
    utils::Angle pitch{utils::angle(0.0)};
    utils::Length z_m{utils::length(0.0)};
};

// Result of a single least-squares regression and relative-error inlier pass.
struct RegressionPassResult {
    double slope_k{0.0};
    double intercept_c{0.0};
    double rmse_height_px{0.0};
    size_t num_inliers{0};
    std::vector<uint8_t> inlier_mask{};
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

// Solves one pass of $h_i = k v_i + c$ over active inliers and returns updated inlier classification.
[[nodiscard]] static std::optional<RegressionPassResult> run_regression_pass(
    const std::vector<ConeSample>& samples,
    const std::vector<uint8_t>& active_mask
) {
    const auto active_count = static_cast<size_t>(
        std::ranges::count_if(active_mask, [](uint8_t keep) { return keep != 0; })
    );
    if (active_count < MIN_CALIBRATION_INLIERS) {
        return std::nullopt;
    }

    Eigen::MatrixXd mat_a(static_cast<Eigen::Index>(active_count), 2);
    Eigen::VectorXd vec_b(static_cast<Eigen::Index>(active_count));
    Eigen::Index row = 0;
    for (size_t i = 0; i < samples.size(); ++i) {
        if (active_mask[i] == 0) {
            continue;
        }
        mat_a(row, 0) = samples[i].v_px;
        mat_a(row, 1) = 1.0;
        vec_b(row) = samples[i].height_px;
        ++row;
    }

    const Eigen::Vector2d sol = mat_a.colPivHouseholderQr().solve(vec_b);
    const double slope_k = std::max(1.0e-4, sol(0));
    const double intercept_c = sol(1);

    // Reject outliers whose relative height error $|h_i - \hat{h}_i| / \hat{h}_i$ exceeds 25%.
    std::vector<uint8_t> next_mask(samples.size(), 0);
    size_t new_inliers = 0;
    double sq_err_sum = 0.0;
    for (size_t i = 0; i < samples.size(); ++i) {
        const double pred_h = std::max(5.0, slope_k * samples[i].v_px + intercept_c);
        const double err = samples[i].height_px - pred_h;
        const double rel_err = std::abs(err) / pred_h;
        if (rel_err <= INLIER_RELATIVE_ERROR_LIMIT) {
            next_mask[i] = 1;
            ++new_inliers;
            sq_err_sum += err * err;
        }
    }

    const double rmse = (new_inliers > 0)
        ? std::sqrt(sq_err_sum / static_cast<double>(new_inliers))
        : 0.0;

    return RegressionPassResult{
        .slope_k = slope_k,
        .intercept_c = intercept_c,
        .rmse_height_px = rmse,
        .num_inliers = new_inliers,
        .inlier_mask = std::move(next_mask)
    };
}

// Fits the perspective scale relation without assuming focal length:
// $$ h(v_b) = k (v_b - v_{\text{horizon}}) = k v_b + c, \quad Z_{\text{cam}} = \frac{H_{\text{cone}}}{k} $$
[[nodiscard]] static std::expected<ComputedCameraMetrics, std::string> compute_camera_metrics(
    int32_t width_px,
    int32_t height_px,
    double fps,
    const std::vector<ConeSample>& samples
) {
    if (samples.size() < MIN_CALIBRATION_INLIERS) {
        return std::unexpected(std::format(
            "Insufficient cone detections ({} found, need at least {}) to solve camera geometry.",
            samples.size(),
            MIN_CALIBRATION_INLIERS
        ));
    }

    std::vector<uint8_t> inlier_mask(samples.size(), 1);
    std::vector<uint8_t> fitted_mask = inlier_mask;
    std::optional<RegressionPassResult> latest_pass{};

    for (int32_t pass = 0; pass < 2; ++pass) {
        std::optional<RegressionPassResult> pass_res =
            run_regression_pass(samples, inlier_mask);
        if (!pass_res.has_value()) {
            break;
        }
        inlier_mask = pass_res->inlier_mask;
        fitted_mask = inlier_mask;
        latest_pass = std::move(pass_res);
    }

    if (!latest_pass.has_value() || latest_pass->num_inliers < MIN_CALIBRATION_INLIERS) {
        return std::unexpected(std::format(
            "Insufficient regression inliers ({} / {} detections) to solve camera geometry.",
            latest_pass.has_value() ? latest_pass->num_inliers : size_t{0},
            samples.size()
        ));
    }

    std::vector<ConeSample> inlier_samples;
    inlier_samples.reserve(samples.size());
    for (size_t i = 0; i < samples.size(); ++i) {
        if (fitted_mask[i] != 0) {
            inlier_samples.push_back(samples[i]);
        }
    }

    // Horizon row is where cone pixel height vanishes:
    // $$ v_{\text{horizon}} = -\frac{c}{k}, \quad Z_{\text{cam}} = \frac{H_{\text{cone}}}{k} $$
    return ComputedCameraMetrics{
        .width_px = width_px,
        .height_px = height_px,
        .fps = fps,
        .cx_px = 0.5 * static_cast<double>(width_px),
        .cy_px = 0.5 * static_cast<double>(height_px),
        .slope_dh_dv = latest_pass->slope_k,
        .horizon_y_px = -latest_pass->intercept_c / latest_pass->slope_k,
        .rmse_height_px = latest_pass->rmse_height_px,
        .z_first_order = perception::SMALL_CONE_HEIGHT / latest_pass->slope_k,
        .num_inliers = latest_pass->num_inliers,
        .inlier_samples = std::move(inlier_samples)
    };
}

// Evaluates focal length, vertical FOV, pitch angle, and foreshortening-refined camera height for a given HFOV:
// $$ f_x = f_y = \frac{c_x}{\tan(\text{HFOV}/2)}, \quad \text{VFOV} = 2\arctan\left(\frac{c_y}{f_y}\right), \quad \theta = \arctan\left(\frac{c_y - v_{\text{horizon}}}{f_y}\right), \quad Z_{\text{cam}} = \frac{H_{\text{cone}}}{k} $$
static HfovDerivedMetrics derive_metrics_for_hfov(
    const ComputedCameraMetrics& base,
    utils::Angle hfov
) {
    HfovDerivedMetrics d;
    d.hfov = hfov;

    d.fx_px = base.cx_px / std::tan(0.5 * utils::siValue(hfov));
    d.fy_px = d.fx_px;

    d.vfov = utils::angle(2.0 * std::atan(base.cy_px / d.fy_px));

    const double h_cone_m = utils::siValue(perception::SMALL_CONE_HEIGHT);
    const double r_cone_m = utils::siValue(perception::SMALL_CONE_BASE_RADIUS);

    double pitch_rad = std::atan((base.cy_px - base.horizon_y_px) / d.fy_px);
    double z_cam_m = utils::siValue(base.z_first_order);

    // Refine horizon_y and slope k for second-order perspective foreshortening between the
    // cone's front base perimeter $(X_{\text{base}}, 0)$ and apex $(X_{\text{base}} + r_{\text{cone}}, H_{\text{cone}})$,
    // which differ in optical depth by $\Delta Z_c = r_{\text{cone}}\cos\theta - H_{\text{cone}}\sin\theta$:
    // $$ v_{\text{corr}, i} = v_i + \frac{Z_{\text{cam}} - H_{\text{cone}}}{H_{\text{cone}}}\frac{\cos\theta\,\Delta Z_c}{Z_{\text{cam}}\,f_y}(v_i - v_{\text{horizon}})^2 $$
    if (base.inlier_samples.size() >= MIN_CALIBRATION_INLIERS && z_cam_m > h_cone_m + 0.05) {
        const double delta_z_c =
            r_cone_m * std::cos(pitch_rad) - h_cone_m * std::sin(pitch_rad);
        const double foreshortening_coeff =
            ((z_cam_m - h_cone_m) / h_cone_m) *
            ((std::cos(pitch_rad) * delta_z_c) / (z_cam_m * d.fy_px));

        Eigen::MatrixXd mat_a(
            static_cast<Eigen::Index>(base.inlier_samples.size()), 2
        );
        Eigen::VectorXd vec_b(
            static_cast<Eigen::Index>(base.inlier_samples.size())
        );
        for (size_t i = 0; i < base.inlier_samples.size(); ++i) {
            const double dv = base.inlier_samples[i].v_px - base.horizon_y_px;
            const double v_corr =
                base.inlier_samples[i].v_px + foreshortening_coeff * dv * dv;
            mat_a(static_cast<Eigen::Index>(i), 0) = v_corr;
            mat_a(static_cast<Eigen::Index>(i), 1) = 1.0;
            vec_b(static_cast<Eigen::Index>(i)) = base.inlier_samples[i].height_px;
        }

        const Eigen::Vector2d sol = mat_a.colPivHouseholderQr().solve(vec_b);
        const double refined_k = std::max(1.0e-4, sol(0));
        const double refined_horizon_y = -sol(1) / refined_k;

        pitch_rad = std::atan((base.cy_px - refined_horizon_y) / d.fy_px);
        z_cam_m = h_cone_m / refined_k;
    }

    d.pitch = utils::angle(pitch_rad);
    d.z_m = utils::length(z_cam_m);
    return d;
}

// Standalone tool that computes camera parameters programmatically from a track video.
int main(int argc, char** argv) {
    const std::string video_path = resolve_video_path(argc, argv);
    int32_t max_sampled_frames = 120;
    bool has_user_hfov = false;
    utils::Angle user_hfov = utils::degAngle(0.0);
    try {
        if (argc > 2) {
            max_sampled_frames = std::max(5, std::stoi(argv[2]));
        }
        if (argc > 3) {
            const double hfov_deg = std::stod(argv[3]);
            if (!std::isfinite(hfov_deg) || hfov_deg <= 0.0 || hfov_deg >= 180.0) {
                std::println(stderr, "Invalid HFOV '{}': must be in (0, 180) degrees.", argv[3]);
                return 1;
            }
            has_user_hfov = true;
            user_hfov = utils::degAngle(hfov_deg);
        }
    } catch (const std::exception& ex) {
        std::println(stderr, "Invalid numeric CLI argument: {}", ex.what());
        return 1;
    }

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
        "Scanning {} ({} frames, sampling every {} frames)...",
        video_path,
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
                .v_px = static_cast<double>(base_pt.y),
                .height_px = static_cast<double>(det.bbox.height)
            });
        }
    }

    const std::expected<ComputedCameraMetrics, std::string> expected_metrics =
        compute_camera_metrics(
            width_px,
            height_px,
            fps,
            samples
        );

    if (!expected_metrics.has_value()) {
        std::println(stderr, "{}", expected_metrics.error());
        return 1;
    }
    const ComputedCameraMetrics& m = *expected_metrics;

    std::println("\n=== Programmatically Computed Values ===");
    std::println("Video Stream:");
    std::println("  width        : {} px", m.width_px);
    std::println("  height       : {} px", m.height_px);
    std::println("  fps          : {:.3f}", m.fps);
    std::println("  cx, cy       : {:.1f} px, {:.1f} px", m.cx_px, m.cy_px);

    std::println(
        "\nProjective Cone Fit ({} inliers / {} detections across {} frames, RMSE {:.2f} px):",
        m.num_inliers,
        samples.size(),
        sampled_count,
        m.rmse_height_px
    );
    std::println(
        "  horizon_y    : {:.1f} px (rounded: {})",
        m.horizon_y_px,
        static_cast<int32_t>(std::lround(m.horizon_y_px))
    );
    std::println("  dh / dv      : {:.5f} px/px", m.slope_dh_dv);
    std::println("  z_cam (1st)  : {:.3f} m", utils::siValue(m.z_first_order));

    // Decompose horizon_y and first-order camera height into pitch_deg and z_m as a function of HFOV.
    const std::vector<utils::Angle> hfov_list = has_user_hfov
        ? std::vector<utils::Angle>{user_hfov}
        : std::vector<utils::Angle>{
            utils::degAngle(80.0),
            utils::degAngle(90.0),
            utils::degAngle(100.0),
            utils::degAngle(110.0)
        };

    std::println("\nFocal-Length Dependent Values (by Horizontal FOV):");
    std::println("  {:>8}  {:>9}  {:>8}  {:>9}  {:>7}", "hfov_deg", "fx = fy", "vfov_deg", "pitch_deg", "z_m");
    for (const utils::Angle hfov : hfov_list) {
        const HfovDerivedMetrics d = derive_metrics_for_hfov(m, hfov);
        std::println(
            "  {:>8.1f}  {:>9.1f}  {:>8.1f}  {:>9.2f}  {:>7.2f}",
            utils::degValue(d.hfov),
            d.fx_px,
            utils::degValue(d.vfov),
            utils::degValue(d.pitch),
            utils::siValue(d.z_m)
        );
    }

    return 0;
}
