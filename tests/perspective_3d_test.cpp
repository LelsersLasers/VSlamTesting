#include <cmath>
#include <cstdlib>
#include <optional>
#include <print>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <imgui.h>

#include "geometry/frames.hpp"
#include <array>

#include "camera/camera_calibration.hpp"
#include "camera/ground_projector.hpp"
#include "ui/ground_bev_projector.hpp"
#include "ui/latency_panel.hpp"
#include "ui/map_canvas.hpp"
#include "ui/perspective_viewport.hpp"
#include "utils/cone_types.hpp"
#include "utils/quantities.hpp"

namespace {

bool approx_eq(double a, double b, double tol = 1.0e-3) noexcept {
    return std::abs(a - b) <= tol;
}

camera::CameraCalibration make_test_calibration() {
    camera::CameraCalibration cal;
    cal.fx_px = 665.0;
    cal.fy_px = 665.0;
    cal.cx_px = 960.0;
    cal.cy_px = 540.0;
    cal.hfov = utils::degAngle(110.6);
    cal.position = utils::pos3d(0.35, -0.18, 1.09);
    cal.roll = utils::degAngle(-1.8);
    cal.pitch = utils::degAngle(7.2);
    cal.yaw = utils::degAngle(-2.8);
    cal.metric_scale_verified = true;
    return cal;
}

bool test_calibrated_round_trip_with_local_cone_mapper() {
    const camera::CameraCalibration cal = make_test_calibration();
    const camera::GroundProjector mapper(cal);

    // Detect a small blue cone at a known base pixel in a 1920x1080 image.
    const camera::PixelPoint detected_base_uv{.x = 1140.0f, .y = 675.0f};
    camera::ConeDetection2d det;
    det.id = utils::DetectionId{1};
    det.bbox = camera::ImageRect{.x = 1110, .y = 595, .width = 60, .height = 80};
    det.base_uv = detected_base_uv;
    det.color = utils::ConeColor::Blue;
    det.confidence = 0.92f;

    const std::vector<camera::LocalConeObservation> obs =
        mapper.project(std::array{det});
    if (obs.size() != 1) {
        std::println(stderr, "Expected 1 projected local observation, got {}", obs.size());
        return false;
    }

    // Map the 1920x1080 image into an aspect-fitted ImGui screen rect with non-zero offset and 0.5x scale.
    const ImVec2 img_min(120.0f, 80.0f);
    const ImVec2 img_max(120.0f + 960.0f, 80.0f + 540.0f);
    const ui::PerspectiveViewport vp = ui::PerspectiveViewport::from_calibrated_camera(
        img_min,
        img_max,
        1920,
        1080,
        geometry::Pose2d::identity(),
        cal
    );

    // The front base edge of the cone (shifted -r_cone along the horizontal camera-to-cone ray)
    // should reproject directly onto the scaled detected_base_uv in screen space.
    const Eigen::Vector2d ground_m = utils::siValue(obs[0].position);
    const Eigen::Vector3d mount_m = utils::siValue(cal.position);
    const Eigen::Vector2d delta_xy = ground_m - mount_m.head<2>();
    const utils::ConeGeometryConfig cone_geom{};
    const double radius_m = utils::siValue(cone_geom.base_radius_for(det.color));
    const Eigen::Vector2d front_xy = ground_m - (radius_m / delta_xy.norm()) * delta_xy;

    const auto screen_pt = vp.project_vehicle_point(utils::pos3d(front_xy.x(), front_xy.y(), 0.0));
    if (!screen_pt.has_value()) {
        std::println(stderr, "Expected front base point to project in front of camera");
        return false;
    }

    const double expected_u = 120.0 + 0.5 * static_cast<double>(detected_base_uv.x);
    const double expected_v = 80.0 + 0.5 * static_cast<double>(detected_base_uv.y);
    if (!approx_eq(screen_pt->x, expected_u, 0.05) ||
        !approx_eq(screen_pt->y, expected_v, 0.05)) {
        std::println(
            stderr,
            "Round-trip mismatch: got ({:.3f}, {:.3f}), expected ({:.3f}, {:.3f})",
            screen_pt->x,
            screen_pt->y,
            expected_u,
            expected_v
        );
        return false;
    }

    // Cone apex at physical height must project strictly above the cone base (smaller screen Y).
    const auto base_center_px = vp.project_vehicle_point(
        utils::pos3d(ground_m.x(), ground_m.y(), 0.0)
    );
    const auto apex_px = vp.project_vehicle_point(
        utils::pos3d(
            ground_m.x(),
            ground_m.y(),
            utils::siValue(cone_geom.height_for(det.color))
        )
    );
    if (!base_center_px.has_value() || !apex_px.has_value() ||
        !(apex_px->y < base_center_px->y)) {
        std::println(stderr, "Expected cone apex to project above base center");
        return false;
    }

    return true;
}

bool test_world_to_screen_consistency_under_pose() {
    const camera::CameraCalibration cal = make_test_calibration();
    const geometry::Pose2d world_from_vehicle{
        .translation = utils::pos2d(14.5, -6.25),
        .yaw = utils::degAngle(37.0)
    };

    const ImVec2 img_min(10.0f, 20.0f);
    const ImVec2 img_max(650.0f, 380.0f);
    const ui::PerspectiveViewport vp = ui::PerspectiveViewport::from_calibrated_camera(
        img_min,
        img_max,
        1920,
        1080,
        world_from_vehicle,
        cal
    );

    // A point expressed in vehicle coordinates and its transformed world counterpart must project identically.
    const utils::Position2d local_pt = utils::pos2d(9.5, -1.8);
    const utils::Position2d world_pt = world_from_vehicle.transform_point(local_pt);
    const utils::Length z_h = utils::length(0.325);

    const auto from_veh = vp.project_vehicle_point(utils::pos3d(
        utils::siValue(utils::x(local_pt)),
        utils::siValue(utils::y(local_pt)),
        utils::siValue(z_h)
    ));
    const auto from_world = vp.project_world_point(world_pt, z_h);

    if (!from_veh.has_value() || !from_world.has_value()) {
        std::println(stderr, "Expected both vehicle and world projections to succeed");
        return false;
    }
    if (!approx_eq(from_veh->x, from_world->x, 1.0e-3) ||
        !approx_eq(from_veh->y, from_world->y, 1.0e-3)) {
        std::println(
            stderr,
            "World vs vehicle projection mismatch: ({:.4f}, {:.4f}) vs ({:.4f}, {:.4f})",
            from_veh->x,
            from_veh->y,
            from_world->x,
            from_world->y
        );
        return false;
    }

    return true;
}

bool test_near_and_far_segment_clipping() {
    const camera::CameraCalibration cal = make_test_calibration();
    const ui::PerspectiveViewport vp = ui::PerspectiveViewport::from_calibrated_camera(
        ImVec2(0.0f, 0.0f),
        ImVec2(1920.0f, 1080.0f),
        1920,
        1080,
        geometry::Pose2d::identity(),
        cal,
        utils::length(0.25),
        utils::length(40.0)
    );

    // Segment completely behind camera must be rejected.
    if (vp.clip_and_project_camera_segment(
            utils::pos3d(-1.0, 0.0, -3.0),
            utils::pos3d(1.0, 0.0, -0.5)
        ).has_value()) {
        std::println(stderr, "Expected segment behind near plane to be rejected");
        return false;
    }

    // Segment completely beyond far plane must be rejected.
    if (vp.clip_and_project_camera_segment(
            utils::pos3d(0.0, 0.0, 45.0),
            utils::pos3d(2.0, 0.0, 55.0)
        ).has_value()) {
        std::println(stderr, "Expected segment beyond far plane to be rejected");
        return false;
    }

    // Segment crossing the near plane from Z_c = -1.0 to Z_c = +3.0 at constant X_c = +0.5, Y_c = +0.5
    // must clip cleanly to Z_c = 0.25 with both endpoints projecting to the right/bottom of principal point.
    const auto clipped = vp.clip_and_project_camera_segment(
        utils::pos3d(0.5, 0.5, -1.0),
        utils::pos3d(0.5, 0.5, 3.0)
    );
    if (!clipped.has_value()) {
        std::println(stderr, "Expected near-crossing segment to clip and project");
        return false;
    }
    if (!(clipped->first.x > static_cast<float>(cal.cx_px)) ||
        !(clipped->first.y > static_cast<float>(cal.cy_px)) ||
        !(clipped->second.x > static_cast<float>(cal.cx_px)) ||
        !(clipped->second.y > static_cast<float>(cal.cy_px))) {
        std::println(stderr, "Clipped endpoint sign-flipped across principal point");
        return false;
    }

    return true;
}

bool test_ground_bev_projector_alignment_and_masking() {
    const camera::CameraCalibration cal = make_test_calibration();
    const camera::GroundProjector ground_proj(cal);
    const ui::LocalMapUiConfig lm_cfg{
        .min_x = utils::length(-2.0),
        .max_x = utils::length(30.0),
        .half_y = utils::length(16.0),
        .grid_step = utils::length(5.0)
    };

    // Build a 1920x1080 binary ROI mask: skybox (v < 445) and near-ego strip (v >= 800) masked out.
    cv::Mat roi_mask(1080, 1920, CV_8UC1, cv::Scalar(255));
    roi_mask.rowRange(0, 445).setTo(cv::Scalar(0));
    roi_mask.rowRange(800, 1080).setTo(cv::Scalar(0));

    ui::GroundBevProjector bev_proj(cal, lm_cfg, roi_mask, 256);
    if (bev_proj.output_size() != cv::Size(256, 256)) {
        std::println(
            stderr,
            "Unexpected BEV output size: {}x{}",
            bev_proj.output_size().width,
            bev_proj.output_size().height
        );
        return false;
    }

    // Verify 1:1 consistency between GroundBevProjector and GroundProjector for zero-radius ground points.
    const utils::Position2d test_ground = utils::pos2d(10.0, 1.5);
    const auto bev_px = bev_proj.ground_to_camera_pixel(test_ground);
    const auto gp_px = ground_proj.project_ground_to_pixel(test_ground, utils::length(0.0));
    if (!bev_px.has_value() || !gp_px.has_value()) {
        std::println(stderr, "Expected ground point (10, 1.5) to project into camera");
        return false;
    }
    if (!approx_eq(bev_px->x, gp_px->x, 1.0e-3) || !approx_eq(bev_px->y, gp_px->y, 1.0e-3)) {
        std::println(
            stderr,
            "BEV projection mismatch vs GroundProjector: ({:.3f}, {:.3f}) vs ({:.3f}, {:.3f})",
            bev_px->x,
            bev_px->y,
            gp_px->x,
            gp_px->y
        );
        return false;
    }

    const cv::Vec3b src_color(40, 120, 210);
    cv::Mat frame_bgr(1080, 1920, CV_8UC3, cv::Scalar(src_color[0], src_color[1], src_color[2]));
    const cv::Mat& bev_bgra = bev_proj.project_to_bgra(frame_bgr);
    if (bev_bgra.empty() || bev_bgra.type() != CV_8UC4 || bev_bgra.size() != cv::Size(256, 256)) {
        std::println(stderr, "Unexpected BEV BGRA output matrix format or size");
        return false;
    }

    // Check a mid-range unmasked ground pixel (~10m forward, Y=0) has full alpha and preserves BGR color.
    const int32_t bx_mid = 128;
    const int32_t by_10m = static_cast<int32_t>(std::lround(((30.0 - 10.0) / 32.0) * 256.0));
    const cv::Vec4b mid_px = bev_bgra.at<cv::Vec4b>(by_10m, bx_mid);
    if (mid_px[3] != 255 ||
        mid_px[0] != src_color[0] ||
        mid_px[1] != src_color[1] ||
        mid_px[2] != src_color[2]) {
        std::println(
            stderr,
            "Expected unmasked 10m ground pixel to have BGRA=({}, {}, {}, 255), got ({}, {}, {}, {})",
            src_color[0], src_color[1], src_color[2],
            mid_px[0], mid_px[1], mid_px[2], mid_px[3]
        );
        return false;
    }

    // Check a pixel behind the camera (X_v = -1.5m) is transparent (alpha == 0).
    const int32_t by_behind = 252;
    if (bev_bgra.at<cv::Vec4b>(by_behind, bx_mid)[3] != 0) {
        std::println(stderr, "Expected ground pixel behind camera to have alpha == 0");
        return false;
    }

    // Check that a very close pixel projecting into the masked ego strip (v >= 800) is transparent.
    const int32_t by_ego = static_cast<int32_t>(std::lround(((30.0 - 2.0) / 32.0) * 256.0));
    const auto ego_px = bev_proj.ground_to_camera_pixel(bev_proj.pixel_to_ground(bx_mid, by_ego));
    if (!ego_px.has_value() || ego_px->y < 800.0f) {
        std::println(stderr, "Expected 2m ground pixel to project inside masked ego strip (v >= 800)");
        return false;
    }
    if (bev_bgra.at<cv::Vec4b>(by_ego, bx_mid)[3] != 0) {
        std::println(stderr, "Expected ground pixel in masked ego region to have alpha == 0");
        return false;
    }

    return true;
}

bool test_map_viewport_orientations_and_inverse() {
    const utils::Position2d pt = utils::pos2d(14.5, -7.25);

    const ui::MapViewport portrait_vp{
        .origin_px = ImVec2(320.0f, 410.0f),
        .px_per_m = 8.5f,
        .x_right_y_up = false
    };
    const ImVec2 portrait_px = portrait_vp.to_screen(pt);
    const utils::Position2d portrait_rt = portrait_vp.to_world(portrait_px);
    if (!approx_eq(utils::siValue(utils::x(portrait_rt)), 14.5, 1.0e-4) ||
        !approx_eq(utils::siValue(utils::y(portrait_rt)), -7.25, 1.0e-4)) {
        std::println(stderr, "Portrait MapViewport round-trip failed");
        return false;
    }

    const ui::MapViewport landscape_vp{
        .origin_px = ImVec2(320.0f, 240.0f),
        .px_per_m = 6.25f,
        .x_right_y_up = true
    };
    const ImVec2 landscape_px = landscape_vp.to_screen(pt);
    // +X right -> u > origin_x; -Y down -> v > origin_y
    if (!(landscape_px.x > landscape_vp.origin_px.x) ||
        !(landscape_px.y > landscape_vp.origin_px.y)) {
        std::println(stderr, "Landscape MapViewport axis direction mismatch");
        return false;
    }
    const utils::Position2d landscape_rt = landscape_vp.to_world(landscape_px);
    if (!approx_eq(utils::siValue(utils::x(landscape_rt)), 14.5, 1.0e-4) ||
        !approx_eq(utils::siValue(utils::y(landscape_rt)), -7.25, 1.0e-4)) {
        std::println(stderr, "Landscape MapViewport round-trip failed");
        return false;
    }

    return true;
}

bool test_display_latency_tracker() {
    ui::DisplayLatencyTracker tracker(3);
    if (tracker.total_frames() != 0 || !tracker.stats().empty()) {
        std::println(stderr, "Expected DisplayLatencyTracker to initialize empty");
        return false;
    }

    tracker.record(50.0, 33.3); // overrun
    tracker.record(10.0, 33.3);
    tracker.record(20.0, 33.3);
    tracker.record(30.0, 33.3); // evicts 50.0 overrun from 3-frame window

    const utils::LatencyStats s = tracker.stats();
    if (tracker.total_frames() != 4 ||
        tracker.window_frames() != 3 ||
        tracker.window_overrun_count() != 0 ||
        tracker.total_overrun_count() != 1 ||
        !approx_eq(s.window_mean_ms, 20.0, 1.0e-9) ||
        !approx_eq(s.p50_ms, 20.0, 1.0e-9) ||
        !approx_eq(s.run_max_ms, 50.0, 1.0e-9)) {
        std::println(stderr, "DisplayLatencyTracker rolling stats/overrun eviction mismatch");
        return false;
    }

    tracker.reset();
    if (tracker.total_frames() != 0 ||
        tracker.window_overrun_count() != 0 ||
        tracker.total_overrun_count() != 0) {
        std::println(stderr, "DisplayLatencyTracker reset failed");
        return false;
    }
    return true;
}

} // namespace

int main() {
    if (!test_calibrated_round_trip_with_local_cone_mapper()) {
        return EXIT_FAILURE;
    }
    if (!test_world_to_screen_consistency_under_pose()) {
        return EXIT_FAILURE;
    }
    if (!test_near_and_far_segment_clipping()) {
        return EXIT_FAILURE;
    }
    if (!test_ground_bev_projector_alignment_and_masking()) {
        return EXIT_FAILURE;
    }
    if (!test_map_viewport_orientations_and_inverse()) {
        return EXIT_FAILURE;
    }
    if (!test_display_latency_tracker()) {
        return EXIT_FAILURE;
    }

    std::println("perspective_3d_test: all checks passed");
    return EXIT_SUCCESS;
}
