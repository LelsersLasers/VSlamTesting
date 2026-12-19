#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <numbers>
#include <print>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <opencv2/videoio.hpp>
#include <yaml-cpp/yaml.h>

#include "estimator/slam_backend.hpp"
#include "geometry/frames.hpp"
#include "loop_closure/loop_closer.hpp"
#include "mapping/global_cone_map.hpp"
#include "camera/camera_calibration.hpp"
#include "camera/ground_projector.hpp"
#include "config/camera_config_io.hpp"
#include "perception/detection_projector.hpp"
#include "odometry/monocular_odometry.hpp"
#include "perception/cone_detector.hpp"
#include "perception/roi_mask.hpp"
#include "perception/yolo_cone_detector.hpp"
#include "pipeline/planning_adapter.hpp"
#include "planning/cubic_spline.hpp"
#include "planning/delaunay.hpp"
#include "planning/track_reconstructor.hpp"
#include "tracking/cone_tracker.hpp"
#include "ui/slam_snapshot.hpp"
#include "utils/ids.hpp"
#include "utils/quantities.hpp"

namespace {

int32_t g_failures = 0;

void check(bool condition, const char* expr, int32_t line) {
    if (!condition) {
        std::println(stderr, "[FAIL] Line {}: {}", line, expr);
        ++g_failures;
    }
}

#define EXPECT_TRUE(cond) check((cond), #cond, __LINE__)

[[nodiscard]] planning::TrackReconstructionResult reconstruct_from_upstream(
    const planning::TrackReconstructor& reconstructor,
    std::span<const mapping::GlobalLandmark> landmarks,
    std::span<const odometry::TrajectoryNode> trajectory = {},
    const loop_closure::LoopClosureResult& loop_closure = {},
    std::span<const tracking::ConeTrack> local_tracks = {},
    const std::optional<geometry::Pose2d>& current_pose = std::nullopt
) {
    const planning::TrackReconstructionInput input = pipeline::build_planning_input(
        landmarks,
        trajectory,
        loop_closure,
        local_tracks,
        current_pose,
        reconstructor.config()
    );
    return reconstructor.reconstruct(input);
}
#define EXPECT_NEAR(a, b, tol) check(std::abs((a) - (b)) <= (tol), #a " ~= " #b, __LINE__)

mapping::GlobalLandmark make_landmark(
    uint64_t id,
    double x_m,
    double y_m,
    perception::ConeColor color,
    perception::ColorEvidence evidence = {0.0, 0.0, 0.0, 0.0}
) {
    if (evidence[0] == 0.0 && evidence[1] == 0.0 &&
        evidence[2] == 0.0 && evidence[3] == 0.0) {
        switch (color) {
            case perception::ConeColor::Blue:
                evidence = {3.0, 0.0, 0.0, 0.0};
                break;
            case perception::ConeColor::Yellow:
                evidence = {0.0, 3.0, 0.0, 0.0};
                break;
            case perception::ConeColor::Orange:
                evidence = {0.0, 0.0, 3.0, 0.0};
                break;
            case perception::ConeColor::BigOrange:
                evidence = {0.0, 0.0, 0.0, 3.0};
                break;
            case perception::ConeColor::Unknown:
                break;
        }
    }

    mapping::GlobalLandmark lm;
    lm.id = utils::LandmarkId{id};
    lm.status = mapping::LandmarkStatus::Confirmed;
    lm.position = utils::pos2d(x_m, y_m);
    lm.marginal_covariance = utils::cov2d(0.02 * Eigen::Matrix2d::Identity());
    lm.latest_observation_covariance = utils::cov2d(0.02 * Eigen::Matrix2d::Identity());
    lm.color = color;
    lm.color_evidence = evidence;
    lm.created_frame = 1;
    lm.last_observed_frame = 5;
    lm.observation_count = 4;
    return lm;
}

// 1. Verifies left/right boundary cone separation using positions and color probabilities,
// including BigOrange/Unknown gate cones separated by position and misclassified cone color recovery.
void test_boundary_cone_separation_from_positions_and_color_probabilities() {
    // Build a 6-pair straight corridor along +X (Left rail at y = +1.75m, Right rail at y = -1.75m):
    // - Pair 0 (x = 3.0m): BigOrange start gate cones on both left and right
    // - Pair 2 (x = 9.0m): Left cone misclassified as Yellow, Right cone Unknown
    std::vector<mapping::GlobalLandmark> landmarks = {
        make_landmark(1,  3.0,  1.75, perception::ConeColor::BigOrange),
        make_landmark(2,  3.0, -1.75, perception::ConeColor::BigOrange),
        make_landmark(3,  6.0,  1.75, perception::ConeColor::Blue),
        make_landmark(4,  6.0, -1.75, perception::ConeColor::Yellow),
        make_landmark(5,  9.0,  1.75, perception::ConeColor::Yellow, {0.1, 1.5, 0.0, 0.0}),
        make_landmark(6,  9.0, -1.75, perception::ConeColor::Unknown),
        make_landmark(7, 12.0,  1.75, perception::ConeColor::Blue),
        make_landmark(8, 12.0, -1.75, perception::ConeColor::Yellow),
        make_landmark(9, 15.0,  1.75, perception::ConeColor::Blue),
        make_landmark(10,15.0, -1.75, perception::ConeColor::Yellow)
    };

    const std::vector<planning::BoundaryCone> separated =
        planning::separate_boundary_cones(pipeline::adapt_landmarks_to_planning_cones(landmarks));
    EXPECT_TRUE(separated.size() == landmarks.size());

    for (const planning::BoundaryCone& bc : separated) {
        const double y_m = utils::siValue(utils::y(bc.position));
        if (y_m > 0.0) {
            EXPECT_TRUE(bc.assigned_side == planning::BoundarySide::Left);
            EXPECT_TRUE(bc.left_probability > 0.55);
        } else {
            EXPECT_TRUE(bc.assigned_side == planning::BoundarySide::Right);
            EXPECT_TRUE(bc.right_probability > 0.55);
        }
        EXPECT_NEAR(bc.left_probability + bc.right_probability, 1.0, 1.0e-9);
    }

    // Landmark #5 (Yellow raw color on Left rail at y = +1.75m) must be flagged as color_reclassified.
    EXPECT_TRUE(separated[4].assigned_side == planning::BoundarySide::Left);
    EXPECT_TRUE(separated[4].color_reclassified);
}

// 2. Verifies Bowyer-Watson 2D Delaunay triangulation empty-circumcircle invariant and edge extraction.
void test_delaunay_triangulation_empty_circumcircle_and_edge_extraction() {
    std::vector<utils::Position2d> pts;
    for (int32_t i = 0; i < 10; ++i) {
        const double s = static_cast<double>(i) * 3.0;
        const double y_curve = 0.04 * s * s;
        pts.push_back(utils::pos2d(s, y_curve + 1.8));
        pts.push_back(utils::pos2d(s + 0.4, y_curve - 1.8));
    }

    const planning::DelaunayMesh mesh = planning::compute_delaunay_triangulation(pts);
    EXPECT_TRUE(mesh.triangles.size() >= 16);
    EXPECT_TRUE(mesh.edges.size() >= 25);

    // Every triangle must be oriented CCW and satisfy the Delaunay empty-circumcircle property.
    for (const planning::DelaunayTriangle& tri : mesh.triangles) {
        const Eigen::Vector2d a = utils::siValue(pts[tri.vertices[0]]);
        const Eigen::Vector2d b = utils::siValue(pts[tri.vertices[1]]);
        const Eigen::Vector2d c = utils::siValue(pts[tri.vertices[2]]);
        const double area2 = (b.x() - a.x()) * (c.y() - a.y()) -
                             (b.y() - a.y()) * (c.x() - a.x());
        EXPECT_TRUE(area2 > 0.0);

        for (size_t k = 0; k < pts.size(); ++k) {
            if (tri.contains_vertex(k)) {
                continue;
            }
            EXPECT_TRUE(!planning::point_strictly_inside_circumcircle(pts[k], tri, 1.0e-7));
        }
    }

    // Verify 2-point and collinear fallback edge handling.
    const std::vector<utils::Position2d> collinear_pts = {
        utils::pos2d(0.0, 0.0),
        utils::pos2d(3.0, 0.0),
        utils::pos2d(6.0, 0.0)
    };
    const planning::DelaunayMesh collinear_mesh =
        planning::compute_delaunay_triangulation(collinear_pts);
    EXPECT_TRUE(collinear_mesh.triangles.empty());
    EXPECT_TRUE(collinear_mesh.edges.size() == 2);
}

// 3. Verifies nonperiodic and periodic $C^2$ cubic spline fitting, arc length, heading, and curvature.
void test_nonperiodic_and_periodic_cubic_splines_arc_length_heading_curvature() {
    // Case A: Nonperiodic spline along a quarter-circle of radius R = 12m.
    {
        constexpr double radius_m = 12.0;
        constexpr size_t num_knots = 13;
        std::vector<utils::Position2d> arc_knots;
        for (size_t i = 0; i < num_knots; ++i) {
            const double theta = (0.5 * std::numbers::pi * static_cast<double>(i)) /
                                 static_cast<double>(num_knots - 1);
            arc_knots.push_back(utils::pos2d(
                radius_m * std::sin(theta),
                radius_m * (1.0 - std::cos(theta))
            ));
        }

        const planning::CubicSpline2d spline =
            planning::fit_nonperiodic_cubic_spline(arc_knots);
        EXPECT_TRUE(spline.valid());
        EXPECT_TRUE(!spline.periodic);

        const double expected_arc_m = 0.5 * std::numbers::pi * radius_m;
        EXPECT_NEAR(utils::siValue(spline.total_arc_length), expected_arc_m, 0.02);

        // Check midpoint (s = L / 2 -> theta = pi / 4, heading = pi / 4, curvature = +1 / R).
        const planning::SplineSamplePoint mid =
            spline.evaluate_at_arc_length(0.5 * spline.total_arc_length);
        EXPECT_NEAR(utils::siValue(mid.heading), 0.25 * std::numbers::pi, 0.01);
        EXPECT_NEAR(utils::siValue(mid.curvature), 1.0 / radius_m, 0.005);
    }

    // Case B: Periodic cubic spline around a full circle of radius R = 10m.
    {
        constexpr double radius_m = 10.0;
        constexpr size_t num_knots = 16;
        std::vector<utils::Position2d> circle_knots;
        for (size_t i = 0; i < num_knots; ++i) {
            const double theta = (2.0 * std::numbers::pi * static_cast<double>(i)) /
                                 static_cast<double>(num_knots);
            circle_knots.push_back(utils::pos2d(
                radius_m * std::sin(theta),
                radius_m * (1.0 - std::cos(theta))
            ));
        }

        const planning::CubicSpline2d spline =
            planning::fit_periodic_cubic_spline(circle_knots);
        EXPECT_TRUE(spline.valid());
        EXPECT_TRUE(spline.periodic);

        const double expected_circumference_m = 2.0 * std::numbers::pi * radius_m;
        EXPECT_NEAR(utils::siValue(spline.total_arc_length), expected_circumference_m, 0.05);

        // Verify exact $C^0, C^1, C^2$ continuity at the closure seam $s = 0 \equiv L$.
        const planning::SplineSamplePoint s0 = spline.samples.front();
        const planning::SplineSamplePoint sL = spline.samples.back();
        EXPECT_TRUE(utils::siValue(utils::distance(s0.position, sL.position)) < 1.0e-6);
        EXPECT_NEAR(
            utils::siValue(geometry::wrap_angle(s0.heading - sL.heading)),
            0.0,
            1.0e-6
        );
        EXPECT_NEAR(utils::siValue(s0.curvature), utils::siValue(sL.curvature), 1.0e-6);
        EXPECT_NEAR(utils::siValue(s0.curvature), 1.0 / radius_m, 0.005);

        // Verify periodic wrap-around evaluation at $s + L$.
        const planning::SplineSamplePoint q1 =
            spline.evaluate_at_arc_length(utils::length(7.3));
        const planning::SplineSamplePoint q2 =
            spline.evaluate_at_arc_length(utils::length(7.3) + spline.total_arc_length);
        EXPECT_TRUE(utils::siValue(utils::distance(q1.position, q2.position)) < 1.0e-6);
        EXPECT_NEAR(utils::siValue(q1.curvature), utils::siValue(q2.curvature), 1.0e-6);
    }
}

// 4. Verifies partial track reconstruction with missing cones on one boundary and misclassified cone colors.
void test_partial_track_missing_cones_and_misclassified_colors() {
    // 10 stations along a gentle S-bend; drop 2 right-boundary cones at stations 4 and 5,
    // and misclassify 1 left cone (station 3) as Yellow and 1 right cone (station 7) as Blue.
    std::vector<mapping::GlobalLandmark> landmarks;
    uint64_t next_id = 1;
    constexpr double half_width_m = 1.75;

    for (int32_t k = 0; k < 10; ++k) {
        const double x_c = 3.0 + 3.0 * static_cast<double>(k);
        const double y_c = 2.0 * std::sin(0.12 * x_c);
        const double dy_dx = 2.0 * 0.12 * std::cos(0.12 * x_c);
        const Eigen::Vector2d tangent = Eigen::Vector2d(1.0, dy_dx).normalized();
        const Eigen::Vector2d left_normal(-tangent.y(), tangent.x());
        const Eigen::Vector2d center(x_c, y_c);

        const Eigen::Vector2d p_left = center + half_width_m * left_normal;
        const Eigen::Vector2d p_right = center - half_width_m * left_normal;

        const perception::ConeColor left_col =
            (k == 3) ? perception::ConeColor::Yellow : perception::ConeColor::Blue;
        landmarks.push_back(make_landmark(next_id++, p_left.x(), p_left.y(), left_col));

        // Drop right boundary cones at stations 4 and 5 to simulate missing detections.
        if (k != 4 && k != 5) {
            const perception::ConeColor right_col =
                (k == 7) ? perception::ConeColor::Blue : perception::ConeColor::Yellow;
            landmarks.push_back(make_landmark(next_id++, p_right.x(), p_right.y(), right_col));
        }
    }

    planning::TrackReconstructor reconstructor;
    const planning::TrackReconstructionResult res = reconstruct_from_upstream(reconstructor, landmarks);

    EXPECT_TRUE(res.status == planning::TrackReconstructionStatus::PartialTrack);
    EXPECT_TRUE(!res.is_closed_loop);
    EXPECT_TRUE(res.has_valid_spline());
    EXPECT_TRUE(!res.spline.periodic);
    EXPECT_TRUE(!res.candidates.empty());
    if (!res.candidates.empty()) {
        const planning::CenterlineScoreBreakdown& sc = res.candidates.front().score;
        EXPECT_TRUE(sc.geometry_score > 0.65);
        EXPECT_TRUE(sc.continuity_score > 0.70);
        EXPECT_TRUE(sc.track_width_score > 0.70);
        EXPECT_TRUE(sc.color_score > 0.65);
        EXPECT_TRUE(sc.total_score > 0.60);
    }

    EXPECT_TRUE(res.left_boundary.size() >= 8);
    EXPECT_TRUE(res.right_boundary.size() >= 6);
    EXPECT_TRUE(res.diagnostics.reclassified_cones_count >= 2);
    EXPECT_TRUE(res.diagnostics.bridged_missing_cone_gaps >= 1);
    EXPECT_TRUE(res.spline.total_arc_length > utils::length(22.0));

    // Verify that every spline sample lies near the analytical S-bend centerline $y = 2 \sin(0.12 x)$.
    for (const planning::SplineSamplePoint& sp : res.spline.samples) {
        const double x = utils::siValue(utils::x(sp.position));
        const double y = utils::siValue(utils::y(sp.position));
        const double expected_y = 2.0 * std::sin(0.12 * x);
        EXPECT_TRUE(std::abs(y - expected_y) < 0.55);
    }
}

// 5. Verifies closed-loop track reconstruction and periodic cubic spline fitting on a complete oval circuit.
void test_closed_loop_track_reconstruction_and_periodic_spline() {
    constexpr size_t num_gates = 24;
    constexpr double rx_m = 16.0;
    constexpr double ry_m = 11.0;
    constexpr double half_width_m = 1.75;

    std::vector<mapping::GlobalLandmark> landmarks;
    uint64_t next_id = 1;
    for (size_t k = 0; k < num_gates; ++k) {
        const double theta = (2.0 * std::numbers::pi * static_cast<double>(k)) /
                             static_cast<double>(num_gates);
        const Eigen::Vector2d center(
            rx_m * std::sin(theta),
            ry_m * (1.0 - std::cos(theta))
        );
        const Eigen::Vector2d tangent = Eigen::Vector2d(
            rx_m * std::cos(theta),
            ry_m * std::sin(theta)
        ).normalized();
        const Eigen::Vector2d left_normal(-tangent.y(), tangent.x());

        const Eigen::Vector2d p_left = center + half_width_m * left_normal;
        const Eigen::Vector2d p_right = center - half_width_m * left_normal;

        const perception::ConeColor left_col = (k == 0)
            ? perception::ConeColor::BigOrange
            : perception::ConeColor::Blue;
        const perception::ConeColor right_col = (k == 0)
            ? perception::ConeColor::BigOrange
            : perception::ConeColor::Yellow;

        landmarks.push_back(make_landmark(next_id++, p_left.x(), p_left.y(), left_col));
        landmarks.push_back(make_landmark(next_id++, p_right.x(), p_right.y(), right_col));
    }

    planning::TrackReconstructor reconstructor;
    const planning::TrackReconstructionResult res = reconstruct_from_upstream(reconstructor, landmarks);

    EXPECT_TRUE(res.status == planning::TrackReconstructionStatus::ClosedLoopTrack);
    EXPECT_TRUE(res.is_closed_loop);
    EXPECT_TRUE(res.has_valid_spline());
    EXPECT_TRUE(res.spline.periodic);
    EXPECT_TRUE(res.left_boundary.size() == num_gates);
    EXPECT_TRUE(res.right_boundary.size() == num_gates);
    EXPECT_TRUE(res.spline.total_arc_length > utils::length(75.0));
    EXPECT_TRUE(res.spline.total_arc_length < utils::length(95.0));
    EXPECT_TRUE(res.spline.max_abs_curvature < utils::curvature(0.25));

    // Seam continuity check at $s = 0$ and $s = L$.
    const planning::SplineSamplePoint s0 = res.spline.samples.front();
    const planning::SplineSamplePoint sL = res.spline.samples.back();
    EXPECT_TRUE(utils::siValue(utils::distance(s0.position, sL.position)) < 1.0e-5);
    EXPECT_NEAR(
        utils::siValue(geometry::wrap_angle(s0.heading - sL.heading)),
        0.0,
        1.0e-5
    );
    EXPECT_NEAR(utils::siValue(s0.curvature), utils::siValue(sL.curvature), 1.0e-5);
}

// 6. End-to-end real video full-lap track reconstruction and periodic spline verification on bcn_trackdrive.
void test_real_video_full_lap_track_reconstruction() {
    const std::string video_path =
        std::filesystem::exists("input/bcn_trackdrive/video.mp4")
            ? "input/bcn_trackdrive/video.mp4"
            : "../input/bcn_trackdrive/video.mp4";
    const std::string config_path =
        std::filesystem::exists("input/bcn_trackdrive/camera_config.yaml")
            ? "input/bcn_trackdrive/camera_config.yaml"
            : "../input/bcn_trackdrive/camera_config.yaml";
    const std::string model_path =
        std::filesystem::exists("models/yolov9t_fsoco.onnx")
            ? "models/yolov9t_fsoco.onnx"
            : "../models/yolov9t_fsoco.onnx";

    if (!std::filesystem::exists(video_path) ||
        !std::filesystem::exists(config_path) ||
        !std::filesystem::exists(model_path)) {
        std::println("Skipping real video track reconstruction test (assets not found).");
        return;
    }

    const YAML::Node config_root = YAML::LoadFile(config_path);
    const perception::RoiMask roi_mask(config::load_roi_config(config_root));
    const camera::CameraCalibration cal = config::load_camera_calibration(config_root);
    const camera::GroundProjector local_mapper(cal);
    perception::YoloConeDetector detector(
        perception::YoloConeDetectorConfig{.model_path = model_path}
    );

    tracking::ConeTracker tracker(cal);
    odometry::MonocularOdometry odom(cal);
    mapping::GlobalConeMap global_map(cal, {}, roi_mask);
    loop_closure::LoopCloser loop_closer;
    estimator::SlamBackend backend;
    planning::TrackReconstructor reconstructor;

    cv::VideoCapture cap(video_path);
    EXPECT_TRUE(cap.isOpened());
    const double fps = std::max(1.0, cap.get(cv::CAP_PROP_FPS));
    const utils::Duration dt = utils::duration(1.0 / fps);

    constexpr int32_t max_frames = 700;
    cv::Mat frame;
    planning::TrackReconstructionResult mid_lap_recon{};
    planning::TrackReconstructionResult post_lap_recon{};
    double max_recon_ms = 0.0;

    for (int32_t f = 0; f < max_frames && cap.read(frame); ++f) {
        const cv::Mat masked = roi_mask.apply(frame);
        const auto dets = detector.detect(masked);
        const auto obs = perception::project_detections_to_ground(local_mapper, dets);
        const auto tr =
            tracker.update(obs, utils::FrameIndex{static_cast<uint64_t>(f + 1)}, dt);

        const odometry::OdometryResult raw_ores =
            odom.update(tr.tracks, utils::FrameIndex{static_cast<uint64_t>(f + 1)}, dt);
        const odometry::OdometryResult pred_ores = backend.predict_odometry(raw_ores);
        const loop_closure::MapLoopClosureStepResult map_lc =
            loop_closure::step_map_with_loop_closure(global_map, loop_closer, tr.tracks, pred_ores);
        estimator::SlamBackendResult slam_res = backend.update(
            odom.trajectory(),
            global_map.landmarks(),
            map_lc.loop_closure
        );
        if (slam_res.diagnostics.optimized_this_frame) {
            global_map.sync_optimized_landmarks(
                slam_res.optimized_landmarks,
                slam_res.optimized_trajectory
            );
        }

        const auto& active_traj = !slam_res.optimized_trajectory.empty()
            ? slam_res.optimized_trajectory
            : odom.trajectory();

        if (f == 200) {
            mid_lap_recon = reconstruct_from_upstream(
                reconstructor,
                global_map.landmarks(),
                active_traj,
                map_lc.loop_closure
            );
            max_recon_ms = std::max(max_recon_ms, mid_lap_recon.diagnostics.compute_ms);
        } else if (map_lc.loop_closure.diagnostics.lap_completed &&
                   (slam_res.diagnostics.optimized_this_frame || !post_lap_recon.is_closed_loop)) {
            post_lap_recon = reconstruct_from_upstream(
                reconstructor,
                global_map.landmarks(),
                active_traj,
                map_lc.loop_closure
            );
            max_recon_ms = std::max(max_recon_ms, post_lap_recon.diagnostics.compute_ms);
        }
    }

    std::println(
        "[Video Track Reconstruction] Mid-lap (f=200): status={}, closed={}, L={:.1f}m, left/right={}/{} | Post-lap: status={}, closed={}, periodic={}, L={:.1f}m, left/right={}/{}, w_nom={:.2f}m, |k|_max={:.3f}/m, compute={:.2f}ms",
        planning::track_reconstruction_status_to_label(mid_lap_recon.status),
        mid_lap_recon.is_closed_loop,
        utils::siValue(mid_lap_recon.spline.total_arc_length),
        mid_lap_recon.left_boundary.size(),
        mid_lap_recon.right_boundary.size(),
        planning::track_reconstruction_status_to_label(post_lap_recon.status),
        post_lap_recon.is_closed_loop,
        post_lap_recon.spline.periodic,
        utils::siValue(post_lap_recon.spline.total_arc_length),
        post_lap_recon.left_boundary.size(),
        post_lap_recon.right_boundary.size(),
        utils::siValue(post_lap_recon.diagnostics.estimated_nominal_width),
        utils::siValue(post_lap_recon.spline.max_abs_curvature),
        max_recon_ms
    );

    // Verify partial track before lap completion uses a nonperiodic spline.
    EXPECT_TRUE(mid_lap_recon.status == planning::TrackReconstructionStatus::PartialTrack);
    EXPECT_TRUE(!mid_lap_recon.is_closed_loop);
    EXPECT_TRUE(mid_lap_recon.has_valid_spline());
    EXPECT_TRUE(!mid_lap_recon.spline.periodic);
    EXPECT_TRUE(mid_lap_recon.spline.total_arc_length > utils::length(35.0));
    EXPECT_TRUE(mid_lap_recon.spline.max_abs_curvature < utils::curvature(0.5));

    // Verify completed lap produces a continuous, smooth, closed periodic spline.
    EXPECT_TRUE(post_lap_recon.status == planning::TrackReconstructionStatus::ClosedLoopTrack);
    EXPECT_TRUE(post_lap_recon.is_closed_loop);
    EXPECT_TRUE(post_lap_recon.has_valid_spline());
    EXPECT_TRUE(post_lap_recon.spline.periodic);
    EXPECT_TRUE(post_lap_recon.left_boundary.size() >= 30);
    EXPECT_TRUE(post_lap_recon.right_boundary.size() >= 30);
    EXPECT_TRUE(post_lap_recon.spline.total_arc_length > utils::length(120.0));
    EXPECT_TRUE(post_lap_recon.spline.total_arc_length < utils::length(220.0));
    EXPECT_TRUE(post_lap_recon.spline.max_abs_curvature < utils::curvature(0.6));
    EXPECT_TRUE(max_recon_ms < 5.0);

    // Check periodic seam continuity on the real video closed spline and boundary corridor.
    const planning::SplineSamplePoint& s0 = post_lap_recon.spline.samples.front();
    const planning::SplineSamplePoint& sL = post_lap_recon.spline.samples.back();
    EXPECT_TRUE(utils::siValue(utils::distance(s0.position, sL.position)) < 1.0e-5);
    EXPECT_NEAR(
        utils::siValue(geometry::wrap_angle(s0.heading - sL.heading)),
        0.0,
        1.0e-5
    );
    EXPECT_TRUE(post_lap_recon.has_valid_boundary_corridor());
    EXPECT_TRUE(post_lap_recon.boundary_corridor.periodic);
    const planning::CorridorSamplePoint& b0 = post_lap_recon.boundary_corridor.samples.front();
    const planning::CorridorSamplePoint& bL = post_lap_recon.boundary_corridor.samples.back();
    EXPECT_TRUE(utils::siValue(utils::distance(b0.left_position, bL.left_position)) < 1.0e-4);
    EXPECT_TRUE(utils::siValue(utils::distance(b0.right_position, bL.right_position)) < 1.0e-4);
    std::println(
        "[Video Boundary Corridor] rail_rms L/R={:.3f}/{:.3f}m | outliers={} | bridged={:.1f}%",
        utils::siValue(post_lap_recon.diagnostics.left_boundary_rms_residual),
        utils::siValue(post_lap_recon.diagnostics.right_boundary_rms_residual),
        post_lap_recon.diagnostics.boundary_outliers_rejected,
        100.0 * post_lap_recon.diagnostics.bridged_boundary_fraction
    );
}

// -----------------------------------------------------------------------------
// 7. Real-video progression & loop-closure test on Chalmers FSG24 (frames 1..1050)
// -----------------------------------------------------------------------------
void test_chalmers_video_hairpin_progression() {
    const std::string video_path =
        std::filesystem::exists("input/chalmers_fsg24_trackdrive/video.mp4")
            ? "input/chalmers_fsg24_trackdrive/video.mp4"
            : "../input/chalmers_fsg24_trackdrive/video.mp4";
    const std::string config_path =
        std::filesystem::exists("input/chalmers_fsg24_trackdrive/camera_config.yaml")
            ? "input/chalmers_fsg24_trackdrive/camera_config.yaml"
            : "../input/chalmers_fsg24_trackdrive/camera_config.yaml";
    const std::string model_path =
        std::filesystem::exists("models/yolov9t_fsoco.onnx")
            ? "models/yolov9t_fsoco.onnx"
            : "../models/yolov9t_fsoco.onnx";

    if (!std::filesystem::exists(video_path) ||
        !std::filesystem::exists(config_path) ||
        !std::filesystem::exists(model_path)) {
        return;
    }

    const YAML::Node root = YAML::LoadFile(config_path);
    const perception::RoiConfig roi_cfg = config::load_roi_config(root);
    const perception::RoiMask roi_mask(roi_cfg);
    const camera::CameraCalibration cal = config::load_camera_calibration(root);
    const camera::GroundProjector local_mapper(cal);
    perception::YoloConeDetector detector(
        perception::YoloConeDetectorConfig{.model_path = model_path}
    );
    tracking::ConeTracker tracker(cal);
    odometry::MonocularOdometry odom(cal);
    mapping::GlobalConeMap global_map(cal, {}, roi_mask);
    loop_closure::LoopCloser loop_closer;
    estimator::SlamBackend backend;
    planning::TrackReconstructor reconstructor;

    cv::VideoCapture cap(video_path);
    EXPECT_TRUE(cap.isOpened());
    if (!cap.isOpened()) {
        return;
    }

    double fps = cap.get(cv::CAP_PROP_FPS);
    if (fps <= 0.0) {
        fps = 30.0;
    }
    const utils::Duration dt = utils::duration(1.0 / fps);

    double len_f150 = 0.0;
    double len_f184 = 0.0;
    double len_f230 = 0.0;
    double len_f403 = 0.0;
    double len_f1050 = 0.0;
    double max_step_f1050 = 0.0;
    bool closed_f1050 = false;
    bool periodic_f1050 = false;
    size_t wrong_color_left_count = 0;
    size_t wrong_color_right_count = 0;

    cv::Mat frame;
    for (int f = 1; f <= 1050 && cap.read(frame); ++f) {
        const cv::Mat masked = roi_mask.apply(frame);
        const auto cones = detector.detect(masked);
        const auto local_obs = perception::project_detections_to_ground(local_mapper, cones);
        const auto tr =
            tracker.update(local_obs, utils::FrameIndex{static_cast<uint64_t>(f)}, dt);

        const odometry::OdometryResult raw_ores =
            odom.update(tr.tracks, utils::FrameIndex{static_cast<uint64_t>(f)}, dt);
        const odometry::OdometryResult pred_ores = backend.predict_odometry(raw_ores);
        const loop_closure::MapLoopClosureStepResult map_lc =
            loop_closure::step_map_with_loop_closure(global_map, loop_closer, tr.tracks, pred_ores);
        estimator::SlamBackendResult slam_res = backend.update(
            odom.trajectory(),
            global_map.landmarks(),
            map_lc.loop_closure
        );
        if (slam_res.diagnostics.optimized_this_frame) {
            global_map.sync_optimized_landmarks(
                slam_res.optimized_landmarks,
                slam_res.optimized_trajectory
            );
        }

        if (f == 150 || f == 184 || f == 230 || f == 403 || f == 500 || f == 550 || f == 1050) {
            const auto& active_traj = !slam_res.optimized_trajectory.empty()
                ? slam_res.optimized_trajectory
                : odom.trajectory();
            const planning::TrackReconstructionResult recon = reconstruct_from_upstream(
                reconstructor,
                global_map.landmarks(),
                active_traj,
                map_lc.loop_closure
            );
            const double len_m = utils::siValue(recon.spline.total_arc_length);
            if (f == 150) {
                len_f150 = len_m;
            } else if (f == 184) {
                len_f184 = len_m;
            } else if (f == 230) {
                len_f230 = len_m;
            } else if (f == 403) {
                len_f403 = len_m;
            } else if (f == 500 || f == 550) {
                for (const auto& bc : recon.left_boundary) {
                    if (!bc.color_reclassified &&
                        bc.raw_color == perception::ConeColor::Yellow) {
                        ++wrong_color_left_count;
                    }
                }
                for (const auto& bc : recon.right_boundary) {
                    if (!bc.color_reclassified &&
                        bc.raw_color == perception::ConeColor::Blue) {
                        ++wrong_color_right_count;
                    }
                }
            } else if (f == 1050) {
                len_f1050 = len_m;
                closed_f1050 = recon.is_closed_loop;
                periodic_f1050 = recon.spline.periodic;
                for (size_t k = 1; k < active_traj.size(); ++k) {
                    const double d = utils::siValue(utils::distance(
                        active_traj[k - 1].world_from_vehicle.translation,
                        active_traj[k].world_from_vehicle.translation
                    ));
                    max_step_f1050 = std::max(max_step_f1050, d);
                }
            }
        }
    }

    std::println(
        "[Chalmers Progression & Closure] L(f=150)={:.1f}m -> L(f=184)={:.1f}m -> L(f=230)={:.1f}m -> L(f=403)={:.1f}m | Post-lap (f=1050): closed={}, periodic={}, L={:.1f}m, max_pose_step={:.2f}m",
        len_f150,
        len_f184,
        len_f230,
        len_f403,
        closed_f1050,
        periodic_f1050,
        len_f1050,
        max_step_f1050
    );

    EXPECT_TRUE(len_f150 > 35.0);
    EXPECT_TRUE(len_f184 > len_f150 + 5.0);
    EXPECT_TRUE(len_f230 > len_f184 + 8.0);
    EXPECT_TRUE(len_f230 > 60.0);
    EXPECT_TRUE(len_f403 > 110.0);
    EXPECT_TRUE(wrong_color_left_count == 0);
    EXPECT_TRUE(wrong_color_right_count == 0);
    EXPECT_TRUE(closed_f1050);
    EXPECT_TRUE(periodic_f1050);
    EXPECT_TRUE(len_f1050 > 330.0 && len_f1050 < 375.0);
    EXPECT_TRUE(max_step_f1050 < 1.25);
}

tracking::ConeTrack make_local_track(
    uint64_t id,
    double x_v,
    double y_v,
    perception::ConeColor color,
    uint32_t total_hits = 3,
    uint32_t missed_frames = 0
) {
    tracking::ConeTrack track;
    track.id = utils::TrackId{id};
    track.state = (total_hits >= 3)
        ? tracking::TrackState::Confirmed
        : tracking::TrackState::Tentative;
    track.position = utils::pos2d(x_v, y_v);
    track.color = color;
    if (color == perception::ConeColor::Blue) {
        track.color_evidence = {2.5, 0.0, 0.0, 0.0};
    } else if (color == perception::ConeColor::Yellow) {
        track.color_evidence = {0.0, 2.5, 0.0, 0.0};
    }
    track.latest_observation.position = track.position;
    track.latest_observation.color = color;
    track.total_hits = total_hits;
    track.consecutive_hits = total_hits;
    track.missed_frames = missed_frames;
    return track;
}

// 8. Verifies cold-start spline bootstrapping from local tracks alone, global + local forward extension
// with deduplication, and closed-loop protection ignoring local tracks after lap completion.
void test_local_cone_bootstrap_and_forward_extension() {
    planning::TrackReconstructor reconstructor;

    // Case A: Cold start — empty global landmarks and empty trajectory, only local tracks available.
    const std::vector<tracking::ConeTrack> cold_tracks = {
        make_local_track(1,  3.5,  1.8, perception::ConeColor::Blue,   1, 0),
        make_local_track(2,  3.5, -1.8, perception::ConeColor::Yellow, 1, 0),
        make_local_track(3,  7.5,  1.8, perception::ConeColor::Blue,   1, 0),
        make_local_track(4,  7.5, -1.8, perception::ConeColor::Yellow, 1, 0),
        make_local_track(5, 11.5,  1.8, perception::ConeColor::Blue,   1, 0),
        make_local_track(6, 11.5, -1.8, perception::ConeColor::Yellow, 1, 0),
        // Coasting track must be ignored.
        make_local_track(7, 15.5,  1.8, perception::ConeColor::Blue,   3, 1)
    };

    const planning::TrackReconstructionResult cold_res = reconstruct_from_upstream(
        reconstructor,
        {},
        {},
        {},
        cold_tracks,
        geometry::Pose2d::identity()
    );
    EXPECT_TRUE(cold_res.has_valid_spline());
    EXPECT_TRUE(!cold_res.is_closed_loop);
    EXPECT_TRUE(cold_res.diagnostics.local_extension_cones_count == 6);
    EXPECT_TRUE(cold_res.left_boundary.size() == 3);
    EXPECT_TRUE(cold_res.right_boundary.size() == 3);
    EXPECT_TRUE(utils::siValue(cold_res.spline.total_arc_length) > 7.0);

    // Case B: Global confirmed cones x = 0..12m + trajectory at x = 8m + local tracks extending out to x = 24m.
    std::vector<mapping::GlobalLandmark> global_lms;
    std::vector<odometry::TrajectoryNode> traj;
    for (uint64_t i = 0; i < 4; ++i) {
        const double x_m = 3.0 + 3.0 * static_cast<double>(i);
        global_lms.push_back(make_landmark(2 * i + 1, x_m,  1.8, perception::ConeColor::Blue));
        global_lms.push_back(make_landmark(2 * i + 2, x_m, -1.8, perception::ConeColor::Yellow));
    }
    for (uint64_t f = 1; f <= 5; ++f) {
        odometry::TrajectoryNode node;
        node.pose_id = utils::PoseId{f};
        node.frame_index = utils::FrameIndex{f};
        node.world_from_vehicle = geometry::Pose2d{
            .translation = utils::pos2d(2.0 * static_cast<double>(f - 1), 0.0),
            .yaw = utils::angle(0.0)
        };
        traj.push_back(node);
    }

    const planning::TrackReconstructionResult global_only =
        reconstruct_from_upstream(reconstructor, global_lms, traj);
    EXPECT_TRUE(global_only.has_valid_spline());
    const double global_only_len = utils::siValue(global_only.spline.total_arc_length);

    // Ego vehicle is at x = 8m, yaw = 0. Include overlapping tracks at x_v = 1m, 4m (world 9m, 12m -> deduped)
    // plus new lookahead tracks at x_v = 8m, 12m, 16m (world 16m, 20m, 24m).
    const std::vector<tracking::ConeTrack> lookahead_tracks = {
        make_local_track(10,  1.1,  1.85, perception::ConeColor::Blue,   3, 0),
        make_local_track(11,  1.1, -1.85, perception::ConeColor::Yellow, 3, 0),
        make_local_track(12,  4.0,  1.80, perception::ConeColor::Blue,   3, 0),
        make_local_track(13,  4.0, -1.80, perception::ConeColor::Yellow, 3, 0),
        make_local_track(14,  8.0,  1.80, perception::ConeColor::Blue,   3, 0),
        make_local_track(15,  8.0, -1.80, perception::ConeColor::Yellow, 3, 0),
        make_local_track(16, 12.0,  1.80, perception::ConeColor::Blue,   2, 0),
        make_local_track(17, 12.0, -1.80, perception::ConeColor::Yellow, 2, 0),
        make_local_track(18, 16.0,  1.80, perception::ConeColor::Blue,   2, 0),
        make_local_track(19, 16.0, -1.80, perception::ConeColor::Yellow, 2, 0),
        // Single-hit track should be ignored when >= 4 global landmarks already exist.
        make_local_track(20, 20.0,  1.80, perception::ConeColor::Blue,   1, 0)
    };

    const planning::TrackReconstructionResult extended = reconstruct_from_upstream(
        reconstructor,
        global_lms,
        traj,
        {},
        lookahead_tracks,
        traj.back().world_from_vehicle
    );
    EXPECT_TRUE(extended.has_valid_spline());
    EXPECT_TRUE(extended.diagnostics.local_extension_cones_count == 6);
    EXPECT_TRUE(utils::siValue(extended.spline.total_arc_length) > global_only_len + 9.0);

    // Case C: Closed-loop protection — once lap_completed is true, local tracks are ignored.
    loop_closure::LoopClosureResult closed_lc;
    closed_lc.diagnostics.lap_completed = true;
    const planning::TrackReconstructionResult closed_ignored = reconstruct_from_upstream(
        reconstructor,
        global_lms,
        traj,
        closed_lc,
        lookahead_tracks,
        traj.back().world_from_vehicle
    );
    EXPECT_TRUE(closed_ignored.diagnostics.local_extension_cones_count == 0);
}

// 9. Verifies 1D penalized smoothing cubic splines (nonperiodic & periodic C2 seam continuity and gap fallback).
void test_smoothing_spline_1d_and_periodic_continuity() {
    constexpr double domain_len = 60.0;
    std::vector<planning::ScalarSample1d> obs;
    for (int32_t i = 0; i < 24; ++i) {
        const double s = (domain_len * static_cast<double>(i)) / 24.0;
        const double true_w = 1.80 + 0.35 * std::sin(2.0 * std::numbers::pi * s / domain_len);
        obs.push_back(planning::ScalarSample1d{.s = s, .value = true_w, .weight = 1.0});
    }

    const planning::SmoothingSpline1dConfig cfg{
        .knot_spacing = 3.0,
        .smoothness_weight = 2.0,
        .prior_weight = 0.02,
        .nominal_value = 1.80,
        .min_value = 0.8,
        .max_value = 3.5
    };
    const planning::CubicSpline1d periodic_sp =
        planning::fit_smoothing_cubic_spline_1d(domain_len, true, obs, cfg);
    EXPECT_TRUE(periodic_sp.valid());
    EXPECT_TRUE(periodic_sp.periodic);

    // Exact C0, C1, C2 continuity across the wrap-around seam s = 0 === L.
    EXPECT_NEAR(periodic_sp.eval(0.0), periodic_sp.eval(domain_len - 1.0e-7), 1.0e-4);
    EXPECT_NEAR(periodic_sp.deriv1(0.0), periodic_sp.deriv1(domain_len - 1.0e-7), 1.0e-3);
    EXPECT_NEAR(periodic_sp.deriv2(0.0), periodic_sp.deriv2(domain_len - 1.0e-7), 1.0e-2);

    // Accuracy against the underlying sinusoidal width profile.
    double max_err = 0.0;
    for (int32_t i = 0; i <= 60; ++i) {
        const double s = static_cast<double>(i);
        const double expected = 1.80 + 0.35 * std::sin(2.0 * std::numbers::pi * s / domain_len);
        max_err = std::max(max_err, std::abs(periodic_sp.eval(s) - expected));
    }
    EXPECT_TRUE(max_err < 0.06);

    // Empty observation set should gracefully fall back to the nominal value without NaNs.
    const planning::CubicSpline1d empty_sp =
        planning::fit_smoothing_cubic_spline_1d(30.0, false, {}, cfg);
    EXPECT_TRUE(empty_sp.valid());
    EXPECT_NEAR(empty_sp.eval(15.0), 1.80, 1.0e-4);
}

// 10. Quantitatively evaluates hairpin radial boundary error: C2 boundary splines vs. point-to-point cone chords.
void test_boundary_spline_hairpin_chord_cut_reduction() {
    // Tight R = 4.5m U-turn hairpin (180 deg) with 3.6m track width (R_inner = 2.7m, R_outer = 6.3m),
    // cones spaced ~3.5m apart along the centerline arc.
    constexpr double r_center = 4.5;
    constexpr double half_w = 1.8;
    constexpr double r_left = r_center - half_w;  // Inner rail (Left, Blue)
    constexpr double r_right = r_center + half_w; // Outer rail (Right, Yellow)
    const Eigen::Vector2d circle_center(0.0, r_center);

    std::vector<mapping::GlobalLandmark> landmarks;
    std::vector<odometry::TrajectoryNode> traj;
    uint64_t lm_id = 1;

    // Straight entry (2 pairs), 5 pairs around the 180-deg hairpin (~3.5m arc spacing), straight exit (2 pairs).
    auto add_pair = [&](double x_c, double y_c, double psi) {
        const Eigen::Vector2d n_l(-std::sin(psi), std::cos(psi));
        const Eigen::Vector2d p_c(x_c, y_c);
        const Eigen::Vector2d p_l = p_c + half_w * n_l;
        const Eigen::Vector2d p_r = p_c - half_w * n_l;
        landmarks.push_back(make_landmark(lm_id++, p_l.x(), p_l.y(), perception::ConeColor::Blue));
        landmarks.push_back(make_landmark(lm_id++, p_r.x(), p_r.y(), perception::ConeColor::Yellow));
    };

    add_pair(-6.0, 0.0, 0.0);
    add_pair(-3.0, 0.0, 0.0);
    constexpr int32_t n_arc = 5;
    for (int32_t i = 0; i < n_arc; ++i) {
        const double theta = (std::numbers::pi * static_cast<double>(i)) / static_cast<double>(n_arc - 1);
        const double x_c = circle_center.x() + r_center * std::sin(theta);
        const double y_c = circle_center.y() - r_center * std::cos(theta);
        add_pair(x_c, y_c, theta);
    }
    add_pair(-3.0, 2.0 * r_center, std::numbers::pi);
    add_pair(-6.0, 2.0 * r_center, std::numbers::pi);

    // Dense vehicle trajectory along the exact centerline.
    uint64_t f_idx = 1;
    for (double x = -6.0; x < 0.0; x += 1.5) {
        odometry::TrajectoryNode n;
        n.pose_id = utils::PoseId{f_idx};
        n.frame_index = utils::FrameIndex{f_idx++};
        n.world_from_vehicle = geometry::Pose2d{.translation = utils::pos2d(x, 0.0), .yaw = utils::angle(0.0)};
        traj.push_back(n);
    }
    for (int32_t i = 0; i <= 12; ++i) {
        const double theta = (std::numbers::pi * static_cast<double>(i)) / 12.0;
        odometry::TrajectoryNode n;
        n.pose_id = utils::PoseId{f_idx};
        n.frame_index = utils::FrameIndex{f_idx++};
        n.world_from_vehicle = geometry::Pose2d{
            .translation = utils::pos2d(
                circle_center.x() + r_center * std::sin(theta),
                circle_center.y() - r_center * std::cos(theta)
            ),
            .yaw = utils::angle(theta)
        };
        traj.push_back(n);
    }
    for (double x = -1.5; x >= -6.0; x -= 1.5) {
        odometry::TrajectoryNode n;
        n.pose_id = utils::PoseId{f_idx};
        n.frame_index = utils::FrameIndex{f_idx++};
        n.world_from_vehicle = geometry::Pose2d{
            .translation = utils::pos2d(x, 2.0 * r_center),
            .yaw = utils::angle(std::numbers::pi)
        };
        traj.push_back(n);
    }

    planning::TrackReconstructor reconstructor;
    const planning::TrackReconstructionResult res = reconstruct_from_upstream(reconstructor, landmarks, traj);
    EXPECT_TRUE(res.has_valid_spline());
    EXPECT_TRUE(res.has_valid_boundary_corridor());

    // Measure max radial error inside the hairpin (x > 0.2m) for point-to-point cone chords vs. boundary splines.
    auto max_chord_radial_error = [&](const std::vector<planning::BoundaryCone>& rail, double true_r) {
        double max_err = 0.0;
        for (size_t i = 1; i < rail.size(); ++i) {
            const Eigen::Vector2d a = utils::siValue(rail[i - 1].position);
            const Eigen::Vector2d b = utils::siValue(rail[i].position);
            const Eigen::Vector2d mid = 0.5 * (a + b);
            if (mid.x() > 0.2) {
                max_err = std::max(max_err, std::abs((mid - circle_center).norm() - true_r));
            }
        }
        return max_err;
    };

    double max_spline_left_err = 0.0;
    double max_spline_right_err = 0.0;
    for (const planning::CorridorSamplePoint& csp : res.boundary_corridor.samples) {
        const Eigen::Vector2d pl = utils::siValue(csp.left_position);
        const Eigen::Vector2d pr = utils::siValue(csp.right_position);
        if (pl.x() > 0.2) {
            max_spline_left_err = std::max(max_spline_left_err, std::abs((pl - circle_center).norm() - r_left));
        }
        if (pr.x() > 0.2) {
            max_spline_right_err = std::max(max_spline_right_err, std::abs((pr - circle_center).norm() - r_right));
        }
    }

    const double max_chord_left_err = max_chord_radial_error(res.left_boundary, r_left);
    const double max_chord_right_err = max_chord_radial_error(res.right_boundary, r_right);
    std::println(
        "[Hairpin Boundary Eval] Chord max radial err L/R={:.3f}/{:.3f}m -> Spline max radial err L/R={:.3f}/{:.3f}m",
        max_chord_left_err,
        max_chord_right_err,
        max_spline_left_err,
        max_spline_right_err
    );

    EXPECT_TRUE(max_spline_left_err < max_chord_left_err * 0.72);
    EXPECT_TRUE(max_spline_right_err < max_chord_right_err * 0.50);
    EXPECT_TRUE(max_spline_right_err < 0.18);
}

// 11. Verifies missing-cone gap bridging (smooth width without overshoot + gap_bridged metadata).
void test_boundary_corridor_missing_cone_gap_bridging() {
    constexpr double half_w = 1.8;
    std::vector<mapping::GlobalLandmark> landmarks;
    std::vector<odometry::TrajectoryNode> traj;
    uint64_t lm_id = 1;

    for (int32_t i = 0; i < 12; ++i) {
        const double x = 3.0 * static_cast<double>(i);
        const double y_c = 2.0 * std::sin(x / 10.0);
        const double dydx = 0.2 * std::cos(x / 10.0);
        const double psi = std::atan(dydx);
        const Eigen::Vector2d n_l(-std::sin(psi), std::cos(psi));
        const Eigen::Vector2d p_c(x, y_c);

        // Drop 3 consecutive Left cones (i = 4, 5, 6 -> 12m gap on Left rail).
        if (i < 4 || i > 6) {
            const Eigen::Vector2d p_l = p_c + half_w * n_l;
            landmarks.push_back(make_landmark(lm_id++, p_l.x(), p_l.y(), perception::ConeColor::Blue));
        }
        const Eigen::Vector2d p_r = p_c - half_w * n_l;
        landmarks.push_back(make_landmark(lm_id++, p_r.x(), p_r.y(), perception::ConeColor::Yellow));

        odometry::TrajectoryNode node;
        node.pose_id = utils::PoseId{static_cast<uint64_t>(i + 1)};
        node.frame_index = utils::FrameIndex{static_cast<uint64_t>(i + 1)};
        node.world_from_vehicle = geometry::Pose2d{.translation = utils::pos2d(p_c), .yaw = utils::angle(psi)};
        traj.push_back(node);
    }

    planning::TrackReconstructor reconstructor;
    const planning::TrackReconstructionResult res = reconstruct_from_upstream(reconstructor, landmarks, traj);
    EXPECT_TRUE(res.has_valid_boundary_corridor());

    size_t left_bridged_count = 0;
    size_t right_bridged_count = 0;
    double max_width_dev_m = 0.0;
    for (const planning::CorridorSamplePoint& csp : res.boundary_corridor.samples) {
        if (csp.left_gap_bridged) {
            ++left_bridged_count;
        }
        if (csp.right_gap_bridged) {
            ++right_bridged_count;
        }
        max_width_dev_m = std::max(max_width_dev_m, std::abs(utils::siValue(csp.left_half_width) - half_w));
    }

    std::println(
        "[Gap Bridging Eval] left_bridged={} right_bridged={} max_left_width_dev={:.3f}m",
        left_bridged_count,
        right_bridged_count,
        max_width_dev_m
    );
    EXPECT_TRUE(left_bridged_count > 0);
    EXPECT_TRUE(right_bridged_count == 0);
    EXPECT_TRUE(max_width_dev_m < 0.45);
}

// 12. Verifies Huber-IRLS rejection of interior spurious cones and exterior far-field noise cones,
// plus analytical corridor margin queries.
void test_boundary_corridor_huber_irls_outlier_rejection_and_margin_queries() {
    constexpr double half_w = 1.8;
    std::vector<mapping::GlobalLandmark> landmarks;
    std::vector<odometry::TrajectoryNode> traj;
    uint64_t lm_id = 1;

    for (int32_t i = 0; i < 10; ++i) {
        const double x = 3.0 * static_cast<double>(i);
        landmarks.push_back(make_landmark(lm_id++, x, +half_w, perception::ConeColor::Blue));
        landmarks.push_back(make_landmark(lm_id++, x, -half_w, perception::ConeColor::Yellow));

        odometry::TrajectoryNode node;
        node.pose_id = utils::PoseId{static_cast<uint64_t>(i + 1)};
        node.frame_index = utils::FrameIndex{static_cast<uint64_t>(i + 1)};
        node.world_from_vehicle = geometry::Pose2d{
            .translation = utils::pos2d(x, 0.0),
            .yaw = utils::angle(0.0)
        };
        traj.push_back(node);
    }

    // Inject 1 interior spurious cone (inside the track at y = +0.30m) and
    // 1 exterior far-field outlier cone (outside the right rail at y = -3.35m).
    const utils::LandmarkId interior_outlier_id{lm_id++};
    landmarks.push_back(make_landmark(interior_outlier_id.value, 13.5, +0.30, perception::ConeColor::Blue));
    const utils::LandmarkId exterior_outlier_id{lm_id++};
    landmarks.push_back(make_landmark(exterior_outlier_id.value, 16.5, -3.35, perception::ConeColor::Yellow));

    planning::TrackReconstructor reconstructor;
    const planning::TrackReconstructionResult res = reconstruct_from_upstream(reconstructor, landmarks, traj);
    EXPECT_TRUE(res.has_valid_boundary_corridor());
    EXPECT_TRUE(res.diagnostics.boundary_outliers_rejected >= 2);
    EXPECT_TRUE(utils::siValue(res.diagnostics.left_boundary_rms_residual) < 0.10);
    EXPECT_TRUE(utils::siValue(res.diagnostics.right_boundary_rms_residual) < 0.10);

    bool found_interior = false;
    bool found_exterior = false;
    for (const planning::BoundaryCone& oc : res.outlier_cones) {
        if (oc.landmark_id == interior_outlier_id) {
            found_interior = true;
        }
        if (oc.landmark_id == exterior_outlier_id) {
            found_exterior = true;
        }
    }
    EXPECT_TRUE(found_interior);
    EXPECT_TRUE(found_exterior);

    // Verify analytical corridor margin queries.
    const planning::CorridorMarginQuery q_center =
        res.boundary_corridor.query_point_margin(res.spline, utils::pos2d(12.0, 0.0));
    EXPECT_TRUE(q_center.valid);
    EXPECT_NEAR(utils::siValue(q_center.signed_margin), half_w, 0.12);
    EXPECT_TRUE(res.boundary_corridor.is_inside_corridor(res.spline, utils::pos2d(12.0, 1.0), utils::length(0.5)));
    EXPECT_TRUE(!res.boundary_corridor.is_inside_corridor(res.spline, utils::pos2d(12.0, 2.5)));
}

void test_frontier_corner_classification_and_corridor_slope_envelope() {
    // 1. A Blue cone ahead of the trajectory on the outside of a right turn (y_v < 0 in current frame)
    //    must NOT be reclassified to Right before the car passes abeam of it.
    std::vector<odometry::TrajectoryNode> traj;
    for (uint64_t f = 1; f <= 5; ++f) {
        odometry::TrajectoryNode node;
        node.pose_id = utils::PoseId{f};
        node.frame_index = utils::FrameIndex{f};
        node.world_from_vehicle = geometry::Pose2d{
            .translation = utils::pos2d(static_cast<double>(f - 1) * 1.0, 0.0),
            .yaw = utils::angle(0.0)
        };
        traj.push_back(node);
    }

    auto make_lm = [](uint64_t id, double x, double y, perception::ConeColor col,
                      double obs_x, double obs_y) {
        mapping::GlobalLandmark lm;
        lm.id = utils::LandmarkId{id};
        lm.status = mapping::LandmarkStatus::Confirmed;
        lm.position = utils::pos2d(x, y);
        lm.color = col;
        lm.created_frame = 1;
        lm.last_observed_frame = 5;
        lm.observation_count = 10;
        const size_t idx = static_cast<size_t>(col);
        if (idx < lm.color_evidence.size()) {
            lm.color_evidence[idx] = 8.0;
        }
        mapping::LandmarkObservationRecord rec;
        rec.frame_index = 5;
        rec.pose_id = utils::PoseId{5};
        rec.local_observation.position = utils::pos2d(obs_x, obs_y);
        rec.local_observation.color = col;
        rec.local_observation.confidence = 0.85f;
        lm.observation_history.push_back(rec);
        return lm;
    };

    std::vector<mapping::GlobalLandmark> lms = {
        make_lm(1, 1.0,  2.0, perception::ConeColor::Blue,   -3.0,  2.0),
        make_lm(2, 4.0,  2.0, perception::ConeColor::Blue,    0.0,  2.0),
        make_lm(3, 1.0, -2.0, perception::ConeColor::Yellow, -3.0, -2.0),
        make_lm(4, 4.0, -2.0, perception::ConeColor::Yellow,  0.0, -2.0),
        make_lm(5, 7.0, -3.0, perception::ConeColor::Yellow,  3.0, -3.0),
        make_lm(6, 8.5, -4.5, perception::ConeColor::Yellow,  4.5, -4.5),
        // Frontier Blue cone ahead on the outside of the right turn (y_v = -4.6 < 0):
        make_lm(7, 11.0, -4.6, perception::ConeColor::Blue,   7.0, -4.6)
    };

    const std::vector<planning::BoundaryCone> separated = planning::separate_boundary_cones(
        pipeline::adapt_landmarks_to_planning_cones(lms),
        pipeline::adapt_trajectory_to_planning_poses(traj)
    );
    bool found_frontier_blue = false;
    for (const planning::BoundaryCone& bc : separated) {
        if (bc.landmark_id == utils::LandmarkId{7}) {
            found_frontier_blue = true;
            EXPECT_TRUE(bc.assigned_side == planning::BoundarySide::Left);
            EXPECT_TRUE(!bc.color_reclassified);
        }
    }
    EXPECT_TRUE(found_frontier_blue);

    // 2. Verify corridor half-width slope envelope on a tight hairpin satisfies both non-cusping
    //    (1 - sigma * kappa * w >= eps) and bounded |dw/ds| <= 0.40.
    std::vector<mapping::GlobalLandmark> hairpin_lms;
    const double r_mid = 3.5;
    const double half_w = 1.9;
    uint64_t next_id = 1;
    for (int i = 0; i <= 14; ++i) {
        const double ang = -0.5 * std::numbers::pi + (std::numbers::pi * static_cast<double>(i)) / 14.0;
        const double cx = r_mid * std::cos(ang);
        const double cy = r_mid * std::sin(ang);
        const double nx = -std::cos(ang);
        const double ny = -std::sin(ang);
        hairpin_lms.push_back(make_lm(next_id++, cx + half_w * nx, cy + half_w * ny,
            perception::ConeColor::Blue, 0.0, 1.9));
        hairpin_lms.push_back(make_lm(next_id++, cx - half_w * nx, cy - half_w * ny,
            perception::ConeColor::Yellow, 0.0, -1.9));
    }
    planning::TrackReconstructor recon;
    const auto hres = reconstruct_from_upstream(recon, hairpin_lms);
    EXPECT_TRUE(hres.has_valid_boundary_corridor());
    const auto& cs = hres.boundary_corridor.samples;
    for (size_t i = 1; i < cs.size(); ++i) {
        const double ds = utils::siValue(cs[i].arc_length - cs[i - 1].arc_length);
        if (ds > 1.0e-3) {
            const double dwr = std::abs(utils::siValue(cs[i].right_half_width - cs[i - 1].right_half_width)) / ds;
            const double dwl = std::abs(utils::siValue(cs[i].left_half_width - cs[i - 1].left_half_width)) / ds;
            EXPECT_TRUE(dwr <= 0.40);
            EXPECT_TRUE(dwl <= 0.40);
        }
    }
}

} // namespace

int main() {
    test_boundary_cone_separation_from_positions_and_color_probabilities();
    test_delaunay_triangulation_empty_circumcircle_and_edge_extraction();
    test_nonperiodic_and_periodic_cubic_splines_arc_length_heading_curvature();
    test_partial_track_missing_cones_and_misclassified_colors();
    test_closed_loop_track_reconstruction_and_periodic_spline();
    test_local_cone_bootstrap_and_forward_extension();
    test_smoothing_spline_1d_and_periodic_continuity();
    test_boundary_spline_hairpin_chord_cut_reduction();
    test_boundary_corridor_missing_cone_gap_bridging();
    test_boundary_corridor_huber_irls_outlier_rejection_and_margin_queries();
    test_frontier_corner_classification_and_corridor_slope_envelope();
    test_real_video_full_lap_track_reconstruction();
    test_chalmers_video_hairpin_progression();

    if (g_failures > 0) {
        std::println(stderr, "{} test check(s) failed.", g_failures);
        return 1;
    }
    std::println("All track reconstruction and spline generation unit and video tests passed.");
    return 0;
}
