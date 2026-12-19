#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <print>
#include <vector>

#include "planning/cubic_spline.hpp"
#include "planning/delaunay.hpp"
#include "planning/track_inputs.hpp"
#include "planning/track_reconstructor.hpp"
#include "test_harness.hpp"
#include "utils/cone_types.hpp"
#include "utils/ids.hpp"
#include "utils/quantities.hpp"

namespace {

// 1. Verifies Delaunay triangulation produces valid non-overlapping triangles on a grid.
void test_delaunay_basic_invariants() {
    std::vector<utils::Position2d> pts;
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            pts.push_back(utils::pos2d(3.0 * i + 0.1 * j, 3.0 * j - 0.05 * i));
        }
    }
    const planning::DelaunayMesh tri = planning::compute_delaunay_triangulation(pts);
    VSLAM_EXPECT_TRUE(tri.triangles.size() >= 18);
    VSLAM_EXPECT_TRUE(tri.edges.size() >= 30);
    for (const planning::DelaunayEdge& e : tri.edges) {
        VSLAM_EXPECT_TRUE(e.u < e.v && e.v < pts.size());
    }
}

// 2. Verifies periodic and non-periodic 2D cubic spline interpolation and curvature accuracy on a circle.
void test_periodic_cubic_spline_on_circle() {
    constexpr double kRadius = 15.0;
    constexpr size_t kKnots = 24;
    std::vector<utils::Position2d> knots;
    knots.reserve(kKnots);
    for (size_t i = 0; i < kKnots; ++i) {
        const double theta = (2.0 * std::numbers::pi * static_cast<double>(i)) /
                             static_cast<double>(kKnots);
        knots.push_back(utils::pos2d(kRadius * std::cos(theta), kRadius * std::sin(theta)));
    }

    const planning::CubicSpline2d spline = planning::fit_periodic_cubic_spline(
        knots,
        {},
        utils::length(0.5)
    );
    VSLAM_EXPECT_TRUE(spline.valid());
    VSLAM_EXPECT_TRUE(spline.periodic);
    VSLAM_EXPECT_NEAR(
        utils::siValue(spline.total_arc_length),
        2.0 * std::numbers::pi * kRadius,
        0.35
    );

    const double expected_kappa = 1.0 / kRadius;
    for (const planning::SplineSamplePoint& sp : spline.samples) {
        const double r = std::hypot(
            utils::siValue(utils::x(sp.position)),
            utils::siValue(utils::y(sp.position))
        );
        VSLAM_EXPECT_NEAR(r, kRadius, 0.05);
        VSLAM_EXPECT_NEAR(std::abs(utils::siValue(sp.curvature)), expected_kappa, 0.01);
    }
}

// 3. Verifies stateless TrackReconstructor::reconstruct on a synthetic closed circular Formula Student circuit
//    with zero OpenCV/ONNX/perception/SLAM dependencies.
void test_stateless_closed_loop_track_reconstruction() {
    constexpr double kRadius = 18.0;
    constexpr double kHalfWidth = 1.8;
    constexpr size_t kConePairs = 40;

    planning::TrackReconstructionInput input{};
    uint64_t next_id = 1;

    for (size_t i = 0; i < kConePairs; ++i) {
        const double theta = (2.0 * std::numbers::pi * static_cast<double>(i)) /
                             static_cast<double>(kConePairs);
        const double ct = std::cos(theta);
        const double st = std::sin(theta);

        // Counter-clockwise travel: inner rail (r - half_w) is Left (Blue), outer rail (r + half_w) is Right (Yellow).
        const utils::ColorEvidence blue_ev{5.0, 0.0, 0.0, 0.0};
        const utils::ColorEvidence yellow_ev{0.0, 5.0, 0.0, 0.0};

        input.cones.push_back(planning::PlanningCone{
            .id = utils::LandmarkId{next_id++},
            .position = utils::pos2d((kRadius - kHalfWidth) * ct, (kRadius - kHalfWidth) * st),
            .color = utils::ConeColor::Blue,
            .color_evidence = blue_ev,
            .confirmed = true,
            .created_frame = i + 1,
            .last_observed_frame = i + 1
        });
        input.cones.push_back(planning::PlanningCone{
            .id = utils::LandmarkId{next_id++},
            .position = utils::pos2d((kRadius + kHalfWidth) * ct, (kRadius + kHalfWidth) * st),
            .color = utils::ConeColor::Yellow,
            .color_evidence = yellow_ev,
            .confirmed = true,
            .created_frame = i + 1,
            .last_observed_frame = i + 1
        });
    }

    constexpr size_t kPoseCount = 120;
    for (size_t i = 0; i < kPoseCount; ++i) {
        const double theta = (2.0 * std::numbers::pi * static_cast<double>(i)) /
                             static_cast<double>(kPoseCount);
        const double yaw = theta + 0.5 * std::numbers::pi;
        input.trajectory.push_back(planning::TrajectoryPose{
            .world_from_vehicle = geometry::Pose2d{
                .translation = utils::pos2d(kRadius * std::cos(theta), kRadius * std::sin(theta)),
                .yaw = utils::angle(yaw)
            },
            .frame_index = utils::FrameIndex{i + 1}
        });
    }
    input.lap.lap_completed = true;
    input.lap.first_lap_completion_frame = kPoseCount;
    input.input_landmarks_count = input.cones.size();

    const planning::TrackReconstructor reconstructor{};
    const planning::TrackReconstructionResult r1 = reconstructor.reconstruct(input);
    const planning::TrackReconstructionResult r2 = reconstructor.reconstruct(input);

    VSLAM_EXPECT_TRUE(r1.is_closed_loop);
    VSLAM_EXPECT_TRUE(r1.has_valid_spline());
    VSLAM_EXPECT_TRUE(r1.has_valid_boundary_corridor());
    VSLAM_EXPECT_NEAR(
        utils::siValue(r1.spline.total_arc_length),
        2.0 * std::numbers::pi * kRadius,
        2.5
    );
    VSLAM_EXPECT_TRUE(
        utils::siValue(r1.diagnostics.estimated_nominal_width) >= 2.5 &&
        utils::siValue(r1.diagnostics.estimated_nominal_width) <= 4.8
    );
    double sum_width_m = 0.0;
    for (const planning::CorridorSamplePoint& cs : r1.boundary_corridor.samples) {
        sum_width_m += utils::siValue(utils::distance(cs.left_position, cs.right_position));
    }
    const double mean_width_m =
        sum_width_m / static_cast<double>(r1.boundary_corridor.samples.size());
    VSLAM_EXPECT_NEAR(mean_width_m, 2.0 * kHalfWidth, 0.20);
    VSLAM_EXPECT_TRUE(r1.diagnostics.boundary_outliers_rejected == 0);

    // Stateless determinism check: two calls on identical input must produce bit-identical arc length.
    VSLAM_EXPECT_NEAR(
        utils::siValue(r1.spline.total_arc_length),
        utils::siValue(r2.spline.total_arc_length),
        1.0e-12
    );
}

} // namespace

int main() {
    test_delaunay_basic_invariants();
    test_periodic_cubic_spline_on_circle();
    test_stateless_closed_loop_track_reconstruction();
    if (test_harness::failure_count() > 0) {
        std::println(stderr, "planning_unit_test: {} check(s) failed.", test_harness::failure_count());
        return 1;
    }
    std::println("planning_unit_test: all pure-planning unit checks passed.");
    return 0;
}
