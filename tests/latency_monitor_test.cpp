#include <chrono>
#include <cmath>
#include <limits>
#include <print>
#include <vector>

#include <Eigen/Core>
#include <opencv2/core.hpp>

#include "camera/camera_calibration.hpp"
#include "perception/roi_mask.hpp"
#include "pipeline/latency_monitor.hpp"
#include "pipeline/snapshot_builder.hpp"
#include "pipeline/vslam_pipeline.hpp"
#include "test_harness.hpp"
#include "utils/cone_types.hpp"
#include "utils/ids.hpp"
#include "utils/latency_stats.hpp"
#include "utils/quantities.hpp"

namespace {

camera::CameraCalibration make_test_calibration() {
    camera::CameraCalibration cal{};
    cal.fx_px = 700.0;
    cal.fy_px = 700.0;
    cal.cx_px = 640.0;
    cal.cy_px = 360.0;
    cal.hfov = utils::degAngle(85.0);
    cal.position = utils::pos3d(1.0, 0.0, 1.1);
    cal.roll = utils::angle(0.0);
    cal.pitch = utils::degAngle(8.0);
    cal.yaw = utils::angle(0.0);
    cal.metric_scale_verified = true;
    return cal;
}

camera::LocalConeObservation make_local_obs(
    uint64_t det_id,
    utils::ConeColor color,
    double x_m,
    double y_m
) {
    camera::LocalConeObservation obs{};
    obs.detection_id = utils::DetectionId{det_id};
    obs.color = color;
    obs.confidence = 0.92f;
    obs.position = utils::pos2d(x_m, y_m);
    obs.covariance = utils::cov2d(0.04 * Eigen::Matrix2d::Identity());
    obs.base_uv = camera::PixelPoint{.x = 640.0f, .y = 500.0f};
    obs.sigma_u_px = 2.0;
    obs.sigma_v_px = 2.5;
    return obs;
}

void test_rolling_latency_window_exact_stats_and_eviction() {
    utils::RollingLatencyWindow win(4);
    VSLAM_EXPECT_TRUE(win.stats().empty());
    VSLAM_EXPECT_EQ(win.capacity(), size_t{4});

    // Single sample.
    win.record(100.0);
    {
        const utils::LatencyStats s = win.stats();
        VSLAM_EXPECT_TRUE(!s.empty());
        VSLAM_EXPECT_EQ(s.window_samples, size_t{1});
        VSLAM_EXPECT_EQ(s.total_samples, uint64_t{1});
        VSLAM_EXPECT_NEAR(s.latest_ms, 100.0, 1e-12);
        VSLAM_EXPECT_NEAR(s.window_mean_ms, 100.0, 1e-12);
        VSLAM_EXPECT_NEAR(s.p50_ms, 100.0, 1e-12);
        VSLAM_EXPECT_NEAR(s.p95_ms, 100.0, 1e-12);
        VSLAM_EXPECT_NEAR(s.window_max_ms, 100.0, 1e-12);
        VSLAM_EXPECT_NEAR(s.run_mean_ms, 100.0, 1e-12);
        VSLAM_EXPECT_NEAR(s.run_max_ms, 100.0, 1e-12);
    }

    // Fill and evict the initial 100.0 ms spike from the 4-sample rolling window.
    win.record(2.0);
    win.record(4.0);
    win.record(6.0);
    win.record(8.0);
    {
        const utils::LatencyStats s = win.stats();
        VSLAM_EXPECT_EQ(s.window_samples, size_t{4});
        VSLAM_EXPECT_EQ(s.total_samples, uint64_t{5});
        VSLAM_EXPECT_NEAR(s.latest_ms, 8.0, 1e-12);
        VSLAM_EXPECT_NEAR(s.window_mean_ms, 5.0, 1e-12);
        VSLAM_EXPECT_NEAR(s.p50_ms, 5.0, 1e-12);
        VSLAM_EXPECT_NEAR(s.p95_ms, 7.7, 1e-12);
        VSLAM_EXPECT_NEAR(s.window_max_ms, 8.0, 1e-12);
        // Cumulative run stats retain the evicted 100.0 ms spike: (100+2+4+6+8)/5 = 24.0.
        VSLAM_EXPECT_NEAR(s.run_mean_ms, 24.0, 1e-12);
        VSLAM_EXPECT_NEAR(s.run_max_ms, 100.0, 1e-12);
    }

    // Non-finite samples must be ignored; negative samples clamped to 0.
    win.record(std::numeric_limits<double>::quiet_NaN());
    win.record(std::numeric_limits<double>::infinity());
    win.record(-std::numeric_limits<double>::infinity());
    VSLAM_EXPECT_EQ(win.total_samples(), uint64_t{5});

    win.record(-3.5);
    VSLAM_EXPECT_EQ(win.total_samples(), uint64_t{6});
    VSLAM_EXPECT_NEAR(win.stats().latest_ms, 0.0, 1e-12);

    win.reset();
    VSLAM_EXPECT_TRUE(win.stats().empty());
    VSLAM_EXPECT_EQ(win.capacity(), size_t{4});
}

void test_stage_clock_monotonic_and_non_negative() {
    utils::StageClock clock;
    const double lap1 = clock.lap_ms();
    const double lap2 = clock.lap_ms();
    const double total = clock.total_ms();

    VSLAM_EXPECT_TRUE(std::isfinite(lap1) && lap1 >= 0.0);
    VSLAM_EXPECT_TRUE(std::isfinite(lap2) && lap2 >= 0.0);
    VSLAM_EXPECT_TRUE(std::isfinite(total) && total >= lap1 + lap2 - 1e-6);

    const utils::SteadyTimePoint t1 = std::chrono::steady_clock::now();
    const utils::SteadyTimePoint t0 = t1 - std::chrono::milliseconds(5);
    VSLAM_EXPECT_NEAR(utils::elapsed_ms(t0, t1), 5.0, 1e-6);
    VSLAM_EXPECT_NEAR(utils::elapsed_ms(t1, t0), 0.0, 1e-12);
}

void test_pipeline_latency_monitor_stages_solves_and_overruns() {
    pipeline::PipelineLatencyMonitor monitor(3);
    VSLAM_EXPECT_EQ(monitor.window_capacity(), size_t{3});
    VSLAM_EXPECT_EQ(monitor.summary().total_frames, uint64_t{0});

    // Frame 1: solve frame that overruns 33.3 ms budget.
    monitor.record(
        utils::FrameIndex{1},
        pipeline::FrameTimings{
            .detection_ms = 10.0,
            .tracking_ms = 1.0,
            .odometry_ms = 0.5,
            .map_association_ms = 3.0,
            .optimization_ms = 8.0,
            .planning_ms = 1.0,
            .pipeline_ms = 40.0,
            .frame_budget_ms = 33.3,
            .optimized_this_frame = true,
            .reconstructed_track_this_frame = true
        }
    );
    // Frame 2: non-solve, skipped planning, within budget.
    monitor.record(
        utils::FrameIndex{2},
        pipeline::FrameTimings{
            .detection_ms = 8.0,
            .tracking_ms = 2.0,
            .odometry_ms = 0.5,
            .map_association_ms = 1.0,
            .optimization_ms = 0.05,
            .planning_ms = 0.0,
            .pipeline_ms = 12.0,
            .frame_budget_ms = 33.3,
            .optimized_this_frame = false,
            .reconstructed_track_this_frame = false
        }
    );
    // Frame 3: non-solve, within budget.
    monitor.record(
        utils::FrameIndex{3},
        pipeline::FrameTimings{
            .detection_ms = 9.0,
            .tracking_ms = 1.5,
            .odometry_ms = 0.4,
            .map_association_ms = 2.5,
            .optimization_ms = 0.05,
            .planning_ms = 0.8,
            .pipeline_ms = 15.0,
            .frame_budget_ms = 33.3,
            .optimized_this_frame = false,
            .reconstructed_track_this_frame = true
        }
    );
    // Frame 4: solve frame within budget; evicts Frame 1's overrun from the 3-frame rolling window.
    monitor.record(
        utils::FrameIndex{4},
        pipeline::FrameTimings{
            .detection_ms = 7.0,
            .tracking_ms = 0.5,
            .odometry_ms = 0.3,
            .map_association_ms = 0.5,
            .optimization_ms = 6.0,
            .planning_ms = 0.5,
            .pipeline_ms = 16.0,
            .frame_budget_ms = 33.3,
            .optimized_this_frame = true,
            .reconstructed_track_this_frame = true
        }
    );

    const pipeline::PipelineLatencySummary s = monitor.summary();
    VSLAM_EXPECT_EQ(s.total_frames, uint64_t{4});
    VSLAM_EXPECT_EQ(s.window_frames, size_t{3});
    VSLAM_EXPECT_EQ(s.window_overrun_count, uint64_t{0});
    VSLAM_EXPECT_EQ(s.total_overrun_count, uint64_t{1});
    VSLAM_EXPECT_NEAR(s.total_overrun_ratio(), 0.25, 1e-12);
    VSLAM_EXPECT_NEAR(s.window_overrun_ratio(), 0.0, 1e-12);

    // Combined association window holds frames {2, 3, 4}: {3.0, 4.0, 1.0}.
    VSLAM_EXPECT_NEAR(s.association.latest_ms, 1.0, 1e-12);
    VSLAM_EXPECT_NEAR(s.association.window_mean_ms, 8.0 / 3.0, 1e-12);
    VSLAM_EXPECT_NEAR(s.association.p50_ms, 3.0, 1e-12);
    VSLAM_EXPECT_NEAR(s.association.window_max_ms, 4.0, 1e-12);

    // Optimization solve stats exclude non-solve frames {2, 3}.
    VSLAM_EXPECT_EQ(s.optimization_solve.total_samples, uint64_t{2});
    VSLAM_EXPECT_EQ(s.optimization_all.total_samples, uint64_t{4});
    VSLAM_EXPECT_NEAR(s.optimization_solve.window_mean_ms, 7.0, 1e-12);
    VSLAM_EXPECT_NEAR(s.optimization_solve.latest_ms, 6.0, 1e-12);
    VSLAM_EXPECT_NEAR(s.optimization_solve.run_max_ms, 8.0, 1e-12);

    // Stage frame IDs and effective FPS.
    VSLAM_EXPECT_EQ(s.latest_frame_index.value, uint64_t{4});
    VSLAM_EXPECT_EQ(s.latest_optimized_frame_index.value, uint64_t{4});
    VSLAM_EXPECT_EQ(s.latest_planned_frame_index.value, uint64_t{4});
    VSLAM_EXPECT_NEAR(s.end_to_end.window_mean_ms, (12.0 + 15.0 + 16.0) / 3.0, 1e-12);
    VSLAM_EXPECT_NEAR(s.effective_fps(), 1000.0 / ((12.0 + 15.0 + 16.0) / 3.0), 1e-9);
    VSLAM_EXPECT_NEAR(s.latest_budget_utilization(), 16.0 / 33.3, 1e-12);

    monitor.reset();
    const pipeline::PipelineLatencySummary cleared = monitor.summary();
    VSLAM_EXPECT_EQ(cleared.total_frames, uint64_t{0});
    VSLAM_EXPECT_EQ(cleared.total_overrun_count, uint64_t{0});
    VSLAM_EXPECT_EQ(cleared.latest_frame_index.value, uint64_t{0});
    VSLAM_EXPECT_EQ(cleared.latest_optimized_frame_index.value, uint64_t{0});
}

void test_vslam_pipeline_and_snapshot_builder_latency_integration() {
    const camera::CameraCalibration cal = make_test_calibration();
    const perception::RoiConfig roi{};
    pipeline::VslamPipelineConfig cfg{};
    cfg.latency_window_frames = 16;

    pipeline::VslamPipeline vslam =
        pipeline::VslamPipeline::create_without_detector(cal, roi, cfg);
    pipeline::UiSnapshotBuilder snapshot_builder;

    const utils::Duration dt = utils::duration(1.0 / 30.0);
    const double expected_budget_ms = 1000.0 / 30.0;
    uint64_t expected_solves = 0;
    pipeline::PipelineStepResult last_step{};

    for (uint64_t f = 1; f <= 6; ++f) {
        const double advance_m = 0.25 * static_cast<double>(f - 1);
        const std::vector<camera::LocalConeObservation> obs = {
            make_local_obs(10 * f + 1, utils::ConeColor::Blue, 6.0 - advance_m, 2.0),
            make_local_obs(10 * f + 2, utils::ConeColor::Yellow, 6.0 - advance_m, -2.0),
            make_local_obs(10 * f + 3, utils::ConeColor::Blue, 11.0 - advance_m, 2.0),
            make_local_obs(10 * f + 4, utils::ConeColor::Yellow, 11.0 - advance_m, -2.0)
        };

        last_step = vslam.step_with_observations(obs, utils::FrameIndex{f}, dt, true);
        if (last_step.slam.diagnostics.optimized_this_frame) {
            ++expected_solves;
        }

        const pipeline::FrameTimings& t = last_step.timings;
        VSLAM_EXPECT_NEAR(t.detection_ms, 0.0, 1e-12);
        VSLAM_EXPECT_TRUE(std::isfinite(t.tracking_ms) && t.tracking_ms >= 0.0);
        VSLAM_EXPECT_TRUE(std::isfinite(t.odometry_ms) && t.odometry_ms >= 0.0);
        VSLAM_EXPECT_TRUE(std::isfinite(t.map_association_ms) && t.map_association_ms >= 0.0);
        VSLAM_EXPECT_TRUE(std::isfinite(t.optimization_ms) && t.optimization_ms >= 0.0);
        VSLAM_EXPECT_TRUE(std::isfinite(t.planning_ms) && t.planning_ms >= 0.0);
        VSLAM_EXPECT_NEAR(t.frame_budget_ms, expected_budget_ms, 1e-9);
        VSLAM_EXPECT_TRUE(t.optimized_this_frame == last_step.slam.diagnostics.optimized_this_frame);

        const double stage_sum =
            t.detection_ms + t.association_ms() + t.odometry_ms + t.optimization_ms + t.planning_ms;
        VSLAM_EXPECT_TRUE(t.pipeline_ms >= stage_sum - 1e-3);
    }

    const pipeline::PipelineLatencySummary summary = vslam.latency_summary();
    VSLAM_EXPECT_EQ(summary.total_frames, uint64_t{6});
    VSLAM_EXPECT_EQ(summary.window_frames, size_t{6});
    VSLAM_EXPECT_EQ(summary.latest_frame_index.value, uint64_t{6});
    VSLAM_EXPECT_EQ(summary.optimization_solve.total_samples, expected_solves);
    VSLAM_EXPECT_EQ(summary.optimization_all.total_samples, uint64_t{6});
    VSLAM_EXPECT_EQ(summary.end_to_end.total_samples, uint64_t{6});
    VSLAM_EXPECT_NEAR(summary.latest_frame_budget_ms, expected_budget_ms, 1e-9);

    const cv::Mat dummy_bgr(16, 16, CV_8UC3, cv::Scalar(10, 20, 30));
    const utils::SteadyTimePoint capture_t =
        std::chrono::steady_clock::now() - std::chrono::milliseconds(2);
    auto [vision_snap, slam_snap] = snapshot_builder.build(
        dummy_bgr,
        dummy_bgr.clone(),
        capture_t,
        1.25,
        last_step,
        vslam,
        2
    );

    VSLAM_EXPECT_TRUE(vision_snap != nullptr && slam_snap != nullptr);
    VSLAM_EXPECT_TRUE(vision_snap->has_capture_timestamp);
    VSLAM_EXPECT_TRUE(vision_snap->worker_end_to_end_ms >= 1.5);
    VSLAM_EXPECT_EQ(slam_snap->latency.total_frames, uint64_t{6});
    VSLAM_EXPECT_EQ(slam_snap->latency.optimization_solve.total_samples, expected_solves);
    VSLAM_EXPECT_TRUE(slam_snap->latency.overlay_and_snapshot_ms >= 1.25);
    VSLAM_EXPECT_NEAR(slam_snap->latency.frame_budget_ms, expected_budget_ms, 1e-9);

    vslam.reset();
    VSLAM_EXPECT_EQ(vslam.latency_summary().total_frames, uint64_t{0});
}

} // namespace

int main() {
    test_rolling_latency_window_exact_stats_and_eviction();
    test_stage_clock_monotonic_and_non_negative();
    test_pipeline_latency_monitor_stages_solves_and_overruns();
    test_vslam_pipeline_and_snapshot_builder_latency_integration();
    if (test_harness::failure_count() > 0) {
        std::println(
            stderr,
            "latency_monitor_test: {} check(s) failed.",
            test_harness::failure_count()
        );
        return 1;
    }
    std::println("latency_monitor_test: all checks passed.");
    return 0;
}
