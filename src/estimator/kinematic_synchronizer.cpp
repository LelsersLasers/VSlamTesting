#include "estimator/kinematic_synchronizer.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#include "geometry/frames.hpp"
#include "utils/quantities.hpp"
#include "utils/robust_math.hpp"

namespace estimator {

namespace {

// Computes signed forward arc displacement $\text{sign}(\Delta x)\,\|\Delta\mathbf{t}\|_2$ for a relative pose step.
[[nodiscard]] double signed_planar_displacement_m(const geometry::Pose2d& rel_pose) noexcept {
    const double dx_m = utils::siValue(rel_pose.x());
    const double sign = (dx_m >= 0.0) ? 1.0 : -1.0;
    return sign * utils::siValue(utils::norm(rel_pose.translation));
}

} // namespace

void synchronize_optimized_trajectory_kinematics(
    std::vector<odometry::TrajectoryNode>& opt_trajectory,
    const std::vector<odometry::TrajectoryNode>& raw_trajectory,
    const KinematicSyncConfig& config,
    size_t start_index
) noexcept {
    const size_t n = std::min(opt_trajectory.size(), raw_trajectory.size());
    if (n < 2) {
        return;
    }

    const size_t sync_start = std::max<size_t>(1, start_index);
    if (sync_start >= n) {
        return;
    }

    const size_t window_size = std::max<size_t>(1, config.window_frames);
    const size_t calc_start = (sync_start > window_size) ? (sync_start - window_size) : 1;

    struct StepVelocityCorrection {
        bool valid{false};
        double dt_s{0.0};
        double dv_mps{0.0};
        double dw_rads{0.0};
    };
    std::vector<StepVelocityCorrection> step_corrections(n - calc_start);

    const double max_step_dv_mps = utils::siValue(config.max_dv);
    const double max_step_dw_rads = utils::siValue(config.max_dw);
    const double min_sync_dt_s = utils::siValue(config.min_dt);
    const double max_sync_dt_s = utils::siValue(config.max_dt);

    for (size_t k = calc_start; k < n; ++k) {
        const geometry::Pose2d opt_rel = geometry::Pose2d::between(
            opt_trajectory[k - 1].world_from_vehicle,
            opt_trajectory[k].world_from_vehicle
        );
        if (k >= sync_start) {
            opt_trajectory[k].relative_motion = opt_rel;
        }

        const double dt_s = utils::siValue(
            opt_trajectory[k].timestamp - opt_trajectory[k - 1].timestamp
        );
        if (!opt_trajectory[k].pose_observable ||
            opt_trajectory[k].odometry_chain_broken ||
            dt_s <= min_sync_dt_s || dt_s > max_sync_dt_s) {
            continue;
        }

        const geometry::Pose2d raw_rel = geometry::Pose2d::between(
            raw_trajectory[k - 1].world_from_vehicle,
            raw_trajectory[k].world_from_vehicle
        );
        const double opt_ds_m = signed_planar_displacement_m(opt_rel);
        const double raw_ds_m = signed_planar_displacement_m(raw_rel);
        const double raw_dv_mps = (opt_ds_m - raw_ds_m) / dt_s;
        const double raw_dw_rads =
            utils::siValue(geometry::wrap_angle(opt_rel.yaw - raw_rel.yaw)) / dt_s;

        step_corrections[k - calc_start] = StepVelocityCorrection{
            .valid = true,
            .dt_s = dt_s,
            .dv_mps = std::clamp(raw_dv_mps, -max_step_dv_mps, max_step_dv_mps),
            .dw_rads = std::clamp(raw_dw_rads, -max_step_dw_rads, max_step_dw_rads)
        };
    }

    const double huber_dv_mps = utils::siValue(config.huber_dv);
    const double huber_dw_rads = utils::siValue(config.huber_dw);

    for (size_t k = sync_start; k < n; ++k) {
        if (!step_corrections[k - calc_start].valid) {
            continue;
        }

        const size_t win_start = (k >= window_size) ? (k + 1 - window_size) : 1;
        double sum_wv = 0.0;
        double sum_wv_dv = 0.0;
        double sum_ww = 0.0;
        double sum_ww_dw = 0.0;

        for (size_t j = win_start; j <= k; ++j) {
            const StepVelocityCorrection& corr = step_corrections[j - calc_start];
            if (!corr.valid) {
                continue;
            }
            const double w_v = corr.dt_s * utils::huber_weight(std::abs(corr.dv_mps), huber_dv_mps);
            sum_wv += w_v;
            sum_wv_dv += w_v * corr.dv_mps;

            const double w_w = corr.dt_s * utils::huber_weight(std::abs(corr.dw_rads), huber_dw_rads);
            sum_ww += w_w;
            sum_ww_dw += w_w * corr.dw_rads;
        }

        const double mean_dv_mps = (sum_wv > 1.0e-9) ? (sum_wv_dv / sum_wv) : 0.0;
        const double mean_dw_rads = (sum_ww > 1.0e-9) ? (sum_ww_dw / sum_ww) : 0.0;

        opt_trajectory[k].instantaneous_speed = utils::speed(std::max(
            0.0,
            utils::siValue(raw_trajectory[k].instantaneous_speed) + mean_dv_mps
        ));
        opt_trajectory[k].smoothed_speed = utils::speed(std::max(
            0.0,
            utils::siValue(raw_trajectory[k].smoothed_speed) + mean_dv_mps
        ));
        opt_trajectory[k].instantaneous_yaw_rate = utils::angularSpeed(
            utils::siValue(raw_trajectory[k].instantaneous_yaw_rate) + mean_dw_rads
        );
        opt_trajectory[k].smoothed_yaw_rate = utils::angularSpeed(
            utils::siValue(raw_trajectory[k].smoothed_yaw_rate) + mean_dw_rads
        );
    }
}

} // namespace estimator
