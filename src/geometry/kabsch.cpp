#include "geometry/kabsch.hpp"

#include <cmath>

#include <Eigen/LU>
#include <Eigen/SVD>

namespace geometry {

utils::Length compute_rms_point_spread(
    std::span<const Eigen::Vector2d> points_m
) noexcept {
    if (points_m.size() < 2) {
        return utils::length(0.0);
    }

    Eigen::Vector2d centroid = Eigen::Vector2d::Zero();
    for (const Eigen::Vector2d& pt : points_m) {
        centroid += pt;
    }
    centroid /= static_cast<double>(points_m.size());

    double sum_sq = 0.0;
    for (const Eigen::Vector2d& pt : points_m) {
        sum_sq += (pt - centroid).squaredNorm();
    }
    return utils::length(std::sqrt(sum_sq / static_cast<double>(points_m.size())));
}

std::optional<Pose2d> solve_weighted_kabsch_se2(
    std::span<const Eigen::Vector2d> src_points_m,
    std::span<const Eigen::Vector2d> dst_points_m,
    std::span<const double> weights
) noexcept {
    const size_t n = src_points_m.size();
    if (n < 2 || dst_points_m.size() != n || (!weights.empty() && weights.size() != n)) {
        return std::nullopt;
    }

    double sum_w = 0.0;
    Eigen::Vector2d mean_src = Eigen::Vector2d::Zero();
    Eigen::Vector2d mean_dst = Eigen::Vector2d::Zero();
    for (size_t i = 0; i < n; ++i) {
        const double w = weights.empty() ? 1.0 : weights[i];
        if (!std::isfinite(w) || w <= 0.0) {
            continue;
        }
        sum_w += w;
        mean_src += w * src_points_m[i];
        mean_dst += w * dst_points_m[i];
    }
    if (!std::isfinite(sum_w) || sum_w <= 1.0e-12) {
        return std::nullopt;
    }
    mean_src /= sum_w;
    mean_dst /= sum_w;

    Eigen::Matrix2d cov_xy = Eigen::Matrix2d::Zero();
    for (size_t i = 0; i < n; ++i) {
        const double w = weights.empty() ? 1.0 : weights[i];
        if (!std::isfinite(w) || w <= 0.0) {
            continue;
        }
        const Eigen::Vector2d ds = src_points_m[i] - mean_src;
        const Eigen::Vector2d dd = dst_points_m[i] - mean_dst;
        cov_xy += w * (ds * dd.transpose());
    }
    if (!cov_xy.allFinite() || cov_xy.squaredNorm() <= 1.0e-15) {
        return std::nullopt;
    }

    const Eigen::JacobiSVD<Eigen::Matrix2d> svd(
        cov_xy,
        Eigen::ComputeFullU | Eigen::ComputeFullV
    );
    const Eigen::Matrix2d u_mat = svd.matrixU();
    const Eigen::Matrix2d v_mat = svd.matrixV();
    Eigen::Matrix2d d_mat = Eigen::Matrix2d::Identity();
    if ((v_mat * u_mat.transpose()).determinant() < 0.0) {
        d_mat(1, 1) = -1.0;
    }
    const Eigen::Matrix2d r_mat = v_mat * d_mat * u_mat.transpose();
    const double yaw_rad = std::atan2(r_mat(1, 0), r_mat(0, 0));
    const Eigen::Vector2d t_m = mean_dst - r_mat * mean_src;
    if (!std::isfinite(yaw_rad) || !t_m.allFinite()) {
        return std::nullopt;
    }

    return Pose2d{
        .translation = utils::pos2d(t_m),
        .yaw = wrap_angle(utils::angle(yaw_rad))
    };
}

} // namespace geometry
