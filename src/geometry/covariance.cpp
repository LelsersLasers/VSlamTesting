#include "geometry/covariance.hpp"

#include <algorithm>
#include <cmath>

#include <Eigen/Eigenvalues>

namespace geometry {

double max_eigenvalue_2x2(const Eigen::Matrix2d& mat) noexcept {
    if (!mat.allFinite()) {
        return 0.0;
    }
    const double sym_off = 0.5 * (mat(0, 1) + mat(1, 0));
    const double half_trace = 0.5 * (mat(0, 0) + mat(1, 1));
    const double half_diff = 0.5 * (mat(0, 0) - mat(1, 1));
    return half_trace + std::hypot(half_diff, sym_off);
}

Eigen::Matrix2d invert_2x2_spd(
    const Eigen::Matrix2d& mat,
    double min_diag
) noexcept {
    if (!mat.allFinite()) {
        return Eigen::Matrix2d::Zero();
    }
    const double safe_min_diag = std::max(1.0e-12, min_diag);
    const Eigen::Matrix2d sym = 0.5 * (mat + mat.transpose());
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> solver(sym);
    if (solver.info() != Eigen::Success) {
        return Eigen::Matrix2d::Zero();
    }

    Eigen::Vector2d evals = solver.eigenvalues();
    evals(0) = std::max(evals(0), safe_min_diag);
    evals(1) = std::max(evals(1), safe_min_diag);

    const Eigen::Vector2d inv_evals(1.0 / evals(0), 1.0 / evals(1));
    const Eigen::Matrix2d& evecs = solver.eigenvectors();
    return (evecs * inv_evals.asDiagonal() * evecs.transpose()).eval();
}

std::optional<double> mahalanobis_distance_2d(
    const Eigen::Vector2d& residual_m,
    const Eigen::Matrix2d& cov_m2
) noexcept {
    if (!residual_m.allFinite() || !cov_m2.allFinite()) {
        return std::nullopt;
    }
    const Eigen::Matrix2d sym = 0.5 * (cov_m2 + cov_m2.transpose());
    const double det = sym(0, 0) * sym(1, 1) - sym(0, 1) * sym(1, 0);
    if (!std::isfinite(det) || det <= 1.0e-12 || sym(0, 0) <= 0.0 || sym(1, 1) <= 0.0) {
        return std::nullopt;
    }

    Eigen::Matrix2d cov_inv;
    cov_inv(0, 0) =  sym(1, 1) / det;
    cov_inv(1, 1) =  sym(0, 0) / det;
    cov_inv(0, 1) = -sym(0, 1) / det;
    cov_inv(1, 0) = -sym(0, 1) / det;

    const double d2 = residual_m.transpose() * cov_inv * residual_m;
    if (!std::isfinite(d2)) {
        return std::nullopt;
    }
    return std::sqrt(std::max(0.0, d2));
}

Eigen::Matrix2d condition_covariance_2d(
    const Eigen::Matrix2d& raw_cov_m2,
    utils::Length min_positional_sigma,
    double cross_axis_variance_fraction
) noexcept {
    const double min_sigma_m = std::max(0.0, utils::siValue(min_positional_sigma));
    const double min_var_m2 = min_sigma_m * min_sigma_m;
    if (!raw_cov_m2.allFinite()) {
        return std::max(1.0e-6, min_var_m2) * Eigen::Matrix2d::Identity();
    }

    const Eigen::Matrix2d sym = 0.5 * (raw_cov_m2 + raw_cov_m2.transpose());
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> solver(sym);
    if (solver.info() != Eigen::Success) {
        return sym;
    }

    const double cross_fraction = std::clamp(cross_axis_variance_fraction, 0.0, 1.0);

    Eigen::Vector2d evals = solver.eigenvalues();
    evals(1) = std::max(evals(1), min_var_m2);
    evals(0) = std::max({evals(0), cross_fraction * evals(1), min_var_m2});

    const Eigen::Matrix2d& evecs = solver.eigenvectors();
    return (evecs * evals.asDiagonal() * evecs.transpose()).eval();
}

Eigen::Matrix2d decouple_vehicle_ray_covariance(
    const Eigen::Matrix2d& raw_cov_m2,
    utils::Length longitudinal_sigma_floor,
    utils::Length lateral_sigma_floor,
    double uncorrelated_radial_lateral_weight
) noexcept {
    const double floor_x_m = std::max(0.0, utils::siValue(longitudinal_sigma_floor));
    const double floor_y_m = std::max(0.0, utils::siValue(lateral_sigma_floor));
    if (!raw_cov_m2.allFinite()) {
        Eigen::Matrix2d fallback = Eigen::Matrix2d::Zero();
        fallback(0, 0) = std::max(1.0e-6, floor_x_m * floor_x_m);
        fallback(1, 1) = std::max(1.0e-6, floor_y_m * floor_y_m);
        return fallback;
    }

    const Eigen::Matrix2d sym = 0.5 * (raw_cov_m2 + raw_cov_m2.transpose());
    const double var_x_raw = std::max(1.0e-9, sym(0, 0));
    const double cond_var_y = std::max(
        1.0e-6,
        sym(1, 1) - (sym(0, 1) * sym(0, 1)) / var_x_raw
    );
    const double radial_var_y = std::max(0.0, sym(1, 1) - cond_var_y);
    const double radial_weight = std::max(0.0, uncorrelated_radial_lateral_weight);

    Eigen::Matrix2d decoupled = Eigen::Matrix2d::Zero();
    decoupled(0, 0) = std::max(1.0e-6, sym(0, 0) + floor_x_m * floor_x_m);
    decoupled(1, 1) = std::max(
        1.0e-6,
        cond_var_y + radial_weight * radial_var_y + floor_y_m * floor_y_m
    );
    return decoupled;
}

} // namespace geometry
