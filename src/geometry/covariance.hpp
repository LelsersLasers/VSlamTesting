#pragma once

#include <optional>

#include <Eigen/Core>

#include "utils/quantities.hpp"

namespace geometry {

// Returns the largest eigenvalue of a symmetric $2 \times 2$ matrix in closed form.
[[nodiscard]] double max_eigenvalue_2x2(const Eigen::Matrix2d& mat) noexcept;

// Inverts a $2 \times 2$ symmetric positive-definite matrix with a diagonal regularization floor $\epsilon_{\min}$.
[[nodiscard]] Eigen::Matrix2d invert_2x2_spd(
    const Eigen::Matrix2d& mat,
    double min_diag = 1.0e-6
) noexcept;

// Computes the 2D Mahalanobis distance $d_M = \sqrt{\mathbf{r}^\top S^{-1} \mathbf{r}}$, or std::nullopt if $S$ is singular.
[[nodiscard]] std::optional<double> mahalanobis_distance_2d(
    const Eigen::Vector2d& residual_m,
    const Eigen::Matrix2d& cov_m2
) noexcept;

// Enforces a rotationally invariant cross-axis variance floor $\lambda_{\min} \ge \eta_{\text{cross}}\,\lambda_{\max}$
// and positional variance floor $\lambda \ge \sigma_{\min}^2$ in the $2 \times 2$ covariance eigenbasis.
[[nodiscard]] Eigen::Matrix2d condition_covariance_2d(
    const Eigen::Matrix2d& raw_cov_m2,
    utils::Length min_positional_sigma,
    double cross_axis_variance_fraction = 0.0
) noexcept;

// Decouples a vehicle-frame $2 \times 2$ ray-projected observation covariance into diagonal longitudinal and
// Schur-complement lateral bearing variances, stripping shared pitch-induced radial correlation.
[[nodiscard]] Eigen::Matrix2d decouple_vehicle_ray_covariance(
    const Eigen::Matrix2d& raw_cov_m2,
    utils::Length longitudinal_sigma_floor,
    utils::Length lateral_sigma_floor,
    double uncorrelated_radial_lateral_weight
) noexcept;

} // namespace geometry
