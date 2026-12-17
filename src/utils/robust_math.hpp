#pragma once

#include <algorithm>
#include <cmath>

namespace utils {

// Returns the Huber IRLS weight $w(r) = 1$ for $|r| \le \delta$ and $\delta / |r|$ for $|r| > \delta$.
[[nodiscard]] inline double huber_weight(double residual_norm, double delta) noexcept {
    if (delta <= 0.0) {
        return 1.0;
    }
    const double abs_r = std::abs(residual_norm);
    return (abs_r <= delta) ? 1.0 : (delta / abs_r);
}

// Returns the scalar Huber loss $\rho(r) = \frac{1}{2} r^2$ for $|r| \le \delta$ and
// $\delta (|r| - \frac{1}{2}\delta)$ for $|r| > \delta$.
[[nodiscard]] inline double huber_loss(double residual_norm, double delta) noexcept {
    const double abs_r = std::abs(residual_norm);
    if (delta <= 0.0 || abs_r <= delta) {
        return 0.5 * abs_r * abs_r;
    }
    return delta * (abs_r - 0.5 * delta);
}

} // namespace utils
