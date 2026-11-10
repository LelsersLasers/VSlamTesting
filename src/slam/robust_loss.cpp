#include "slam/robust_loss.hpp"

#include <algorithm>
#include <cmath>

namespace slam {

RobustLossEval TrivialLoss::evaluate(double squared_norm) const noexcept {
    const double s = std::max(0.0, squared_norm);
    return RobustLossEval{
        .rho = s,
        .first_deriv = 1.0
    };
}

HuberLoss::HuberLoss(double scale) noexcept
    : scale_(std::max(1.0e-6, scale)) {}

RobustLossEval HuberLoss::evaluate(double squared_norm) const noexcept {
    const double s = std::max(0.0, squared_norm);
    const double k = this->scale_;
    const double k_sq = k * k;
    if (s <= k_sq) {
        return RobustLossEval{
            .rho = s,
            .first_deriv = 1.0
        };
    }

    const double r = std::sqrt(s);
    return RobustLossEval{
        .rho = 2.0 * k * r - k_sq,
        .first_deriv = k / r
    };
}

CauchyLoss::CauchyLoss(double scale) noexcept
    : scale_(std::max(1.0e-6, scale)) {}

RobustLossEval CauchyLoss::evaluate(double squared_norm) const noexcept {
    const double s = std::max(0.0, squared_norm);
    const double k_sq = this->scale_ * this->scale_;
    const double ratio = s / k_sq;
    return RobustLossEval{
        .rho = k_sq * std::log1p(ratio),
        .first_deriv = 1.0 / (1.0 + ratio)
    };
}

} // namespace slam
