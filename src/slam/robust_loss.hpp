#pragma once

namespace slam {

// Evaluation of a scalar M-estimator loss $\rho(s)$ and its derivatives at squared Mahalanobis norm $s = \|\mathbf{e}\|_2^2$.
struct RobustLossEval {
    double rho{0.0};
    double first_deriv{1.0};
    double second_deriv{0.0};
};

// Generic robust loss interface mapping squared whitened residual norm $s \ge 0$ to $\rho(s)$ and IRLS weight $\rho'(s)$.
class RobustLoss {
public:
    virtual ~RobustLoss() = default;

    [[nodiscard]] virtual RobustLossEval evaluate(double squared_norm) const noexcept = 0;
};

// Standard quadratic (L2) loss: $\rho(s) = s$, $\rho'(s) = 1$, $\rho''(s) = 0$.
class TrivialLoss final : public RobustLoss {
public:
    [[nodiscard]] RobustLossEval evaluate(double squared_norm) const noexcept override;
};

// Huber M-estimator loss transitioning from quadratic to linear at Mahalanobis threshold $k > 0$:
// $$ \rho(s) = \begin{cases} s, & \sqrt{s} \le k \\ 2k\sqrt{s} - k^2, & \sqrt{s} > k \end{cases} $$
class HuberLoss final : public RobustLoss {
public:
    explicit HuberLoss(double scale) noexcept;

    [[nodiscard]] RobustLossEval evaluate(double squared_norm) const noexcept override;

    [[nodiscard]] double scale() const noexcept {
        return this->scale_;
    }

private:
    double scale_{1.0};
};

// Cauchy (Lorentzian) redescending robust loss suppressing gross association outliers:
// $$ \rho(s) = k^2 \ln\!\left(1 + \frac{s}{k^2}\right), \quad \rho'(s) = \frac{1}{1 + s / k^2} $$
class CauchyLoss final : public RobustLoss {
public:
    explicit CauchyLoss(double scale) noexcept;

    [[nodiscard]] RobustLossEval evaluate(double squared_norm) const noexcept override;

    [[nodiscard]] double scale() const noexcept {
        return this->scale_;
    }

private:
    double scale_{1.0};
};

} // namespace slam
