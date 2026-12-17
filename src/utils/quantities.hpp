#pragma once

#include <concepts>
#include <type_traits>
#include <utility>

#include <mp-units/math.h>
#include <mp-units/systems/si.h>

#include "utils/eigen_quantities.hpp"

namespace utils {

// Scalar SI physical quantity aliases used across perception, mapping, and SLAM.
using Length       = mp_units::quantity<mp_units::si::metre, double>;
using Duration     = mp_units::quantity<mp_units::si::second, double>;
using Angle        = mp_units::quantity<mp_units::si::radian, double>;
using DegAngle     = mp_units::quantity<mp_units::si::degree, double>;
using Speed               = mp_units::quantity<Length::unit / Duration::unit, double>;
using Acceleration        = mp_units::quantity<Speed::unit / Duration::unit, double>;
using AngularSpeed        = mp_units::quantity<Angle::unit / Duration::unit, double>;
using AngularAcceleration = mp_units::quantity<AngularSpeed::unit / Duration::unit, double>;
using Area                = mp_units::quantity<Length::unit * Length::unit, double>;
using AngularVariance     = mp_units::quantity<Angle::unit * Angle::unit, double>;
using Curvature           = mp_units::quantity<mp_units::one / Length::unit, double>;

// Eigen vector and matrix SI physical quantity aliases.
using Position2d     = mp_units::quantity<Length::unit, Eigen::Vector2d>;
using Displacement2d = Position2d;
using Velocity2d     = mp_units::quantity<Speed::unit, Eigen::Vector2d>;
using Covariance2d   = mp_units::quantity<Area::unit, Eigen::Matrix2d>;
using Position3d     = mp_units::quantity<Length::unit, Eigen::Vector3d>;

// Generic factory functor constructing a quantity Q from raw numerical arguments in Q::reference.
template <typename Q>
inline constexpr auto fromSI = []<typename... Args>(
    Args&&... args
) -> Q {
    using Rep = typename Q::rep;
    return Rep(std::forward<Args>(args)...) * Q::reference;
};

// Factory aliases for constructing quantities from numerical values.
inline constexpr auto length              = fromSI<Length>;
inline constexpr auto duration            = fromSI<Duration>;
inline constexpr auto angle               = fromSI<Angle>;
inline constexpr auto degAngle            = fromSI<DegAngle>;
inline constexpr auto speed               = fromSI<Speed>;
inline constexpr auto acceleration        = fromSI<Acceleration>;
inline constexpr auto angularSpeed        = fromSI<AngularSpeed>;
inline constexpr auto angularAcceleration = fromSI<AngularAcceleration>;
inline constexpr auto area                = fromSI<Area>;
inline constexpr auto angularVariance     = fromSI<AngularVariance>;
inline constexpr auto curvature           = fromSI<Curvature>;
inline constexpr auto pos2d               = fromSI<Position2d>;
inline constexpr auto displacement2d      = fromSI<Displacement2d>;
inline constexpr auto vel2d               = fromSI<Velocity2d>;
inline constexpr auto cov2d               = fromSI<Covariance2d>;
inline constexpr auto pos3d               = fromSI<Position3d>;

// Extracts the numerical representation in coherent SI units ($\theta_{\text{rad}} = \theta_{\text{deg}} \frac{\pi}{180}$, etc.).
template <mp_units::Quantity Q>
[[nodiscard]] constexpr auto siValue(const Q& q) {
    using RawQ = std::remove_cvref_t<Q>;
    using Rep = typename RawQ::rep;
    if constexpr (std::convertible_to<RawQ, mp_units::quantity<mp_units::si::radian, Rep>>) {
        return q.numerical_value_in(mp_units::si::radian);
    } else if constexpr (std::convertible_to<
                             RawQ,
                             mp_units::quantity<mp_units::si::radian / mp_units::si::second, Rep>>) {
        return q.numerical_value_in(mp_units::si::radian / mp_units::si::second);
    } else if constexpr (std::convertible_to<
                             RawQ,
                             mp_units::quantity<
                                 mp_units::si::radian / (mp_units::si::second * mp_units::si::second),
                                 Rep>>) {
        return q.numerical_value_in(
            mp_units::si::radian / (mp_units::si::second * mp_units::si::second)
        );
    } else if constexpr (std::convertible_to<
                             RawQ,
                             mp_units::quantity<mp_units::si::radian * mp_units::si::radian, Rep>>) {
        return q.numerical_value_in(mp_units::si::radian * mp_units::si::radian);
    } else if constexpr (std::convertible_to<RawQ, mp_units::quantity<mp_units::si::second, Rep>>) {
        return q.numerical_value_in(mp_units::si::second);
    } else if constexpr (std::convertible_to<RawQ, mp_units::quantity<mp_units::si::metre, Rep>>) {
        return q.numerical_value_in(mp_units::si::metre);
    } else if constexpr (std::convertible_to<
                             RawQ,
                             mp_units::quantity<mp_units::si::metre / mp_units::si::second, Rep>>) {
        return q.numerical_value_in(mp_units::si::metre / mp_units::si::second);
    } else if constexpr (std::convertible_to<
                             RawQ,
                             mp_units::quantity<
                                 mp_units::si::metre / (mp_units::si::second * mp_units::si::second),
                                 Rep>>) {
        return q.numerical_value_in(
            mp_units::si::metre / (mp_units::si::second * mp_units::si::second)
        );
    } else if constexpr (std::convertible_to<
                             RawQ,
                             mp_units::quantity<mp_units::si::metre * mp_units::si::metre, Rep>>) {
        return q.numerical_value_in(mp_units::si::metre * mp_units::si::metre);
    } else if constexpr (std::convertible_to<
                             RawQ,
                             mp_units::quantity<mp_units::one / mp_units::si::metre, Rep>>) {
        return q.numerical_value_in(mp_units::one / mp_units::si::metre);
    } else {
        return q.numerical_value_in(Q::unit);
    }
}

// Extracts an angular quantity's numerical value in degrees ($\theta_{\text{deg}} = \theta_{\text{rad}} \frac{180}{\pi}$).
template <mp_units::Quantity Q>
[[nodiscard]] constexpr double degValue(const Q& q) {
    return q.numerical_value_in(mp_units::si::degree);
}

// Extracts an angular speed quantity's numerical value in degrees per second ($\omega_{\text{deg/s}} = \omega_{\text{rad/s}} \frac{180}{\pi}$).
template <mp_units::Quantity Q>
[[nodiscard]] constexpr double degPerSecValue(const Q& q) {
    return q.numerical_value_in(mp_units::si::degree / mp_units::si::second);
}

using mp_units::abs;

} // namespace utils
