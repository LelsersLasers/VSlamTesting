#pragma once

#include <type_traits>
#include <utility>

#include <mp-units/math.h>
#include <mp-units/systems/si.h>

#include "utils/eigen_quantities.hpp"

namespace utils {

// Scalar SI physical quantity aliases.
using Length              = mp_units::quantity<mp_units::si::metre, double>;
using Duration            = mp_units::quantity<mp_units::si::second, double>;
using Mass                = mp_units::quantity<mp_units::si::kilogram, double>;
using Angle               = mp_units::quantity<mp_units::si::radian, double>;
using DegAngle            = mp_units::quantity<mp_units::si::degree, double>;
using Speed               = mp_units::quantity<Length::unit / Duration::unit, double>;
using Acceleration        = mp_units::quantity<Speed::unit / Duration::unit, double>;
using Force               = mp_units::quantity<mp_units::si::newton, double>;
using Moment              = mp_units::quantity<Force::unit * Length::unit, double>;
using AngularSpeed        = mp_units::quantity<Angle::unit / Duration::unit, double>;
using AngularAcceleration = mp_units::quantity<AngularSpeed::unit / Duration::unit, double>;
using Area                = mp_units::quantity<Length::unit * Length::unit, double>;
using Inertia             = mp_units::quantity<Mass::unit * Area::unit, double>;
using Density             = mp_units::quantity<Mass::unit / (Area::unit * Length::unit), double>;
using Stiffness           = mp_units::quantity<Force::unit / Length::unit, double>;
using Damping             = mp_units::quantity<Force::unit / Speed::unit, double>;

// Eigen vector and matrix SI physical quantity aliases.
using Position2d            = mp_units::quantity<Length::unit, Eigen::Vector2d>;
using Displacement2d        = Position2d;
using Covariance2d          = mp_units::quantity<Area::unit, Eigen::Matrix2d>;
using Position3d            = mp_units::quantity<Length::unit, Eigen::Vector3d>;
using Displacement3d        = Position3d;
using Velocity3d            = mp_units::quantity<Speed::unit, Eigen::Vector3d>;
using Acceleration3d        = mp_units::quantity<Acceleration::unit, Eigen::Vector3d>;
using Force3d               = mp_units::quantity<Force::unit, Eigen::Vector3d>;
using Moment3d              = mp_units::quantity<Moment::unit, Eigen::Vector3d>;
using AngularVelocity3d     = mp_units::quantity<AngularSpeed::unit, Eigen::Vector3d>;
using AngularAcceleration3d = mp_units::quantity<AngularAcceleration::unit, Eigen::Vector3d>;
using Inertia3d             = mp_units::quantity<Inertia::unit, Eigen::Matrix3d>;
using Force2d               = mp_units::quantity<Force::unit, Eigen::Vector2d>;

// Generic factory functor constructing a quantity Q from raw SI numerical arguments.
template <typename Q>
inline constexpr auto fromSI = []<typename... Args>(
    Args&&... args
) -> Q {
    using Rep = typename Q::rep;

    if constexpr (std::is_arithmetic_v<Rep>) {
        static_assert(sizeof...(Args) == 1);
        const Rep value = (static_cast<Rep>(std::forward<Args>(args)), ...);
        return value * Q::reference;
    } else {
        const Rep value{std::forward<Args>(args)...};
        return value * Q::reference;
    }
};

// Factory aliases for constructing SI quantities from numerical values.
inline constexpr auto length              = fromSI<Length>;
inline constexpr auto duration            = fromSI<Duration>;
inline constexpr auto mass                = fromSI<Mass>;
inline constexpr auto speed               = fromSI<Speed>;
inline constexpr auto acceleration        = fromSI<Acceleration>;
inline constexpr auto force               = fromSI<Force>;
inline constexpr auto moment              = fromSI<Moment>;
inline constexpr auto angle               = fromSI<Angle>;
inline constexpr auto degAngle            = fromSI<DegAngle>;
inline constexpr auto angularSpeed        = fromSI<AngularSpeed>;
inline constexpr auto angularAcceleration = fromSI<AngularAcceleration>;
inline constexpr auto inertia             = fromSI<Inertia>;
inline constexpr auto area                = fromSI<Area>;
inline constexpr auto density             = fromSI<Density>;
inline constexpr auto stiffness           = fromSI<Stiffness>;
inline constexpr auto damping             = fromSI<Damping>;
inline constexpr auto pos2d               = fromSI<Position2d>;
inline constexpr auto displacement2d      = fromSI<Displacement2d>;
inline constexpr auto cov2d               = fromSI<Covariance2d>;
inline constexpr auto pos3d               = fromSI<Position3d>;
inline constexpr auto displacement3d      = fromSI<Displacement3d>;
inline constexpr auto vel3d               = fromSI<Velocity3d>;
inline constexpr auto accel3d             = fromSI<Acceleration3d>;
inline constexpr auto force3d             = fromSI<Force3d>;
inline constexpr auto moment3d            = fromSI<Moment3d>;
inline constexpr auto angularVel3d        = fromSI<AngularVelocity3d>;
inline constexpr auto angularAccel3d      = fromSI<AngularAcceleration3d>;
inline constexpr auto inertia3d           = fromSI<Inertia3d>;

// Extracts the underlying numerical representation in the quantity's SI unit.
template <mp_units::Quantity Q>
[[nodiscard]] constexpr auto siValue(const Q& q) {
    return q.numerical_value_in(Q::unit);
}

} // namespace utils
