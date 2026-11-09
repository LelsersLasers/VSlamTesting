#pragma once

#include <concepts>
#include <cstdint>
#include <iterator>
#include <type_traits>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <mp-units/framework.h>
#include <mp-units/framework/quantity.h>

namespace Eigen {

// Returns the Euclidean / Frobenius norm of an Eigen matrix for mp-units Vector concept ADL.
template <typename Scalar, int32_t Rows, int32_t Cols, int32_t Options, int32_t MaxRows, int32_t MaxCols>
[[nodiscard]] Scalar magnitude(
    const Eigen::Matrix<Scalar, Rows, Cols, Options, MaxRows, MaxCols>& mat
) {
    return mat.norm();
}

} // namespace Eigen

namespace std {

// Exposes Scalar as the value_type of Eigen::Matrix for mp-units value_type_t extraction.
template <typename Scalar, int32_t Rows, int32_t Cols, int32_t Options, int32_t MaxRows, int32_t MaxCols>
struct indirectly_readable_traits<Eigen::Matrix<Scalar, Rows, Cols, Options, MaxRows, MaxCols>> {
    using value_type = Scalar;
};

// Resolves Eigen expression templates to their concrete PlainObject type for std::common_with.
template <typename Derived, typename Plain>
    requires (
        std::derived_from<std::remove_cvref_t<Derived>, Eigen::MatrixBase<std::remove_cvref_t<Derived>>> &&
        !std::same_as<std::remove_cvref_t<Derived>, std::remove_cvref_t<Plain>> &&
        std::same_as<typename std::remove_cvref_t<Derived>::PlainObject, std::remove_cvref_t<Plain>>
    )
struct common_type<Derived, Plain> {
    using type = std::remove_cvref_t<Plain>;
};

// Symmetric specialization resolving (Plain, EigenExpression) to Plain.
template <typename Plain, typename Derived>
    requires (
        std::derived_from<std::remove_cvref_t<Derived>, Eigen::MatrixBase<std::remove_cvref_t<Derived>>> &&
        !std::same_as<std::remove_cvref_t<Derived>, std::remove_cvref_t<Plain>> &&
        std::same_as<typename std::remove_cvref_t<Derived>::PlainObject, std::remove_cvref_t<Plain>>
    )
struct common_type<Plain, Derived> {
    using type = std::remove_cvref_t<Plain>;
};

} // namespace std

namespace mp_units {

// Specializes representation_values::zero() for fixed-size Eigen matrices and vectors.
template <typename Scalar, int32_t Rows, int32_t Cols, int32_t Options, int32_t MaxRows, int32_t MaxCols>
    requires (Rows != Eigen::Dynamic && Cols != Eigen::Dynamic)
struct representation_values<Eigen::Matrix<Scalar, Rows, Cols, Options, MaxRows, MaxCols>> {
    using Rep = Eigen::Matrix<Scalar, Rows, Cols, Options, MaxRows, MaxCols>;

    // Returns a zero-initialized fixed-size Eigen matrix or vector.
    static Rep zero() noexcept {
        return Rep::Zero();
    }
};

} // namespace mp_units

namespace utils {

// Rotates a 3D physical vector quantity by a unit quaternion while preserving its unit.
template <mp_units::Quantity Q>
[[nodiscard]] auto rotate(const Eigen::Quaterniond& rotation, const Q& vector) {
    return (rotation * vector.numerical_value_in(Q::unit)).eval() * Q::reference;
}

// Rotates a 3D physical vector quantity by a 3x3 rotation matrix while preserving its unit.
template <mp_units::Quantity Q>
[[nodiscard]] auto rotate(const Eigen::Matrix3d& rotation, const Q& vector) {
    return (rotation * vector.numerical_value_in(Q::unit)).eval() * Q::reference;
}

// Returns the Euclidean / Frobenius norm of an Eigen vector or matrix quantity with its unit.
template <mp_units::Quantity Q>
[[nodiscard]] auto norm(const Q& vector) {
    return vector.numerical_value_in(Q::unit).norm() * Q::unit;
}

// Computes the 3D cross product of two physical vector quantities and multiplies their units.
template <mp_units::Quantity A, mp_units::Quantity B>
[[nodiscard]] auto cross(const A& a, const B& b) {
    return a.numerical_value_in(A::unit).cross(b.numerical_value_in(B::unit)).eval() *
        (A::unit * B::unit);
}

// Extracts a scalar component at index from an Eigen vector quantity with its unit preserved.
template <mp_units::Quantity Q>
[[nodiscard]] auto component(const Q& vector, Eigen::Index index) {
    return vector.numerical_value_in(Q::unit)[index] * Q::unit;
}

// Extracts the X (index 0) scalar quantity from a vector quantity.
template <mp_units::Quantity Q>
[[nodiscard]] auto x(const Q& vector) {
    return component(vector, 0);
}

// Extracts the Y (index 1) scalar quantity from a vector quantity.
template <mp_units::Quantity Q>
[[nodiscard]] auto y(const Q& vector) {
    return component(vector, 1);
}

// Extracts the Z (index 2) scalar quantity from a 3D vector quantity.
template <mp_units::Quantity Q>
[[nodiscard]] auto z(const Q& vector) {
    return component(vector, 2);
}

// Projects a 3D vector quantity onto the XY plane by zeroing its Z component.
template <mp_units::Quantity Q>
[[nodiscard]] auto planar(const Q& vector) {
    auto result = vector.numerical_value_in(Q::unit);
    result.z() = 0.0;
    return result * Q::reference;
}

// Constructs a 2D Eigen vector quantity from two scalar quantities of the same unit.
template <mp_units::Quantity S, mp_units::Quantity T>
[[nodiscard]] auto vector2(const S& x_val, const T& y_val) {
    return Eigen::Vector2d{
        x_val.numerical_value_in(S::unit),
        y_val.numerical_value_in(S::unit)
    } * S::unit;
}

// Constructs a 3D Eigen vector quantity from three scalar quantities of the same unit.
template <mp_units::Quantity S, mp_units::Quantity T, mp_units::Quantity U>
[[nodiscard]] auto vector3(const S& x_val, const T& y_val, const U& z_val) {
    return Eigen::Vector3d{
        x_val.numerical_value_in(S::unit),
        y_val.numerical_value_in(S::unit),
        z_val.numerical_value_in(S::unit)
    } * S::unit;
}

} // namespace utils
