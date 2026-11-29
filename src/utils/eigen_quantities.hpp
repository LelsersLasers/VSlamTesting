#pragma once

#include <concepts>
#include <cstdint>
#include <iterator>

#include <Eigen/Core>
#include <mp-units/framework.h>
#include <mp-units/framework/quantity.h>

namespace Eigen {

// Returns the Euclidean / Frobenius norm $\|M\|_F = \sqrt{\sum_{i,j} M_{ij}^2}$ for mp-units ADL.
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

// Returns the Euclidean norm $\|\mathbf{v}\|_2 = \sqrt{\sum_i v_i^2}$ with its physical unit preserved.
template <mp_units::Quantity Q>
[[nodiscard]] auto norm(const Q& vector) {
    return vector.numerical_value_in(Q::unit).norm() * Q::unit;
}

// Returns the Euclidean distance $\|\mathbf{a} - \mathbf{b}\|_2$ between two vector quantities of the same unit.
template <mp_units::Quantity Q>
[[nodiscard]] auto distance(const Q& a, const Q& b) {
    return (a.numerical_value_in(Q::unit) - b.numerical_value_in(Q::unit)).norm() * Q::unit;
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
    requires (Q::rep::RowsAtCompileTime >= 3 || Q::rep::RowsAtCompileTime == Eigen::Dynamic)
[[nodiscard]] auto z(const Q& vector) {
    return component(vector, 2);
}

// Constructs a 2D Eigen vector quantity from two scalar quantities in the unit of x_val.
template <mp_units::Quantity S, mp_units::Quantity T>
    requires std::convertible_to<T, S>
[[nodiscard]] auto vector2(const S& x_val, const T& y_val) {
    return Eigen::Vector2d{
        x_val.numerical_value_in(S::unit),
        y_val.numerical_value_in(S::unit)
    } * S::unit;
}

} // namespace utils
