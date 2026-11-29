#include <cmath>
#include <limits>
#include <numbers>
#include <print>
#include <type_traits>

#include <Eigen/Core>
#include <Eigen/Eigenvalues>

#include "geometry/frames.hpp"
#include "utils/ids.hpp"
#include "utils/quantities.hpp"

namespace {

template <typename T>
concept HasZAccessor = requires(const T& v) { utils::z(v); };

bool check(bool cond, const char* msg) {
    if (!cond) {
        std::println(stderr, "FAIL: {}", msg);
        return false;
    }
    return true;
}

bool test_type_system_invariants() {
    bool ok = true;

    // PoseCovariance3d must not allow implicit conversion between frame tags or raw Eigen::Matrix3d.
    static_assert(!std::is_convertible_v<Eigen::Matrix3d, geometry::LocalPoseCovariance3d>);
    static_assert(!std::is_convertible_v<geometry::LocalPoseCovariance3d, Eigen::Matrix3d>);
    static_assert(!std::is_convertible_v<geometry::LocalPoseCovariance3d, geometry::WorldPoseCovariance3d>);
    static_assert(!std::is_convertible_v<geometry::WorldPoseCovariance3d, geometry::LocalPoseCovariance3d>);

    // siValue must convert non-coherent units (deg, deg/s, ms, km) to coherent SI units.
    const auto deg_per_s = 180.0 * (mp_units::si::degree / mp_units::si::second);
    ok &= check(
        std::abs(utils::siValue(deg_per_s) - std::numbers::pi) < 1.0e-12,
        "siValue(deg/s) should convert to rad/s"
    );
    const auto half_sec_ms = 500.0 * mp_units::si::milli<mp_units::si::second>;
    ok &= check(
        std::abs(utils::siValue(half_sec_ms) - 0.5) < 1.0e-12,
        "siValue(ms) should convert to s"
    );
    const auto deg90 = utils::degAngle(90.0);
    ok &= check(
        std::abs(utils::siValue(deg90) - 0.5 * std::numbers::pi) < 1.0e-12,
        "siValue(deg) should convert to rad"
    );

    // utils::z must only be callable on 3D vectors, not 2D vectors.
    const utils::Position3d p3 = utils::pos3d(1.0, 2.0, 3.0);
    ok &= check(
        std::abs(utils::siValue(utils::z(p3)) - 3.0) < 1.0e-12,
        "utils::z(Position3d) should return z component"
    );
    static_assert(!HasZAccessor<utils::Position2d>);
    static_assert(HasZAccessor<utils::Position3d>);

    // FrameIndex StrongId sentinel behavior.
    const utils::FrameIndex invalid_frame = utils::FrameIndex::invalid();
    const utils::FrameIndex valid_frame{1};
    ok &= check(!invalid_frame.is_valid() && valid_frame.is_valid(), "FrameIndex validity");

    return ok;
}

bool test_invert_2x2_spd_invariants() {
    bool ok = true;

    // Exact inverse on well-conditioned SPD matrix.
    Eigen::Matrix2d spd;
    spd << 2.0, 0.5,
           0.5, 1.0;
    const Eigen::Matrix2d inv = geometry::invert_2x2_spd(spd);
    ok &= check(
        (spd * inv - Eigen::Matrix2d::Identity()).norm() < 1.0e-12,
        "invert_2x2_spd exact on SPD input"
    );

    // Rank-1 large covariance: large-variance direction must NOT explode to 1/min_diag.
    Eigen::Matrix2d rank1;
    rank1 << 10.0, 10.0,
             10.0, 10.0;
    const Eigen::Matrix2d inv_rank1 = geometry::invert_2x2_spd(rank1, 1.0e-3);
    const Eigen::Vector2d u_large = Eigen::Vector2d(1.0, 1.0).normalized();
    const double info_along_large = (u_large.transpose() * inv_rank1 * u_large)(0, 0);
    ok &= check(
        std::abs(info_along_large - 1.0 / 20.0) < 1.0e-9,
        "invert_2x2_spd must preserve 1/lambda_max along large-variance eigenvector"
    );

    // NaN / Inf inputs must return finite zero matrix instead of propagating NaN.
    Eigen::Matrix2d nan_mat = Eigen::Matrix2d::Identity();
    nan_mat(0, 1) = std::numeric_limits<double>::quiet_NaN();
    const Eigen::Matrix2d inv_nan = geometry::invert_2x2_spd(nan_mat);
    ok &= check(
        inv_nan.allFinite() && inv_nan.isZero(1.0e-15),
        "invert_2x2_spd must return zero on NaN input"
    );

    return ok;
}

bool test_mahalanobis_distance_invariants() {
    bool ok = true;

    const Eigen::Matrix2d eye = Eigen::Matrix2d::Identity();
    const auto d = geometry::mahalanobis_distance_2d(Eigen::Vector2d(3.0, 4.0), eye);
    ok &= check(d.has_value() && std::abs(*d - 5.0) < 1.0e-12, "Mahalanobis Euclidean case");

    // NaN residual or covariance must return std::nullopt.
    const double nan = std::numeric_limits<double>::quiet_NaN();
    ok &= check(
        !geometry::mahalanobis_distance_2d(Eigen::Vector2d(nan, 0.0), eye).has_value(),
        "Mahalanobis must reject NaN residual"
    );
    Eigen::Matrix2d nan_cov = eye;
    nan_cov(0, 1) = nan;
    ok &= check(
        !geometry::mahalanobis_distance_2d(Eigen::Vector2d(1.0, 0.0), nan_cov).has_value(),
        "Mahalanobis must reject NaN covariance"
    );

    // Singular covariance must return std::nullopt.
    Eigen::Matrix2d sing;
    sing << 1.0, 1.0,
            1.0, 1.0;
    ok &= check(
        !geometry::mahalanobis_distance_2d(Eigen::Vector2d(1.0, 0.0), sing).has_value(),
        "Mahalanobis must reject singular covariance"
    );

    return ok;
}

bool test_camera_to_vehicle_default_and_ray_origin() {
    bool ok = true;

    // Default CameraToVehicleTransform must map optical +Z_c (forward) to vehicle +X_v (forward).
    const geometry::CameraToVehicleTransform cam_tf;
    const Eigen::Vector3d fwd_veh = cam_tf.camera_to_vehicle_ray(Eigen::Vector3d(0.0, 0.0, 1.0));
    ok &= check(
        (fwd_veh - Eigen::Vector3d(1.0, 0.0, 0.0)).norm() < 1.0e-12,
        "Default CameraToVehicleTransform must map +Z_c to +X_v"
    );
    ok &= check(
        std::abs(cam_tf.rotation_veh_from_cam().determinant() - 1.0) < 1.0e-12,
        "Default CameraToVehicleTransform rotation must be proper SO(3)"
    );

    // condition_ray_covariance_2d with non-zero camera origin aligns major eigenvector along (p - origin).
    const utils::Position2d cam_origin = utils::pos2d(1.5, 0.0);
    const utils::Position2d cone_pos = utils::pos2d(3.5, 2.0); // ray from cam is (2, 2) -> 45 deg
    const Eigen::Matrix2d raw_cov = 0.1 * Eigen::Matrix2d::Identity();
    const Eigen::Matrix2d cond = geometry::condition_ray_covariance_2d(
        raw_cov,
        cone_pos,
        10.0,
        utils::length(0.0),
        utils::length(0.0),
        0.0,
        cam_origin
    );
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> eig(cond);
    const Eigen::Vector2d major_evec = eig.eigenvectors().col(1);
    const Eigen::Vector2d expected_ray = Eigen::Vector2d(2.0, 2.0).normalized();
    ok &= check(
        std::abs(std::abs(major_evec.dot(expected_ray)) - 1.0) < 1.0e-12,
        "condition_ray_covariance_2d major axis must align with (cone_pos - cam_origin)"
    );

    return ok;
}

} // namespace

int main() {
    bool all_ok = true;
    all_ok &= test_type_system_invariants();
    all_ok &= test_invert_2x2_spd_invariants();
    all_ok &= test_mahalanobis_distance_invariants();
    all_ok &= test_camera_to_vehicle_default_and_ray_origin();
    if (!all_ok) {
        return 1;
    }
    std::println("geometry_frames_test: all invariants passed.");
    return 0;
}
