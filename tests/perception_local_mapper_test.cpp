#include <cmath>
#include <limits>
#include <print>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <array>

#include "camera/camera_calibration.hpp"
#include "camera/ground_projector.hpp"
#include "perception/detection_projector.hpp"
#include "perception/classic_cone_detector.hpp"
#include "perception/roi_mask.hpp"
#include "utils/quantities.hpp"

namespace {

bool check(bool cond, const char* msg) {
    if (!cond) {
        std::println(stderr, "FAIL: {}", msg);
        return false;
    }
    return true;
}

camera::CameraCalibration make_test_calibration() {
    camera::CameraCalibration cal;
    cal.fx_px = 900.0;
    cal.fy_px = 900.0;
    cal.cx_px = 640.0;
    cal.cy_px = 360.0;
    cal.hfov = utils::degAngle(71.0);
    cal.position = utils::pos3d(1.2, 0.05, 1.15);
    cal.roll = utils::degAngle(1.0);
    cal.pitch = utils::degAngle(10.0);
    cal.yaw = utils::degAngle(-2.0);
    cal.metric_scale_verified = true;
    return cal;
}

bool test_roi_mask_invariants() {
    bool ok = true;

    perception::RoiConfig cfg;
    cfg.width = 200;
    cfg.height = 100;
    cfg.horizon_y = 30;
    cfg.ego_polygon = {
        cv::Point(80, 70),
        cv::Point(120, 70),
        cv::Point(130, 99),
        cv::Point(70, 99)
    };
    const perception::RoiMask mask(cfg);

    // Empty frame must return empty without crashing.
    ok &= check(mask.apply(cv::Mat{}).empty(), "RoiMask empty input returns empty");

    // Non-empty frame must zero pixels above horizon and inside ego polygon, and preserve others.
    cv::Mat white(100, 200, CV_8UC3, cv::Scalar(255, 255, 255));
    const cv::Mat masked = mask.apply(white);
    ok &= check(masked.at<cv::Vec3b>(10, 100) == cv::Vec3b(0, 0, 0), "RoiMask zeros sky");
    ok &= check(masked.at<cv::Vec3b>(85, 100) == cv::Vec3b(0, 0, 0), "RoiMask zeros ego polygon");
    ok &= check(masked.at<cv::Vec3b>(50, 50) == cv::Vec3b(255, 255, 255), "RoiMask preserves active ROI");

    // Direct pixel observability query must honor horizon, ego polygon, image borders, NaN, and border margin.
    ok &= check(mask.width() == 200 && mask.height() == 100 && !mask.empty(), "RoiMask dimensions");
    ok &= check(perception::RoiMask{}.empty(), "Default RoiMask is empty");
    ok &= check(!perception::RoiMask{}.is_pixel_unmasked(50.0, 50.0), "Empty RoiMask rejects queries");
    ok &= check(mask.is_pixel_unmasked(50.0, 50.0, 4), "Active interior pixel is unmasked");
    ok &= check(!mask.is_pixel_unmasked(100.0, 10.0, 0), "Sky pixel above horizon is masked");
    ok &= check(!mask.is_pixel_unmasked(100.0, 85.0, 0), "Ego polygon pixel is masked");
    ok &= check(!mask.is_pixel_unmasked(100.0, 32.0, 4), "Pixel within margin of horizon is rejected");
    ok &= check(!mask.is_pixel_unmasked(100.0, 67.0, 4), "Pixel within margin of ego polygon is rejected");
    ok &= check(!mask.is_pixel_unmasked(2.0, 50.0, 4), "Pixel within margin of image border is rejected");
    ok &= check(!mask.is_pixel_unmasked(-1.0, 50.0, 0), "Out-of-bounds negative pixel is rejected");
    ok &= check(
        !mask.is_pixel_unmasked(std::numeric_limits<double>::quiet_NaN(), 50.0, 0),
        "NaN pixel coordinate is rejected"
    );

    return ok;
}

bool test_classic_detector_resolution_scaling() {
    bool ok = true;

    // Draw a synthetic upright yellow cone at 1080p, then scale the exact same scene to 720p.
    // ClassicConeDetector(RoiConfig) must preserve 1080p reference height scaling so the cone is detected at both resolutions.
    cv::Mat frame_1080p(1080, 1920, CV_8UC3, cv::Scalar(40, 40, 40));
    const std::vector<cv::Point> tri = {
        cv::Point(960, 560),
        cv::Point(938, 620),
        cv::Point(982, 620)
    };
    cv::fillConvexPoly(frame_1080p, tri, cv::Scalar(0, 235, 255)); // BGR yellow

    cv::Mat frame_720p;
    cv::resize(frame_1080p, frame_720p, cv::Size(1280, 720), 0.0, 0.0, cv::INTER_AREA);

    perception::RoiConfig roi_1080;
    roi_1080.width = 1920;
    roi_1080.height = 1080;
    roi_1080.horizon_y = 360;

    perception::RoiConfig roi_720;
    roi_720.width = 1280;
    roi_720.height = 720;
    roi_720.horizon_y = 240;

    perception::ClassicConeDetector det_1080(roi_1080);
    perception::ClassicConeDetector det_720(roi_720);
    ok &= check(!det_1080.detect(frame_1080p).empty(), "ClassicConeDetector detects synthetic 1080p cone");
    ok &= check(
        !det_720.detect(frame_720p).empty(),
        "ClassicConeDetector(RoiConfig) must preserve resolution scaling for 720p frames"
    );

    return ok;
}

bool test_local_mapper_covariance_jacobians() {
    bool ok = true;

    const camera::CameraCalibration cal = make_test_calibration();
    camera::UncertaintyConfig unc;
    unc.min_pixel_sigma_u_px = 2.0;
    unc.min_pixel_sigma_v_px = 2.5;
    unc.bbox_fraction_sigma = 0.0;
    unc.covariance_regularization = utils::area(0.0);
    unc.dynamic_pitch_sigma = utils::degAngle(0.5);
    unc.dynamic_roll_sigma = utils::degAngle(0.4);

    const camera::GroundProjector mapper(cal, unc);

    perception::ConeDetection det;
    det.id = utils::DetectionId{1};
    det.bbox = cv::Rect(700, 420, 24, 36);
    det.base_uv = cv::Point2f(712.5f, 456.0f);
    det.color = perception::ConeColor::Blue;
    det.confidence = 1.0f;

    const std::vector<camera::LocalConeObservation> obs =
        perception::project_detections_to_ground(mapper, std::array{det});
    ok &= check(obs.size() == 1, "Valid cone detection must project");
    if (obs.size() != 1) {
        return false;
    }

    // Numerically verify the 2x4 Jacobian [du, dv, d_chassis_pitch, d_chassis_roll] via central differences.
    auto project_perturbed = [&](double du, double dv, double dpitch, double droll) -> Eigen::Vector2d {
        const Eigen::Matrix3d r_pert = (
            Eigen::AngleAxisd(dpitch, Eigen::Vector3d::UnitY()) *
            Eigen::AngleAxisd(droll, Eigen::Vector3d::UnitX())
        ).toRotationMatrix();
        const geometry::CameraToVehicleTransform base_tf = cal.camera_to_vehicle_transform();
        const Eigen::Vector3d cam_pos = r_pert * utils::siValue(base_tf.mount_position());
        const cv::Point2f base_pt = det.base_center();
        const Eigen::Vector3d ray_cam(
            (static_cast<double>(base_pt.x) + du - cal.cx_px) / cal.fx_px,
            (static_cast<double>(base_pt.y) + dv - cal.cy_px) / cal.fy_px,
            1.0
        );
        const Eigen::Vector3d ray_veh = r_pert * base_tf.camera_to_vehicle_ray(ray_cam);
        const double t = -cam_pos.z() / ray_veh.z();
        Eigen::Vector2d ground = cam_pos.head<2>() + t * ray_veh.head<2>();
        const Eigen::Vector2d u_xy = ray_veh.head<2>().normalized();
        ground += utils::siValue(unc.cone_geometry.base_radius_for(det.color)) * u_xy;
        return ground;
    };

    constexpr double eps_px = 1.0e-4;
    constexpr double eps_rad = 1.0e-6;
    Eigen::Matrix<double, 2, 4> j_num;
    j_num.col(0) = (project_perturbed(eps_px, 0.0, 0.0, 0.0) - project_perturbed(-eps_px, 0.0, 0.0, 0.0)) / (2.0 * eps_px);
    j_num.col(1) = (project_perturbed(0.0, eps_px, 0.0, 0.0) - project_perturbed(0.0, -eps_px, 0.0, 0.0)) / (2.0 * eps_px);
    j_num.col(2) = (project_perturbed(0.0, 0.0, eps_rad, 0.0) - project_perturbed(0.0, 0.0, -eps_rad, 0.0)) / (2.0 * eps_rad);
    j_num.col(3) = (project_perturbed(0.0, 0.0, 0.0, eps_rad) - project_perturbed(0.0, 0.0, 0.0, -eps_rad)) / (2.0 * eps_rad);

    const Eigen::Vector4d input_var(
        obs[0].sigma_u_px * obs[0].sigma_u_px,
        obs[0].sigma_v_px * obs[0].sigma_v_px,
        utils::siValue(unc.dynamic_pitch_sigma) * utils::siValue(unc.dynamic_pitch_sigma),
        utils::siValue(unc.dynamic_roll_sigma) * utils::siValue(unc.dynamic_roll_sigma)
    );
    const Eigen::Matrix2d cov_num = (j_num * input_var.asDiagonal() * j_num.transpose()).eval();
    const Eigen::Matrix2d cov_ana = utils::siValue(obs[0].covariance);
    const double rel_err = (cov_ana - cov_num).norm() / std::max(1.0e-12, cov_num.norm());
    ok &= check(
        rel_err < 1.0e-5,
        "LocalConeMapper analytical covariance must match numerical rigid-chassis Jacobian"
    );

    // Above-horizon pixel must be rejected.
    perception::ConeDetection sky_det = det;
    sky_det.base_uv = cv::Point2f(640.0f, 10.0f);
    ok &= check(
        perception::project_detections_to_ground(mapper, std::array{sky_det}).empty(),
        "Above-horizon detection must be rejected"
    );

    // BigOrange cone must project further along ray by (BIG_CONE_BASE_RADIUS - SMALL_CONE_BASE_RADIUS).
    perception::ConeDetection big_det = det;
    big_det.color = perception::ConeColor::BigOrange;
    const auto big_obs = perception::project_detections_to_ground(mapper, std::array{big_det});
    ok &= check(big_obs.size() == 1, "BigOrange detection must project");
    if (big_obs.size() == 1) {
        const double dr = utils::siValue(utils::distance(big_obs[0].position, obs[0].position));
        const double expected_dr = utils::siValue(
            unc.cone_geometry.base_radius_for(perception::ConeColor::BigOrange) -
            unc.cone_geometry.base_radius_for(perception::ConeColor::Blue)
        );
        ok &= check(
            std::abs(dr - expected_dr) < 1.0e-9,
            "BigOrange vs Small cone projection must differ by exact base-radius delta"
        );
    }

    return ok;
}

} // namespace

int main() {
    bool all_ok = true;
    all_ok &= test_roi_mask_invariants();
    all_ok &= test_classic_detector_resolution_scaling();
    all_ok &= test_local_mapper_covariance_jacobians();
    if (!all_ok) {
        return 1;
    }
    std::println("perception_local_mapper_test: all invariants passed.");
    return 0;
}
