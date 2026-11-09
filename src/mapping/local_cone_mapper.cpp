#include "mapping/local_cone_mapper.hpp"

#include <algorithm>
#include <cmath>
#include <optional>

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace mapping {

namespace {

// Vehicle-frame ray and its intersection point on the flat ground plane ($Z_v = 0$).
struct GroundRayIntersection {
    Eigen::Vector3d ray_veh{Eigen::Vector3d::Zero()};
    utils::Position2d position{utils::pos2d(0.0, 0.0)};
};

// Builds the 3x3 rotation matrix from OpenCV optical axes to ISO 8855 vehicle axes:
// $$ R_{\text{veh}\leftarrow\text{cam}} = R_z(\psi)\, R_y(\theta)\, R_x(\phi)\, R_{\text{base}}, \quad R_{\text{base}} = \begin{bmatrix} 0 & 0 & 1 \\ -1 & 0 & 0 \\ 0 & -1 & 0 \end{bmatrix} $$
[[nodiscard]] Eigen::Matrix3d build_camera_to_vehicle_rotation(
    utils::Angle roll,
    utils::Angle pitch,
    utils::Angle yaw
) {
    // Base axis permutation mapping $(X_v, Y_v, Z_v) = (Z_c, -X_c, -Y_c)$.
    Eigen::Matrix3d r_base;
    r_base <<  0.0,  0.0, 1.0,
              -1.0,  0.0, 0.0,
               0.0, -1.0, 0.0;

    // Apply camera mount roll (about $+X_v$), downward pitch (about $+Y_v$), and yaw (about $+Z_v$).
    const Eigen::Matrix3d r_mount = (
        Eigen::AngleAxisd(utils::siValue(yaw), Eigen::Vector3d::UnitZ()) *
        Eigen::AngleAxisd(utils::siValue(pitch), Eigen::Vector3d::UnitY()) *
        Eigen::AngleAxisd(utils::siValue(roll), Eigen::Vector3d::UnitX())
    ).toRotationMatrix();

    return r_mount * r_base;
}

// Intersects the camera ray through $(u, v)$ with the flat vehicle ground plane $Z_v = 0$:
// $$ \mathbf{r}_c = \begin{bmatrix} (u - c_x)/f_x \\ (v - c_y)/f_y \\ 1 \end{bmatrix}, \quad \mathbf{r}_v = R_{\text{veh}\leftarrow\text{cam}}\, \mathbf{r}_c, \quad \mathbf{p}_g = \begin{bmatrix} X_{\text{cam}} \\ Y_{\text{cam}} \end{bmatrix} - \frac{Z_{\text{cam}}}{r_{v,z}} \begin{bmatrix} r_{v,x} \\ r_{v,y} \end{bmatrix} $$
[[nodiscard]] std::optional<GroundRayIntersection> intersect_pixel_ray_with_ground(
    double u_px,
    double v_px,
    const Eigen::Matrix3d& r_veh_from_cam,
    const CameraCalibration& calibration
) noexcept {
    // Back-project pixel coordinates into a normalized optical ray in the camera frame.
    const Eigen::Vector3d ray_cam(
        (u_px - calibration.cx_px) / calibration.fx_px,
        (v_px - calibration.cy_px) / calibration.fy_px,
        1.0
    );

    // Rotate the optical ray into the ISO 8855 vehicle frame.
    const Eigen::Vector3d ray_veh = r_veh_from_cam * ray_cam;

    // Reject rays pointing at or above the horizon (non-negative $Z_v$ component).
    if (ray_veh.z() >= -1.0e-4) {
        return std::nullopt;
    }

    // Intersect ray with the ground plane $Z_v = 0$ using mp-units Length quantities.
    const utils::Length cam_x = utils::x(calibration.position);
    const utils::Length cam_y = utils::y(calibration.position);
    const utils::Length cam_z = utils::z(calibration.position);
    const double ray_scale = -1.0 / ray_veh.z();

    const utils::Length ground_x = cam_x + cam_z * (ray_scale * ray_veh.x());
    const utils::Length ground_y = cam_y + cam_z * (ray_scale * ray_veh.y());

    // Reject intersections behind the camera mount position along $+X_v$.
    if (ground_x <= cam_x) {
        return std::nullopt;
    }

    return GroundRayIntersection{
        .ray_veh = ray_veh,
        .position = utils::vector2(ground_x, ground_y)
    };
}

// Evaluates the quotient-rule partial derivative of ground position $\mathbf{p}_g$ with respect to a ray derivative $\mathbf{r}'_v$:
// $$ \frac{\partial \mathbf{p}_g}{\partial q} = -\frac{Z_{\text{cam}}}{r_{v,z}^2} \begin{bmatrix} r'_{v,x}\, r_{v,z} - r_{v,x}\, r'_{v,z} \\ r'_{v,y}\, r_{v,z} - r_{v,y}\, r'_{v,z} \end{bmatrix} $$
[[nodiscard]] Eigen::Vector2d ground_jacobian_column(
    const Eigen::Vector3d& ray_veh,
    const Eigen::Vector3d& d_ray_veh,
    double cam_z_m
) noexcept {
    const double scale = -cam_z_m / (ray_veh.z() * ray_veh.z());
    return Eigen::Vector2d(
        scale * (d_ray_veh.x() * ray_veh.z() - ray_veh.x() * d_ray_veh.z()),
        scale * (d_ray_veh.y() * ray_veh.z() - ray_veh.y() * d_ray_veh.z())
    );
}

// Propagates pixel $(u, v)$ and dynamic vehicle chassis $(\delta\theta, \delta\phi)$ uncertainties into a $2 \times 2$ ground covariance:
// $$ \Sigma_g = J\, \text{diag}(\sigma_u^2, \sigma_v^2, \sigma_\theta^2, \sigma_\phi^2)\, J^\top + \epsilon I_2 $$
[[nodiscard]] utils::Covariance2d compute_ground_covariance(
    const Eigen::Vector3d& ray_veh,
    double sigma_u_px,
    double sigma_v_px,
    const Eigen::Matrix3d& r_veh_from_cam,
    const CameraCalibration& calibration,
    const UncertaintyConfig& uncertainty_config
) {
    const double cam_z_m = utils::siValue(utils::z(calibration.position));

    // Ray partial derivatives with respect to pixel coordinates $(u, v)$:
    // $$ \frac{\partial \mathbf{r}_v}{\partial u} = \frac{1}{f_x} R_{\text{veh}\leftarrow\text{cam}}(:, 0), \quad \frac{\partial \mathbf{r}_v}{\partial v} = \frac{1}{f_y} R_{\text{veh}\leftarrow\text{cam}}(:, 1) $$
    const Eigen::Vector3d d_ray_du = r_veh_from_cam.col(0) / calibration.fx_px;
    const Eigen::Vector3d d_ray_dv = r_veh_from_cam.col(1) / calibration.fy_px;

    // Ray partial derivatives with respect to vehicle-frame dynamic pitch $\delta\theta$ (about $+Y_v$) and roll $\delta\phi$ (about $+X_v$):
    // $$ \frac{\partial \mathbf{r}_v}{\partial \theta} = \mathbf{e}_y \times \mathbf{r}_v = \begin{bmatrix} r_{v,z} \\ 0 \\ -r_{v,x} \end{bmatrix}, \quad \frac{\partial \mathbf{r}_v}{\partial \phi} = \mathbf{e}_x \times \mathbf{r}_v = \begin{bmatrix} 0 \\ -r_{v,z} \\ r_{v,y} \end{bmatrix} $$
    const Eigen::Vector3d d_ray_dpitch(ray_veh.z(), 0.0, -ray_veh.x());
    const Eigen::Vector3d d_ray_droll(0.0, -ray_veh.z(), ray_veh.y());

    Eigen::Matrix<double, 2, 4> jacobian;
    jacobian.col(0) = ground_jacobian_column(ray_veh, d_ray_du, cam_z_m);
    jacobian.col(1) = ground_jacobian_column(ray_veh, d_ray_dv, cam_z_m);
    jacobian.col(2) = ground_jacobian_column(ray_veh, d_ray_dpitch, cam_z_m);
    jacobian.col(3) = ground_jacobian_column(ray_veh, d_ray_droll, cam_z_m);

    const double sigma_pitch_rad = utils::siValue(uncertainty_config.dynamic_pitch_sigma);
    const double sigma_roll_rad = utils::siValue(uncertainty_config.dynamic_roll_sigma);
    const Eigen::Vector4d input_var(
        sigma_u_px * sigma_u_px,
        sigma_v_px * sigma_v_px,
        sigma_pitch_rad * sigma_pitch_rad,
        sigma_roll_rad * sigma_roll_rad
    );

    // Propagate $J \Sigma_q J^\top$ and add Tikhonov diagonal regularization $\epsilon I_2$.
    Eigen::Matrix2d cov_m2 =
        (jacobian * input_var.asDiagonal() * jacobian.transpose()).eval();
    cov_m2.diagonal().array() += uncertainty_config.covariance_regularization_m2;

    return utils::cov2d(cov_m2);
}

// Projects a single 2D ConeDetection into a LocalConeObservation, or std::nullopt if out of range/above horizon.
[[nodiscard]] std::optional<LocalConeObservation> project_single_detection(
    const perception::ConeDetection& det,
    utils::DetectionId fallback_id,
    const Eigen::Matrix3d& r_veh_from_cam,
    const CameraCalibration& calibration,
    const UncertaintyConfig& uncertainty_config
) {
    const utils::DetectionId det_id = det.id.is_valid() ? det.id : fallback_id;
    const cv::Point2f base_pt = det.base_center();

    const std::optional<GroundRayIntersection> hit = intersect_pixel_ray_with_ground(
        static_cast<double>(base_pt.x),
        static_cast<double>(base_pt.y),
        r_veh_from_cam,
        calibration
    );
    if (!hit.has_value()) {
        return std::nullopt;
    }

    // Discard distant outliers beyond the configured maximum Euclidean range $\|\mathbf{p}_g\|_2 > r_{\max}$.
    if (utils::norm(hit->position) > uncertainty_config.max_range) {
        return std::nullopt;
    }

    // Scale pixel standard deviations inversely with clamped detection confidence:
    // $$ \sigma_u = \frac{\max(\sigma_{u,\min},\; \alpha w)}{\sqrt{\text{clamp}(c, c_{\min}, 1)}}, \quad \sigma_v = \frac{\max(\sigma_{v,\min},\; \alpha h)}{\sqrt{\text{clamp}(c, c_{\min}, 1)}} $$
    const double clamped_conf = std::clamp(
        static_cast<double>(det.confidence),
        uncertainty_config.min_confidence_for_scaling,
        1.0
    );
    const double conf_scale = 1.0 / std::sqrt(clamped_conf);
    const double raw_sigma_u = std::max(
        uncertainty_config.min_pixel_sigma_u_px,
        uncertainty_config.bbox_fraction_sigma * static_cast<double>(det.bbox.width)
    );
    const double raw_sigma_v = std::max(
        uncertainty_config.min_pixel_sigma_v_px,
        uncertainty_config.bbox_fraction_sigma * static_cast<double>(det.bbox.height)
    );
    const double sigma_u_px = raw_sigma_u * conf_scale;
    const double sigma_v_px = raw_sigma_v * conf_scale;

    const utils::Covariance2d ground_cov = compute_ground_covariance(
        hit->ray_veh,
        sigma_u_px,
        sigma_v_px,
        r_veh_from_cam,
        calibration,
        uncertainty_config
    );

    return LocalConeObservation{
        .detection_id = det_id,
        .position = hit->position,
        .covariance = ground_cov,
        .color = det.color,
        .confidence = det.confidence,
        .bbox = det.bbox,
        .base_uv = base_pt,
        .sigma_u_px = sigma_u_px,
        .sigma_v_px = sigma_v_px
    };
}

} // namespace

CameraCalibration load_camera_calibration(const YAML::Node& root) {
    const YAML::Node intr = root["intrinsics"];
    const YAML::Node extr = root["extrinsics"];

    CameraCalibration cal;
    cal.fx_px = intr["fx"].as<double>();
    cal.fy_px = intr["fy"].as<double>();
    cal.cx_px = intr["cx"].as<double>();
    cal.cy_px = intr["cy"].as<double>();
    cal.hfov = utils::degAngle(intr["hfov_deg"].as<double>());

    // Construct camera mount position and orientation using mp-units quantities.
    cal.position = utils::pos3d(
        extr["x_m"].as<double>(),
        extr["y_m"].as<double>(),
        extr["z_m"].as<double>()
    );
    cal.roll = utils::degAngle(extr["roll_deg"].as<double>());
    cal.pitch = utils::degAngle(extr["pitch_deg"].as<double>());
    cal.yaw = utils::degAngle(extr["yaw_deg"].as<double>());

    return cal;
}

CameraCalibration load_camera_calibration(const std::string& yaml_path) {
    return load_camera_calibration(YAML::LoadFile(yaml_path));
}

LocalConeMapper::LocalConeMapper(
    const CameraCalibration& calibration,
    const UncertaintyConfig& uncertainty_config
)
    : calibration(calibration),
      uncertainty_config(uncertainty_config),
      r_veh_from_cam(
          build_camera_to_vehicle_rotation(
              calibration.roll,
              calibration.pitch,
              calibration.yaw
          )
      ) {}

std::vector<LocalConeObservation> LocalConeMapper::project(
    const std::vector<perception::ConeDetection>& detections
) const {
    std::vector<LocalConeObservation> observations;
    observations.reserve(detections.size());

    for (size_t i = 0; i < detections.size(); ++i) {
        const utils::DetectionId fallback_id{static_cast<uint64_t>(i + 1)};
        if (const std::optional<LocalConeObservation> obs = project_single_detection(
                detections[i],
                fallback_id,
                this->r_veh_from_cam,
                this->calibration,
                this->uncertainty_config
            )) {
            observations.push_back(*obs);
        }
    }

    return observations;
}

std::optional<cv::Point2f> LocalConeMapper::project_ground_to_pixel(
    const utils::Position2d& ground_pos
) const noexcept {
    // Compute 3D displacement vector from camera optical center to ground point $(X_g, Y_g, 0)$:
    // $$ \mathbf{d}_v = \begin{bmatrix} X_g - X_{\text{cam}} \\ Y_g - Y_{\text{cam}} \\ -Z_{\text{cam}} \end{bmatrix}, \quad \mathbf{d}_c = R_{\text{veh}\leftarrow\text{cam}}^\top\, \mathbf{d}_v $$
    const Eigen::Vector3d cam_pos_m = utils::siValue(this->calibration.position);
    const Eigen::Vector2d ground_m = utils::siValue(ground_pos);
    const Eigen::Vector3d disp_veh(
        ground_m.x() - cam_pos_m.x(),
        ground_m.y() - cam_pos_m.y(),
        -cam_pos_m.z()
    );

    const Eigen::Vector3d ray_cam = this->r_veh_from_cam.transpose() * disp_veh;
    if (ray_cam.z() <= 1.0e-4) {
        return std::nullopt;
    }

    const double u_px =
        this->calibration.fx_px * (ray_cam.x() / ray_cam.z()) + this->calibration.cx_px;
    const double v_px =
        this->calibration.fy_px * (ray_cam.y() / ray_cam.z()) + this->calibration.cy_px;

    return cv::Point2f(static_cast<float>(u_px), static_cast<float>(v_px));
}

} // namespace mapping
