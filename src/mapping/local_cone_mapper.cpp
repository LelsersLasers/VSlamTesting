#include "mapping/local_cone_mapper.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <optional>

#include <Eigen/Core>

namespace mapping {

namespace {

// Vehicle-frame ray and its intersection point on the flat ground plane ($Z_v = 0$).
struct GroundRayIntersection {
    Eigen::Vector3d ray_veh{Eigen::Vector3d::Zero()};
    utils::Position2d position{utils::pos2d(0.0, 0.0)};
};

// Intersects the camera ray through $(u, v)$ with the flat vehicle ground plane $Z_v = 0$ (hitting the cone's front
// base perimeter) and shifts by $+r_{\text{cone}}$ along the horizontal camera-to-cone unit vector $\hat{\mathbf{u}}_{xy}$
// to recover the true cone vertical axis on the ground plane:
// $$ \mathbf{r}_c = \begin{bmatrix} (u - c_x)/f_x \\ (v - c_y)/f_y \\ 1 \end{bmatrix}, \quad \mathbf{r}_v = R_{\text{veh}\leftarrow\text{cam}}\, \mathbf{r}_c, \quad \hat{\mathbf{u}}_{xy} = \frac{1}{\sqrt{r_{v,x}^2 + r_{v,y}^2}} \begin{bmatrix} r_{v,x} \\ r_{v,y} \end{bmatrix}, \quad \mathbf{p}_g = \begin{bmatrix} X_{\text{cam}} \\ Y_{\text{cam}} \end{bmatrix} - \frac{Z_{\text{cam}}}{r_{v,z}} \begin{bmatrix} r_{v,x} \\ r_{v,y} \end{bmatrix} + r_{\text{cone}}\, \hat{\mathbf{u}}_{xy} $$
[[nodiscard]] std::optional<GroundRayIntersection> intersect_pixel_ray_with_ground(
    double u_px,
    double v_px,
    utils::Length cone_radius,
    const geometry::CameraToVehicleTransform& cam_to_veh,
    const CameraCalibration& calibration,
    double horizon_ray_z_cutoff
) noexcept {
    if (!calibration.has_observable_metric_scale()) {
        return std::nullopt;
    }

    // Back-project pixel coordinates into a normalized optical ray in the camera frame $\mathcal{F}_c$.
    const Eigen::Vector3d ray_cam(
        (u_px - calibration.cx_px) / calibration.fx_px,
        (v_px - calibration.cy_px) / calibration.fy_px,
        1.0
    );

    // Rotate the optical ray into the ISO 8855 vehicle frame $\mathcal{F}_v$.
    const Eigen::Vector3d ray_veh = cam_to_veh.camera_to_vehicle_ray(ray_cam);

    // Reject rays pointing at or above the horizon (non-negative $Z_v$ component) or vertically degenerate rays.
    const double ray_xy_norm = std::hypot(ray_veh.x(), ray_veh.y());
    if (ray_veh.z() >= horizon_ray_z_cutoff || ray_xy_norm <= 1.0e-9) {
        return std::nullopt;
    }

    // Intersect ray with the ground plane $Z_v = 0$ and offset by $+r_{\text{cone}}$ along $\hat{\mathbf{u}}_{xy}$.
    const utils::Position3d& mount_pos = cam_to_veh.mount_position();
    const utils::Length cam_x = utils::x(mount_pos);
    const utils::Length cam_y = utils::y(mount_pos);
    const utils::Length cam_z = utils::z(mount_pos);
    const double ray_scale = -1.0 / ray_veh.z();

    const utils::Length front_x = cam_x + cam_z * (ray_scale * ray_veh.x());
    const utils::Length front_y = cam_y + cam_z * (ray_scale * ray_veh.y());

    // Reject intersections whose front contact point lies behind the camera mount position along $+X_v$.
    if (front_x <= cam_x) {
        return std::nullopt;
    }

    const utils::Length radius = std::max(utils::length(0.0), cone_radius);
    const double unit_x = ray_veh.x() / ray_xy_norm;
    const double unit_y = ray_veh.y() / ray_xy_norm;
    const utils::Length ground_x = front_x + radius * unit_x;
    const utils::Length ground_y = front_y + radius * unit_y;

    return GroundRayIntersection{
        .ray_veh = ray_veh,
        .position = utils::vector2(ground_x, ground_y)
    };
}

// Evaluates the analytical partial derivative of the radius-adjusted ground position $\mathbf{p}_g$
// with respect to a ray derivative $\mathbf{r}'_v$:
// $$ \frac{\partial \mathbf{p}_g}{\partial q} = -\frac{Z_{\text{cam}}}{r_{v,z}^2} \begin{bmatrix} r'_{v,x}\, r_{v,z} - r_{v,x}\, r'_{v,z} \\ r'_{v,y}\, r_{v,z} - r_{v,y}\, r'_{v,z} \end{bmatrix} + \frac{r_{\text{cone}}\,(r_{v,x} r'_{v,y} - r_{v,y} r'_{v,x})}{(r_{v,x}^2 + r_{v,y}^2)^{3/2}} \begin{bmatrix} -r_{v,y} \\ r_{v,x} \end{bmatrix} $$
[[nodiscard]] Eigen::Vector2d ground_jacobian_column(
    const Eigen::Vector3d& ray_veh,
    const Eigen::Vector3d& d_ray_veh,
    double cam_z_m,
    double cone_radius_m
) noexcept {
    const double scale = -cam_z_m / (ray_veh.z() * ray_veh.z());
    Eigen::Vector2d col(
        scale * (d_ray_veh.x() * ray_veh.z() - ray_veh.x() * d_ray_veh.z()),
        scale * (d_ray_veh.y() * ray_veh.z() - ray_veh.y() * d_ray_veh.z())
    );

    const double r_xy_sq = ray_veh.x() * ray_veh.x() + ray_veh.y() * ray_veh.y();
    if (cone_radius_m > 0.0 && r_xy_sq > 1.0e-18) {
        const double r_xy_cubed = r_xy_sq * std::sqrt(r_xy_sq);
        const double cross_z =
            ray_veh.x() * d_ray_veh.y() - ray_veh.y() * d_ray_veh.x();
        const double radial_scale = (cone_radius_m * cross_z) / r_xy_cubed;
        col.x() -= radial_scale * ray_veh.y();
        col.y() += radial_scale * ray_veh.x();
    }

    return col;
}

// Propagates pixel $(u, v)$ and dynamic vehicle chassis $(\delta\theta, \delta\phi)$ uncertainties into a $2 \times 2$ ground covariance:
// $$ \Sigma_g = J\, \text{diag}(\sigma_u^2, \sigma_v^2, \sigma_\theta^2, \sigma_\phi^2)\, J^\top + \epsilon I_2 $$
[[nodiscard]] utils::Covariance2d compute_ground_covariance(
    const Eigen::Vector3d& ray_veh,
    double sigma_u_px,
    double sigma_v_px,
    utils::Length cone_radius,
    const geometry::CameraToVehicleTransform& cam_to_veh,
    const CameraCalibration& calibration,
    const UncertaintyConfig& uncertainty_config
) {
    const double cam_z_m = utils::siValue(utils::z(cam_to_veh.mount_position()));
    const double cone_radius_m = std::max(0.0, utils::siValue(cone_radius));
    const Eigen::Matrix3d& r_veh_from_cam = cam_to_veh.rotation_veh_from_cam();

    // Ray partial derivatives with respect to pixel coordinates $(u, v)$:
    // $$ \frac{\partial \mathbf{r}_v}{\partial u} = \frac{1}{f_x} R_{\text{veh}\leftarrow\text{cam}}(:, 0), \quad \frac{\partial \mathbf{r}_v}{\partial v} = \frac{1}{f_y} R_{\text{veh}\leftarrow\text{cam}}(:, 1) $$
    const Eigen::Vector3d d_ray_du = r_veh_from_cam.col(0) / calibration.fx_px;
    const Eigen::Vector3d d_ray_dv = r_veh_from_cam.col(1) / calibration.fy_px;

    // Ray and camera-mount lever-arm partial derivatives with respect to rigid-chassis pitch $\delta\theta$
    // (about $+Y_v$) and roll $\delta\phi$ (about $+X_v$) around the vehicle origin:
    // $$ \frac{\partial \mathbf{v}}{\partial \theta} = \mathbf{e}_y \times \mathbf{v}, \quad \frac{\partial \mathbf{v}}{\partial \phi} = \mathbf{e}_x \times \mathbf{v} $$
    const Eigen::Vector3d cam_pos_m = utils::siValue(cam_to_veh.mount_position());
    const Eigen::Vector3d d_ray_dpitch(ray_veh.z(), 0.0, -ray_veh.x());
    const Eigen::Vector3d d_ray_droll(0.0, -ray_veh.z(), ray_veh.y());
    const Eigen::Vector3d d_cam_dpitch(cam_pos_m.z(), 0.0, -cam_pos_m.x());
    const Eigen::Vector3d d_cam_droll(0.0, -cam_pos_m.z(), cam_pos_m.y());
    const Eigen::Vector2d ray_xy_over_rz = ray_veh.head<2>() / ray_veh.z();

    Eigen::Matrix<double, 2, 4> jacobian;
    jacobian.col(0) = ground_jacobian_column(ray_veh, d_ray_du, cam_z_m, cone_radius_m);
    jacobian.col(1) = ground_jacobian_column(ray_veh, d_ray_dv, cam_z_m, cone_radius_m);
    jacobian.col(2) =
        ground_jacobian_column(ray_veh, d_ray_dpitch, cam_z_m, cone_radius_m) +
        d_cam_dpitch.head<2>() - d_cam_dpitch.z() * ray_xy_over_rz;
    jacobian.col(3) =
        ground_jacobian_column(ray_veh, d_ray_droll, cam_z_m, cone_radius_m) +
        d_cam_droll.head<2>() - d_cam_droll.z() * ray_xy_over_rz;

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
    cov_m2.diagonal().array() += utils::siValue(uncertainty_config.covariance_regularization);

    return utils::cov2d(cov_m2);
}

// Projects a single 2D ConeDetection into a LocalConeObservation, or std::nullopt if out of range/above horizon.
[[nodiscard]] std::optional<LocalConeObservation> project_single_detection(
    const perception::ConeDetection& det,
    utils::DetectionId fallback_id,
    const geometry::CameraToVehicleTransform& cam_to_veh,
    const CameraCalibration& calibration,
    const UncertaintyConfig& uncertainty_config
) {
    const utils::DetectionId det_id = det.id.is_valid() ? det.id : fallback_id;
    const cv::Point2f base_pt = det.base_center();
    const utils::Length cone_radius =
        uncertainty_config.cone_geometry.base_radius_for(det.color);

    const std::optional<GroundRayIntersection> hit = intersect_pixel_ray_with_ground(
        static_cast<double>(base_pt.x),
        static_cast<double>(base_pt.y),
        cone_radius,
        cam_to_veh,
        calibration,
        uncertainty_config.horizon_ray_z_cutoff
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
        cone_radius,
        cam_to_veh,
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
    if (extr["metric_scale_verified"].IsDefined()) {
        cal.metric_scale_verified = extr["metric_scale_verified"].as<bool>();
    }

    return cal;
}

CameraCalibration load_camera_calibration(const std::string& yaml_path) {
    return load_camera_calibration(YAML::LoadFile(yaml_path));
}

bool is_within_camera_fov(
    const utils::Position2d& vehicle_pos,
    const CameraCalibration& calibration,
    utils::Length min_x_margin,
    utils::Angle half_angle_margin
) noexcept {
    const utils::Length cam_x = utils::x(calibration.position);
    const utils::Length cam_y = utils::y(calibration.position);
    const utils::Length dx = utils::x(vehicle_pos) - cam_x;
    const utils::Length dy = utils::y(vehicle_pos) - cam_y;

    if (dx <= min_x_margin) {
        return false;
    }

    const double bearing_rad = std::atan2(utils::siValue(dy), utils::siValue(dx));
    const double yaw_rad = utils::siValue(calibration.yaw);
    const double angle_diff_rad =
        std::remainder(bearing_rad - yaw_rad, 2.0 * std::numbers::pi);
    const double half_fov_rad =
        0.5 * utils::siValue(calibration.hfov) + utils::siValue(half_angle_margin);

    return std::abs(angle_diff_rad) <= half_fov_rad;
}

LocalConeMapper::LocalConeMapper(
    const CameraCalibration& calibration,
    const UncertaintyConfig& uncertainty_config
)
    : calibration(calibration),
      uncertainty_config(uncertainty_config),
      cam_to_veh(calibration.camera_to_vehicle_transform()) {}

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
                this->cam_to_veh,
                this->calibration,
                this->uncertainty_config
            )) {
            observations.push_back(*obs);
        }
    }

    return observations;
}

std::optional<cv::Point2f> LocalConeMapper::project_ground_to_pixel(
    const utils::Position2d& ground_pos,
    utils::Length base_radius
) const noexcept {
    // Shift 2D cone ground center $(X_g, Y_g)$ by $-r_{\text{cone}}$ along the horizontal camera-to-cone
    // viewing ray to recover the front base perimeter contact point on $Z_v = 0$.
    const Eigen::Vector2d ground_m = utils::siValue(ground_pos);
    const Eigen::Vector3d mount_m = utils::siValue(this->cam_to_veh.mount_position());
    const Eigen::Vector2d delta_xy = ground_m - mount_m.head<2>();
    const double dist_xy_m = delta_xy.norm();
    const double radius_m = std::max(0.0, utils::siValue(base_radius));
    if (dist_xy_m <= std::max(1.0e-4, radius_m)) {
        return std::nullopt;
    }

    const Eigen::Vector2d front_xy_m =
        ground_m - (radius_m / dist_xy_m) * delta_xy;
    const utils::Position3d pt_veh =
        utils::pos3d(front_xy_m.x(), front_xy_m.y(), 0.0);
    const Eigen::Vector3d ray_cam =
        utils::siValue(this->cam_to_veh.vehicle_to_camera_point(pt_veh));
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
