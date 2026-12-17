#pragma once

#include <optional>
#include <span>
#include <vector>

#include "camera/camera_calibration.hpp"
#include "geometry/camera_transform.hpp"
#include "utils/cone_types.hpp"
#include "utils/quantities.hpp"

namespace camera {

// Projects 2D cone detections onto the local vehicle ground plane ($Z_v = 0$) and propagates 2D uncertainty.
class GroundProjector {
public:
    explicit GroundProjector(
        const CameraCalibration& calibration,
        const UncertaintyConfig& uncertainty_config = {}
    );

    // Projects OpenCV-free 2D bounding-box detections into 2D vehicle-frame positions and covariances.
    [[nodiscard]] std::vector<LocalConeObservation> project(
        std::span<const ConeDetection2d> detections
    ) const;

    // Back-projects a 2D cone ground center ($Z_v = 0$) into its front-base-edge pixel $(u_b, v_b)$
    // by shifting $-r_{\text{cone}}$ toward the camera mount along the horizontal viewing ray.
    [[nodiscard]] std::optional<PixelPoint> project_ground_to_pixel(
        const utils::Position2d& ground_pos,
        utils::Length base_radius = utils::SMALL_CONE_BASE_RADIUS
    ) const noexcept;

    [[nodiscard]] std::optional<PixelPoint> project_ground_to_pixel(
        const utils::Position2d& ground_pos,
        utils::ConeColor color
    ) const noexcept {
        return this->project_ground_to_pixel(
            ground_pos,
            this->uncertainty_config_.cone_geometry.base_radius_for(color)
        );
    }

    [[nodiscard]] const geometry::CameraToVehicleTransform& camera_to_vehicle() const noexcept {
        return this->cam_to_veh_;
    }

    [[nodiscard]] const CameraCalibration& calibration() const noexcept {
        return this->calibration_;
    }

private:
    CameraCalibration calibration_;
    UncertaintyConfig uncertainty_config_;
    geometry::CameraToVehicleTransform cam_to_veh_{};
};

} // namespace camera
