#include "perception/roi_mask.hpp"

#include <algorithm>

#include <opencv2/imgproc.hpp>

namespace perception {

static cv::Mat build_binary_mask(const RoiConfig& config) {
    cv::Mat mask(
        config.height,
        config.width,
        CV_8UC1,
        cv::Scalar(255)
    );

    const int horizon_cutoff = std::clamp(config.horizon_y, 0, config.height);
    if (horizon_cutoff > 0) {
        mask.rowRange(0, horizon_cutoff).setTo(cv::Scalar(0));
    }

    if (!config.ego_polygon.empty()) {
        const std::vector<std::vector<cv::Point>> polygons{config.ego_polygon};
        cv::fillPoly(
            mask,
            polygons,
            cv::Scalar(0)
        );
    }

    return mask;
}

RoiMask::RoiMask(const RoiConfig& config)
    : binary_mask(build_binary_mask(config)) {}

cv::Mat RoiMask::apply(const cv::Mat& frame) const {
    if (frame.empty()) {
        return {};
    }

    cv::Mat masked = cv::Mat::zeros(frame.size(), frame.type());
    frame.copyTo(masked, this->binary_mask);
    return masked;
}

const cv::Mat& RoiMask::mask() const noexcept {
    return this->binary_mask;
}

} // namespace perception
