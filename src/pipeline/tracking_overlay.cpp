#include "pipeline/tracking_overlay.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <format>
#include <string>
#include <unordered_set>

#include <opencv2/imgproc.hpp>

namespace pipeline {

namespace {

// Maps a ConeColor enum value to its corresponding OpenCV BGR scalar.
[[nodiscard]] cv::Scalar cone_color_to_bgr(utils::ConeColor color) noexcept {
    const utils::RgbColor rgb = utils::cone_color_to_rgb(color);
    return cv::Scalar(rgb.b, rgb.g, rgb.r);
}

// Clamps a floating-point 2D pixel coordinate to valid integer image bounds.
cv::Point clamp_to_image(camera::PixelPoint pt, int32_t cols, int32_t rows) noexcept {
    return cv::Point(
        std::clamp(static_cast<int32_t>(std::lround(pt.x)), 0, cols - 1),
        std::clamp(static_cast<int32_t>(std::lround(pt.y)), 0, rows - 1)
    );
}

// Draws a compact text label with a dark background pill for readability over bright track asphalt.
void draw_badge_label(
    cv::Mat& canvas,
    const std::string& text,
    cv::Point origin,
    const cv::Scalar& text_bgr,
    const cv::Scalar& bg_bgr = cv::Scalar(18, 20, 26)
) {
    int32_t baseline = 0;
    constexpr double font_scale = 0.46;
    constexpr int32_t thickness = 1;
    const cv::Size text_size = cv::getTextSize(
        text,
        cv::FONT_HERSHEY_SIMPLEX,
        font_scale,
        thickness,
        &baseline
    );

    const int32_t x = std::clamp(origin.x, 2, std::max(2, canvas.cols - text_size.width - 6));
    const int32_t y = std::clamp(origin.y, text_size.height + 4, std::max(text_size.height + 4, canvas.rows - 4));

    const cv::Rect pill(
        x - 2,
        y - text_size.height - 3,
        text_size.width + 4,
        text_size.height + baseline + 4
    );
    cv::rectangle(canvas, pill, bg_bgr, cv::FILLED);
    cv::putText(
        canvas,
        text,
        cv::Point(x, y),
        cv::FONT_HERSHEY_SIMPLEX,
        font_scale,
        text_bgr,
        thickness,
        cv::LINE_AA
    );
}

// Draws a single associated observation with its TrackId, state badge, and innovation vector.
void draw_associated_observation(
    cv::Mat& canvas,
    const tracking::ObservationAssociation& assoc,
    const camera::GroundProjector& local_mapper
) {
    const bool is_ambiguous =
        (assoc.status == tracking::AssociationStatus::AmbiguousRejected);
    const bool is_confirmed =
        (assoc.track_state == tracking::TrackState::Confirmed);
    const camera::LocalConeObservation& obs = assoc.observation;
    const utils::ConeColor display_color =
        assoc.track_color != utils::ConeColor::Unknown ? assoc.track_color : obs.color;

    const cv::Scalar box_color = is_ambiguous
        ? cv::Scalar(220, 40, 255)
        : cone_color_to_bgr(display_color);
    const int32_t box_thickness = (is_ambiguous || is_confirmed) ? 2 : 1;

    if (obs.bbox.width > 0 && obs.bbox.height > 0) {
        cv::rectangle(
            canvas,
            cv::Rect(obs.bbox.x, obs.bbox.y, obs.bbox.width, obs.bbox.height),
            box_color,
            box_thickness,
            cv::LINE_AA
        );
    }

    // Draw predicted ground position back-projected into image space and innovation vector.
    const cv::Point base_px = clamp_to_image(obs.base_uv, canvas.cols, canvas.rows);
    if (assoc.predicted_track_position.has_value()) {
        if (const std::optional<camera::PixelPoint> pred_uv =
                local_mapper.project_ground_to_pixel(*assoc.predicted_track_position, display_color)) {
            const cv::Point pred_px = clamp_to_image(*pred_uv, canvas.cols, canvas.rows);
            const cv::Scalar innov_col = is_ambiguous
                ? cv::Scalar(220, 40, 255)
                : cv::Scalar(255, 220, 0);
            cv::line(canvas, pred_px, base_px, innov_col, 1, cv::LINE_AA);
            cv::circle(canvas, pred_px, 3, innov_col, 1, cv::LINE_AA);
        }
    }

    // Draw ground-contact keypoint dot.
    const cv::Scalar dot_col = is_ambiguous
        ? cv::Scalar(220, 40, 255)
        : cv::Scalar(0, 255, 0);
    cv::circle(canvas, base_px, 4, dot_col, cv::FILLED, cv::LINE_AA);

    // Format badge string showing TrackId, state/status, and Mahalanobis distance.
    std::string label;
    if (is_ambiguous) {
        if (assoc.track_id.has_value()) {
            label = std::format(
                "AMB! T#{} dM:{:.2f}",
                *assoc.track_id,
                assoc.mahalanobis_distance
            );
        } else {
            label = "AMB!";
        }
    } else if (assoc.track_id.has_value()) {
        if (assoc.status == tracking::AssociationStatus::Matched) {
            label = std::format(
                "T#{} {} dM:{:.1f}",
                *assoc.track_id,
                tracking::track_state_to_label(assoc.track_state),
                assoc.mahalanobis_distance
            );
        } else {
            label = std::format(
                "T#{} {}",
                *assoc.track_id,
                tracking::track_state_to_label(assoc.track_state)
            );
        }
    } else {
        label = std::format(
            "{} {:.2f}",
            utils::cone_color_to_label(obs.color),
            obs.confidence
        );
    }

    const cv::Scalar bg_col = is_ambiguous
        ? cv::Scalar(65, 10, 85)
        : cv::Scalar(18, 20, 26);
    draw_badge_label(
        canvas,
        label,
        cv::Point(obs.bbox.x, std::max(16, obs.bbox.y - 4)),
        box_color,
        bg_col
    );
}

// Draws predicted image positions for coasting/occluded tracks that missed a detection this frame.
void draw_coasting_tracks(
    cv::Mat& canvas,
    const std::vector<tracking::ConeTrack>& tracks,
    const camera::GroundProjector& local_mapper,
    uint32_t max_displayed_coasting_frames
) {
    for (const tracking::ConeTrack& track : tracks) {
        if (track.missed_frames == 0 || track.missed_frames > max_displayed_coasting_frames) {
            continue;
        }
        if (track.state != tracking::TrackState::Confirmed &&
            track.last_status != tracking::AssociationStatus::Coasting) {
            continue;
        }

        const std::optional<camera::PixelPoint> pred_uv =
            local_mapper.project_ground_to_pixel(track.predicted_position, track.color);
        if (!pred_uv.has_value()) {
            continue;
        }
        if (pred_uv->x < 0.0f || pred_uv->x >= static_cast<float>(canvas.cols) ||
            pred_uv->y < 0.0f || pred_uv->y >= static_cast<float>(canvas.rows)) {
            continue;
        }

        const cv::Point pred_px = clamp_to_image(*pred_uv, canvas.cols, canvas.rows);
        const cv::Scalar col(180, 200, 220);
        cv::circle(canvas, pred_px, 6, col, 1, cv::LINE_AA);
        draw_badge_label(
            canvas,
            std::format("T#{} COAST", track.id),
            cv::Point(pred_px.x - 20, pred_px.y - 8),
            col
        );
    }
}

} // namespace

cv::Mat draw_tracking_overlay(
    const cv::Mat& frame_bgr,
    std::span<const camera::ConeDetection2d> raw_detections,
    const tracking::TrackingResult& tracking_result,
    const camera::GroundProjector& local_mapper,
    uint32_t max_coasting_frames
) {
    cv::Mat annotated = frame_bgr.clone();
    if (annotated.empty()) {
        return annotated;
    }

    // Track which raw DetectionIds were projected into LocalConeObservations.
    std::unordered_set<utils::DetectionId> projected_ids;
    projected_ids.reserve(tracking_result.observation_associations.size());
    for (const tracking::ObservationAssociation& assoc :
         tracking_result.observation_associations) {
        projected_ids.insert(assoc.observation.detection_id);
        draw_associated_observation(annotated, assoc, local_mapper);
    }

    // Draw any unprojected far-field / horizon detections in a muted style so they remain visible.
    for (const camera::ConeDetection2d& det : raw_detections) {
        if (projected_ids.contains(det.id)) {
            continue;
        }
        const cv::Scalar dim_color(110, 110, 110);
        cv::rectangle(
            annotated,
            cv::Rect(det.bbox.x, det.bbox.y, det.bbox.width, det.bbox.height),
            dim_color,
            1,
            cv::LINE_AA
        );
    }

    draw_coasting_tracks(annotated, tracking_result.tracks, local_mapper, max_coasting_frames);
    return annotated;
}

} // namespace pipeline
