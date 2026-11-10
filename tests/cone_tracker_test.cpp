#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <limits>
#include <optional>
#include <print>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <Eigen/Core>
#include <opencv2/videoio.hpp>
#include <yaml-cpp/yaml.h>

#include "mapping/local_cone_mapper.hpp"
#include "perception/cone_detector.hpp"
#include "perception/roi_mask.hpp"
#include "perception/yolo_cone_detector.hpp"
#include "tracking/cone_tracker.hpp"
#include "tracking/hungarian.hpp"
#include "utils/ids.hpp"
#include "utils/quantities.hpp"

namespace {

int32_t g_failures = 0;

void check(bool condition, const char* expr, int32_t line) {
    if (!condition) {
        std::println(stderr, "[FAIL] Line {}: {}", line, expr);
        ++g_failures;
    }
}

#define EXPECT_TRUE(cond) check((cond), #cond, __LINE__)

mapping::CameraCalibration make_test_calibration() {
    const std::string yaml_path =
        std::filesystem::exists("input/bcn_trackdrive/camera_config.yaml")
            ? "input/bcn_trackdrive/camera_config.yaml"
            : "../input/bcn_trackdrive/camera_config.yaml";
    return mapping::load_camera_calibration(yaml_path);
}

mapping::LocalConeObservation make_obs(
    uint64_t det_id,
    double x_m,
    double y_m,
    perception::ConeColor color,
    double sigma_x_m = 0.15,
    double sigma_y_m = 0.10,
    float confidence = 0.90f
) {
    Eigen::Matrix2d cov = Eigen::Matrix2d::Zero();
    cov(0, 0) = sigma_x_m * sigma_x_m;
    cov(1, 1) = sigma_y_m * sigma_y_m;

    return mapping::LocalConeObservation{
        .detection_id = utils::DetectionId{det_id},
        .position = utils::pos2d(x_m, y_m),
        .covariance = utils::cov2d(cov),
        .color = color,
        .confidence = confidence,
        .bbox = cv::Rect(400, 400, 30, 50),
        .base_uv = cv::Point2f(415.0f, 450.0f),
        .sigma_u_px = 2.0,
        .sigma_v_px = 2.5
    };
}

void test_strong_ids() {
    static_assert(!std::is_same_v<utils::DetectionId, utils::TrackId>);
    static_assert(!std::is_same_v<utils::TrackId, utils::LandmarkId>);
    static_assert(!std::is_same_v<utils::DetectionId, utils::LandmarkId>);

    const utils::TrackId invalid_id = utils::TrackId::invalid();
    const utils::TrackId valid_id{42};
    EXPECT_TRUE(!invalid_id.is_valid());
    EXPECT_TRUE(valid_id.is_valid());
    EXPECT_TRUE(valid_id != invalid_id);
    EXPECT_TRUE(std::format("T#{}", valid_id) == "T#42");
}

void test_hungarian_solver() {
    // 1. Non-greedy global optimum on a 2x3 rectangular matrix (R < C).
    // Greedy picks (0, 0)=1.0 then (1, 1)=50.0 (total 51.0), whereas global optimum is (0, 1)=2.0 + (1, 0)=2.0 (total 4.0).
    Eigen::MatrixXd cost_rect(2, 3);
    cost_rect << 1.0,  2.0, 99.0,
                 2.0, 50.0, 99.0;
    const std::vector<tracking::AssignmentPair> m1 =
        tracking::solve_hungarian(cost_rect, 10.0);
    EXPECT_TRUE(m1.size() == 2);
    if (m1.size() == 2) {
        EXPECT_TRUE(m1[0].row == 0 && m1[0].col == 1);
        EXPECT_TRUE(m1[1].row == 1 && m1[1].col == 0);
    }

    // 2. Tall rectangular matrix (R > C) with gated-out entries and huge max_valid_cost.
    Eigen::MatrixXd cost_tall(3, 2);
    cost_tall << 1.0e9, 4.0,
                 1.5,   1.0e9,
                 1.0e9, 1.0e9;
    const std::vector<tracking::AssignmentPair> m2 =
        tracking::solve_hungarian(cost_tall, std::numeric_limits<double>::max());
    EXPECT_TRUE(m2.size() == 2);
    if (m2.size() == 2) {
        EXPECT_TRUE(m2[0].row == 0 && m2[0].col == 1 && std::abs(m2[0].cost - 4.0) < 1.0e-9);
        EXPECT_TRUE(m2[1].row == 1 && m2[1].col == 0 && std::abs(m2[1].cost - 1.5) < 1.0e-9);
    }

    // 3. Matrix where all entries exceed max_valid_cost returns empty vector.
    const std::vector<tracking::AssignmentPair> m3 =
        tracking::solve_hungarian(cost_rect, 0.5);
    EXPECT_TRUE(m3.empty());

    // 4. Gated association classifier: priority shielding, exemption mask, and Pass 4 gate blocking.
    Eigen::MatrixXd maha(2, 3);
    maha << 1.0, 2.2, 10.0,
            1.2, 9.0, 10.0;
    const std::vector<tracking::AssignmentPair> candidates = {
        tracking::AssignmentPair{.row = 0, .col = 0, .cost = 1.0}
    };
    const std::vector<Eigen::Vector2d> col_pos = {
        Eigen::Vector2d(10.0, 1.0),
        Eigen::Vector2d(10.0, 1.5),
        Eigen::Vector2d(15.0, -2.0)
    };
    // Row 0 has higher priority (1) than competing Row 1 (0), so Row 1 does not invalidate Row 0's match;
    // Column 1 is outside ambiguous_mahalanobis_margin (1.0 + 0.6 < 2.2) so Row 0 matches Column 0,
    // while Column 1 (maha 2.2 <= 3.5) is flagged in Pass 4 so it does not spawn a duplicate!
    const std::vector<uint8_t> priorities = {1, 0};
    const tracking::GatedAssociationResult gated = tracking::classify_gated_associations(
        maha,
        candidates,
        col_pos,
        priorities,
        tracking::GatedAssociationConfig{
            .mahalanobis_gate = 3.5,
            .ambiguous_mahalanobis_margin = 0.60,
            .min_ambiguous_col_separation_m = 0.15
        }
    );
    EXPECT_TRUE(gated.row_matched_col[0] == 0);
    EXPECT_TRUE(gated.col_matched_row[0] == 0);
    EXPECT_TRUE(gated.col_ambiguous_row[1] == 0);
    EXPECT_TRUE(!gated.col_matched_row[2].has_value() && !gated.col_ambiguous_row[2].has_value());
}

void test_ground_to_pixel_roundtrip() {
    const mapping::CameraCalibration cal = make_test_calibration();
    const mapping::LocalConeMapper mapper(cal);

    std::vector<perception::ConeDetection> dets = {
        perception::ConeDetection{
            .id = utils::DetectionId{1},
            .bbox = cv::Rect(600, 520, 40, 70),
            .base_uv = cv::Point2f(620.0f, 590.0f),
            .color = perception::ConeColor::Blue,
            .confidence = 0.92f
        }
    };

    const std::vector<mapping::LocalConeObservation> obs = mapper.project(dets);
    EXPECT_TRUE(obs.size() == 1);
    if (!obs.empty()) {
        EXPECT_TRUE(obs[0].detection_id == utils::DetectionId{1});
        EXPECT_TRUE(obs[0].sigma_u_px > 0.0);
        EXPECT_TRUE(obs[0].sigma_v_px > 0.0);

        const std::optional<cv::Point2f> reprojected_uv =
            mapper.project_ground_to_pixel(obs[0].position);
        EXPECT_TRUE(reprojected_uv.has_value());
        if (reprojected_uv.has_value()) {
            EXPECT_TRUE(std::abs(reprojected_uv->x - 620.0f) < 1.0e-2f);
            EXPECT_TRUE(std::abs(reprojected_uv->y - 590.0f) < 1.0e-2f);
        }
    }
}

void test_track_confirmation_and_identity_retention() {
    const mapping::CameraCalibration cal = make_test_calibration();
    tracking::ConeTracker tracker(cal);
    const utils::Duration dt = utils::duration(1.0 / 24.0);

    // Simulate a left-boundary Blue cone and right-boundary Yellow cone approaching at 6 m/s.
    utils::TrackId blue_id{};
    utils::TrackId yellow_id{};

    for (int32_t frame = 0; frame < 6; ++frame) {
        const double x_m = 12.0 - 6.0 * (static_cast<double>(frame) / 24.0);
        const double prev_x_m = 12.0 - 6.0 * (static_cast<double>(frame - 1) / 24.0);
        const std::vector<mapping::LocalConeObservation> obs = {
            make_obs(1, x_m,  1.8, perception::ConeColor::Blue),
            make_obs(2, x_m, -1.8, perception::ConeColor::Yellow)
        };

        const tracking::TrackingResult res = tracker.update(obs, dt);
        EXPECT_TRUE(res.tracks.size() == 2);
        EXPECT_TRUE(res.observation_associations.size() == 2);

        if (frame == 0) {
            EXPECT_TRUE(res.diagnostics.tentative_tracks == 2);
            EXPECT_TRUE(res.diagnostics.confirmed_tracks == 0);
            blue_id = res.observation_associations[0].track_id.value_or(utils::TrackId{});
            yellow_id = res.observation_associations[1].track_id.value_or(utils::TrackId{});
            EXPECT_TRUE(blue_id.is_valid());
            EXPECT_TRUE(yellow_id.is_valid());
            EXPECT_TRUE(blue_id != yellow_id);
            EXPECT_TRUE(!res.tracks[0].prev_matched_observation.has_value());
        } else {
            EXPECT_TRUE(res.observation_associations[0].status == tracking::AssociationStatus::Matched);
            EXPECT_TRUE(res.observation_associations[1].status == tracking::AssociationStatus::Matched);
            EXPECT_TRUE(res.observation_associations[0].track_id == blue_id);
            EXPECT_TRUE(res.observation_associations[1].track_id == yellow_id);

            // Verify raw latest_observation and prev_matched_observation are preserved uncorrupted.
            EXPECT_TRUE(res.tracks[0].prev_matched_observation.has_value());
            if (res.tracks[0].prev_matched_observation.has_value()) {
                EXPECT_TRUE(
                    std::abs(utils::siValue(utils::x(res.tracks[0].prev_matched_observation->position)) - prev_x_m) < 1.0e-9
                );
                EXPECT_TRUE(
                    std::abs(utils::siValue(utils::x(res.tracks[0].latest_observation.position)) - x_m) < 1.0e-9
                );
            }
        }

        if (frame >= 2) {
            EXPECT_TRUE(res.diagnostics.confirmed_tracks == 2);
            EXPECT_TRUE(res.diagnostics.tentative_tracks == 0);
        }
    }
}

void test_color_and_covariance_gating() {
    const mapping::CameraCalibration cal = make_test_calibration();
    tracking::ConeTracker tracker(cal);
    const utils::Duration dt = utils::duration(1.0 / 24.0);

    // Confirm a Blue cone track over 3 frames.
    utils::TrackId confirmed_blue_id{};
    for (int32_t f = 0; f < 3; ++f) {
        const double x_m = 10.0 - 0.20 * static_cast<double>(f);
        const tracking::TrackingResult res = tracker.update(
            {make_obs(1, x_m, 1.5, perception::ConeColor::Blue)},
            dt
        );
        confirmed_blue_id = res.tracks.front().id;
    }

    // Frame 4: Place a confident Yellow cone at the predicted position of the Blue track,
    // plus an out-of-gate Blue cone 8 meters away.
    const tracking::TrackingResult res = tracker.update(
        {
            make_obs(1, 9.4, 1.5, perception::ConeColor::Yellow, 0.12, 0.10, 0.95f),
            make_obs(2, 17.5, -2.5, perception::ConeColor::Blue, 0.12, 0.10, 0.95f)
        },
        dt
    );

    // Neither observation should hijack the confirmed Blue track.
    for (const tracking::ObservationAssociation& assoc : res.observation_associations) {
        EXPECT_TRUE(assoc.status == tracking::AssociationStatus::NewTrack);
        EXPECT_TRUE(assoc.track_id != confirmed_blue_id);
    }
}

void test_ambiguous_match_rejection() {
    const mapping::CameraCalibration cal = make_test_calibration();
    tracking::ConeTracker tracker(cal);
    const utils::Duration dt = utils::duration(1.0 / 24.0);

    // Establish a confirmed Blue track moving at -4.8 m/s along X_v (0.20 m per frame).
    for (int32_t f = 0; f < 3; ++f) {
        const double x_m = 10.0 - 0.20 * static_cast<double>(f);
        (void)tracker.update({make_obs(1, x_m, 1.5, perception::ConeColor::Blue)}, dt);
    }

    // Frame 4: Present two distinct Blue observations symmetrically straddling the predicted
    // position (9.4, 1.5) at y = 1.5 +/- 0.16 m with identical covariances.
    const tracking::TrackingResult res = tracker.update(
        {
            make_obs(1, 9.4, 1.66, perception::ConeColor::Blue, 0.20, 0.20),
            make_obs(2, 9.4, 1.34, perception::ConeColor::Blue, 0.20, 0.20)
        },
        dt
    );

    EXPECT_TRUE(res.diagnostics.ambiguous_count == 2);
    EXPECT_TRUE(res.diagnostics.matched_count == 0);
    EXPECT_TRUE(res.diagnostics.new_tracks_count == 0);
    EXPECT_TRUE(res.tracks.size() == 1);
    EXPECT_TRUE(
        res.tracks[0].last_status == tracking::AssociationStatus::AmbiguousRejected
    );
    for (const tracking::ObservationAssociation& assoc : res.observation_associations) {
        EXPECT_TRUE(assoc.status == tracking::AssociationStatus::AmbiguousRejected);
    }

    // Verify that an unambiguous match on one track is never clobbered by a nearby ambiguous track.
    tracking::ConeTracker two_track_tracker(cal);
    for (int32_t f = 0; f < 3; ++f) {
        const double x_m = 10.0 - 0.20 * static_cast<double>(f);
        (void)two_track_tracker.update(
            {
                make_obs(1, x_m, 1.50, perception::ConeColor::Blue, 0.15, 0.15),
                make_obs(2, x_m, 2.30, perception::ConeColor::Blue, 0.15, 0.15)
            },
            dt
        );
    }

    // Frame 4: Obs 1 matches Track 1 cleanly at y=1.50; Obs 2 and Obs 3 straddle Track 2 at y=2.30 +/- 0.16.
    const tracking::TrackingResult mixed_res = two_track_tracker.update(
        {
            make_obs(1, 9.4, 1.50, perception::ConeColor::Blue, 0.15, 0.15),
            make_obs(2, 9.4, 2.14, perception::ConeColor::Blue, 0.20, 0.20),
            make_obs(3, 9.4, 2.46, perception::ConeColor::Blue, 0.20, 0.20)
        },
        dt
    );
    EXPECT_TRUE(mixed_res.diagnostics.matched_count == 1);
    EXPECT_TRUE(mixed_res.diagnostics.ambiguous_count == 2);
    EXPECT_TRUE(mixed_res.observation_associations[0].status == tracking::AssociationStatus::Matched);
    EXPECT_TRUE(mixed_res.observation_associations[1].status == tracking::AssociationStatus::AmbiguousRejected);
    EXPECT_TRUE(mixed_res.observation_associations[2].status == tracking::AssociationStatus::AmbiguousRejected);

    // Verify that an observation tightly matched to Track 1 does not falsely trigger ambiguity on a neighboring Track 2.
    tracking::ConeTracker neighbor_tracker(cal);
    for (int32_t f = 0; f < 3; ++f) {
        const double x_m = 10.0 - 0.20 * static_cast<double>(f);
        (void)neighbor_tracker.update(
            {
                make_obs(1, x_m, 1.50, perception::ConeColor::Blue, 0.15, 0.15),
                make_obs(2, x_m, 1.90, perception::ConeColor::Blue, 0.15, 0.15)
            },
            dt
        );
    }
    const tracking::TrackingResult neighbor_res = neighbor_tracker.update(
        {
            make_obs(1, 9.4, 1.50, perception::ConeColor::Blue, 0.15, 0.15),
            make_obs(2, 9.4, 2.25, perception::ConeColor::Blue, 0.15, 0.15)
        },
        dt
    );
    EXPECT_TRUE(neighbor_res.diagnostics.matched_count == 2);
    EXPECT_TRUE(neighbor_res.diagnostics.ambiguous_count == 0);
}

void test_occlusion_recovery_and_fov_exit() {
    const mapping::CameraCalibration cal = make_test_calibration();
    tracking::ConeTracker tracker(cal);
    const utils::Duration dt = utils::duration(1.0 / 24.0);

    // Confirm a cone over 3 frames moving at -4.8 m/s (-0.20 m/frame).
    utils::TrackId original_id{};
    double pre_miss_vel_var = 0.0;
    for (int32_t f = 0; f < 3; ++f) {
        const double x_m = 8.0 - 0.20 * static_cast<double>(f);
        const tracking::TrackingResult res = tracker.update(
            {make_obs(1, x_m, 1.2, perception::ConeColor::Blue)},
            dt
        );
        original_id = res.tracks.front().id;
        pre_miss_vel_var = res.tracks.front().state_covariance(2, 2);
    }

    // Miss 1 frame -> track stays Confirmed in Coasting status and velocity variance grows.
    const tracking::TrackingResult miss1 = tracker.update({}, dt);
    EXPECT_TRUE(miss1.tracks.size() == 1);
    EXPECT_TRUE(miss1.tracks[0].id == original_id);
    EXPECT_TRUE(miss1.tracks[0].state == tracking::TrackState::Confirmed);
    EXPECT_TRUE(miss1.tracks[0].last_status == tracking::AssociationStatus::Coasting);
    EXPECT_TRUE(miss1.tracks[0].state_covariance(2, 2) > pre_miss_vel_var);

    // Miss a 2nd frame -> track transitions to Lost while remaining in tracker memory, and velocity variance grows again.
    const tracking::TrackingResult miss2 = tracker.update({}, dt);
    EXPECT_TRUE(miss2.tracks.size() == 1);
    EXPECT_TRUE(miss2.tracks[0].id == original_id);
    EXPECT_TRUE(miss2.tracks[0].state == tracking::TrackState::Lost);
    EXPECT_TRUE(
        miss2.tracks[0].state_covariance(2, 2) > miss1.tracks[0].state_covariance(2, 2)
    );

    // Re-detect the cone on frame 6 near its predicted position -> recovers original TrackId and Confirmed state!
    const double pred_x = utils::siValue(utils::x(miss2.tracks[0].position)) - 0.18;
    const tracking::TrackingResult recovered = tracker.update(
        {make_obs(1, pred_x, 1.2, perception::ConeColor::Blue, 0.25, 0.20)},
        dt
    );
    EXPECT_TRUE(recovered.tracks.size() == 1);
    EXPECT_TRUE(recovered.tracks[0].id == original_id);
    EXPECT_TRUE(recovered.tracks[0].state == tracking::TrackState::Confirmed);
    EXPECT_TRUE(recovered.tracks[0].last_status == tracking::AssociationStatus::Matched);

    // Spawn a tentative track right in front of the camera that immediately passes behind X_cam.
    (void)tracker.update(
        {make_obs(2, 0.72, 0.2, perception::ConeColor::Yellow)},
        dt
    );
    const tracking::TrackingResult after_fov_exit = tracker.update({}, dt);
    EXPECT_TRUE(after_fov_exit.diagnostics.out_of_fov_count >= 1);
}

void test_video_sequence_tracking() {
    const std::string video_path = "input/bcn_trackdrive/video.mp4";
    const std::string config_path = "input/bcn_trackdrive/camera_config.yaml";
    if (!std::filesystem::exists(video_path) ||
        !std::filesystem::exists(config_path) ||
        !std::filesystem::exists("models/yolov9t_fsoco.onnx")) {
        std::println("Skipping video sequence check (input files not found in cwd).");
        return;
    }

    const YAML::Node config_root = YAML::LoadFile(config_path);
    const perception::RoiConfig roi_config = perception::load_roi_config(config_root);
    const perception::RoiMask roi_mask(roi_config);
    const mapping::CameraCalibration camera_cal =
        mapping::load_camera_calibration(config_root);
    const mapping::LocalConeMapper local_mapper(camera_cal);
    perception::YoloConeDetector detector;
    tracking::ConeTracker tracker(camera_cal);

    cv::VideoCapture cap(video_path);
    EXPECT_TRUE(cap.isOpened());
    const double fps = std::max(1.0, cap.get(cv::CAP_PROP_FPS));
    const utils::Duration dt = utils::duration(1.0 / fps);

    // Evaluate 120 consecutive frames covering initial acceleration, straightaway, and first corner entry.
    constexpr int32_t num_eval_frames = 120;
    cv::Mat frame;
    size_t total_observations = 0;
    size_t total_matches = 0;
    size_t total_ambiguous = 0;
    size_t occlusion_recoveries = 0;
    std::unordered_set<utils::TrackId> confirmed_track_ids;
    std::unordered_map<utils::TrackId, uint32_t> prev_missed_frames;

    for (int32_t f = 0; f < num_eval_frames && cap.read(frame); ++f) {
        const cv::Mat masked = roi_mask.apply(frame);
        const std::vector<perception::ConeDetection> dets = detector.detect(masked);
        const std::vector<mapping::LocalConeObservation> obs = local_mapper.project(dets);
        const tracking::TrackingResult res = tracker.update(obs, dt);

        total_observations += obs.size();
        total_matches += res.diagnostics.matched_count;
        total_ambiguous += res.diagnostics.ambiguous_count;

        for (const tracking::ConeTrack& t : res.tracks) {
            const Eigen::Vector2d pos_m = utils::siValue(t.position);
            EXPECT_TRUE(std::isfinite(pos_m.x()) && std::isfinite(pos_m.y()));

            if (t.state == tracking::TrackState::Confirmed) {
                confirmed_track_ids.insert(t.id);
            }
            if (t.missed_frames == 0 && prev_missed_frames[t.id] > 0) {
                ++occlusion_recoveries;
            }
            prev_missed_frames[t.id] = t.missed_frames;
        }
    }

    const double match_ratio = (total_observations > 0)
        ? (static_cast<double>(total_matches) / static_cast<double>(total_observations))
        : 0.0;

    std::println(
        "[Video Sequence Check] {} frames | {} obs | {} matched ({:.1f}%) | {} confirmed unique tracks | {} occlusion recoveries | {} ambiguous flagged",
        num_eval_frames,
        total_observations,
        total_matches,
        100.0 * match_ratio,
        confirmed_track_ids.size(),
        occlusion_recoveries,
        total_ambiguous
    );

    EXPECT_TRUE(total_observations > 500);
    EXPECT_TRUE(confirmed_track_ids.size() >= 15);
    EXPECT_TRUE(match_ratio > 0.75);

    // Also evaluate a tight mid-lap cornering segment (frames 300..380) with high yaw rate and occlusions.
    tracker.reset();
    cap.set(cv::CAP_PROP_POS_FRAMES, 300.0);
    size_t corner_obs = 0;
    size_t corner_matches = 0;
    size_t corner_recoveries = 0;
    std::unordered_map<utils::TrackId, uint32_t> corner_prev_missed;

    for (int32_t f = 0; f < 80 && cap.read(frame); ++f) {
        const cv::Mat masked = roi_mask.apply(frame);
        const std::vector<perception::ConeDetection> dets = detector.detect(masked);
        const std::vector<mapping::LocalConeObservation> obs = local_mapper.project(dets);
        const tracking::TrackingResult res = tracker.update(obs, dt);

        corner_obs += obs.size();
        corner_matches += res.diagnostics.matched_count;
        for (const tracking::ConeTrack& t : res.tracks) {
            if (t.missed_frames == 0 && corner_prev_missed[t.id] > 0) {
                ++corner_recoveries;
            }
            corner_prev_missed[t.id] = t.missed_frames;
        }
    }

    const double corner_match_ratio = (corner_obs > 0)
        ? (static_cast<double>(corner_matches) / static_cast<double>(corner_obs))
        : 0.0;
    std::println(
        "[Corner Sequence Check (f=300..380)] {} obs | {} matched ({:.1f}%) | {} occlusion recoveries",
        corner_obs,
        corner_matches,
        100.0 * corner_match_ratio,
        corner_recoveries
    );
    EXPECT_TRUE(corner_obs > 250);
    EXPECT_TRUE(corner_match_ratio > 0.70);
}

} // namespace

int main() {
    test_strong_ids();
    test_hungarian_solver();
    test_ground_to_pixel_roundtrip();
    test_track_confirmation_and_identity_retention();
    test_color_and_covariance_gating();
    test_ambiguous_match_rejection();
    test_occlusion_recovery_and_fov_exit();
    test_video_sequence_tracking();

    if (g_failures > 0) {
        std::println(stderr, "{} test check(s) failed.", g_failures);
        return 1;
    }
    std::println("All temporal cone tracking unit and video sequence tests passed.");
    return 0;
}
