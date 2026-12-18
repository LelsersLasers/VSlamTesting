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
#include <Eigen/Geometry>
#include <opencv2/videoio.hpp>
#include <yaml-cpp/yaml.h>

#include "camera/camera_calibration.hpp"
#include "camera/ground_projector.hpp"
#include "config/camera_config_io.hpp"
#include "perception/cone_detector.hpp"
#include "perception/detection_projector.hpp"
#include "perception/roi_mask.hpp"
#include "perception/yolo_cone_detector.hpp"
#include "tracking/cone_tracker.hpp"
#include "tracking/gated_association.hpp"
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

camera::CameraCalibration make_test_calibration() {
    const std::string yaml_path =
        std::filesystem::exists("input/bcn_trackdrive/camera_config.yaml")
            ? "input/bcn_trackdrive/camera_config.yaml"
            : "../input/bcn_trackdrive/camera_config.yaml";
    return config::load_camera_calibration(yaml_path);
}

camera::LocalConeObservation make_obs(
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

    return camera::LocalConeObservation{
        .detection_id = utils::DetectionId{det_id},
        .position = utils::pos2d(x_m, y_m),
        .covariance = utils::cov2d(cov),
        .color = color,
        .confidence = confidence,
        .bbox = camera::ImageRect{400, 400, 30, 50},
        .base_uv = camera::PixelPoint{415.0f, 450.0f},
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
            .min_ambiguous_col_separation = utils::length(0.15)
        }
    );
    EXPECT_TRUE(gated.row_matched_col[0] == 0);
    EXPECT_TRUE(gated.col_matched_row[0] == 0);
    EXPECT_TRUE(gated.col_ambiguous_row[1] == 0);
    EXPECT_TRUE(!gated.col_matched_row[2].has_value() && !gated.col_ambiguous_row[2].has_value());
}

void test_ground_to_pixel_roundtrip() {
    const camera::CameraCalibration cal = make_test_calibration();
    const camera::GroundProjector mapper(cal);

    std::vector<perception::ConeDetection> dets = {
        perception::ConeDetection{
            .id = utils::DetectionId{1},
            .bbox = cv::Rect(600, 520, 40, 70),
            .base_uv = cv::Point2f(620.0f, 590.0f),
            .color = perception::ConeColor::Blue,
            .confidence = 0.92f
        },
        perception::ConeDetection{
            .id = utils::DetectionId{2},
            .bbox = cv::Rect(600, 500, 48, 90),
            .base_uv = cv::Point2f(620.0f, 590.0f),
            .color = perception::ConeColor::BigOrange,
            .confidence = 0.92f
        }
    };

    const std::vector<camera::LocalConeObservation> obs =
        perception::project_detections_to_ground(mapper, dets);
    EXPECT_TRUE(obs.size() == 2);
    if (obs.size() == 2) {
        EXPECT_TRUE(obs[0].detection_id == utils::DetectionId{1});
        EXPECT_TRUE(obs[0].sigma_u_px > 0.0);
        EXPECT_TRUE(obs[0].sigma_v_px > 0.0);

        // 1. Verify exact pixel roundtrips for both small (Blue) and BigOrange cones.
        const std::optional<camera::PixelPoint> reprojected_blue =
            mapper.project_ground_to_pixel(obs[0].position, obs[0].color);
        const std::optional<camera::PixelPoint> reprojected_big =
            mapper.project_ground_to_pixel(obs[1].position, obs[1].color);
        EXPECT_TRUE(reprojected_blue.has_value());
        EXPECT_TRUE(reprojected_big.has_value());
        if (reprojected_blue.has_value() && reprojected_big.has_value()) {
            EXPECT_TRUE(std::abs(reprojected_blue->x - 620.0f) < 1.0e-2f);
            EXPECT_TRUE(std::abs(reprojected_blue->y - 590.0f) < 1.0e-2f);
            EXPECT_TRUE(std::abs(reprojected_big->x - 620.0f) < 1.0e-2f);
            EXPECT_TRUE(std::abs(reprojected_big->y - 590.0f) < 1.0e-2f);
        }

        // 2. Verify that both ground positions are shifted radially outward from the camera mount
        // by their respective physical cone base radii (0.114 m vs. 0.1425 m) along the viewing ray.
        const Eigen::Vector2d cam_xy_m =
            utils::siValue(mapper.camera_to_vehicle().mount_position()).head<2>();
        const Eigen::Vector2d blue_xy_m = utils::siValue(obs[0].position);
        const Eigen::Vector2d big_xy_m = utils::siValue(obs[1].position);
        const Eigen::Vector2d unit_xy = (blue_xy_m - cam_xy_m).normalized();
        const Eigen::Vector2d diff_big_blue = big_xy_m - blue_xy_m;
        const double expected_radius_diff_m =
            utils::siValue(perception::BIG_ORANGE_CONE_BASE_RADIUS) -
            utils::siValue(perception::SMALL_CONE_BASE_RADIUS);
        EXPECT_TRUE((diff_big_blue - expected_radius_diff_m * unit_xy).norm() < 1.0e-12);

        // Removing the small cone radius offset must project back to the exact front-edge pixel (620, 590) with zero radius.
        const utils::Position2d front_edge_pos = utils::pos2d(
            blue_xy_m - utils::siValue(perception::SMALL_CONE_BASE_RADIUS) * unit_xy
        );
        const std::optional<camera::PixelPoint> raw_front_uv =
            mapper.project_ground_to_pixel(front_edge_pos, utils::length(0.0));
        EXPECT_TRUE(raw_front_uv.has_value());
        if (raw_front_uv.has_value()) {
            EXPECT_TRUE(std::abs(raw_front_uv->x - 620.0f) < 1.0e-2f);
            EXPECT_TRUE(std::abs(raw_front_uv->y - 590.0f) < 1.0e-2f);
        }

        // 3. Check analytical covariance propagation (including radial-unit-vector tangent Jacobian)
        // against central finite differences of (u, v, pitch, roll).
        camera::UncertaintyConfig unc_cfg;
        unc_cfg.covariance_regularization = utils::area(0.0);
        const camera::GroundProjector clean_mapper(cal, unc_cfg);
        const camera::LocalConeObservation big_obs =
            perception::project_detections_to_ground(clean_mapper, std::array{dets[1]}).front();

        auto eval_ground = [&](double du_px, double dv_px, double dpitch_rad, double droll_rad) {
            camera::CameraCalibration pert_cal = cal;
            // Dynamic vehicle chassis pitch/roll perturbations rotate the vehicle-frame ray:
            // $\mathbf{r}_v(\delta\theta, \delta\phi) \approx (I + [\delta\phi\,\mathbf{e}_x + \delta\theta\,\mathbf{e}_y]_\times)\,\mathbf{r}_v$.
            const Eigen::Vector3d ray_cam(
                (620.0 + du_px - pert_cal.cx_px) / pert_cal.fx_px,
                (590.0 + dv_px - pert_cal.cy_px) / pert_cal.fy_px,
                1.0
            );
            Eigen::Vector3d ray_veh =
                mapper.camera_to_vehicle().camera_to_vehicle_ray(ray_cam);
            const Eigen::Vector3d omega(droll_rad, dpitch_rad, 0.0);
            ray_veh += omega.cross(ray_veh);

            Eigen::Vector3d cam_pos_m =
                utils::siValue(mapper.camera_to_vehicle().mount_position());
            cam_pos_m += omega.cross(cam_pos_m);
            const Eigen::Vector2d front_m =
                cam_pos_m.head<2>() - (cam_pos_m.z() / ray_veh.z()) * ray_veh.head<2>();
            const double r_m = utils::siValue(perception::BIG_ORANGE_CONE_BASE_RADIUS);
            return (front_m + r_m * ray_veh.head<2>().normalized()).eval();
        };

        constexpr double eps_px = 1.0e-4;
        constexpr double eps_ang = 1.0e-6;
        Eigen::Matrix<double, 2, 4> num_jac;
        num_jac.col(0) = (eval_ground(eps_px, 0.0, 0.0, 0.0) - eval_ground(-eps_px, 0.0, 0.0, 0.0)) / (2.0 * eps_px);
        num_jac.col(1) = (eval_ground(0.0, eps_px, 0.0, 0.0) - eval_ground(0.0, -eps_px, 0.0, 0.0)) / (2.0 * eps_px);
        num_jac.col(2) = (eval_ground(0.0, 0.0, eps_ang, 0.0) - eval_ground(0.0, 0.0, -eps_ang, 0.0)) / (2.0 * eps_ang);
        num_jac.col(3) = (eval_ground(0.0, 0.0, 0.0, eps_ang) - eval_ground(0.0, 0.0, 0.0, -eps_ang)) / (2.0 * eps_ang);

        const double sigma_pitch_rad = utils::siValue(unc_cfg.dynamic_pitch_sigma);
        const double sigma_roll_rad = utils::siValue(unc_cfg.dynamic_roll_sigma);
        const Eigen::Vector4d input_var(
            big_obs.sigma_u_px * big_obs.sigma_u_px,
            big_obs.sigma_v_px * big_obs.sigma_v_px,
            sigma_pitch_rad * sigma_pitch_rad,
            sigma_roll_rad * sigma_roll_rad
        );
        const Eigen::Matrix2d expected_cov_m2 =
            num_jac * input_var.asDiagonal() * num_jac.transpose();
        EXPECT_TRUE(
            (utils::siValue(big_obs.covariance) - expected_cov_m2).cwiseAbs().maxCoeff() < 1.0e-9
        );
    }
}

void test_track_confirmation_and_identity_retention() {
    const camera::CameraCalibration cal = make_test_calibration();
    tracking::ConeTracker tracker(cal);
    const utils::Duration dt = utils::duration(1.0 / 24.0);

    // Simulate a left-boundary Blue cone and right-boundary Yellow cone approaching at 6 m/s.
    utils::TrackId blue_id{};
    utils::TrackId yellow_id{};

    for (int32_t frame = 0; frame < 6; ++frame) {
        const double x_m = 12.0 - 6.0 * (static_cast<double>(frame) / 24.0);
        const double prev_x_m = 12.0 - 6.0 * (static_cast<double>(frame - 1) / 24.0);
        const std::vector<camera::LocalConeObservation> obs = {
            make_obs(1, x_m,  1.8, perception::ConeColor::Blue),
            make_obs(2, x_m, -1.8, perception::ConeColor::Yellow)
        };

        const tracking::TrackingResult res =
            tracker.update(obs, utils::FrameIndex{static_cast<uint64_t>(frame + 1)}, dt);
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
    const camera::CameraCalibration cal = make_test_calibration();
    tracking::ConeTracker tracker(cal);
    const utils::Duration dt = utils::duration(1.0 / 24.0);

    // Confirm a Blue cone track over 3 frames.
    utils::TrackId confirmed_blue_id{};
    for (int32_t f = 0; f < 3; ++f) {
        const double x_m = 10.0 - 0.20 * static_cast<double>(f);
        const tracking::TrackingResult res = tracker.update(
            {make_obs(1, x_m, 1.5, perception::ConeColor::Blue)},
            utils::FrameIndex{static_cast<uint64_t>(f + 1)},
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
        utils::FrameIndex{4},
        dt
    );

    // Neither observation should hijack the confirmed Blue track.
    for (const tracking::ObservationAssociation& assoc : res.observation_associations) {
        EXPECT_TRUE(assoc.status == tracking::AssociationStatus::NewTrack);
        EXPECT_TRUE(assoc.track_id != confirmed_blue_id);
    }
}

void test_ambiguous_match_rejection() {
    const camera::CameraCalibration cal = make_test_calibration();
    tracking::ConeTracker tracker(cal);
    const utils::Duration dt = utils::duration(1.0 / 24.0);

    // Establish a confirmed Blue track moving at -4.8 m/s along X_v (0.20 m per frame).
    for (int32_t f = 0; f < 3; ++f) {
        const double x_m = 10.0 - 0.20 * static_cast<double>(f);
        (void)tracker.update(
            {make_obs(1, x_m, 1.5, perception::ConeColor::Blue)},
            utils::FrameIndex{static_cast<uint64_t>(f + 1)},
            dt
        );
    }

    // Frame 4: Present two distinct Blue observations symmetrically straddling the predicted
    // position (9.4, 1.5) at y = 1.5 +/- 0.16 m with identical covariances.
    const tracking::TrackingResult res = tracker.update(
        {
            make_obs(1, 9.4, 1.66, perception::ConeColor::Blue, 0.20, 0.20),
            make_obs(2, 9.4, 1.34, perception::ConeColor::Blue, 0.20, 0.20)
        },
        utils::FrameIndex{4},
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
            utils::FrameIndex{static_cast<uint64_t>(f + 1)},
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
        utils::FrameIndex{4},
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
            utils::FrameIndex{static_cast<uint64_t>(f + 1)},
            dt
        );
    }
    const tracking::TrackingResult neighbor_res = neighbor_tracker.update(
        {
            make_obs(1, 9.4, 1.50, perception::ConeColor::Blue, 0.15, 0.15),
            make_obs(2, 9.4, 2.25, perception::ConeColor::Blue, 0.15, 0.15)
        },
        utils::FrameIndex{4},
        dt
    );
    EXPECT_TRUE(neighbor_res.diagnostics.matched_count == 2);
    EXPECT_TRUE(neighbor_res.diagnostics.ambiguous_count == 0);
}

void test_occlusion_recovery_and_fov_exit() {
    const camera::CameraCalibration cal = make_test_calibration();
    tracking::ConeTracker tracker(cal);
    const utils::Duration dt = utils::duration(1.0 / 24.0);

    // Confirm a cone over 3 frames moving at -4.8 m/s (-0.20 m/frame).
    utils::TrackId original_id{};
    double pre_miss_vel_var = 0.0;
    for (int32_t f = 0; f < 3; ++f) {
        const double x_m = 8.0 - 0.20 * static_cast<double>(f);
        const tracking::TrackingResult res = tracker.update(
            {make_obs(1, x_m, 1.2, perception::ConeColor::Blue)},
            utils::FrameIndex{static_cast<uint64_t>(f + 1)},
            dt
        );
        original_id = res.tracks.front().id;
        pre_miss_vel_var = res.tracks.front().state_covariance(2, 2);
    }

    // Miss 1 frame -> track stays Confirmed in Coasting status and velocity variance grows.
    const tracking::TrackingResult miss1 = tracker.update({}, utils::FrameIndex{4}, dt);
    EXPECT_TRUE(miss1.tracks.size() == 1);
    EXPECT_TRUE(miss1.tracks[0].id == original_id);
    EXPECT_TRUE(miss1.tracks[0].state == tracking::TrackState::Confirmed);
    EXPECT_TRUE(miss1.tracks[0].last_status == tracking::AssociationStatus::Coasting);
    EXPECT_TRUE(miss1.tracks[0].state_covariance(2, 2) > pre_miss_vel_var);

    // Miss a 2nd frame -> track transitions to Lost while remaining in tracker memory, and velocity variance grows again.
    const tracking::TrackingResult miss2 = tracker.update({}, utils::FrameIndex{5}, dt);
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
        utils::FrameIndex{6},
        dt
    );
    EXPECT_TRUE(recovered.tracks.size() == 1);
    EXPECT_TRUE(recovered.tracks[0].id == original_id);
    EXPECT_TRUE(recovered.tracks[0].state == tracking::TrackState::Confirmed);
    EXPECT_TRUE(recovered.tracks[0].last_status == tracking::AssociationStatus::Matched);

    // Spawn a tentative track right in front of the camera that immediately passes behind X_cam.
    (void)tracker.update(
        {make_obs(2, 0.72, 0.2, perception::ConeColor::Yellow)},
        utils::FrameIndex{7},
        dt
    );
    const tracking::TrackingResult after_fov_exit = tracker.update({}, utils::FrameIndex{8}, dt);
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
    const perception::RoiConfig roi_config = config::load_roi_config(config_root);
    const perception::RoiMask roi_mask(roi_config);
    const camera::CameraCalibration camera_cal =
        config::load_camera_calibration(config_root);
    const camera::GroundProjector local_mapper(camera_cal);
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
        const std::vector<camera::LocalConeObservation> obs =
            perception::project_detections_to_ground(local_mapper, dets);
        const tracking::TrackingResult res =
            tracker.update(obs, utils::FrameIndex{static_cast<uint64_t>(f + 1)}, dt);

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
        const std::vector<camera::LocalConeObservation> obs =
            perception::project_detections_to_ground(local_mapper, dets);
        const tracking::TrackingResult res =
            tracker.update(obs, utils::FrameIndex{static_cast<uint64_t>(f + 1)}, dt);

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

void test_cwna_semigroup_fps_invariance_cornering_and_nan_gating() {
    camera::CameraCalibration cal;
    cal.fx_px = 800.0;
    cal.fy_px = 800.0;
    cal.cx_px = 640.0;
    cal.cy_px = 360.0;
    cal.hfov = utils::degAngle(90.0);
    cal.position = utils::pos3d(1.0, 0.0, 1.0);
    cal.pitch = utils::degAngle(10.0);

    tracking::ConeTrackerConfig cfg;
    cfg.position_process_variance_floor = utils::area(0.0);
    cfg.longitudinal_accel_sigma = utils::acceleration(10.0);
    cfg.lateral_accel_sigma = utils::acceleration(10.0);
    cfg.yaw_accel_sigma = utils::angularAcceleration(0.0);
    cfg.yaw_rate_sigma = utils::angularSpeed(0.0);
    cfg.maneuver_correlation_time = utils::duration(0.80);
    cfg.initial_velocity_sigma = utils::speed(0.0);
    cfg.default_ego_forward_speed = utils::speed(0.0);
    cfg.coasting_velocity_damping = 1.0;
    cfg.max_tentative_misses = 32;
    cfg.max_lost_misses = 32;
    cfg.max_out_of_fov_misses = 32;

    // 1. Chapman-Kolmogorov semigroup FPS invariance:
    //    Propagating over total blackout horizon T = 0.20 s at 5 Hz (1 step of 0.20 s),
    //    20 Hz (4 steps of 0.05 s), or 100 Hz (20 steps of 0.01 s) must yield identical
    //    4x4 state covariance (position, cross-covariance, and velocity blocks).
    auto run_horizon_subdivided = [&](size_t num_steps, double total_time_s) -> Eigen::Matrix4d {
        tracking::ConeTracker tracker(cal, cfg);
        const utils::Duration step_dt =
            utils::duration(total_time_s / static_cast<double>(num_steps));
        camera::LocalConeObservation obs;
        obs.detection_id = utils::DetectionId{1};
        obs.position = utils::pos2d(8.0, 0.0);
        obs.covariance = utils::cov2d(1.0e-8 * Eigen::Matrix2d::Identity());
        obs.color = perception::ConeColor::Blue;
        obs.confidence = 0.9f;
        (void)tracker.update({obs}, utils::FrameIndex{1}, step_dt);
        tracking::TrackingResult pred{};
        for (size_t k = 0; k < num_steps; ++k) {
            pred = tracker.update({}, utils::FrameIndex{k + 2}, step_dt);
        }
        EXPECT_TRUE(pred.tracks.size() == size_t{1});
        return pred.tracks.empty() ? Eigen::Matrix4d::Zero() : pred.tracks[0].state_covariance;
    };

    constexpr double horizon_s = 0.20;
    const double spectral_s = 0.80 * 100.0; // tau_a * sigma_a^2 = 80.0 m^2/s^3
    const Eigen::Matrix4d cov_5hz = run_horizon_subdivided(1, horizon_s);
    const Eigen::Matrix4d cov_20hz = run_horizon_subdivided(4, horizon_s);
    const Eigen::Matrix4d cov_100hz = run_horizon_subdivided(20, horizon_s);

    EXPECT_TRUE(std::abs(cov_5hz(2, 2) - spectral_s * horizon_s) < 1.0e-9);
    EXPECT_TRUE(std::abs(cov_5hz(0, 2) - 0.5 * spectral_s * horizon_s * horizon_s) < 1.0e-9);
    EXPECT_TRUE(
        std::abs(cov_5hz(0, 0) - (1.0 / 3.0) * spectral_s * horizon_s * horizon_s * horizon_s) <
        1.0e-7
    );
    EXPECT_TRUE((cov_5hz - cov_20hz).cwiseAbs().maxCoeff() < 1.0e-7);
    EXPECT_TRUE((cov_5hz - cov_100hz).cwiseAbs().maxCoeff() < 1.0e-7);

    // 2. High-curvature S-bend / hairpin yaw-rate reversal identity continuity:
    //    Simulate a vehicle traveling at 11 m/s reversing yaw rate from -0.85 rad/s to +1.05 rad/s
    //    at 30 Hz and confirm static world cones retain unbroken TrackIds throughout the maneuver.
    {
        tracking::ConeTracker corner_tracker(cal);
        const std::vector<std::pair<Eigen::Vector2d, perception::ConeColor>> world_cones = {
            {Eigen::Vector2d(16.0,  1.8), perception::ConeColor::Blue},
            {Eigen::Vector2d(16.0, -1.8), perception::ConeColor::Yellow},
            {Eigen::Vector2d(19.5,  2.1), perception::ConeColor::Blue},
            {Eigen::Vector2d(19.5, -1.5), perception::ConeColor::Yellow}
        };
        Eigen::Vector2d veh_pos(0.0, 0.0);
        double veh_yaw = 0.0;
        constexpr double dt_s = 1.0 / 30.0;
        std::unordered_map<size_t, utils::TrackId> established_ids;

        for (int f = 0; f < 26; ++f) {
            const double omega = (f < 8)
                ? -0.45
                : (-0.45 + 1.50 * std::min(1.0, static_cast<double>(f - 8) / 10.0));
            const double speed = 10.5;
            if (f > 0) {
                veh_pos += dt_s * speed * Eigen::Vector2d(std::cos(veh_yaw), std::sin(veh_yaw));
                veh_yaw += dt_s * omega;
            }
            const Eigen::Rotation2Dd rot(-veh_yaw);
            std::vector<camera::LocalConeObservation> frame_obs;
            std::vector<size_t> visible_cone_indices;
            for (size_t i = 0; i < world_cones.size(); ++i) {
                const Eigen::Vector2d loc = rot * (world_cones[i].first - veh_pos);
                if (loc.x() >= 2.0 && loc.norm() <= 22.0 &&
                    std::abs(std::atan2(loc.y(), loc.x())) <= 0.72) {
                    frame_obs.push_back(make_obs(
                        static_cast<uint64_t>(f * 10 + i + 1),
                        loc.x(),
                        loc.y(),
                        world_cones[i].second,
                        0.12,
                        0.08
                    ));
                    visible_cone_indices.push_back(i);
                }
            }
            const tracking::TrackingResult tr = corner_tracker.update(
                frame_obs,
                utils::FrameIndex{static_cast<uint64_t>(f + 1)},
                utils::duration(dt_s)
            );
            for (size_t k = 0; k < visible_cone_indices.size(); ++k) {
                const uint64_t det_id = static_cast<uint64_t>(f * 10 + visible_cone_indices[k] + 1);
                for (const tracking::ConeTrack& t : tr.tracks) {
                    if (t.matched_detection_id == utils::DetectionId{det_id}) {
                        const size_t c_idx = visible_cone_indices[k];
                        if (f == 4) {
                            established_ids[c_idx] = t.id;
                        } else if (f > 4 && established_ids.contains(c_idx)) {
                            EXPECT_TRUE(t.id == established_ids[c_idx]);
                        }
                    }
                }
            }
        }
        EXPECT_TRUE(established_ids.size() == world_cones.size());
    }

    // 3. NaN observation covariance must not pass Mahalanobis gating.
    tracking::ConeTracker nan_tracker(cal, cfg);
    camera::LocalConeObservation good_obs;
    good_obs.detection_id = utils::DetectionId{1};
    good_obs.position = utils::pos2d(8.0, 0.0);
    good_obs.covariance = utils::cov2d(0.04 * Eigen::Matrix2d::Identity());
    good_obs.color = perception::ConeColor::Blue;
    good_obs.confidence = 0.9f;
    (void)nan_tracker.update({good_obs}, utils::FrameIndex{1}, utils::duration(0.04));

    camera::LocalConeObservation nan_obs = good_obs;
    nan_obs.detection_id = utils::DetectionId{2};
    Eigen::Matrix2d nan_cov = Eigen::Matrix2d::Identity();
    nan_cov(0, 0) = std::numeric_limits<double>::quiet_NaN();
    nan_obs.covariance = utils::cov2d(nan_cov);
    const tracking::TrackingResult nan_res =
        nan_tracker.update({nan_obs}, utils::FrameIndex{2}, utils::duration(0.04));
    EXPECT_TRUE(nan_res.diagnostics.matched_count == size_t{0});

    // 4. Current-observation vs coasting-state accessors on ConeTrack:
    //    Verify current_observation_or_state_position() and current_observation_or_state_covariance()
    //    return the exact projective measurement on matched frames (missed_frames == 0) and fall back
    //    to the predicted Kalman state on coasting or synthetically constructed tracks.
    {
        tracking::ConeTracker acc_tracker(cal);
        constexpr double dt_acc_s = 1.0 / 24.0;
        const Eigen::Vector2d p0(12.0, 2.5);
        const Eigen::Vector2d p1(11.6, 2.4);
        Eigen::Matrix2d ray_cov = Eigen::Matrix2d::Zero();
        ray_cov(0, 0) = 1.25;
        ray_cov(1, 1) = 0.02;

        const camera::LocalConeObservation obs0{
            .detection_id = utils::DetectionId{100},
            .position = utils::pos2d(p0),
            .covariance = utils::cov2d(ray_cov),
            .color = perception::ConeColor::Yellow,
            .confidence = 0.92f
        };
        const camera::LocalConeObservation obs1{
            .detection_id = utils::DetectionId{101},
            .position = utils::pos2d(p1),
            .covariance = utils::cov2d(ray_cov),
            .color = perception::ConeColor::Yellow,
            .confidence = 0.92f
        };
        (void)acc_tracker.update({obs0}, utils::FrameIndex{1}, utils::duration(dt_acc_s));
        const tracking::TrackingResult tr1 =
            acc_tracker.update({obs1}, utils::FrameIndex{2}, utils::duration(dt_acc_s));
        EXPECT_TRUE(tr1.tracks.size() == size_t{1});
        if (!tr1.tracks.empty()) {
            const tracking::ConeTrack& t = tr1.tracks.front();
            EXPECT_TRUE(
                (utils::siValue(t.current_observation_or_state_position()) - p1).norm() < 1.0e-12
            );
            EXPECT_TRUE(
                (utils::siValue(t.current_observation_or_state_covariance()) - ray_cov)
                    .cwiseAbs()
                    .maxCoeff() < 1.0e-12
            );
        }

        const tracking::TrackingResult coast_tr =
            acc_tracker.update({}, utils::FrameIndex{3}, utils::duration(dt_acc_s));
        EXPECT_TRUE(coast_tr.tracks.size() == size_t{1});
        if (!coast_tr.tracks.empty()) {
            const tracking::ConeTrack& ct = coast_tr.tracks.front();
            EXPECT_TRUE(ct.missed_frames == 1);
            EXPECT_TRUE(
                (utils::siValue(ct.current_observation_or_state_position()) -
                 utils::siValue(ct.position))
                    .norm() < 1.0e-12
            );
        }

        tracking::ConeTrack synthetic_track{};
        synthetic_track.position = utils::pos2d(6.5, -1.2);
        EXPECT_TRUE(
            (utils::siValue(synthetic_track.current_observation_or_state_position()) -
             Eigen::Vector2d(6.5, -1.2))
                .norm() < 1.0e-12
        );
    }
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
    test_cwna_semigroup_fps_invariance_cornering_and_nan_gating();
    test_video_sequence_tracking();

    if (g_failures > 0) {
        std::println(stderr, "{} test check(s) failed.", g_failures);
        return 1;
    }
    std::println("All temporal cone tracking unit and video sequence tests passed.");
    return 0;
}
