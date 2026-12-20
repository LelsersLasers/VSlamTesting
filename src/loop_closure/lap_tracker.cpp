#include "loop_closure/lap_tracker.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_map>

#include "loop_closure/constellation_matcher.hpp"

namespace loop_closure {

void LapTracker::reset() noexcept {
    this->lap_tracking_initialized_ = false;
    this->initial_start_frame_ = 1;
    this->current_lap_start_frame_ = 1;
    this->start_pose_ = geometry::Pose2d::identity();
    this->prev_pose_ = geometry::Pose2d::identity();
    this->total_arc_length_m_ = 0.0;
    this->current_lap_arc_length_m_ = 0.0;
    this->last_full_se2_arc_length_m_ = 0.0;
    this->has_full_se2_lock_history_ = false;
    this->max_excursion_from_start_m_ = 0.0;
    this->departed_start_zone_ = false;
    this->completed_lap_count_ = 0;
    this->first_lap_completion_frame_.reset();
}

bool LapTracker::update_post_association(
    uint64_t current_frame,
    const geometry::Pose2d& current_pose,
    std::span<const mapping::GlobalLandmark> landmarks,
    std::span<const mapping::FrameLandmarkAssociation> associations,
    const LoopClosureConfig& config,
    LoopClosureResult& result
) {
    // 1. Initialize or advance cumulative trajectory distance and excursion from lap start.
    if (!this->lap_tracking_initialized_) {
        this->lap_tracking_initialized_ = true;
        this->initial_start_frame_ = current_frame;
        this->current_lap_start_frame_ = current_frame;
        this->start_pose_ = current_pose;
        this->prev_pose_ = current_pose;
    } else {
        const double step_m =
            utils::siValue(utils::distance(this->prev_pose_.translation, current_pose.translation));
        const bool is_reloc_snap =
            (result.closure_triggered_this_frame || result.relocalized_from_tracking_loss) &&
            result.diagnostics.pose_translation_correction >
                config.reloc_jump_arc_skip_threshold;
        if (!is_reloc_snap &&
            std::isfinite(step_m) &&
            step_m <= utils::siValue(config.max_valid_odometry_step)) {
            this->total_arc_length_m_ += step_m;
            this->current_lap_arc_length_m_ += step_m;
        }
        this->prev_pose_ = current_pose;

        const double dist_from_start_m =
            utils::siValue(utils::distance(this->start_pose_.translation, current_pose.translation));
        this->max_excursion_from_start_m_ =
            std::max(this->max_excursion_from_start_m_, dist_from_start_m);
        if (this->max_excursion_from_start_m_ >=
                utils::siValue(config.min_lap_excursion_distance) &&
            this->current_lap_arc_length_m_ >=
                config.start_departure_min_arc_fraction *
                    utils::siValue(config.min_lap_arc_length)) {
            this->departed_start_zone_ = true;
        }
    }

    // 2. Count active inter-pass landmark matches and start-zone Confirmed landmark matches.
    std::unordered_map<utils::LandmarkId, const mapping::GlobalLandmark*> lm_by_id;
    lm_by_id.reserve(landmarks.size());
    for (const mapping::GlobalLandmark& lm : landmarks) {
        if (lm.is_active()) {
            lm_by_id.emplace(lm.id, &lm);
        }
    }

    const double start_lm_radius_m = utils::siValue(config.start_zone_landmark_radius);
    size_t inter_pass_matches = 0;
    size_t start_zone_matches = 0;
    uint64_t earliest_matched_frame =
        (result.earliest_matched_frame > 0) ? result.earliest_matched_frame : current_frame;
    std::optional<utils::PoseId> earliest_pose_id = result.earliest_matched_pose_id;

    for (const mapping::FrameLandmarkAssociation& assoc : associations) {
        if (assoc.outcome != mapping::LandmarkAssociationOutcome::MatchedExisting ||
            !assoc.landmark_id.has_value()) {
            continue;
        }
        const auto it = lm_by_id.find(*assoc.landmark_id);
        if (it == lm_by_id.end()) {
            continue;
        }
        const mapping::GlobalLandmark& lm = *it->second;
        if (current_frame < lm.created_frame + config.reobservation_min_frame_gap) {
            continue;
        }
        ++inter_pass_matches;
        if (lm.created_frame < earliest_matched_frame) {
            earliest_matched_frame = lm.created_frame;
            earliest_pose_id = lm.created_pose_id;
        }

        const double lm_dist_to_start_m =
            utils::siValue(utils::distance(lm.position, this->start_pose_.translation));
        const bool is_start_zone_landmark =
            (lm.status == mapping::LandmarkStatus::Confirmed) &&
            (lm.created_frame <= this->initial_start_frame_ + config.start_zone_max_frame ||
             lm_dist_to_start_m <= start_lm_radius_m);
        if (is_start_zone_landmark) {
            ++start_zone_matches;
        }
    }

    const bool has_inter_pass_activity =
        result.closure_triggered_this_frame || inter_pass_matches > 0;
    if (has_inter_pass_activity) {
        if (result.closure_triggered_this_frame || inter_pass_matches >= 2) {
            this->record_full_se2_lock();
        }
        if (earliest_matched_frame < current_frame) {
            result.earliest_matched_frame = earliest_matched_frame;
            result.earliest_matched_pose_id = earliest_pose_id;
        }
    }

    // 3. Evaluate verified lap completion using confirmed start-zone map correspondences.
    bool lap_completed_now = false;
    const double veh_dist_to_start_m =
        utils::siValue(utils::distance(current_pose.translation, this->start_pose_.translation));
    const double start_dyaw_rad = std::abs(
        wrap_angle_rad(utils::siValue(current_pose.yaw) - utils::siValue(this->start_pose_.yaw))
    );
    const bool ready_for_lap_completion =
        this->departed_start_zone_ &&
        (current_frame >= this->current_lap_start_frame_ + config.min_lap_frames) &&
        (this->current_lap_arc_length_m_ >= utils::siValue(config.min_lap_arc_length));

    if (ready_for_lap_completion &&
        start_zone_matches >= config.min_lap_completion_landmarks &&
        veh_dist_to_start_m <= utils::siValue(config.start_finish_gate_radius) &&
        start_dyaw_rad <= utils::siValue(config.max_start_heading_diff)) {
        lap_completed_now = true;
        ++this->completed_lap_count_;
        if (!this->first_lap_completion_frame_.has_value()) {
            this->first_lap_completion_frame_ = current_frame;
        }
        this->current_lap_start_frame_ = current_frame;
        this->current_lap_arc_length_m_ = 0.0;
        this->max_excursion_from_start_m_ = 0.0;
        this->departed_start_zone_ = false;
    }

    result.diagnostics.active_inter_pass_matches = inter_pass_matches;
    result.diagnostics.start_zone_matches = start_zone_matches;
    result.diagnostics.lap_completed = (this->completed_lap_count_ > 0);
    result.diagnostics.lap_completed_this_frame = lap_completed_now;
    result.diagnostics.completed_lap_count = this->completed_lap_count_;
    result.diagnostics.first_lap_completion_frame = this->first_lap_completion_frame_;
    result.diagnostics.current_lap_distance = utils::length(this->current_lap_arc_length_m_);
    result.diagnostics.total_distance = utils::length(this->total_arc_length_m_);
    return has_inter_pass_activity;
}

} // namespace loop_closure
