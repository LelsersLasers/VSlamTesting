#pragma once

#include <cstdint>
#include <unordered_map>
#include <vector>

#include "mapping/landmark_association.hpp"
#include "mapping/landmark_types.hpp"
#include "tracking/gated_association.hpp"

namespace mapping {

// Applies classified associations by fusing matched observations, recording ambiguous rejections,
// resolving inter-pass duplicate handoffs, and initializing new Tentative landmarks.
[[nodiscard]] std::vector<FrameLandmarkAssociation> apply_landmark_associations(
    std::vector<GlobalLandmark>& stored_landmarks,
    uint64_t& next_landmark_id,
    const LandmarkAssociationMatrices& matrices,
    const std::vector<ProjectedFrameObservation>& frame_obs,
    const tracking::GatedAssociationResult& classification,
    bool can_initialize_new_landmarks,
    bool allow_inter_pass_reobs,
    bool in_mapped_corridor,
    bool lap_already_completed,
    const std::unordered_map<utils::TrackId, utils::LandmarkId>& verified_closure_target_by_track,
    const GlobalMapConfig& config,
    GlobalMapDiagnostics& diag
);

// Detects and resolves duplicate landmarks that have converged to the same physical cone.
void deduplicate_converged_landmarks(
    std::vector<GlobalLandmark>& landmarks,
    uint64_t current_frame,
    bool allow_inter_pass_reobs,
    const GlobalMapConfig& config,
    GlobalMapDiagnostics& diag
);

} // namespace mapping
