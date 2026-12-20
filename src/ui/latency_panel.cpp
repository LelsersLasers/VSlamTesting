#include "ui/latency_panel.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <format>
#include <string>

#include <imgui.h>

namespace ui {

namespace {

constexpr float kBreakdownBarHeightPx = 14.0f;
constexpr float kCellPadXPx = 6.0f;
constexpr float kCellPadYPx = 2.0f;
constexpr int kLatencyTableRowCount = 10; // 1 header + 9 stage rows

constexpr ImVec4 kColorMuted(0.62f, 0.68f, 0.76f, 1.0f);
constexpr ImVec4 kColorPrimary(0.90f, 0.94f, 0.98f, 1.0f);

constexpr ImU32 kStageDetectionCol = IM_COL32(72, 162, 255, 235);
constexpr ImU32 kStageAssociationCol = IM_COL32(62, 214, 165, 235);
constexpr ImU32 kStageOdometryCol = IM_COL32(162, 138, 255, 235);
constexpr ImU32 kStageOptimizationCol = IM_COL32(255, 174, 72, 235);
constexpr ImU32 kStagePlanningCol = IM_COL32(236, 114, 186, 235);
constexpr ImU32 kStageUiCol = IM_COL32(150, 166, 188, 220);

void draw_stage_table_row(
    const char* label,
    const utils::LatencyStats& stats,
    ImVec4 text_color
) {
    ImGui::TableNextRow();
    ImGui::PushStyleColor(ImGuiCol_Text, text_color);
    ImGui::TableSetColumnIndex(0);
    ImGui::TextUnformatted(label);

    if (stats.empty()) {
        for (int col = 1; col <= 6; ++col) {
            ImGui::TableSetColumnIndex(col);
            ImGui::TextUnformatted("    --");
        }
        ImGui::PopStyleColor();
        return;
    }

    ImGui::TableSetColumnIndex(1);
    ImGui::Text("%6.2f", stats.latest_ms);
    ImGui::TableSetColumnIndex(2);
    ImGui::Text("%6.2f", stats.window_mean_ms);
    ImGui::TableSetColumnIndex(3);
    ImGui::Text("%6.2f", stats.p50_ms);
    ImGui::TableSetColumnIndex(4);
    ImGui::Text("%6.2f", stats.p95_ms);
    ImGui::TableSetColumnIndex(5);
    ImGui::Text("%6.2f", stats.window_max_ms);
    ImGui::TableSetColumnIndex(6);
    ImGui::Text("%6.2f", stats.run_max_ms);
    ImGui::PopStyleColor();
}

void draw_stage_breakdown_bar(
    const UiLatencySnapshot& lat,
    const utils::LatencyStats& display_e2e_stats
) {
    struct BarSegment {
        const char* name;
        double ms;
        ImU32 color;
    };

    const double ui_overhead_ms = std::max(
        lat.overlay_and_snapshot_ms,
        display_e2e_stats.empty()
            ? 0.0
            : std::max(0.0, display_e2e_stats.window_mean_ms - lat.pipeline_e2e.window_mean_ms)
    );
    const std::array<BarSegment, 6> segments{{
        {"Det", lat.detection.window_mean_ms, kStageDetectionCol},
        {"Assoc", lat.association.window_mean_ms, kStageAssociationCol},
        {"Odo", lat.odometry.window_mean_ms, kStageOdometryCol},
        {"Opt", lat.optimization_all.window_mean_ms, kStageOptimizationCol},
        {"Plan", lat.planning.window_mean_ms, kStagePlanningCol},
        {"UI", ui_overhead_ms, kStageUiCol}
    }};

    double total_bar_ms = 0.0;
    for (const BarSegment& seg : segments) {
        total_bar_ms += std::max(0.0, seg.ms);
    }

    const ImVec2 avail = ImGui::GetContentRegionAvail();
    const float bar_w = std::max(120.0f, avail.x);
    const ImVec2 p0 = ImGui::GetCursorScreenPos();
    const ImVec2 p1(p0.x + bar_w, p0.y + kBreakdownBarHeightPx);
    ImDrawList* draw_list = ImGui::GetWindowDrawList();

    draw_list->AddRectFilled(p0, p1, IM_COL32(22, 27, 36, 235), 3.0f);
    draw_list->AddRect(p0, p1, IM_COL32(62, 74, 92, 200), 3.0f);

    if (total_bar_ms > 0.0) {
        float cursor_x = p0.x + 1.0f;
        const float inner_w = std::max(0.0f, bar_w - 2.0f);
        for (const BarSegment& seg : segments) {
            const float seg_w =
                static_cast<float>((std::max(0.0, seg.ms) / total_bar_ms) * inner_w);
            if (seg_w < 0.5f) {
                continue;
            }
            const float x_end = std::min(p1.x - 1.0f, cursor_x + seg_w);
            draw_list->AddRectFilled(
                ImVec2(cursor_x, p0.y + 1.0f),
                ImVec2(x_end, p1.y - 1.0f),
                seg.color
            );
            if (seg_w >= 34.0f) {
                draw_list->AddText(
                    ImVec2(cursor_x + 3.0f, p0.y),
                    IM_COL32(12, 16, 22, 240),
                    seg.name
                );
            }
            cursor_x = x_end;
        }
    }

    ImGui::Dummy(ImVec2(bar_w, kBreakdownBarHeightPx));
}

} // namespace

void draw_top_latency_summary(
    const VisionFrameData& vision_snapshot,
    const SlamFrameData& slam_snapshot,
    const utils::LatencyStats& display_e2e_stats
) {
    const UiLatencySnapshot& lat = slam_snapshot.latency;
    const double e2e_ms = !display_e2e_stats.empty()
        ? display_e2e_stats.latest_ms
        : (vision_snapshot.has_capture_timestamp
               ? vision_snapshot.worker_end_to_end_ms
               : lat.pipeline_e2e.latest_ms);

    ImGui::Text(
        "Frame #%5llu | Tracks: %2zuC/%2zuT/%2zuK | Match: %2zu | Amb: %2zu | Det: %5.1f ms | Assoc: %5.1f ms |",
        static_cast<unsigned long long>(vision_snapshot.frame_index),
        vision_snapshot.confirmed_tracks,
        vision_snapshot.tentative_tracks,
        vision_snapshot.coasting_count,
        vision_snapshot.matched_count,
        vision_snapshot.ambiguous_count,
        lat.detection.latest_ms,
        lat.association.latest_ms
    );

    ImGui::SameLine(0.0f, 4.0f);
    if (lat.optimization_solve.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, kColorMuted);
        ImGui::TextUnformatted("Opt:    --  ms");
        ImGui::PopStyleColor();
    } else if (lat.optimized_this_frame) {
        ImGui::Text("Opt: %5.1f  ms", lat.optimization_solve.latest_ms);
    } else {
        ImGui::PushStyleColor(ImGuiCol_Text, kColorMuted);
        ImGui::Text("Opt: %5.1f* ms", lat.optimization_solve.latest_ms);
        ImGui::PopStyleColor();
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Optimization skipped on this frame; showing last solve duration.");
        }
    }

    ImGui::SameLine(0.0f, 4.0f);
    ImGui::Text("| E2E: %5.1f ms", e2e_ms);
}

float compute_latency_panel_height(bool expanded) noexcept {
    if (!expanded) {
        return 0.0f;
    }
    const float text_h = ImGui::GetTextLineHeight();
    const float item_sp = ImGui::GetStyle().ItemSpacing.y;
    const float row_h = text_h + 2.0f * kCellPadYPx;
    const float table_h = static_cast<float>(kLatencyTableRowCount) * row_h + 8.0f;
    // Separator + summary line + stage breakdown bar + metrics table + freshness footer
    return (2.0f * text_h) + kBreakdownBarHeightPx + table_h + (5.0f * item_sp) + 6.0f;
}

void draw_latency_monitor_panel(
    const VisionFrameData& vision_snapshot,
    const SlamFrameData& slam_snapshot,
    const utils::LatencyStats& display_e2e_stats,
    bool is_paused
) {
    const UiLatencySnapshot& lat = slam_snapshot.latency;

    std::string age_str = "      --";
    if (is_paused) {
        age_str = "  PAUSED";
    } else if (vision_snapshot.has_capture_timestamp) {
        const double age_ms = utils::elapsed_ms(
            vision_snapshot.published_at,
            std::chrono::steady_clock::now()
        );
        age_str = std::format("{:5.1f} ms", age_ms);
    }

    ImGui::Separator();
    ImGui::Text(
        "Latency Monitor (window=%3zu, frames=%5llu) | Data Age: %s",
        lat.window_frames,
        static_cast<unsigned long long>(lat.total_frames),
        age_str.c_str()
    );

    draw_stage_breakdown_bar(lat, display_e2e_stats);

    ImGui::PushStyleVar(ImGuiStyleVar_CellPadding, ImVec2(kCellPadXPx, kCellPadYPx));
    constexpr ImGuiTableFlags tbl_flags =
        ImGuiTableFlags_BordersInnerV | ImGuiTableFlags_RowBg |
        ImGuiTableFlags_SizingStretchProp;
    if (ImGui::BeginTable("##WorkspaceLatencyTable", 7, tbl_flags)) {
        ImGui::TableSetupColumn("Stage (ms)", ImGuiTableColumnFlags_WidthStretch, 2.5f);
        ImGui::TableSetupColumn("Last", ImGuiTableColumnFlags_WidthStretch, 0.9f);
        ImGui::TableSetupColumn("Mean", ImGuiTableColumnFlags_WidthStretch, 0.9f);
        ImGui::TableSetupColumn("p50", ImGuiTableColumnFlags_WidthStretch, 0.9f);
        ImGui::TableSetupColumn("p95", ImGuiTableColumnFlags_WidthStretch, 0.9f);
        ImGui::TableSetupColumn("Max(W)", ImGuiTableColumnFlags_WidthStretch, 0.95f);
        ImGui::TableSetupColumn("Max(Run)", ImGuiTableColumnFlags_WidthStretch, 1.0f);
        ImGui::TableHeadersRow();

        draw_stage_table_row("Detection (ROI + YOLO + Proj)", lat.detection, kColorPrimary);
        draw_stage_table_row("Association (Track + Map/LC)", lat.association, kColorPrimary);
        draw_stage_table_row("  Local Tracking", lat.tracking_association, kColorMuted);
        draw_stage_table_row("  Map & Loop Closure", lat.map_association, kColorMuted);
        draw_stage_table_row("Odometry (SE2 Reg)", lat.odometry, kColorPrimary);

        const std::string opt_label = std::format(
            "Optimization (Solves, N={})",
            lat.optimization_solve.total_samples
        );
        draw_stage_table_row(opt_label.c_str(), lat.optimization_solve, kColorPrimary);
        draw_stage_table_row("Planning (Track Recon)", lat.planning, kColorPrimary);
        draw_stage_table_row("End-to-End (Pipeline)", lat.pipeline_e2e, kColorPrimary);
        draw_stage_table_row("End-to-End (Capture -> GPU)", display_e2e_stats, kColorPrimary);

        ImGui::EndTable();
    }
    ImGui::PopStyleVar();

    ImGui::PushStyleColor(ImGuiCol_Text, kColorMuted);
    ImGui::Text(
        "Latest processed frames: Vision #%5llu | SLAM #%5llu | Last Opt #%5llu | Last Plan #%5llu | UI Prep: %5.2f ms",
        static_cast<unsigned long long>(vision_snapshot.frame_index),
        static_cast<unsigned long long>(slam_snapshot.frame_index),
        static_cast<unsigned long long>(lat.latest_optimized_frame),
        static_cast<unsigned long long>(lat.latest_planned_frame),
        lat.overlay_and_snapshot_ms
    );
    ImGui::PopStyleColor();
}

} // namespace ui
