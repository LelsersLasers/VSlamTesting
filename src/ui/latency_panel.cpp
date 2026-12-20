#include "ui/latency_panel.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <format>
#include <string>

#include <imgui.h>

namespace ui {

namespace {

constexpr float kBudgetBarHeightPx = 14.0f;
constexpr float kCellPadXPx = 6.0f;
constexpr float kCellPadYPx = 2.0f;
constexpr int kLatencyTableRowCount = 10; // 1 header + 9 stage rows

constexpr ImVec4 kColorHealthy(0.28f, 0.90f, 0.62f, 1.0f);
constexpr ImVec4 kColorWarning(1.00f, 0.78f, 0.22f, 1.0f);
constexpr ImVec4 kColorOverrun(1.00f, 0.34f, 0.34f, 1.0f);
constexpr ImVec4 kColorMuted(0.62f, 0.68f, 0.76f, 1.0f);
constexpr ImVec4 kColorPrimary(0.90f, 0.94f, 0.98f, 1.0f);

constexpr ImU32 kStageDetectionCol = IM_COL32(72, 162, 255, 235);
constexpr ImU32 kStageAssociationCol = IM_COL32(62, 214, 165, 235);
constexpr ImU32 kStageOdometryCol = IM_COL32(162, 138, 255, 235);
constexpr ImU32 kStageOptimizationCol = IM_COL32(255, 174, 72, 235);
constexpr ImU32 kStagePlanningCol = IM_COL32(236, 114, 186, 235);
constexpr ImU32 kStageUiCol = IM_COL32(150, 166, 188, 220);

[[nodiscard]] ImVec4 budget_health_color(
    double latency_ms,
    double frame_budget_ms,
    double warning_ratio
) noexcept {
    if (frame_budget_ms <= 0.0) {
        return kColorPrimary;
    }
    const double ratio = latency_ms / frame_budget_ms;
    if (ratio > 1.0) {
        return kColorOverrun;
    }
    if (ratio >= warning_ratio) {
        return kColorWarning;
    }
    return kColorHealthy;
}

void draw_stage_table_row(
    const char* label,
    const utils::LatencyStats& stats,
    ImVec4 label_color,
    ImVec4 value_color
) {
    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex(0);
    ImGui::PushStyleColor(ImGuiCol_Text, label_color);
    ImGui::TextUnformatted(label);
    ImGui::PopStyleColor();

    ImGui::PushStyleColor(ImGuiCol_Text, value_color);
    if (stats.empty()) {
        for (int col = 1; col <= 6; ++col) {
            ImGui::TableSetColumnIndex(col);
            ImGui::TextUnformatted("--");
        }
        ImGui::PopStyleColor();
        return;
    }

    ImGui::TableSetColumnIndex(1);
    ImGui::Text("%.2f", stats.latest_ms);
    ImGui::TableSetColumnIndex(2);
    ImGui::Text("%.2f", stats.window_mean_ms);
    ImGui::TableSetColumnIndex(3);
    ImGui::Text("%.2f", stats.p50_ms);
    ImGui::TableSetColumnIndex(4);
    ImGui::Text("%.2f", stats.p95_ms);
    ImGui::TableSetColumnIndex(5);
    ImGui::Text("%.2f", stats.window_max_ms);
    ImGui::TableSetColumnIndex(6);
    ImGui::Text("%.2f", stats.run_max_ms);
    ImGui::PopStyleColor();
}

void draw_stacked_budget_bar(
    const UiLatencySnapshot& lat,
    const utils::LatencyStats& display_stats
) {
    struct BarSegment {
        const char* name;
        double ms;
        ImU32 color;
    };

    const double ui_overhead_ms = std::max(
        lat.overlay_and_snapshot_ms,
        display_stats.empty() ? 0.0 : std::max(0.0, display_stats.window_mean_ms - lat.pipeline_e2e.window_mean_ms)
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

    // Scale bar to at least 1.25x the frame budget (or total mean latency if over budget) so the 100% mark is visible.
    const double budget_ms = lat.frame_budget_ms;
    const double scale_max_ms = std::max({
        1.0,
        budget_ms > 0.0 ? budget_ms * 1.25 : 0.0,
        total_bar_ms * 1.05
    });

    const ImVec2 avail = ImGui::GetContentRegionAvail();
    const float bar_w = std::max(120.0f, avail.x);
    const ImVec2 p0 = ImGui::GetCursorScreenPos();
    const ImVec2 p1(p0.x + bar_w, p0.y + kBudgetBarHeightPx);
    ImDrawList* draw_list = ImGui::GetWindowDrawList();

    draw_list->AddRectFilled(p0, p1, IM_COL32(22, 27, 36, 235), 3.0f);
    draw_list->AddRect(p0, p1, IM_COL32(62, 74, 92, 200), 3.0f);

    float cursor_x = p0.x + 1.0f;
    const float inner_w = std::max(0.0f, bar_w - 2.0f);
    for (const BarSegment& seg : segments) {
        const float seg_w = static_cast<float>((std::max(0.0, seg.ms) / scale_max_ms) * inner_w);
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

    if (budget_ms > 0.0) {
        const float budget_x = p0.x + 1.0f + static_cast<float>((budget_ms / scale_max_ms) * inner_w);
        if (budget_x > p0.x && budget_x < p1.x) {
            draw_list->AddLine(
                ImVec2(budget_x, p0.y - 1.0f),
                ImVec2(budget_x, p1.y + 1.0f),
                IM_COL32(255, 220, 120, 235),
                2.0f
            );
        }
    }

    ImGui::Dummy(ImVec2(bar_w, kBudgetBarHeightPx));
}

} // namespace

DisplayLatencyTracker::DisplayLatencyTracker(size_t window_frames)
    : window_(window_frames),
      overrun_ring_(std::max<size_t>(1, window_frames), uint8_t{0}) {}

void DisplayLatencyTracker::record(double display_e2e_ms, double frame_budget_ms) noexcept {
    this->window_.record(display_e2e_ms);

    const bool over =
        std::isfinite(display_e2e_ms) && frame_budget_ms > 0.0 && display_e2e_ms > frame_budget_ms;
    const uint8_t flag = over ? uint8_t{1} : uint8_t{0};
    if (this->overrun_window_count_ == this->overrun_ring_.size()) {
        this->window_overrun_count_ -= this->overrun_ring_[this->overrun_write_index_];
    } else {
        ++this->overrun_window_count_;
    }
    this->overrun_ring_[this->overrun_write_index_] = flag;
    this->overrun_write_index_ = (this->overrun_write_index_ + 1) % this->overrun_ring_.size();
    this->window_overrun_count_ += flag;
    this->total_overrun_count_ += flag;
}

void DisplayLatencyTracker::reset() noexcept {
    this->window_.reset();
    std::ranges::fill(this->overrun_ring_, uint8_t{0});
    this->overrun_write_index_ = 0;
    this->overrun_window_count_ = 0;
    this->window_overrun_count_ = 0;
    this->total_overrun_count_ = 0;
}

void draw_top_latency_summary(
    const VisionFrameData& vision_snapshot,
    const SlamFrameData& slam_snapshot,
    const DisplayLatencyTracker& display_tracker,
    const UiConfig& ui_config
) {
    const UiLatencySnapshot& lat = slam_snapshot.latency;
    const utils::LatencyStats display_stats = display_tracker.stats();
    const double e2e_ms = !display_stats.empty()
        ? display_stats.latest_ms
        : (vision_snapshot.has_capture_timestamp
               ? vision_snapshot.worker_end_to_end_ms
               : lat.pipeline_e2e.latest_ms);
    const double budget_ms = lat.frame_budget_ms;

    ImGui::Text(
        "Frame #%llu | Tracks: %zuC/%zuT/%zuK | Match: %zu | Amb: %zu | Det: %.1f ms | Assoc: %.1f ms |",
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
        ImGui::TextUnformatted("Opt: --");
        ImGui::PopStyleColor();
    } else if (lat.optimized_this_frame) {
        ImGui::Text("Opt: %.1f ms", lat.optimization_solve.latest_ms);
    } else {
        ImGui::PushStyleColor(ImGuiCol_Text, kColorMuted);
        ImGui::Text("Opt: %.1f* ms", lat.optimization_solve.latest_ms);
        ImGui::PopStyleColor();
    }

    ImGui::SameLine(0.0f, 4.0f);
    ImGui::TextUnformatted("|");
    ImGui::SameLine(0.0f, 4.0f);

    const ImVec4 e2e_color =
        budget_health_color(e2e_ms, budget_ms, ui_config.latency_budget_warning_ratio);
    ImGui::PushStyleColor(ImGuiCol_Text, e2e_color);
    if (budget_ms > 0.0) {
        const double util_pct = 100.0 * (e2e_ms / budget_ms);
        ImGui::Text("E2E: %.1f / %.1f ms (%.0f%%)", e2e_ms, budget_ms, util_pct);
    } else {
        ImGui::Text("E2E: %.1f ms", e2e_ms);
    }
    ImGui::PopStyleColor();
}

float compute_latency_panel_height(bool expanded) noexcept {
    if (!expanded) {
        return 0.0f;
    }
    const float text_h = ImGui::GetTextLineHeight();
    const float item_sp = ImGui::GetStyle().ItemSpacing.y;
    const float row_h = text_h + 2.0f * kCellPadYPx;
    const float table_h = static_cast<float>(kLatencyTableRowCount) * row_h + 8.0f;
    // Separator + summary line + stacked budget bar + metrics table + freshness footer
    return (2.0f * text_h) + kBudgetBarHeightPx + table_h + (5.0f * item_sp) + 6.0f;
}

void draw_latency_monitor_panel(
    const VisionFrameData& vision_snapshot,
    const SlamFrameData& slam_snapshot,
    const DisplayLatencyTracker& display_tracker,
    const UiConfig& ui_config,
    bool is_paused
) {
    const UiLatencySnapshot& lat = slam_snapshot.latency;
    const utils::LatencyStats display_stats = display_tracker.stats();
    const double budget_ms = lat.frame_budget_ms;
    const double target_fps = (budget_ms > 0.0) ? (1000.0 / budget_ms) : 0.0;
    const double p95_util_pct =
        (budget_ms > 0.0) ? (100.0 * lat.pipeline_e2e.p95_ms / budget_ms) : 0.0;
    const double overrun_pct = (lat.total_frames > 0)
        ? (100.0 * static_cast<double>(lat.total_overrun_count) /
           static_cast<double>(lat.total_frames))
        : 0.0;

    std::string age_str = "--";
    if (is_paused) {
        age_str = "PAUSED";
    } else if (vision_snapshot.has_capture_timestamp) {
        const double age_ms = utils::elapsed_ms(
            vision_snapshot.published_at,
            std::chrono::steady_clock::now()
        );
        age_str = std::format("{:.1f} ms", age_ms);
    }

    ImGui::Separator();

    const ImVec4 p95_col = budget_health_color(
        lat.pipeline_e2e.p95_ms,
        budget_ms,
        ui_config.latency_budget_warning_ratio
    );
    ImGui::Text(
        "Latency Monitor (win=%zu) | Budget: %.1f ms (%.1f FPS) |",
        lat.window_frames,
        budget_ms,
        target_fps
    );
    ImGui::SameLine(0.0f, 4.0f);
    ImGui::PushStyleColor(ImGuiCol_Text, p95_col);
    ImGui::Text("p95 Util: %.0f%%", p95_util_pct);
    ImGui::PopStyleColor();
    ImGui::SameLine(0.0f, 4.0f);
    ImGui::Text(
        "| Overruns: %llu/%llu (%.1f%%, win %llu) | Eff Rate: %.1f Hz | Data Age: %s",
        static_cast<unsigned long long>(lat.total_overrun_count),
        static_cast<unsigned long long>(lat.total_frames),
        overrun_pct,
        static_cast<unsigned long long>(lat.window_overrun_count),
        lat.effective_fps(),
        age_str.c_str()
    );

    draw_stacked_budget_bar(lat, display_stats);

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

        draw_stage_table_row("Detection (ROI + YOLO + Proj)", lat.detection, kColorPrimary, kColorPrimary);
        draw_stage_table_row("Association (Track + Map/LC)", lat.association, kColorPrimary, kColorPrimary);
        draw_stage_table_row("  Local Tracking", lat.tracking_association, kColorMuted, kColorMuted);
        draw_stage_table_row("  Map & Loop Closure", lat.map_association, kColorMuted, kColorMuted);
        draw_stage_table_row("Odometry (SE2 Reg)", lat.odometry, kColorPrimary, kColorPrimary);

        const std::string opt_label = std::format(
            "Optimization (Solves, N={})",
            lat.optimization_solve.total_samples
        );
        draw_stage_table_row(opt_label.c_str(), lat.optimization_solve, kColorPrimary, kColorPrimary);
        draw_stage_table_row("Planning (Track Recon)", lat.planning, kColorPrimary, kColorPrimary);

        const ImVec4 pipe_col = budget_health_color(
            lat.pipeline_e2e.p95_ms,
            budget_ms,
            ui_config.latency_budget_warning_ratio
        );
        draw_stage_table_row("End-to-End (Pipeline)", lat.pipeline_e2e, pipe_col, pipe_col);

        const ImVec4 disp_col = budget_health_color(
            display_stats.p95_ms,
            budget_ms,
            ui_config.latency_budget_warning_ratio
        );
        draw_stage_table_row("End-to-End (Capture -> GPU)", display_stats, disp_col, disp_col);

        ImGui::EndTable();
    }
    ImGui::PopStyleVar();

    ImGui::PushStyleColor(ImGuiCol_Text, kColorMuted);
    ImGui::Text(
        "Latest processed frames: Vision #%llu | SLAM #%llu | Last Opt #%llu | Last Plan #%llu | UI Prep: %.2f ms",
        static_cast<unsigned long long>(vision_snapshot.frame_index),
        static_cast<unsigned long long>(slam_snapshot.frame_index),
        static_cast<unsigned long long>(lat.latest_optimized_frame),
        static_cast<unsigned long long>(lat.latest_planned_frame),
        lat.overlay_and_snapshot_ms
    );
    ImGui::PopStyleColor();
}

} // namespace ui
