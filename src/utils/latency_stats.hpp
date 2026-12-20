#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace utils {

using SteadyTimePoint = std::chrono::steady_clock::time_point;

// Returns non-negative elapsed wall-clock milliseconds between two monotonic timestamps.
[[nodiscard]] inline double elapsed_ms(
    SteadyTimePoint start,
    SteadyTimePoint end
) noexcept {
    const double ms = std::chrono::duration<double, std::milli>(end - start).count();
    return std::max(0.0, ms);
}

// Monotonic cursor timer for contiguous, non-overlapping pipeline stage measurements.
class StageClock {
public:
    StageClock() noexcept
        : start_(std::chrono::steady_clock::now()),
          lap_(this->start_) {}

    // Returns elapsed milliseconds since the previous lap_ms() call (or construction)
    // and advances the lap cursor to now.
    [[nodiscard]] double lap_ms() noexcept {
        const SteadyTimePoint now = std::chrono::steady_clock::now();
        const double ms = elapsed_ms(this->lap_, now);
        this->lap_ = now;
        return ms;
    }

    // Returns total elapsed milliseconds since construction without advancing the lap cursor.
    [[nodiscard]] double total_ms() const noexcept {
        return elapsed_ms(this->start_, std::chrono::steady_clock::now());
    }

    [[nodiscard]] SteadyTimePoint start_time() const noexcept {
        return this->start_;
    }

private:
    SteadyTimePoint start_;
    SteadyTimePoint lap_;
};

// Rolling-window and cumulative run latency statistics (in milliseconds) for a single metric.
struct LatencyStats {
    double latest_ms{0.0};
    double window_mean_ms{0.0};
    double p50_ms{0.0};
    double p95_ms{0.0};
    double window_max_ms{0.0};
    double run_mean_ms{0.0};
    double run_max_ms{0.0};
    size_t window_samples{0};
    uint64_t total_samples{0};

    [[nodiscard]] constexpr bool empty() const noexcept {
        return this->total_samples == 0;
    }
};

// Computes a linearly interpolated quantile in [0, 1] from a non-empty sorted span.
[[nodiscard]] double compute_percentile_sorted(
    std::span<const double> sorted_samples,
    double quantile
) noexcept;

// Fixed-capacity ring buffer providing O(1) latency recording and on-demand percentile summaries.
class RollingLatencyWindow {
public:
    explicit RollingLatencyWindow(size_t capacity = 120);

    // Records a latency sample in milliseconds (ignores non-finite values; clamps negatives to 0).
    void record(double sample_ms) noexcept;

    // Clears all buffered samples and cumulative run statistics while preserving window capacity.
    void reset() noexcept;

    [[nodiscard]] size_t capacity() const noexcept {
        return this->samples_.size();
    }

    [[nodiscard]] uint64_t total_samples() const noexcept {
        return this->total_samples_;
    }

    // Computes rolling-window mean/p50/p95/max and cumulative run mean/max.
    [[nodiscard]] LatencyStats stats() const;

private:
    std::vector<double> samples_{};
    size_t write_index_{0};
    size_t window_count_{0};
    double latest_ms_{0.0};
    double total_sum_ms_{0.0};
    double run_max_ms_{0.0};
    uint64_t total_samples_{0};
};

// Fixed-capacity rolling counter tracking frame-budget overruns over both a sliding window and the full run.
class RollingOverrunCounter {
public:
    explicit RollingOverrunCounter(size_t capacity = 120);

    // Records whether the latest frame exceeded its target budget in O(1) time.
    void record(bool over_budget) noexcept;

    // Resets rolling and cumulative counts while preserving window capacity.
    void reset() noexcept;

    [[nodiscard]] size_t window_samples() const noexcept {
        return this->window_count_;
    }

    [[nodiscard]] uint64_t window_overruns() const noexcept {
        return this->window_overruns_;
    }

    [[nodiscard]] uint64_t total_overruns() const noexcept {
        return this->total_overruns_;
    }

private:
    std::vector<uint8_t> ring_{};
    size_t write_index_{0};
    size_t window_count_{0};
    uint64_t window_overruns_{0};
    uint64_t total_overruns_{0};
};

} // namespace utils
