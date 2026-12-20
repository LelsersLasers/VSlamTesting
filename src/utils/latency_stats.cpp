#include "utils/latency_stats.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

namespace utils {

double compute_percentile_sorted(
    std::span<const double> sorted_samples,
    double quantile
) noexcept {
    if (sorted_samples.empty()) {
        return 0.0;
    }
    if (sorted_samples.size() == 1) {
        return sorted_samples.front();
    }

    const double q = std::clamp(quantile, 0.0, 1.0);
    const double pos = q * static_cast<double>(sorted_samples.size() - 1);
    const auto lo = static_cast<size_t>(std::floor(pos));
    const auto hi = static_cast<size_t>(std::ceil(pos));
    const double frac = pos - static_cast<double>(lo);
    return sorted_samples[lo] + frac * (sorted_samples[hi] - sorted_samples[lo]);
}

RollingLatencyWindow::RollingLatencyWindow(size_t capacity)
    : samples_(std::max<size_t>(1, capacity), 0.0) {}

void RollingLatencyWindow::record(double sample_ms) noexcept {
    if (!std::isfinite(sample_ms)) {
        return;
    }
    const double clamped_ms = std::max(0.0, sample_ms);

    this->samples_[this->write_index_] = clamped_ms;
    this->write_index_ = (this->write_index_ + 1) % this->samples_.size();
    if (this->window_count_ < this->samples_.size()) {
        ++this->window_count_;
    }

    this->latest_ms_ = clamped_ms;
    this->total_sum_ms_ += clamped_ms;
    this->run_max_ms_ = std::max(this->run_max_ms_, clamped_ms);
    ++this->total_samples_;
}

void RollingLatencyWindow::reset() noexcept {
    std::ranges::fill(this->samples_, 0.0);
    this->write_index_ = 0;
    this->window_count_ = 0;
    this->latest_ms_ = 0.0;
    this->total_sum_ms_ = 0.0;
    this->run_max_ms_ = 0.0;
    this->total_samples_ = 0;
}

LatencyStats RollingLatencyWindow::stats() const {
    LatencyStats out{};
    if (this->window_count_ == 0 || this->total_samples_ == 0) {
        return out;
    }

    std::vector<double> sorted(
        this->samples_.begin(),
        this->samples_.begin() + static_cast<std::ptrdiff_t>(this->window_count_)
    );
    const double window_sum = std::accumulate(sorted.begin(), sorted.end(), 0.0);
    std::ranges::sort(sorted);

    out.latest_ms = this->latest_ms_;
    out.window_mean_ms = window_sum / static_cast<double>(this->window_count_);
    out.p50_ms = compute_percentile_sorted(sorted, 0.50);
    out.p95_ms = compute_percentile_sorted(sorted, 0.95);
    out.window_max_ms = sorted.back();
    out.run_mean_ms = this->total_sum_ms_ / static_cast<double>(this->total_samples_);
    out.run_max_ms = this->run_max_ms_;
    out.window_samples = this->window_count_;
    out.total_samples = this->total_samples_;
    return out;
}

RollingOverrunCounter::RollingOverrunCounter(size_t capacity)
    : ring_(std::max<size_t>(1, capacity), uint8_t{0}) {}

void RollingOverrunCounter::record(bool over_budget) noexcept {
    const uint8_t flag = over_budget ? uint8_t{1} : uint8_t{0};
    if (this->window_count_ == this->ring_.size()) {
        this->window_overruns_ -= this->ring_[this->write_index_];
    } else {
        ++this->window_count_;
    }
    this->ring_[this->write_index_] = flag;
    this->write_index_ = (this->write_index_ + 1) % this->ring_.size();
    this->window_overruns_ += flag;
    this->total_overruns_ += flag;
}

void RollingOverrunCounter::reset() noexcept {
    std::ranges::fill(this->ring_, uint8_t{0});
    this->write_index_ = 0;
    this->window_count_ = 0;
    this->window_overruns_ = 0;
    this->total_overruns_ = 0;
}

} // namespace utils
