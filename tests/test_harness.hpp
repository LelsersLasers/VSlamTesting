#pragma once

#include <cmath>
#include <cstdint>
#include <print>
#include <source_location>
#include <string_view>

namespace test_harness {

inline int32_t& failure_count() noexcept {
    static int32_t count = 0;
    return count;
}

inline void reset_failures() noexcept {
    failure_count() = 0;
}

inline void record_check(
    bool condition,
    std::string_view expr,
    std::source_location loc = std::source_location::current()
) {
    if (!condition) {
        std::println(
            stderr,
            "[FAIL] {}:{} ({}): {}",
            loc.file_name(),
            loc.line(),
            loc.function_name(),
            expr
        );
        ++failure_count();
    }
}

template <typename A, typename B>
inline void record_eq(
    const A& lhs,
    const B& rhs,
    std::string_view lhs_expr,
    std::string_view rhs_expr,
    std::source_location loc = std::source_location::current()
) {
    if (!(lhs == rhs)) {
        std::println(
            stderr,
            "[FAIL] {}:{} ({}): {} == {} (got {} vs {})",
            loc.file_name(),
            loc.line(),
            loc.function_name(),
            lhs_expr,
            rhs_expr,
            lhs,
            rhs
        );
        ++failure_count();
    }
}

inline void record_near(
    double actual,
    double expected,
    double tol,
    std::string_view actual_expr,
    std::string_view expected_expr,
    std::source_location loc = std::source_location::current()
) {
    const double diff = std::abs(actual - expected);
    if (!std::isfinite(actual) || !std::isfinite(expected) || diff > tol) {
        std::println(
            stderr,
            "[FAIL] {}:{} ({}): |{} - {}| <= {} (actual={:.9g}, expected={:.9g}, diff={:.9g})",
            loc.file_name(),
            loc.line(),
            loc.function_name(),
            actual_expr,
            expected_expr,
            tol,
            actual,
            expected,
            diff
        );
        ++failure_count();
    }
}

} // namespace test_harness

#define VSLAM_EXPECT_TRUE(cond) \
    ::test_harness::record_check(static_cast<bool>(cond), #cond)

#define VSLAM_EXPECT_EQ(lhs, rhs) \
    ::test_harness::record_eq((lhs), (rhs), #lhs, #rhs)

#define VSLAM_EXPECT_NEAR(actual, expected, tol) \
    ::test_harness::record_near( \
        static_cast<double>(actual), \
        static_cast<double>(expected), \
        static_cast<double>(tol), \
        #actual, \
        #expected \
    )
