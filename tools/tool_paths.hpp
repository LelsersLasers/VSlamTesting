#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>

namespace tools {

// Resolves a repository-relative path whether invoked from the repo root, build/, or tools/<name>/.
[[nodiscard]] inline std::string resolve_repo_relative_path(std::string_view relative_path) {
    namespace fs = std::filesystem;
    const fs::path rel{relative_path};
    for (const fs::path& prefix : {fs::path{"."}, fs::path{".."}, fs::path{"../.."}}) {
        const fs::path candidate = (prefix == ".") ? rel : (prefix / rel);
        if (fs::exists(candidate)) {
            return candidate.string();
        }
    }
    return std::string(relative_path);
}

// Resolves the CLI video path argument or falls back to a repository-relative default video.
[[nodiscard]] inline std::string resolve_video_path(
    int32_t argc,
    char** argv,
    std::string_view default_relative_path = "input/bcn_trackdrive/video.mp4"
) {
    if (argc > 1) {
        return argv[1];
    }
    return resolve_repo_relative_path(default_relative_path);
}

} // namespace tools
