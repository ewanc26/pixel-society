#include "support.hpp"

#include <cstdlib>
#include <fstream>
#include <iterator>
#include <sstream>

namespace society::support {

bool isDue(const State &state, long long nowMs) {
    if (state.optedOut || !state.firstSeenMs) return false;
    if (nowMs - *state.firstSeenMs < kFirstLaunchDelayMs) return false;
    return !state.lastShownMs || nowMs - *state.lastShownMs >= kShowIntervalMs;
}

State parse(const std::string &text) {
    State state;
    std::istringstream lines(text);
    std::string line;
    while (std::getline(lines, line)) {
        auto eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string key = line.substr(0, eq), value = line.substr(eq + 1);
        try {
            if (key == "first_seen_ms") {
                long long v = std::stoll(value);
                if (v >= 0) state.firstSeenMs = v;
            } else if (key == "last_shown_ms") {
                long long v = std::stoll(value);
                if (v >= 0) state.lastShownMs = v;
            } else if (key == "opted_out") {
                state.optedOut = value == "1";
            }
        } catch (const std::exception &) {
            // A damaged line is ignored.
        }
    }
    return state;
}

std::string serialise(const State &state) {
    std::ostringstream out;
    if (state.firstSeenMs) out << "first_seen_ms=" << *state.firstSeenMs << "\n";
    if (state.lastShownMs) out << "last_shown_ms=" << *state.lastShownMs << "\n";
    out << "opted_out=" << (state.optedOut ? 1 : 0) << "\n";
    return out.str();
}

std::filesystem::path defaultPath() {
    namespace fs = std::filesystem;
    fs::path base;
    if (const char *xdg = std::getenv("XDG_DATA_HOME"); xdg && *xdg) base = xdg;
    else if (const char *home = std::getenv("HOME"); home && *home) base = fs::path(home) / ".local" / "share";
    else base = fs::temp_directory_path();
    return base / "pixel-society" / "support-notice";
}

static State load(const std::filesystem::path &path) {
    std::ifstream in(path);
    if (!in) return {};
    return parse(std::string(std::istreambuf_iterator<char>(in), {}));
}

static void save(const std::filesystem::path &path, const State &state) {
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    std::ofstream(path) << serialise(state);
}

bool checkAndRecord(const std::filesystem::path &path, long long nowMs) {
    State state = load(path);
    if (!state.firstSeenMs) state.firstSeenMs = nowMs;
    bool due = isDue(state, nowMs);
    if (due) state.lastShownMs = nowMs;
    save(path, state);
    return due;
}

void optOut(const std::filesystem::path &path) {
    State state = load(path);
    state.optedOut = true;
    save(path, state);
}

} // namespace society::support
