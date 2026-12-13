#ifndef PIXEL_SOCIETY_SUPPORT_HPP
#define PIXEL_SOCIETY_SUPPORT_HPP

#include <filesystem>
#include <optional>
#include <string>

namespace society::support {

// An occasional support card on the setup screen. Shown no sooner than two weeks after the first launch and at most
// once every 180 days. Pressing O on the setup screen opts out for good. Never shown in smoke-test or headless runs.

struct State {
    std::optional<long long> firstSeenMs;
    std::optional<long long> lastShownMs;
    bool optedOut = false;
};

constexpr long long kFirstLaunchDelayMs = 14LL * 24 * 60 * 60 * 1000;
constexpr long long kShowIntervalMs = 180LL * 24 * 60 * 60 * 1000;

bool isDue(const State &state, long long nowMs);
State parse(const std::string &text);
std::string serialise(const State &state);

// $XDG_DATA_HOME/pixel-society/support-notice, falling back to ~/.local/share.
std::filesystem::path defaultPath();

// Records the first launch and returns true when the card is due (recorded as shown).
bool checkAndRecord(const std::filesystem::path &path, long long nowMs);

// Turns the card off for good.
void optOut(const std::filesystem::path &path);

} // namespace society::support

#endif
