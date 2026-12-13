#include "support.hpp"

#include <cstdio>
#include <filesystem>

using namespace society::support;

namespace {
constexpr long long kDay = 24LL * 60 * 60 * 1000;
constexpr long long kT0 = 1'000'000'000'000LL;
int failures = 0;

void check(bool ok, const char *what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}
} // namespace

int main() {
    State s;
    check(!isDue(s, kT0 + 1000 * kDay), "no card before a first launch is recorded");
    s.firstSeenMs = kT0;
    check(!isDue(s, kT0 + 13 * kDay), "no card in the first two weeks");
    check(isDue(s, kT0 + 14 * kDay), "a card after two weeks");
    s.lastShownMs = kT0 + 14 * kDay;
    check(!isDue(s, kT0 + 14 * kDay + 179 * kDay), "at most once every 180 days");
    check(isDue(s, kT0 + 14 * kDay + 180 * kDay), "again after 180 days");
    s.optedOut = true;
    check(!isDue(s, kT0 + 1000 * kDay), "the opt-out is permanent");

    State round = parse(serialise(s));
    check(round.firstSeenMs == s.firstSeenMs && round.lastShownMs == s.lastShownMs && round.optedOut,
          "state round-trips through its file format");
    State damaged = parse("first_seen_ms=x\nlast_shown_ms=-1\nopted_out=yes\n");
    check(!damaged.firstSeenMs && !damaged.lastShownMs && !damaged.optedOut, "damaged lines are ignored");

    auto dir = std::filesystem::temp_directory_path() / "pixel-society-support-test";
    std::filesystem::remove_all(dir);
    auto path = dir / "support-notice";
    check(!checkAndRecord(path, kT0), "first launch records the date and shows nothing");
    check(!checkAndRecord(path, kT0 + 13 * kDay), "still nothing at day 13");
    check(checkAndRecord(path, kT0 + 14 * kDay), "due at day 14");
    check(!checkAndRecord(path, kT0 + 15 * kDay), "not again the next day");
    optOut(path);
    check(!checkAndRecord(path, kT0 + 900 * kDay), "the opt-out holds on later launches");
    std::filesystem::remove_all(dir);

    if (failures) std::printf("%d failure(s)\n", failures);
    return failures ? 1 : 0;
}
