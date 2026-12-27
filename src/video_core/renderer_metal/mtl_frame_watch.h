// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include <algorithm>
#include <array>
#include <cstdlib>
#include <deque>
#include <optional>
#include <string>
#include "common/common_types.h"

namespace Metal {

/// Looks at small copies of the frames the display shows, in the order it shows them, for one that
/// does not belong: unlike the frames before and after it, which are alike. With Write Log only: a
/// frame that flashes by is over in 17 ms, and nobody can say afterwards what it was. Plain C++,
/// so it can be tested without a GPU.
class FrameWatch {
public:
    static constexpr u32 WIDTH = 64;
    static constexpr u32 HEIGHT = 30;
    static constexpr std::size_t PIXELS = WIDTH * HEIGHT;

    struct Picture {
        std::array<std::array<u8, 3>, PIXELS> rgb{};
        const char* kind = "";
        double shown = 0.0; ///< When it reached the screen (seconds)
    };
    struct Stray {
        Picture before, stray, after;
        u32 frames = 0;     ///< How many frames in a row did not belong
        double off = 0.0;   ///< How much of the picture was different, 0 to 1
        double apart = 0.0; ///< The same between the frames before and after
    };

    /// The next frame. A stray one is reported once the picture is back.
    std::optional<Stray> Add(const Picture& next) {
        // A pause in between: what comes now has nothing to do with what was there.
        if (!shown.empty() &&
            (next.shown < shown.back().shown || next.shown - shown.back().shown > 0.25)) {
            shown.clear();
        }
        shown.push_back(next);
        if (shown.size() > MOST_FRAMES + 2) {
            shown.pop_front();
        }
        // The shortest way back first: `frames` that differ from those on both sides of them.
        for (std::size_t frames = 1; frames + 2 <= shown.size(); frames++) {
            const std::size_t first = shown.size() - 2 - frames;
            const double apart = Different(shown[first], shown.back());
            if (apart > 0.12) {
                continue;
            }
            double off = 1.0;
            std::size_t worst = first + 1;
            double most = 0.0;
            for (std::size_t i = first + 1; i + 1 < shown.size(); i++) {
                const double here =
                    std::min(Different(shown[first], shown[i]), Different(shown[i], shown.back()));
                off = std::min(off, here);
                if (here > most) {
                    most = here;
                    worst = i;
                }
            }
            if (off < 0.15 || off < 3.0 * apart) {
                continue;
            }
            Stray found{shown[first],
                        shown[worst],
                        shown.back(),
                        static_cast<u32>(frames),
                        most,
                        apart};
            shown.erase(shown.begin(), shown.end() - 1);
            return found;
        }
        return std::nullopt;
    }

    /// How much of the picture differs, 0 to 1.
    static double Different(const Picture& a, const Picture& b) {
        std::size_t count = 0;
        for (std::size_t i = 0; i < PIXELS; i++) {
            int most = 0;
            for (std::size_t c = 0; c < 3; c++) {
                most = std::max(most, std::abs(static_cast<int>(a.rgb[i][c]) -
                                               static_cast<int>(b.rgb[i][c])));
            }
            count += most > 32 ? 1 : 0;
        }
        return static_cast<double>(count) / static_cast<double>(PIXELS);
    }

    /// The picture for the log: a byte per pixel (3 bits red, 3 green, 2 blue), as base64.
    static std::string Text(const Picture& picture) {
        static constexpr char DIGITS[] =
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        static_assert(PIXELS % 3 == 0);
        const auto byte = [&](std::size_t i) {
            const auto& p = picture.rgb[i];
            return static_cast<u32>((p[0] & 0xE0) | ((p[1] >> 3) & 0x1C) | (p[2] >> 6));
        };
        std::string text;
        text.reserve(PIXELS / 3 * 4);
        for (std::size_t i = 0; i < PIXELS; i += 3) {
            const u32 bits = (byte(i) << 16) | (byte(i + 1) << 8) | byte(i + 2);
            for (int shift = 18; shift >= 0; shift -= 6) {
                text.push_back(DIGITS[(bits >> shift) & 63]);
            }
        }
        return text;
    }

private:
    static constexpr std::size_t MOST_FRAMES = 5; ///< In a row, 83 ms at 60 frames a second
    std::deque<Picture> shown;
};

} // namespace Metal
