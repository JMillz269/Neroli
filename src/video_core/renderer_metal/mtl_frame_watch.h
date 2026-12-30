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

    /// Where the made frames are between the two real ones around them, over many of them: 0.5
    /// is halfway, as it should be, and frames made for the pair before come out below 0. What they
    /// show from the real frame after them (2D, the other screen) does not count, nor do pictures
    /// that hardly move (noise alone gives 0.5).
    class Place {
    public:
        void Add(const Picture& before, const Picture& made, const Picture& after) {
            double along = 0.0, whole = 0.0;
            std::size_t pixels = 0;
            for (std::size_t i = 0; i < PIXELS; i++) {
                int off = 0;
                for (std::size_t c = 0; c < 3; c++) {
                    off = std::max(off, std::abs(static_cast<int>(made.rgb[i][c]) -
                                                 static_cast<int>(after.rgb[i][c])));
                }
                if (off <= 1) {
                    continue; // Shown from the real frame, or nothing changed
                }
                pixels++;
                for (std::size_t c = 0; c < 3; c++) {
                    const double step = static_cast<double>(after.rgb[i][c]) - before.rgb[i][c];
                    along += step * (static_cast<double>(made.rgb[i][c]) - before.rgb[i][c]);
                    whole += step * step;
                }
            }
            const double each = whole / static_cast<double>(std::max<std::size_t>(pixels, 1) * 3);
            if (pixels < PIXELS / 8 || each < 25.0 || each > 2500.0) {
                return; // Nearly still, or another scene
            }
            sum += along / whole;
            count++;
        }
        u32 Count() const {
            return count;
        }
        /// The average since the last call.
        double Take() {
            const double result = count > 0 ? sum / count : 0.0;
            sum = 0.0;
            count = 0;
            return result;
        }

    private:
        double sum = 0.0;
        u32 count = 0;
    };

    /// One color laid over the whole of a screen, the same amount everywhere.
    struct Veil {
        double amount = 0.0; ///< 0 to 1
        std::array<double, 3> color{};
    };

    /// Whether `veiled` is `plain` under a veil: an effect of the game (Majora's Mask 3D: grey for
    /// two single frames at the last hit on an enemy), and not a picture that does not belong.
    static std::optional<Veil> FindVeil(const Picture& plain, const Picture& veiled) {
        // What changed at all: the other screen and the border have no veil.
        std::array<bool, PIXELS> changed{};
        std::size_t count = 0;
        for (std::size_t i = 0; i < PIXELS; i++) {
            for (std::size_t c = 0; c < 3; c++) {
                changed[i] |= std::abs(static_cast<int>(plain.rgb[i][c]) -
                                       static_cast<int>(veiled.rgb[i][c])) > 12;
            }
            count += changed[i] ? 1 : 0;
        }
        if (count < PIXELS / 8) {
            return std::nullopt;
        }
        // Each channel: veiled = keep * plain + add.
        std::array<double, 3> keep{};
        std::array<double, 3> add{};
        double error = 0.0;
        for (std::size_t c = 0; c < 3; c++) {
            double x = 0.0, y = 0.0, xx = 0.0, xy = 0.0;
            for (std::size_t i = 0; i < PIXELS; i++) {
                if (changed[i]) {
                    const double a = plain.rgb[i][c];
                    const double b = veiled.rgb[i][c];
                    x += a;
                    y += b;
                    xx += a * a;
                    xy += a * b;
                }
            }
            const double n = static_cast<double>(count);
            const double spread = xx - x * x / n;
            if (spread < n * 25.0) {
                return std::nullopt; // One flat color: it fits anything
            }
            keep[c] = (xy - x * y / n) / spread;
            add[c] = (y - keep[c] * x) / n;
            for (std::size_t i = 0; i < PIXELS; i++) {
                if (changed[i]) {
                    const double off = keep[c] * plain.rgb[i][c] + add[c] - veiled.rgb[i][c];
                    error += off * off / (3.0 * n);
                }
            }
        }
        const auto [least, most] = std::minmax_element(keep.begin(), keep.end());
        if (*least < 0.2 || *most > 0.95 || *most - *least > 0.15 || error > 14.0 * 14.0) {
            return std::nullopt;
        }
        Veil veil;
        veil.amount = 1.0 - (keep[0] + keep[1] + keep[2]) / 3.0;
        for (std::size_t c = 0; c < 3; c++) {
            veil.color[c] = std::clamp(add[c] / (1.0 - keep[c]), 0.0, 255.0);
        }
        return veil;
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
