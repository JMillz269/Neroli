// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <vector>
#include "common/common_types.h"
#include "common/vector_math.h"

// Which draw of the frame before is the same object as a draw of this frame, for the motion
// vectors. Without anything of Metal, so it can be tested without a GPU.

namespace Metal {

/// The float uniforms of a draw: where its object and the camera are is in there, wherever the
/// game keeps it.
using DrawUniforms = std::array<Common::Vec4f, 96>;

/// How far apart the float uniforms of two draws are (squared, values out of range left out). It
/// may stop once it is more than `limit`. In lanes, so that the compiler can do four at once.
inline f32 UniformDistance(const DrawUniforms& a, const DrawUniforms& b, f32 limit = 1.0e30f) {
    constexpr f32 MOST = 1.0e6f;
    static_assert(sizeof(DrawUniforms) == 96 * 4 * sizeof(f32));
    const f32* x = &a[0].x;
    const f32* y = &b[0].x;
    f32 total = 0.0f;
    for (std::size_t block = 0; block < 96 * 4 && total <= limit; block += 48) {
        std::array<f32, 4> sum{};
        for (std::size_t i = block; i < block + 48; i += 4) {
            for (std::size_t lane = 0; lane < 4; ++lane) {
                const f32 u = x[i + lane];
                const f32 v = y[i + lane];
                const bool counts = (u > -MOST) & (u < MOST) & (v > -MOST) & (v < MOST);
                const f32 off = counts ? u - v : 0.0f;
                sum[lane] += off * off;
            }
        }
        total += sum[0] + sum[1] + sum[2] + sum[3];
    }
    return total;
}

/// Tells the twins of a mesh drawn several times apart (item boxes and coins of Mario Kart 7, the
/// posts of a town), by where each of them should be now.
///
/// The order they are drawn in does not say it: a game leaves out those out of view and sorts the
/// see-through ones by distance, and then each one after that took the place of its neighbour. It
/// looks right, as they are all the same, but it is drawn half way to the neighbour in the made
/// frame. Nor does the closest one: under way they often move further from one frame to the next
/// than they are apart. But they go on as they did: the step a draw made last, added once more,
/// lands next to where it is now, and much further from its twins.
class MotionTwins {
public:
    static constexpr u32 NONE = ~0u;

    /// A draw of the frame before.
    struct Before {
        const DrawUniforms* uniforms = nullptr; ///< As they were
        const DrawUniforms* expected = nullptr; ///< As they should be now (Expect)
        bool taken = false;                     ///< Another draw of this frame is it
    };
    struct Choice {
        std::size_t index = 0; ///< Which of the draws of the frame before
        bool sure = false;     ///< Otherwise none of them fits clearly
    };

    /// `before`: those of its kind in the frame before. `camera`: how far (UniformDistance) draws
    /// move from frame to frame by the camera alone, less than 0 when that is not known.
    ///
    /// Only what tells them apart is compared: values that are not the same for all of them. The
    /// registers also hold what draws before left there, a character's bones for example, which
    /// moves but says nothing about this mesh. Of the values that differ it is the fourth of each
    /// register, where matrices have the place: the others have how it is turned, and a wheel turns
    /// too far in a frame for its last step to say where to. All of them when no fourth differs.
    static Choice Choose(const DrawUniforms& now, const std::vector<Before>& before, f32 camera) {
        constexpr std::size_t VALUES = 96 * 4;
        Choice choice;
        if (before.empty()) {
            return choice;
        }
        std::array<u8, VALUES> differs{};
        const f32* first = &(*before[0].uniforms)[0].x;
        for (std::size_t i = 1; i < before.size(); ++i) {
            const f32* uniforms = &(*before[i].uniforms)[0].x;
            for (std::size_t v = 0; v < VALUES; ++v) {
                differs[v] |= uniforms[v] != first[v] ? 1 : 0;
            }
        }
        std::array<u16, VALUES> compared;
        std::size_t count = 0;
        for (std::size_t v = 3; v < VALUES; v += 4) {
            if (differs[v] != 0) {
                compared[count++] = static_cast<u16>(v);
            }
        }
        // (None at all when they are all the same, or when there is only one.)
        const bool all = count == 0;
        for (std::size_t v = 0; v < VALUES && all; ++v) {
            if (differs[v] != 0) {
                compared[count++] = static_cast<u16>(v);
            }
        }
        const auto apart = [&](const DrawUniforms& a, const DrawUniforms& b) {
            const f32* x = &a[0].x;
            const f32* y = &b[0].x;
            f32 sum = 0.0f;
            for (std::size_t i = 0; i < count; ++i) {
                const f32 off = x[compared[i]] - y[compared[i]];
                sum += off > -1.0e6f && off < 1.0e6f ? off * off : 0.0f; // (No number: 0)
            }
            return sum;
        };
        f32 best = 1.0e30f;
        for (std::size_t i = 0; i < before.size(); ++i) {
            const f32 distance = before[i].taken ? 1.0e30f : apart(now, *before[i].expected);
            if (distance < best) {
                best = distance;
                choice.index = i;
            }
        }
        if (best >= 1.0e30f) {
            return choice;
        }
        // It is that one when it is much closer to where that should be than any of the others
        // should be, those that are taken as well. One in the same place does not count (the same
        // object drawn twice, a second layer of it): either will do.
        const DrawUniforms& expected = *before[choice.index].expected;
        bool alone = true;
        choice.sure = true;
        for (std::size_t i = 0; i < before.size() && choice.sure; ++i) {
            const f32 distance = apart(expected, *before[i].expected);
            if (distance > 1.0e-6f) {
                alone = false;
                choice.sure = best <= 0.16f * distance;
            }
        }
        if (alone) {
            // There is only that place: it is where it was expected, or not further off than the
            // camera moves things.
            const f32 off = UniformDistance(now, expected);
            choice.sure = off < 1.0e-3f || off <= camera ||
                          off <= 0.25f * UniformDistance(now, *before[choice.index].uniforms);
        }
        return choice;
    }

    /// A draw of a frame, for Expect.
    struct Draw {
        u32 from = NONE;     ///< Which draw of the frame before it is, if that is sure
        bool single = false; ///< The only one of its kind in both frames
        bool twin = false;   ///< One of several of its kind
    };

    /// Where the draws of a frame should be in the next one: on by the step they made from the
    /// frame before. One that is new (or was not sure) has no step yet and takes that of the
    /// closest draw there is only one of, scenery and bodies, as the world around it moves.
    /// Only for the twins, the others stay as they are.
    static void Expect(std::vector<DrawUniforms>& expected, const std::vector<DrawUniforms>& now,
                       const std::vector<DrawUniforms>& before, const std::vector<Draw>& draws) {
        expected = now;
        for (std::size_t i = 0; i < draws.size() && i < now.size(); ++i) {
            if (!draws[i].twin) {
                continue;
            }
            std::size_t step = i;
            if (draws[i].from >= before.size()) {
                f32 closest = 1.0e30f;
                for (std::size_t s = 0; s < draws.size() && s < now.size(); ++s) {
                    if (!draws[s].single || draws[s].from >= before.size()) {
                        continue;
                    }
                    const f32 distance = UniformDistance(now[i], now[s], closest);
                    if (distance < closest) {
                        closest = distance;
                        step = s;
                    }
                }
            }
            if (draws[step].from >= before.size()) {
                continue;
            }
            const f32* to = &now[step][0].x;
            const f32* from = &before[draws[step].from][0].x;
            f32* where = &expected[i][0].x;
            for (std::size_t v = 0; v < 96 * 4; ++v) {
                const f32 move = to[v] - from[v];
                where[v] += (move > -1.0e6f) & (move < 1.0e6f) ? move : 0.0f; // (No number: 0)
            }
        }
    }
};

} // namespace Metal
