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
    };
    struct Choice {
        std::size_t index = 0; ///< Which of the draws of the frame before
        bool sure = false;     ///< Otherwise none of them fits clearly
    };

    /// `before`: those of its kind in the frame before that no other draw of this frame is yet.
    /// `camera`: how far (UniformDistance) draws move from frame to frame by the camera alone,
    /// less than 0 when that is not known.
    static Choice Choose(const DrawUniforms& now, const std::vector<Before>& before, f32 camera) {
        Choice choice;
        if (before.empty()) {
            return choice;
        }
        constexpr f32 FAR = 1.0e30f;
        f32 best = FAR;
        f32 second = FAR;
        std::size_t runner_up = before.size();
        for (std::size_t i = 0; i < before.size(); ++i) {
            const f32 distance = UniformDistance(now, *before[i].expected, second);
            if (distance < best) {
                second = best;
                runner_up = choice.index;
                best = distance;
                choice.index = i;
            } else if (distance < second) {
                second = distance;
                runner_up = i;
            }
        }
        if (best >= FAR) {
            return choice;
        }
        // As close to another one, and that is somewhere else (the same object drawn twice, a
        // second layer of it, is not: either will do).
        if (best > 0.25f * second &&
            UniformDistance(*before[choice.index].expected, *before[runner_up].expected) > best) {
            return choice;
        }
        // And it is where it was expected: much closer than to where it was, or not further off
        // than the camera moves things.
        choice.sure = best < 1.0e-3f || best <= camera ||
                      best <= 0.25f * UniformDistance(now, *before[choice.index].uniforms);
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
