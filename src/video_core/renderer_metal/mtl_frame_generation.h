// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include <algorithm>
#include <array>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>
#include "common/common_types.h"

// What frame generation decides and measures, without anything of Metal, so it can be tested
// without a GPU.

namespace Metal {

/// Frame generation from 60 to 120 frames a second: what is done with the next frame of the game.
///
/// A frame counts as in progress from the moment the game hands it over until it goes to the
/// display link: the GPU's work on it, the interpolation, and waiting for its turn. Two at once
/// are 67 ms at 30 FPS but only 33 ms at 60, which a GPU at a lowered clock and VideoToolbox use
/// up together although each of them keeps up. A frame that came then was dropped, and one dropped
/// frame costs three of the 120: itself, the one made before it, and the one made after it, which
/// has no frame before it any more (13 a second make 80 out of 120).
///
/// So more of them may be in progress, and one that comes at a bad moment only goes without the
/// frame made before it: that costs one of the 120, and the next one is made again.
class FrameGenerationGate {
public:
    static constexpr int MOST_IN_PROGRESS = 4;

    enum class Frame {
        Made,    ///< With a frame made before it
        Alone,   ///< Shown without one, the next one can still be made from it
        Dropped, ///< Not shown
    };

    /// `in_progress`: the frames before this one that are not shown yet. `on_gpu`: those of them
    /// whose picture the GPU has not finished. `held_back`: waiting for the GPU made the
    /// emulation late in the last frame.
    Frame Next(int in_progress, int on_gpu, bool held_back) {
        // The emulation must not become slower for made frames. When leaving out the made one was
        // not enough, the whole frame is, which saves the GPU all of frame generation's work.
        if (in_progress >= MOST_IN_PROGRESS || (held_back && alone)) {
            alone = false;
            return Frame::Dropped;
        }
        // Two pictures the GPU has not finished: the emulation is about to wait for it.
        alone = held_back || on_gpu >= 2;
        return alone ? Frame::Alone : Frame::Made;
    }

private:
    bool alone = false; ///< The one before went without a made frame because of the GPU
};

/// 60 FPS games: whether MetalFX's frames get motion from the optical flow (which compares the two
/// pictures on the GPU) this time. It makes them better but it is the same GPU that makes them, and
/// with it behind the next ones are left out: then they come without for a while. Trying again at
/// once would lose frames every second, so each time it did not work the while is twice as long.
class FlowBudget {
public:
    static constexpr double SHORTEST = 10.0;
    static constexpr double LONGEST = 160.0;

    /// Before each made frame that needs the flow. `now` in seconds, as everywhere here.
    bool MayRun(double now) {
        if (now < off_until) {
            return false;
        }
        last_ran = now;
        return true;
    }

    /// A made frame was left out because the GPU was behind (FrameGenerationGate). Returns for how
    /// many seconds the flow stops now, 0 when it does not: it had no part in it, or it is one of
    /// a few (something loads, a shader is built).
    double NoteLost(double now) {
        if (now < off_until || now - last_ran > 0.25) {
            return 0.0;
        }
        if (now - first_lost > 1.0) {
            first_lost = now;
            lost = 0;
        }
        if (++lost < 4) {
            return 0.0;
        }
        lost = 0;
        pause = now - off_until < 10.0 ? std::min(pause * 2.0, LONGEST) : SHORTEST;
        off_until = now + pause;
        return pause;
    }

private:
    double last_ran = -1.0e9;
    double first_lost = -1.0e9;
    double off_until = -1.0e9;
    double pause = SHORTEST;
    u32 lost = 0; ///< Since first_lost
};

/// The frames VideoToolbox is making, and how long it takes for them (or MetalFX, on the GPU). Used
/// from the emulation thread, the GPU's completion threads and VideoToolbox's.
class InterpolationLoad {
public:
    /// More than two would only wait behind each other: it takes them one after the other.
    static constexpr int MOST_PENDING = 2;

    /// A frame handed to it, for the calls after.
    struct Ticket {
        u32 round = 0;
        double started = 0.0;
    };

    /// Over the last (up to 120) frames, in milliseconds.
    struct Times {
        u32 count = 0;
        double average = 0.0; ///< From handing a frame over until it is made
        double p95 = 0.0;
        double p99 = 0.0;
        double longest = 0.0;
        /// The same without waiting for the one before it: when this is more than the time
        /// between two frames of the game, it cannot keep up.
        double own_average = 0.0;
        double own_p95 = 0.0;
    };

    /// What happened since the last report.
    struct Report {
        u32 made = 0;
        u32 failed = 0;
        u32 busy = 0;         ///< Left out: VideoToolbox had two frames pending
        u32 gpu_behind = 0;   ///< Left out: the GPU was behind (FrameGenerationGate)
        u32 dropped = 0;      ///< Frames of the game not shown at all
        int most_pending = 0; ///< At once
        double longest_call = 0.0; ///< For the call that hands a frame over (ms)
        u32 pictures = 0;
        double picture_sum = 0.0; ///< From the game's frame until the GPU has its picture (ms)
        double picture_longest = 0.0;
        u32 shown = 0;
        double shown_sum = 0.0; ///< From the game's frame until the display link has it (ms)
        double shown_longest = 0.0;
    };

    /// One more frame, unless it has enough of them. `now` in seconds, as everywhere here.
    std::optional<Ticket> Begin(double now) {
        std::scoped_lock lock{mutex};
        if (pending >= MOST_PENDING) {
            report.busy++;
            lost.busy++;
            return std::nullopt;
        }
        pending++;
        report.most_pending = std::max(report.most_pending, pending);
        return Ticket{round, now};
    }

    /// The call that hands it over came back.
    void Called(const Ticket& ticket, double now) {
        std::scoped_lock lock{mutex};
        report.longest_call = std::max(report.longest_call, (now - ticket.started) * 1000.0);
    }

    /// It is made, or it failed.
    void End(const Ticket& ticket, double now, bool made) {
        std::scoped_lock lock{mutex};
        if (ticket.round != round) {
            return; // Given up on
        }
        pending--;
        if (made) {
            const double own = now - std::max(ticket.started, last_end);
            Add({(now - ticket.started) * 1000.0, std::max(own, 0.0) * 1000.0});
        } else {
            report.failed++;
        }
        last_end = std::max(last_end, now);
    }

    /// MetalFX made one, which took the GPU this long.
    void NoteGpuMade(double seconds) {
        std::scoped_lock lock{mutex};
        Add({seconds * 1000.0, seconds * 1000.0});
    }

    /// Frames were given up on, or it starts over at another size: those pending do not count any
    /// more (they may never come), nor do the times of before.
    void Reset() {
        std::scoped_lock lock{mutex};
        round++;
        pending = 0;
        count = next = 0;
        lost = {};
    }

    void NoteGpuBehind() {
        std::scoped_lock lock{mutex};
        report.gpu_behind++;
        lost.gpu_behind++;
    }
    void NoteDropped() {
        std::scoped_lock lock{mutex};
        report.dropped++;
    }
    void NotePicture(double seconds) {
        std::scoped_lock lock{mutex};
        report.pictures++;
        report.picture_sum += seconds * 1000.0;
        report.picture_longest = std::max(report.picture_longest, seconds * 1000.0);
    }
    void NoteShown(double seconds) {
        std::scoped_lock lock{mutex};
        report.shown++;
        report.shown_sum += seconds * 1000.0;
        report.shown_longest = std::max(report.shown_longest, seconds * 1000.0);
    }

    Times GetTimes() const {
        std::vector<double> whole, own;
        {
            std::scoped_lock lock{mutex};
            for (std::size_t i = 0; i < count; i++) {
                whole.push_back(times[i].whole);
                own.push_back(times[i].own);
            }
        }
        Times result;
        if (whole.empty()) {
            return result;
        }
        result.count = static_cast<u32>(whole.size());
        std::sort(whole.begin(), whole.end());
        std::sort(own.begin(), own.end());
        result.average = Average(whole);
        result.p95 = Within(whole, 95);
        result.p99 = Within(whole, 99);
        result.longest = whole.back();
        result.own_average = Average(own);
        result.own_p95 = Within(own, 95);
        return result;
    }

    /// For the log.
    Report TakeReport() {
        std::scoped_lock lock{mutex};
        Report result = report;
        report = {};
        report.most_pending = pending;
        return result;
    }

    /// For adaptive frame generation: the made frames left out since the last call, because
    /// VideoToolbox was busy and because the GPU was behind.
    struct Lost {
        u32 busy = 0;
        u32 gpu_behind = 0;
    };
    Lost TakeLost() {
        std::scoped_lock lock{mutex};
        return std::exchange(lost, {});
    }

    /// Whether VideoToolbox is too slow for the frames it gets, one every `interval_ms`: it lost
    /// some, and its own time comes close to all there is, on average or for one in twenty. Slow
    /// ones alone lose nothing (the ones after them catch up), nor is every lost one its fault.
    static bool TooSlow(const Times& times, double interval_ms, u32 left_out) {
        return left_out >= 2 && (times.own_average > interval_ms * 0.75 ||
                             times.own_p95 > interval_ms * 0.9);
    }

private:
    struct Time {
        double whole = 0.0;
        double own = 0.0;
    };

    /// With the mutex held.
    void Add(const Time& time) {
        times[next] = time;
        next = (next + 1) % times.size();
        count = std::min(count + 1, times.size());
        report.made++;
    }

    static double Average(const std::vector<double>& sorted) {
        double sum = 0.0;
        for (const double value : sorted) {
            sum += value;
        }
        return sum / static_cast<double>(sorted.size());
    }

    /// The value `percent` of them are not above.
    static double Within(const std::vector<double>& sorted, std::size_t percent) {
        return sorted[(sorted.size() * percent + 99) / 100 - 1];
    }

    mutable std::mutex mutex;
    u32 round = 0;
    int pending = 0;
    double last_end = 0.0;
    std::array<Time, 120> times{};
    std::size_t next = 0;
    std::size_t count = 0;
    Lost lost;
    Report report;
};

} // namespace Metal
