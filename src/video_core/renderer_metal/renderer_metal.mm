// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <thread>
#include <time.h>
#include <utility>
#include <cmath>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include "common/assert.h"
#include "common/file_util.h"
#include "common/frame_cost.h"
#include "common/logging/log.h"
#include "common/microprofile.h"
#include "common/settings.h"
#include "core/core.h"
#include "core/frontend/emu_window.h"
#include "core/frontend/framebuffer_layout.h"
#include "core/perf_stats.h"
#include "video_core/gpu.h"
#include "video_core/pica/pica_core.h"
#include "video_core/renderer_base.h"
#include "video_core/renderer_metal/mtl_frame_generation.h"
#include "video_core/renderer_metal/mtl_frame_watch.h"
#include "video_core/renderer_metal/mtl_instance.h"
#include "video_core/renderer_metal/mtl_rasterizer.h"
#include "video_core/renderer_metal/mtl_scheduler.h"
#include "video_core/renderer_metal/mtl_utility_shaders.h"
#include "video_core/renderer_metal/renderer_metal.h"
#include "video_core/renderer_metal4/m4_lane.h"

#import <QuartzCore/QuartzCore.h>
#import <objc/message.h>
#import <simd/simd.h>

// MetalFX is weakly linked, the spatial scaler needs iOS 16 / macOS 13.
#if __has_include(<MetalFX/MetalFX.h>)
#import <MetalFX/MetalFX.h>
#define AZAHAR_HAS_METALFX 1
#else
#define AZAHAR_HAS_METALFX 0
#endif

MICROPROFILE_DEFINE(Metal_RenderFrame, "Metal", "Render Frame", MP_RGB(128, 128, 64));

namespace Metal {

/// How to call a "new..." method through objc_msgSend: it returns an object that is already
/// retained for the caller, which ARC knows from the method's name but not from a function
/// pointer. Without the attribute it retained the object once more and nothing let go of that:
/// every MetalFX scaler and interpolator stayed in memory with its textures after its game.
typedef id (*NewWithDevice)(id, SEL, id) __attribute__((ns_returns_retained));
typedef id (*NewWithDeviceAndCompiler)(id, SEL, id, id) __attribute__((ns_returns_retained));

/// The screens of a frame as DrawScreens draws them, written down (AzaharScreenRecorder) instead
/// of drawn: the display link draws them straight into the display's texture when the frame is due
/// (RendererMetal::RenderDisplaySynced). Every draw is a quad with everything it needs.
struct ScreenDraws {
    struct Bytes {
        std::array<u8, 128> data{};
        u32 length = 0;

        void Set(const void* bytes, std::size_t size) {
            ASSERT(size <= data.size());
            std::memcpy(data.data(), bytes, size);
            length = static_cast<u32>(size);
        }
    };
    struct Draw {
        id<MTLRenderPipelineState> pipeline = nil;
        id<MTLSamplerState> sampler = nil;
        std::array<id<MTLTexture>, 2> textures{};
        std::array<Bytes, 2> vertex_bytes{}; ///< The quad and its uniforms
        Bytes fragment_bytes;                ///< The uniforms, at index 1
        float opacity = 1.0f;
    };
    std::vector<Draw> draws;
    MTLViewport viewport{};
    MTLClearColor background{};

    bool Uses(id<MTLTexture> texture) const {
        for (const Draw& draw : draws) {
            if (draw.textures[0] == texture || draw.textures[1] == texture) {
                return true;
            }
        }
        return false;
    }
};

/// Draws what was written down.
static void EncodeScreens(id<MTLRenderCommandEncoder> encoder, const ScreenDraws& screens) {
    [encoder setViewport:screens.viewport];
    for (const ScreenDraws::Draw& draw : screens.draws) {
        [encoder setRenderPipelineState:draw.pipeline];
        [encoder setFragmentSamplerState:draw.sampler atIndex:0];
        [encoder setBlendColorRed:0.0f green:0.0f blue:0.0f alpha:draw.opacity];
        for (u32 i = 0; i < draw.vertex_bytes.size(); i++) {
            [encoder setVertexBytes:draw.vertex_bytes[i].data.data()
                             length:draw.vertex_bytes[i].length
                            atIndex:i];
        }
        [encoder setFragmentBytes:draw.fragment_bytes.data.data()
                           length:draw.fragment_bytes.length
                          atIndex:1];
        for (u32 i = 0; i < draw.textures.size(); i++) {
            if (draw.textures[i] != nil) {
                [encoder setFragmentTexture:draw.textures[i] atIndex:i];
            }
        }
        [encoder drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
    }
}

/// The frames shown, small, for FrameWatch: drawn by the display link after each frame, looked at
/// once the GPU is done with them. With Write Log only.
struct SmallFrames {
    struct Slot {
        id<MTLTexture> texture = nil;
        std::atomic<bool> busy{false}; ///< Being drawn, or not looked at yet
    };
    std::array<Slot, 12> slots;
    u64 next = 0; ///< On the display link's thread only
    std::mutex mutex;
    FrameWatch watch; ///< With the mutex held, like the rest
    FrameWatch::Place place;
    std::array<FrameWatch::Picture, 2> last_two; ///< The latest two looked at
    u64 looked_at = 0;
    u32 logged = 0;
    u32 veils = 0;
    std::atomic<bool> enough{false}; ///< So many logged that no more are drawn

    /// One is finished. The GPU finishes them in order, and so do the callbacks but for a rare
    /// one: that one is left out.
    void Look(u64 number, const char* kind, double shown) {
        Slot& slot = slots[number % slots.size()];
        std::scoped_lock lock{mutex};
        constexpr u32 MOST_LOGGED = 24;
        if (number >= looked_at && logged < MOST_LOGGED) {
            looked_at = number + 1;
            FrameWatch::Picture picture;
            picture.kind = kind;
            picture.shown = shown;
            std::array<std::array<u8, 4>, FrameWatch::PIXELS> bytes;
            [slot.texture getBytes:bytes.data()
                       bytesPerRow:FrameWatch::WIDTH * 4
                        fromRegion:MTLRegionMake2D(0, 0, FrameWatch::WIDTH, FrameWatch::HEIGHT)
                       mipmapLevel:0];
            for (std::size_t i = 0; i < bytes.size(); i++) {
                picture.rgb[i] = {bytes[i][2], bytes[i][1], bytes[i][0]}; // Stored as BGRA
            }
            // One made frame between two real ones, right after each other.
            if (std::string_view{last_two[0].kind} == "a real frame" &&
                std::string_view{last_two[1].kind} == "a made frame" &&
                std::string_view{kind} == "a real frame" && shown > last_two[0].shown &&
                shown - last_two[0].shown < 0.05) {
                place.Add(last_two[0], last_two[1], picture);
                if (place.Count() >= 600) {
                    LOG_INFO(Render,
                             "Made frames: 600 of them were {:.0f}% of the way from the real frame "
                             "before to the one after on average (50 is right, below 0 they were "
                             "made for an earlier pair)",
                             place.Take() * 100.0);
                }
            }
            last_two[0] = last_two[1];
            last_two[1] = picture;
            const auto stray = watch.Add(picture);
            // An effect of the game that comes and goes, not a picture from elsewhere.
            auto veil = stray ? FrameWatch::FindVeil(stray->before, stray->stray) : std::nullopt;
            if (stray && !veil) {
                veil = FrameWatch::FindVeil(stray->stray, stray->before);
            }
            if (veil) {
                if (veils++ < 40) {
                    LOG_INFO(Render,
                             "The game flashed: {:.0f} ms ago {:.0f}% of one color (RGB {:.0f}, "
                             "{:.0f}, {:.0f}) over the same picture for {} frames or in between",
                             (CACurrentMediaTime() - stray->stray.shown) * 1000.0,
                             veil->amount * 100.0, veil->color[0], veil->color[1], veil->color[2],
                             stray->frames);
                }
            } else if (stray) {
                enough.store(++logged >= MOST_LOGGED, std::memory_order_relaxed);
                LOG_INFO(Render,
                         "Stray picture: {:.0f} ms ago {} in a row did not belong, {} (before it "
                         "{}, after it {}); {:.0f}% of the picture was different, {:.0f}% between "
                         "those around it. {}x{}, a byte per pixel (RGB 3-3-2), base64: before {} "
                         "stray {} after {}",
                         (CACurrentMediaTime() - stray->stray.shown) * 1000.0, stray->frames,
                         stray->stray.kind, stray->before.kind, stray->after.kind,
                         stray->off * 100.0, stray->apart * 100.0, FrameWatch::WIDTH,
                         FrameWatch::HEIGHT, FrameWatch::Text(stray->before),
                         FrameWatch::Text(stray->stray), FrameWatch::Text(stray->after));
            }
        }
        slot.busy.store(false, std::memory_order_release);
    }
};

/// Frames of frame generation waiting for the display (display-driven pacing). The display link
/// takes the next one at a refresh once the one on screen has been shown for its slot (half a
/// frame of the game), so the frames follow the display's own refreshes.
struct DisplayPacer {
    struct Frame {
        id<MTLTexture> texture = nil;
        float width = 0.0f;
        float height = 0.0f;
        /// Set for the frames of display sync: the picture is finished once the event reaches
        /// the value. Such frames are drawn on a queue of their own (present_queue), so they do
        /// not wait behind the next frames of the game on the GPU.
        id<MTLEvent> event = nil;
        u64 value = 0;
        /// Already waited a refresh for its GPU work (see the display link's delegate).
        bool deferred = false;
        /// The screens to draw instead of a finished picture (`texture` is nil then).
        std::shared_ptr<const ScreenDraws> screens;
        /// A frame of the game that frame generation made none for: it takes the time of two
        /// (`slot` after the one before it, twice).
        bool alone = false;
        const char* kind = "a frame without frame generation"; ///< For the log (SmallFrames)

        bool HasPicture() const {
            return texture != nil || screens != nullptr;
        }
        bool Uses(id<MTLTexture> other) const {
            return texture == other || (screens != nullptr && screens->Uses(other));
        }
    };
    std::mutex mutex;
    std::deque<Frame> waiting;
    /// Frames without frame generation that wait for the ones before them to be made and handed
    /// over (RendererMetal::RenderDisplaySynced).
    std::deque<Frame> behind;
    double shown_at = 0.0; ///< Presentation time of the frame on screen, 0 for none
    double slot = 1.0 / 60.0;
    id<MTLCommandQueue> command_queue = nil;
    /// A queue for display sync frames only: on the game's queue the drawing of a frame waited
    /// behind the work of the next frames and often missed its refresh at 120 Hz.
    id<MTLCommandQueue> present_queue = nil;
    /// With the Metal 4 renderer: a Metal 4 lane of its own instead of the queues above, used only
    /// on the display link's thread (its own Metal 4 queue, residency, drawable waits).
    std::unique_ptr<Metal4::Lane> m4;
    // Counted per second and logged by the display link, to tell why a frame was shown a refresh
    // late: it was not handed over in time (the emulation), or it was handed over but reached the
    // screen at a later refresh than asked for (drawing or presenting too slowly).
    u32 refreshes = 0;
    u32 shown = 0;
    u32 not_ready = 0;       ///< A frame was due but none was waiting
    bool missed_this_frame = false;
    double queued_sum = 0.0; ///< Frames waiting when one was taken, summed
    std::atomic<u32> presented_late{0};
    /// Frames that never reached the screen (presentation time 0): with Present Every Refresh the
    /// repeat of the next refresh got there first, so the frame was shown a refresh late.
    std::atomic<u32> presented_dropped{0};
    /// When a frame last reached the screen later than asked (presentation time), 0 for never.
    std::atomic<double> last_late{0.0};
    /// How long after its refresh the latest frame of this second came, in seconds.
    std::atomic<double> latest{0.0};
    void NoteLate(double by) {
        double before = latest.load(std::memory_order_relaxed);
        while (by > before && !latest.compare_exchange_weak(before, by)) {
        }
    }
    u32 deferred = 0; ///< Frames that waited a refresh for their GPU work, this second
    double refresh = 1.0 / 60.0;  ///< Between two refreshes at the rate asked for
    double last_target = 0.0;     ///< The refresh the display link called for last
    double longest_gap = 0.0;     ///< Between two refreshes it called for, this second
    double shortest_notice = 1.0; ///< From its call to the refresh, this second
    /// Present the frame on screen again at every refresh without a new one
    /// (QualityOptions::present_every_refresh), and that frame.
    bool repeat_frames = false;
    Frame on_screen;
    /// The one before it: the GPU may just have finished drawing it.
    Frame before_it;
    u32 late_seconds = 0; ///< Seconds in a row with frames shown late
    double last_log = 0.0;
    /// Draws a frame over the whole drawable.
    std::function<void(id<MTLRenderCommandEncoder>, const Frame&)> draw;
    /// Frames that have to be waiting before showing starts (the frame generation buffer: 2
    /// keeps one frame in hand, so a frame handed over a little late still makes its refresh).
    /// After a refresh found nothing to show it fills up again first.
    u32 min_waiting = 1;
    bool primed = false;
    CFRunLoopRef run_loop = nullptr; ///< Of the display link's thread, while it runs

    /// How many slots of time the waiting frames fill. With the mutex held.
    u32 SlotsWaiting() const {
        u32 slots = 0;
        for (const Frame& frame : waiting) {
            slots += frame.alone ? 2 : 1;
        }
        return slots;
    }
    /// Hands over a frame of the game and the one made before it, if there is one. `time` is that
    /// from one frame of the game to the next. A frame without a made one is due after all of that
    /// time. It was due after half of it: the frames went out twice as fast as the game makes them,
    /// two or three in a row, and then there was none for up to 67 ms (at 30 FPS).
    void Push(const Frame* made, Frame real, double time) {
        std::scoped_lock lock{mutex};
        slot = std::clamp(time * 0.5, 0.008, 0.05);
        if (made != nullptr) {
            waiting.push_back(*made);
            waiting.back().kind = "a made frame";
        }
        real.kind = made != nullptr ? "a real frame" : "a real frame with none made before it";
        real.alone = made == nullptr;
        last_alone = real.alone;
        waiting.push_back(std::move(real));
    }
    bool last_alone = false; ///< The last one handed over: the next is expected as late
    std::shared_ptr<SmallFrames> small_frames; ///< Made when it is first needed

    /// Whether a frame on screen or waiting for it shows this texture: it must not be drawn over.
    /// With the mutex held.
    bool Uses(id<MTLTexture> texture) const {
        if (on_screen.Uses(texture) || before_it.Uses(texture)) {
            return true;
        }
        const auto uses = [&](const Frame& frame) { return frame.Uses(texture); };
        return std::any_of(waiting.begin(), waiting.end(), uses) ||
               std::any_of(behind.begin(), behind.end(), uses);
    }
};

/// The part of a picture that is shown, in its pixels.
struct PicturePart {
    u32 x = 0;
    u32 y = 0;
    u32 width = 0;
    u32 height = 0;
    bool whole = true;
};

/// From the texture coordinates it is shown with (the screens are stored turned: their `top` and
/// `bottom` run along the texture's x, `left` and `right` along its y). All of it when it does not
/// start or end between two pixels.
static PicturePart ShownPart(const Common::Rectangle<f32>& t, u32 width, u32 height) {
    const PicturePart all{0, 0, width, height, true};
    PicturePart part{};
    const auto range = [](f32 a, f32 b, u32 size, u32& start, u32& length) {
        const f32 from = std::min(a, b) * static_cast<f32>(size);
        const f32 to = std::max(a, b) * static_cast<f32>(size);
        const f32 first = std::round(from);
        const f32 last = std::round(to);
        if (std::abs(from - first) > 0.02f || std::abs(to - last) > 0.02f || first < 0.0f ||
            last > static_cast<f32>(size) || last - first < 32.0f) {
            return false;
        }
        start = static_cast<u32>(first);
        length = static_cast<u32>(last - first);
        return true;
    };
    if (!range(t.top, t.bottom, width, part.x, part.width) ||
        !range(t.left, t.right, height, part.y, part.height) ||
        (part.width == width && part.height == height)) {
        return all;
    }
    part.whole = false;
    return part;
}

/// What temporal anti-aliasing works with at one size: MetalFX's temporal scaler, its textures and
/// the passes after it. Made in the background (MakeTemporalAA), taken over by the renderer once
/// `done` is set (RendererMetal::CreateTemporalAA); nothing else touches it before that.
struct TemporalAA {
    u32 width = 0; ///< Of the part of the picture that is shown
    u32 height = 0;
    bool part = false; ///< The picture is larger than that: the part is copied out of it
    u32 out_width = 0;
    u32 out_height = 0;
    MTLPixelFormat format = MTLPixelFormatInvalid;
    id scaler = nil; ///< nil when the system made none
    bool reactive = false;
    id<MTLTexture> output = nil;
    id<MTLTexture> resolved = nil;
    id<MTLTexture> depth = nil;
    id<MTLTexture> motion = nil;
    id<MTLTexture> mask = nil;
    id<MTLTexture> picture = nil; ///< The shown part of the picture (`part`)
    id<MTLRenderPipelineState> inputs = nil;
    id<MTLRenderPipelineState> sharpen = nil;
    id<MTLRenderPipelineState> overlay = nil;
    std::atomic<bool> done{false};
};
} // namespace Metal

namespace Metal {
/// Draws the frame just presented once more, small, in a submit of its own (SmallFrames).
static void WatchFrame(DisplayPacer& pacer, id<MTLDevice> device, const DisplayPacer::Frame& frame,
                       double target) {
    if (!pacer.small_frames) {
        pacer.small_frames = std::make_shared<SmallFrames>();
    }
    const std::shared_ptr<SmallFrames> small = pacer.small_frames;
    const u64 number = small->next;
    SmallFrames::Slot& slot = small->slots[number % small->slots.size()];
    if (small->enough.load(std::memory_order_relaxed) ||
        slot.busy.load(std::memory_order_acquire)) {
        return; // (Busy: the GPU is far behind)
    }
    if (slot.texture == nil) {
        MTLTextureDescriptor* desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                               width:FrameWatch::WIDTH
                                                              height:FrameWatch::HEIGHT
                                                           mipmapped:NO];
        desc.usage = MTLTextureUsageRenderTarget;
        desc.storageMode = MTLStorageModeShared;
        slot.texture = [device newTextureWithDescriptor:desc];
        if (slot.texture == nil) {
            return;
        }
    }
    small->next++;
    slot.busy.store(true, std::memory_order_release);
    MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = slot.texture;
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    if (frame.screens != nullptr) {
        pass.colorAttachments[0].clearColor = frame.screens->background;
    }
    Metal4::Lane& lane = *pacer.m4;
    lane.MarkFrameGeneration(); // Not the game's GPU time
    id<MTLCommandBuffer> buffer = lane.CommandBufferAdapter();
    id<MTLRenderCommandEncoder> draw = [buffer renderCommandEncoderWithDescriptor:pass];
    if (frame.screens != nullptr) {
        ScreenDraws screens = *frame.screens;
        screens.viewport = MTLViewport{0.0, 0.0, FrameWatch::WIDTH, FrameWatch::HEIGHT, 0.0, 1.0};
        EncodeScreens(draw, screens);
    } else {
        DisplayPacer::Frame shrunk = frame;
        shrunk.width = static_cast<float>(FrameWatch::WIDTH);
        shrunk.height = static_cast<float>(FrameWatch::HEIGHT);
        pacer.draw(draw, shrunk);
    }
    [draw endEncoding];
    const char* kind = frame.kind;
    [buffer addCompletedHandler:^(id<MTLCommandBuffer>) {
      small->Look(number, kind, target);
    }];
    lane.Submit(false);
}
} // namespace Metal

API_AVAILABLE(ios(17.0), macos(14.0), tvos(17.0))
@interface AzaharPacerDelegate : NSObject <CAMetalDisplayLinkDelegate> {
@public
    std::shared_ptr<Metal::DisplayPacer> pacer;
}
@end

@implementation AzaharPacerDelegate
- (void)metalDisplayLink:(CAMetalDisplayLink*)link needsUpdate:(CAMetalDisplayLinkUpdate*)update {
    const std::shared_ptr<Metal::DisplayPacer> p = pacer;
    if (!p) {
        return;
    }
    const double target = update.targetPresentationTimestamp;
    const double now = CACurrentMediaTime();
    Metal::NoteDisplayCallback(now, target);
    Metal::DisplayPacer::Frame next;
    bool repeat = false;
    double held = 0.0; ///< How long a frame stays on screen
    {
        std::scoped_lock lock{p->mutex};
        // Behind (the game or the interpolation hitched): keep only the newest pair (plus the one
        // the buffer holds).
        while (p->waiting.size() > 2 &&
               p->SlotsWaiting() - (p->waiting.front().alone ? 2 : 1) > p->min_waiting) {
            p->waiting.pop_front();
        }
        p->refreshes++;
        p->shortest_notice = std::min(p->shortest_notice, target - now);
        if (const double gap = target - p->last_target; gap < 0.25) {
            p->longest_gap = std::max(p->longest_gap, gap); // Longer: a pause
        }
        p->last_target = target;
        if (p->last_log <= 0.0) {
            p->last_log = target;
        } else if (target - p->last_log >= 1.0) {
            const u32 late = p->presented_late.exchange(0);
            const u32 dropped = p->presented_dropped.exchange(0);
            const double latest = p->latest.exchange(0.0);
            // Only seconds with something to report: a frame missing or late, or a refresh iOS
            // did not call for.
            if (p->not_ready > 0 || late > 0 || dropped > 0 || p->deferred > 0 ||
                p->longest_gap > p->refresh * 1.2) {
                LOG_INFO(Render,
                         "Display link: {} refreshes, {} frames shown ({:.1f} waiting on "
                         "average), {} times no frame was ready when one was due, {} shown at a "
                         "later refresh than asked and {} overtaken by a repeat (lead {:.0f} "
                         "refreshes), {} waited a refresh for the GPU; the latest came {:.1f} ms "
                         "late, the longest time between two refreshes was {:.1f} ms, the "
                         "shortest notice for one {:.1f} ms",
                         p->refreshes, p->shown, p->shown > 0 ? p->queued_sum / p->shown : 0.0,
                         p->not_ready, late, dropped, link.preferredFrameLatency, p->deferred,
                         latest * 1000.0, p->longest_gap * 1000.0, p->shortest_notice * 1000.0);
            }
            p->longest_gap = 0.0;
            p->shortest_notice = 1.0;
            p->deferred = 0;
            p->refreshes = 0;
            p->shown = 0;
            p->not_ready = 0;
            p->queued_sum = 0.0;
            p->last_log = target;
        }
        // The time the frame on screen stays: until the next one, or the one expected, is due.
        const bool alone = p->waiting.empty() ? p->last_alone : p->waiting.front().alone;
        const double stay = alone ? p->slot * 2.0 : p->slot;
        const bool due =
            p->shown_at <= 0.0 || target - p->shown_at >= stay - 0.002 || target < p->shown_at;
        if (due && p->waiting.empty() && p->shown_at > 0.0 && !p->missed_this_frame) {
            p->not_ready++;
            p->missed_this_frame = true;
            p->primed = false;
        }
        if (!p->primed) {
            p->primed = p->SlotsWaiting() >= p->min_waiting;
        }
        bool take = !p->waiting.empty() && due && p->primed;
        // A frame held for several refreshes (30 FPS) reached the screen late a moment ago: its
        // GPU work was not done in time (the GPU lowers its clock when it is idle half the time,
        // as at 30 FPS). Then a frame whose GPU work is not finished yet waits one refresh, once,
        // which moves the frames a refresh later for good instead of one of them arriving late
        // again and again. Not at 60 FPS, whose frames would all fall a refresh behind.
        if (take) {
            Metal::DisplayPacer::Frame& front = p->waiting.front();
            if (!front.deferred && p->slot > 0.025 && front.event != nil &&
                target - p->last_late.load(std::memory_order_relaxed) < 10.0 &&
                [(id)front.event conformsToProtocol:@protocol(MTLSharedEvent)] &&
                [(id<MTLSharedEvent>)front.event signaledValue] < front.value) {
                front.deferred = true;
                p->deferred++;
                take = false;
            }
        }
        held = stay;
        if (take) {
            p->queued_sum += static_cast<double>(p->waiting.size());
            next = p->waiting.front();
            p->waiting.pop_front();
            p->shown_at = target;
            p->shown++;
            p->missed_this_frame = false;
            p->before_it = std::move(p->on_screen);
            p->on_screen = next;
        } else if (p->repeat_frames && p->slot > 0.025 && p->on_screen.HasPicture()) {
            // The same picture again: the display keeps refreshing at the rate asked for instead
            // of slowing down between the frames of a 30 FPS game (ProMotion), so the next new
            // frame lands on the refresh it was meant for. Only for frames held three refreshes
            // or more (30 FPS): at 60 FPS the display already gets a frame every second refresh,
            // and a repeat in between, queued before the next frame, held that frame up in heavy
            // scenes so the repeat after it went first (uneven 60 FPS in Fire Emblem battles).
            next = p->on_screen;
            repeat = true;
        } else {
            return; // The frame on screen stays for this refresh
        }
    }
    id<CAMetalDrawable> drawable = update.drawable;
    if (drawable == nil || !next.HasPicture()) {
        return;
    }
    MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = drawable.texture;
    pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    if (next.screens) {
        // The screens do not cover all of it.
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].clearColor = next.screens->background;
    }
    if (p->m4) {
        // On the pacer's Metal 4 lane: after the frame's GPU work (its event, if it has one),
        // once the display is done with the drawable; then the drawable is presented.
        Metal4::Lane& lane = *p->m4;
        if (next.event != nil && !repeat) {
            lane.WaitForEvent(next.event, next.value);
        }
        lane.UseDrawable(drawable);
        lane.MarkFrameGeneration(); // Not the game's GPU time
        id<MTLRenderCommandEncoder> draw =
            [lane.CommandBufferAdapter() renderCommandEncoderWithDescriptor:pass];
        if (next.screens) {
            Metal::EncodeScreens(draw, *next.screens);
        } else {
            p->draw(draw, next);
        }
        [draw endEncoding];
        lane.Submit(true);
        lane.SignalDrawable(drawable);
        if (!repeat) {
            std::atomic<u32>* late = &p->presented_late;
            const std::shared_ptr<Metal::DisplayPacer> keep = p;
            [drawable addPresentedHandler:^(id<MTLDrawable> presented) {
              Metal::RecordPresentedTime(presented.presentedTime, held);
              if (presented.presentedTime <= 0.0) {
                  keep->presented_dropped.fetch_add(1, std::memory_order_relaxed);
                  keep->last_late.store(target, std::memory_order_relaxed);
              } else if (presented.presentedTime > target + 0.002) {
                  late->fetch_add(1, std::memory_order_relaxed);
                  keep->NoteLate(presented.presentedTime - target);
                  keep->last_late.store(presented.presentedTime, std::memory_order_relaxed);
              }
            }];
        }
        [drawable present];
        if (!repeat && Metal::StatisticsEnabled()) {
            Metal::WatchFrame(*p, drawable.texture.device, next, target);
        }
        return;
    }
    const bool own_queue = (next.event != nil || repeat) && p->present_queue != nil;
    id<MTLCommandBuffer> buffer = [own_queue ? p->present_queue : p->command_queue commandBuffer];
    if (own_queue && next.event != nil && !repeat) {
        [buffer encodeWaitForEvent:next.event value:next.value];
    }
    id<MTLRenderCommandEncoder> draw = [buffer renderCommandEncoderWithDescriptor:pass];
    if (next.screens) {
        Metal::EncodeScreens(draw, *next.screens);
    } else {
        p->draw(draw, next);
    }
    [draw endEncoding];
    if (repeat) {
        // Not a frame of the game: not counted in the frame timing.
        [buffer presentDrawable:drawable];
        [buffer commit];
        return;
    }
    std::atomic<u32>* late = &p->presented_late;
    const std::shared_ptr<Metal::DisplayPacer> keep = p;
    [drawable addPresentedHandler:^(id<MTLDrawable> presented) {
      Metal::RecordPresentedTime(presented.presentedTime, held);
      if (presented.presentedTime <= 0.0) {
          // Never shown: it was not ready at its refresh and the repeat of the next refresh
          // (the same picture) went instead, a refresh late. Late as well for the GPU wait.
          keep->presented_dropped.fetch_add(1, std::memory_order_relaxed);
          keep->last_late.store(target, std::memory_order_relaxed);
      } else if (presented.presentedTime > target + 0.002) {
          late->fetch_add(1, std::memory_order_relaxed);
          keep->NoteLate(presented.presentedTime - target);
          keep->last_late.store(presented.presentedTime, std::memory_order_relaxed);
      }
    }];
    [buffer presentDrawable:drawable];
    [buffer commit];
}
@end

/// Stands in for the render command encoder DrawScreens draws with and writes its draws down. It
/// has the calls the functions that draw the screens make, and no others.
@interface AzaharScreenRecorder : NSObject {
@public
    std::shared_ptr<Metal::ScreenDraws> screens;
    Metal::ScreenDraws::Draw state; ///< What is set for the next draw
}
@end

@implementation AzaharScreenRecorder
- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)pipeline {
    state.pipeline = pipeline;
}
- (void)setFragmentSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index {
    ASSERT(index == 0);
    state.sampler = sampler;
}
- (void)setFragmentTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index {
    ASSERT(index < state.textures.size());
    state.textures[index] = texture;
}
- (void)setVertexBytes:(const void*)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    ASSERT(index < state.vertex_bytes.size());
    state.vertex_bytes[index].Set(bytes, length);
}
- (void)setFragmentBytes:(const void*)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    ASSERT(index == 1);
    state.fragment_bytes.Set(bytes, length);
}
- (void)setViewport:(MTLViewport)viewport {
    screens->viewport = viewport;
}
- (void)setBlendColorRed:(float)red green:(float)green blue:(float)blue alpha:(float)alpha {
    state.opacity = alpha;
}
- (void)drawPrimitives:(MTLPrimitiveType)type
           vertexStart:(NSUInteger)start
           vertexCount:(NSUInteger)count {
    ASSERT(type == MTLPrimitiveTypeTriangleStrip && start == 0 && count == 4);
    screens->draws.push_back(state);
}
@end

namespace Metal {

namespace {

FrameGeneratorHooks g_fg_hooks;

/// What VideoToolbox is making, and how long it takes (or MetalFX). Not the renderer's: the
/// callbacks can come after the game was closed.
InterpolationLoad g_interpolation;
/// The time between two frames of the game frame generation goes by (seconds), for the log.
std::atomic<double> g_interpolation_interval{0.0};

struct ScreenRectVertex {
    ScreenRectVertex() = default;
    ScreenRectVertex(float x, float y, float u, float v) : position{x, y}, tex_coord{u, v} {}

    std::array<f32, 2> position{};
    std::array<f32, 2> tex_coord{};
};

struct PresentUniforms {
    std::array<f32, 4> o_resolution;
    std::array<f32, 4> fill_color;
    s32 use_fill;
    s32 reverse_interlaced;
    f32 interlace_rows;
    s32 interlace_use_y;
    s32 effect;
    s32 anaglyph_mode;
    s32 sharp_pixels;
    s32 sharpness;
    s32 sharpen_method;
    s32 scale_filter;
    s32 grid_strength;
    s32 saturation;
    s32 contrast;
    s32 brightness;
    s32 pad0;
    s32 pad1;
};
static_assert(sizeof(PresentUniforms) == 96);

std::atomic<int> g_post_effect{0};
std::atomic<int> g_sharp_pixels{0};
std::atomic<int> g_sharpness{0};
/// When MetalFX frame interpolation last asked for the game's depth (FrameGenerationDepthInUse).
std::atomic<double> g_depth_asked_at{-10.0};
std::atomic<int> g_sharpen_method{0};
std::atomic<int> g_scale_filter{0};
std::atomic<int> g_grid_strength{0};
std::atomic<int> g_saturation{0};
std::atomic<int> g_contrast{0};
std::atomic<int> g_brightness{0};
std::atomic<int> g_anaglyph_mode{0};
std::mutex g_custom_post_mutex;
std::string g_custom_post_path;

std::atomic<int> g_upscaler_mode{static_cast<int>(UpscalerMode::Off)};
std::atomic<float> g_upscale_factor{0.0f};

/// The size MetalFX makes a picture: the factor times its size, never more than the size it is
/// shown at (more would only be scaled back down), or that size when no factor is set.
u32 UpscaledSize(u32 in, u32 shown) {
    const float factor = g_upscale_factor.load(std::memory_order_relaxed);
    if (factor <= 0.0f) {
        return shown;
    }
    return std::min(shown, static_cast<u32>(std::lround(static_cast<float>(in) * factor)));
}

/// Vertices that draw a screen texture (or the part of it given by `texcoords`) into a rectangle.
/// The 3DS framebuffers are stored rotated, the orientation takes care of that.
bool MakeScreenVertices(std::array<ScreenRectVertex, 4>& vertices,
                        const Common::Rectangle<f32>& texcoords, float x, float y, float w,
                        float h, Layout::DisplayOrientation orientation) {
    switch (orientation) {
    case Layout::DisplayOrientation::Landscape:
        vertices = {{
            ScreenRectVertex(x, y, texcoords.bottom, texcoords.left),
            ScreenRectVertex(x + w, y, texcoords.bottom, texcoords.right),
            ScreenRectVertex(x, y + h, texcoords.top, texcoords.left),
            ScreenRectVertex(x + w, y + h, texcoords.top, texcoords.right),
        }};
        return true;
    case Layout::DisplayOrientation::Portrait:
        vertices = {{
            ScreenRectVertex(x, y, texcoords.bottom, texcoords.right),
            ScreenRectVertex(x + w, y, texcoords.top, texcoords.right),
            ScreenRectVertex(x, y + h, texcoords.bottom, texcoords.left),
            ScreenRectVertex(x + w, y + h, texcoords.top, texcoords.left),
        }};
        return true;
    case Layout::DisplayOrientation::LandscapeFlipped:
        vertices = {{
            ScreenRectVertex(x, y, texcoords.top, texcoords.right),
            ScreenRectVertex(x + w, y, texcoords.top, texcoords.left),
            ScreenRectVertex(x, y + h, texcoords.bottom, texcoords.right),
            ScreenRectVertex(x + w, y + h, texcoords.bottom, texcoords.left),
        }};
        return true;
    case Layout::DisplayOrientation::PortraitFlipped:
        vertices = {{
            ScreenRectVertex(x, y, texcoords.top, texcoords.left),
            ScreenRectVertex(x + w, y, texcoords.bottom, texcoords.left),
            ScreenRectVertex(x, y + h, texcoords.top, texcoords.right),
            ScreenRectVertex(x + w, y + h, texcoords.bottom, texcoords.right),
        }};
        return true;
    default:
        return false;
    }
}

/// How much the frames frame generation makes are sharpened (contrast adaptive sharpening,
/// percent). A made frame is the screens shrunk to the size of the interpolation and scaled back
/// up, which leaves it softer than the real frames around it; the difference shows as the picture
/// going soft and sharp at the rate of the display. It gets the sharpening the real frames get
/// (the sharpness setting, or the Sharpen effect) and a fixed amount on top for the round trip.
s32 MadeFrameSharpness(bool videotoolbox = false) {
    const int sharpness = g_sharpness.load(std::memory_order_relaxed);
    const int base = sharpness > 0 ? sharpness
                                   : (g_post_effect.load(std::memory_order_relaxed) == 1 ? 53 : 0);
    // VideoToolbox's frames are softer still: their color is stored at a quarter of the size.
    return std::clamp(base + (videotoolbox ? 45 : 25), 0, 100);
}

/// Draws a texture into a rectangle of the target (in pixels) with the present pipeline, without
/// an effect and at full opacity. `width` and `height` are the size of the target. `sharpness`
/// (percent) sharpens it with contrast adaptive sharpening.
void EncodeRect(id<MTLRenderCommandEncoder> encoder, id<MTLRenderPipelineState> pipeline,
                id<MTLSamplerState> sampler, id<MTLTexture> texture, f32 width, f32 height,
                f32 x, f32 y, f32 w, f32 h, f32 u0 = 0.0f, f32 v0 = 0.0f, f32 u1 = 1.0f,
                f32 v1 = 1.0f, s32 sharpness = 0) {
    [encoder setRenderPipelineState:pipeline];
    [encoder setViewport:MTLViewport{0.0, 0.0, width, height, 0.0, 1.0}];
    [encoder setBlendColorRed:0.0f green:0.0f blue:0.0f alpha:1.0f];
    [encoder setFragmentSamplerState:sampler atIndex:0];
    const std::array<ScreenRectVertex, 4> vertices{{
        ScreenRectVertex(x, y, u0, v0),
        ScreenRectVertex(x + w, y, u1, v0),
        ScreenRectVertex(x, y + h, u0, v1),
        ScreenRectVertex(x + w, y + h, u1, v1),
    }};
    const PresentUniforms uniforms = {
        .o_resolution = {width, height, 1.0f / width, 1.0f / height},
        .fill_color = {},
        .use_fill = 0,
        .effect = 0,
        .sharpness = sharpness,
        .sharpen_method = sharpness > 0 ? 1 : 0,
    };
    [encoder setVertexBytes:vertices.data()
                     length:sizeof(ScreenRectVertex) * vertices.size()
                    atIndex:0];
    [encoder setVertexBytes:&uniforms length:sizeof(uniforms) atIndex:1];
    [encoder setFragmentBytes:&uniforms length:sizeof(uniforms) atIndex:1];
    [encoder setFragmentTexture:texture atIndex:0];
    [encoder drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
}

/// Draws a texture over the whole target except the rectangle (in pixels), which something else
/// is going to cover: four strips around it with the matching part of the texture. The strips
/// share their edges with the rectangle, so nothing is drawn twice and nothing is left out.
void EncodeAround(id<MTLRenderCommandEncoder> encoder, id<MTLRenderPipelineState> pipeline,
                  id<MTLSamplerState> sampler, id<MTLTexture> texture, f32 width, f32 height,
                  f32 x, f32 y, f32 w, f32 h) {
    const f32 left = std::clamp(x, 0.0f, width);
    const f32 right = std::clamp(x + w, left, width);
    const f32 top = std::clamp(y, 0.0f, height);
    const f32 bottom = std::clamp(y + h, top, height);
    if (right <= left || bottom <= top) {
        // Nothing to keep free.
        EncodeRect(encoder, pipeline, sampler, texture, width, height, 0.0f, 0.0f, width, height);
        return;
    }
    const auto strip = [&](f32 sx, f32 sy, f32 sw, f32 sh) {
        if (sw <= 0.0f || sh <= 0.0f) {
            return;
        }
        EncodeRect(encoder, pipeline, sampler, texture, width, height, sx, sy, sw, sh, sx / width,
                   sy / height, (sx + sw) / width, (sy + sh) / height);
    };
    strip(0.0f, 0.0f, width, top);                      // above
    strip(0.0f, bottom, width, height - bottom);        // below
    strip(0.0f, top, left, bottom - top);               // left
    strip(right, top, width - right, bottom - top);     // right
}

/// Draws a texture over the whole target.
void EncodeFullscreen(id<MTLRenderCommandEncoder> encoder, id<MTLRenderPipelineState> pipeline,
                      id<MTLSamplerState> sampler, id<MTLTexture> texture, f32 width, f32 height) {
    EncodeRect(encoder, pipeline, sampler, texture, width, height, 0.0f, 0.0f, width, height);
}

#if AZAHAR_HAS_METALFX
/// Spatial scalers only exist on iOS 16 / macOS 13 and newer, and not on every GPU.
bool MetalFXSupported(id<MTLDevice> device) {
    if (@available(iOS 16.0, macOS 13.0, *)) {
        return NSClassFromString(@"MTLFXSpatialScalerDescriptor") != nil &&
               [MTLFXSpatialScalerDescriptor supportsDevice:device];
    }
    return false;
}
#endif

class RendererMetal final : public VideoCore::RendererBase {
public:
    explicit RendererMetal(Core::System& system, Pica::PicaCore& pica_, Frontend::EmuWindow& window,
                           Frontend::EmuWindow* secondary_window)
        : RendererBase{system, window, secondary_window}, pica{pica_}, scheduler{instance},
          rasterizer{system.Memory(), pica_,    system.CustomTexManager(),
                     *this,           instance, scheduler} {
        CompilePresentPipelines();
        AcquireLayer();
    }

    ~RendererMetal() override {
        StopPacer();
        scheduler.Finish();
        // A made frame may still be on its way to the screen. One that takes too long is given up
        // on: its callbacks only use what they share with this renderer (FrameGenerationOrder).
        for (int i = 0; i < 200 && fg_order->busy.load(std::memory_order_acquire); i++) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        if (fg_order->busy.load(std::memory_order_acquire)) {
            LOG_WARNING(Render, "Frame generation: a frame is still being made while the game "
                                "closes, giving it up");
            GiveUpOnFrames(false);
        }
        if (fg_generation != 0 && g_fg_hooks.finish) {
            g_fg_hooks.finish(fg_generation);
        }
    }

    [[nodiscard]] VideoCore::RasterizerInterface* Rasterizer() override {
        return &rasterizer;
    }

    void NotifySurfaceChanged(bool second) override {
        if (second) {
            second_layer_dirty = true;
        } else {
            layer_dirty = true;
        }
    }

    void SwapBuffers() override;

    void TryPresent(int timeout_ms, bool is_secondary) override {}

private:
    void CompilePresentPipelines();
    void AcquireLayer();
    CAMetalLayer* ConfigureLayer(void* surface);
    void PrepareRendertarget();
    void LoadFBToScreenInfo(const Pica::FramebufferConfig& framebuffer, ScreenInfo& screen_info,
                            bool right_eye);
    void RenderToLayer(CAMetalLayer* target, const Layout::FramebufferLayout& layout,
                       bool allow_upscale);
    bool UseFrameGeneration(const Layout::FramebufferLayout& layout);
    void RenderGenerated(CAMetalLayer* target, const Layout::FramebufferLayout& layout);
    /// Redraw frames: queues the redrawn picture and the real one on the display link. False when
    /// this frame is to be shown the usual way.
    bool RenderRedrawFrames(CAMetalLayer* target, const Layout::FramebufferLayout& layout);
    bool RenderPacedPlain(const Layout::FramebufferLayout& layout);
    /// A frame without frame generation through the display link (display sync), see
    /// QualityOptions::display_sync. False when the display link could not be started.
    bool RenderDisplaySynced(CAMetalLayer* target, const Layout::FramebufferLayout& layout);
    /// Gives the frame's draws textures that stay as they are until the display link has drawn
    /// them: the game's own pictures are copied. False (nothing done) when that would take about
    /// as much as drawing the screens once more.
    bool KeepScreenTextures(ScreenDraws& screens, u64 shown_pixels);
    /// The texture to make the next picture in instead of `current`: `current` itself unless the
    /// display link still shows it or has yet to, else another one of its kind out of `made`.
    id<MTLTexture> NextOutput(std::vector<id<MTLTexture>>& made, id<MTLTexture> current);
    void NoteFrameRhythm();
    /// How many of the 3DS's refreshes each new frame of the game is shown for with display
    /// sync: the frame cap, 2 while Steady 30 FPS sees a 30 FPS game, 0 to follow the game.
    int FrameHold() const;
    /// When frame generation last made a pair of frames: the display link stays a little while
    /// after, so a short stretch without frame generation does not restart it.
    std::chrono::steady_clock::time_point fg_last_generated{};
    bool PrepareFrameGenerationResources();
    void RenderScreenshot();
    void DrawScreens(id<MTLRenderCommandEncoder> encoder, const Layout::FramebufferLayout& layout);
    void DrawTopScreen(id<MTLRenderCommandEncoder> encoder, const Layout::FramebufferLayout& layout,
                       const Common::Rectangle<u32>& top_screen);
    void DrawBottomScreen(id<MTLRenderCommandEncoder> encoder,
                          const Layout::FramebufferLayout& layout,
                          const Common::Rectangle<u32>& bottom_screen);
    void DrawSingleScreen(id<MTLRenderCommandEncoder> encoder, u32 screen_id, float x, float y,
                          float w, float h, Layout::DisplayOrientation orientation);
    void DrawSingleScreenStereo(id<MTLRenderCommandEncoder> encoder, u32 screen_id_l,
                                u32 screen_id_r, float x, float y, float w, float h,
                                Layout::DisplayOrientation orientation);
    void SetOpacity(id<MTLRenderCommandEncoder> encoder, float alpha);
    /// Waits for the GPU work of the frame before the previous one (at most two frames ahead of
    /// the GPU). Not RendererBase::LimitFramesAheadOfGpu: that one runs only with upstream's
    /// optional setting.
    void WaitForPreviousFrame();
    void DrawQuad(id<MTLRenderCommandEncoder> encoder,
                  const std::array<ScreenRectVertex, 4>& vertices, id<MTLTexture> texture,
                  const PresentUniforms& uniforms);

#if AZAHAR_HAS_METALFX
    /// One screen draw that is run through the MetalFX spatial scaler.
    struct UpscaleJob {
        u32 screen_id{};
        Layout::DisplayOrientation orientation{};
        Common::Rectangle<f32> texcoords{};
        u32 in_width{};
        u32 in_height{};
        u32 out_width{};
        u32 out_height{};
        bool eligible{};
        bool ready{};
    };
    struct UpscaleSlot {
        id<MTLFXSpatialScaler> scaler = nil;
        /// With Metal 4 (the screens' upscaling only): MetalFX's Metal 4 spatial scaler
        /// (MTL4FXSpatialScaler), encoded into the Metal 4 queue's command buffer. `scaler` still
        /// gives the texture usage it needs.
        id scaler4 = nil;
        id<MTLTexture> input = nil;
        id<MTLTexture> output = nil;
        std::vector<id<MTLTexture>> outputs; ///< Those `output` goes through, see NextOutput
        u32 in_width{}, in_height{}, out_width{}, out_height{};
        bool failed{};
        bool has_output{}; ///< `output` holds the scaled result of a game frame
        u64 used_in{};     ///< The PrepareUpscaling that used it last
    };
    u64 upscale_count{}; ///< PrepareUpscaling calls: frames shown
    enum class UpscalePass { Off, Collect, Draw };

    bool UpscalingActive();
    void PrepareUpscaling(const Layout::FramebufferLayout& layout);
    bool EnsureUpscaleSlot(UpscaleSlot& slot, const UpscaleJob& job, bool metal4 = false);
    void DrawUpscaled(id<MTLRenderCommandEncoder> encoder, const UpscaleJob& job, float x,
                      float y, float w, float h);
    UpscaleJob MakeUpscaleJob(u32 screen_id, float w, float h,
                              Layout::DisplayOrientation orientation) const;
#endif

private:
    Pica::PicaCore& pica;
    Instance instance;
    Scheduler scheduler;
    RasterizerMetal rasterizer;

    CAMetalLayer* layer = nil;
    bool layer_dirty{};
    CAMetalLayer* second_layer = nil; ///< Layer of the secondary window (an external display)
    bool second_layer_dirty{true};

    id<MTLRenderPipelineState> present_pipeline = nil;
    /// Draws a screen's depth buffer into the depth input of MetalFX frame interpolation.
    id<MTLRenderPipelineState> depth_layout_pipeline = nil;
    /// The same into a half precision depth input (fx_depth R16Float, when MetalFX takes it).
    id<MTLRenderPipelineState> depth_layout_half_pipeline = nil;
    /// Whether the depth input of MetalFX holds the game's depth (else one value everywhere).
    bool fx_depth_real = false;
    /// The 2D overlay of the frame being shown changed (RasterizerMetal::EndOverlayFrame).
    bool fg_overlay_changed = false;
    /// Nothing of the 3D picture of the frame being shown moved (RasterizerMetal::FrameStill).
    bool fg_frame_still = false;
    u32 fg_still_skips = 0; ///< Frames with no frame made before them for it, since the last log
    u32 fg_overlay_frames = 0;
    u32 fg_overlay_skips = 0;
    /// Made frames with and without the game's depth since the last log line.
    u32 fx_depth_with = 0;
    u32 fx_depth_without = 0;
    /// A post-processing shader the user wrote (see SetCustomPostShader), or nil.
    id<MTLRenderPipelineState> custom_post_pipeline = nil;
    id<MTLRenderPipelineState> present_anaglyph_pipeline = nil;
    id<MTLRenderPipelineState> present_interlaced_pipeline = nil;
    std::array<id<MTLSamplerState>, 2> present_samplers{};

    std::array<ScreenInfo, 3> screen_infos{};
    std::array<std::array<f32, 4>, 3> fill_colors{};
    std::array<bool, 3> use_fill{};
    std::array<f32, 4> o_resolution{};
    u64 previous_frame_tick{};
    /// The frame before previous_frame_tick, the one Wait for GPU Each Frame waits for.
    u64 older_frame_tick{};
    // Pictures with draws left out, kept back (HoldPicture).
    bool HoldPicture();
    u32 held_refreshes{};              ///< In a row
    u32 held_start{};                  ///< Of them, before the one kept back now
    u32 held_length{};                 ///< How long the one kept back before it lasted
    u32 hold_again{};                  ///< Not before this refresh (fg_swaps)
    u32 hold_failed{};                 ///< How often it was not enough lately
    std::array<u64, 2> held_picture{}; ///< The one kept back: the top and the bottom screen's
    bool held_update{};                ///< It is still to be shown (game_frames_updated)
    std::array<u32, 3> held_log{};     ///< Kept back, draws missing, shown with draws missing
    std::chrono::steady_clock::time_point held_logged{};

    // Frame generation (see FrameGeneratorHooks). A frame of the game is drawn at full size into
    // a color picture, which is what is shown as the real frame. A smaller copy of the screens'
    // area goes into one of the slots; the interpolation makes the frame between the copies of
    // the previous frame and this one, which is scaled back up and shown before the real frame.
    // VideoToolbox (FrameGeneratorHooks) writes the made frame into a slot as well, fg_slots / 2
    // ahead of the frame's own copy: with two frames being made at once, the copies of three real
    // frames are read or written (the one before both, and theirs) and the made frames of three
    // (the two being made, and the one the display may still be drawing), all in different slots.
    // Eight are enough for that. With four in progress (60 FPS games, FrameGenerationGate) it is
    // five and five, and twelve slots.
    static constexpr u32 FG_SLOTS = 8;
    static constexpr u32 FG_SLOTS_60 = 12;
    u32 fg_slots{FG_SLOTS}; ///< As many as the slots were made with
    // Enough for the frames that wait for the display with display-driven pacing, with two being
    // made at once (FG_IN_FLIGHT): the pair on screen and the one waiting, plus the two in
    // progress. Real frames: on screen, waiting, two being made (one ring entry to spare).
    // Made frames: the same four. With four in progress (60 FPS games) two more real frames. A
    // made one is only drawn once those before it are with the display link, so four stay enough.
    static constexpr u32 FG_COLORS = 5;
    static constexpr u32 FG_COLORS_60 = 7;
    static constexpr u32 FG_MADE = 4;
    u32 fg_colors{FG_COLORS}; ///< As many of fg_color as there are
    /// Made for 60 FPS games as well: "All Games" on a 120 Hz display (UseFrameGeneration).
    bool fg_for_sixty{};
    bool fg_ready{};
    bool fg_failed{};
    u32 fg_layout_width{}, fg_layout_height{}; ///< Screen size the pictures were made for
    u32 fg_slot_width{}, fg_slot_height{};     ///< Size of the slots (the smaller copies)
    /// The area of the color picture that is copied into a slot and where the made frame is drawn
    /// back, in pixels of the screen: the screens, not the empty space around them.
    f32 fg_area_x{}, fg_area_y{}, fg_area_width{}, fg_area_height{};
    Common::Rectangle<u32> fg_screens{}; ///< The screens' area the slots were made for
    std::array<u32, 12> fg_layout_signature{}; ///< Where the screens were, to notice a rotation
    int fg_size{-1};                     ///< frame_generation_size the slots were made with
    u32 fg_cur{};
    int fg_prev{-1};
    /// Frames being made (at most FG_IN_FLIGHT): their callbacks show them and the real frames
    /// after them, in the order they were started (FrameGenerationOrder). Two at once let the
    /// next game frame start while the previous made frame is still on the GPU: when iOS lowers
    /// the GPU's clock, a game frame and its made frame together take longer than a frame of the
    /// game from start to finish, while still fitting in one frame's time of the GPU. With only one,
    /// every frame that came during that time was dropped (half of them in Majora's Mask 3D).
    /// 60 FPS games: see FrameGenerationGate.
    static constexpr int FG_IN_FLIGHT = 2;
    FrameGenerationGate fg_gate;
    bool fg_sixty{}; ///< The game draws at 60 FPS now (UseFrameGeneration)
    /// How long the emulation waited for the GPU at the end of the last frame (seconds).
    double fg_waited{};
    /// The time of the last real frame, as the interpolation gets it (nanoseconds).
    s64 fg_frame_time{};
    /// Shows the frames in the order they were started, whichever callback comes first (the
    /// interpolation's queue, the game's queue, VideoToolbox), one at a time. The callbacks share
    /// it with the renderer and use nothing else of it: the callback of a frame that was given up
    /// on can come at any time, also after the game was closed and the renderer is gone.
    struct FrameGenerationOrder {
        std::mutex mutex;
        u64 issued = 0;    ///< Frames started
        u64 next = 0;      ///< The next frame to show; older ones are shown or given up on
        bool draining = false;
        std::map<u64, std::function<void()>> ready;
        std::deque<double> starts; ///< When the frames not yet shown were started
        std::atomic<int> busy{0};  ///< Frames being made, or being shown
        std::atomic<int> on_gpu{0}; ///< Frames whose picture the GPU has not finished
        /// When the oldest of them was started (steady clock seconds), 0 without any.
        std::atomic<double> busy_since{0.0};
        /// Goes up when frames are given up on: the callbacks of older ones do nothing then.
        std::atomic<u32> epoch{0};
        /// Made frames that failed in a row: when the interpolation rejects every frame, stop.
        std::atomic<u32> failures{0};
        std::atomic<bool> reset_history{false};
        /// When the last real frame is set to reach the screen (CACurrentMediaTime), which spaces
        /// the frames after it evenly.
        std::atomic<double> last_real_time{0.0};
        std::atomic<u64> event_value{0}; ///< The last value of fg_event
    };
    std::shared_ptr<FrameGenerationOrder> fg_order = std::make_shared<FrameGenerationOrder>();
    /// A frame's place in that order.
    struct Turn {
        u64 sequence = 0;
        /// Called by whichever callback finishes the frame: runs `show` once every frame started
        /// before it is shown (or given up on), on the thread of the callback that completes the
        /// run. Only one thread shows frames at a time, so they reach the screen (or the display
        /// link) in order.
        std::function<void(std::function<void()> show)> deliver;
    };
    Turn TakeTurn();
    /// Frames being made whose callbacks have not come for too long: they are left out. They may
    /// still be written, so the frames after them get slots of their own (`renew_slots`, not
    /// needed when the slots are replaced or let go of anyway).
    void GiveUpOnFrames(bool renew_slots);
    /// The slots in use (FrameGeneratorHooks::prepare), 0 without any.
    u64 fg_generation{};
    u32 fg_swaps{};      ///< SwapBuffers calls (60 per second of emulation)
    u32 fg_last_swaps{}; ///< fg_swaps at the previous new frame
    u32 plain_last_swaps{}; ///< fg_swaps at the previous frame shown without frame generation
    // How many of the 3DS's refreshes the game's frames lasted, counted per second and logged
    // when they were not all the same (an uneven frame rhythm, see SwapBuffers).
    std::array<u32, 4> rhythm{};
    u32 rhythm_last_swaps{};
    /// Steady 30 FPS (QualityOptions::steady_thirty): refreshes of the 3DS per new frame of the
    /// game, smoothed, how many new frames in a row lasted a single refresh, and whether the game
    /// counts as a 30 FPS game now.
    f32 steady_cadence{1.0f};
    u32 steady_short_run{};
    bool steady_active{};
    u32 steady_exit_swap{}; ///< fg_swaps when Steady 30 FPS last stopped
    std::chrono::steady_clock::time_point rhythm_start{};
    /// Display sync: the pictures waiting for the display link or on screen. One that is on screen
    /// or waiting is never drawn over (see RenderDisplaySynced).
    static constexpr u32 DS_COLORS = 6;
    /// Only used for frames whose screens are not drawn by the display link itself.
    std::array<id<MTLTexture>, DS_COLORS> ds_color{};
    u32 ds_color_idle{}; ///< Frames since one of them was drawn
    /// Copies of the game's pictures for the display link (KeepScreenTextures).
    std::vector<id<MTLTexture>> ds_copies;
    int ds_direct_logged{-1}; ///< How the frames reach the display, for the log
    u32 ds_index{};
    u32 ds_width{}, ds_height{};
    id<MTLEvent> ds_event = nil;
    u64 ds_event_value{};
    // Redraw frames (RenderRedrawFrames).
    std::vector<id<MTLTexture>> rd_pictures; ///< The composed screens
    u64 rd_between_number = 0;
    u64 rd_picture = 0;
    std::chrono::steady_clock::time_point rd_last{};
    double rd_interval = 1.0 / 30.0;
    u32 rd_pairs = 0;
    u32 rd_alone = 0;
    /// The same for the made and real frames of frame generation, which are handed over from the
    /// callbacks of the interpolation (one frame at a time, so the values stay in order).
    id<MTLEvent> fg_event = nil;
    u32 fg_swaps_before{0}; ///< Refreshes the game's frame before lasted (UseFrameGeneration)
    f32 fg_cadence{1.0f}; ///< Swaps per new frame of the game, smoothed: 2 for a 30 FPS game
    bool fg_hz_warned{};  ///< Logged that a 60 FPS game needs a 120 Hz display
    // Adaptive frame generation and pausing (AdaptFrameGeneration), on the emulation thread.
    int fga_level{1};          ///< Index in ADAPTIVE_SIZES, starts at half
    int fga_behind{};          ///< Seconds in a row the made frames took most of their time
    int fga_losing{};          ///< Seconds in a row frames were actually lost (not made in time)
    int fga_ahead{};           ///< Seconds in a row with plenty of room
    int fga_hold{};            ///< Seconds before the size may go up again
    bool fga_paused{};
    int fga_paused_seconds{};
    int fga_pause_length{};    ///< Seconds this pause lasts
    std::chrono::steady_clock::time_point fga_resumed_at{}; ///< When the last pause ended
    std::chrono::steady_clock::time_point fga_window{};
    /// When each adaptive size was last left for being too slow: it is not tried again for a
    /// while, so the size does not go back up into a scene that was already too heavy for it.
    std::array<std::chrono::steady_clock::time_point, 4> fga_too_slow_at{};
    // Checking that a smaller size made the frames faster (see AdaptFrameGeneration).
    int fga_checking{};          ///< Seconds left before comparing
    double fga_before_ms{};      ///< Time of a made frame before going smaller
    int fga_before_level{};      ///< The size before going smaller
    int fga_floor_level{3};      ///< No smaller than this: a smaller size did not help
    void AdaptFrameGeneration();
    int FrameGenerationSize() const;
    std::chrono::steady_clock::time_point fg_last_frame{};
    double fg_interval{};
    /// The pictures of the frames in color at full size, shown as the real frames.
    std::array<id<MTLTexture>, FG_COLORS_60> fg_color{};
    /// Made frames composed at full size, for display-driven pacing.
    std::array<id<MTLTexture>, FG_MADE> fg_made{};
    // Diagnostic copies live as long as their matching made pictures in the pacer.
    std::array<id<MTLTexture>, FG_MADE> fx_raw_frames{};
    bool fx_comparison_logged = false;
    u32 fg_made_index{};
    /// One of them, made now if it is not there yet (PrepareFrameGenerationResources).
    id<MTLTexture> MadePicture(u32 index);
    std::shared_ptr<const ScreenDraws> CompareFrames(id<MTLTexture> raw, id<MTLTexture> finished);
    /// The method the resources were made for (MetalFX's interpolator needs shader writes on the
    /// made frames), and the color picture of the previous real frame.
    bool fg_metalfx{false};
    bool fg_prev_has_planes{}; ///< Only VideoToolbox populates the YCbCr slots.
    int fg_prev_color{-1};
    // MetalFX frame interpolation (the other method of frame generation). The objects are used
    // through the Objective-C runtime (selectors and key-value coding), so the code does not
    // depend on the SDK's declarations.
    id fx_interpolator = nil;
    id fx_scaler = nil; ///< A temporal scaler at 1:1, only when the interpolator wants one
    /// The interpolator (and fx_scaler) are MetalFX's Metal 4 effects, made with the Metal 4
    /// renderer's MTL4Compiler: frame generation's passes go into the Metal 4 queue right after
    /// the game's frame (a submit of their own, no events between two queues), not fx_queue.
    bool fx_metal4 = false;
    /// The system made no Metal 4 interpolator: the classic one on fx_queue from then on.
    bool fx_metal4_refused = false;
    std::array<id<MTLTexture>, 2> fx_scaled{};
    id<MTLTexture> fx_depth = nil;
    id<MTLTexture> fx_previous_depth = nil;
    u64 fx_depth_frame = 0;
    bool fx_depth_pair = false;
    /// Temporal anti-aliasing of the top screen (QualityOptions::temporal_aa): a MetalFX temporal
    /// scaler at 1:1 over its picture, with the game's depth and motion laid out like the picture
    /// and the 2D mask as its reactive mask (ApplyTemporalAA).
    id taa_scaler = nil;
    std::shared_ptr<TemporalAA> taa_making; ///< Being made in the background, one at a time
    id<MTLLibrary> present_library = nil;          ///< Shaders::PRESENT
    id<MTLRenderPipelineState> taa_overlay_pipeline = nil; ///< taa_overlay_fs, output format
    MTLPixelFormat taa_overlay_format = MTLPixelFormatInvalid;
    id<MTLTexture> taa_output = nil;
    std::vector<id<MTLTexture>> taa_outputs; ///< Those it goes through, see NextOutput
    id<MTLTexture> taa_resolved = nil;       ///< MetalFX's output before taa_sharpen_fs
    /// MetalFX Temporal upscaling: the top screen's size on the display in the picture's
    /// orientation (rows and columns of its texture), from the last frame drawn; 0 not known yet.
    std::array<f32, 2> taa_shown{};
    bool taa_upscaled = false;        ///< taa_output is larger than the picture it was made from
    std::array<u32, 2> taa_tried{};   ///< Output size of the last scaler that could not be made
    f32 taa_max_scale = 0.0f;         ///< Largest scale MetalFX's temporal scaler takes here
    id<MTLRenderPipelineState> taa_sharpen_pipeline = nil; ///< taa_sharpen_fs, output format
    MTLPixelFormat taa_sharpen_format = MTLPixelFormatInvalid;
    id<MTLTexture> taa_depth = nil;
    id<MTLTexture> taa_motion = nil;
    id<MTLTexture> taa_mask = nil;
    /// The shown part of the picture, nil when all of it is shown (then the scaler takes the
    /// picture itself).
    id<MTLTexture> taa_picture = nil;
    id<MTLRenderPipelineState> taa_inputs_pipeline = nil; ///< taa_inputs_fs or .._picture_fs
    bool taa_reactive = false;      ///< The scaler takes the 2D mask as its reactive mask
    bool taa_reset = true;          ///< Its history starts over at the next frame
    bool taa_failed = false;        ///< The system made no scaler for this picture
    id<MTLTexture> taa_source = nil; ///< The picture the output was made from
    u64 taa_frame = ~0ULL;          ///< The picture number (ScreenInfo::picture) of it
    u32 taa_frames = 0;             ///< Frames anti-aliased since the last log
    u32 taa_skipped = 0;            ///< and not (no depth or motion of the picture)
    int taa_jitter_percent_logged = 100;
    int taa_state_logged = -1;      ///< 1 anti-aliasing, 0 skipped (for the log), -1 not yet
    id<MTLTexture> fx_motion = nil;
    // Optical flow for the motion texture (QualityOptions::frame_generation_flow).
    id<MTLComputePipelineState> fx_flow_down = nil;
    id<MTLComputePipelineState> fx_flow_coarse = nil;
    id<MTLComputePipelineState> fx_flow_refine = nil;
    id<MTLComputePipelineState> fx_flow_expand = nil;
    id<MTLComputePipelineState> fx_flow_median = nil;
    id<MTLComputePipelineState> fx_flow_how = nil;
    /// The cleaned coarse vectors of this frame and the last one (a prediction for this one).
    std::array<id<MTLTexture>, 2> fx_flow_coarse_filtered{};
    u32 fx_flow_coarse_index = 0;
    id<MTLTexture> fx_flow_blocks_filtered = nil;
    id<MTLTexture> fx_flow_how_tex = nil; ///< Per block, how its pixels get their vectors
    /// This real frame's and the one's before (fx_luma_index is this one's), which are kept from
    /// frame to frame.
    std::array<id<MTLTexture>, 2> fx_luma{};
    std::array<id<MTLTexture>, 2> fx_luma_full{}; ///< At the size of the motion input
    u32 fx_luma_index = 0;
    u64 fx_luma_frame = ~0ULL; ///< The real frame (fx_real_frame) of the latest
    std::array<id<MTLTexture>, 2> fx_luma16{};
    id<MTLTexture> fx_flow_top_tex = nil;
    id<MTLTexture> fx_flow_top_filtered = nil;
    id<MTLComputePipelineState> fx_flow_down_luma = nil;
    id<MTLComputePipelineState> fx_flow_top = nil;
    id<MTLTexture> fx_flow_coarse_tex = nil;
    id<MTLTexture> fx_flow_blocks = nil;
    /// Per 8x8 block, how far the best match is off (flow_refine), and whether it is this frame's.
    id<MTLTexture> fx_flow_misfit = nil;
    id<MTLTexture> fx_flow_changed = nil;       ///< Per block, the change in place
    id<MTLTexture> fx_flow_misfit_final = nil;  ///< What the fallback uses (flow_in_place)
    id<MTLComputePipelineState> fx_flow_in_place = nil;
    id<MTLComputePipelineState> fx_flow_still_share = nil;
    id<MTLTexture> fx_flow_still_tex = nil; ///< 1x1: the share of blocks that did not move
    bool fx_misfit_valid = false;
    /// Draws the real frame over the made one where no motion explains the change.
    id<MTLRenderPipelineState> made_fallback_pipeline = nil;
    /// Diagnostic: the game's motion vectors over a screen (QualityOptions::motion_view).
    id<MTLRenderPipelineState> motion_view_pipeline = nil;
    /// Draws a screen's game motion vectors into the motion input of MetalFX, and the per-pixel
    /// masks into fx_overlay_mask.
    id<MTLRenderPipelineState> game_motion_pipeline = nil;
    id<MTLRenderPipelineState> midpoint_motion_pipeline = nil;
    id<MTLRenderPipelineState> hud_background_pipeline = nil;
    u32 fx_background_inputs = 0;
    id<MTLRenderPipelineState> hud_mask_pipeline = nil; ///< Leaves optical flow untouched
    /// The real frame over a made one where the per-pixel 2D mask has text, menus or HUDs.
    id<MTLRenderPipelineState> made_overlay_pipeline = nil;
    id<MTLRenderPipelineState> made_repair_pipeline = nil;
    /// How much of the real frame each pixel of a made one shows (R8, the masks' size), from the
    /// 2D masks and the motion (made_overlay_alpha_fs), which made_overlay_pipeline looks up.
    id<MTLRenderPipelineState> made_overlay_alpha_pipeline = nil;
    /// For immediate 30-to-60 repair, also keep the HUD coverage before motion expansion.
    id<MTLRenderPipelineState> made_repair_alpha_pipeline = nil;
    /// One for each made frame that may still wait for the display, as in fg_made.
    std::array<id<MTLTexture>, FG_MADE> fx_overlay_alphas{};
    /// Whether the picture jumped between two real frames (made_cut_fs, one pixel, fx_cut): the
    /// real frame is shown in place of the made one then.
    id<MTLRenderPipelineState> made_cut_pipeline = nil;
    id<MTLTexture> fx_cut = nil;
    /// Where a made frame cannot be right (made_check_fs, RG), and how much of the real frame to
    /// show there (made_spread_fs, R8): a pixel for each 4x4 of the masks.
    id<MTLRenderPipelineState> made_check_pipeline = nil;
    /// Paired depth can reuse a foreground motion proposal per block in BA.
    id<MTLRenderPipelineState> made_check_motion_pipeline = nil;
    id<MTLRenderPipelineState> made_spread_pipeline = nil;
    id<MTLTexture> fx_check = nil;
    id<MTLTexture> fx_misplaced = nil;
    u32 fx_motion_checks = 0; ///< Frames using block motion proposals for midpoint repair
    u32 fx_hud_repaired = 0; ///< Made frames using separate HUD coverage in midpoint repair
    u32 fx_depth_checked = 0; ///< Subset checked with both depth images
    u32 fx_checked = 0; ///< Made frames that were checked so (log)
    /// The per-pixel masks (RG8, the size of the motion input) of the last two real frames that
    /// made a frame, and which real frame (fx_real_frame) each one is of. The first channel is the
    /// 2D, the second what one can see through or whose motion is a guess.
    std::array<id<MTLTexture>, 2> fx_overlay_mask{};
    std::array<u64, 2> fx_overlay_mask_frame{~0ULL, ~0ULL};
    u32 fx_overlay_index = 0;
    bool fx_overlay_now = false; ///< This frame's mask was drawn (EncodeGameMotion)
    u64 fx_real_frame = 0;
    u32 fx_overlay_used = 0;     ///< Made frames with the 2D mask over them (log)
    u32 fx_overlay_unused = 0;
    u32 fx_masks_only = 0; ///< HUD marks used without forwarding game vectors
    u32 fx_empty_masks = 0; ///< Only the two-frame check was available
    bool fx_hud_drawn = false;
    /// The same for VideoToolbox frame generation (EncodeVideoToolboxMask): the game's motion
    /// laid out at the size of the frames it interpolates (only for the mask's spread along the
    /// motion), the 2D masks of the last two real frames, and how much of the real frame each
    /// pixel of a made frame shows (one per made frame that may still be on its way).
    id<MTLTexture> vt_motion = nil;
    std::array<id<MTLTexture>, 2> vt_overlay_mask{};
    std::array<u64, 2> vt_overlay_mask_frame{~0ULL, ~0ULL};
    u32 vt_overlay_index = 0;
    bool vt_overlay_now = false; ///< This frame's mask was drawn
    /// As many as frames in progress, and two to spare.
    std::array<id<MTLTexture>, FrameGenerationGate::MOST_IN_PROGRESS + 2> vt_overlay_alpha{};
    u32 vt_overlay_alpha_index = 0;
    u32 vt_overlay_used = 0; ///< VideoToolbox frames with the 2D mask over them (log)
    u32 vt_overlay_unused = 0;
    /// The top screen of this frame for frame generation (FrameGenerationTopScreen), and the
    /// layout it is in.
    const ScreenInfo* fx_top_screen = nullptr;
    Layout::FramebufferLayout fx_layout{};
    /// Whether the motion input of MetalFX holds the game's motion of an earlier frame.
    bool fx_motion_from_game = false;
    /// Where this frame's game motion went in the motion input (x, y, width, height as shares of
    /// it, so of the frame generation area); zero width when it has none. The real-frame fallback
    /// stays off it: the misfit of the optical flow there says nothing about the game's motion.
    std::array<f32, 4> fx_game_motion_area{};
    u32 fx_flow_skipped = 0; ///< Interpolated frames that needed no optical flow (log)
    u32 fx_game_motion_with = 0;
    u32 fx_game_motion_without = 0;
    bool fx_flow_failed{false};
    bool fx_motion_from_flow = false; ///< The motion input holds the flow of an earlier frame
    FlowBudget fx_flow_budget;        ///< 60 FPS games: no flow while it costs made frames
    u32 fx_flow_frames{};
    /// The interpolation runs on a queue of its own, after the real picture (an event), so the
    /// next frames of the game do not wait behind it on the GPU.
    id<MTLCommandQueue> fx_queue = nil;
    id<MTLEvent> fx_event = nil;
    u64 fx_event_value{};
    /// Signalled at the end of the interpolation's buffer; the game's next work waits for it.
    id<MTLEvent> fx_done_event = nil;
    /// This frame's last command buffer with the game's own work (the one the interpolation
    /// waits for), 0 if no frame was made: WaitForPreviousFrame waits for it, not for the buffer
    /// after it, which waits for the made frame.
    u64 fg_game_tick = 0;
    u64 fx_done_value{};
    u32 fx_width{}, fx_height{};             ///< Size the interpolator works at
    u32 fx_layout_width{}, fx_layout_height{}; ///< Screen size it was made for
    f32 fx_scale{1.0f};
    f32 fx_area_width{}, fx_area_height{}; ///< Area of the screen the interpolation covers
    /// With a scale below one the pictures are shrunk before and the made frame is enlarged
    /// after: the interpolator's cost goes with the pixels.
    std::array<id<MTLTexture>, 2> fx_small_color{};
    /// Which real frame (fx_real_frame) each of them is.
    std::array<u64, 2> fx_small_frame{~0ULL, ~0ULL};
    id<MTLTexture> fx_small_out = nil;
    id<MTLTexture> fx_full_out = nil; ///< Output at the screen size (when not shrunk)
    u32 fx_small_index{};
    bool fx_small_has_background = false; ///< The most recent input used HUD removal.
    bool fx_failed{false};
    bool fx_reset{true};
    u32 fx_scaled_index{};
    bool PrepareMetalFX(u32 layout_width, u32 layout_height, f32 area_width, f32 area_height,
                        f32 scale);
    /// Motion vectors from the previous to the current real frame into fx_motion, on `buffer`.
    void EncodeMotionVectors(id<MTLCommandBuffer> buffer, id<MTLTexture> color,
                             id<MTLTexture> previous, bool zero,
                             const std::array<s32, 4>& covered);
    /// Compares a frame MetalFX made with the real ones on either side (all at the size of the
    /// interpolation): how much of the real frame to show in place of it where it cannot be right,
    /// a pixel for each 4x4 of the masks (nil: not checked). mask_before may be nil.
    id<MTLTexture> EncodeMadeCheck(id<MTLCommandBuffer> buffer, id<MTLTexture> now,
                                   id<MTLTexture> before, id<MTLTexture> made,
                                   id<MTLTexture> mask_now, id<MTLTexture> mask_before);
    void EncodeFrameGenerationDepth(const Layout::FramebufferLayout& layout);
    /// The GPU was behind and a made frame was lost: whether the optical flow stops for a while.
    void NoteFlowCost();
    /// Temporal anti-aliasing of the top screen's picture (QualityOptions::temporal_aa): its
    /// texture becomes the scaler's output.
    void ApplyTemporalAA();
    enum class TemporalAAState {
        Ready,  ///< Made and taken over
        Making, ///< In the background still
        Failed, ///< The system made no scaler
    };
    /// Gets the scaler and textures for this size: starts making them in the background and takes
    /// them over in a later frame.
    TemporalAAState CreateTemporalAA(id<MTLTexture> color, const PicturePart& part, u32 out_width,
                                     u32 out_height);
    /// Upscaling is MetalFX Temporal (and MetalFX is there): temporal anti-aliasing makes the top
    /// screen's picture at the size it is shown at.
    bool TemporalUpscaling();
    /// The largest scale per axis MetalFX's temporal scaler takes on this device.
    f32 TemporalMaxScale();
    const ScreenInfo* FrameGenerationTopScreen(const Layout::FramebufferLayout& layout) const;
    bool TopScreenRect(const Layout::FramebufferLayout& layout, f32 target_w, f32 target_h, f32& x,
                       f32& y, f32& w, f32& h, Layout::DisplayOrientation& orientation) const;
    void EncodeGameMotion(id<MTLCommandBuffer> buffer, const Layout::FramebufferLayout& layout,
                          bool flow_ran, id<MTLTexture> color, id<MTLTexture> previous);
    /// The part of the motion input EncodeGameMotion draws the game's motion over (its corners in
    /// pixels, see flow_covered in the optical flow's shaders); all 0 when it draws none.
    std::array<s32, 4> GameMotionPixels() const;
    /// The last part of the optical flow, once the game's motion is drawn: what changed in place.
    void EncodeFlowInPlace(id<MTLCommandBuffer> buffer, const std::array<s32, 4>& covered);
    bool GameMotionCoversArea() const;
    bool OverlayCoversArea() const;
    bool TopMotionCoversArea(id<MTLTexture> target) const;
    /// Whether the game's motion of the top screen fills a texture laid out over the area of
    /// frame generation (fx_motion for MetalFX, vt_motion for VideoToolbox).
    bool GameMotionCoversArea(id<MTLTexture> target) const;
    /// VideoToolbox frame generation's per-pixel 2D mask of this real frame (as MetalFX's,
    /// EncodeGameMotion): drawn at the size of the frames it interpolates. Whether it was.
    bool EncodeVideoToolboxMask(const Layout::FramebufferLayout& layout);
    /// How much of the real frame each pixel of the VideoToolbox frame made before it shows,
    /// from this frame's mask and the one before (nil: no mask).
    id<MTLTexture> EncodeVideoToolboxOverlayAlpha();
    void DrawMotionView(id<MTLRenderCommandEncoder> encoder, const ScreenInfo& screen_info,
                        float x, float y, float w, float h,
                        Layout::DisplayOrientation orientation);
    /// With the GPU Pass Timing diagnostic: the made frame's command buffer ends after the work of
    /// one stage (FX_STAGE_NAMES), which is timed, and the next stage goes into a new one.
    void EndFxStage(__strong id<MTLCommandBuffer>& buffer, int stage);
    bool fx_time_stages = false; ///< This made frame's stages are timed (EndFxStage)
    /// The same on the Metal 4 queue, where the made frame is one submit: the GPU notes the time
    /// at the end of each stage.
    std::shared_ptr<Metal4::StageClock> fx_stage_clock;
    std::shared_ptr<std::atomic<double>> fx_frame_start; ///< When its GPU work began
    /// When the last stage timed so far ended: a stage's command buffer starts on the GPU before
    /// the one before it is done (it waits there for its results), so each stage counts from then.
    std::shared_ptr<std::atomic<double>> fx_stage_end;
    bool EncodeMetalFX(__strong id<MTLCommandBuffer>& buffer, id<MTLTexture> color,
                       id<MTLTexture> previous,
                       id<MTLTexture> output, double delta_time);
    /// Display-driven pacing: a CAMetalDisplayLink on a thread of its own shows the frames.
    std::shared_ptr<DisplayPacer> fg_pacer;
    /// With the Metal 4 renderer: what frame generation's show draws and presents itself (a
    /// VideoToolbox frame, the frames without display-driven pacing), on a Metal 4 lane of its
    /// own (show runs on callback threads, one frame at a time). Shared with show's callbacks,
    /// which may outlive a frame of the renderer.
    std::shared_ptr<Metal4::Lane> fg_show_lane;
    bool fg_show_lane_failed = false; ///< It could not be made, not tried again
    id fg_pacer_link = nil;     ///< CAMetalDisplayLink (iOS 17)
    id fg_pacer_delegate = nil; ///< AzaharPacerDelegate
    NSThread* fg_pacer_thread = nil;
    // Signalled by the pacing thread once it has invalidated the display link.
    dispatch_semaphore_t fg_pacer_done = nil;
    CAMetalLayer* fg_pacer_layer = nil;
    int fg_pacer_hz{};
    bool StartPacer(CAMetalLayer* layer);
    void StopPacer();
    u32 fg_color_index{};
#if AZAHAR_HAS_METALFX
    /// Scales the made frame back up to the size of its area on the screen.
    UpscaleSlot fg_upscale{};
    bool fg_upscale_tried{}; ///< fg_upscale was made (or refused) for the current setup
    void PrepareFrameGenerationUpscaler();
    /// The same for the frames MetalFX frame interpolation makes at a smaller size.
    UpscaleSlot fx_upscale{};
    /// What it is scaled up into when the display link puts the made frame together itself (60 FPS
    /// games, see RenderGenerated): one for each that may still wait for the display.
    std::array<id<MTLTexture>, FG_MADE> fx_upscale_outputs{};
#endif
    id<MTLComputePipelineState> fg_to_ycbcr = nil;   ///< Color picture to the slot's planes
    id<MTLRenderPipelineState> fg_from_ycbcr = nil;  ///< Slot planes onto the screen
    id<MTLSamplerState> fg_sampler = nil;

#if AZAHAR_HAS_METALFX
    std::vector<UpscaleJob> upscale_jobs;
    std::vector<UpscaleSlot> upscale_slots;
    UpscalePass upscale_pass{UpscalePass::Off};
    std::size_t upscale_cursor{};
    int metalfx_support{-1}; // -1 unknown, 0 no, 1 yes
#endif
};

void RendererMetal::CompilePresentPipelines() {
    id<MTLDevice> device = instance.GetDevice();
    NSError* error = nil;
    id<MTLLibrary> library = [device newLibraryWithSource:ToNSString(Shaders::PRESENT)
                                                  options:[MTLCompileOptions new]
                                                    error:&error];
    ASSERT_MSG(library, "Failed to compile Metal present shaders: {}",
               error ? [error.localizedDescription UTF8String] : "unknown error");
    present_library = library;

    const auto make_pipeline = [&](MTLPixelFormat format, NSString* fragment = @"present_fs") {
        MTLRenderPipelineDescriptor* desc = [MTLRenderPipelineDescriptor new];
        desc.vertexFunction = [library newFunctionWithName:@"present_vs"];
        desc.fragmentFunction = [library newFunctionWithName:fragment];
        MTLRenderPipelineColorAttachmentDescriptor* color = desc.colorAttachments[0];
        color.pixelFormat = format;
        // The second layer (e.g. a translucent bottom screen) is blended using the blend color.
        color.blendingEnabled = YES;
        color.rgbBlendOperation = MTLBlendOperationAdd;
        color.alphaBlendOperation = MTLBlendOperationAdd;
        color.sourceRGBBlendFactor = MTLBlendFactorBlendAlpha;
        color.destinationRGBBlendFactor = MTLBlendFactorOneMinusBlendAlpha;
        color.sourceAlphaBlendFactor = MTLBlendFactorOne;
        color.destinationAlphaBlendFactor = MTLBlendFactorZero;
        NSError* pipeline_error = nil;
        id<MTLRenderPipelineState> pipeline =
            [device newRenderPipelineStateWithDescriptor:desc error:&pipeline_error];
        ASSERT_MSG(pipeline, "Failed to create Metal present pipeline: {}",
                   pipeline_error ? [pipeline_error.localizedDescription UTF8String] : "unknown");
        return pipeline;
    };
    present_pipeline = make_pipeline(MTLPixelFormatBGRA8Unorm);
    {
        MTLRenderPipelineDescriptor* desc = [MTLRenderPipelineDescriptor new];
        desc.vertexFunction = [library newFunctionWithName:@"present_vs"];
        desc.fragmentFunction = [library newFunctionWithName:@"hud_background_fs"];
        desc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        if (desc.fragmentFunction != nil) {
            hud_background_pipeline = [device newRenderPipelineStateWithDescriptor:desc error:nil];
        }
        if (hud_background_pipeline == nil) {
            LOG_WARNING(Render, "MetalFX: pre-HUD scene unavailable, using HUD mask only");
        }
    }
    {
        // Like the present pipeline, but blended by the alpha the shader gives each pixel.
        MTLRenderPipelineDescriptor* desc = [MTLRenderPipelineDescriptor new];
        desc.vertexFunction = [library newFunctionWithName:@"present_vs"];
        desc.fragmentFunction = [library newFunctionWithName:@"made_fallback_fs"];
        MTLRenderPipelineColorAttachmentDescriptor* color = desc.colorAttachments[0];
        color.pixelFormat = MTLPixelFormatBGRA8Unorm;
        color.blendingEnabled = YES;
        color.rgbBlendOperation = MTLBlendOperationAdd;
        color.alphaBlendOperation = MTLBlendOperationAdd;
        color.sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
        color.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        color.sourceAlphaBlendFactor = MTLBlendFactorZero;
        color.destinationAlphaBlendFactor = MTLBlendFactorOne;
        NSError* fallback_error = nil;
        if (desc.fragmentFunction != nil) {
            made_fallback_pipeline = [device newRenderPipelineStateWithDescriptor:desc
                                                                            error:&fallback_error];
        }
        if (made_fallback_pipeline == nil) {
            LOG_WARNING(Render, "Frame generation: no fallback pipeline ({})",
                        fallback_error ? fallback_error.localizedDescription.UTF8String
                                       : "no shader");
        }
        desc.fragmentFunction = [library newFunctionWithName:@"motion_view_fs"];
        if (desc.fragmentFunction != nil) {
            motion_view_pipeline = [device newRenderPipelineStateWithDescriptor:desc error:nil];
        }
        desc.fragmentFunction = [library newFunctionWithName:@"made_repair_fs"];
        if (desc.fragmentFunction != nil) {
            made_repair_pipeline = [device newRenderPipelineStateWithDescriptor:desc error:nil];
        }
        if (made_repair_pipeline == nil) {
            LOG_WARNING(Render, "Midpoint repair unavailable, using real-frame correction");
        }
        desc.fragmentFunction = [library newFunctionWithName:@"made_overlay_fs"];
        NSError* overlay_error = nil;
        if (desc.fragmentFunction != nil) {
            made_overlay_pipeline = [device newRenderPipelineStateWithDescriptor:desc
                                                                           error:&overlay_error];
        }
        MTLRenderPipelineDescriptor* alpha_desc = [MTLRenderPipelineDescriptor new];
        alpha_desc.vertexFunction = [library newFunctionWithName:@"present_vs"];
        alpha_desc.fragmentFunction = [library newFunctionWithName:@"made_overlay_alpha_fs"];
        alpha_desc.colorAttachments[0].pixelFormat = MTLPixelFormatR8Unorm;
        if (made_overlay_pipeline != nil && alpha_desc.fragmentFunction != nil) {
            made_overlay_alpha_pipeline =
                [device newRenderPipelineStateWithDescriptor:alpha_desc error:&overlay_error];
        }
        if (made_overlay_alpha_pipeline == nil) {
            made_overlay_pipeline = nil; // The one cannot work without the other
        }
        if (made_overlay_alpha_pipeline != nil && made_repair_pipeline != nil) {
            alpha_desc.colorAttachments[0].pixelFormat = MTLPixelFormatRG8Unorm;
            made_repair_alpha_pipeline =
                [device newRenderPipelineStateWithDescriptor:alpha_desc error:nil];
            alpha_desc.colorAttachments[0].pixelFormat = MTLPixelFormatR8Unorm;
            if (made_repair_alpha_pipeline == nil) {
                LOG_WARNING(Render, "Separate HUD mask unavailable, using combined coverage");
            }
        }
        alpha_desc.fragmentFunction = [library newFunctionWithName:@"made_cut_fs"];
        if (alpha_desc.fragmentFunction != nil) {
            made_cut_pipeline = [device newRenderPipelineStateWithDescriptor:alpha_desc error:nil];
        }
        alpha_desc.fragmentFunction = [library newFunctionWithName:@"made_spread_fs"];
        if (alpha_desc.fragmentFunction != nil) {
            made_spread_pipeline =
                [device newRenderPipelineStateWithDescriptor:alpha_desc error:nil];
        }
        alpha_desc.fragmentFunction = [library newFunctionWithName:@"made_check_fs"];
        alpha_desc.colorAttachments[0].pixelFormat = MTLPixelFormatRG8Unorm;
        if (alpha_desc.fragmentFunction != nil) {
            made_check_pipeline =
                [device newRenderPipelineStateWithDescriptor:alpha_desc error:nil];
            alpha_desc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
            made_check_motion_pipeline =
                [device newRenderPipelineStateWithDescriptor:alpha_desc error:nil];
        }
        if (made_check_pipeline == nil || made_spread_pipeline == nil) {
            LOG_WARNING(Render, "Frame generation: no check of MetalFX's made frames (no shader)");
        }
        if (made_overlay_pipeline == nil) {
            LOG_WARNING(Render, "Frame generation: no 2D mask pipeline ({}), text boxes skip "
                                "the made frame instead",
                        overlay_error ? overlay_error.localizedDescription.UTF8String
                                      : "no shader");
        }
        MTLRenderPipelineDescriptor* motion_desc = [MTLRenderPipelineDescriptor new];
        motion_desc.vertexFunction = [library newFunctionWithName:@"present_vs"];
        motion_desc.fragmentFunction = [library newFunctionWithName:@"hud_mask_fs"];
        motion_desc.colorAttachments[0].pixelFormat = MTLPixelFormatRG8Unorm;
        if (motion_desc.fragmentFunction != nil) {
            hud_mask_pipeline = [device newRenderPipelineStateWithDescriptor:motion_desc error:nil];
        }
        motion_desc.fragmentFunction = [library newFunctionWithName:@"game_motion_layout_fs"];
        motion_desc.colorAttachments[0].pixelFormat = MTLPixelFormatRG16Float;
        motion_desc.colorAttachments[1].pixelFormat = MTLPixelFormatRG8Unorm;
        if (motion_desc.fragmentFunction != nil) {
            game_motion_pipeline = [device newRenderPipelineStateWithDescriptor:motion_desc
                                                                          error:nil];
        }
        motion_desc.fragmentFunction = [library newFunctionWithName:@"midpoint_motion_fs"];
        if (motion_desc.fragmentFunction != nil) {
            midpoint_motion_pipeline =
                [device newRenderPipelineStateWithDescriptor:motion_desc error:nil];
        }
        if (midpoint_motion_pipeline == nil) {
            LOG_WARNING(Render, "MetalFX: could not enable midpoint motion confidence checks");
        }
    }
    {
        MTLRenderPipelineDescriptor* desc = [MTLRenderPipelineDescriptor new];
        desc.vertexFunction = [library newFunctionWithName:@"present_vs"];
        desc.fragmentFunction = [library newFunctionWithName:@"depth_layout_fs"];
        desc.colorAttachments[0].pixelFormat = MTLPixelFormatR32Float;
        NSError* depth_error = nil;
        if (desc.fragmentFunction != nil) {
            depth_layout_pipeline = [device newRenderPipelineStateWithDescriptor:desc
                                                                           error:&depth_error];
            desc.colorAttachments[0].pixelFormat = MTLPixelFormatR16Float;
            depth_layout_half_pipeline = [device newRenderPipelineStateWithDescriptor:desc
                                                                                error:nil];
        }
        if (depth_layout_pipeline == nil) {
            LOG_WARNING(Render, "Frame generation depth: no pipeline ({}), MetalFX gets none",
                        depth_error ? depth_error.localizedDescription.UTF8String : "no shader");
        }
    }

    // A shader the user wrote: their post_effect function inside a fragment function of ours.
    std::string custom_path;
    {
        std::scoped_lock lock{g_custom_post_mutex};
        custom_path = g_custom_post_path;
    }
    if (!custom_path.empty()) {
        std::string user_source;
        if (FileUtil::ReadFileToString(true, custom_path, user_source) > 0) {
            std::string source{Shaders::PRESENT};
            source += "\n// ---- user shader ----\n";
            source += user_source;
            source += "\n// ---- end of user shader ----\n";
            source += Shaders::PRESENT_POST_WRAPPER;
            NSError* custom_error = nil;
            id<MTLLibrary> custom_library =
                [device newLibraryWithSource:ToNSString(source)
                                     options:[MTLCompileOptions new]
                                       error:&custom_error];
            if (custom_library == nil) {
                LOG_ERROR(Render, "The post-processing shader {} does not compile: {}", custom_path,
                          custom_error ? [custom_error.localizedDescription UTF8String]
                                       : "unknown error");
            } else {
                MTLRenderPipelineDescriptor* desc = [MTLRenderPipelineDescriptor new];
                desc.vertexFunction = [custom_library newFunctionWithName:@"present_vs"];
                desc.fragmentFunction = [custom_library newFunctionWithName:@"present_post_fs"];
                MTLRenderPipelineColorAttachmentDescriptor* color = desc.colorAttachments[0];
                color.pixelFormat = MTLPixelFormatBGRA8Unorm;
                color.blendingEnabled = YES;
                color.rgbBlendOperation = MTLBlendOperationAdd;
                color.alphaBlendOperation = MTLBlendOperationAdd;
                color.sourceRGBBlendFactor = MTLBlendFactorBlendAlpha;
                color.destinationRGBBlendFactor = MTLBlendFactorOneMinusBlendAlpha;
                color.sourceAlphaBlendFactor = MTLBlendFactorOne;
                color.destinationAlphaBlendFactor = MTLBlendFactorZero;
                NSError* pipeline_error = nil;
                custom_post_pipeline =
                    [device newRenderPipelineStateWithDescriptor:desc error:&pipeline_error];
                if (custom_post_pipeline == nil) {
                    LOG_ERROR(Render, "The post-processing shader {} cannot be used: {}",
                              custom_path,
                              pipeline_error ? [pipeline_error.localizedDescription UTF8String]
                                             : "unknown error");
                } else {
                    LOG_INFO(Render, "Post-processing shader: {}", custom_path);
                }
            }
        } else {
            LOG_ERROR(Render, "The post-processing shader {} cannot be read", custom_path);
        }
    }
    present_anaglyph_pipeline = make_pipeline(MTLPixelFormatBGRA8Unorm, @"present_anaglyph_fs");
    present_interlaced_pipeline = make_pipeline(MTLPixelFormatBGRA8Unorm, @"present_interlaced_fs");

    MTLSamplerDescriptor* sampler_desc = [MTLSamplerDescriptor new];
    // Metal 4 binds samplers by GPU resource ID, which needs this (no cost otherwise).
    sampler_desc.supportArgumentBuffers = YES;
    sampler_desc.sAddressMode = MTLSamplerAddressModeClampToEdge;
    sampler_desc.tAddressMode = MTLSamplerAddressModeClampToEdge;
    sampler_desc.minFilter = MTLSamplerMinMagFilterLinear;
    sampler_desc.magFilter = MTLSamplerMinMagFilterLinear;
    present_samplers[0] = [device newSamplerStateWithDescriptor:sampler_desc];
    sampler_desc.minFilter = MTLSamplerMinMagFilterNearest;
    sampler_desc.magFilter = MTLSamplerMinMagFilterNearest;
    present_samplers[1] = [device newSamplerStateWithDescriptor:sampler_desc];
}

CAMetalLayer* RendererMetal::ConfigureLayer(void* surface) {
    if (!surface) {
        return nil;
    }
    CAMetalLayer* result = (__bridge CAMetalLayer*)surface;
    result.device = instance.GetDevice();
    result.pixelFormat = MTLPixelFormatBGRA8Unorm;
    result.framebufferOnly = YES;
    result.maximumDrawableCount = 3;
    return result;
}

void RendererMetal::AcquireLayer() {
    layer_dirty = false;
    layer = ConfigureLayer(render_window.GetWindowInfo().render_surface);
    if (layer == nil) {
        LOG_WARNING(Render, "No render surface provided, the Metal renderer runs headless");
    }
}

void RendererMetal::PrepareRendertarget() {
    // Every draw of the frame was seen: did its 2D overlay (text boxes, menus) change?
    fg_overlay_changed = rasterizer.EndOverlayFrame();
    fg_frame_still = rasterizer.FrameStill();
    const auto& framebuffer_config = pica.regs.framebuffer_config;
    const auto& regs_lcd = pica.regs_lcd;
    // Which copies are which screen's pictures (by the framebuffers they go to): the top screen's
    // left eye (shown) and right eye, both of each double buffer, and the bottom screen's.
    rasterizer.SetScreenAddresses(
        {framebuffer_config[0].address_left1, framebuffer_config[0].address_left2},
        {framebuffer_config[0].address_right1, framebuffer_config[0].address_right2},
        {framebuffer_config[1].address_left1, framebuffer_config[1].address_left2});
    for (u32 i = 0; i < 3; i++) {
        const u32 fb_id = i == 2 ? 1 : 0;
        const auto& framebuffer = framebuffer_config[fb_id];

        const auto color_fill = fb_id == 0 ? regs_lcd.color_fill_top : regs_lcd.color_fill_bottom;
        if (color_fill.is_enabled) {
            const auto color = color_fill.AsVector();
            fill_colors[i] = {color.r() / 255.0f, color.g() / 255.0f, color.b() / 255.0f, 1.0f};
            use_fill[i] = true;
            continue;
        }
        use_fill[i] = false;
        LoadFBToScreenInfo(framebuffer, screen_infos[i], i == 1);
    }
    ApplyTemporalAA();
}

void RendererMetal::LoadFBToScreenInfo(const Pica::FramebufferConfig& framebuffer,
                                       ScreenInfo& screen_info, bool right_eye) {
    if (framebuffer.address_right1 == 0 || framebuffer.address_right2 == 0) {
        right_eye = false;
    }

    const PAddr framebuffer_addr =
        framebuffer.active_fb == 0
            ? (right_eye ? framebuffer.address_right1 : framebuffer.address_left1)
            : (right_eye ? framebuffer.address_right2 : framebuffer.address_left2);

    const u32 bpp = Pica::BytesPerPixel(framebuffer.color_format);
    const std::size_t pixel_stride = framebuffer.stride / bpp;
    if (pixel_stride * bpp != framebuffer.stride || pixel_stride % 4 != 0) {
        LOG_ERROR(Render, "Unsupported framebuffer stride {}", framebuffer.stride);
        return;
    }

    if (!rasterizer.AccelerateDisplay(framebuffer, framebuffer_addr, static_cast<u32>(pixel_stride),
                                      screen_info)) {
        // Keep presenting the previous texture of this screen.
        LOG_DEBUG(Render, "Unable to display framebuffer at {:#010x}", framebuffer_addr);
    }
}

void RendererMetal::SetOpacity(id<MTLRenderCommandEncoder> encoder, float alpha) {
    [encoder setBlendColorRed:0.0f green:0.0f blue:0.0f alpha:alpha];
}

void RendererMetal::DrawQuad(id<MTLRenderCommandEncoder> encoder,
                             const std::array<ScreenRectVertex, 4>& vertices,
                             id<MTLTexture> texture, const PresentUniforms& uniforms) {
    [encoder setVertexBytes:vertices.data()
                     length:sizeof(ScreenRectVertex) * vertices.size()
                    atIndex:0];
    [encoder setVertexBytes:&uniforms length:sizeof(uniforms) atIndex:1];
    [encoder setFragmentBytes:&uniforms length:sizeof(uniforms) atIndex:1];
    if (texture != nil) {
        [encoder setFragmentTexture:texture atIndex:0];
    }
    [encoder drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
}

void RendererMetal::DrawSingleScreen(id<MTLRenderCommandEncoder> encoder, u32 screen_id, float x,
                                     float y, float w, float h,
                                     Layout::DisplayOrientation orientation) {
    const ScreenInfo& screen_info = screen_infos[screen_id];
    if (!use_fill[screen_id] && screen_info.texture == nil) {
        return;
    }

#if AZAHAR_HAS_METALFX
    if (upscale_pass == UpscalePass::Collect) {
        // Only records what would be drawn, the scaler runs before the actual draw.
        UpscaleJob job = MakeUpscaleJob(screen_id, w, h, orientation);
        if (screen_id == 0) {
            // MetalFX Temporal makes the top screen at this size (in the picture's orientation,
            // the 3DS screens are stored turned) from the next picture on; one it made already
            // is not scaled again.
            const bool turned = orientation == Layout::DisplayOrientation::Landscape ||
                                orientation == Layout::DisplayOrientation::LandscapeFlipped;
            taa_shown = turned ? std::array<f32, 2>{h, w} : std::array<f32, 2>{w, h};
            if (taa_upscaled && screen_info.texture == taa_output) {
                job.eligible = false;
            }
        }
        upscale_jobs.push_back(job);
        return;
    }
    if (upscale_pass == UpscalePass::Draw) {
        if (upscale_cursor < upscale_jobs.size()) {
            const UpscaleJob& job = upscale_jobs[upscale_cursor++];
            if (job.ready) {
                DrawUpscaled(encoder, job, x, y, w, h);
                DrawMotionView(encoder, screen_info, x, y, w, h, orientation);
                return;
            }
        }
    }
#endif

    std::array<ScreenRectVertex, 4> vertices;
    if (!MakeScreenVertices(vertices, screen_info.texcoords, x, y, w, h, orientation)) {
        LOG_ERROR(Render, "Unknown DisplayOrientation: {}", orientation);
        return;
    }
    const PresentUniforms uniforms = {
        .o_resolution = o_resolution,
        .fill_color = fill_colors[screen_id],
        .use_fill = use_fill[screen_id] ? 1 : 0,
        .effect = g_post_effect.load(std::memory_order_relaxed),
        .anaglyph_mode = 0,
        .sharp_pixels = g_sharp_pixels.load(std::memory_order_relaxed),
        .sharpness = g_sharpness.load(std::memory_order_relaxed),
        .sharpen_method = g_sharpen_method.load(std::memory_order_relaxed),
        .scale_filter = g_scale_filter.load(std::memory_order_relaxed),
        .grid_strength = g_grid_strength.load(std::memory_order_relaxed),
        .saturation = g_saturation.load(std::memory_order_relaxed),
        .contrast = g_contrast.load(std::memory_order_relaxed),
        .brightness = g_brightness.load(std::memory_order_relaxed),
        .pad0 = 0,
        .pad1 = 0,
    };
    DrawQuad(encoder, vertices, screen_info.texture, uniforms);
    DrawMotionView(encoder, screen_info, x, y, w, h, orientation);
}

void RendererMetal::DrawMotionView(id<MTLRenderCommandEncoder> encoder,
                                   const ScreenInfo& screen_info, float x, float y, float w,
                                   float h, Layout::DisplayOrientation orientation) {
    if (!GetQualityOptions().motion_view || screen_info.motion == nil ||
        motion_view_pipeline == nil) {
        return;
    }
    std::array<ScreenRectVertex, 4> vertices;
    if (!MakeScreenVertices(vertices, screen_info.depth_texcoords, x, y, w, h, orientation)) {
        return;
    }
    const PresentUniforms uniforms = {
        .o_resolution = o_resolution,
    };
    [encoder setRenderPipelineState:motion_view_pipeline];
    [encoder setVertexBytes:vertices.data()
                     length:sizeof(ScreenRectVertex) * vertices.size()
                    atIndex:0];
    [encoder setVertexBytes:&uniforms length:sizeof(uniforms) atIndex:1];
    [encoder setFragmentBytes:&uniforms length:sizeof(uniforms) atIndex:1];
    [encoder setFragmentTexture:screen_info.motion atIndex:0];
    [encoder drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
    // The other screens use the screen pipeline again (DrawQuad does not set one).
    [encoder setRenderPipelineState:custom_post_pipeline != nil ? custom_post_pipeline
                                                                : present_pipeline];
}

void RendererMetal::DrawSingleScreenStereo(id<MTLRenderCommandEncoder> encoder, u32 screen_id_l,
                                           u32 screen_id_r, float x, float y, float w, float h,
                                           Layout::DisplayOrientation orientation) {
    const ScreenInfo& left = screen_infos[screen_id_l];
    const ScreenInfo& right = screen_infos[screen_id_r];
    if (left.texture == nil || right.texture == nil) {
        return;
    }

    id<MTLTexture> left_texture = left.texture;
    id<MTLTexture> right_texture = right.texture;
    bool upscaled = false;
#if AZAHAR_HAS_METALFX
    // Each eye goes through the scaler on its own, the screens that show the same picture in both
    // eyes (the bottom screen) only once.
    if (upscale_pass == UpscalePass::Collect) {
        upscale_jobs.push_back(MakeUpscaleJob(screen_id_l, w, h, orientation));
        if (screen_id_r != screen_id_l) {
            upscale_jobs.push_back(MakeUpscaleJob(screen_id_r, w, h, orientation));
        }
        return;
    }
    if (upscale_pass == UpscalePass::Draw) {
        const std::size_t first = upscale_cursor;
        upscale_cursor += screen_id_r != screen_id_l ? 2 : 1;
        if (upscale_cursor <= upscale_jobs.size()) {
            const std::size_t second = screen_id_r != screen_id_l ? first + 1 : first;
            if (upscale_jobs[first].ready && upscale_jobs[second].ready) {
                left_texture = upscale_slots[first].output;
                right_texture = upscale_slots[second].output;
                upscaled = true;
            }
        }
    }
#endif

    std::array<ScreenRectVertex, 4> vertices;
    if (upscaled) {
        // The scaled screens already have the orientation they are shown in.
        vertices = {{
            ScreenRectVertex(x, y, 0.0f, 0.0f),
            ScreenRectVertex(x + w, y, 1.0f, 0.0f),
            ScreenRectVertex(x, y + h, 0.0f, 1.0f),
            ScreenRectVertex(x + w, y + h, 1.0f, 1.0f),
        }};
    } else if (!MakeScreenVertices(vertices, left.texcoords, x, y, w, h, orientation)) {
        LOG_ERROR(Render, "Unknown DisplayOrientation: {}", orientation);
        return;
    }
    // The interlacing alternates over the extent along the texture's x axis, which is the height
    // of the rectangle when it is shown rotated.
    const bool rotated = orientation == Layout::DisplayOrientation::Portrait ||
                         orientation == Layout::DisplayOrientation::PortraitFlipped;

    const auto mode = Settings::values.render_3d.GetValue();
    PresentUniforms uniforms = {
        .o_resolution = o_resolution,
        .fill_color = {},
        .use_fill = 0,
        .reverse_interlaced = mode == Settings::StereoRenderOption::ReverseInterlaced ? 1 : 0,
        // Scaled screens have their rows along the y axis of the texture, native ones along x.
        .interlace_rows = (rotated && !upscaled) ? w : h,
        .interlace_use_y = upscaled ? 1 : 0,
        .effect = 0,
        .anaglyph_mode = g_anaglyph_mode.load(std::memory_order_relaxed),
    };
    [encoder setRenderPipelineState:mode == Settings::StereoRenderOption::Anaglyph
                                        ? present_anaglyph_pipeline
                                        : present_interlaced_pipeline];
    [encoder setFragmentTexture:left_texture atIndex:0];
    [encoder setFragmentTexture:right_texture atIndex:1];
    [encoder setVertexBytes:vertices.data()
                     length:sizeof(ScreenRectVertex) * vertices.size()
                    atIndex:0];
    [encoder setVertexBytes:&uniforms length:sizeof(uniforms) atIndex:1];
    [encoder setFragmentBytes:&uniforms length:sizeof(uniforms) atIndex:1];
    [encoder drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
    // The other screens use the plain pipeline again.
    [encoder setRenderPipelineState:custom_post_pipeline != nil ? custom_post_pipeline
                                                                : present_pipeline];
}

#if AZAHAR_HAS_METALFX

RendererMetal::UpscaleJob RendererMetal::MakeUpscaleJob(
    u32 screen_id, float w, float h, Layout::DisplayOrientation orientation) const {
    const ScreenInfo& screen_info = screen_infos[screen_id];
    UpscaleJob job;
    job.screen_id = screen_id;
    job.orientation = orientation;
    job.texcoords = screen_info.texcoords;
    id<MTLTexture> texture = screen_info.texture;
    if (!use_fill[screen_id] && texture != nil && w >= 1.0f && h >= 1.0f) {
        const bool swap = orientation == Layout::DisplayOrientation::Landscape ||
                          orientation == Layout::DisplayOrientation::LandscapeFlipped;
        const auto& tc = job.texcoords;
        const float source_width = std::abs(tc.bottom - tc.top) * static_cast<float>(texture.width);
        const float source_height =
            std::abs(tc.right - tc.left) * static_cast<float>(texture.height);
        // Size of the screen at the resolution the game renders it in, in the orientation it is
        // shown in.
        job.in_width = static_cast<u32>(std::lround(swap ? source_height : source_width));
        job.in_height = static_cast<u32>(std::lround(swap ? source_width : source_height));
        job.out_width = UpscaledSize(job.in_width, static_cast<u32>(std::lround(w)));
        job.out_height = UpscaledSize(job.in_height, static_cast<u32>(std::lround(h)));
        // Only worth it when the screen is shown clearly larger than it is drawn (1.5x): the
        // scaler costs several milliseconds of GPU time, and for a small enlargement plain
        // bilinear filtering looks about the same. At 4x on an iPhone 16 Pro Max the top screen
        // (1600x960 shown at 2200x1320, 1.4x) took 3.4 ms of GPU time a frame in MetalFX, a
        // quarter of the frame's GPU work, and with the phone hot that cost the game full speed.
        job.eligible = job.in_width >= 16 && job.in_height >= 16 &&
                       job.out_width * 2 >= job.in_width * 3 &&
                       job.out_height * 2 >= job.in_height * 3;
    }
    return job;
}

bool RendererMetal::UpscalingActive() {
    // MetalFX Temporal upscales the top screen in temporal anti-aliasing; the spatial scaler does
    // the other screens (and the top one when there is no game motion for it).
    const int mode = g_upscaler_mode.load(std::memory_order_relaxed);
    if (mode != static_cast<int>(UpscalerMode::Spatial) &&
        mode != static_cast<int>(UpscalerMode::Temporal)) {
        return false;
    }
    if (metalfx_support < 0) {
        metalfx_support = MetalFXSupported(instance.GetDevice()) ? 1 : 0;
        LOG_INFO(Render, "MetalFX spatial upscaling is {}",
                 metalfx_support ? "available" : "not available on this device");
    }
    return metalfx_support == 1;
}

bool RendererMetal::EnsureUpscaleSlot(UpscaleSlot& slot, const UpscaleJob& job, bool metal4) {
    if (slot.in_width == job.in_width && slot.in_height == job.in_height &&
        slot.out_width == job.out_width && slot.out_height == job.out_height) {
        return !slot.failed;
    }
    slot = UpscaleSlot{};
    slot.in_width = job.in_width;
    slot.in_height = job.in_height;
    slot.out_width = job.out_width;
    slot.out_height = job.out_height;
    slot.failed = true;

    if (@available(iOS 16.0, macOS 13.0, *)) {
        id<MTLDevice> device = instance.GetDevice();
        MTLFXSpatialScalerDescriptor* desc = [MTLFXSpatialScalerDescriptor new];
        desc.inputWidth = job.in_width;
        desc.inputHeight = job.in_height;
        desc.outputWidth = job.out_width;
        desc.outputHeight = job.out_height;
        desc.colorTextureFormat = MTLPixelFormatBGRA8Unorm;
        desc.outputTextureFormat = MTLPixelFormatBGRA8Unorm;
        desc.colorProcessingMode = MTLFXSpatialScalerColorProcessingModePerceptual;
        id<MTLFXSpatialScaler> scaler = [desc newSpatialScalerWithDevice:device];
        if (scaler == nil) {
            LOG_WARNING(Render, "MetalFX refused to scale {}x{} to {}x{}, drawing it unscaled",
                        job.in_width, job.in_height, job.out_width, job.out_height);
            return false;
        }
        id scaler4 = nil;
        SEL make4 = NSSelectorFromString(@"newSpatialScalerWithDevice:compiler:");
        // Only where the system says the device has MetalFX's Metal 4 effects (made on a device
        // without them, MetalFX crashes).
        SEL supports = NSSelectorFromString(@"supportsMetal4FX:");
        const bool supports4 = [MTLFXSpatialScalerDescriptor respondsToSelector:supports] &&
                               ((BOOL(*)(id, SEL, id))objc_msgSend)(
                                   [MTLFXSpatialScalerDescriptor class], supports, device);
        id compiler = metal4 && supports4 ? scheduler.Metal4Compiler() : nil;
        if (compiler != nil && [desc respondsToSelector:make4]) {
            scaler4 = ((NewWithDeviceAndCompiler)objc_msgSend)(desc, make4, device, compiler);
        }
        if (metal4 && scaler4 == nil) {
            LOG_WARNING(Render, "MetalFX refused to scale {}x{} to {}x{} on Metal 4, drawing it "
                                "unscaled",
                        job.in_width, job.in_height, job.out_width, job.out_height);
            return false;
        }

        MTLTextureDescriptor* in_desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                               width:job.in_width
                                                              height:job.in_height
                                                           mipmapped:NO];
        in_desc.usage = MTLTextureUsageRenderTarget | scaler.colorTextureUsage;
        in_desc.storageMode = MTLStorageModePrivate;
        MTLTextureDescriptor* out_desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                               width:job.out_width
                                                              height:job.out_height
                                                           mipmapped:NO];
        out_desc.usage = MTLTextureUsageShaderRead | scaler.outputTextureUsage;
        out_desc.storageMode = MTLStorageModePrivate;
        id<MTLTexture> input = [device newTextureWithDescriptor:in_desc];
        id<MTLTexture> output = [device newTextureWithDescriptor:out_desc];
        if (input == nil || output == nil) {
            LOG_WARNING(Render, "Unable to allocate the MetalFX textures");
            return false;
        }
        SetLabel(input, "MetalFX input");
        SetLabel(output, "MetalFX output");
        slot.scaler = scaler;
        slot.scaler4 = scaler4;
        slot.input = input;
        slot.output = output;
        slot.failed = false;
        LOG_INFO(Render, "MetalFX spatial scaler: {}x{} -> {}x{}", job.in_width, job.in_height,
                 job.out_width, job.out_height);
        return true;
    }
    return false;
}

void RendererMetal::PrepareUpscaling(const Layout::FramebufferLayout& layout) {
    upscale_jobs.clear();
    upscale_cursor = 0;
    upscale_pass = UpscalePass::Off;
    upscale_count++;
    if (!UpscalingActive()) {
        return;
    }

    // Find out which screens are drawn and how big, without drawing anything.
    upscale_pass = UpscalePass::Collect;
    DrawScreens(nil, layout);

    if (upscale_slots.size() < upscale_jobs.size()) {
        upscale_slots.resize(upscale_jobs.size());
    }
    bool any = false;
    for (std::size_t i = 0; i < upscale_jobs.size(); i++) {
        UpscaleJob& job = upscale_jobs[i];
        if (!job.eligible || !EnsureUpscaleSlot(upscale_slots[i], job, scheduler.UsesMetal4())) {
            continue;
        }
        UpscaleSlot& slot = upscale_slots[i];

        // The game did not present a new frame since the output was made (a 30 fps game shown at
        // 60 Hz), so scaling the same picture again would only burn GPU time. Only when the frame
        // before used it too: while temporal anti-aliasing shows the screen the output stays as it
        // was, a picture from long ago.
        const bool in_use = slot.has_output && slot.used_in + 1 == upscale_count;
        slot.used_in = upscale_count;
        if (in_use && !Core::PerfStats::game_frames_updated) {
            job.ready = true;
            any = true;
            continue;
        }

        // Draw the screen at the resolution it is rendered in, in the orientation it is shown in.
        // This also crops the part of the texture that is displayed and converts its format.
        MTLRenderPassDescriptor* desc = [MTLRenderPassDescriptor renderPassDescriptor];
        desc.colorAttachments[0].texture = slot.input;
        desc.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        desc.colorAttachments[0].storeAction = MTLStoreActionStore;
        scheduler.SetPassLabel("metalfx input");
        id<MTLRenderCommandEncoder> encoder = scheduler.BeginRendering(desc);
        const float width = static_cast<float>(job.in_width);
        const float height = static_cast<float>(job.in_height);
        std::array<ScreenRectVertex, 4> vertices;
        if (!MakeScreenVertices(vertices, job.texcoords, 0.0f, 0.0f, width, height,
                                job.orientation)) {
            scheduler.EndEncoding();
            continue;
        }
        [encoder setRenderPipelineState:present_pipeline];
        [encoder setFragmentSamplerState:present_samplers[1] atIndex:0];
        [encoder setViewport:MTLViewport{0.0, 0.0, width, height, 0.0, 1.0}];
        SetOpacity(encoder, 1.0f);
        const PresentUniforms uniforms = {
            .o_resolution = {width, height, 1.0f / width, 1.0f / height},
            .fill_color = {},
            .use_fill = 0,
        };
        DrawQuad(encoder, vertices, screen_infos[job.screen_id].texture, uniforms);
        scheduler.EndEncoding();

        slot.output = NextOutput(slot.outputs, slot.output);
        if (slot.scaler4 != nil) {
            // Metal 4: the same settings on the Metal 4 scaler, encoded into the lane's command
            // buffer (its textures resident, the input pass done before it).
            [slot.scaler4 setValue:slot.input forKey:@"colorTexture"];
            [slot.scaler4 setValue:slot.output forKey:@"outputTexture"];
            [slot.scaler4 setValue:@(job.in_width) forKey:@"inputContentWidth"];
            [slot.scaler4 setValue:@(job.in_height) forKey:@"inputContentHeight"];
            id buffer = scheduler.Metal4CommandBufferForEffect(slot.scaler4);
            ((void (*)(id, SEL, id))objc_msgSend)(
                slot.scaler4, NSSelectorFromString(@"encodeToCommandBuffer:"), buffer);
            slot.has_output = true;
            job.ready = true;
            any = true;
        } else if (@available(iOS 16.0, macOS 13.0, *)) {
            slot.scaler.colorTexture = slot.input;
            slot.scaler.outputTexture = slot.output;
            slot.scaler.inputContentWidth = job.in_width;
            slot.scaler.inputContentHeight = job.in_height;
            [slot.scaler encodeToCommandBuffer:scheduler.CommandBuffer()];
            slot.has_output = true;
            job.ready = true;
            any = true;
        }
    }
    upscale_pass = any ? UpscalePass::Draw : UpscalePass::Off;
    upscale_cursor = 0;
}

void RendererMetal::DrawUpscaled(id<MTLRenderCommandEncoder> encoder, const UpscaleJob& job,
                                 float x, float y, float w, float h) {
    // The scaler output already has the right orientation and covers the whole rectangle.
    const std::array<ScreenRectVertex, 4> vertices{{
        ScreenRectVertex(x, y, 0.0f, 0.0f),
        ScreenRectVertex(x + w, y, 1.0f, 0.0f),
        ScreenRectVertex(x, y + h, 0.0f, 1.0f),
        ScreenRectVertex(x + w, y + h, 1.0f, 1.0f),
    }};
    // Find the slot of this job: jobs and slots share their index.
    const std::size_t index = static_cast<std::size_t>(&job - upscale_jobs.data());
    const PresentUniforms uniforms = {
        .o_resolution = o_resolution,
        .fill_color = {},
        .use_fill = 0,
        .effect = g_post_effect.load(std::memory_order_relaxed),
        .anaglyph_mode = 0,
        .sharp_pixels = g_sharp_pixels.load(std::memory_order_relaxed),
        .sharpness = g_sharpness.load(std::memory_order_relaxed),
        .sharpen_method = g_sharpen_method.load(std::memory_order_relaxed),
        .scale_filter = g_scale_filter.load(std::memory_order_relaxed),
        .grid_strength = g_grid_strength.load(std::memory_order_relaxed),
        .saturation = g_saturation.load(std::memory_order_relaxed),
        .contrast = g_contrast.load(std::memory_order_relaxed),
        .brightness = g_brightness.load(std::memory_order_relaxed),
        .pad0 = 0,
        .pad1 = 0,
    };
    DrawQuad(encoder, vertices, upscale_slots[index].output, uniforms);
}

#endif // AZAHAR_HAS_METALFX

void RendererMetal::DrawTopScreen(id<MTLRenderCommandEncoder> encoder,
                                  const Layout::FramebufferLayout& layout,
                                  const Common::Rectangle<u32>& top_screen) {
    if (!layout.top_screen_enabled) {
        return;
    }
    const int leftside = Settings::values.swap_eyes_3d.GetValue() ? 1 : 0;
    const int rightside = Settings::values.swap_eyes_3d.GetValue() ? 0 : 1;
    const float left = static_cast<float>(top_screen.left);
    const float top = static_cast<float>(top_screen.top);
    const float width = static_cast<float>(top_screen.GetWidth());
    const float height = static_cast<float>(top_screen.GetHeight());

    const auto orientation = layout.is_rotated ? Layout::DisplayOrientation::Landscape
                                               : Layout::DisplayOrientation::Portrait;
    switch (layout.render_3d_mode) {
    case Settings::StereoRenderOption::SideBySide:
        DrawSingleScreen(encoder, leftside, left / 2, top, width / 2, height, orientation);
        DrawSingleScreen(encoder, rightside, (left / 2) + (layout.width / 2), top, width / 2,
                         height, orientation);
        break;
    case Settings::StereoRenderOption::SideBySideFull:
        DrawSingleScreen(encoder, leftside, left, top, width, height, orientation);
        DrawSingleScreen(encoder, rightside, left + layout.width / 2, top, width, height,
                         orientation);
        break;
    case Settings::StereoRenderOption::CardboardVR:
        DrawSingleScreen(encoder, leftside, left, top, width, height, orientation);
        DrawSingleScreen(
            encoder, rightside,
            static_cast<float>(layout.cardboard.top_screen_right_eye + (layout.width / 2)), top,
            width, height, orientation);
        break;
    case Settings::StereoRenderOption::Anaglyph:
    case Settings::StereoRenderOption::Interlaced:
    case Settings::StereoRenderOption::ReverseInterlaced:
        DrawSingleScreenStereo(encoder, leftside, rightside, left, top, width, height,
                               orientation);
        break;
    case Settings::StereoRenderOption::Off:
    default: {
        const int eye = layout.render_3d_mode == Settings::StereoRenderOption::Off
                            ? static_cast<int>(Settings::values.mono_render_option.GetValue())
                            : leftside;
        DrawSingleScreen(encoder, eye, left, top, width, height, orientation);
        break;
    }
    }
}

void RendererMetal::DrawBottomScreen(id<MTLRenderCommandEncoder> encoder,
                                     const Layout::FramebufferLayout& layout,
                                     const Common::Rectangle<u32>& bottom_screen) {
    if (!layout.bottom_screen_enabled) {
        return;
    }
    const float left = static_cast<float>(bottom_screen.left);
    const float top = static_cast<float>(bottom_screen.top);
    const float width = static_cast<float>(bottom_screen.GetWidth());
    const float height = static_cast<float>(bottom_screen.GetHeight());

    const auto orientation = layout.is_rotated ? Layout::DisplayOrientation::Landscape
                                               : Layout::DisplayOrientation::Portrait;
    switch (layout.render_3d_mode) {
    case Settings::StereoRenderOption::SideBySide:
        DrawSingleScreen(encoder, 2, left / 2, top, width / 2, height, orientation);
        DrawSingleScreen(encoder, 2, (left / 2) + (layout.width / 2), top, width / 2, height,
                         orientation);
        break;
    case Settings::StereoRenderOption::SideBySideFull:
        DrawSingleScreen(encoder, 2, left, top, width, height, orientation);
        DrawSingleScreen(encoder, 2, left + layout.width / 2, top, width, height, orientation);
        break;
    case Settings::StereoRenderOption::CardboardVR:
        DrawSingleScreen(encoder, 2, left, top, width, height, orientation);
        DrawSingleScreen(
            encoder, 2,
            static_cast<float>(layout.cardboard.bottom_screen_right_eye + (layout.width / 2)), top,
            width, height, orientation);
        break;
    case Settings::StereoRenderOption::Anaglyph:
    case Settings::StereoRenderOption::Interlaced:
    case Settings::StereoRenderOption::ReverseInterlaced:
        DrawSingleScreenStereo(encoder, 2, 2, left, top, width, height, orientation);
        break;
    default:
        DrawSingleScreen(encoder, 2, left, top, width, height, orientation);
        break;
    }
}

void RendererMetal::DrawScreens(id<MTLRenderCommandEncoder> encoder,
                                const Layout::FramebufferLayout& layout) {
    o_resolution = {static_cast<f32>(layout.width), static_cast<f32>(layout.height),
                    1.0f / static_cast<f32>(layout.width), 1.0f / static_cast<f32>(layout.height)};

    [encoder setRenderPipelineState:custom_post_pipeline != nil ? custom_post_pipeline
                                                                : present_pipeline];
    [encoder setFragmentSamplerState:present_samplers[!Settings::values.filter_mode.GetValue()]
                             atIndex:0];
    [encoder setViewport:MTLViewport{0.0, 0.0, static_cast<double>(layout.width),
                                     static_cast<double>(layout.height), 0.0, 1.0}];
    SetOpacity(encoder, 1.0f);

    if (!Settings::values.swap_screen.GetValue()) {
        DrawTopScreen(encoder, layout, layout.top_screen);
        if (layout.bottom_opacity < 1) {
            SetOpacity(encoder, layout.bottom_opacity);
        }
        DrawBottomScreen(encoder, layout, layout.bottom_screen);
    } else {
        DrawBottomScreen(encoder, layout, layout.bottom_screen);
        if (layout.top_opacity < 1) {
            SetOpacity(encoder, layout.top_opacity);
        }
        DrawTopScreen(encoder, layout, layout.top_screen);
    }

    if (layout.additional_screen_enabled) {
        SetOpacity(encoder, 1.0f);
        if (!layout.additional_screen_is_bottom) {
            DrawTopScreen(encoder, layout, layout.additional_screen);
        } else {
            DrawBottomScreen(encoder, layout, layout.additional_screen);
        }
    }
}

void RendererMetal::RenderToLayer(CAMetalLayer* target, const Layout::FramebufferLayout& layout,
                                  bool allow_upscale) {
    if (target == nil || layout.width == 0 || layout.height == 0) {
        return;
    }

    const CGSize size = CGSizeMake(layout.width, layout.height);
    if (!CGSizeEqualToSize(target.drawableSize, size)) {
        target.drawableSize = size;
    }

    // What is about to be shown, about every two seconds: both screens black while the game runs
    // on needs this to tell a screen without a picture from a picture that is not reaching the
    // display.
    {
        static std::chrono::steady_clock::time_point last_report{};
        const auto now = std::chrono::steady_clock::now();
        if (now - last_report > std::chrono::seconds(2)) {
            last_report = now;
            const auto describe = [&](u32 i) {
                const ScreenInfo& info = screen_infos[i];
                return fmt::format("{}{}x{}", use_fill[i] ? "fill " : "",
                                   info.texture != nil ? static_cast<u32>(info.texture.width) : 0u,
                                   info.texture != nil ? static_cast<u32>(info.texture.height) : 0u);
            };
            LOG_INFO(Render,
                     "Showing: top {}, bottom {}, target {}x{}, frame generation {} (pacer {}, "
                     "ready {}, busy {})",
                     describe(0), describe(2), layout.width, layout.height,
                     GetQualityOptions().frame_generation, fg_pacer_link != nil ? "on" : "off",
                     fg_ready, fg_order->busy.load(std::memory_order_relaxed));
        }
    }

    if (allow_upscale && UseFrameGeneration(layout)) {
        // Takes its drawables itself, when the frames are ready to be shown.
        RenderGenerated(target, layout);
        return;
    }
    if (allow_upscale && GetQualityOptions().redraw_frames &&
        GetQualityOptions().frame_generation == 0 && RenderRedrawFrames(target, layout)) {
        return;
    }
    if (allow_upscale && GetQualityOptions().display_sync && RenderDisplaySynced(target, layout)) {
        return;
    }
    if (allow_upscale && fg_pacer_link != nil) {
        // A frame without frame generation. For a short while (a loading screen, a moment at 60
        // FPS) it goes through the display link too: stopping and restarting the link each time
        // would hitch. After that, or when frame generation is turned off, the layer hands its
        // drawables to us again.
        const QualityOptions& options = GetQualityOptions();
        const bool keep = options.frame_generation > 0 && options.frame_generation_display_paced &&
                          std::chrono::steady_clock::now() - fg_last_generated <
                              std::chrono::seconds(2);
        if (keep && RenderPacedPlain(layout)) {
            return;
        }
        StopPacer();
    }

    id<CAMetalDrawable> drawable = nil;
    const auto drawable_start = std::chrono::steady_clock::now();
    @autoreleasepool {
        drawable = [target nextDrawable];
    }
    Stats().drawable_ns.fetch_add(static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                       std::chrono::steady_clock::now() - drawable_start)
                                                       .count()),
                                  std::memory_order_relaxed);
    if (drawable == nil) {
        return;
    }
    // With Metal 4 the pass into it waits until the display is done with it.
    scheduler.UseDrawable(drawable);

    // Submit the rendering of the game so the presentation (upscaling and drawing the screens)
    // gets a command buffer of its own, whose GPU time is reported separately.
    scheduler.Flush();
    scheduler.MarkPresentation();
#if AZAHAR_HAS_METALFX
    // MetalFX keeps its textures per screen, only the main layer uses it.
    if (allow_upscale) {
        PrepareUpscaling(layout);
    }
#endif

    MTLRenderPassDescriptor* desc = [MTLRenderPassDescriptor renderPassDescriptor];
    desc.colorAttachments[0].texture = drawable.texture;
    desc.colorAttachments[0].loadAction = MTLLoadActionClear;
    desc.colorAttachments[0].storeAction = MTLStoreActionStore;
    desc.colorAttachments[0].clearColor =
        MTLClearColorMake(Settings::values.bg_red.GetValue(), Settings::values.bg_green.GetValue(),
                          Settings::values.bg_blue.GetValue(), 1.0);

    scheduler.SetPassLabel("present");
    id<MTLRenderCommandEncoder> encoder = scheduler.BeginRendering(desc);
    DrawScreens(encoder, layout);
    scheduler.EndEncoding();
    // The second display is not paced or measured, it only follows the first. A frame lasts as
    // many of the game's refreshes as swaps went by since the last one that was shown.
    const u32 swaps_since = fg_swaps - plain_last_swaps;
    if (allow_upscale) {
        plain_last_swaps = fg_swaps;
    }
    scheduler.PresentDrawable(drawable, allow_upscale, std::clamp(swaps_since, 1u, 4u));
#if AZAHAR_HAS_METALFX
    upscale_pass = UpscalePass::Off;
#endif
}

namespace {
/// The sizes adaptive frame generation goes through, largest first (values of
/// QualityOptions::frame_generation_size): three quarters, half, three eighths, a quarter.
constexpr std::array<int, 4> ADAPTIVE_SIZES{4, 1, 2, 3};
constexpr std::array<const char*, 5> SIZE_NAMES{"full", "half", "3/8", "quarter", "3/4"};
} // namespace

int RendererMetal::FrameGenerationSize() const {
    const int chosen = GetQualityOptions().frame_generation_size;
    if (chosen == 5) {
        return ADAPTIVE_SIZES[std::clamp(fga_level, 0, static_cast<int>(ADAPTIVE_SIZES.size()) - 1)];
    }
    return std::clamp(chosen, 0, 4);
}

void RendererMetal::AdaptFrameGeneration() {
    const QualityOptions& options = GetQualityOptions();
    const bool adaptive = options.frame_generation_size == 5;
    const bool pausing = options.frame_generation_pause;
    if (!adaptive && !pausing) {
        fga_paused = false;
        return;
    }
    // Once a second.
    const auto now = std::chrono::steady_clock::now();
    if (fga_window.time_since_epoch().count() == 0) {
        fga_window = now;
        Stats().adapt_fg_ns.exchange(0);
        Stats().adapt_fg_made.exchange(0);
        Stats().adapt_fg_skipped.exchange(0);
        g_interpolation.TakeLost();
        Stats().adapt_gpu_ns.exchange(0);
        Stats().adapt_frames.exchange(0);
        return;
    }
    if (now - fga_window < std::chrono::seconds{1}) {
        return;
    }
    fga_window = now;
    const u64 fg_ns = Stats().adapt_fg_ns.exchange(0);
    const u32 made = Stats().adapt_fg_made.exchange(0);
    const u32 dropped = Stats().adapt_fg_skipped.exchange(0);
    const InterpolationLoad::Lost lost = g_interpolation.TakeLost();
    const u64 gpu_ns = Stats().adapt_gpu_ns.exchange(0);
    const u32 frames = Stats().adapt_frames.exchange(0);
    const double game_gpu_ms = frames > 0 ? static_cast<double>(gpu_ns) / 1e6 / frames : 0.0;
    fga_hold = std::max(fga_hold - 1, 0);
    const int smallest = static_cast<int>(ADAPTIVE_SIZES.size()) - 1;

    if (fga_paused) {
        // Tried again after a few seconds. The game's GPU time cannot tell when the scene got
        // lighter: with less work the GPU runs at a lower clock, and the same frames take longer
        // (7.7 ms a frame while paused, 2.8 ms the second after frame generation came back).
        if (++fga_paused_seconds >= fga_pause_length) {
            LOG_INFO(Render,
                     "Frame generation resumes after {} s (the game's GPU time while paused: "
                     "{:.1f} ms a frame)",
                     fga_paused_seconds, game_gpu_ms);
            fga_paused = false;
            fga_resumed_at = now;
            fga_behind = 0;
            fga_losing = 0;
            fga_ahead = 0;
            fga_hold = 8;
        }
        return;
    }
    if (made < 5) {
        // Not making frames now (a menu, a 60 FPS game in 30 FPS mode): nothing to judge.
        fga_behind = 0;
        fga_losing = 0;
        fga_ahead = 0;
        return;
    }
    // A made frame has half the time between the game's frames to reach the screen in time.
    double budget_ms = fg_interval > 0.0 ? fg_interval * 1000.0 / 2.0 : 16.7;
    double frame_ms = static_cast<double>(fg_ns) / 1e6 / made;
    // VideoToolbox at 60 FPS: a made frame may take longer than that, the frames in progress
    // overlap. It is too slow when it cannot make as many frames as the game does, so its own time
    // for one counts (without waiting for the one before) against the time between two frames of
    // the game. Frames lost because the GPU was behind are not its fault: a smaller size would
    // only make the picture softer.
    const bool by_interpolation = fg_sixty && fg_for_sixty && !fg_metalfx;
    const bool by_metalfx = fg_sixty && fg_for_sixty && fg_metalfx;
    const InterpolationLoad::Times times =
        by_interpolation || by_metalfx ? g_interpolation.GetTimes() : InterpolationLoad::Times{};
    if (by_interpolation && times.count > 0) {
        budget_ms *= 2.0;
        frame_ms = times.own_average;
    }
    // Dropped frames alone (a hitch of the emulation, JIT compiling) are not the size's fault: only
    // when the made frames also take a good part of their time.
    bool losing = dropped >= 4 && frame_ms > budget_ms * 0.6;
    // A smaller size only when made frames are actually being lost (2 or more a second) while they
    // take most of their time. Every size change rebuilds the interpolation (about 90 ms, the game
    // stutters), and the GPU's clock alone can make the same frames take three times as long for
    // a while: Dragon Quest VIII went between half and 3/8 every 20 to 60 seconds at 17-19 ms of
    // a 16.7 ms budget with no frame lost.
    bool behind = (frame_ms > budget_ms * 0.8 && dropped >= 2) || losing;
    bool ahead = frame_ms < budget_ms * 0.45 && dropped == 0;
    if (by_metalfx && dropped >= 2 && times.p95 > budget_ms) {
        // One in twenty takes longer than from one refresh to the next, which the average hides.
        behind = true;
    }
    bool smaller_helps = true;
    const u32 frames_lost =
        by_interpolation ? lost.busy + lost.gpu_behind + dropped : dropped;
    if (by_interpolation) {
        smaller_helps = InterpolationLoad::TooSlow(times, budget_ms, lost.busy + dropped);
        losing = frames_lost >= 12; // A tenth of the frames shown
        behind = smaller_helps || losing;
        // Three quarters take 2.25 times as long as a half.
        ahead = frames_lost == 0 && times.own_average < budget_ms * 0.3 &&
                times.own_p95 < budget_ms * 0.4;
    }
    fga_behind = behind ? fga_behind + 1 : 0;
    fga_losing = losing ? fga_losing + 1 : 0;
    fga_ahead = ahead ? fga_ahead + 1 : 0;

    // A smaller size has to make the frames faster: some interpolators cost about the same at any
    // size (MetalFX's frame interpolation took 6.1 ms at half and 5 ms at a quarter), and then a
    // smaller size only made the picture softer. Three seconds after going smaller the time is
    // compared with the one before; without a clear gain the size goes back and stays at least
    // that large: the interpolator's cost does not change during a session, so trying again
    // later only blurred the picture for a few more seconds each time.
    if (fga_checking > 0 && adaptive) {
        if (--fga_checking == 0 && frame_ms > fga_before_ms * 0.85) {
            LOG_INFO(Render,
                     "Adaptive frame generation: the {} size did not make frames faster ({:.1f} "
                     "ms, {:.1f} ms before), back to {}",
                     SIZE_NAMES[FrameGenerationSize()], frame_ms, fga_before_ms,
                     SIZE_NAMES[ADAPTIVE_SIZES[fga_before_level]]);
            fga_level = fga_before_level;
            fga_floor_level = std::min(fga_floor_level, fga_before_level);
            fga_hold = 8;
            fga_behind = 0;
            fga_losing = 0;
            fga_ahead = 0;
            return;
        }
    }
    const bool can_shrink =
        adaptive && smaller_helps && fga_level < std::min(smallest, fga_floor_level);

    // Going smaller when the made frames come close to their time; pausing only when frames are
    // actually lost and no smaller size helps. Made frames at 85% of their time but all on the
    // screen are better than the game's own frames alone (a race of Mario Kart 7 paused three
    // times at 7.0 ms of 8.3 ms with no more than one frame lost a second).
    if (fga_behind >= 2 && (can_shrink || fga_losing >= 2)) {
        fga_behind = 0;
        fga_losing = 0;
        fga_ahead = 0;
        if (adaptive && fga_checking > 0) {
            return; // The last change is still being checked.
        }
        if (can_shrink) {
            fga_too_slow_at[fga_level] = now;
            fga_before_ms = frame_ms;
            fga_before_level = fga_level;
            fga_checking = 3;
            fga_level++;
            fga_hold = 8;
            LOG_INFO(Render,
                     "Adaptive frame generation: made frames take {:.1f} ms of a {:.1f} ms "
                     "budget ({} frames lost), smaller frames: {}",
                     frame_ms, budget_ms, frames_lost, SIZE_NAMES[FrameGenerationSize()]);
        } else if (pausing) {
            // Short pauses: a slowdown is often a moment (a hitch of the game with the GPU
            // clocking down behind it), and a pause lowers the GPU's clock further. Pausing
            // again soon after coming back makes the next pause twice as long, up to 30 s.
            const bool again = fga_resumed_at.time_since_epoch().count() != 0 &&
                               now - fga_resumed_at < std::chrono::seconds{20};
            fga_pause_length = again ? std::min(fga_pause_length * 2, 30) : 5;
            fga_paused = true;
            fga_paused_seconds = 0;
            LOG_INFO(Render,
                     "Frame generation paused for {} s: made frames take {:.1f} ms of a {:.1f} ms "
                     "budget ({} frames lost) at the {} size",
                     fga_pause_length, frame_ms, budget_ms, frames_lost,
                     SIZE_NAMES[FrameGenerationSize()]);
        }
        return;
    }
    // A larger size after 15 seconds with plenty of room, and not within 2 minutes of being too
    // slow (each change is a stutter, see above).
    constexpr auto RETRY_AFTER = std::chrono::seconds{120};
    if (adaptive && fga_ahead >= 15 && fga_hold == 0 && fga_level > 0 &&
        now - fga_too_slow_at[fga_level - 1] >= RETRY_AFTER) {
        fga_ahead = 0;
        fga_level--;
        fga_hold = 8;
        LOG_INFO(Render,
                 "Adaptive frame generation: made frames take {:.1f} ms of a {:.1f} ms budget, "
                 "larger frames: {}",
                 frame_ms, budget_ms, SIZE_NAMES[FrameGenerationSize()]);
    }
}

bool RendererMetal::UseFrameGeneration(const Layout::FramebufferLayout& layout) {
    const int mode = GetQualityOptions().frame_generation;
    if (mode <= 0 || !g_fg_hooks.prepare || !g_fg_hooks.texture || !g_fg_hooks.renew ||
        !g_fg_hooks.interpolate) {
        fg_prev = -1;
        return false;
    }
    // The area of the screen the game is shown in. Interpolation costs the same for every pixel,
    // so the empty space around the screens is left out.
    Common::Rectangle<u32> screens{0, 0, layout.width, layout.height};
    {
        bool any = false;
        Common::Rectangle<u32> box{};
        const auto add = [&](const Common::Rectangle<u32>& r) {
            if (r.GetWidth() == 0 || r.GetHeight() == 0) {
                return;
            }
            if (!any) {
                box = r;
                any = true;
            } else {
                box.left = std::min(box.left, r.left);
                box.top = std::min(box.top, r.top);
                box.right = std::max(box.right, r.right);
                box.bottom = std::max(box.bottom, r.bottom);
            }
        };
        // Only the top screen when asked (and shown): the bottom one then keeps the game's frames.
        const bool top_only =
            GetQualityOptions().frame_generation_top_only && layout.top_screen_enabled;
        if (layout.top_screen_enabled) {
            add(layout.top_screen);
        }
        if (layout.bottom_screen_enabled && !top_only) {
            add(layout.bottom_screen);
        }
        if (any) {
            screens.left = std::min(box.left, layout.width);
            screens.top = std::min(box.top, layout.height);
            screens.right = std::clamp(box.right, screens.left, layout.width);
            screens.bottom = std::clamp(box.bottom, screens.top, layout.height);
        }
    }

    // A rotation or another change of the layout that keeps the size of the target (landscape
    // turned over, the screens moved): what the interpolator remembers of the frame before is
    // from another arrangement, and is not used for the first frames after the change.
    {
        const auto& top = layout.top_screen;
        const auto& bottom = layout.bottom_screen;
        const std::array<u32, 12> signature{
            top.left,  top.top,    top.right, top.bottom,
            bottom.left, bottom.top, bottom.right, bottom.bottom,
            layout.is_rotated ? 1u : 0u,
            (layout.top_screen_enabled ? 1u : 0u) | (layout.bottom_screen_enabled ? 2u : 0u),
            layout.width, layout.height};
        if (signature != fg_layout_signature) {
            if (fg_layout_signature[10] != 0) {
                LOG_INFO(Render,
                         "Frame generation: the layout changed (target {}x{}, top {},{} {}x{}, "
                         "bottom {},{} {}x{}, rotated {}): the interpolation starts over",
                         layout.width, layout.height, top.left, top.top, top.GetWidth(),
                         top.GetHeight(), bottom.left, bottom.top, bottom.GetWidth(),
                         bottom.GetHeight(), layout.is_rotated);
                fg_prev = -1;
                fx_reset = true;
            }
            fg_layout_signature = signature;
        }
    }

    AdaptFrameGeneration();
    const int size = FrameGenerationSize();
    // 60 FPS games too ("All Games"): only with display-driven pacing on a 120 Hz display, which
    // has a refresh for the made frames.
    const QualityOptions& options = GetQualityOptions();
    const bool for_sixty =
        mode >= 2 && options.frame_generation_display_paced && options.display_hz >= 100;
    if (for_sixty != fg_for_sixty || layout.width != fg_layout_width ||
        layout.height != fg_layout_height ||
        screens.left != fg_screens.left || screens.top != fg_screens.top ||
        screens.right != fg_screens.right || screens.bottom != fg_screens.bottom ||
        size != fg_size || GetQualityOptions().frame_generation_metalfx != fg_metalfx) {
        // The old setup (the interpolation session and its buffers, the textures, the pacing) may
        // still be in use by the frame that was last handed over, on a callback thread or the
        // display link. Rotating the device or swapping the screens changes the size, and
        // replacing all of it under that frame showed half a picture of unset planes (purple)
        // and froze the game. Stop the pacing and wait (bounded) for the last frame first.
        StopPacer();
        for (int i = 0; i < 250 && fg_order->busy.load(std::memory_order_acquire); i++) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        if (fg_order->busy.load(std::memory_order_acquire)) {
            // It keeps the session and the slots it was started with (they go once it is done),
            // and must not be shown in the new arrangement.
            LOG_WARNING(Render, "Frame generation: the last frame is still being made, giving it "
                                "up and changing the size anyway");
            GiveUpOnFrames(false);
        }
        fg_size = size;
        fg_for_sixty = for_sixty;
        fg_metalfx = GetQualityOptions().frame_generation_metalfx;
        fx_interpolator = nil;
        fx_scaler = nil;
        fx_failed = false;
        fg_layout_width = layout.width;
        fg_layout_height = layout.height;
        fg_screens = screens;
        fg_prev = -1;
        fg_ready = false;
        fg_order->failures.store(0, std::memory_order_relaxed);
        // The interpolation works on a copy of the chosen size (half the size is about a quarter
        // of the work), and the made frame is scaled back up. Only the chosen size: when the
        // interpolation refuses it, frame generation stays off rather than picking another size.
        const auto round_up = [](u32 value) { return (value + 15u) & ~15u; };
        // The values are stored settings: 0 full, 1 half, 2 three eighths, 3 a quarter, 4 three
        // quarters (added later, so it comes last).
        constexpr std::array<f32, 5> all_scales{1.0f, 0.5f, 0.375f, 0.25f, 0.75f};
        const std::array<f32, 1> scales{all_scales[size]};
        for (const f32 scale : scales) {
            if (scale <= 0.0f) {
                break;
            }
            // The whole screen at this scale, in multiples of 16 (video processors work in
            // blocks), rounded down so the area never reaches outside the screen.
            const u32 width = static_cast<u32>(std::floor(layout.width * scale)) & ~15u;
            const u32 height = static_cast<u32>(std::floor(layout.height * scale)) & ~15u;
            if (width < 64 || height < 64) {
                break;
            }
            const f32 sx = static_cast<f32>(width) / static_cast<f32>(layout.width);
            const f32 sy = static_cast<f32>(height) / static_cast<f32>(layout.height);
            const u32 slot_width = std::clamp(
                round_up(static_cast<u32>(std::ceil(screens.GetWidth() * sx))), 64u, width);
            const u32 slot_height = std::clamp(
                round_up(static_cast<u32>(std::ceil(screens.GetHeight() * sy))), 64u, height);
            const u32 slots = for_sixty ? FG_SLOTS_60 : FG_SLOTS;
            fg_generation = g_fg_hooks.prepare((__bridge void*)instance.GetDevice(), slot_width,
                                               slot_height, slots);
            g_interpolation.Reset();
            if (fg_generation != 0) {
                fg_slots = slots;
                fg_cur = 0;
                fg_slot_width = slot_width;
                fg_slot_height = slot_height;
                // The slot covers a little more than the screens (the rounding up).
                fg_area_width = static_cast<f32>(slot_width) / sx;
                fg_area_height = static_cast<f32>(slot_height) / sy;
                fg_area_x = std::clamp(static_cast<f32>(screens.left), 0.0f,
                                       std::max(0.0f, layout.width - fg_area_width));
                fg_area_y = std::clamp(static_cast<f32>(screens.top), 0.0f,
                                       std::max(0.0f, layout.height - fg_area_height));
                fg_ready = PrepareFrameGenerationResources();
                if (!fg_ready) {
                    break;
                }
                const char* scaling = ", stretched with plain filtering";
#if AZAHAR_HAS_METALFX
                if (fg_metalfx) {
                    scaling = ", made by MetalFX frame interpolation (scaled up by its own "
                              "MetalFX scaler)";
                } else if (fg_upscale.scaler != nil) {
                    scaling = ", scaled up with MetalFX";
                }
#endif
                LOG_INFO(Render,
                         "Frame generation ready: {}x{} frames for an area of {:.0f}x{:.0f} of a "
                         "{}x{} screen{}",
                         slot_width, slot_height, fg_area_width, fg_area_height, layout.width,
                         layout.height, scaling);
                break;
            }
            LOG_WARNING(Render,
                        "Frame generation is off: the interpolation does not take {}x{} frames "
                        "(the chosen size); a smaller Frame Generation Size may work",
                        slot_width, slot_height);
        }
        fg_failed = !fg_ready;
        if (!fg_ready) {
            LOG_WARNING(Render, "Frame generation is not available for this screen size");
        }
    }
    if (fg_ready && fg_order->failures.load(std::memory_order_relaxed) >= 120) {
        LOG_WARNING(Render, "Frame generation stopped: the interpolation rejected 120 frames in a "
                            "row");
        fg_ready = false;
        fg_failed = true;
        fg_prev = -1;
    }
    if (!fg_ready) {
        return false;
    }

    // The time between the game's frames, smoothed, which spaces the made frame. A pause or a
    // menu does not count.
    const auto now = std::chrono::steady_clock::now();
    if (fg_last_frame.time_since_epoch().count() != 0) {
        const double elapsed = std::chrono::duration<double>(now - fg_last_frame).count();
        if (elapsed > 0.1) {
            fg_prev = -1;
            fg_interval = 0.0;
        } else {
            fg_interval = fg_interval == 0.0 ? elapsed : fg_interval * 0.7 + elapsed * 0.3;
        }
    }
    fg_last_frame = now;

    // Whether the game draws at 30 FPS is counted in emulated time (how many 60 Hz refreshes go
    // by per new frame), not in real time: a game slowed down by anything must not look like a
    // 30 FPS game, or frame generation would keep it slow.
    u32 swaps = fg_swaps - fg_last_swaps;
    fg_last_swaps = fg_swaps;
    // A hitch of a 30 FPS game is a frame that lasts 3 or more refreshes, often followed by one
    // that lasts a single refresh (the game catching up). That one counts as a 30 FPS frame: two
    // short ones were enough to turn frame generation off for the moment after every hitch.
    const u32 lasted = swaps;
    if (swaps == 1 && fg_swaps_before >= 3) {
        swaps = 2;
    }
    fg_swaps_before = lasted;
    fg_cadence = fg_cadence * 0.8f + static_cast<f32>(std::min(swaps, 4u)) * 0.2f;
    const bool thirty_fps = fg_cadence >= 1.7f;
    // Only games that draw at 30 FPS: making a frame takes over 10 ms on an A18 Pro, which does
    // not fit between the frames of a 60 FPS game. Not while fast forwarding either, where the
    // frames come as fast as those of a 60 FPS game or faster.
    const double limit = Settings::GetFrameLimit();
    const bool sixty_fps = for_sixty && fg_cadence < 1.3f;
    fg_sixty = sixty_fps;
    // Decide between pictures, never between selecting a vertex program and drawing it.
    rasterizer.SetFrameGenerationMask(
        thirty_fps && fg_metalfx && hud_mask_pipeline != nil,
        scheduler.UsesMetal4() && options.game_motion && hud_background_pipeline != nil &&
            made_overlay_pipeline != nil && made_overlay_alpha_pipeline != nil);
    if (mode >= 2 && fg_cadence < 1.3f && options.display_hz < 100 && !fg_hz_warned) {
        fg_hz_warned = true;
        LOG_WARNING(Render, "Frame generation: the game runs at 60 FPS and the display at {} Hz, "
                            "there is no refresh left for made frames. Set Display Refresh Rate "
                            "to 120 Hz or Automatic (globally or for this game).",
                    options.display_hz);
    }
    const bool eligible = fg_interval > 0.0 && (thirty_fps || sixty_fps) && limit > 0.0 &&
                          limit <= 110.0;
    if (!eligible) {
        // The frame is drawn the usual way and the next one starts over.
        fg_prev = -1;
        return false;
    }
    if (fga_paused) {
        // Paused (frame generation fell behind even at its smallest size): the game's own frames.
        fg_prev = -1;
        return false;
    }
    return true;
}

namespace {
/// Converts the picture of a frame into the 4:2:0 YCbCr planes the interpolation takes (BT.709,
/// video range), and draws such planes back onto the screen.
/// Optical flow for MetalFX frame interpolation: block matching between the previous and the
/// current real frame, coarse to fine, written as motion vectors in pixels that point from a pixel
/// of the current frame to where its content was in the previous one (MetalFX's motion texture).
/// 1. flow_down: the frame's luma, and at a quarter and a sixteenth of the size.
/// 2. flow_top: one vector per 32x32 pixels, +-96 pixels.
/// 3. flow_coarse: one vector per 16x16 pixels, +-12 around that one, the one of the frame before
///    and no motion.
/// 4. flow_refine: one vector per 8x8 pixels, +-2 around the coarse vector.
/// 5. flow_how, flow_expand: a vector for each pixel from those of the blocks around it.
/// Each step skips what it can: where the game's own motion is drawn over it, and the search where
/// a prediction already matches (what stands still, or goes on as it did).
/// A penalty on the length of a vector keeps flat areas, where every vector matches equally, still.
constexpr const char* kOpticalFlowShaders = R"(
#include <metal_stdlib>
using namespace metal;

constant float3 kLuma = float3(0.299, 0.587, 0.114);

/// The brightness of a frame at its own size, which the later steps compare, and averaged over 4x4
/// pixels.
kernel void flow_down(texture2d<float, access::read> src [[texture(0)]],
                      texture2d<float, access::write> dst [[texture(1)]],
                      texture2d<float, access::write> full [[texture(2)]],
                      uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) {
        return;
    }
    const uint2 last = uint2(src.get_width() - 1, src.get_height() - 1);
    float sum = 0.0;
    for (uint y = 0; y < 4; ++y) {
        for (uint x = 0; x < 4; ++x) {
            const uint2 p = gid * 4 + uint2(x, y);
            const float luma = dot(src.read(min(p, last)).rgb, kLuma);
            sum += luma;
            if (p.x <= last.x && p.y <= last.y) {
                full.write(float4(luma), p);
            }
        }
    }
    dst.write(float4(sum / 16.0), gid);
}

/// Averages 4x4 pixels of a luma texture (the second level of the pyramid, 1/16 of the size).
kernel void flow_down_luma(texture2d<float, access::read> src [[texture(0)]],
                           texture2d<float, access::write> dst [[texture(1)]],
                           uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) {
        return;
    }
    const uint2 last = uint2(src.get_width() - 1, src.get_height() - 1);
    float sum = 0.0;
    for (uint y = 0; y < 4; ++y) {
        for (uint x = 0; x < 4; ++x) {
            sum += src.read(min(gid * 4 + uint2(x, y), last)).x;
        }
    }
    dst.write(float4(sum / 16.0), gid);
}

/// Whether the pixels from `from` up to `to` lie inside `covered` (its corners), `margin` or more
/// away from its edges. That is where the game's own motion vectors are drawn afterwards
/// (EncodeGameMotion): the flow there would be drawn over, so it is not searched. Each level keeps
/// a margin, because the vectors outside are cleaned and refined from those next to them. An edge
/// at the edge of the picture is far outside of it, there is nothing beyond it to keep.
static bool flow_covered(int4 covered, int2 from, int2 to, int margin) {
    return all(from >= covered.xy + margin) && all(to <= covered.zw - margin);
}
constant int kTopMargin = 144;
constant int kCoarseMargin = 80;
constant int kBlockMargin = 24;

/// The 2x2 pixels from `p` on in one read. Which one comes first does not matter, it is the same in
/// both pictures. Beyond the edge it is the pixel at the edge.
static float4 flow_quad(texture2d<float, access::sample> luma, int2 p) {
    constexpr sampler s(filter::nearest, address::clamp_to_edge, coord::normalized);
    return luma.gather(s, (float2(p) + 1.0) / float2(luma.get_width(), luma.get_height()));
}

/// Sum of absolute differences of a window of n x n quads (flow_quad) at `origin`, which are in
/// `here`, against `prev` moved by `v`. It stops as soon as it cannot be the best any more: with
/// `cost` on top it is not below `best` (it only grows). Most are out after a row or two.
static float flow_sad(thread const float4* here, texture2d<float, access::sample> prev,
                      int2 origin, int2 v, int n, float cost, float best) {
    float sad = 0.0;
    for (int y = 0; y < n && sad + cost < best; ++y) {
        for (int x = 0; x < n; ++x) {
            const float4 there = flow_quad(prev, origin + int2(x, y) * 2 + v);
            sad += dot(abs(here[y * n + x] - there), float4(1.0));
        }
    }
    return sad;
}

/// Top of the pyramid, 1/16 of the size: one vector per 2x2 pixels (32x32 of the picture),
/// matched with a 6x6 window around them, up to 6 pixels (96 of the picture) each way. This is
/// what catches a camera turning, which moves the whole picture far between two frames.
kernel void flow_top(texture2d<float, access::sample> cur [[texture(0)]],
                     texture2d<float, access::sample> prev [[texture(1)]],
                     texture2d<float, access::write> out [[texture(2)]],
                     constant int4& covered [[buffer(0)]],
                     uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= out.get_width() || gid.y >= out.get_height()) {
        return;
    }
    if (flow_covered(covered, int2(gid) * 32, int2(gid) * 32 + 32, kTopMargin)) {
        out.write(float4(0.0), gid);
        return;
    }
    const int2 origin = int2(gid) * 2 - 2;
    float4 here[9];
    for (int i = 0; i < 9; ++i) {
        here[i] = flow_quad(cur, origin + int2(i % 3, i / 3) * 2);
    }
    float best = flow_sad(here, prev, origin, int2(0), 3, 0.0, 1e9);
    int2 best_vector = int2(0);
    for (int dy = -6; dy <= 6; ++dy) {
        for (int dx = -6; dx <= 6; ++dx) {
            const float cost = 0.02 * float(abs(dx) + abs(dy));
            const int2 v = int2(dx, dy);
            const float sad = flow_sad(here, prev, origin, v, 3, cost, best) + cost;
            if (sad < best) {
                best = sad;
                best_vector = v;
            }
        }
    }
    out.write(float4(float2(best_vector * 16), 0.0, 0.0), gid);
}

/// Middle of the pyramid, 1/4 of the size: one vector per 4x4 pixels (16x16 of the picture),
/// matched with an 8x8 window around them (a window larger than the block is less easily fooled
/// by repeating patterns such as stairs). It searches near three predictions: the top level's
/// vector (a turning camera), this block's vector of the previous frame (motion goes on much as
/// it was: walking up stairs moves them by about the same amount every frame, which tells the
/// right step from the one above or below that looks the same), and no motion (things standing
/// still). Moving away from the nearest prediction costs something, so a look-alike further away
/// only wins when it matches clearly better. When one of the three matches well by itself (0.6%
/// of the brightness off), nothing is searched.
constant float kCoarseGood = 0.4;
kernel void flow_coarse(texture2d<float, access::sample> cur [[texture(0)]],
                        texture2d<float, access::sample> prev [[texture(1)]],
                        texture2d<float, access::read> top [[texture(2)]],
                        texture2d<float, access::write> out [[texture(3)]],
                        texture2d<float, access::read> last [[texture(4)]],
                        constant int4& covered [[buffer(0)]],
                        uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= out.get_width() || gid.y >= out.get_height()) {
        return;
    }
    if (flow_covered(covered, int2(gid) * 16, int2(gid) * 16 + 16, kCoarseMargin)) {
        out.write(float4(0.0), gid);
        return;
    }
    const int2 origin = int2(gid) * 4 - 2;
    float4 here[16];
    for (int i = 0; i < 16; ++i) {
        here[i] = flow_quad(cur, origin + int2(i & 3, i >> 2) * 2);
    }
    const uint2 top_id = min(gid / 2, uint2(top.get_width() - 1, top.get_height() - 1));
    int2 predictions[3];
    predictions[0] = int2(round(top.read(top_id).xy / 4.0));
    predictions[1] = int2(round(last.read(min(gid, uint2(last.get_width() - 1,
                                                          last.get_height() - 1))).xy / 4.0));
    predictions[2] = int2(0);
    // The texture of the last frame is not written before the first frame: whatever it holds is
    // kept within the search area of the top level.
    predictions[1] = clamp(predictions[1], int2(-32), int2(32));
    // The predictions themselves first. They are mostly close to the best, so nearly all others
    // are out after a row or two.
    float best = 1e9;
    int2 best_vector = int2(0);
    for (int k = 0; k < 3; ++k) {
        const float sad = flow_sad(here, prev, origin, predictions[k], 4, 0.0, best);
        if (sad < best) {
            best = sad;
            best_vector = predictions[k];
        }
    }
    if (best > kCoarseGood) {
        // The first of those that match best, in this order (why it starts a little above).
        best += 1e-4;
        for (int k = 0; k < 3 * 49; ++k) {
            const int pass = k / 49;
            const int2 v = predictions[pass] + int2(k % 49 % 7 - 3, k % 49 / 7 - 3);
            bool known = false; ///< Around a prediction before, too
            int distance = 1 << 20;
            for (int j = 0; j < 3; ++j) {
                const int2 off = abs(v - predictions[j]);
                known = known || (j < pass && max(off.x, off.y) <= 3);
                distance = min(distance, off.x + off.y);
            }
            const float cost = 0.06 * float(distance);
            if (known || cost >= best) {
                continue;
            }
            const float sad = flow_sad(here, prev, origin, v, 4, cost, best) + cost;
            if (sad < best) {
                best = sad;
                best_vector = v;
            }
        }
    }
    out.write(float4(float2(best_vector * 4), 0.0, 0.0), gid);
}

/// One vector per 8x8 pixels of the picture, up to 2 pixels around the coarse one, 1 when that
/// matches well already (0.8% of the brightness off).
constant float kRefineGood = 0.5;
kernel void flow_refine(texture2d<float, access::sample> cur [[texture(0)]],
                        texture2d<float, access::sample> prev [[texture(1)]],
                        texture2d<float, access::read> coarse [[texture(2)]],
                        texture2d<float, access::write> blocks [[texture(3)]],
                        texture2d<float, access::write> misfit [[texture(4)]],
                        texture2d<float, access::write> changed [[texture(5)]],
                        constant int4& covered [[buffer(0)]],
                        uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= blocks.get_width() || gid.y >= blocks.get_height()) {
        return;
    }
    const int2 origin = int2(gid) * 8;
    if (flow_covered(covered, origin, origin + 8, kBlockMargin)) {
        blocks.write(float4(0.0), gid);
        misfit.write(float4(0.0), gid);
        changed.write(float4(0.0), gid);
        return;
    }
    const uint2 coarse_id = min(gid / 2, uint2(coarse.get_width() - 1, coarse.get_height() - 1));
    const int2 center = int2(round(coarse.read(coarse_id).xy));
    float4 block[16];
    for (int i = 0; i < 16; ++i) {
        block[i] = flow_quad(cur, origin + int2(i & 3, i >> 2) * 2);
    }
    // No motion at all, then the coarse vector and those around it. Small steps away from the
    // coarse vector cost a little, so a flat or repeating area keeps its neighbours' motion
    // instead of jumping to another look-alike.
    const float still_error = flow_sad(block, prev, origin, int2(0), 4, 0.0, 1e9);
    float best = still_error + 0.02 * float(abs(center.x) + abs(center.y));
    float best_error = still_error;
    int2 best_vector = int2(0);
    // The coarse vector itself first (it is mostly the best).
    const float center_error = flow_sad(block, prev, origin, center, 4, 0.0, best);
    if (center_error < best) {
        best = min(best, center_error + 1e-4);
        best_error = center_error;
        best_vector = center;
    }
    const int reach = best_error < kRefineGood ? 1 : 2;
    for (int y = -reach; y <= reach; ++y) {
        for (int x = -reach; x <= reach; ++x) {
            const int2 v = center + int2(x, y);
            const float cost = 0.02 * float(abs(x) + abs(y));
            const float error = flow_sad(block, prev, origin, v, 4, cost, best);
            if (error + cost < best) {
                best = error + cost;
                best_error = error;
                best_vector = v;
            }
        }
    }
    blocks.write(float4(float2(best_vector), 0.0, 0.0), gid);
    // How far even the best match is off (average luma per pixel): high where something appears
    // or disappears that no motion explains (a text box opening, letters, a scene cut).
    misfit.write(float4(best_error / 64.0), gid);
    // How much the block changed in place (without motion), for flow_in_place.
    changed.write(float4(still_error / 64.0), gid);
}

/// How much of the picture did not move at all: the share of blocks whose best vector is zero,
/// counted by one threadgroup of 256 threads into a 1x1 texture. Where the flow was not searched
/// (flow_refine) the game's own motion counts, which `motion` has by now.
kernel void flow_still_share(texture2d<float, access::read> blocks [[texture(0)]],
                             texture2d<float, access::write> share [[texture(1)]],
                             texture2d<float, access::read> motion [[texture(2)]],
                             constant int4& covered [[buffer(0)]],
                             uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint counts[256];
    const uint width = blocks.get_width();
    const uint total = width * blocks.get_height();
    uint still = 0;
    const uint2 last = uint2(motion.get_width() - 1, motion.get_height() - 1);
    for (uint i = tid; i < total; i += 256) {
        const uint2 block = uint2(i % width, i / width);
        const int2 origin = int2(block) * 8;
        const float2 v = flow_covered(covered, origin, origin + 8, kBlockMargin)
                             ? motion.read(min(block * 8 + 4, last)).xy
                             : blocks.read(block).xy;
        still += (abs(v.x) + abs(v.y)) < 0.5 ? 1u : 0u;
    }
    counts[tid] = still;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            counts[tid] += counts[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        share.write(float4(float(counts[0]) / float(max(total, 1u))), uint2(0, 0));
    }
}

/// The misfit the real-frame fallback uses: the block's own (how far its best match is off), and
/// for content that appears or changes in place, how much it changed. Text in a text box finds a
/// look-alike in the text before (or empty box between its lines) and seems to match, and so do
/// the blocks around it. But text boxes and menus open over a picture that is still: when most of
/// the picture did not move at all (dialog, a menu, a camera at rest), a block that changed in
/// place by more than 10% and did not settle on no motion counts by its change. While the camera
/// moves, little of the picture is still, so this stays off.
kernel void flow_in_place(texture2d<float, access::read> blocks [[texture(0)]],
                          texture2d<float, access::read> changed [[texture(1)]],
                          texture2d<float, access::read> misfit [[texture(2)]],
                          texture2d<float, access::write> out [[texture(3)]],
                          texture2d<float, access::read> still_share [[texture(4)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= out.get_width() || gid.y >= out.get_height()) {
        return;
    }
    float m = misfit.read(gid).r;
    const float change = changed.read(gid).r;
    const float2 own = blocks.read(gid).xy;
    if (change > 0.1 && (abs(own.x) + abs(own.y)) > 0.5 &&
        still_share.read(uint2(0, 0)).r >= 0.6) {
        m = max(m, change);
    }
    out.write(float4(m), gid);
}

/// Vector median of the 3x3 neighbourhood: the one vector of the nine that is closest to all of
/// the others. A repeating texture (stairs, bricks, fences) matches at several offsets, and the
/// block that picks the wrong one is an outlier among its neighbours that this removes.
kernel void flow_median(texture2d<float, access::read> src [[texture(0)]],
                        texture2d<float, access::write> dst [[texture(1)]],
                        uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) {
        return;
    }
    const int2 last = int2(src.get_width() - 1, src.get_height() - 1);
    float2 v[9];
    for (int i = 0; i < 9; ++i) {
        v[i] = src.read(uint2(clamp(int2(gid) + int2(i % 3 - 1, i / 3 - 1), int2(0), last))).xy;
    }
    float best = 1e9;
    float2 pick = v[4];
    for (int i = 0; i < 9; ++i) {
        float sum = 0.0;
        for (int j = 0; j < 9; ++j) {
            sum += abs(v[i].x - v[j].x) + abs(v[i].y - v[j].y);
        }
        // The block's own vector wins a tie.
        if (sum < best - 0.001 || (i == 4 && sum < best + 0.001)) {
            best = sum;
            pick = v[i];
        }
    }
    dst.write(float4(pick, 0.0, 0.0), gid);
}

/// How the pixels of each block get their vectors (flow_expand).
constant float kBlended = 0.0; ///< Blended: the blocks around it moved alike, within a pixel
constant float kOwn = 0.5;     ///< The block's own: it explains the block (up to 4% off)
constant float kCompare = 1.0; ///< Each pixel is compared with the frame before

kernel void flow_how(texture2d<float, access::read> blocks [[texture(0)]],
                     texture2d<float, access::read> found [[texture(1)]],
                     texture2d<float, access::read> misfit [[texture(2)]],
                     texture2d<float, access::write> how [[texture(3)]],
                     uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= how.get_width() || gid.y >= how.get_height()) {
        return;
    }
    const int2 last = int2(blocks.get_width() - 1, blocks.get_height() - 1);
    const float2 own = blocks.read(gid).xy;
    float2 low = own;
    float2 high = own;
    for (int i = 0; i < 9; ++i) {
        const int2 q = clamp(int2(gid) + int2(i % 3 - 1, i / 3 - 1), int2(0), last);
        const float2 v = blocks.read(uint2(q)).xy;
        low = min(low, v);
        high = max(high, v);
    }
    float way = kCompare;
    const float2 measured = found.read(gid).xy; // (own may be one of its neighbours')
    if (all(high - low <= float2(1.0))) {
        way = kBlended;
    } else if (misfit.read(gid).x < 0.04 && all(abs(measured - own) <= float2(2.0))) {
        way = kOwn;
    }
    how.write(float4(way), gid);
}

/// One motion vector per pixel from the vectors of the 8x8 blocks. Blending the vectors of
/// neighbouring blocks (bilinear) gives the pixels along the outline of something that moves
/// differently from what is behind it (a character standing still while the camera turns) vectors
/// that belong to neither, and MetalFX drags a ghost of the background over the outline. Each
/// pixel there takes, of the vectors of the nine blocks around it and the blended one, the one
/// whose move matches it best in the previous frame (4x4 pixels compared); where they match about
/// equally well (inside a surface) the blended one, which keeps smooth motion smooth.
/// Most of a picture needs none of that (flow_how), and comparing every pixel read more of the
/// pictures than the whole search before it.
kernel void flow_expand(texture2d<float, access::sample> blocks [[texture(0)]],
                        texture2d<float, access::write> motion [[texture(1)]],
                        texture2d<float, access::sample> cur [[texture(2)]],
                        texture2d<float, access::sample> prev [[texture(3)]],
                        texture2d<float, access::read> how [[texture(4)]],
                        constant uint& zero [[buffer(0)]],
                        constant int4& covered [[buffer(1)]],
                        uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= motion.get_width() || gid.y >= motion.get_height() ||
        flow_covered(covered, int2(gid), int2(gid) + 1, 0)) {
        return;
    }
    if (zero != 0) {
        motion.write(float4(0.0), gid);
        return;
    }
    const float way = how.read(gid / 8).x;
    if (way == kOwn) {
        motion.write(float4(blocks.read(gid / 8).xy, 0.0, 0.0), gid);
        return;
    }
    constexpr sampler s(filter::linear, address::clamp_to_edge, coord::normalized);
    const float2 size = float2(blocks.get_width(), blocks.get_height());
    // Block centers are at (index + 0.5) * 8 pixels.
    const float2 blended = blocks.sample(s, (float2(gid) + 0.5) / (size * 8.0)).xy;
    float2 flow = blended;
    if (way == kCompare) {
        const int2 block_last = int2(blocks.get_width() - 1, blocks.get_height() - 1);
        const int2 p = int2(gid) - 1;
        float4 here[4];
        for (int i = 0; i < 4; ++i) {
            here[i] = flow_quad(cur, p + int2(i & 1, i >> 1) * 2);
        }
        // The blended vector wins unless another matches clearly better.
        float best = flow_sad(here, prev, p, int2(round(blended)), 2, 0.0, 1e9) - 0.14;
        for (int k = 0; k < 9 && best > 0.0; ++k) {
            const int2 b = clamp(int2(gid) / 8 + int2(k % 3 - 1, k / 3 - 1), int2(0), block_last);
            const float2 v = blocks.read(uint2(b)).xy;
            const float sad = flow_sad(here, prev, p, int2(round(v)), 2, 0.0, best);
            if (sad < best) {
                best = sad;
                flow = v;
            }
        }
    }
    motion.write(float4(flow, 0.0, 0.0), gid);
}
)";

constexpr const char* kFrameGenerationShaders = R"(
#include <metal_stdlib>
using namespace metal;

// The area of the color picture that is copied, in its pixels.
struct ConvertArea {
    float2 origin;
    float2 size;
};

// Copies the area into the planes, which are smaller: every pixel of the planes is a filtered
// sample of the picture.
kernel void to_ycbcr(texture2d<float> color [[texture(0)]],
                     texture2d<float, access::write> luma [[texture(1)]],
                     texture2d<float, access::write> chroma [[texture(2)]],
                     constant ConvertArea& area [[buffer(0)]],
                     uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= chroma.get_width() || gid.y >= chroma.get_height()) {
        return;
    }
    constexpr sampler smp(filter::linear, address::clamp_to_edge);
    const float2 luma_size = float2(luma.get_width(), luma.get_height());
    const float2 color_size = float2(color.get_width(), color.get_height());
    float2 cbcr = float2(0.0);
    for (uint dy = 0; dy < 2; ++dy) {
        for (uint dx = 0; dx < 2; ++dx) {
            const uint2 p = gid * 2 + uint2(dx, dy);
            const float2 uv =
                (area.origin + (float2(p) + 0.5) / luma_size * area.size) / color_size;
            const float3 c = color.sample(smp, uv, level(0.0)).rgb;
            const float y = dot(c, float3(0.2126, 0.7152, 0.0722));
            luma.write(float4((16.0 + 219.0 * y) / 255.0), p);
            cbcr += float2((c.b - y) / 1.8556, (c.r - y) / 1.5748);
        }
    }
    cbcr *= 0.25;
    chroma.write(float4((128.0 + 224.0 * cbcr) / 255.0, 0.0, 0.0), gid);
}

struct FullscreenOut {
    float4 position [[position]];
    float2 uv;
};

vertex FullscreenOut fullscreen_vertex(uint vid [[vertex_id]]) {
    const float2 uv = float2((vid << 1) & 2, vid & 2);
    FullscreenOut out;
    out.position = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    out.uv = uv;
    return out;
}

fragment float4 from_ycbcr(FullscreenOut in [[stage_in]],
                           texture2d<float> luma [[texture(0)]],
                           texture2d<float> chroma [[texture(1)]],
                           sampler s [[sampler(0)]]) {
    const float luma_here = luma.sample(s, in.uv).r;
    const float y = (luma_here * 255.0 - 16.0) / 219.0;
    // The color is stored at half the size (4:2:0). Plain filtering blends it across edges (a
    // red bandana bleeds into the wall behind it); each of the four nearest color samples counts
    // here by how close the brightness at its place is to the brightness here, so the color
    // follows the edges of the brightness, which is stored at the full size.
    constexpr sampler nearest(filter::nearest, address::clamp_to_edge);
    const float2 chroma_size = float2(chroma.get_width(), chroma.get_height());
    const float2 pos = in.uv * chroma_size - 0.5;
    const float2 base = floor(pos);
    const float2 f = pos - base;
    float2 sum = float2(0.0);
    float weight = 0.0;
    for (int j = 0; j < 2; ++j) {
        for (int i = 0; i < 2; ++i) {
            const float2 uv = (base + float2(i, j) + 0.5) / chroma_size;
            const float bilinear = (i == 0 ? 1.0 - f.x : f.x) * (j == 0 ? 1.0 - f.y : f.y);
            // The brightness of the 2x2 pixels the color sample stands for.
            const float there = luma.sample(s, uv).r;
            const float w = bilinear * (exp(-abs(luma_here - there) * 24.0) + 0.002);
            sum += chroma.sample(nearest, uv).rg * w;
            weight += w;
        }
    }
    const float2 c = (sum / max(weight, 1e-5) * 255.0 - 128.0) / 224.0;
    const float3 rgb = float3(y + 1.5748 * c.y, y - 0.1873 * c.x - 0.4681 * c.y,
                              y + 1.8556 * c.x);
    return float4(saturate(rgb), 1.0);
}
)";
} // Anonymous namespace

bool RendererMetal::PrepareFrameGenerationResources() {
    id<MTLDevice> device = instance.GetDevice();
    if (fg_to_ycbcr == nil || fg_from_ycbcr == nil) {
        NSError* error = nil;
        id<MTLLibrary> library =
            [device newLibraryWithSource:[NSString stringWithUTF8String:kFrameGenerationShaders]
                                 options:nil
                                   error:&error];
        if (library == nil) {
            LOG_ERROR(Render, "Frame generation shaders failed to compile: {}",
                      error ? error.localizedDescription.UTF8String : "unknown error");
            return false;
        }
        fg_to_ycbcr = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"to_ycbcr"]
                                                            error:&error];
        MTLRenderPipelineDescriptor* desc = [MTLRenderPipelineDescriptor new];
        desc.vertexFunction = [library newFunctionWithName:@"fullscreen_vertex"];
        desc.fragmentFunction = [library newFunctionWithName:@"from_ycbcr"];
        desc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        fg_from_ycbcr = [device newRenderPipelineStateWithDescriptor:desc error:&error];
        if (fg_to_ycbcr == nil || fg_from_ycbcr == nil) {
            LOG_ERROR(Render, "Frame generation pipelines failed: {}",
                      error ? error.localizedDescription.UTF8String : "unknown error");
            return false;
        }
        MTLSamplerDescriptor* sampler = [MTLSamplerDescriptor new];
        // Metal 4 binds samplers by GPU resource ID, which needs this (no cost otherwise).
        sampler.supportArgumentBuffers = YES;
        sampler.minFilter = MTLSamplerMinMagFilterLinear;
        sampler.magFilter = MTLSamplerMinMagFilterLinear;
        sampler.sAddressMode = MTLSamplerAddressModeClampToEdge;
        sampler.tAddressMode = MTLSamplerAddressModeClampToEdge;
        fg_sampler = [device newSamplerStateWithDescriptor:sampler];
    }

    MTLTextureDescriptor* desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                           width:fg_layout_width
                                                          height:fg_layout_height
                                                       mipmapped:NO];
    desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    desc.storageMode = MTLStorageModePrivate;
    fg_color.fill(nil);
    fg_colors = fg_for_sixty ? FG_COLORS_60 : FG_COLORS;
    for (u32 i = 0; i < fg_colors; i++) {
        fg_color[i] = [device newTextureWithDescriptor:desc];
        if (fg_color[i] == nil) {
            return false;
        }
    }
    fg_made.fill(nil);
    fx_raw_frames.fill(nil);
    fx_comparison_logged = false;
#if AZAHAR_HAS_METALFX
    fx_upscale_outputs.fill(nil);
#endif
    // MetalFX's frames of 60 FPS games are put together by the display link (RenderGenerated) and
    // mostly need none of these: they are made when one does.
    if (!(fg_metalfx && fg_for_sixty && scheduler.UsesMetal4())) {
        for (u32 i = 0; i < FG_MADE; i++) {
            if (MadePicture(i) == nil) {
                return false;
            }
        }
    }

#if AZAHAR_HAS_METALFX
    // The upscaler of the VideoToolbox frames. MetalFX frame interpolation has its own (see
    // PrepareMetalFX), so with it this one is only made when a frame falls back to VideoToolbox.
    fg_upscale = UpscaleSlot{};
    fg_upscale_tried = false;
    if (!fg_metalfx) {
        PrepareFrameGenerationUpscaler();
    }
#endif
    return true;
}

// Record two quads for the existing display pass. Only the interpolator output
// needs a copy. The completed frame already lives in its own slot. For a real
// frame both panels sample the same area so the layout stays stable in motion.
std::shared_ptr<const ScreenDraws> RendererMetal::CompareFrames(id<MTLTexture> raw,
                                                                id<MTLTexture> finished) {
    AzaharScreenRecorder* recorder = [AzaharScreenRecorder new];
    recorder->screens = std::make_shared<ScreenDraws>();
    recorder->screens->background = MTLClearColorMake(0, 0, 0, 1);
    const f32 width = static_cast<f32>(fg_layout_width);
    const f32 height = static_cast<f32>(fg_layout_height);
    const bool horizontal = width * fg_area_height >= height * fg_area_width;
    const f32 dx = horizontal ? width * 0.5f : 0.0f;
    const f32 dy = horizontal ? 0.0f : height * 0.5f;
    const f32 scale = std::min((width - dx) / fg_area_width, (height - dy) / fg_area_height);
    const f32 w = fg_area_width * scale;
    const f32 h = fg_area_height * scale;
    const f32 x = (width - dx - w) * 0.5f;
    const f32 y = (height - dy - h) * 0.5f;
    for (int i = 0; i < 2; ++i) {
        const bool source = i == 0 && raw != nil;
        EncodeRect((id<MTLRenderCommandEncoder>)(id)recorder, present_pipeline, present_samplers[0],
                   source ? raw : finished, width, height, x + i * dx, y + i * dy, w, h,
                   source ? 0.0f : fg_area_x / width, source ? 0.0f : fg_area_y / height,
                   source ? 1.0f : (fg_area_x + fg_area_width) / width,
                   source ? 1.0f : (fg_area_y + fg_area_height) / height);
    }
    if (raw != nil) {
        // A small cyan tick identifies generated frames even when both views
        // look alike. The preceding draw already bound the pipeline and sampler.
        const f32 cx = width * 0.5f;
        const f32 unit = std::min(width, height) * 0.01f;
        const std::array<ScreenRectVertex, 4> tick{{
            ScreenRectVertex(cx - 2 * unit, unit, 0, 0),
            ScreenRectVertex(cx + 2 * unit, unit, 1, 0),
            ScreenRectVertex(cx - 2 * unit, 2 * unit, 0, 1),
            ScreenRectVertex(cx + 2 * unit, 2 * unit, 1, 1),
        }};
        const PresentUniforms uniforms = {
            .o_resolution = {width, height, 1.0f / width, 1.0f / height},
            .fill_color = {0.0f, 0.9f, 1.0f, 1.0f},
            .use_fill = 1,
        };
        DrawQuad((id<MTLRenderCommandEncoder>)(id)recorder, tick, finished, uniforms);
    }
    return recorder->screens;
}

id<MTLTexture> RendererMetal::MadePicture(u32 index) {
    if (fg_made[index] == nil) {
        MTLTextureDescriptor* desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                               width:fg_layout_width
                                                              height:fg_layout_height
                                                           mipmapped:NO];
        desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        if (fg_metalfx) {
            // MetalFX's interpolator writes the made frames itself.
            desc.usage |= MTLTextureUsageShaderWrite;
        }
        desc.storageMode = MTLStorageModePrivate;
        fg_made[index] = [instance.GetDevice() newTextureWithDescriptor:desc];
    }
    return fg_made[index];
}

#if AZAHAR_HAS_METALFX
void RendererMetal::PrepareFrameGenerationUpscaler() {
    // The made frame is scaled up to its area on the screen with MetalFX, like the real picture
    // can be. Without it (not supported, or refused) it is stretched with plain filtering.
    fg_upscale_tried = true;
    id<MTLDevice> device = instance.GetDevice();
    if (!MetalFXSupported(device)) {
        return;
    }
    UpscaleJob job;
    job.in_width = fg_slot_width;
    job.in_height = fg_slot_height;
    job.out_width = UpscaledSize(job.in_width, static_cast<u32>(std::lround(fg_area_width)));
    job.out_height = UpscaledSize(job.in_height, static_cast<u32>(std::lround(fg_area_height)));
    if (!EnsureUpscaleSlot(fg_upscale, job, scheduler.UsesMetal4())) {
        fg_upscale = UpscaleSlot{};
    }
}
#endif


namespace {
void SetFX(id object, NSString* key, id value) {
    @try {
        [object setValue:value forKey:key];
    } @catch (NSException* exception) {
        LOG_WARNING(Render, "MetalFX frame interpolation: {} not set ({})", key.UTF8String,
                    exception.reason.UTF8String);
    }
}

id NewFX(id descriptor, NSString* selector, id<MTLDevice> device) {
    SEL sel = NSSelectorFromString(selector);
    if (![descriptor respondsToSelector:sel]) {
        return nil;
    }
    return ((NewWithDevice)objc_msgSend)(descriptor, sel, device);
}

/// A MetalFX Metal 4 effect: `selector` is the classic one ("new...WithDevice:"), with
/// "compiler:" after it.
id NewFX4(id descriptor, NSString* selector, id<MTLDevice> device, id compiler) {
    SEL sel = NSSelectorFromString([selector stringByAppendingString:@"compiler:"]);
    if (compiler == nil || ![descriptor respondsToSelector:sel]) {
        return nil;
    }
    return ((NewWithDeviceAndCompiler)objc_msgSend)(descriptor, sel, device, compiler);
}

NSNumber* PixelFormatNumber(MTLPixelFormat format) {
    return @(static_cast<unsigned long>(format));
}
} // namespace

bool RendererMetal::PrepareMetalFX(u32 layout_width, u32 layout_height, f32 area_width,
                                   f32 area_height, f32 scale) {
    const bool same = fx_layout_width == layout_width && fx_layout_height == layout_height &&
                      fx_area_width == area_width && fx_area_height == area_height &&
                      fx_scale == scale;
    if (fx_interpolator != nil && same) {
        return true;
    }
    if (fx_failed && same) {
        return false;
    }
    fx_interpolator = nil;
    fx_scaler = nil;
    fx_scaled = {};
    fx_depth = nil;
    fx_previous_depth = nil;
    fx_depth_frame = 0;
    fx_depth_real = fx_depth_pair = false;
    fx_motion = nil;
    fx_luma = {};
    fx_luma16 = {};
    fx_flow_top_tex = nil;
    fx_flow_top_filtered = nil;
    fx_flow_coarse_tex = nil;
    fx_flow_blocks = nil;
    fx_flow_misfit = nil;
    fx_flow_changed = nil;
    fx_flow_misfit_final = nil;
    fx_flow_still_tex = nil;
    fx_misfit_valid = false;
    fx_flow_coarse_filtered = {};
    fx_flow_blocks_filtered = nil;
    fx_flow_how_tex = nil;
    fx_luma_full = {};
    fx_small_color = {};
    fx_small_has_background = false;
    fx_small_frame = {~0ULL, ~0ULL};
    fx_luma_frame = ~0ULL;
    fx_small_out = nil;
    fx_full_out = nil;
#if AZAHAR_HAS_METALFX
    fx_upscale = UpscaleSlot{};
    fx_upscale_outputs.fill(nil);
#endif
    fx_layout_width = layout_width;
    fx_layout_height = layout_height;
    fx_scale = scale;
    fx_area_width = area_width;
    fx_area_height = area_height;
    // The interpolation covers the area of the screens (the top screen alone with Top Screen
    // Only) at the chosen size, not the empty space around them.
    const u32 width = std::max(16u, static_cast<u32>(std::floor(area_width * scale)) & ~1u);
    const u32 height = std::max(16u, static_cast<u32>(std::floor(area_height * scale)) & ~1u);
    fx_width = width;
    fx_height = height;
    fx_reset = true;
    fx_failed = true;

    id<MTLDevice> device = instance.GetDevice();
    Class descriptor_class = NSClassFromString(@"MTLFXFrameInterpolatorDescriptor");
    // With the Metal 4 renderer: MetalFX's Metal 4 effects, made with its MTL4Compiler, where the
    // system says the device has them (+supportsMetal4FX:: made on a device without them, MetalFX
    // crashes). Their textures go into the lane's residency set before each encode: Metal 4 has
    // no useResource:, and an effect whose textures are not resident writes nothing.
    id compiler = scheduler.UsesMetal4() && !fx_metal4_refused ? scheduler.Metal4Compiler() : nil;
    const auto supports4 = [device](Class cls) {
        SEL sel = NSSelectorFromString(@"supportsMetal4FX:");
        return cls != Nil && [cls respondsToSelector:sel] &&
               ((BOOL(*)(id, SEL, id))objc_msgSend)(cls, sel, device);
    };
    if (compiler != nil && (!supports4(descriptor_class) ||
                            !supports4(NSClassFromString(@"MTLFXTemporalScalerDescriptor")))) {
        LOG_INFO(Render, "MetalFX frame interpolation: no Metal 4 interpolator on this device, the "
                         "classic one on its own queue");
        compiler = nil;
        fx_metal4_refused = true;
    }
    fx_metal4 = compiler != nil;
    const auto make = [&](id descriptor_object, NSString* selector) -> id {
        return fx_metal4 ? NewFX4(descriptor_object, selector, device, compiler)
                         : NewFX(descriptor_object, selector, device);
    };
    if (descriptor_class == Nil) {
        LOG_WARNING(Render, "MetalFX frame interpolation is not available on this system");
        return false;
    }

    // The depth and the motion vectors of a game are not there for a 3DS game: a flat depth and
    // no motion, so the interpolator has to find the movement in the pictures themselves.
    MTLTextureDescriptor* depth_desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
                                                           width:width
                                                          height:height
                                                       mipmapped:NO];
    depth_desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    depth_desc.storageMode = MTLStorageModePrivate;
    MTLTextureDescriptor* motion_desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG16Float
                                                           width:width
                                                          height:height
                                                       mipmapped:NO];
    motion_desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead |
                        MTLTextureUsageShaderWrite;
    motion_desc.storageMode = MTLStorageModePrivate;
    fx_depth = [device newTextureWithDescriptor:depth_desc];
    fx_motion = [device newTextureWithDescriptor:motion_desc];
    if (fx_depth == nil || fx_motion == nil) {
        return false;
    }
    {
        // On the queue the frames are made on: the Metal 4 queue (in order with what comes after
        // there), or the classic one.
        id<MTLCommandBuffer> buffer =
            fx_metal4 ? scheduler.CommandBuffer() : [instance.GetCommandQueue() commandBuffer];
        for (int i = 0; i < 2; i++) {
            MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
            pass.colorAttachments[0].texture = i == 0 ? fx_depth : fx_motion;
            pass.colorAttachments[0].loadAction = MTLLoadActionClear;
            pass.colorAttachments[0].storeAction = MTLStoreActionStore;
            pass.colorAttachments[0].clearColor =
                i == 0 ? MTLClearColorMake(0.5, 0.0, 0.0, 0.0) : MTLClearColorMake(0, 0, 0, 0);
            [[buffer renderCommandEncoderWithDescriptor:pass] endEncoding];
        }
        if (!fx_metal4) {
            [buffer commit];
            if (scheduler.UsesMetal4()) {
                [buffer waitUntilCompleted]; // Before the Metal 4 queue uses them (once)
            }
        }
    }

    MTLPixelFormat depth_format = MTLPixelFormatR32Float;
    const auto fill = [&](id descriptor_object) {
        SetFX(descriptor_object, @"inputWidth", @(width));
        SetFX(descriptor_object, @"inputHeight", @(height));
        SetFX(descriptor_object, @"outputWidth", @(width));
        SetFX(descriptor_object, @"outputHeight", @(height));
        SetFX(descriptor_object, @"colorTextureFormat", PixelFormatNumber(MTLPixelFormatBGRA8Unorm));
        SetFX(descriptor_object, @"depthTextureFormat", PixelFormatNumber(depth_format));
        SetFX(descriptor_object, @"motionTextureFormat", PixelFormatNumber(MTLPixelFormatRG16Float));
        SetFX(descriptor_object, @"outputTextureFormat",
              PixelFormatNumber(MTLPixelFormatBGRA8Unorm));
    };

    // First without a scaler; when the system refuses that, with a temporal scaler of the same
    // size in front. The depth in half precision when MetalFX takes it: half the depth it reads
    // for each made frame, and enough to tell what is in front.
    id descriptor = nil;
    id interpolator = nil;
    if (depth_layout_half_pipeline != nil) {
        depth_format = MTLPixelFormatR16Float;
        descriptor = [[descriptor_class alloc] init];
        fill(descriptor);
        interpolator = make(descriptor, @"newFrameInterpolatorWithDevice:");
        if (interpolator == nil) {
            LOG_INFO(Render, "MetalFX frame interpolation: no interpolator with half precision "
                             "depth, trying single precision");
        }
    }
    if (interpolator == nil) {
        depth_format = MTLPixelFormatR32Float;
        descriptor = [[descriptor_class alloc] init];
        fill(descriptor);
        interpolator = make(descriptor, @"newFrameInterpolatorWithDevice:");
    }
    if (interpolator != nil && depth_format != fx_depth.pixelFormat) {
        // The depth input in the format the interpolator takes, at the value of no depth.
        depth_desc.pixelFormat = depth_format;
        fx_depth = [device newTextureWithDescriptor:depth_desc];
        if (fx_depth == nil) {
            return false;
        }
        id<MTLCommandBuffer> buffer =
            fx_metal4 ? scheduler.CommandBuffer() : [instance.GetCommandQueue() commandBuffer];
        MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = fx_depth;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        pass.colorAttachments[0].clearColor = MTLClearColorMake(0.5, 0.0, 0.0, 0.0);
        [[buffer renderCommandEncoderWithDescriptor:pass] endEncoding];
        if (!fx_metal4) {
            [buffer commit];
            if (scheduler.UsesMetal4()) {
                [buffer waitUntilCompleted];
            }
        }
    }
    if (interpolator == nil) {
        LOG_INFO(Render, "MetalFX frame interpolation: no interpolator without a scaler, trying "
                         "with a temporal scaler");
        Class scaler_class = NSClassFromString(@"MTLFXTemporalScalerDescriptor");
        if (scaler_class != Nil) {
            id scaler_descriptor = [[scaler_class alloc] init];
            fill(scaler_descriptor);
            id scaler = make(scaler_descriptor, @"newTemporalScalerWithDevice:");
            if (scaler != nil) {
                SetFX(descriptor, @"scaler", scaler);
                interpolator = make(descriptor, @"newFrameInterpolatorWithDevice:");
                if (interpolator != nil) {
                    fx_scaler = scaler;
                    MTLTextureDescriptor* scaled_desc = [MTLTextureDescriptor
                        texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                     width:width
                                                    height:height
                                                 mipmapped:NO];
                    scaled_desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead |
                                        MTLTextureUsageShaderWrite;
                    scaled_desc.storageMode = MTLStorageModePrivate;
                    for (auto& texture : fx_scaled) {
                        texture = [device newTextureWithDescriptor:scaled_desc];
                    }
                }
            }
        }
    }
    if (interpolator == nil && fx_metal4) {
        // The classic interpolator on its own queue, as without the Metal 4 renderer.
        LOG_WARNING(Render, "MetalFX frame interpolation: no Metal 4 interpolator for {}x{}, using "
                            "the classic one",
                    width, height);
        fx_metal4_refused = true;
        fx_layout_width = 0; // Not the same layout, so it is made again
        return PrepareMetalFX(layout_width, layout_height, area_width, area_height, scale);
    }
    if (interpolator == nil) {
        LOG_WARNING(Render, "MetalFX frame interpolation: the system did not make an interpolator "
                            "for {}x{}", width, height);
        return false;
    }
    if (width != layout_width || height != layout_height) {
        MTLTextureDescriptor* small_desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                               width:width
                                                              height:height
                                                           mipmapped:NO];
        small_desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead |
                           MTLTextureUsageShaderWrite;
        small_desc.storageMode = MTLStorageModePrivate;
        for (auto& texture : fx_small_color) {
            texture = [device newTextureWithDescriptor:small_desc];
        }
        fx_small_out = [device newTextureWithDescriptor:small_desc];
        if (fx_small_color[0] == nil || fx_small_color[1] == nil || fx_small_out == nil) {
            return false;
        }
#if AZAHAR_HAS_METALFX
        // The made frame is scaled up to its area with MetalFX, like the one VideoToolbox
        // makes. Without it (refused) it is stretched with plain filtering.
        if (MetalFXSupported(device)) {
            UpscaleJob job;
            job.in_width = width;
            job.in_height = height;
            job.out_width = UpscaledSize(width, static_cast<u32>(std::lround(area_width)));
            job.out_height = UpscaledSize(height, static_cast<u32>(std::lround(area_height)));
            if (!EnsureUpscaleSlot(fx_upscale, job, fx_metal4)) {
                fx_upscale = UpscaleSlot{};
            }
        }
#endif
    }
    if (fx_small_out == nil) {
        MTLTextureDescriptor* full_desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                               width:width
                                                              height:height
                                                           mipmapped:NO];
        full_desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead |
                          MTLTextureUsageShaderWrite;
        full_desc.storageMode = MTLStorageModePrivate;
        fx_full_out = [device newTextureWithDescriptor:full_desc];
        if (fx_full_out == nil) {
            return false;
        }
    }
    // Alternate render targets on the same ordered Metal 4 lane. No depth copy
    // or CPU fence. Allocation failure leaves the single-depth path available.
    if (fx_metal4 && !fg_for_sixty && GetQualityOptions().frame_generation_depth &&
        made_repair_pipeline != nil) {
        depth_desc.pixelFormat = fx_depth.pixelFormat;
        fx_previous_depth = [device newTextureWithDescriptor:depth_desc];
    }
    fx_interpolator = interpolator;
    fx_failed = false;
    LOG_INFO(Render, "MetalFX frame interpolation ready for {}x{} (screen {}x{}){}{}, {} precision "
                     "depth; usages: color {}, output {}, depth {}, motion {}",
             width, height, layout_width, layout_height,
             fx_scaler != nil ? " (with a temporal scaler)" : "",
             fx_metal4 ? " on the Metal 4 queue" : "",
             fx_depth.pixelFormat == MTLPixelFormatR16Float ? "half" : "single",
             [[interpolator valueForKey:@"colorTextureUsage"] unsignedLongValue],
             [[interpolator valueForKey:@"outputTextureUsage"] unsignedLongValue],
             [[interpolator valueForKey:@"depthTextureUsage"] unsignedLongValue],
             [[interpolator valueForKey:@"motionTextureUsage"] unsignedLongValue]);
    return true;
}

void RendererMetal::EncodeMotionVectors(id<MTLCommandBuffer> buffer, id<MTLTexture> color,
                                        id<MTLTexture> previous, bool zero,
                                        const std::array<s32, 4>& covered) {
    id<MTLDevice> device = instance.GetDevice();
    if (fx_flow_expand == nil) {
        NSError* error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:[NSString stringWithUTF8String:kOpticalFlowShaders]
                                                      options:nil
                                                        error:&error];
        const auto make = [&](NSString* name) -> id<MTLComputePipelineState> {
            if (library == nil) {
                return nil;
            }
            return [device newComputePipelineStateWithFunction:[library newFunctionWithName:name]
                                                         error:&error];
        };
        fx_flow_down = make(@"flow_down");
        fx_flow_coarse = make(@"flow_coarse");
        fx_flow_refine = make(@"flow_refine");
        fx_flow_expand = make(@"flow_expand");
        fx_flow_median = make(@"flow_median");
        fx_flow_how = make(@"flow_how");
        fx_flow_down_luma = make(@"flow_down_luma");
        fx_flow_top = make(@"flow_top");
        fx_flow_in_place = make(@"flow_in_place");
        fx_flow_still_share = make(@"flow_still_share");
        if (fx_flow_still_share == nil || fx_flow_in_place == nil || fx_flow_down_luma == nil || fx_flow_top == nil ||
            fx_flow_down == nil || fx_flow_coarse == nil || fx_flow_refine == nil ||
            fx_flow_expand == nil || fx_flow_median == nil || fx_flow_how == nil) {
            LOG_ERROR(Render, "Optical flow shaders failed: {}; MetalFX gets no motion vectors",
                      error ? error.localizedDescription.UTF8String : "unknown error");
            fx_flow_expand = nil;
            fx_flow_failed = true;
            return;
        }
    }
    const u32 width = static_cast<u32>(fx_motion.width);
    const u32 height = static_cast<u32>(fx_motion.height);
    const u32 luma_width = (width + 3) / 4;
    const u32 luma_height = (height + 3) / 4;
    const u32 coarse_width = (luma_width + 3) / 4;
    const u32 coarse_height = (luma_height + 3) / 4;
    const u32 luma16_width = (luma_width + 3) / 4;
    const u32 luma16_height = (luma_height + 3) / 4;
    const u32 top_width = (luma16_width + 1) / 2;
    const u32 top_height = (luma16_height + 1) / 2;
    const u32 block_width = (width + 7) / 8;
    const u32 block_height = (height + 7) / 8;
    if (fx_flow_blocks == nil) {
        const auto make_texture = [&](MTLPixelFormat format, u32 w, u32 h) {
            MTLTextureDescriptor* desc =
                [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                                   width:w
                                                                  height:h
                                                               mipmapped:NO];
            desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
            desc.storageMode = MTLStorageModePrivate;
            return [device newTextureWithDescriptor:desc];
        };
        fx_luma[0] = make_texture(MTLPixelFormatR16Float, luma_width, luma_height);
        fx_luma[1] = make_texture(MTLPixelFormatR16Float, luma_width, luma_height);
        fx_luma_full[0] = make_texture(MTLPixelFormatR16Float, width, height);
        fx_luma_full[1] = make_texture(MTLPixelFormatR16Float, width, height);
        fx_luma16[0] = make_texture(MTLPixelFormatR16Float, luma16_width, luma16_height);
        fx_luma16[1] = make_texture(MTLPixelFormatR16Float, luma16_width, luma16_height);
        fx_flow_top_tex = make_texture(MTLPixelFormatRG16Float, top_width, top_height);
        fx_flow_top_filtered = make_texture(MTLPixelFormatRG16Float, top_width, top_height);
        fx_flow_coarse_tex = make_texture(MTLPixelFormatRG16Float, coarse_width, coarse_height);
        fx_flow_blocks = make_texture(MTLPixelFormatRG16Float, block_width, block_height);
        fx_flow_misfit = make_texture(MTLPixelFormatR16Float, block_width, block_height);
        fx_flow_changed = make_texture(MTLPixelFormatR16Float, block_width, block_height);
        fx_flow_misfit_final = make_texture(MTLPixelFormatR16Float, block_width, block_height);
        fx_flow_still_tex = make_texture(MTLPixelFormatR32Float, 1, 1);
        fx_flow_coarse_filtered[0] =
            make_texture(MTLPixelFormatRG16Float, coarse_width, coarse_height);
        fx_flow_coarse_filtered[1] =
            make_texture(MTLPixelFormatRG16Float, coarse_width, coarse_height);
        fx_flow_blocks_filtered = make_texture(MTLPixelFormatRG16Float, block_width, block_height);
        fx_flow_how_tex = make_texture(MTLPixelFormatR16Float, block_width, block_height);
        if (fx_flow_misfit == nil || fx_flow_changed == nil || fx_flow_misfit_final == nil ||
            fx_flow_still_tex == nil ||
            fx_luma[0] == nil || fx_luma[1] == nil || fx_luma_full[0] == nil ||
            fx_luma_full[1] == nil || fx_flow_how_tex == nil ||
            fx_luma16[0] == nil ||
            fx_luma16[1] == nil || fx_flow_top_tex == nil || fx_flow_top_filtered == nil ||
            fx_flow_coarse_tex == nil ||
            fx_flow_blocks == nil || fx_flow_coarse_filtered[0] == nil ||
            fx_flow_coarse_filtered[1] == nil ||
            fx_flow_blocks_filtered == nil) {
            LOG_ERROR(Render, "Optical flow textures could not be made");
            fx_flow_failed = true;
            return;
        }
        LOG_INFO(Render, "MetalFX frame interpolation gets motion vectors from an optical flow "
                         "pass ({}x{}, one vector per 8x8 pixels, a three-level search reaching "
                         "96 pixels)",
                 width, height);
    }

    const auto grid = [](id<MTLComputeCommandEncoder> encoder, u32 w, u32 h) {
        [encoder dispatchThreads:MTLSizeMake(w, h, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    };
    id<MTLComputeCommandEncoder> encoder = [buffer computeCommandEncoder];
    encoder.label = @"optical flow";
    // The part the game's motion is drawn over afterwards, for the kernels that search.
    [encoder setBytes:covered.data() length:sizeof(covered) atIndex:0];
    if (!zero) {
        // The frame before is there already when it had a flow of its own.
        const bool known = fx_luma_frame + 1 == fx_real_frame;
        fx_luma_frame = fx_real_frame;
        fx_luma_index ^= 1;
        const u32 now = fx_luma_index;
        const u32 before = fx_luma_index ^ 1;
        [encoder setComputePipelineState:fx_flow_down];
        [encoder setTexture:color atIndex:0];
        [encoder setTexture:fx_luma[now] atIndex:1];
        [encoder setTexture:fx_luma_full[now] atIndex:2];
        grid(encoder, luma_width, luma_height);
        if (!known) {
            [encoder setTexture:previous atIndex:0];
            [encoder setTexture:fx_luma[before] atIndex:1];
            [encoder setTexture:fx_luma_full[before] atIndex:2];
            grid(encoder, luma_width, luma_height);
        }

        [encoder setComputePipelineState:fx_flow_down_luma];
        [encoder setTexture:fx_luma[now] atIndex:0];
        [encoder setTexture:fx_luma16[now] atIndex:1];
        grid(encoder, luma16_width, luma16_height);
        if (!known) {
            [encoder setTexture:fx_luma[before] atIndex:0];
            [encoder setTexture:fx_luma16[before] atIndex:1];
            grid(encoder, luma16_width, luma16_height);
        }

        [encoder setComputePipelineState:fx_flow_top];
        [encoder setTexture:fx_luma16[now] atIndex:0];
        [encoder setTexture:fx_luma16[before] atIndex:1];
        [encoder setTexture:fx_flow_top_tex atIndex:2];
        grid(encoder, top_width, top_height);

        [encoder setComputePipelineState:fx_flow_median];
        [encoder setTexture:fx_flow_top_tex atIndex:0];
        [encoder setTexture:fx_flow_top_filtered atIndex:1];
        grid(encoder, top_width, top_height);

        fx_flow_coarse_index ^= 1;
        id<MTLTexture> coarse_now = fx_flow_coarse_filtered[fx_flow_coarse_index];
        id<MTLTexture> coarse_last = fx_flow_coarse_filtered[fx_flow_coarse_index ^ 1];
        [encoder setComputePipelineState:fx_flow_coarse];
        [encoder setTexture:fx_luma[now] atIndex:0];
        [encoder setTexture:fx_luma[before] atIndex:1];
        [encoder setTexture:fx_flow_top_filtered atIndex:2];
        [encoder setTexture:fx_flow_coarse_tex atIndex:3];
        [encoder setTexture:coarse_last atIndex:4];
        grid(encoder, coarse_width, coarse_height);

        // The coarse vectors, cleaned of outliers, steer the refinement.
        [encoder setComputePipelineState:fx_flow_median];
        [encoder setTexture:fx_flow_coarse_tex atIndex:0];
        [encoder setTexture:coarse_now atIndex:1];
        grid(encoder, coarse_width, coarse_height);

        [encoder setComputePipelineState:fx_flow_refine];
        [encoder setTexture:fx_luma_full[now] atIndex:0];
        [encoder setTexture:fx_luma_full[before] atIndex:1];
        [encoder setTexture:coarse_now atIndex:2];
        [encoder setTexture:fx_flow_blocks atIndex:3];
        [encoder setTexture:fx_flow_misfit atIndex:4];
        [encoder setTexture:fx_flow_changed atIndex:5];
        grid(encoder, block_width, block_height);

        [encoder setComputePipelineState:fx_flow_median];
        [encoder setTexture:fx_flow_blocks atIndex:0];
        [encoder setTexture:fx_flow_blocks_filtered atIndex:1];
        grid(encoder, block_width, block_height);

        [encoder setComputePipelineState:fx_flow_how];
        [encoder setTexture:fx_flow_blocks_filtered atIndex:0];
        [encoder setTexture:fx_flow_blocks atIndex:1];
        [encoder setTexture:fx_flow_misfit atIndex:2];
        [encoder setTexture:fx_flow_how_tex atIndex:3];
        grid(encoder, block_width, block_height);
    }
    fx_misfit_valid = !zero;
    const u32 zero_flag = zero ? 1u : 0u;
    [encoder setComputePipelineState:fx_flow_expand];
    [encoder setTexture:fx_flow_blocks_filtered atIndex:0];
    [encoder setTexture:fx_motion atIndex:1];
    [encoder setTexture:fx_luma_full[fx_luma_index] atIndex:2];
    [encoder setTexture:fx_luma_full[fx_luma_index ^ 1] atIndex:3];
    [encoder setTexture:fx_flow_how_tex atIndex:4];
    [encoder setBytes:&zero_flag length:sizeof(zero_flag) atIndex:0];
    [encoder setBytes:covered.data() length:sizeof(covered) atIndex:1];
    grid(encoder, width, height);
    [encoder endEncoding];
}

void RendererMetal::NoteFlowCost() {
    const double pause = fx_flow_budget.NoteLost(CACurrentMediaTime());
    if (pause > 0.0) {
        LOG_INFO(Render, "Frame generation: the GPU is behind, no optical flow for {:.0f} s (it "
                         "was part of the frames before the ones left out)",
                 pause);
    }
}

void RendererMetal::EncodeFlowInPlace(id<MTLCommandBuffer> buffer,
                                      const std::array<s32, 4>& covered) {
    // Content that appears or changes in place in a still picture (see flow_in_place).
    id<MTLComputeCommandEncoder> encoder = [buffer computeCommandEncoder];
    encoder.label = @"optical flow, changes in place";
    [encoder setComputePipelineState:fx_flow_still_share];
    [encoder setTexture:fx_flow_blocks atIndex:0];
    [encoder setTexture:fx_flow_still_tex atIndex:1];
    [encoder setTexture:fx_motion atIndex:2];
    [encoder setBytes:covered.data() length:sizeof(covered) atIndex:0];
    [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [encoder setComputePipelineState:fx_flow_in_place];
    [encoder setTexture:fx_flow_blocks atIndex:0];
    [encoder setTexture:fx_flow_changed atIndex:1];
    [encoder setTexture:fx_flow_misfit atIndex:2];
    [encoder setTexture:fx_flow_misfit_final atIndex:3];
    [encoder setTexture:fx_flow_still_tex atIndex:4];
    [encoder dispatchThreads:MTLSizeMake(fx_flow_blocks.width, fx_flow_blocks.height, 1)
        threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    [encoder endEncoding];
}

std::array<s32, 4> RendererMetal::GameMotionPixels() const {
    const std::array<s32, 4> none{};
    if (fx_motion == nil || game_motion_pipeline == nil || !GetQualityOptions().game_motion ||
        fx_top_screen == nullptr || fx_top_screen->motion == nil) {
        return none;
    }
    const f32 target_w = static_cast<f32>(fx_motion.width);
    const f32 target_h = static_cast<f32>(fx_motion.height);
    f32 x, y, w, h;
    Layout::DisplayOrientation orientation;
    std::array<ScreenRectVertex, 4> vertices;
    if (!TopScreenRect(fx_layout, target_w, target_h, x, y, w, h, orientation) ||
        !MakeScreenVertices(vertices, fx_top_screen->depth_texcoords, x, y, w, h, orientation)) {
        return none;
    }
    // The pixels surely drawn over, and past the edge where there is nothing beyond it.
    constexpr s32 far = 1 << 20;
    const auto start = [](f32 edge) {
        return edge <= 0.0f ? -far : static_cast<s32>(std::ceil(edge)) + 1;
    };
    const auto end = [](f32 edge, f32 size) {
        return edge >= size ? far : static_cast<s32>(std::floor(edge)) - 1;
    };
    return {start(x), start(y), end(x + w, target_w), end(y + h, target_h)};
}

const ScreenInfo* RendererMetal::FrameGenerationTopScreen(
    const Layout::FramebufferLayout& layout) const {
    // The top screen as DrawTopScreen draws it, when it is one picture (not two side by side).
    if (!layout.top_screen_enabled) {
        return nullptr;
    }
    const auto mode = layout.render_3d_mode;
    if (mode != Settings::StereoRenderOption::Off &&
        mode != Settings::StereoRenderOption::Anaglyph &&
        mode != Settings::StereoRenderOption::Interlaced &&
        mode != Settings::StereoRenderOption::ReverseInterlaced) {
        return nullptr;
    }
    const int leftside = Settings::values.swap_eyes_3d.GetValue() ? 1 : 0;
    const int eye = mode == Settings::StereoRenderOption::Off
                        ? static_cast<int>(Settings::values.mono_render_option.GetValue())
                        : leftside;
    if (eye < 0 || eye >= 2 || screen_infos[eye].texture == nil) {
        return nullptr;
    }
    return &screen_infos[eye];
}

bool RendererMetal::TopScreenRect(const Layout::FramebufferLayout& layout, f32 target_w,
                                  f32 target_h, f32& x, f32& y, f32& w, f32& h,
                                  Layout::DisplayOrientation& orientation) const {
    // The interpolator's input is the area of the layout frame generation covers, scaled to its
    // size.
    const f32 sx = target_w / std::max(fg_area_width, 1.0f);
    const f32 sy = target_h / std::max(fg_area_height, 1.0f);
    const auto& rect = layout.top_screen;
    x = (static_cast<f32>(rect.left) - fg_area_x) * sx;
    y = (static_cast<f32>(rect.top) - fg_area_y) * sy;
    w = static_cast<f32>(rect.GetWidth()) * sx;
    h = static_cast<f32>(rect.GetHeight()) * sy;
    orientation = layout.is_rotated ? Layout::DisplayOrientation::Landscape
                                    : Layout::DisplayOrientation::Portrait;
    return w > 0.0f && h > 0.0f;
}

bool RendererMetal::GameMotionCoversArea() const {
    return GameMotionCoversArea(fx_motion);
}

bool RendererMetal::GameMotionCoversArea(id<MTLTexture> target) const {
    // The game's motion of the top screen fills the whole motion input (frame generation on the
    // top screen only, or a layout with nothing else in its area): the optical flow would be
    // drawn over everywhere, so it is not needed.
    return GetQualityOptions().game_motion && game_motion_pipeline != nil &&
           TopMotionCoversArea(target);
}

bool RendererMetal::OverlayCoversArea() const {
    if (GetQualityOptions().game_motion) {
        return GameMotionCoversArea();
    }
    return !(fg_sixty && fg_for_sixty) && hud_mask_pipeline != nil &&
           TopMotionCoversArea(fx_motion);
}

bool RendererMetal::TopMotionCoversArea(id<MTLTexture> target) const {
    if (target == nil || fx_top_screen == nullptr || fx_top_screen->motion == nil) {
        return false;
    }
    const f32 target_w = static_cast<f32>(target.width);
    const f32 target_h = static_cast<f32>(target.height);
    f32 x, y, w, h;
    Layout::DisplayOrientation orientation;
    if (!TopScreenRect(fx_layout, target_w, target_h, x, y, w, h, orientation)) {
        return false;
    }
    // A few pixels of margin (the area is rounded to the scaler's sizes).
    const f32 margin_x = target_w * 0.03f;
    const f32 margin_y = target_h * 0.03f;
    return x <= margin_x && y <= margin_y && x + w >= target_w - margin_x &&
           y + h >= target_h - margin_y;
}

void RendererMetal::EncodeGameMotion(id<MTLCommandBuffer> buffer,
                                     const Layout::FramebufferLayout& layout, bool flow_ran,
                                     id<MTLTexture> color, id<MTLTexture> previous) {
    fx_game_motion_area = {};
    fx_overlay_now = false;
    const bool use_game = GetQualityOptions().game_motion;
    const bool midpoint = !(fg_sixty && fg_for_sixty);
    if (fx_motion == nil) {
        return;
    }
    const ScreenInfo* screen = fx_top_screen;
    if (screen != nullptr && screen->motion == nil) {
        screen = nullptr;
    }
    if (use_game) {
        (screen != nullptr ? fx_game_motion_with : fx_game_motion_without)++;
        if (fx_game_motion_with + fx_game_motion_without >= 300) {
            LOG_INFO(Render, "Game motion vectors: {} of the last {} interpolated frames got them",
                     fx_game_motion_with, fx_game_motion_with + fx_game_motion_without);
            fx_game_motion_with = fx_game_motion_without = 0;
        }
    }
    const bool write_motion = use_game && screen != nullptr && game_motion_pipeline != nil;
    if (!write_motion) {
        if (fx_motion_from_game && !flow_ran) {
            // Back to no motion (the optical flow writes the whole input itself).
            MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
            pass.colorAttachments[0].texture = fx_motion;
            pass.colorAttachments[0].loadAction = MTLLoadActionClear;
            pass.colorAttachments[0].storeAction = MTLStoreActionStore;
            pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0);
            [[buffer renderCommandEncoderWithDescriptor:pass] endEncoding];
        }
        fx_motion_from_game = false;
        if (!midpoint || hud_mask_pipeline == nil) {
            return;
        }
        // Even without a snapshot carrying HUD marks, a cleared mask allows the
        // two-frame check to use the optical flow and any paired game depth.
    }
    const f32 target_w = static_cast<f32>(fx_motion.width);
    const f32 target_h = static_cast<f32>(fx_motion.height);
    f32 x, y, w, h;
    Layout::DisplayOrientation orientation;
    std::array<ScreenRectVertex, 4> vertices;
    const bool draw_mask =
        screen != nullptr && TopScreenRect(layout, target_w, target_h, x, y, w, h, orientation) &&
        MakeScreenVertices(vertices, screen->depth_texcoords, x, y, w, h, orientation);
    if (!draw_mask && !midpoint) {
        return;
    }
    // The per-pixel masks of this frame go into the other of the two textures.
    fx_overlay_index ^= 1;
    __strong id<MTLTexture>& mask = fx_overlay_mask[fx_overlay_index];
    if (mask == nil || mask.width != fx_motion.width || mask.height != fx_motion.height) {
        MTLTextureDescriptor* desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG8Unorm
                                                               width:fx_motion.width
                                                              height:fx_motion.height
                                                           mipmapped:NO];
        desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        desc.storageMode = MTLStorageModePrivate;
        mask = [fx_motion.device newTextureWithDescriptor:desc];
        fx_overlay_mask_frame = {~0ULL, ~0ULL};
    }
    if (mask == nil) {
        return;
    }
    MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
    if (write_motion) {
        pass.colorAttachments[0].texture = fx_motion;
        pass.colorAttachments[0].loadAction = flow_ran ? MTLLoadActionLoad : MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0);
    }
    MTLRenderPassColorAttachmentDescriptor* hud = pass.colorAttachments[write_motion ? 1 : 0];
    hud.texture = mask;
    hud.loadAction = MTLLoadActionClear;
    hud.storeAction = MTLStoreActionStore;
    hud.clearColor = MTLClearColorMake(0, 0, 0, 0);
    id<MTLRenderCommandEncoder> encoder = [buffer renderCommandEncoderWithDescriptor:pass];
    if (encoder == nil) {
        return;
    }
    encoder.label = write_motion ? @"game motion vectors" : @"frame generation HUD mask";
    if (draw_mask) {
        // A history-only draw needs the HUD mask but has no interpolation inputs yet.
        const bool validate = write_motion && midpoint && midpoint_motion_pipeline != nil &&
                              color != nil && previous != nil;
        const PresentUniforms uniforms = {
            .o_resolution = {target_w, target_h, 1.0f / target_w, 1.0f / target_h},
            .fill_color = {std::max(x, 0.0f), std::max(y, 0.0f), std::min(x + w, target_w),
                           std::min(y + h, target_h)},
            .use_fill = fx_depth_pair ? 1 : 0,
        };
        id<MTLRenderPipelineState> motion_pipeline =
            validate ? midpoint_motion_pipeline : game_motion_pipeline;
        [encoder setRenderPipelineState:(write_motion ? motion_pipeline : hud_mask_pipeline)];
        if (validate) {
            [encoder setFragmentBytes:&uniforms length:sizeof(uniforms) atIndex:1];
            [encoder setFragmentTexture:color atIndex:1];
            [encoder setFragmentTexture:previous atIndex:2];
            [encoder setFragmentTexture:fx_depth atIndex:3];
            [encoder setFragmentTexture:fx_depth_pair ? fx_previous_depth : fx_depth atIndex:4];
        }
        [encoder setViewport:MTLViewport{0.0, 0.0, target_w, target_h, 0.0, 1.0}];
        [encoder setVertexBytes:vertices.data()
                         length:sizeof(ScreenRectVertex) * vertices.size()
                        atIndex:0];
        [encoder setVertexBytes:&uniforms length:sizeof(uniforms) atIndex:1];
        [encoder setFragmentTexture:screen->motion atIndex:0];
        [encoder drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
        if (write_motion) {
            fx_motion_from_game = true;
            fx_game_motion_area = {x / target_w, y / target_h, w / target_w, h / target_h};
        }
    }
    [encoder endEncoding];
    fx_overlay_mask_frame[fx_overlay_index] = fx_real_frame;
    fx_hud_drawn = draw_mask;
    fx_overlay_now = true;
}

bool RendererMetal::EncodeVideoToolboxMask(const Layout::FramebufferLayout& layout) {
    vt_overlay_now = false;
    if (made_overlay_pipeline == nil || made_overlay_alpha_pipeline == nil ||
        game_motion_pipeline == nil || fg_slot_width == 0 || fg_slot_height == 0) {
        return false;
    }
    id<MTLDevice> device = instance.GetDevice();
    const auto make = [&](__strong id<MTLTexture>& texture, MTLPixelFormat format) {
        if (texture != nil && texture.width == fg_slot_width && texture.height == fg_slot_height &&
            texture.pixelFormat == format) {
            return true;
        }
        MTLTextureDescriptor* desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                               width:fg_slot_width
                                                              height:fg_slot_height
                                                           mipmapped:NO];
        desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        desc.storageMode = MTLStorageModePrivate;
        texture = [device newTextureWithDescriptor:desc];
        vt_overlay_mask_frame = {~0ULL, ~0ULL};
        return texture != nil;
    };
    // The mask covers the top screen only where the game's motion covers the whole area, as with
    // MetalFX: elsewhere (a bottom screen in the area) it would know nothing of the 2D.
    if (!make(vt_motion, MTLPixelFormatRG16Float) || !GameMotionCoversArea(vt_motion)) {
        return false;
    }
    const ScreenInfo* screen = fx_top_screen;
    const f32 target_w = static_cast<f32>(vt_motion.width);
    const f32 target_h = static_cast<f32>(vt_motion.height);
    f32 x, y, w, h;
    Layout::DisplayOrientation orientation;
    std::array<ScreenRectVertex, 4> vertices;
    if (!TopScreenRect(layout, target_w, target_h, x, y, w, h, orientation) ||
        !MakeScreenVertices(vertices, screen->depth_texcoords, x, y, w, h, orientation)) {
        return false;
    }
    // This frame's mask goes into the other of the two.
    const u32 index = vt_overlay_index ^ 1;
    if (!make(vt_overlay_mask[index], MTLPixelFormatRG8Unorm)) {
        return false;
    }
    vt_overlay_index = index;
    scheduler.EndEncoding();
    MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = vt_motion;
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0);
    pass.colorAttachments[1].texture = vt_overlay_mask[index];
    pass.colorAttachments[1].loadAction = MTLLoadActionClear;
    pass.colorAttachments[1].storeAction = MTLStoreActionStore;
    pass.colorAttachments[1].clearColor = MTLClearColorMake(0, 0, 0, 0);
    id<MTLRenderCommandEncoder> encoder =
        [scheduler.CommandBuffer() renderCommandEncoderWithDescriptor:pass];
    encoder.label = @"frame generation 2D mask (VideoToolbox)";
    const PresentUniforms uniforms = {
        .o_resolution = {target_w, target_h, 1.0f / target_w, 1.0f / target_h},
    };
    [encoder setRenderPipelineState:game_motion_pipeline];
    [encoder setViewport:MTLViewport{0.0, 0.0, target_w, target_h, 0.0, 1.0}];
    [encoder setVertexBytes:vertices.data()
                     length:sizeof(ScreenRectVertex) * vertices.size()
                    atIndex:0];
    [encoder setVertexBytes:&uniforms length:sizeof(uniforms) atIndex:1];
    [encoder setFragmentTexture:screen->motion atIndex:0];
    [encoder drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
    [encoder endEncoding];
    vt_overlay_mask_frame[index] = fx_real_frame;
    vt_overlay_now = true;
    return true;
}

id<MTLTexture> RendererMetal::EncodeVideoToolboxOverlayAlpha() {
    if (!vt_overlay_now) {
        return nil;
    }
    id<MTLTexture> mask_now = vt_overlay_mask[vt_overlay_index];
    id<MTLTexture> mask_before = vt_overlay_mask[vt_overlay_index ^ 1];
    const bool before_valid =
        mask_before != nil && vt_overlay_mask_frame[vt_overlay_index ^ 1] + 1 == fx_real_frame;
    // A texture of its own for each made frame that may still be on its way to the screen.
    vt_overlay_alpha_index = (vt_overlay_alpha_index + 1) % vt_overlay_alpha.size();
    __strong id<MTLTexture>& alpha_texture = vt_overlay_alpha[vt_overlay_alpha_index];
    if (alpha_texture == nil || alpha_texture.width != mask_now.width ||
        alpha_texture.height != mask_now.height) {
        MTLTextureDescriptor* desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm
                                                               width:mask_now.width
                                                              height:mask_now.height
                                                           mipmapped:NO];
        desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        desc.storageMode = MTLStorageModePrivate;
        alpha_texture = [mask_now.device newTextureWithDescriptor:desc];
    }
    if (alpha_texture == nil) {
        return nil;
    }
    // As for MetalFX (RenderGenerated): the masks of the real frames on either side, spread
    // along the motion, where VideoToolbox too moves 2D beside itself.
    const f32 mask_w = static_cast<f32>(mask_now.width);
    const f32 mask_h = static_cast<f32>(mask_now.height);
    scheduler.EndEncoding();
    MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = alpha_texture;
    pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> alpha =
        [scheduler.CommandBuffer() renderCommandEncoderWithDescriptor:pass];
    alpha.label = @"frame generation 2D mask alpha (VideoToolbox)";
    const std::array<ScreenRectVertex, 4> vertices{{
        ScreenRectVertex(0.0f, 0.0f, 0.0f, 0.0f),
        ScreenRectVertex(mask_w, 0.0f, 1.0f, 0.0f),
        ScreenRectVertex(0.0f, mask_h, 0.0f, 1.0f),
        ScreenRectVertex(mask_w, mask_h, 1.0f, 1.0f),
    }};
    const PresentUniforms uniforms = {
        .o_resolution = {mask_w, mask_h, 1.0f / mask_w, 1.0f / mask_h},
        .use_fill = before_valid ? 1 : 0,
    };
    [alpha setRenderPipelineState:made_overlay_alpha_pipeline];
    [alpha setViewport:MTLViewport{0.0, 0.0, mask_w, mask_h, 0.0, 1.0}];
    [alpha setVertexBytes:vertices.data()
                   length:sizeof(ScreenRectVertex) * vertices.size()
                  atIndex:0];
    [alpha setVertexBytes:&uniforms length:sizeof(uniforms) atIndex:1];
    [alpha setFragmentBytes:&uniforms length:sizeof(uniforms) atIndex:1];
    [alpha setFragmentTexture:mask_now atIndex:0];
    [alpha setFragmentTexture:before_valid ? mask_before : mask_now atIndex:1];
    [alpha setFragmentTexture:vt_motion atIndex:2];
    [alpha setFragmentTexture:mask_now atIndex:3]; // Not looked at (no cuts found, effect is 0)
    [alpha setFragmentTexture:mask_now atIndex:4]; // Nor this one (not checked, sharpness is 0)
    [alpha drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
    [alpha endEncoding];
    return alpha_texture;
}

id<MTLTexture> RendererMetal::EncodeMadeCheck(id<MTLCommandBuffer> buffer, id<MTLTexture> now,
                                              id<MTLTexture> before, id<MTLTexture> made,
                                              id<MTLTexture> mask_now,
                                              id<MTLTexture> mask_before) {
    if (made_check_pipeline == nil || made_spread_pipeline == nil || now == nil || before == nil ||
        made == nil || mask_now == nil || fx_motion == nil) {
        return nil;
    }
    const NSUInteger width = (mask_now.width + 3) / 4;
    const NSUInteger height = (mask_now.height + 3) / 4;
    const auto make = [&](__strong id<MTLTexture>& texture, MTLPixelFormat format) {
        if (texture == nil || texture.width != width || texture.height != height ||
            texture.pixelFormat != format) {
            MTLTextureDescriptor* desc =
                [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                                   width:width
                                                                  height:height
                                                               mipmapped:NO];
            desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
            desc.storageMode = MTLStorageModePrivate;
            texture = [mask_now.device newTextureWithDescriptor:desc];
        }
        return texture != nil;
    };
    // Keep the format across missing depth pairs. 60-to-120 and devices
    // without paired depth keep the compact check texture.
    const bool proposals = fx_previous_depth != nil && made_repair_alpha_pipeline != nil &&
                           made_check_motion_pipeline != nil &&
                           make(fx_check, MTLPixelFormatRGBA16Float);
    if ((!proposals && !make(fx_check, MTLPixelFormatRG8Unorm)) ||
        !make(fx_misplaced, MTLPixelFormatR8Unorm)) {
        return nil;
    }
    const f32 w = static_cast<f32>(width);
    const f32 h = static_cast<f32>(height);
    const std::array<ScreenRectVertex, 4> vertices{{
        ScreenRectVertex(0.0f, 0.0f, 0.0f, 0.0f),
        ScreenRectVertex(w, 0.0f, 1.0f, 0.0f),
        ScreenRectVertex(0.0f, h, 0.0f, 1.0f),
        ScreenRectVertex(w, h, 1.0f, 1.0f),
    }};
    const PresentUniforms uniforms = {
        .o_resolution = {w, h, 1.0f / w, 1.0f / h},
        .fill_color = {static_cast<f32>(mask_now.width), static_cast<f32>(mask_now.height), 0.0f,
                       0.0f},
        .use_fill = mask_before != nil ? 1 : 0,
        .effect = fg_sixty && fg_for_sixty ? 0 : (fx_depth_pair ? 2 : 1),
        .sharpness = proposals && fx_motion_from_game ? 1 : 0,
    };
    const auto open = [&](id<MTLTexture> target, id<MTLRenderPipelineState> pipeline) {
        MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = target;
        pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> encoder = [buffer renderCommandEncoderWithDescriptor:pass];
        encoder.label = @"frame generation check";
        [encoder setRenderPipelineState:pipeline];
        [encoder setViewport:MTLViewport{0.0, 0.0, w, h, 0.0, 1.0}];
        [encoder setVertexBytes:vertices.data()
                         length:sizeof(ScreenRectVertex) * vertices.size()
                        atIndex:0];
        [encoder setVertexBytes:&uniforms length:sizeof(uniforms) atIndex:1];
        [encoder setFragmentBytes:&uniforms length:sizeof(uniforms) atIndex:1];
        return encoder;
    };
    id<MTLRenderCommandEncoder> check =
        open(fx_check, proposals ? made_check_motion_pipeline : made_check_pipeline);
    [check setFragmentTexture:now atIndex:0];
    [check setFragmentTexture:before atIndex:1];
    [check setFragmentTexture:made atIndex:2];
    [check setFragmentTexture:fx_motion atIndex:3];
    [check setFragmentTexture:mask_now atIndex:4];
    [check setFragmentTexture:mask_before != nil ? mask_before : mask_now atIndex:5];
    [check setFragmentTexture:fx_depth atIndex:6];
    [check setFragmentTexture:fx_depth_pair ? fx_previous_depth : fx_depth atIndex:7];
    [check drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
    [check endEncoding];
    id<MTLRenderCommandEncoder> spread = open(fx_misplaced, made_spread_pipeline);
    [spread setFragmentTexture:fx_check atIndex:0];
    [spread drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
    [spread endEncoding];
    return fx_misplaced;
}

void RendererMetal::EncodeFrameGenerationDepth(const Layout::FramebufferLayout& layout) {
    if (fx_depth == nil) {
        return;
    }
    const bool wanted = GetQualityOptions().frame_generation_depth && depth_layout_pipeline != nil;
    const ScreenInfo* top = FrameGenerationTopScreen(layout);
    const ScreenInfo* screen = wanted && top != nullptr && top->depth != nil ? top : nullptr;
    if (wanted) {
        g_depth_asked_at.store(CACurrentMediaTime(), std::memory_order_relaxed);
        (screen != nullptr ? fx_depth_with : fx_depth_without)++;
        if (fx_depth_with + fx_depth_without >= 300) {
            LOG_INFO(Render, "Frame generation depth: {} of the last {} interpolated frames had the "
                             "game's depth",
                     fx_depth_with, fx_depth_with + fx_depth_without);
            fx_depth_with = fx_depth_without = 0;
        }
    }
    const bool consecutive = !fx_reset && fx_depth_frame != 0 &&
                             fx_depth_frame + 1 == fx_real_frame;
    fx_depth_pair = false;
    fx_depth_frame = 0;
    if (screen != nullptr && fx_previous_depth != nil) {
        id<MTLTexture> prior = fx_depth;
        fx_depth = fx_previous_depth;
        fx_previous_depth = prior;
    }
    if (screen == nullptr && !fx_depth_real) {
        return; // Already one value everywhere
    }

    scheduler.EndEncoding();
    MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = fx_depth;
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    // Around the top screen (borders, the bottom screen): as far as it gets. Without the game's
    // depth: the one value MetalFX got before.
    // MetalFX takes nearer as larger (with nearer as smaller it put the wall behind Link in front
    // of him, and tore his outline as the camera turned). Around the top screen (the gap, a strip
    // of the bottom screen) as near as it gets, 1: with it far, MetalFX swept that still border
    // along with the game's motion next to it, into the edge of the game's picture.
    pass.colorAttachments[0].clearColor = MTLClearColorMake(screen != nullptr ? 1.0 : 0.5, 0, 0, 0);
    id<MTLRenderCommandEncoder> encoder =
        [scheduler.CommandBuffer() renderCommandEncoderWithDescriptor:pass];
    encoder.label = @"frame generation depth";
    fx_depth_real = screen != nullptr;
    if (screen != nullptr) {
        // The interpolator's input is the area of the layout frame generation covers, scaled to
        // its size.
        const f32 target_w = static_cast<f32>(fx_depth.width);
        const f32 target_h = static_cast<f32>(fx_depth.height);
        const f32 sx = target_w / std::max(fg_area_width, 1.0f);
        const f32 sy = target_h / std::max(fg_area_height, 1.0f);
        const auto& rect = layout.top_screen;
        const f32 x = (static_cast<f32>(rect.left) - fg_area_x) * sx;
        const f32 y = (static_cast<f32>(rect.top) - fg_area_y) * sy;
        const f32 w = static_cast<f32>(rect.GetWidth()) * sx;
        const f32 h = static_cast<f32>(rect.GetHeight()) * sy;
        const auto orientation = layout.is_rotated ? Layout::DisplayOrientation::Landscape
                                                   : Layout::DisplayOrientation::Portrait;
        std::array<ScreenRectVertex, 4> vertices;
        if (MakeScreenVertices(vertices, screen->depth_texcoords, x, y, w, h, orientation)) {
            // Pair consecutive display-transfer snapshots. Optical flow has its
            // own vectors even when a snapshot lacks game motion.
            if (encoder != nil && fx_previous_depth != nil && screen->picture != 0) {
                fx_depth_frame = fx_real_frame;
                fx_depth_pair = consecutive;
            }
            // The depth of layers drawn over the picture without writing depth (a fairy), kept
            // in the motion of the same picture (MetalFSConfig::motion_output 3).
            const bool layers = screen->motion != nil &&
                                screen->motion.width == screen->depth.width &&
                                screen->motion.height == screen->depth.height &&
                                screen->motion.pixelFormat == MTLPixelFormatRGBA16Float;
            const PresentUniforms uniforms = {
                .o_resolution = {target_w, target_h, 1.0f / target_w, 1.0f / target_h},
                .fill_color = {layers ? 1.0f : 0.0f, 0.0f, 0.0f, 0.0f},
                // Turned around unless the game's nearer is already larger.
                .use_fill = screen->depth_reversed ? 0 : 1,
            };
            [encoder setRenderPipelineState:fx_depth.pixelFormat == MTLPixelFormatR16Float
                                                ? depth_layout_half_pipeline
                                                : depth_layout_pipeline];
            [encoder setViewport:MTLViewport{0.0, 0.0, target_w, target_h, 0.0, 1.0}];
            [encoder setVertexBytes:vertices.data()
                             length:sizeof(ScreenRectVertex) * vertices.size()
                            atIndex:0];
            [encoder setVertexBytes:&uniforms length:sizeof(uniforms) atIndex:1];
            [encoder setFragmentBytes:&uniforms length:sizeof(uniforms) atIndex:1];
            [encoder setFragmentTexture:screen->depth atIndex:0];
            [encoder setFragmentTexture:layers ? screen->motion : screen->depth atIndex:1];
            [encoder drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
        }
    }
    [encoder endEncoding];
}

bool RendererMetal::TemporalUpscaling() {
#if AZAHAR_HAS_METALFX
    return g_upscaler_mode.load(std::memory_order_relaxed) ==
               static_cast<int>(UpscalerMode::Temporal) &&
           UpscalingActive();
#else
    return false;
#endif
}

f32 RendererMetal::TemporalMaxScale() {
    if (taa_max_scale > 0.0f) {
        return taa_max_scale;
    }
    // +[MTLFXTemporalScalerDescriptor supportedInputContentMaxScaleForDevice:] (iOS 17); 2 where
    // it cannot be asked (what every device with MetalFX takes).
    taa_max_scale = 2.0f;
    Class descriptor_class = NSClassFromString(@"MTLFXTemporalScalerDescriptor");
    SEL query = NSSelectorFromString(@"supportedInputContentMaxScaleForDevice:");
    if (descriptor_class != Nil && [descriptor_class respondsToSelector:query]) {
        const f32 scale = ((float (*)(id, SEL, id))objc_msgSend)(descriptor_class, query,
                                                                  instance.GetDevice());
        if (scale >= 1.0f) {
            taa_max_scale = scale;
        }
    }
    LOG_INFO(Render, "MetalFX temporal upscaling: up to {:.2f}x on this device", taa_max_scale);
    return taa_max_scale;
}

namespace {
/// Texture coordinates of a picture that is only the part these showed of the one before (its
/// directions stay: the screens are stored turned, maybe flipped).
Common::Rectangle<f32> WholePicture(const Common::Rectangle<f32>& t) {
    return Common::Rectangle<f32>(t.left <= t.right ? 0.0f : 1.0f, t.top <= t.bottom ? 0.0f : 1.0f,
                                  t.left <= t.right ? 1.0f : 0.0f, t.top <= t.bottom ? 1.0f : 0.0f);
}

/// Makes what `made` asks for (its sizes and format). Runs on a background thread: making MetalFX's
/// temporal scaler took over 200 ms, and with the two pipelines a quarter of a second, in which the
/// game stood still at its first 3D picture (Mario Kart 7). `compiler` is the Metal 4 renderer's
/// MTL4Compiler, nil with the classic one.
void MakeTemporalAA(TemporalAA& made, id<MTLDevice> device, id compiler, id<MTLLibrary> library) {
    Class descriptor_class = NSClassFromString(@"MTLFXTemporalScalerDescriptor");
    if (descriptor_class == Nil) {
        LOG_WARNING(Render, "Temporal anti-aliasing: MetalFX temporal scaling is not available");
        return;
    }
    const auto start = std::chrono::steady_clock::now();
    const auto make = [&](bool reactive) -> id {
        id descriptor = [[descriptor_class alloc] init];
        SetFX(descriptor, @"inputWidth", @(made.width));
        SetFX(descriptor, @"inputHeight", @(made.height));
        SetFX(descriptor, @"outputWidth", @(made.out_width));
        SetFX(descriptor, @"outputHeight", @(made.out_height));
        SetFX(descriptor, @"colorTextureFormat", PixelFormatNumber(made.format));
        SetFX(descriptor, @"depthTextureFormat", PixelFormatNumber(MTLPixelFormatR32Float));
        SetFX(descriptor, @"motionTextureFormat", PixelFormatNumber(MTLPixelFormatRG16Float));
        SetFX(descriptor, @"outputTextureFormat", PixelFormatNumber(made.format));
        if (reactive) {
            SetFX(descriptor, @"reactiveMaskTextureEnabled", @YES);
            SetFX(descriptor, @"reactiveMaskTextureFormat",
                  PixelFormatNumber(MTLPixelFormatR8Unorm));
        }
        // With Metal 4 MetalFX's Metal 4 temporal scaler, encoded into the lane's command buffer.
        if (compiler != nil) {
            return NewFX4(descriptor, @"newTemporalScalerWithDevice:", device, compiler);
        }
        return NewFX(descriptor, @"newTemporalScalerWithDevice:", device);
    };
    // With the 2D mask as the reactive mask where the system has one (text and HUDs take no
    // history), else without.
    id probe = [[descriptor_class alloc] init];
    made.reactive =
        [probe respondsToSelector:NSSelectorFromString(@"setReactiveMaskTextureEnabled:")];
    id scaler = made.reactive ? make(true) : nil;
    if (scaler == nil) {
        made.reactive = false;
        scaler = make(false);
    }
    if (scaler == nil) {
        LOG_WARNING(Render, "Temporal anti-aliasing: the system made no temporal scaler for {}x{} "
                            "to {}x{}",
                    made.width, made.height, made.out_width, made.out_height);
        return;
    }
    const auto usage_of = [&](NSString* key) -> MTLTextureUsage {
        @try {
            return static_cast<MTLTextureUsage>([[scaler valueForKey:key] unsignedLongValue]);
        } @catch (NSException*) {
            return MTLTextureUsageShaderRead;
        }
    };
    // The output (and what is sharpened into it) at the output's size, the depth, motion and 2D
    // mask at the picture's.
    const auto texture = [&](MTLPixelFormat format, MTLTextureUsage usage, bool output = false) {
        MTLTextureDescriptor* desc = [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:format
                                         width:output ? made.out_width : made.width
                                        height:output ? made.out_height : made.height
                                     mipmapped:NO];
        desc.usage = usage | MTLTextureUsageShaderRead;
        desc.storageMode = MTLStorageModePrivate;
        return [device newTextureWithDescriptor:desc];
    };
    made.output =
        texture(made.format, usage_of(@"outputTextureUsage") | MTLTextureUsageRenderTarget, true);
    made.resolved = texture(made.format, usage_of(@"outputTextureUsage"), true);
    made.depth = texture(MTLPixelFormatR32Float,
                         usage_of(@"depthTextureUsage") | MTLTextureUsageRenderTarget);
    made.motion = texture(MTLPixelFormatRG16Float,
                          usage_of(@"motionTextureUsage") | MTLTextureUsageRenderTarget);
    made.mask = texture(MTLPixelFormatR8Unorm, MTLTextureUsageRenderTarget);
    if (made.part) {
        made.picture =
            texture(made.format, usage_of(@"colorTextureUsage") | MTLTextureUsageRenderTarget);
    }
    if (made.output == nil || made.resolved == nil || made.depth == nil || made.motion == nil ||
        made.mask == nil || (made.part && made.picture == nil)) {
        return;
    }
    // The pass that makes the scaler's inputs.
    {
        MTLRenderPipelineDescriptor* desc = [MTLRenderPipelineDescriptor new];
        desc.vertexFunction = [library newFunctionWithName:@"present_vs"];
        desc.fragmentFunction =
            [library newFunctionWithName:made.part ? @"taa_inputs_picture_fs" : @"taa_inputs_fs"];
        desc.colorAttachments[0].pixelFormat = MTLPixelFormatRG16Float;
        desc.colorAttachments[1].pixelFormat = MTLPixelFormatR8Unorm;
        desc.colorAttachments[2].pixelFormat = MTLPixelFormatR32Float;
        if (made.part) {
            desc.colorAttachments[3].pixelFormat = made.format;
        }
        NSError* error = nil;
        if (desc.vertexFunction != nil && desc.fragmentFunction != nil) {
            made.inputs = [device newRenderPipelineStateWithDescriptor:desc error:&error];
        }
        if (made.inputs == nil) {
            LOG_WARNING(Render, "Temporal anti-aliasing: no pipeline for its inputs ({})",
                        error ? error.localizedDescription.UTF8String : "no shader");
            return;
        }
    }
    // The passes after the scaler (sharpening, the 2D over it). ApplyTemporalAA makes them itself
    // when they are missing here.
    const auto pipeline = [&](NSString* function) -> id<MTLRenderPipelineState> {
        MTLRenderPipelineDescriptor* desc = [MTLRenderPipelineDescriptor new];
        desc.vertexFunction = [library newFunctionWithName:@"present_vs"];
        desc.fragmentFunction = [library newFunctionWithName:function];
        desc.colorAttachments[0].pixelFormat = made.format;
        if (desc.vertexFunction == nil || desc.fragmentFunction == nil) {
            return nil;
        }
        return [device newRenderPipelineStateWithDescriptor:desc error:nil];
    };
    made.sharpen = pipeline(@"taa_sharpen_fs");
    made.overlay = pipeline(@"taa_overlay_fs");
    made.scaler = scaler;
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    if (made.out_width != made.width || made.out_height != made.height) {
        LOG_INFO(Render,
                 "MetalFX temporal upscaling ready: {}x{} to {}x{} ({} reactive mask), made in "
                 "{:.0f} ms in the background",
                 made.width, made.height, made.out_width, made.out_height,
                 made.reactive ? "with the 2D mask as its" : "without a", ms);
    } else {
        LOG_INFO(Render,
                 "Temporal anti-aliasing ready for {}x{} ({} reactive mask), made in {:.0f} ms in "
                 "the background",
                 made.width, made.height, made.reactive ? "with the 2D mask as its" : "without a",
                 ms);
    }
}
} // Anonymous namespace

RendererMetal::TemporalAAState RendererMetal::CreateTemporalAA(id<MTLTexture> color,
                                                               const PicturePart& part,
                                                               u32 out_width, u32 out_height) {
    const u32 width = part.width;
    const u32 height = part.height;
    if (taa_making != nullptr && taa_making->done.load(std::memory_order_acquire)) {
        const std::shared_ptr<TemporalAA> made = std::exchange(taa_making, nullptr);
        // One made for a size that is not wanted any more (the device was turned meanwhile) goes.
        if (made->width == width && made->height == height && made->part == !part.whole &&
            made->out_width == out_width && made->out_height == out_height &&
            made->format == color.pixelFormat) {
            if (made->scaler == nil) {
                return TemporalAAState::Failed;
            }
            taa_scaler = made->scaler;
            taa_reactive = made->reactive;
            taa_output = made->output;
            taa_outputs.clear();
            taa_resolved = made->resolved;
            taa_depth = made->depth;
            taa_motion = made->motion;
            taa_mask = made->mask;
            taa_picture = made->picture;
            taa_inputs_pipeline = made->inputs;
            if (made->sharpen != nil) {
                taa_sharpen_pipeline = made->sharpen;
                taa_sharpen_format = made->format;
            }
            if (made->overlay != nil) {
                taa_overlay_pipeline = made->overlay;
                taa_overlay_format = made->format;
            }
            return TemporalAAState::Ready;
        }
    }
    if (taa_making == nullptr) {
        // What was made for another size goes first: its output must not be shown again.
        taa_scaler = nil;
        taa_output = taa_resolved = taa_depth = taa_motion = taa_mask = taa_picture = nil;
        taa_outputs.clear();
        const auto job = std::make_shared<TemporalAA>();
        job->width = width;
        job->height = height;
        job->part = !part.whole;
        job->out_width = out_width;
        job->out_height = out_height;
        job->format = color.pixelFormat;
        taa_making = job;
        // Nothing of the renderer goes along: it may be gone before this is done.
        id<MTLDevice> device = instance.GetDevice();
        id compiler = scheduler.Metal4Compiler();
        id<MTLLibrary> library = present_library;
        dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
          @autoreleasepool {
              MakeTemporalAA(*job, device, compiler, library);
          }
          job->done.store(true, std::memory_order_release);
        });
    }
    return TemporalAAState::Making;
}

void RendererMetal::ApplyTemporalAA() {
    const QualityOptions& options = GetQualityOptions();
    ScreenInfo& screen = screen_infos[0];
    // The color buffer the top screen's picture is drawn in is learned at its copies (the
    // rasterizer, by the framebuffers they go to, SetScreenAddresses): frames of the game's
    // motion end when it is copied out, and the jitter goes to it (not to the bottom screen's).
    if (!rasterizer.CollectMotion()) {
        rasterizer.ClearJitterTargets();
    }
    if (!options.temporal_aa || !options.game_motion || !options.temporal_jitter) {
        taa_reset = true;
        taa_failed = false;
        taa_upscaled = false;
        rasterizer.PauseJitter(false); // The jitter test alone (Diagnostics) keeps it
        return;
    }
    id<MTLTexture> color = screen.texture;
    if (color == nil) {
        return;
    }
    // Without the game's depth and motion of this picture (a 2D scene: a transition, a cut
    // scene, a menu) there is nothing to anti-alias, and the picture must be shown as it is. It
    // must never fall back on the output of an earlier picture: that is the last 3D frame, shown
    // frozen over whatever the game draws now.
    const bool has_inputs = screen.picture != 0 && screen.depth != nil && screen.motion != nil &&
                            game_motion_pipeline != nil && depth_layout_pipeline != nil;
    const int taa_state_now = has_inputs ? 1 : 0;
    if (taa_state_now != taa_state_logged) {
        LOG_INFO(Render,
                 "Temporal anti-aliasing {}: picture {}, depth {}, motion {}",
                 has_inputs ? "applied" : "skipped (no depth or motion of this picture)",
                 screen.picture, screen.depth != nil ? "yes" : "no",
                 screen.motion != nil ? "yes" : "no");
        taa_state_logged = taa_state_now;
    }
    if (!has_inputs) {
        // As it is, and the history starts over once they are back. The pictures after it get
        // no jitter until then (nothing would take it out).
        taa_reset = true;
        taa_skipped++;
        rasterizer.PauseJitter(true);
        return;
    }
    // The same picture shown again (no new frame of the top screen's 3D, maybe of the bottom
    // screen's): the output made from it.
    const u64 frame = screen.picture;
    // (A picture copied out again, to another framebuffer shown after it, is the same one: once
    // more through the scaler it showed two outputs in turn, a shimmer over the whole picture.)
    if (frame == taa_frame && taa_output != nil) {
        screen.texture = taa_output;
        if (taa_picture != nil) {
            screen.texcoords = WholePicture(screen.texcoords);
        }
        return;
    }
    // Only the part of the picture that is shown goes through the scaler: Mario Kart 7 draws
    // 256x416 and shows 240x400 of it, a tenth less to make, sharpen and store.
    const PicturePart part =
        ShownPart(screen.texcoords, static_cast<u32>(color.width), static_cast<u32>(color.height));
    // MetalFX Temporal upscaling: the output at the size the top screen is shown at (as the
    // last frame's layout had it, and no larger than the Scale setting and MetalFX allow).
    // Otherwise anti-aliasing at the picture's own size.
    u32 out_w = part.width;
    u32 out_h = part.height;
    if (TemporalUpscaling() && taa_shown[0] >= 1.0f && taa_shown[1] >= 1.0f) {
        const auto& tc = screen.texcoords;
        const f32 span_u = part.whole ? std::abs(tc.bottom - tc.top) : 1.0f;
        const f32 span_v = part.whole ? std::abs(tc.right - tc.left) : 1.0f;
        if (span_u > 0.0f && span_v > 0.0f) {
            const f32 max_scale = TemporalMaxScale();
            const auto size = [&](u32 in, f32 span, f32 shown) {
                // What is shown (texcoords) to its size on the display, the whole with it.
                const u32 seen = static_cast<u32>(std::lround(static_cast<f32>(in) * span));
                const f32 scale =
                    static_cast<f32>(UpscaledSize(seen, static_cast<u32>(std::lround(shown)))) /
                    std::max(static_cast<f32>(seen), 1.0f);
                return static_cast<u32>(
                    std::lround(static_cast<f32>(in) * std::clamp(scale, 1.0f, max_scale)));
            };
            out_w = size(out_w, span_u, taa_shown[0]);
            out_h = size(out_h, span_v, taa_shown[1]);
        }
    }
    if (taa_output == nil || taa_output.width != out_w || taa_output.height != out_h ||
        taa_depth.width != part.width || taa_depth.height != part.height ||
        (taa_picture == nil) != part.whole || taa_output.pixelFormat != color.pixelFormat) {
        // A size that could not be made is not tried again every frame; another one is.
        if (taa_failed && taa_tried[0] == out_w && taa_tried[1] == out_h) {
            rasterizer.PauseJitter(true);
            return;
        }
        const TemporalAAState state = CreateTemporalAA(color, part, out_w, out_h);
        if (state == TemporalAAState::Making) {
            // The game goes on meanwhile: its picture is shown as it is (upscaled the spatial
            // way, with MetalFX Temporal), and drawn without the jitter nothing takes out yet.
            taa_reset = true;
            taa_upscaled = false;
            taa_skipped++;
            rasterizer.PauseJitter(true);
            return;
        }
        taa_tried = {out_w, out_h};
        if (state == TemporalAAState::Failed) {
            taa_failed = true;
            rasterizer.PauseJitter(true);
            return;
        }
        taa_failed = false;
        taa_reset = true;
    }
    taa_output = NextOutput(taa_outputs, taa_output);
    taa_upscaled = out_w != part.width || out_h != part.height;
    const f32 out_width = static_cast<f32>(out_w);
    const f32 out_height = static_cast<f32>(out_h);
    rasterizer.PauseJitter(false);

    // The game's depth and motion laid out like the picture. Its texture coordinates and those
    // of the depth (and motion) map the same quad on the screen (MakeScreenVertices: u from
    // top/bottom, v from left/right), so a point of the picture is at the same share of the
    // depth's part.
    const auto& t = screen.texcoords;
    const auto& d = screen.depth_texcoords;
    if (t.bottom == t.top || t.right == t.left) {
        return;
    }
    const f32 su = (d.bottom - d.top) / (t.bottom - t.top);
    const f32 sv = (d.right - d.left) / (t.right - t.left);
    const auto depth_uv = [&](f32 u, f32 v) {
        return std::array<f32, 2>{d.top + (u - t.top) * su, d.left + (v - t.left) * sv};
    };
    const f32 width = static_cast<f32>(color.width);
    const f32 height = static_cast<f32>(color.height);
    // The corners of the part in the whole picture.
    const f32 u0 = static_cast<f32>(part.x) / width;
    const f32 v0 = static_cast<f32>(part.y) / height;
    const f32 u1 = static_cast<f32>(part.x + part.width) / width;
    const f32 v1 = static_cast<f32>(part.y + part.height) / height;
    const auto uv00 = depth_uv(u0, v0);
    const auto uv10 = depth_uv(u1, v0);
    const auto uv01 = depth_uv(u0, v1);
    const auto uv11 = depth_uv(u1, v1);
    const f32 part_width = static_cast<f32>(part.width);
    const f32 part_height = static_cast<f32>(part.height);
    const std::array<ScreenRectVertex, 4> vertices{{
        ScreenRectVertex(0.0f, 0.0f, uv00[0], uv00[1]),
        ScreenRectVertex(part_width, 0.0f, uv10[0], uv10[1]),
        ScreenRectVertex(0.0f, part_height, uv01[0], uv01[1]),
        ScreenRectVertex(part_width, part_height, uv11[0], uv11[1]),
    }};
    scheduler.EndEncoding();
    id<MTLCommandBuffer> buffer = scheduler.CommandBuffer();
    {
        // The motion and the 2D mask as for frame generation's input, the depth with nearer
        // larger and the depth of layers, and the shown part of the picture (taa_inputs_fs).
        MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
        const std::array<id<MTLTexture>, 4> targets{taa_motion, taa_mask, taa_depth, taa_picture};
        for (u32 i = 0; i < targets.size(); i++) {
            if (targets[i] != nil) {
                pass.colorAttachments[i].texture = targets[i];
                pass.colorAttachments[i].loadAction = MTLLoadActionDontCare; // All covered
                pass.colorAttachments[i].storeAction = MTLStoreActionStore;
            }
        }
        id<MTLRenderCommandEncoder> encoder = [buffer renderCommandEncoderWithDescriptor:pass];
        encoder.label = @"temporal anti-aliasing inputs";
        const bool layers = screen.motion.width == screen.depth.width &&
                            screen.motion.height == screen.depth.height &&
                            screen.motion.pixelFormat == MTLPixelFormatRGBA16Float;
        const PresentUniforms uniforms = {
            .o_resolution = {part_width, part_height, 1.0f / part_width, 1.0f / part_height},
            .fill_color = {layers ? 1.0f : 0.0f, static_cast<f32>(part.x), static_cast<f32>(part.y),
                           0.0f},
            .use_fill = screen.depth_reversed ? 0 : 1,
        };
        [encoder setRenderPipelineState:taa_inputs_pipeline];
        [encoder setViewport:MTLViewport{0.0, 0.0, part_width, part_height, 0.0, 1.0}];
        [encoder setVertexBytes:vertices.data()
                         length:sizeof(ScreenRectVertex) * vertices.size()
                        atIndex:0];
        [encoder setVertexBytes:&uniforms length:sizeof(uniforms) atIndex:1];
        [encoder setFragmentBytes:&uniforms length:sizeof(uniforms) atIndex:1];
        [encoder setFragmentTexture:screen.motion atIndex:0];
        [encoder setFragmentTexture:screen.depth atIndex:1];
        if (taa_picture != nil) {
            [encoder setFragmentTexture:color atIndex:2];
        }
        [encoder drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
        [encoder endEncoding];
    }
    id<MTLTexture> picture = taa_picture != nil ? taa_picture : color;
    // The jitter the frame was drawn with, from pixels of its render target to pixels of the
    // picture (the same shares as the texture coordinates, a flip turns it around).
    // The jitter this picture was drawn with (kept with it when it was copied out).
    const auto jitter = screen.picture != 0 ? screen.jitter : rasterizer.FrameJitter();
    const f32 jitter_x = jitter[0] * su == 0.0f
                             ? 0.0f
                             : jitter[0] / static_cast<f32>(screen.depth.width) / su * width;
    const f32 jitter_y = jitter[1] * sv == 0.0f
                             ? 0.0f
                             : jitter[1] / static_cast<f32>(screen.depth.height) / sv * height;
    SetFX(taa_scaler, @"colorTexture", picture);
    SetFX(taa_scaler, @"depthTexture", taa_depth);
    SetFX(taa_scaler, @"motionTexture", taa_motion);
    // Sharpened after MetalFX (taa_sharpen_fs): its temporal scaler at 1:1 has no sharpness of
    // its own and comes out softer than the picture it was given.
    if (taa_sharpen_format != taa_output.pixelFormat && present_library != nil) {
        MTLRenderPipelineDescriptor* desc = [MTLRenderPipelineDescriptor new];
        desc.vertexFunction = [present_library newFunctionWithName:@"present_vs"];
        desc.fragmentFunction = [present_library newFunctionWithName:@"taa_sharpen_fs"];
        desc.colorAttachments[0].pixelFormat = taa_output.pixelFormat;
        taa_sharpen_pipeline = desc.fragmentFunction != nil
                                   ? [instance.GetDevice() newRenderPipelineStateWithDescriptor:desc
                                                                                          error:nil]
                                   : nil;
        taa_sharpen_format = taa_output.pixelFormat;
    }
    const bool sharpen = options.temporal_aa_sharpness > 0 && taa_sharpen_pipeline != nil;
    SetFX(taa_scaler, @"outputTexture", sharpen ? taa_resolved : taa_output);
    if (taa_reactive) {
        SetFX(taa_scaler, @"reactiveMaskTexture", taa_mask);
    }
    SetFX(taa_scaler, @"inputContentWidth", @(part.width));
    SetFX(taa_scaler, @"inputContentHeight", @(part.height));
    const f32 jitter_share = static_cast<f32>(options.temporal_aa_jitter_percent) / 100.0f;
    if (options.temporal_aa_jitter_percent != taa_jitter_percent_logged) {
        taa_jitter_percent_logged = options.temporal_aa_jitter_percent;
        LOG_INFO(Render, "Temporal anti-aliasing: MetalFX gets {}% of the jitter",
                 taa_jitter_percent_logged);
    }
    SetFX(taa_scaler, @"jitterOffsetX", @(jitter_share * jitter_x));
    SetFX(taa_scaler, @"jitterOffsetY", @(jitter_share * jitter_y));
    SetFX(taa_scaler, @"motionVectorScaleX", @(1.0f));
    SetFX(taa_scaler, @"motionVectorScaleY", @(1.0f));
    if ([taa_scaler respondsToSelector:NSSelectorFromString(@"setDepthReversed:")]) {
        SetFX(taa_scaler, @"depthReversed", @YES); // Nearer is larger (depth_layout_fs)
    }
    SetFX(taa_scaler, @"reset", @(taa_reset));
    SEL encode = NSSelectorFromString(@"encodeToCommandBuffer:");
    if (![taa_scaler respondsToSelector:encode]) {
        taa_failed = true;
        return;
    }
    // Metal 4: into the lane's command buffer, its textures resident, the motion pass done first.
    id encode_into =
        scheduler.UsesMetal4() ? scheduler.Metal4CommandBufferForEffect(taa_scaler) : buffer;
    ((void (*)(id, SEL, id))objc_msgSend)(taa_scaler, encode, encode_into);
    taa_reset = false;
    // 2D over the output as the game drew it (taa_overlay_fs).
    if (taa_overlay_format != taa_output.pixelFormat && present_library != nil) {
        MTLRenderPipelineDescriptor* desc = [MTLRenderPipelineDescriptor new];
        desc.vertexFunction = [present_library newFunctionWithName:@"present_vs"];
        desc.fragmentFunction = [present_library newFunctionWithName:@"taa_overlay_fs"];
        desc.colorAttachments[0].pixelFormat = taa_output.pixelFormat;
        taa_overlay_pipeline = desc.fragmentFunction != nil
                                   ? [instance.GetDevice() newRenderPipelineStateWithDescriptor:desc
                                                                                          error:nil]
                                   : nil;
        taa_overlay_format = taa_output.pixelFormat;
    }
    // Both in one pass: the sharpened picture stays in the GPU's tile memory for the 2D over it.
    // In a pass each, the whole output was stored after the first, loaded for the second and
    // stored again (some 25 MB a frame at 1408x2288).
    if (sharpen || taa_overlay_pipeline != nil) {
        MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = taa_output;
        // Without the sharpening MetalFX wrote the output itself.
        pass.colorAttachments[0].loadAction = sharpen ? MTLLoadActionDontCare : MTLLoadActionLoad;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> encoder = [buffer renderCommandEncoderWithDescriptor:pass];
        encoder.label = @"temporal anti-aliasing sharpening and 2D";
        const std::array<ScreenRectVertex, 4> quad{{
            ScreenRectVertex(0.0f, 0.0f, 0.0f, 0.0f),
            ScreenRectVertex(out_width, 0.0f, 1.0f, 0.0f),
            ScreenRectVertex(0.0f, out_height, 0.0f, 1.0f),
            ScreenRectVertex(out_width, out_height, 1.0f, 1.0f),
        }};
        const PresentUniforms uniforms = {
            .o_resolution = {out_width, out_height, 1.0f / out_width, 1.0f / out_height},
            .sharpness = options.temporal_aa_sharpness,
        };
        [encoder setViewport:MTLViewport{0.0, 0.0, out_width, out_height, 0.0, 1.0}];
        [encoder setVertexBytes:quad.data()
                         length:sizeof(ScreenRectVertex) * quad.size()
                        atIndex:0];
        [encoder setVertexBytes:&uniforms length:sizeof(uniforms) atIndex:1];
        [encoder setFragmentBytes:&uniforms length:sizeof(uniforms) atIndex:1];
        if (sharpen) {
            [encoder setRenderPipelineState:taa_sharpen_pipeline];
            [encoder setFragmentTexture:taa_resolved atIndex:0];
            [encoder drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
        }
        if (taa_overlay_pipeline != nil) {
            [encoder setRenderPipelineState:taa_overlay_pipeline];
            [encoder setFragmentTexture:picture atIndex:0];
            [encoder setFragmentTexture:taa_mask atIndex:1];
            [encoder drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
        }
        [encoder endEncoding];
    }
    taa_source = color;
    taa_frame = frame;
    screen.texture = taa_output;
    if (taa_frames % 300 == 0) {
        // Every number the jitter goes through on its way to MetalFX: drawn with jitter (pixels
        // of the render target, the game's viewport there), the depth (the render target) and
        // the picture's part of it, and what MetalFX gets (pixels of the picture).
        const auto viewport = rasterizer.JitterViewport();
        const auto target = screen.scene_color;
        LOG_INFO(Render,
                 "Temporal anti-aliasing jitter: drawn ({:.3f}, {:.3f}) in a {:.0f}x{:.0f} "
                 "viewport of a {}x{} target; depth {}x{} motion {}x{}; picture {}x{} at u "
                 "{:.4f}-{:.4f} v {:.4f}-{:.4f} of it, depth u {:.4f}-{:.4f} v {:.4f}-{:.4f} "
                 "(su {:.4f}, sv {:.4f}, {}reversed); MetalFX gets ({:.3f}, {:.3f}) at {}%",
                 jitter[0], jitter[1], viewport[0], viewport[1], target ? target.width : 0,
                 target ? target.height : 0, screen.depth.width, screen.depth.height,
                 screen.motion.width, screen.motion.height, color.width, color.height, t.top,
                 t.bottom, t.left, t.right, d.top, d.bottom, d.left, d.right, su, sv,
                 screen.depth_reversed ? "" : "not ", jitter_share * jitter_x,
                 jitter_share * jitter_y, options.temporal_aa_jitter_percent);
    }
    if (++taa_frames + taa_skipped >= 600) {
        LOG_INFO(Render,
                 "Temporal anti-aliasing: {} of the last {} frames (the others had no "
                 "depth or motion of the game), sharpened {}, {}x{} to {}x{}",
                 taa_frames, taa_frames + taa_skipped,
                 sharpen ? fmt::format("{}%", options.temporal_aa_sharpness) : "not", part.width,
                 part.height, out_w, out_h);
        taa_frames = taa_skipped = 0;
    }
    if (taa_picture != nil) {
        // The output has only what was shown (after the log above, which gives the game's).
        screen.texcoords = WholePicture(screen.texcoords);
    }
}

namespace {
/// GPU time of the stages of making frames (RendererMetal::EndFxStage), and how many were made.
constexpr std::array<const char*, 5> FX_STAGE_NAMES{
    "inputs (picture, motion, flow)", "1:1 scaler", "interpolation", "upscale",
    "putting the frame together"};
std::array<std::atomic<u64>, 5> g_fx_stage_ns{};
std::atomic<u32> g_fx_stage_frames{0};

/// The stages of a frame made on the Metal 4 queue: when each ended (seconds, 0 for one it did not
/// have), and how long the whole frame took. The first one has what the others leave.
void NoteFxStages(const std::array<double, Metal4::STAGE_STAMPS>& ends, double whole) {
    std::array<double, FX_STAGE_NAMES.size()> took{};
    double before = ends[0];
    double others = 0.0;
    for (std::size_t i = 1; i < took.size(); i++) {
        if (ends[i] <= 0.0) {
            continue;
        }
        took[i] = ends[i] - before;
        others += took[i];
        before = ends[i];
        if (took[i] < 0.0) {
            return;
        }
    }
    if (ends[0] <= 0.0 || whole <= 0.0 || others > whole) {
        return; // The GPU did not note them, or not in order
    }
    took[0] = whole - others;
    for (std::size_t i = 0; i < took.size(); i++) {
        g_fx_stage_ns[i].fetch_add(static_cast<u64>(took[i] * 1e9), std::memory_order_relaxed);
    }
    g_fx_stage_frames.fetch_add(1, std::memory_order_relaxed);
}
} // Anonymous namespace

void RendererMetal::EndFxStage(__strong id<MTLCommandBuffer>& buffer, int stage) {
    if (!fx_time_stages || buffer == nil) {
        return;
    }
    if (fx_metal4) {
        // The made frame stays one submit there (its time comes with its completion handler).
        if (fx_stage_clock) {
            scheduler.StampStage(*fx_stage_clock, static_cast<u32>(stage));
        }
        return;
    }
    const bool first = stage == 0;
    const std::shared_ptr<std::atomic<double>> frame_start = fx_frame_start;
    const std::shared_ptr<std::atomic<double>> stage_end = fx_stage_end;
    [buffer addCompletedHandler:^(id<MTLCommandBuffer> done) {
      double start = done.GPUStartTime;
      const double end = done.GPUEndTime;
      if (stage_end) {
          start = std::max(start, stage_end->load(std::memory_order_relaxed));
          stage_end->store(end, std::memory_order_relaxed);
      }
      if (first) {
          // The first buffer starts by waiting for the game's frame.
          const double game_end = Stats().game_end.load(std::memory_order_relaxed);
          if (game_end > start && game_end < end) {
              start = game_end;
          }
          if (frame_start) {
              frame_start->store(start, std::memory_order_relaxed);
          }
      }
      if (end > start) {
          g_fx_stage_ns[stage].fetch_add(static_cast<u64>((end - start) * 1e9),
                                         std::memory_order_relaxed);
      }
    }];
    [buffer commit];
    buffer = [fx_queue commandBuffer];
    buffer.label = @"MetalFX frame interpolation";
}

bool RendererMetal::EncodeMetalFX(__strong id<MTLCommandBuffer>& buffer, id<MTLTexture> color,
                                  id<MTLTexture> previous, id<MTLTexture> output,
                                  double delta_time) {
    if (fx_interpolator == nil) {
        return false;
    }
    SEL encode = NSSelectorFromString(@"encodeToCommandBuffer:");
    id<MTLTexture> frame_color = color;
    id<MTLTexture> frame_previous = previous;

    bool flow_ran = false;
    std::array<s32, 4> covered{};
    if (GetQualityOptions().frame_generation_flow && !fx_flow_failed) {
        if (GameMotionCoversArea()) {
            // The game's motion replaces all of it, so the flow passes would be GPU time for
            // nothing. Without them there is no misfit either, so the real-frame fallback is off.
            fx_misfit_valid = false;
            if (++fx_flow_skipped % 600 == 0) {
                LOG_INFO(Render, "Frame generation: the game's motion covered the whole area for "
                                 "{} interpolated frames, without the optical flow pass",
                         fx_flow_skipped);
            }
        } else if (fg_sixty && fg_for_sixty && !fx_flow_budget.MayRun(CACurrentMediaTime())) {
            // The GPU is behind and the flow is part of it: the made frames matter more. They have
            // the game's motion where there is any, and none elsewhere, as with the setting off.
            fx_misfit_valid = false;
        } else {
            // Real motion for the interpolator (and the scaler) instead of the cleared texture.
            // Not where the game's own is drawn over it below (the top screen, when the bottom one
            // is in the area as well): searching there too was most of the flow's work.
            covered = GameMotionPixels();
            EncodeMotionVectors(buffer, color, previous, fx_reset, covered);
            flow_ran = !fx_flow_failed;
            if (!flow_ran) {
                fx_misfit_valid = false;
            }
        }
    }
    // The game's own motion over the top screen, where it has it (QualityOptions::game_motion).
    fx_game_motion_area = {};
    if (fx_motion_from_flow && !flow_ran) {
        // What the flow left there is cleared, like the game's motion of an earlier frame.
        fx_motion_from_game = true;
    }
    fx_motion_from_flow = flow_ran;
    fx_overlay_now = false;
    if (!(fg_sixty && fg_for_sixty) || GetQualityOptions().game_motion || fx_motion_from_game) {
        EncodeGameMotion(buffer, fx_layout, flow_ran, color, previous);
    }
    if (flow_ran && fx_misfit_valid && !fx_flow_failed) {
        EncodeFlowInPlace(buffer, covered);
    }

    EndFxStage(buffer, 0);
    if (fx_scaler != nil) {
        // The scaler runs on every real frame; the interpolator takes its results.
        fx_scaled_index ^= 1;
        id<MTLTexture> scaled = fx_scaled[fx_scaled_index];
        id<MTLTexture> scaled_previous = fx_scaled[fx_scaled_index ^ 1];
        SetFX(fx_scaler, @"colorTexture", color);
        SetFX(fx_scaler, @"depthTexture", fx_depth);
        SetFX(fx_scaler, @"motionTexture", fx_motion);
        SetFX(fx_scaler, @"outputTexture", scaled);
        SetFX(fx_scaler, @"inputContentWidth", @(fx_width));
        SetFX(fx_scaler, @"inputContentHeight", @(fx_height));
        SetFX(fx_scaler, @"jitterOffsetX", @(0.0f));
        SetFX(fx_scaler, @"jitterOffsetY", @(0.0f));
        SetFX(fx_scaler, @"motionVectorScaleX", @(1.0f));
        SetFX(fx_scaler, @"motionVectorScaleY", @(1.0f));
        // Every frame on its own: the scaler is only here because the system makes no
        // interpolator without one. With its history it blended each frame with the ones before
        // along the motion, and where that is not exact (the outline of Link as the camera turns
        // around him, thin poles, a fairy's glow) it left trails in the frames the interpolator
        // makes its pictures from; the real frames on the screen came without them, so those
        // parts flickered between the two. Without jitter there is nothing for its history to
        // add.
        SetFX(fx_scaler, @"reset", @YES);
        if (![fx_scaler respondsToSelector:encode]) {
            return false;
        }
        // A Metal 4 effect: into the lane's Metal 4 command buffer, its textures resident.
        id target = fx_metal4 ? scheduler.Metal4CommandBufferForEffect(fx_scaler) : buffer;
        ((void (*)(id, SEL, id))objc_msgSend)(fx_scaler, encode, target);
        frame_color = scaled;
        // The 1:1 scaler skipped the seed frame. Its input has the same size and format.
        frame_previous = fx_reset ? previous : scaled_previous;
        EndFxStage(buffer, 1);
    }

    SetFX(fx_interpolator, @"colorTexture", frame_color);
    SetFX(fx_interpolator, @"prevColorTexture", frame_previous);
    SetFX(fx_interpolator, @"depthTexture", fx_depth);
    SetFX(fx_interpolator, @"motionTexture", fx_motion);
    SetFX(fx_interpolator, @"outputTexture", output);
    SetFX(fx_interpolator, @"deltaTime", @(static_cast<float>(delta_time)));
    SetFX(fx_interpolator, @"motionVectorScaleX", @(1.0f));
    SetFX(fx_interpolator, @"motionVectorScaleY", @(1.0f));
    SetFX(fx_interpolator, @"jitterOffsetX", @(0.0f));
    SetFX(fx_interpolator, @"jitterOffsetY", @(0.0f));
    SetFX(fx_interpolator, @"nearPlane", @(0.1f));
    SetFX(fx_interpolator, @"farPlane", @(100.0f));
    SetFX(fx_interpolator, @"fieldOfView", @(1.0f));
    SetFX(fx_interpolator, @"aspectRatio",
          @(static_cast<float>(fx_width) / static_cast<float>(std::max(fx_height, 1u))));
    SetFX(fx_interpolator, @"contentWidth", @(fx_width));
    SetFX(fx_interpolator, @"contentHeight", @(fx_height));
    SetFX(fx_interpolator, @"shouldResetHistory", @(fx_reset));
    // No camera: identity matrices.
    for (NSString* name in @[ @"setWorldToViewMatrix:", @"setViewToClipMatrix:" ]) {
        SEL setter = NSSelectorFromString(name);
        if ([fx_interpolator respondsToSelector:setter]) {
            ((void (*)(id, SEL, simd_float4x4))objc_msgSend)(fx_interpolator, setter,
                                                              matrix_identity_float4x4);
        }
    }
    if (![fx_interpolator respondsToSelector:encode]) {
        return false;
    }
    // A Metal 4 effect: into the lane's Metal 4 command buffer once its textures (all of them set
    // above) are resident, after the passes before it.
    id target = fx_metal4 ? scheduler.Metal4CommandBufferForEffect(fx_interpolator) : buffer;
    if (target == nil) {
        return false;
    }
    ((void (*)(id, SEL, id))objc_msgSend)(fx_interpolator, encode, target);
    fx_reset = false;
    return true;
}

RendererMetal::Turn RendererMetal::TakeTurn() {
    const std::shared_ptr<FrameGenerationOrder> order = fg_order;
    u64 sequence;
    {
        std::scoped_lock lock{order->mutex};
        sequence = order->issued++;
        order->starts.push_back(CACurrentMediaTime());
        order->busy_since.store(order->starts.front(), std::memory_order_relaxed);
        order->busy.store(static_cast<int>(order->issued - order->next) +
                              (order->draining ? 1 : 0),
                          std::memory_order_release);
    }
    return {sequence, [order, sequence](std::function<void()> fn) {
                std::unique_lock lock{order->mutex};
                if (sequence < order->next) {
                    return; // Given up on
                }
                order->ready.emplace(sequence, std::move(fn));
                if (order->draining) {
                    return; // The thread showing frames shows this one too, once it is its turn
                }
                order->draining = true;
                while (true) {
                    const auto it = order->ready.find(order->next);
                    if (it == order->ready.end()) {
                        break;
                    }
                    std::function<void()> show_now = std::move(it->second);
                    order->ready.erase(it);
                    order->next++;
                    if (!order->starts.empty()) {
                        order->starts.pop_front();
                    }
                    order->busy_since.store(order->starts.empty() ? 0.0 : order->starts.front(),
                                            std::memory_order_relaxed);
                    lock.unlock();
                    show_now();
                    lock.lock();
                }
                order->draining = false;
                order->busy.store(static_cast<int>(order->issued - order->next),
                                  std::memory_order_release);
            }};
}

void RendererMetal::GiveUpOnFrames(bool renew_slots) {
    fg_order->epoch.fetch_add(1, std::memory_order_acq_rel);
    g_interpolation.Reset();
    {
        // Every frame still on its way is given up on: their callbacks do nothing.
        std::scoped_lock lock{fg_order->mutex};
        fg_order->next = fg_order->issued;
        fg_order->ready.clear();
        fg_order->starts.clear();
        fg_order->busy_since.store(0.0, std::memory_order_relaxed);
        fg_order->busy.store(fg_order->draining ? 1 : 0, std::memory_order_release);
    }
    if (fg_pacer) {
        std::scoped_lock lock{fg_pacer->mutex};
        fg_pacer->behind.clear();
    }
    if (renew_slots && fg_generation != 0) {
        // VideoToolbox may still write the frames given up on, and the ring comes back to their
        // slots a few frames later. The frames from here on get new ones, without a frame before
        // them, and one that was only waiting for the GPU is not started any more. (Without new
        // ones, frame generation stops: RenderGenerated finds no slots.)
        fg_generation = g_fg_hooks.renew();
        fg_prev = -1;
    }
}

void RendererMetal::RenderGenerated(CAMetalLayer* target,
                                    const Layout::FramebufferLayout& layout) {
    // The frames go to the screen from the callbacks of the interpolation, in the order they were
    // started (FrameGenerationOrder). Up to FG_IN_FLIGHT are made at once, with MetalFX or
    // VideoToolbox (with one at a time, VideoToolbox dropped a third of the game's frames in
    // Majora's Mask 3D whenever iOS lowered the GPU's clock: 18 ms of GPU a frame); with that
    // many still on their way, this frame is dropped: the emulation never waits for frame
    // generation. For a 60 FPS game FrameGenerationGate decides.
    const bool sixty = fg_sixty && fg_for_sixty;
    int waiting_for_turn = 0;
    if (fg_pacer) {
        // Frames that only wait for their turn (RenderDisplaySynced) are not being made.
        std::scoped_lock lock{fg_pacer->mutex};
        waiting_for_turn = static_cast<int>(fg_pacer->behind.size());
    }
    const int in_progress = fg_order->busy.load(std::memory_order_acquire) - waiting_for_turn;
    if (in_progress >= (sixty ? FrameGenerationGate::MOST_IN_PROGRESS : FG_IN_FLIGHT)) {
        // A frame whose interpolation never reports back (seen as both screens staying black
        // while the game runs on) must not hold every later frame back forever: after a while
        // it is given up on, and its callbacks, should they ever come, do nothing.
        const double since = fg_order->busy_since.load(std::memory_order_relaxed);
        const double now_s = CACurrentMediaTime();
        if (since > 0.0 && now_s - since > 0.5) {
            LOG_WARNING(Render, "Frame generation: a frame did not finish in {:.0f} ms, "
                                "giving it up",
                        (now_s - since) * 1000.0);
            GiveUpOnFrames(true);
            fg_prev = -1;
            fg_order->failures.fetch_add(30, std::memory_order_relaxed);
        } else {
            Stats().fg_skipped.fetch_add(1, std::memory_order_relaxed);
            Stats().adapt_fg_skipped.fetch_add(1, std::memory_order_relaxed);
            g_interpolation.NoteDropped();
            fg_prev = -1;
            return;
        }
    }
    // The frame of a 60 FPS game that comes while the GPU is behind goes without a made one.
    bool leave_out_made = false;
    if (sixty) {
        const double limit = std::max(Settings::GetFrameLimit(), 1.0);
        const double frame_seconds =
            std::chrono::duration<double>(system.perf_stats->GetLastSystemFrameTime()).count();
        const bool held_back = fg_waited > 0.001 && frame_seconds > 100.0 / (59.83 * limit);
        const auto next = fg_gate.Next(
            in_progress, fg_order->on_gpu.load(std::memory_order_acquire), held_back);
        if (next == FrameGenerationGate::Frame::Dropped) {
            Stats().fg_skipped.fetch_add(1, std::memory_order_relaxed);
            Stats().adapt_fg_skipped.fetch_add(1, std::memory_order_relaxed);
            g_interpolation.NoteDropped();
#if AZAHAR_HAS_METALFX
            NoteFlowCost();
#endif
            fg_prev = -1;
            return;
        }
        leave_out_made = next == FrameGenerationGate::Frame::Alone;
#if AZAHAR_HAS_METALFX
        if (leave_out_made) {
            NoteFlowCost();
        }
#endif
    }
    const double arrived = CACurrentMediaTime();
    fg_last_generated = std::chrono::steady_clock::now();

    fg_color_index = (fg_color_index + 1) % fg_colors;
    id<MTLTexture> current = fg_color[fg_color_index];
    id<MTLTexture> current_luma = (__bridge id<MTLTexture>)g_fg_hooks.texture(fg_cur, 0);
    id<MTLTexture> current_chroma = (__bridge id<MTLTexture>)g_fg_hooks.texture(fg_cur, 1);
    if (current == nil || current_luma == nil || current_chroma == nil) {
        fg_ready = false;
        return;
    }

    // Display-driven pacing: the frames go to the display link instead of being presented here.
    const bool paced = GetQualityOptions().frame_generation_display_paced && StartPacer(target);

    // The frame of the game at full size, drawn exactly as it is without frame generation.
    scheduler.Flush();
    scheduler.MarkPresentation();
#if AZAHAR_HAS_METALFX
    PrepareUpscaling(layout);
#endif
    MTLRenderPassDescriptor* desc = [MTLRenderPassDescriptor renderPassDescriptor];
    desc.colorAttachments[0].texture = current;
    desc.colorAttachments[0].loadAction = MTLLoadActionClear;
    desc.colorAttachments[0].storeAction = MTLStoreActionStore;
    desc.colorAttachments[0].clearColor =
        MTLClearColorMake(Settings::values.bg_red.GetValue(), Settings::values.bg_green.GetValue(),
                          Settings::values.bg_blue.GetValue(), 1.0);
    scheduler.SetPassLabel("frame generation picture");
    id<MTLRenderCommandEncoder> encoder = scheduler.BeginRendering(desc);
    DrawScreens(encoder, layout);
    scheduler.EndEncoding();
#if AZAHAR_HAS_METALFX
    upscale_pass = UpscalePass::Off;
#endif

    fx_real_frame++;
    // The top screen of this frame and its layout, for the game's motion vectors and the 2D mask.
    fx_top_screen = FrameGenerationTopScreen(layout);
    fx_layout = layout;
    // A text box, menu or HUD changed since the frame before: no frame is made between the two
    // (MetalFX and VideoToolbox morph old text into new as scrambled pieces). The real frame
    // shows twice as long instead, once. Not with the per-pixel 2D mask, which shows the real
    // frame just where the 2D is (MetalFX or VideoToolbox, with the game's motion over the whole
    // area).
    // VideoToolbox gets the mask too: without it, a game whose HUD changes often (Majora's Mask
    // 3D) had half its frames made by nothing, uneven 30 FPS stretches.
    const bool vt_mask = !fg_metalfx && EncodeVideoToolboxMask(layout);
    const bool overlay_mask =
        (fg_metalfx && made_overlay_pipeline != nil && OverlayCoversArea()) || vt_mask;
    if (fg_overlay_changed && fg_prev >= 0 && !overlay_mask) {
        fg_prev = -1;
        fg_overlay_skips++;
    }
    // Nothing moved since the frame before (standing still, a menu over a still picture): the
    // frame made between the two would be the same picture, and MetalFX's GPU time (about 6 ms a
    // frame) would only make the device warmer. The real frame shows twice as long instead. Only
    // where the game's motion covers the whole area, so that it knows about all of it; with the
    // 2D mask, as text and menus change only in the real frames anyway.
    if (fg_frame_still && fg_prev >= 0 && fg_metalfx && GameMotionCoversArea()) {
        fg_prev = -1;
        fg_still_skips++;
    }
    if (leave_out_made && fg_prev >= 0) {
        fg_prev = -1;
        g_interpolation.NoteGpuBehind();
        if (fg_metalfx) {
            // There the made frames themselves are GPU work: a smaller size helps.
            Stats().adapt_fg_skipped.fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (++fg_overlay_frames >= 600) {
        if (fg_overlay_skips > 0) {
            LOG_INFO(Render, "Frame generation: {} of the last {} frames had no frame made before "
                             "them (the 2D overlay changed: text box, menu)",
                     fg_overlay_skips, fg_overlay_frames);
        }
        if (fg_still_skips > 0) {
            LOG_INFO(Render, "Frame generation: {} of the last {} frames had no frame made before "
                             "them (nothing moved)",
                     fg_still_skips, fg_overlay_frames);
        }
        fg_overlay_frames = fg_overlay_skips = fg_still_skips = 0;
    }
    const u32 previous = fg_prev >= 0 ? static_cast<u32>(fg_prev) : 0;
    const bool make_between = fg_prev >= 0;
    const u32 source = fg_cur;
    const u32 destination = (fg_cur + fg_slots / 2) % fg_slots;
    id<MTLTexture> between_luma = (__bridge id<MTLTexture>)g_fg_hooks.texture(destination, 0);
    id<MTLTexture> between_chroma = (__bridge id<MTLTexture>)g_fg_hooks.texture(destination, 1);

    // MetalFX's interpolator works on the color pictures themselves: no planes to convert. It has
    // a command buffer of its own (after the one with the real picture), which also gives the
    // time it takes on the GPU.
    bool use_fx = false;
    id<MTLCommandBuffer> fx_buffer = nil;
    /// The made frame written down for the display link to put together, instead of a picture.
    std::shared_ptr<const ScreenDraws> made_screens;
    const bool compare = !sixty && paced && fg_metalfx && GetQualityOptions().compare_metalfx_frames;
    id<MTLTexture> raw_frame = nil;
    if (fg_order->reset_history.exchange(false, std::memory_order_relaxed)) {
        fx_reset = true;
        fx_small_frame = {~0ULL, ~0ULL};
        fx_luma_frame = ~0ULL;
    }
    if (!make_between) {
        fx_reset = true;
        if (fg_metalfx && fx_metal4 && OverlayCoversArea()) {
            // The 2D mask of this frame all the same: the next made frame needs those of both its
            // real frames. Without the first one, what MetalFX made of the 2D that moves showed
            // where it had been, for one frame each time (the GPU behind, a dropped frame).
            EncodeGameMotion(scheduler.CommandBuffer(), layout, false, nil, nil);
        }
    }
    if (make_between && fg_metalfx && fg_prev_color >= 0) {
        constexpr std::array<f32, 5> fx_scales{1.0f, 0.5f, 0.375f, 0.25f, 0.75f};
        const f32 scale = fx_scales[FrameGenerationSize()];
        if (PrepareMetalFX(layout.width, layout.height, fg_area_width, fg_area_height, scale)) {
            if (fx_queue == nil && !fx_metal4) {
                fx_queue = [instance.GetDevice() newCommandQueue];
                fx_event = [instance.GetDevice() newEvent];
                fx_done_event = [instance.GetDevice() newEvent];
            }
            // The game's depth, laid out like the picture the interpolator gets.
            EncodeFrameGenerationDepth(layout);
            // For the game's motion vectors, drawn in the interpolation's buffer.
            fx_top_screen = FrameGenerationTopScreen(layout);
            fx_layout = layout;
            fg_game_tick = scheduler.CurrentTick();
            if (fx_metal4) {
                // On the Metal 4 queue: the game's frame is one submit, the made frame the next
                // (the lane's barriers order it after the game's work, and the game's next frame
                // after it), with its own GPU time.
                scheduler.Flush();
                scheduler.MarkMetal4FrameGeneration();
                fx_buffer = scheduler.CommandBuffer();
            } else {
                // The real picture is done before the interpolation starts (a signal at the end
                // of its buffer, a wait at the start of the interpolation's).
                fx_event_value++;
                [scheduler.CommandBuffer() encodeSignalEvent:fx_event value:fx_event_value];
                scheduler.Flush();
                fx_buffer = [fx_queue commandBuffer];
                [fx_buffer encodeWaitForEvent:fx_event value:fx_event_value];
            }
            fx_buffer.label = @"MetalFX frame interpolation";
            fx_time_stages = StatisticsEnabled() && GetQualityOptions().gpu_pass_timing;
            fx_frame_start =
                fx_time_stages ? std::make_shared<std::atomic<double>>(0.0) : nullptr;
            fx_stage_end = fx_time_stages ? std::make_shared<std::atomic<double>>(0.0) : nullptr;
            fx_stage_clock = fx_time_stages && fx_metal4 ? scheduler.NewStageClock() : nullptr;
            const u32 made_slot = (fg_made_index + 1) % FG_MADE;
            id<MTLTexture> in_current = current;
            id<MTLTexture> in_previous = fg_color[fg_prev_color];
            id<MTLTexture> out = fx_full_out;
            const bool shrink = fx_small_out != nil;
            // Never write into an original game frame. The downsampled scene
            // travels with its own history slot and the matching motion snapshot.
            const ScreenInfo* screen = fx_top_screen;
            std::array<ScreenRectVertex, 4> scene_vertices;
            f32 scene_x, scene_y, scene_w, scene_h;
            Layout::DisplayOrientation orientation;
            const bool scene_input =
                shrink && !sixty && fx_metal4 && screen != nullptr && screen->picture != 0 &&
                screen->hud_background && screen->motion != nil &&
                screen->motion.pixelFormat == MTLPixelFormatRGBA16Float &&
                hud_background_pipeline != nil && made_overlay_pipeline != nil &&
                made_overlay_alpha_pipeline != nil && GameMotionCoversArea() &&
                TopScreenRect(layout, static_cast<f32>(fx_width), static_cast<f32>(fx_height),
                              scene_x, scene_y, scene_w, scene_h, orientation) &&
                MakeScreenVertices(scene_vertices, screen->depth_texcoords, scene_x, scene_y,
                                   scene_w, scene_h, orientation);
            // The area of the screens of a real picture, at the size of the interpolation.
            const auto shrink_into = [&](id<MTLTexture> small, id<MTLTexture> picture,
                                         bool restore_scene) {
                MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
                pass.colorAttachments[0].texture = small;
                pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                pass.colorAttachments[0].storeAction = MTLStoreActionStore;
                id<MTLRenderCommandEncoder> shrink_encoder =
                    [fx_buffer renderCommandEncoderWithDescriptor:pass];
                const f32 target_w = static_cast<f32>(fx_width);
                const f32 target_h = static_cast<f32>(fx_height);
                const f32 layout_w = static_cast<f32>(layout.width);
                const f32 layout_h = static_cast<f32>(layout.height);
                EncodeRect(shrink_encoder, present_pipeline, present_samplers[0], picture,
                           target_w, target_h, 0.0f, 0.0f, target_w, target_h,
                           fg_area_x / layout_w, fg_area_y / layout_h,
                           (fg_area_x + fg_area_width) / layout_w,
                           (fg_area_y + fg_area_height) / layout_h);
                if (restore_scene) {
                    // EncodeRect set the viewport and present_vs uniforms.
                    [shrink_encoder setRenderPipelineState:hud_background_pipeline];
                    [shrink_encoder setVertexBytes:scene_vertices.data()
                                            length:sizeof(ScreenRectVertex) * scene_vertices.size()
                                           atIndex:0];
                    [shrink_encoder setFragmentTexture:screen->motion atIndex:0];
                    [shrink_encoder drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0
                                       vertexCount:4];
                }
                [shrink_encoder endEncoding];
            };
            if (shrink) {
                // The frame before is only there already when a frame was made before that one too.
                // After one without (dropped, left out, nothing moved), what was left here was an
                // older frame: MetalFX got that one as the previous picture, with the motion from
                // the frame right before.
                // On loss of capture, rebuild the prior ordinary frame as well.
                // Never apply this picture's HUD samples to an older frame.
                if (fx_small_frame[fx_small_index] + 1 != fx_real_frame ||
                    (fx_small_has_background && !scene_input)) {
                    shrink_into(fx_small_color[fx_small_index], in_previous, false);
                }
                in_previous = fx_small_color[fx_small_index];
                fx_small_index ^= 1;
                in_current = fx_small_color[fx_small_index];
                shrink_into(in_current, current, scene_input);
                fx_small_has_background = scene_input;
                fx_small_frame[fx_small_index] = fx_real_frame;
                out = fx_small_out;
            }
            const double delta = std::clamp(fg_interval, 0.012, 0.1);
            use_fx = EncodeMetalFX(fx_buffer, in_current, in_previous, out, delta);
            if (use_fx) {
                EndFxStage(fx_buffer, 2);
            }
            if (use_fx && compare && fx_metal4) {
                // Capture before spatial scaling and repair. The shared MetalFX
                // output may be overwritten before the display link runs.
                __strong id<MTLTexture>& slot = fx_raw_frames[made_slot];
                if (slot == nil || slot.width != out.width || slot.height != out.height ||
                    slot.pixelFormat != out.pixelFormat) {
                    MTLTextureDescriptor* raw_desc = [MTLTextureDescriptor
                        texture2DDescriptorWithPixelFormat:out.pixelFormat
                                                     width:out.width
                                                    height:out.height
                                                 mipmapped:NO];
                    raw_desc.usage = MTLTextureUsageShaderRead;
                    raw_desc.storageMode = MTLStorageModePrivate;
                    slot = [out.device newTextureWithDescriptor:raw_desc];
                }
                if (slot != nil) {
                    id<MTLBlitCommandEncoder> capture = [fx_buffer blitCommandEncoder];
                    if (capture != nil) {
                        [capture copyFromTexture:out toTexture:slot];
                        [capture endEncoding];
                        raw_frame = slot;
                    }
                }
            }
            id<MTLTexture> made_source = shrink ? fx_small_out : fx_full_out;
            bool on_display = false;
#if AZAHAR_HAS_METALFX
            if (use_fx && shrink && fx_upscale.scaler != nil &&
                (!fx_metal4 || fx_upscale.scaler4 != nil)) {
                // The small made frame scaled up to its area with MetalFX. From a copy of it (1.6
                // MB at 3/8 size): since the scaler read what the interpolator wrote directly, item
                // boxes, coins and the ink of Mario Kart 7 flickered between two places. The two
                // effects are ordered now either way (Lane::EffectBarrier), but only the copy has
                // been seen to work.
                id<MTLTexture> small = fx_upscale.input;
                id<MTLBlitCommandEncoder> copy = [fx_buffer blitCommandEncoder];
                [copy copyFromTexture:fx_small_out toTexture:small];
                [copy endEncoding];
                // At 120 frames a second the display link puts the made frame together itself,
                // straight into the display's texture, like the frames without frame generation
                // (RenderDisplaySynced). In a picture of its own first, all of the display's
                // pixels were written and read once more for every made frame. Not with the real
                // frame over places without a match (fx_misfit_valid): the recorder does not take
                // that draw, and there is only one set of its textures.
                on_display = sixty && paced && fx_metal4 && !fx_misfit_valid;
                id<MTLTexture> scaled = fx_upscale.output;
                if (on_display) {
                    __strong id<MTLTexture>& own = fx_upscale_outputs[made_slot];
                    if (own == nil) {
                        MTLTextureDescriptor* desc = [MTLTextureDescriptor
                            texture2DDescriptorWithPixelFormat:scaled.pixelFormat
                                                         width:scaled.width
                                                        height:scaled.height
                                                     mipmapped:NO];
                        desc.usage = scaled.usage;
                        desc.storageMode = MTLStorageModePrivate;
                        own = [instance.GetDevice() newTextureWithDescriptor:desc];
                    }
                    if (own != nil) {
                        scaled = own;
                    } else {
                        on_display = false;
                    }
                }
                if (fx_metal4) {
                    // Its Metal 4 scaler, into the lane's Metal 4 command buffer.
                    [fx_upscale.scaler4 setValue:small forKey:@"colorTexture"];
                    [fx_upscale.scaler4 setValue:scaled forKey:@"outputTexture"];
                    [fx_upscale.scaler4 setValue:@(fx_upscale.in_width)
                                          forKey:@"inputContentWidth"];
                    [fx_upscale.scaler4 setValue:@(fx_upscale.in_height)
                                          forKey:@"inputContentHeight"];
                    id target = scheduler.Metal4CommandBufferForEffect(fx_upscale.scaler4);
                    ((void (*)(id, SEL, id))objc_msgSend)(
                        fx_upscale.scaler4, NSSelectorFromString(@"encodeToCommandBuffer:"),
                        target);
                } else {
                    fx_upscale.scaler.colorTexture = small;
                    fx_upscale.scaler.outputTexture = scaled;
                    fx_upscale.scaler.inputContentWidth = fx_upscale.in_width;
                    fx_upscale.scaler.inputContentHeight = fx_upscale.in_height;
                    [fx_upscale.scaler encodeToCommandBuffer:fx_buffer];
                }
                made_source = scaled;
                EndFxStage(fx_buffer, 3);
            }
#endif
            if (use_fx) {
                // The made picture is the real one with the interpolated one over the area of
                // the screens that frame generation covers (only the top screen with "Top Screen
                // Only"), so what is outside of it keeps the game's own frames.
                // The per-pixel 2D mask: where this real frame or the one before has text, a menu
                // or a HUD over the picture (or MetalFX would copy it beside itself), the real
                // frame instead of the made one. How much, at the size of the masks first.
                id<MTLTexture> mask_now = fx_overlay_mask[fx_overlay_index];
                id<MTLTexture> mask_before = fx_overlay_mask[fx_overlay_index ^ 1];
                const bool before_valid =
                    mask_before != nil &&
                    fx_overlay_mask_frame[fx_overlay_index ^ 1] + 1 == fx_real_frame;
                bool overlay_alpha = false;
                // Keep the format stable across cuts and missing depth pairs.
                const bool separate_hud = !sixty && !on_display && fx_previous_depth != nil &&
                                          made_repair_alpha_pipeline != nil;
                id<MTLTexture> repair = nil;
                __strong id<MTLTexture>& fx_overlay_alpha = fx_overlay_alphas[made_slot];
                if (fx_overlay_now && mask_now != nil && fx_motion != nil &&
                    made_overlay_pipeline != nil && made_overlay_alpha_pipeline != nil) {
                    const MTLPixelFormat format =
                        separate_hud ? MTLPixelFormatRG8Unorm : MTLPixelFormatR8Unorm;
                    if (fx_overlay_alpha == nil || fx_overlay_alpha.width != mask_now.width ||
                        fx_overlay_alpha.height != mask_now.height ||
                        fx_overlay_alpha.pixelFormat != format) {
                        MTLTextureDescriptor* desc = [MTLTextureDescriptor
                            texture2DDescriptorWithPixelFormat:format
                                                         width:mask_now.width
                                                        height:mask_now.height
                                                     mipmapped:NO];
                        desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
                        desc.storageMode = MTLStorageModePrivate;
                        fx_overlay_alpha = [mask_now.device newTextureWithDescriptor:desc];
                    }
                    if (fx_cut == nil && made_cut_pipeline != nil) {
                        MTLTextureDescriptor* desc = [MTLTextureDescriptor
                            texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm
                                                         width:1
                                                        height:1
                                                     mipmapped:NO];
                        desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
                        desc.storageMode = MTLStorageModePrivate;
                        fx_cut = [mask_now.device newTextureWithDescriptor:desc];
                    }
                    const bool find_cuts = fx_cut != nil && in_previous != nil;
                    if (fx_overlay_alpha != nil && find_cuts) {
                        MTLRenderPassDescriptor* cut_pass =
                            [MTLRenderPassDescriptor renderPassDescriptor];
                        cut_pass.colorAttachments[0].texture = fx_cut;
                        cut_pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                        cut_pass.colorAttachments[0].storeAction = MTLStoreActionStore;
                        id<MTLRenderCommandEncoder> cut =
                            [fx_buffer renderCommandEncoderWithDescriptor:cut_pass];
                        cut.label = @"frame generation cuts";
                        const std::array<ScreenRectVertex, 4> cut_vertices{{
                            ScreenRectVertex(0.0f, 0.0f, 0.0f, 0.0f),
                            ScreenRectVertex(1.0f, 0.0f, 1.0f, 0.0f),
                            ScreenRectVertex(0.0f, 1.0f, 0.0f, 1.0f),
                            ScreenRectVertex(1.0f, 1.0f, 1.0f, 1.0f),
                        }};
                        const PresentUniforms cut_uniforms = {
                            .o_resolution = {1.0f, 1.0f, 1.0f, 1.0f},
                        };
                        std::array<f32, 4> cut_area = fx_game_motion_area;
                        if (cut_area[2] <= 0.0f || cut_area[3] <= 0.0f) {
                            cut_area = {0.0f, 0.0f, 1.0f, 1.0f};
                        }
                        [cut setRenderPipelineState:made_cut_pipeline];
                        [cut setViewport:MTLViewport{0.0, 0.0, 1.0, 1.0, 0.0, 1.0}];
                        [cut setVertexBytes:cut_vertices.data()
                                     length:sizeof(ScreenRectVertex) * cut_vertices.size()
                                    atIndex:0];
                        [cut setVertexBytes:&cut_uniforms length:sizeof(cut_uniforms) atIndex:1];
                        [cut setFragmentBytes:cut_area.data() length:sizeof(cut_area) atIndex:2];
                        [cut setFragmentTexture:in_current atIndex:0];
                        [cut setFragmentTexture:in_previous atIndex:1];
                        [cut setFragmentTexture:fx_motion atIndex:2];
                        [cut setFragmentTexture:mask_now atIndex:3];
                        [cut drawPrimitives:MTLPrimitiveTypeTriangleStrip
                                vertexStart:0
                                vertexCount:4];
                        [cut endEncoding];
                    }
                    // At 30 FPS the endpoints are farther apart. Use the conservative
                    // check in made_check_fs to avoid outlining moving objects.
                    id<MTLTexture> misplaced =
                        fx_overlay_alpha != nil
                            ? EncodeMadeCheck(fx_buffer, in_current, in_previous,
                                              shrink ? fx_small_out : fx_full_out, mask_now,
                                              before_valid ? mask_before : nil)
                            : nil;
                    fx_checked += misplaced != nil ? 1 : 0;
                    fx_depth_checked += misplaced != nil && fx_depth_pair ? 1 : 0;
                    // The display recorder cannot retain shared motion/check textures.
                    // Only repair during immediate composition, keeping HUD/cut alpha separate.
                    if (!sixty && !on_display && made_repair_pipeline != nil) {
                        repair = misplaced;
                    }
                    if (fx_overlay_alpha != nil) {
                        const f32 mask_w = static_cast<f32>(mask_now.width);
                        const f32 mask_h = static_cast<f32>(mask_now.height);
                        MTLRenderPassDescriptor* alpha_pass =
                            [MTLRenderPassDescriptor renderPassDescriptor];
                        alpha_pass.colorAttachments[0].texture = fx_overlay_alpha;
                        alpha_pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                        alpha_pass.colorAttachments[0].storeAction = MTLStoreActionStore;
                        id<MTLRenderCommandEncoder> alpha =
                            [fx_buffer renderCommandEncoderWithDescriptor:alpha_pass];
                        alpha.label = @"frame generation 2D mask";
                        const std::array<ScreenRectVertex, 4> mask_vertices{{
                            ScreenRectVertex(0.0f, 0.0f, 0.0f, 0.0f),
                            ScreenRectVertex(mask_w, 0.0f, 1.0f, 0.0f),
                            ScreenRectVertex(0.0f, mask_h, 0.0f, 1.0f),
                            ScreenRectVertex(mask_w, mask_h, 1.0f, 1.0f),
                        }};
                        const PresentUniforms mask_uniforms = {
                            .o_resolution = {mask_w, mask_h, 1.0f / mask_w, 1.0f / mask_h},
                            .use_fill = before_valid ? 1 : 0,
                            .effect = find_cuts ? 1 : 0,
                            .sharpness = misplaced != nil && repair == nil ? 1 : 0,
                        };
                        [alpha setRenderPipelineState:(separate_hud ? made_repair_alpha_pipeline
                                                                    : made_overlay_alpha_pipeline)];
                        [alpha setViewport:MTLViewport{0.0, 0.0, mask_w, mask_h, 0.0, 1.0}];
                        [alpha setVertexBytes:mask_vertices.data()
                                       length:sizeof(ScreenRectVertex) * mask_vertices.size()
                                      atIndex:0];
                        [alpha setVertexBytes:&mask_uniforms
                                       length:sizeof(mask_uniforms)
                                      atIndex:1];
                        [alpha setFragmentBytes:&mask_uniforms
                                         length:sizeof(mask_uniforms)
                                        atIndex:1];
                        [alpha setFragmentTexture:mask_now atIndex:0];
                        [alpha setFragmentTexture:before_valid ? mask_before : mask_now
                                          atIndex:1];
                        [alpha setFragmentTexture:fx_motion atIndex:2];
                        [alpha setFragmentTexture:find_cuts ? fx_cut : mask_now atIndex:3];
                        [alpha setFragmentTexture:misplaced != nil ? misplaced : mask_now
                                          atIndex:4];
                        [alpha drawPrimitives:MTLPrimitiveTypeTriangleStrip
                                  vertexStart:0
                                  vertexCount:4];
                        [alpha endEncoding];
                        overlay_alpha = alpha != nil;
                    }
                }
                id<MTLRenderCommandEncoder> compose = nil;
                AzaharScreenRecorder* recorder = nil;
                if (on_display) {
                    recorder = [AzaharScreenRecorder new];
                    recorder->screens = std::make_shared<ScreenDraws>();
                    recorder->screens->background = MTLClearColorMake(0.0, 0.0, 0.0, 1.0);
                    compose = (id<MTLRenderCommandEncoder>)(id)recorder;
                } else if (id<MTLTexture> made = MadePicture(made_slot); made != nil) {
                    MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
                    pass.colorAttachments[0].texture = made;
                    pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
                    compose = [fx_buffer renderCommandEncoderWithDescriptor:pass];
                }
                const f32 full_width = static_cast<f32>(layout.width);
                const f32 full_height = static_cast<f32>(layout.height);
                // With the game's motion over the top screen, only that part of the made frame:
                // around it (the gap, a strip of the bottom screen inside the area) nothing moves
                // with the game, and the real frame is shown as it is.
                // (When the game's motion covers the area: otherwise the optical flow moves the
                // rest, a bottom screen in the same area.)
                const auto& game_area = fx_game_motion_area;
                f32 made_x = fg_area_x;
                f32 made_y = fg_area_y;
                f32 made_w = fg_area_width;
                f32 made_h = fg_area_height;
                std::array<f32, 4> made_uv{0.0f, 0.0f, 1.0f, 1.0f};
                if (game_area[2] > 0.0f && game_area[3] > 0.0f && GameMotionCoversArea()) {
                    made_x = fg_area_x + game_area[0] * fg_area_width;
                    made_y = fg_area_y + game_area[1] * fg_area_height;
                    made_w = game_area[2] * fg_area_width;
                    made_h = game_area[3] * fg_area_height;
                    made_uv = {game_area[0], game_area[1], game_area[0] + game_area[2],
                               game_area[1] + game_area[3]};
                }
                // The real frame only around the made one (it replaces what is under it): drawing
                // all of it first wrote most of the screen twice.
                const auto real_part = [&](f32 x, f32 y, f32 w, f32 h) {
                    if (w > 0.0f && h > 0.0f) {
                        EncodeRect(compose, present_pipeline, present_samplers[0], current,
                                   full_width, full_height, x, y, w, h, x / full_width,
                                   y / full_height, (x + w) / full_width, (y + h) / full_height);
                    }
                };
                real_part(0.0f, 0.0f, full_width, made_y);
                real_part(0.0f, made_y + made_h, full_width, full_height - made_y - made_h);
                real_part(0.0f, made_y, made_x, made_h);
                real_part(made_x + made_w, made_y, full_width - made_x - made_w, made_h);
                EncodeRect(compose, present_pipeline, present_samplers[0], made_source, full_width,
                           full_height, made_x, made_y, made_w, made_h, made_uv[0], made_uv[1],
                           made_uv[2], made_uv[3], MadeFrameSharpness());
                // Where no motion explains what changed between the two real frames (a text box
                // opening or closing, letters appearing, a cut), MetalFX morphs one picture into
                // the other and shows scrambled halves. The newer real frame goes over those
                // places instead, faded in by how far off the best match was.
                if (fx_misfit_valid && fx_flow_misfit_final != nil &&
                    made_fallback_pipeline != nil) {
                    const std::array<ScreenRectVertex, 4> vertices{{
                        ScreenRectVertex(fg_area_x, fg_area_y, 0.0f, 0.0f),
                        ScreenRectVertex(fg_area_x + fg_area_width, fg_area_y, 1.0f, 0.0f),
                        ScreenRectVertex(fg_area_x, fg_area_y + fg_area_height, 0.0f, 1.0f),
                        ScreenRectVertex(fg_area_x + fg_area_width, fg_area_y + fg_area_height,
                                         1.0f, 1.0f),
                    }};
                    // fill_color: the area in the real picture (its texture coordinates).
                    const PresentUniforms uniforms = {
                        .o_resolution = {full_width, full_height, 1.0f / full_width,
                                         1.0f / full_height},
                        .fill_color = {fg_area_x / full_width, fg_area_y / full_height,
                                       fg_area_width / full_width, fg_area_height / full_height},
                    };
                    [compose setRenderPipelineState:made_fallback_pipeline];
                    [compose setViewport:MTLViewport{0.0, 0.0, full_width, full_height, 0.0, 1.0}];
                    [compose setVertexBytes:vertices.data()
                                     length:sizeof(ScreenRectVertex) * vertices.size()
                                    atIndex:0];
                    [compose setVertexBytes:&uniforms length:sizeof(uniforms) atIndex:1];
                    [compose setFragmentBytes:&uniforms length:sizeof(uniforms) atIndex:1];
                    // Not over the game's motion: there MetalFX has the real motion, and the
                    // fallback faded the newer real frame over moving edges (a see-through
                    // blur around the walking character).
                    [compose setFragmentBytes:fx_game_motion_area.data()
                                       length:sizeof(fx_game_motion_area)
                                      atIndex:2];
                    [compose setFragmentTexture:current atIndex:0];
                    [compose setFragmentTexture:fx_flow_misfit_final atIndex:1];
                    [compose drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0
                                vertexCount:4];
                }
                // The 2D mask over the made frame (from fx_overlay_alpha, made above).
                if (overlay_alpha) {
                    const std::array<ScreenRectVertex, 4> vertices{{
                        ScreenRectVertex(fg_area_x, fg_area_y, 0.0f, 0.0f),
                        ScreenRectVertex(fg_area_x + fg_area_width, fg_area_y, 1.0f, 0.0f),
                        ScreenRectVertex(fg_area_x, fg_area_y + fg_area_height, 0.0f, 1.0f),
                        ScreenRectVertex(fg_area_x + fg_area_width, fg_area_y + fg_area_height,
                                         1.0f, 1.0f),
                    }};
                    const bool block_motion =
                        repair != nil && separate_hud && fx_depth_pair && fx_motion_from_game &&
                        fx_check.pixelFormat == MTLPixelFormatRGBA16Float;
                    // fill_color: the area in the real picture (its texture coordinates).
                    const PresentUniforms uniforms = {
                        .o_resolution = {full_width, full_height, 1.0f / full_width,
                                         1.0f / full_height},
                        .fill_color = {fg_area_x / full_width, fg_area_y / full_height,
                                       fg_area_width / full_width, fg_area_height / full_height},
                        // Only game vectors carry the matching uncertainty in mask_now.g.
                        .use_fill = fx_motion_from_game ? 1 : 0,
                        .effect = fx_depth_pair ? (separate_hud ? 2 : 1) : 0,
                        .sharpness = block_motion ? 1 : 0,
                    };
                    [compose setRenderPipelineState:(repair != nil ? made_repair_pipeline
                                                                   : made_overlay_pipeline)];
                    if (repair != nil) {
                        fx_hud_repaired += separate_hud && fx_depth_pair ? 1 : 0;
                        fx_motion_checks += block_motion ? 1 : 0;
                        [compose setFragmentTexture:fg_color[fg_prev_color] atIndex:2];
                        [compose setFragmentTexture:fx_motion atIndex:3];
                        [compose setFragmentTexture:repair atIndex:4];
                        [compose setFragmentTexture:fx_depth atIndex:5];
                        [compose setFragmentTexture:fx_depth_pair ? fx_previous_depth : fx_depth
                                            atIndex:6];
                        [compose setFragmentTexture:made_source atIndex:7];
                        [compose setFragmentTexture:mask_now atIndex:8];
                        [compose setFragmentTexture:fx_check atIndex:9];
                        // Exclude padding and the bottom screen from depth-based repair.
                        f32 x, y, w, h;
                        Layout::DisplayOrientation orientation;
                        std::array<f32, 4> bounds{};
                        if (TopScreenRect(layout, 1.0f, 1.0f, x, y, w, h, orientation)) {
                            bounds = {std::max(x, 0.0f), std::max(y, 0.0f),
                                      std::min(x + w, 1.0f), std::min(y + h, 1.0f)};
                        }
                        [compose setFragmentBytes:bounds.data() length:sizeof(bounds) atIndex:2];
                    }
                    [compose setViewport:MTLViewport{0.0, 0.0, full_width, full_height, 0.0, 1.0}];
                    [compose setVertexBytes:vertices.data()
                                     length:sizeof(ScreenRectVertex) * vertices.size()
                                    atIndex:0];
                    [compose setVertexBytes:&uniforms length:sizeof(uniforms) atIndex:1];
                    [compose setFragmentBytes:&uniforms length:sizeof(uniforms) atIndex:1];
                    [compose setFragmentTexture:current atIndex:0];
                    [compose setFragmentTexture:fx_overlay_alpha atIndex:1];
                    [compose drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0
                                vertexCount:4];
                    fx_overlay_used++;
                    if (scene_input && fx_background_inputs++ == 0) {
                        LOG_INFO(Render, "MetalFX: restoring pre-HUD scene in {}x{} input, "
                                         "compositing the original HUD after interpolation",
                                 fx_width, fx_height);
                    }
                    fx_empty_masks += !fx_hud_drawn ? 1 : 0;
                    fx_masks_only += fx_hud_drawn && !fx_motion_from_game ? 1 : 0;
                } else {
                    fx_overlay_unused++;
                }
                if (fx_overlay_used + fx_overlay_unused >= 600) {
                    LOG_INFO(Render,
                             "Frame generation: the per-pixel 2D mask (text, menus, HUDs shown "
                             "from the real frame) was over {} of the last {} made frames, {} of "
                             "them were checked against both real frames ({} with paired depth), "
                             "{} used separate HUD coverage, {} masks without game vectors, "
                             "{} empty masks, {} inputs with pre-HUD scene restoration, "
                             "{} with block motion checks",
                             fx_overlay_used, fx_overlay_used + fx_overlay_unused, fx_checked,
                             fx_depth_checked, fx_hud_repaired, fx_masks_only, fx_empty_masks,
                             fx_background_inputs, fx_motion_checks);
                    fx_motion_checks = 0;
                    fx_background_inputs = 0;
                    fx_masks_only = fx_empty_masks = 0;
                    fx_hud_repaired = 0;
                    fx_overlay_used = fx_overlay_unused = fx_checked = fx_depth_checked = 0;
                }
                if (recorder != nil) {
                    made_screens = recorder->screens;
                } else {
                    [compose endEncoding];
                }
                if (fx_metal4) {
                    EndFxStage(fx_buffer, 4);
                }
                // If allocating or encoding the HUD mask failed, use the normal
                // real-frame fallback. Never present a stripped scene by itself.
                if (scene_input && (!overlay_alpha || !fx_hud_drawn || compose == nil)) {
                    fx_small_frame[fx_small_index] = ~0ULL;
                    raw_frame = nil;
                    use_fx = false;
                }
            }
            if (!use_fx) {
                if (!fx_metal4) {
                    [fx_buffer commit]; // (On the Metal 4 queue it goes with the next Flush.)
                }
                fx_buffer = nil;
            }
        }
    }

    // MetalFX skips YCbCr conversion. On fallback, show one real frame while
    // filling the first VideoToolbox input, then resume interpolation.
    const bool make_vt = !use_fx && make_between && fg_prev_has_planes;
    fg_prev_has_planes = !use_fx;
    if (!use_fx) {
        fx_reset = true;
    }

    // The VideoToolbox frame's 2D mask: the real frame over it where there is text, a menu or a
    // HUD (drawn in show).
    id<MTLTexture> vt_alpha = nil;
    if (make_vt && vt_mask) {
        vt_alpha = EncodeVideoToolboxOverlayAlpha();
        (vt_alpha != nil ? vt_overlay_used : vt_overlay_unused)++;
        if (vt_overlay_used + vt_overlay_unused >= 600) {
            LOG_INFO(Render,
                     "Frame generation: the per-pixel 2D mask (text, menus, HUDs shown from the "
                     "real frame) was over {} of the last {} VideoToolbox frames",
                     vt_overlay_used, vt_overlay_used + vt_overlay_unused);
            vt_overlay_used = vt_overlay_unused = 0;
        }
    }
    id<MTLRenderPipelineState> overlay_pipeline = made_overlay_pipeline;

    // The smaller copy of the screens' area, in the planes the interpolation reads.
    if (!use_fx) {
        id<MTLComputeCommandEncoder> convert = [scheduler.CommandBuffer() computeCommandEncoder];
        [convert setComputePipelineState:fg_to_ycbcr];
        [convert setTexture:current atIndex:0];
        [convert setTexture:current_luma atIndex:1];
        [convert setTexture:current_chroma atIndex:2];
        const std::array<f32, 4> area{fg_area_x, fg_area_y, fg_area_width, fg_area_height};
        [convert setBytes:area.data() length:sizeof(area) atIndex:0];
        const MTLSize group = MTLSizeMake(8, 8, 1);
        const MTLSize groups =
            MTLSizeMake((fg_slot_width / 2 + 7) / 8, (fg_slot_height / 2 + 7) / 8, 1);
        [convert dispatchThreadgroups:groups threadsPerThreadgroup:group];
        [convert endEncoding];
    }

    const f32 width = static_cast<f32>(layout.width);
    const f32 height = static_cast<f32>(layout.height);
    const f32 area_x = fg_area_x, area_y = fg_area_y;
    const f32 area_width = fg_area_width, area_height = fg_area_height;

    // The time between two frames of the game, which the frames on screen are spaced by: the
    // exact time of the emulated frames when the game holds its speed, the measured one otherwise.
    const double nominal = std::round(fg_cadence) / 59.83 * 100.0 / Settings::GetFrameLimit();
    const double interval =
        std::clamp(std::abs(fg_interval - nominal) < nominal * 0.05 ? nominal : fg_interval, 0.012,
                   0.1);
    g_interpolation_interval.store(interval, std::memory_order_relaxed);
    // When this frame and the one before are, for the interpolation: one after the other by the
    // time between them, so a frame has the same time with the one before it and the one after.
    // (The frame's number times `interval` would jump whenever the interval changes a little.)
    const s64 previous_time = fg_frame_time;
    fg_frame_time += std::llround(interval * 1e9);
    const s64 frame_time = fg_frame_time;

    // This frame's place in the order it is shown in.
    const auto deliver = TakeTurn().deliver;
    const std::shared_ptr<FrameGenerationOrder> order = fg_order;
    const u32 epoch = order->epoch.load(std::memory_order_acquire);
    const u64 generation = fg_generation;
    id<MTLCommandQueue> queue = instance.GetCommandQueue();
    // With the Metal 4 renderer the frames are written on the Metal 4 queue, and show runs once
    // that work is done (from its completion handlers). What show itself draws (a VideoToolbox
    // frame, or the frames without display-driven pacing) goes into a Metal 4 lane of its own.
    const bool frames_done = scheduler.UsesMetal4();
    if (frames_done && !fg_show_lane && !fg_show_lane_failed) {
        fg_show_lane = Metal4::Lane::Create(instance.GetDevice());
        fg_show_lane_failed = !fg_show_lane; // show uses the classic queue then
    }
    const std::shared_ptr<Metal4::Lane> show_lane = frames_done ? fg_show_lane : nullptr;
    if (fg_event == nil) {
        fg_event = [instance.GetDevice() newEvent];
    }
    id<MTLEvent> present_event = fg_event;
    const std::shared_ptr<DisplayPacer> pacer = paced ? fg_pacer : nullptr;
    fg_made_index = (fg_made_index + 1) % FG_MADE;
    // (Not for a frame the display link puts together, and none is needed without a made one.)
    id<MTLTexture> made_texture =
        (use_fx || make_vt) && !made_screens ? MadePicture(fg_made_index) : nil;
    std::shared_ptr<const ScreenDraws> real_screens;
    if (compare && fx_metal4 && !make_vt && (!use_fx || (raw_frame != nil && made_texture != nil))) {
        if (use_fx) {
            made_screens = CompareFrames(raw_frame, made_texture);
            if (!fx_comparison_logged) {
                LOG_INFO(Render, "MetalFX comparison: raw {}x{} first, finished frame second. "
                                 "Game motion enabled {}, optical flow enabled {}, game depth enabled {}",
                         raw_frame.width, raw_frame.height, GetQualityOptions().game_motion,
                         GetQualityOptions().frame_generation_flow,
                         GetQualityOptions().frame_generation_depth);
                fx_comparison_logged = true;
            }
        }
        real_screens = CompareFrames(nil, current);
    }
    id<MTLRenderPipelineState> color_pipeline = present_pipeline;
    id<MTLSamplerState> color_sampler = present_samplers[0];
    id<MTLRenderPipelineState> ycbcr_pipeline = fg_from_ycbcr;
    id<MTLSamplerState> ycbcr_sampler = fg_sampler;
    const auto interpolate = g_fg_hooks.interpolate;
    const s32 made_sharpness = MadeFrameSharpness(true);
#if AZAHAR_HAS_METALFX
    // A VideoToolbox frame while MetalFX frame interpolation is chosen (it could not make this
    // one): its upscaler is made the first time it is needed.
    if (make_vt && !fg_upscale_tried) {
        PrepareFrameGenerationUpscaler();
    }
    id<MTLFXSpatialScaler> scaler = fg_upscale.scaler;
    id scaler4 = fg_upscale.scaler4;
    id<MTLTexture> scaler_input = fg_upscale.input;
    id<MTLTexture> scaler_output = fg_upscale.output;
    const u32 scaler_width = fg_upscale.in_width;
    const u32 scaler_height = fg_upscale.in_height;
#endif

    // Shows the made frame (when there is one) and the real one. Runs on a callback thread, which
    // is where the waits for drawables happen, not on the emulation thread.
    const auto show = std::make_shared<std::function<void(bool)>>([=](bool made) {
        if (order->epoch.load(std::memory_order_acquire) != epoch) {
            return; // Given up on: a newer frame owns the screen now
        }
        g_interpolation.NoteShown(CACurrentMediaTime() - arrived);
        made = made && (use_fx || (between_luma != nil && between_chroma != nil));
        if (paced && frames_done && (!made || use_fx)) {
            // On the Metal 4 queue the frames are finished by now (this runs from the completion
            // of the made frame's submit, or of the game's): nothing to draw here (MetalFX wrote
            // the made frame whole) and nothing for the display link to wait for.
            made = made && (made_screens != nullptr || made_texture != nil);
            DisplayPacer::Frame between{made_texture, width, height, nil, 0};
            between.screens = made_screens;
            DisplayPacer::Frame real{current, width, height, nil, 0};
            real.screens = real_screens;
            pacer->Push(made ? &between : nullptr, std::move(real), interval);
            return;
        }
        // With the Metal 4 renderer on frame generation's own Metal 4 lane (this runs one frame
        // at a time, see FrameGenerationOrder), else the classic queue.
        if (show_lane != nullptr) {
            show_lane->MarkFrameGeneration(); // Not the game's GPU time
        }
        id<MTLCommandBuffer> buffer =
            show_lane != nullptr ? show_lane->CommandBufferAdapter() : [queue commandBuffer];
        std::vector<std::pair<id<CAMetalDrawable>, double>> presents;
        // A drawable drawn into: on Metal 4 the pass into it waits until the display is done
        // with it.
        const auto use_drawable = [&](id<CAMetalDrawable> drawable) {
            if (show_lane != nullptr && drawable != nil) {
                show_lane->UseDrawable(drawable);
            }
        };
        // Presented once the GPU has drawn it (at a time, when given): on Metal 4 the drawable
        // itself, after the submit and the queue's signal for it.
        const auto queue_present = [&](id<CAMetalDrawable> drawable, double at) {
            if (show_lane != nullptr) {
                presents.emplace_back(drawable, at);
            } else if (at > 0.0) {
                [buffer presentDrawable:drawable atTime:at];
            } else {
                [buffer presentDrawable:drawable];
            }
        };
        const auto commit = [&] {
            if (show_lane == nullptr) {
                [buffer commit];
                return;
            }
            show_lane->Submit(!presents.empty());
            for (const auto& [drawable, at] : presents) {
                show_lane->SignalDrawable(drawable);
                if (at > 0.0) {
                    [drawable presentAtTime:at];
                } else {
                    [drawable present];
                }
            }
        };
        const auto begin = [&](id<MTLTexture> to) {
            MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
            pass.colorAttachments[0].texture = to;
            pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
            pass.colorAttachments[0].storeAction = MTLStoreActionStore;
            return [buffer renderCommandEncoderWithDescriptor:pass];
        };
        // The planes of the made frame as a color picture over the whole target or viewport.
        const auto draw_planes = [&](id<MTLRenderCommandEncoder> draw, MTLViewport viewport) {
            [draw setRenderPipelineState:ycbcr_pipeline];
            [draw setViewport:viewport];
            [draw setFragmentTexture:between_luma atIndex:0];
            [draw setFragmentTexture:between_chroma atIndex:1];
            [draw setFragmentSamplerState:ycbcr_sampler atIndex:0];
            [draw drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        };

        // Both before anything is drawn. Waiting for one can take up to a second, enough for this
        // frame to be given up on in the meantime (the size changed, the game closes): then it
        // must not come on screen after what replaced it.
        id<CAMetalDrawable> drawable_between = nil;
        id<CAMetalDrawable> drawable_current = nil;
        if (!paced) {
            @autoreleasepool {
                if (made) {
                    drawable_between = [target nextDrawable];
                }
                drawable_current = [target nextDrawable];
            }
            if (order->epoch.load(std::memory_order_acquire) != epoch) {
                return;
            }
            use_drawable(drawable_between);
            use_drawable(drawable_current);
            made = drawable_between != nil;
        }
        if (made && paced) {
            made = made_texture != nil;
        }
        if (made && use_fx) {
            // The interpolator wrote the whole picture. For display-driven pacing it is already
            // in the made texture, otherwise it is drawn onto the drawable.
            if (!paced) {
                id<MTLRenderCommandEncoder> draw = begin(drawable_between.texture);
                EncodeFullscreen(draw, color_pipeline, color_sampler, made_texture, width, height);
                [draw endEncoding];
            }
        } else if (made) {
            bool scaled = false;
#if AZAHAR_HAS_METALFX
            // (On Metal 4 only with its Metal 4 scaler.)
            if (scaler != nil && (show_lane == nullptr || scaler4 != nil)) {
                if (@available(iOS 16.0, macOS 13.0, *)) {
                    // The made frame in color at its own size, then scaled up by MetalFX.
                    id<MTLRenderCommandEncoder> convert = begin(scaler_input);
                    draw_planes(convert,
                                MTLViewport{0.0, 0.0, static_cast<double>(scaler_width),
                                            static_cast<double>(scaler_height), 0.0, 1.0});
                    [convert endEncoding];
                    if (show_lane != nullptr) {
                        // MetalFX's Metal 4 scaler, its textures resident in the lane.
                        [scaler4 setValue:scaler_input forKey:@"colorTexture"];
                        [scaler4 setValue:scaler_output forKey:@"outputTexture"];
                        [scaler4 setValue:@(scaler_width) forKey:@"inputContentWidth"];
                        [scaler4 setValue:@(scaler_height) forKey:@"inputContentHeight"];
                        ((void (*)(id, SEL, id))objc_msgSend)(
                            scaler4, NSSelectorFromString(@"encodeToCommandBuffer:"),
                            show_lane->CommandBufferForEffect(scaler4));
                    } else {
                        scaler.colorTexture = scaler_input;
                        scaler.outputTexture = scaler_output;
                        scaler.inputContentWidth = scaler_width;
                        scaler.inputContentHeight = scaler_height;
                        [scaler encodeToCommandBuffer:buffer];
                    }
                    scaled = true;
                }
            }
#endif
            id<MTLRenderCommandEncoder> draw =
                begin(paced ? made_texture : drawable_between.texture);
            // Around the screens (borders, background) the real frame, over them the made one. The
            // real frame is not drawn under the made one: that part of the target would be
            // written twice.
            EncodeAround(draw, color_pipeline, color_sampler, current, width, height, area_x,
                         area_y, area_width, area_height);
#if AZAHAR_HAS_METALFX
            if (scaled) {
                EncodeRect(draw, color_pipeline, color_sampler, scaler_output, width, height,
                           area_x, area_y, area_width, area_height, 0.0f, 0.0f, 1.0f, 1.0f,
                           made_sharpness);
            }
#endif
            if (!scaled) {
                draw_planes(draw, MTLViewport{area_x, area_y, area_width, area_height, 0.0, 1.0});
            }
            if (vt_alpha != nil && overlay_pipeline != nil) {
                // The per-pixel 2D mask: the real frame where it or the one before has text, a
                // menu or a HUD (VideoToolbox morphs them as scrambled pieces).
                const std::array<ScreenRectVertex, 4> vertices{{
                    ScreenRectVertex(area_x, area_y, 0.0f, 0.0f),
                    ScreenRectVertex(area_x + area_width, area_y, 1.0f, 0.0f),
                    ScreenRectVertex(area_x, area_y + area_height, 0.0f, 1.0f),
                    ScreenRectVertex(area_x + area_width, area_y + area_height, 1.0f, 1.0f),
                }};
                // fill_color: the area in the real picture (its texture coordinates).
                const PresentUniforms uniforms = {
                    .o_resolution = {width, height, 1.0f / width, 1.0f / height},
                    .fill_color = {area_x / width, area_y / height, area_width / width,
                                   area_height / height},
                };
                [draw setRenderPipelineState:overlay_pipeline];
                [draw setViewport:MTLViewport{0.0, 0.0, width, height, 0.0, 1.0}];
                [draw setVertexBytes:vertices.data()
                              length:sizeof(ScreenRectVertex) * vertices.size()
                             atIndex:0];
                [draw setVertexBytes:&uniforms length:sizeof(uniforms) atIndex:1];
                [draw setFragmentBytes:&uniforms length:sizeof(uniforms) atIndex:1];
                [draw setFragmentTexture:current atIndex:0];
                [draw setFragmentTexture:vt_alpha atIndex:1];
                [draw drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
            }
            [draw endEncoding];
        }

        if (paced) {
            // The display link shows them, the made frame first. The composition goes to the GPU
            // before the frames are handed over, so it is done before the display link draws them.
            // The display link draws them on a queue of its own once this event says they are
            // finished, instead of behind the next frames of the game on this queue.
            const u64 value = order->event_value.fetch_add(1, std::memory_order_relaxed) + 1;
            [buffer encodeSignalEvent:present_event value:value];
            commit();
            const DisplayPacer::Frame between{made_texture, width, height, present_event, value};
            pacer->Push(made ? &between : nullptr, {current, width, height, present_event, value},
                        interval);
            return;
        }

        if (drawable_current != nil) {
            id<MTLRenderCommandEncoder> draw = begin(drawable_current.texture);
            EncodeFullscreen(draw, color_pipeline, color_sampler, current, width, height);
            [draw endEncoding];
        }

        // When the frames reach the screen. The made frame goes half a frame of the game after the
        // previous real frame and the real frame half a frame after it, so the frames are evenly
        // spaced however long making the frame took. The schedule moves a little earlier with
        // every frame until making a frame is only just in time, which keeps the delay as small as
        // the interpolation allows.
        const double now = CACurrentMediaTime();
        // A little ahead, the GPU still has to draw the frames.
        const double soonest = now + 0.004;
        double previous_real = order->last_real_time.load(std::memory_order_relaxed);
        if (previous_real < now - 0.1) {
            previous_real = 0.0; // After a pause or a stretch without frame generation
        }
        double real_time;
        if (made) {
            double made_time = previous_real > 0.0 ? previous_real + interval * 0.5 - 0.0003
                                                   : soonest;
            made_time = std::max(made_time, soonest);
            // Never more than a frame of the game behind the game.
            if (made_time > arrived + interval) {
                made_time = std::max(soonest, arrived + interval);
            }
            real_time = made_time + interval * 0.5;
            [drawable_between addPresentedHandler:^(id<MTLDrawable> presented) {
              RecordPresentedTime(presented.presentedTime);
            }];
            queue_present(drawable_between, made_time);
        } else {
            // Not before a frame that is already on its way.
            real_time = std::max(now, previous_real > 0.0 ? previous_real + 0.008 : now);
        }
        if (drawable_current != nil) {
            [drawable_current addPresentedHandler:^(id<MTLDrawable> presented) {
              RecordPresentedTime(presented.presentedTime);
            }];
            queue_present(drawable_current, real_time > now ? real_time : 0.0);
            order->last_real_time.store(real_time, std::memory_order_relaxed);
        }
        commit();
    });

    // The stages of making frames (GPU Pass Timing).
    if (const u32 frames = g_fx_stage_frames.load(std::memory_order_relaxed); frames >= 300) {
        std::array<double, 5> ms{};
        for (std::size_t i = 0; i < ms.size(); ++i) {
            ms[i] = static_cast<double>(g_fx_stage_ns[i].exchange(0, std::memory_order_relaxed)) /
                    1e6 / frames;
        }
        g_fx_stage_frames.fetch_sub(frames, std::memory_order_relaxed);
        LOG_INFO(Render,
                 "Frame generation GPU time per made frame over {} frames: {} {:.2f} ms, {} "
                 "{:.2f} ms, {} {:.2f} ms, {} {:.2f} ms, {} {:.2f} ms (total {:.2f} ms)",
                 frames, FX_STAGE_NAMES[0], ms[0], FX_STAGE_NAMES[1], ms[1], FX_STAGE_NAMES[2],
                 ms[2], FX_STAGE_NAMES[3], ms[3], FX_STAGE_NAMES[4], ms[4],
                 ms[0] + ms[1] + ms[2] + ms[3] + ms[4]);
    }

    // Once the GPU has the picture in the planes, the interpolation makes the frame between the
    // previous one and this one; without a previous frame only this one is shown.
    if (use_fx) {
        // The interpolator's own buffer: the frame is shown when the GPU has made it.
        const std::shared_ptr<std::atomic<double>> frame_start = fx_frame_start;
        const std::shared_ptr<std::atomic<double>> stage_end = fx_stage_end;
        const std::shared_ptr<Metal4::StageClock> stage_clock = std::move(fx_stage_clock);
        const bool time_stages = fx_time_stages && !fx_metal4;
        [fx_buffer addCompletedHandler:^(id<MTLCommandBuffer> done) {
          if (done.status != MTLCommandBufferStatusCompleted) {
              if (order->epoch.load(std::memory_order_acquire) == epoch) {
                  order->reset_history.store(true, std::memory_order_relaxed);
                  order->failures.fetch_add(1, std::memory_order_relaxed);
              }
              deliver([show] { (*show)(false); });
              return;
          }
          // From when its own work began: the buffer starts by waiting for the game's frame
          // (fx_event), which counts as the game's time, not as making the frame.
          const double end = done.GPUEndTime;
          double start = done.GPUStartTime;
          if (time_stages) {
              // The last of the stages (EndFxStage): putting the frame together, from the end of
              // the stage before.
              const double from =
                  std::max(start, stage_end ? stage_end->load(std::memory_order_relaxed) : 0.0);
              if (end > from) {
                  g_fx_stage_ns[4].fetch_add(static_cast<u64>((end - from) * 1e9),
                                             std::memory_order_relaxed);
              }
              g_fx_stage_frames.fetch_add(1, std::memory_order_relaxed);
              const double first = frame_start ? frame_start->load(std::memory_order_relaxed)
                                               : 0.0;
              if (first > 0.0 && first < start) {
                  start = first;
              }
          }
          const double game_end = Stats().game_end.load(std::memory_order_relaxed);
          if (game_end > start && game_end < end) {
              start = game_end;
          }
          double known_end = Stats().interpolation_end.load(std::memory_order_relaxed);
          while (known_end < end && !Stats().interpolation_end.compare_exchange_weak(
                                        known_end, end, std::memory_order_relaxed)) {
          }
          const double gpu_seconds = end - start;
          if (stage_clock != nullptr) {
              NoteFxStages(Metal4::ReadStageClock(*stage_clock), gpu_seconds);
          }
          if (gpu_seconds > 0.0) {
              g_interpolation.NoteGpuMade(gpu_seconds);
              Stats().fg_ns.fetch_add(static_cast<u64>(gpu_seconds * 1e9),
                                      std::memory_order_relaxed);
              Stats().adapt_fg_ns.fetch_add(static_cast<u64>(gpu_seconds * 1e9),
                                            std::memory_order_relaxed);
          }
          Stats().fg_made.fetch_add(1, std::memory_order_relaxed);
          Stats().adapt_fg_made.fetch_add(1, std::memory_order_relaxed);
          order->failures.store(0, std::memory_order_relaxed);
          deliver([show] { (*show)(true); });
        }];
        // The game's next frame starts on the GPU once the made frame is done. On two queues the
        // two ran side by side and each took the other's time: in busy scenes a made frame that
        // needs about 9 ms of the GPU was done only after 19 ms, past the half frame it has, and
        // was dropped. One after the other the made frame is in time, and the game's frame, which
        // has a whole frame's time, still is.
        // (On the Metal 4 queue they are in one queue already, and the made frame is submitted
        // with the Flush below.)
        if (!fx_metal4) {
            if (fx_done_event != nil) {
                fx_done_value++;
                [fx_buffer encodeSignalEvent:fx_done_event value:fx_done_value];
                [scheduler.CommandBuffer() encodeWaitForEvent:fx_done_event value:fx_done_value];
                scheduler.NoteWaitForInterpolation();
            }
            [fx_buffer commit];
        }
    }
    const bool by_metalfx = fg_metalfx;
    order->on_gpu.fetch_add(1, std::memory_order_acq_rel);
    [scheduler.CommandBuffer() addCompletedHandler:^(id<MTLCommandBuffer>) {
      order->on_gpu.fetch_sub(1, std::memory_order_acq_rel);
      if (use_fx) {
          return;
      }
      const double picture_done = CACurrentMediaTime();
      if (make_vt || !by_metalfx) {
          g_interpolation.NotePicture(picture_done - arrived); // One for VideoToolbox
      }
      if (!make_vt) {
          deliver([show] { (*show)(false); });
          return;
      }
      if (order->epoch.load(std::memory_order_acquire) != epoch) {
          return; // Given up on
      }
      // With two frames pending already, VideoToolbox would only come to this one later, and those
      // after it later still: the real frame is shown without it.
      const auto ticket = g_interpolation.Begin(picture_done);
      if (!ticket) {
          deliver([show] { (*show)(false); });
          return;
      }
      const auto start = std::chrono::steady_clock::now();
      // The slots' generation: a frame given up on in the meantime does not start in the slots of
      // the frames after it.
      const bool started = interpolate(previous, source, destination, previous_time, frame_time,
                                       generation,
                                       [show, start, order, epoch, deliver, ticket](bool ok) {
          g_interpolation.End(*ticket, CACurrentMediaTime(), ok);
          if (order->epoch.load(std::memory_order_acquire) != epoch) {
              return; // Given up on: neither shown nor counted
          }
          if (ok) {
              const auto took = std::chrono::steady_clock::now() - start;
              const u64 took_ns = static_cast<u64>(
                  std::chrono::duration_cast<std::chrono::nanoseconds>(took).count());
              Stats().fg_ns.fetch_add(took_ns, std::memory_order_relaxed);
              Stats().adapt_fg_ns.fetch_add(took_ns, std::memory_order_relaxed);
              Stats().fg_made.fetch_add(1, std::memory_order_relaxed);
              Stats().fg_made_vt.fetch_add(1, std::memory_order_relaxed);
              Stats().adapt_fg_made.fetch_add(1, std::memory_order_relaxed);
              order->failures.store(0, std::memory_order_relaxed);
          } else {
              order->failures.fetch_add(1, std::memory_order_relaxed);
          }
          deliver([show, ok] { (*show)(ok); });
      });
      if (started) {
          g_interpolation.Called(*ticket, CACurrentMediaTime());
      } else {
          g_interpolation.End(*ticket, CACurrentMediaTime(), false);
          deliver([show] { (*show)(false); });
      }
    }];
    scheduler.Flush();

    fg_prev = static_cast<int>(fg_cur);
    fg_prev_color = static_cast<int>(fg_color_index);
    fg_cur = (fg_cur + 1) % fg_slots;
}

void RendererMetal::NoteFrameRhythm() {
    // A new frame of the game: count how many refreshes the previous one lasted.
    if (Core::PerfStats::game_frames_updated) {
        const u32 lasted = std::clamp(fg_swaps - rhythm_last_swaps, 1u, 4u);
        rhythm_last_swaps = fg_swaps;
        rhythm[lasted - 1]++;

        // Steady 30 FPS. A 30 FPS game hands over a frame after 1 or 3 refreshes now and then
        // (several times a second), which must not count as 60 FPS: it takes a smoothed cadence
        // of 1.8 to start and below 1.4, or three single-refresh frames in a row, to stop.
        steady_cadence = steady_cadence * 0.85f + static_cast<f32>(lasted) * 0.15f;
        steady_short_run = lasted == 1 ? steady_short_run + 1 : 0;
        const bool was_active = steady_active;
        // Once stopped it waits 3 seconds of the game (180 refreshes) before starting again:
        // scenes that switch between 30 and 60 FPS every few frames made it stop and start
        // several times a second, and each switch is a small hitch.
        constexpr u32 RESTART_AFTER_SWAPS = 180;
        if (!steady_active) {
            steady_active = steady_cadence >= 1.8f && lasted >= 2 &&
                            fg_swaps - steady_exit_swap >= RESTART_AFTER_SWAPS;
        } else if (steady_cadence < 1.4f || steady_short_run >= 3) {
            steady_active = false;
            steady_exit_swap = fg_swaps;
        }
        if (steady_active != was_active && GetQualityOptions().steady_thirty) {
            LOG_INFO(Render, "Steady 30 FPS: {}", steady_active
                                                      ? "the game draws at 30 FPS, each of its "
                                                        "frames is shown for two refreshes"
                                                      : "the game draws faster than 30 FPS again");
        }
    }
    const auto now = std::chrono::steady_clock::now();
    if (now - rhythm_start < std::chrono::seconds{1}) {
        return;
    }
    rhythm_start = now;
    const auto counts = std::exchange(rhythm, {});
    // Only uneven seconds, and not while fast-forwarding or slowed down (Sync Speed to Display
    // runs a little above 100%).
    const int kinds = (counts[0] > 0) + (counts[1] > 0) + (counts[2] > 0) + (counts[3] > 0);
    if (kinds < 2 || std::abs(Settings::GetFrameLimit() - 100.0) > 1.0) {
        return;
    }
    const int hold = FrameHold();
    LOG_INFO(Render,
             "Game frame rhythm: {} frames lasted 1 refresh of the 3DS, {} lasted 2, {} lasted "
             "3, {} lasted 4 or more{}",
             counts[0], counts[1], counts[2], counts[3],
             hold > 0 ? fmt::format(" ({}: each is shown for {})",
                                    GetQualityOptions().frame_cap > 0 ? "frame cap on"
                                                                      : "Steady 30 FPS",
                                    hold)
                      : std::string{});
}

int RendererMetal::FrameHold() const {
    const QualityOptions& options = GetQualityOptions();
    if (!options.display_sync) {
        return 0;
    }
    if (options.frame_cap > 0) {
        return options.frame_cap;
    }
    // Not with frame generation (it has its own handling of 30 FPS games), and not while fast
    // forwarding or slowed down, where the frames do not come at the game's pace.
    const double limit = Settings::GetFrameLimit();
    if (options.steady_thirty && steady_active && options.frame_generation == 0 && limit > 0.0 &&
        limit <= 110.0) {
        return 2;
    }
    return 0;
}

bool RendererMetal::RenderDisplaySynced(CAMetalLayer* target,
                                        const Layout::FramebufferLayout& layout) {
    if (!StartPacer(target) || !fg_pacer) {
        return false;
    }
    id<MTLDevice> device = instance.GetDevice();
    if (ds_width != layout.width || ds_height != layout.height) {
        ds_color.fill(nil);
        ds_width = layout.width;
        ds_height = layout.height;
    }

    // How long this frame of the game lasts: as many of the game's refreshes as swaps went by.
    // With the frame cap every frame gets the same time, the waiting frames absorb the
    // unevenness of the game's own timing.
    const u32 swaps = std::clamp(fg_swaps - plain_last_swaps, 1u, 4u);
    plain_last_swaps = fg_swaps;
    const int hold = FrameHold();
    const u32 held = hold > 0 ? static_cast<u32>(hold) : swaps;

    scheduler.Flush();
    scheduler.MarkPresentation();
#if AZAHAR_HAS_METALFX
    PrepareUpscaling(layout);
#endif
    // The screens are written down and drawn by the display link, straight into the display's
    // texture. Drawn into a texture of their own first, which the display link then drew into the
    // display's, every frame filled the whole display twice (7.6 million pixels and 45 MB of
    // memory traffic on an iPhone 16 Pro Max, the game's own picture is 1 million at 3x).
    AzaharScreenRecorder* recorder = [AzaharScreenRecorder new];
    recorder->screens = std::make_shared<ScreenDraws>();
    recorder->screens->background =
        MTLClearColorMake(Settings::values.bg_red.GetValue(), Settings::values.bg_green.GetValue(),
                          Settings::values.bg_blue.GetValue(), 1.0);
    DrawScreens((id<MTLRenderCommandEncoder>)(id)recorder, layout);
#if AZAHAR_HAS_METALFX
    upscale_pass = UpscalePass::Off;
#endif
    const std::shared_ptr<ScreenDraws> screens = recorder->screens;
    // Not with a shader of the user's: it may take long, and the display link's part has to be
    // short to make its refresh. Nor with pictures so large that copying them takes as much.
    const bool direct =
        custom_post_pipeline == nil &&
        KeepScreenTextures(*screens, static_cast<u64>(layout.width) * layout.height);
    if (ds_direct_logged != (direct ? 1 : 0)) {
        ds_direct_logged = direct ? 1 : 0;
        LOG_INFO(Render, "Display sync: the screens are drawn {}",
                 direct ? "straight into the display's texture"
                        : "into a texture of their own first, then into the display's");
    }
    id<MTLTexture> current = nil;
    if (direct) {
        // The textures of the other way go after a while without it.
        if (++ds_color_idle == 600) {
            ds_color.fill(nil);
        }
    } else {
        ds_color_idle = 0;
        // The next picture the display link is not using: not the one on screen, which it presents
        // again at every refresh without a new frame (Present Every Refresh), and none that is
        // waiting. Picking the next one in turn drew over the picture on screen when the frames
        // came faster than the display took them, which then showed half-drawn. Frames waiting
        // beyond what the display link keeps are let go first, it would drop them anyway.
        {
            std::scoped_lock lock{fg_pacer->mutex};
            while (fg_pacer->waiting.size() > 1 + fg_pacer->min_waiting) {
                fg_pacer->waiting.pop_front();
            }
            for (u32 tries = 0; tries < DS_COLORS; ++tries) {
                ds_index = (ds_index + 1) % DS_COLORS;
                if (ds_color[ds_index] == nil || !fg_pacer->Uses(ds_color[ds_index])) {
                    break;
                }
            }
        }
        if (ds_color[ds_index] == nil) {
            MTLTextureDescriptor* desc =
                [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                   width:layout.width
                                                                  height:layout.height
                                                               mipmapped:NO];
            desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
            desc.storageMode = MTLStorageModePrivate;
            ds_color[ds_index] = [device newTextureWithDescriptor:desc];
            if (ds_color[ds_index] == nil) {
                return false;
            }
        }
        current = ds_color[ds_index];
        MTLRenderPassDescriptor* desc = [MTLRenderPassDescriptor renderPassDescriptor];
        desc.colorAttachments[0].texture = current;
        desc.colorAttachments[0].loadAction = MTLLoadActionClear;
        desc.colorAttachments[0].storeAction = MTLStoreActionStore;
        desc.colorAttachments[0].clearColor = screens->background;
        scheduler.SetPassLabel("present (display sync)");
        id<MTLRenderCommandEncoder> encoder = scheduler.BeginRendering(desc);
        EncodeScreens(encoder, *screens);
        scheduler.EndEncoding();
    }
    // The display link draws it on a queue of its own once this event says it is finished.
    if (ds_event == nil) {
        // Shared: the display link reads how far it got (signaledValue).
        ds_event = [device newSharedEvent];
    }
    ds_event_value++;
    [scheduler.CommandBuffer() encodeSignalEvent:ds_event value:ds_event_value];
    scheduler.Flush();

    const double limit = Settings::GetFrameLimit();
    const double frame = limit > 0.0 ? (1.0 / 59.83) * 100.0 / limit : 1.0 / 60.0;
    DisplayPacer::Frame shown;
    shown.texture = current;
    shown.width = static_cast<float>(layout.width);
    shown.height = static_cast<float>(layout.height);
    shown.event = ds_event;
    shown.value = ds_event_value;
    if (direct) {
        shown.screens = screens;
    }
    // Hands it over, with the mutex held.
    const auto hand_over = [pacer = fg_pacer, slot = frame * held](DisplayPacer::Frame next) {
        // The display link shows it once the frame before it has been on screen for its time.
        pacer->slot = slot;
        pacer->last_alone = false;
        pacer->waiting.push_back(std::move(next));
        // More than the display link keeps: it would drop the oldest anyway.
        while (pacer->waiting.size() > 1 + pacer->min_waiting) {
            pacer->waiting.pop_front();
        }
    };
    if (fg_order->busy.load(std::memory_order_acquire) != 0) {
        // Frame generation is still making the frames before this one (the game drew faster than
        // 30 FPS for a moment, after a hitch for example). Handed over now it got ahead of them,
        // and an older picture came on screen after it: a flash of a frame that did not belong
        // there. It takes its turn after them, unless one of them never seems to come.
        const double since = fg_order->busy_since.load(std::memory_order_relaxed);
        const double waited = since > 0.0 ? CACurrentMediaTime() - since : 0.0;
        if (waited < 0.2) {
            const u64 value = shown.value;
            {
                std::scoped_lock lock{fg_pacer->mutex};
                fg_pacer->behind.push_back(std::move(shown));
                // No more than the display link would keep, each holds on to its textures.
                while (fg_pacer->behind.size() > 1 + fg_pacer->min_waiting) {
                    fg_pacer->behind.pop_front();
                }
            }
            Stats().fg_in_line.fetch_add(1, std::memory_order_relaxed);
            TakeTurn().deliver([pacer = fg_pacer, hand_over, value] {
                std::scoped_lock lock{pacer->mutex};
                while (!pacer->behind.empty() && pacer->behind.front().value <= value) {
                    DisplayPacer::Frame next = std::move(pacer->behind.front());
                    pacer->behind.pop_front();
                    hand_over(std::move(next));
                }
            });
            return true;
        }
        LOG_WARNING(Render, "Frame generation: a frame did not finish in {:.0f} ms and held back "
                            "the frames after it, giving it up",
                    waited * 1000.0);
        GiveUpOnFrames(true);
    }
    std::scoped_lock lock{fg_pacer->mutex};
    hand_over(std::move(shown));
    return true;
}

bool RendererMetal::KeepScreenTextures(ScreenDraws& screens, u64 shown_pixels) {
    // Those of our own are only drawn over once no frame needs them any more (NextOutput). The
    // game draws over its pictures whenever it likes, and the texture cache hands their textures
    // to others.
    const auto ours = [&](id<MTLTexture> texture) {
        if (texture == nil || texture == taa_output) {
            return true;
        }
#if AZAHAR_HAS_METALFX
        for (const UpscaleSlot& slot : upscale_slots) {
            if (texture == slot.output) {
                return true;
            }
        }
#endif
        return false;
    };
    std::vector<std::pair<id<MTLTexture>, id<MTLTexture>>> copies; // The picture and its copy
    u64 copied_pixels = 0;
    for (const ScreenDraws::Draw& draw : screens.draws) {
        for (id<MTLTexture> texture : draw.textures) {
            const bool known = std::any_of(copies.begin(), copies.end(),
                                           [&](const auto& copy) { return copy.first == texture; });
            if (known || ours(texture)) {
                continue;
            }
            if (texture.textureType != MTLTextureType2D || texture.sampleCount != 1) {
                return false;
            }
            copies.emplace_back(texture, nil);
            copied_pixels += static_cast<u64>(texture.width) * texture.height;
        }
    }
    if (copied_pixels * 6 > shown_pixels * 5) {
        return false;
    }
    if (copies.empty()) {
        return true;
    }
    {
        std::scoped_lock lock{fg_pacer->mutex};
        // Those of sizes that went out of use.
        if (ds_copies.size() > 16) {
            std::erase_if(ds_copies,
                          [&](id<MTLTexture> texture) { return !fg_pacer->Uses(texture); });
        }
        for (auto& [texture, copy] : copies) {
            for (id<MTLTexture> candidate : ds_copies) {
                const bool taken = std::any_of(copies.begin(), copies.end(), [&](const auto& c) {
                    return c.second == candidate;
                });
                if (!taken && candidate.width == texture.width &&
                    candidate.height == texture.height &&
                    candidate.pixelFormat == texture.pixelFormat && !fg_pacer->Uses(candidate)) {
                    copy = candidate;
                    break;
                }
            }
        }
    }
    for (auto& [texture, copy] : copies) {
        if (copy == nil) {
            MTLTextureDescriptor* desc =
                [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:texture.pixelFormat
                                                                   width:texture.width
                                                                  height:texture.height
                                                               mipmapped:NO];
            desc.usage = MTLTextureUsageShaderRead;
            desc.storageMode = MTLStorageModePrivate;
            copy = [instance.GetDevice() newTextureWithDescriptor:desc];
            if (copy == nil) {
                return false;
            }
            SetLabel(copy, "screen for the display");
            ds_copies.push_back(copy);
        }
    }
    id<MTLBlitCommandEncoder> blit = scheduler.BlitEncoder();
    for (const auto& [texture, copy] : copies) {
        [blit copyFromTexture:texture
                  sourceSlice:0
                  sourceLevel:0
                 sourceOrigin:MTLOriginMake(0, 0, 0)
                   sourceSize:MTLSizeMake(texture.width, texture.height, 1)
                    toTexture:copy
             destinationSlice:0
             destinationLevel:0
            destinationOrigin:MTLOriginMake(0, 0, 0)];
    }
    scheduler.EndEncoding();
    for (ScreenDraws::Draw& draw : screens.draws) {
        for (id<MTLTexture> __strong& texture : draw.textures) {
            for (const auto& [original, copy] : copies) {
                if (texture == original) {
                    texture = copy;
                    break;
                }
            }
        }
    }
    return true;
}

id<MTLTexture> RendererMetal::NextOutput(std::vector<id<MTLTexture>>& made,
                                         id<MTLTexture> current) {
    if (!fg_pacer || current == nil) {
        return current;
    }
    {
        std::scoped_lock lock{fg_pacer->mutex};
        if (!fg_pacer->Uses(current)) {
            return current;
        }
        if (made.empty()) {
            made.push_back(current);
        }
        for (id<MTLTexture> texture : made) {
            if (texture != current && !fg_pacer->Uses(texture)) {
                return texture;
            }
        }
    }
    MTLTextureDescriptor* desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:current.pixelFormat
                                                           width:current.width
                                                          height:current.height
                                                       mipmapped:NO];
    desc.usage = current.usage;
    desc.storageMode = MTLStorageModePrivate;
    id<MTLTexture> texture = [instance.GetDevice() newTextureWithDescriptor:desc];
    if (texture == nil) {
        return current;
    }
    SetLabel(texture, "screen for the display");
    made.push_back(texture);
    return texture;
}

bool RendererMetal::RenderPacedPlain(const Layout::FramebufferLayout& layout) {
    if (!fg_pacer || !fg_ready || layout.width != fg_layout_width ||
        layout.height != fg_layout_height) {
        return false;
    }
    if (fg_order->busy.load(std::memory_order_acquire)) {
        // A pair is still being made: this frame would get ahead of it.
        return true;
    }
    fg_prev = -1;
    fg_color_index = (fg_color_index + 1) % fg_colors;
    id<MTLTexture> current = fg_color[fg_color_index];
    if (current == nil) {
        return false;
    }
    scheduler.Flush();
    scheduler.MarkPresentation();
#if AZAHAR_HAS_METALFX
    PrepareUpscaling(layout);
#endif
    MTLRenderPassDescriptor* desc = [MTLRenderPassDescriptor renderPassDescriptor];
    desc.colorAttachments[0].texture = current;
    desc.colorAttachments[0].loadAction = MTLLoadActionClear;
    desc.colorAttachments[0].storeAction = MTLStoreActionStore;
    desc.colorAttachments[0].clearColor =
        MTLClearColorMake(Settings::values.bg_red.GetValue(), Settings::values.bg_green.GetValue(),
                          Settings::values.bg_blue.GetValue(), 1.0);
    scheduler.SetPassLabel("frame generation picture (plain)");
    id<MTLRenderCommandEncoder> encoder = scheduler.BeginRendering(desc);
    DrawScreens(encoder, layout);
    scheduler.EndEncoding();
#if AZAHAR_HAS_METALFX
    upscale_pass = UpscalePass::Off;
#endif
    // The display link draws it on a queue of its own once this event says it is finished.
    if (ds_event == nil) {
        ds_event = [instance.GetDevice() newSharedEvent];
    }
    ds_event_value++;
    [scheduler.CommandBuffer() encodeSignalEvent:ds_event value:ds_event_value];
    scheduler.Flush();
    std::scoped_lock lock{fg_pacer->mutex};
    fg_pacer->slot = 1.0 / 60.0;
    fg_pacer->last_alone = false;
    fg_pacer->waiting.push_back({current, static_cast<float>(layout.width),
                                 static_cast<float>(layout.height), ds_event, ds_event_value});
    return true;
}

bool RendererMetal::RenderRedrawFrames(CAMetalLayer* target,
                                       const Layout::FramebufferLayout& layout) {
    const ScreenInfo& top = screen_infos[0];
    const auto now = std::chrono::steady_clock::now();
    const bool running = fg_pacer_link != nil && now - rd_last < std::chrono::milliseconds(500);
    const bool pair = top.between != nil && top.between_number != rd_between_number &&
                      layout.top_screen_enabled && !use_fill[0];
    // A new picture without a redrawn one (a menu): it goes alone, and the pacing stays.
    const bool alone = !pair && running && top.picture != rd_picture;
    if (!pair && !alone) {
        return running; // Nothing new: what is queued or on screen stays
    }
    if (!StartPacer(target)) {
        return false;
    }

    // Two pictures no frame on screen or waiting for it shows.
    std::array<id<MTLTexture>, 2> pictures{};
    {
        std::scoped_lock lock{fg_pacer->mutex};
        std::erase_if(rd_pictures, [&](id<MTLTexture> texture) {
            return texture.width != layout.width || texture.height != layout.height;
        });
        for (id<MTLTexture> texture : rd_pictures) {
            if (!fg_pacer->Uses(texture)) {
                if (pictures[0] == nil) {
                    pictures[0] = texture;
                } else {
                    pictures[1] = texture;
                }
            }
            if (pictures[1] != nil) {
                break;
            }
        }
    }
    for (id<MTLTexture> __strong& picture : pictures) {
        if (picture != nil) {
            continue;
        }
        MTLTextureDescriptor* desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:target.pixelFormat
                                                               width:layout.width
                                                              height:layout.height
                                                           mipmapped:NO];
        desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        desc.storageMode = MTLStorageModePrivate;
        picture = [instance.GetDevice() newTextureWithDescriptor:desc];
        if (picture == nil) {
            return false;
        }
        SetLabel(picture, "redraw frames picture");
        rd_pictures.push_back(picture);
    }

    scheduler.Flush();
    scheduler.MarkPresentation();
    // Without upscaling: it keeps one set of pictures per screen.
    const auto compose = [&](id<MTLTexture> into) {
        MTLRenderPassDescriptor* desc = [MTLRenderPassDescriptor renderPassDescriptor];
        desc.colorAttachments[0].texture = into;
        desc.colorAttachments[0].loadAction = MTLLoadActionClear;
        desc.colorAttachments[0].storeAction = MTLStoreActionStore;
        desc.colorAttachments[0].clearColor = MTLClearColorMake(
            Settings::values.bg_red.GetValue(), Settings::values.bg_green.GetValue(),
            Settings::values.bg_blue.GetValue(), 1.0);
        scheduler.SetPassLabel("redraw frames picture");
        id<MTLRenderCommandEncoder> encoder = scheduler.BeginRendering(desc);
        DrawScreens(encoder, layout);
        scheduler.EndEncoding();
    };
    if (pair) {
        const id<MTLTexture> real = screen_infos[0].texture;
        screen_infos[0].texture = screen_infos[0].between;
        compose(pictures[0]);
        screen_infos[0].texture = real;
    }
    compose(pictures[1]);
    if (ds_event == nil) {
        ds_event = [instance.GetDevice() newSharedEvent];
    }
    ds_event_value++;
    [scheduler.CommandBuffer() encodeSignalEvent:ds_event value:ds_event_value];
    scheduler.Flush();

    // The time from one picture of the game to the next, in whole refreshes of the 3DS when it
    // is close to one.
    const double since = std::chrono::duration<double>(now - rd_last).count();
    rd_last = now;
    if (since > 0.012 && since < 0.1) {
        rd_interval = rd_interval * 0.8 + since * 0.2;
    }
    const double refreshes = std::max(std::round(rd_interval * 59.83), 1.0);
    const double nominal = refreshes / 59.83;
    const double interval =
        std::abs(rd_interval - nominal) < nominal * 0.08 ? nominal : rd_interval;
    const float width = static_cast<float>(layout.width);
    const float height = static_cast<float>(layout.height);
    const DisplayPacer::Frame between{pictures[0], width, height, ds_event, ds_event_value};
    DisplayPacer::Frame current{pictures[1], width, height, ds_event, ds_event_value};
    fg_pacer->Push(pair ? &between : nullptr, std::move(current), interval);
    rd_between_number = top.between_number;
    rd_picture = top.picture;

    rd_pairs += pair ? 1 : 0;
    rd_alone += pair ? 0 : 1;
    if (rd_pairs + rd_alone >= 300) {
        LOG_INFO(Render,
                 "Redraw frames: {} pictures of the game shown with one in between, {} alone, "
                 "{:.1f} ms apart",
                 rd_pairs, rd_alone, rd_interval * 1000.0);
        rd_pairs = rd_alone = 0;
    }
    return true;
}

bool RendererMetal::StartPacer(CAMetalLayer* layer) {
    if (@available(iOS 17.0, macOS 14.0, tvOS 17.0, *)) {
        const QualityOptions& options = GetQualityOptions();
        const int hz = std::clamp(options.display_hz, 60, 120);
        const u32 min_waiting =
            options.frame_generation > 0 && options.frame_generation_buffer ? 2u : 1u;
        // Not with frame generation: it already presents a frame every second refresh, and the
        // copies took GPU time from making frames, which turned frame generation off (Adaptive,
        // Pause When Behind) in a game that was close to its budget.
        const bool repeat_frames =
            options.present_every_refresh && options.frame_generation == 0;
        if (fg_pacer_link != nil && fg_pacer_layer == layer && fg_pacer_hz == hz) {
            // Frame generation may have been turned on or off since it was started.
            std::scoped_lock lock{fg_pacer->mutex};
            fg_pacer->min_waiting = min_waiting;
            fg_pacer->repeat_frames = repeat_frames;
            return true;
        }
        StopPacer();
        if (layer == nil) {
            return false;
        }
        auto pacer = std::make_shared<DisplayPacer>();
        pacer->refresh = 1.0 / hz;
        pacer->command_queue = instance.GetCommandQueue();
        if (scheduler.UsesMetal4()) {
            pacer->m4 = Metal4::Lane::Create(instance.GetDevice());
        }
        if (!pacer->m4) {
            // Also for frames made on the Metal 4 queue: they are done, or come with an event.
            pacer->present_queue = [instance.GetDevice() newCommandQueue];
        }
        pacer->min_waiting = min_waiting;
        pacer->repeat_frames = repeat_frames;
        id<MTLRenderPipelineState> pipeline = present_pipeline;
        id<MTLSamplerState> sampler = present_samplers[0];
        pacer->draw = [pipeline, sampler](id<MTLRenderCommandEncoder> encoder,
                                          const DisplayPacer::Frame& frame) {
            EncodeFullscreen(encoder, pipeline, sampler, frame.texture, frame.width, frame.height);
        };

        AzaharPacerDelegate* delegate = [AzaharPacerDelegate new];
        delegate->pacer = pacer;
        CAMetalDisplayLink* link = [[CAMetalDisplayLink alloc] initWithMetalLayer:layer];
        if (link == nil) {
            return false;
        }
        link.delegate = delegate;
        // Two refreshes of lead: with one, frames reached the screen a refresh late hundreds of
        // times in a few minutes at 120 Hz, with two (frame generation runs) almost never. It has
        // to be set here: set on a running display link it did not help. At 60 Hz as well: with
        // one refresh frames came up to 12.5 ms late three to four times a minute (Mario Kart 7),
        // while the GPU was busy with the game's next frame, and a late frame costs a whole
        // refresh there, 17 ms. The price is a refresh more between a button and the picture.
        link.preferredFrameLatency = 2.0f;
        link.preferredFrameRateRange =
            CAFrameRateRangeMake(static_cast<float>(hz), static_cast<float>(hz),
                                 static_cast<float>(hz));
        // A thread of its own, so the refreshes are not held up by the app's main thread.
        dispatch_semaphore_t done = dispatch_semaphore_create(0);
        NSThread* thread = [[NSThread alloc] initWithBlock:^{
          [link addToRunLoop:NSRunLoop.currentRunLoop forMode:NSDefaultRunLoopMode];
          {
              std::scoped_lock lock{pacer->mutex};
              pacer->run_loop = CFRunLoopGetCurrent();
          }
          // Asleep between the refreshes, StopPacer wakes it up. The time limit is only for a stop
          // that comes just before the loop starts to wait (it was 5 ms: 200 wake-ups a second).
          while (!NSThread.currentThread.isCancelled) {
              @autoreleasepool {
                  [NSRunLoop.currentRunLoop runMode:NSDefaultRunLoopMode
                                         beforeDate:[NSDate dateWithTimeIntervalSinceNow:0.05]];
              }
          }
          {
              std::scoped_lock lock{pacer->mutex};
              pacer->run_loop = nullptr;
          }
          [link invalidate];
          dispatch_semaphore_signal(done);
        }];
        thread.name = @"Azahar frame pacing";
        thread.qualityOfService = NSQualityOfServiceUserInteractive;
        [thread start];

        fg_pacer = pacer;
        fg_pacer_link = link;
        fg_pacer_delegate = delegate;
        fg_pacer_thread = thread;
        fg_pacer_done = done;
        fg_pacer_layer = layer;
        fg_pacer_hz = hz;
        LOG_INFO(Render, "Frame generation: display-driven pacing at {} Hz{}", hz,
                 pacer->m4 ? " (drawn on a Metal 4 queue)" : "");
        return true;
    }
    return false;
}

void RendererMetal::StopPacer() {
    if (fg_pacer_link == nil) {
        return;
    }
    if (@available(iOS 17.0, macOS 14.0, tvOS 17.0, *)) {
        CAMetalDisplayLink* link = fg_pacer_link;
        link.paused = YES;
    }
    // The thread invalidates the link and ends.
    [fg_pacer_thread cancel];
    if (fg_pacer) {
        std::scoped_lock lock{fg_pacer->mutex};
        fg_pacer->waiting.clear();
        fg_pacer->behind.clear();
        if (fg_pacer->run_loop != nullptr) {
            CFRunLoopStop(fg_pacer->run_loop);
        }
    }
    fg_pacer_thread = nil;
    dispatch_semaphore_t done = fg_pacer_done;
    fg_pacer_done = nil;
    fg_pacer_link = nil;
    fg_pacer_delegate = nil;
    fg_pacer_layer = nil;
    fg_pacer.reset();
    // Wait until the link is invalidated: a new link or a drawable taken from the layer while the
    // old link still holds it could hang (seen when the screens were swapped, which stops and
    // restarts the pacing). It is woken up for it; the wait is bounded all the same. What a link
    // that is late still uses is its own (the DisplayPacer), and `waiting` is empty for it.
    if (done != nil &&
        dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 500 * NSEC_PER_MSEC)) != 0) {
        LOG_WARNING(Render, "Frame generation: the display link did not end within half a second");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
}

void RendererMetal::RenderScreenshot() {
    if (!settings.screenshot_requested) {
        return;
    }

    // Taken out first: from the moment the request counts as taken, the app's thread may make the
    // next one, also while this one is still being drawn.
    void* const bits = std::exchange(settings.screenshot_bits, nullptr);
    const auto callback = std::exchange(settings.screenshot_complete_callback, nullptr);
    const Layout::FramebufferLayout layout{settings.screenshot_framebuffer_layout};
    settings.screenshot_requested = false;
    const u32 width = layout.width;
    const u32 height = layout.height;
    if (width == 0 || height == 0 || bits == nullptr) {
        // The callback's argument is "invert Y" for the frontends, so a failure can't be reported
        // through it: the request is dropped.
        LOG_ERROR(Render, "Dropping a screenshot request with an invalid layout or buffer");
        return;
    }

    id<MTLDevice> device = instance.GetDevice();
    MTLTextureDescriptor* tex_desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                           width:width
                                                          height:height
                                                       mipmapped:NO];
    tex_desc.usage = MTLTextureUsageRenderTarget;
    tex_desc.storageMode = MTLStorageModePrivate;
    id<MTLTexture> target = [device newTextureWithDescriptor:tex_desc];
    id<MTLBuffer> readback = [device newBufferWithLength:width * height * 4
                                                 options:MTLResourceStorageModeShared];
    if (target == nil || readback == nil) {
        LOG_ERROR(Render, "Dropping a screenshot request, no memory for {}x{}", width, height);
        return;
    }

    MTLRenderPassDescriptor* desc = [MTLRenderPassDescriptor renderPassDescriptor];
    desc.colorAttachments[0].texture = target;
    desc.colorAttachments[0].loadAction = MTLLoadActionClear;
    desc.colorAttachments[0].storeAction = MTLStoreActionStore;
    desc.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 1.0);

    scheduler.SetPassLabel("screenshot");
    id<MTLRenderCommandEncoder> encoder = scheduler.BeginRendering(desc);
    DrawScreens(encoder, layout);
    scheduler.EndEncoding();

    [scheduler.BlitEncoder() copyFromTexture:target
                                 sourceSlice:0
                                 sourceLevel:0
                                sourceOrigin:MTLOriginMake(0, 0, 0)
                                  sourceSize:MTLSizeMake(width, height, 1)
                                    toBuffer:readback
                           destinationOffset:0
                      destinationBytesPerRow:width * 4
                    destinationBytesPerImage:width * height * 4];
    scheduler.Finish();

    // QImage::Format_RGB32 and the other frontends expect BGRA byte order.
    std::memcpy(bits, readback.contents, width * height * 4);
    if (callback) {
        // The image is already top-down, it does not have to be inverted.
        callback(false);
    }
}

void RendererMetal::WaitForPreviousFrame() {
    fg_waited = 0.0;
    if (GetQualityOptions().wait_for_gpu) {
        // Two frames ahead, not one: a 30 FPS game (Majora's Mask 3D) leaves the GPU idle while
        // the CPU emulates and the other way round, iOS then lowers the GPU's clock, and waiting
        // for the previous frame held the game at 53-87% speed. Two frames ahead the CPU and GPU
        // work overlap.
        const u64 tick = older_frame_tick;
        if (tick != 0) {
            const auto start = std::chrono::steady_clock::now();
            scheduler.Wait(tick);
            const auto waited = std::chrono::steady_clock::now() - start;
            fg_waited = std::chrono::duration<double>(waited).count();
        }
    }
    older_frame_tick = previous_frame_tick;
    // With a made frame, the game's work of this frame: the buffers after it wait on the GPU for
    // the made frame, and waiting for those held the emulation back by the made frame too
    // (Majora's Mask ran at 75% with 23 ms waits every other frame).
    previous_frame_tick = fg_game_tick != 0 ? fg_game_tick : scheduler.CurrentTick() - 1;
    fg_game_tick = 0;
}

bool RendererMetal::HoldPicture() {
    // Three refreshes (50 ms) are the most: three pictures at 60 FPS, one at 30 FPS. The frames
    // that wait for the display cover about that much, a longer hold is a stutter. A shader takes
    // 30 to over 100 ms: with up to 100 ms, a new place in Majora's Mask 3D stood still again and
    // again, and most of the pictures shown after it missed the same draws.
    constexpr u32 MAX_REFRESHES = 3;
    // When it was not enough, the shaders of this game take longer than that and the hold is only a
    // stutter: none for 4 s, twice as long each time it happens again, up to 64 s.
    constexpr u32 PAUSE = 240;
    const u32 left_out = Stats().frame_skipped.exchange(0, std::memory_order_relaxed);
    if (!GetQualityOptions().hold_frames_for_shaders) {
        return false;
    }
    const auto& config = pica.regs.framebuffer_config;
    std::array<u64, 2> picture{};
    u32 missing = 0;
    bool known = false;
    for (u32 i = 0; i < picture.size(); i++) {
        const auto shown = rasterizer.FindShownPicture(
            config[i].active_fb == 0 ? config[i].address_left1 : config[i].address_left2);
        known |= i == 0 && shown.number != 0;
        if (shown.missing > 0) {
            picture[i] = shown.number;
            missing += shown.missing;
        }
    }
    if (!known) {
        // The game does not copy its pictures to the screen with display transfers: by the refresh
        // they were drawn in.
        missing = left_out;
        picture = {left_out > 0 ? fg_swaps : 0, 0};
    }
    // By the picture that is on the screens now, not by the refresh its draws were left out in:
    // that is the one before it in most games. The picture with parts missing was then shown at the
    // next refresh all the same, and at 30 FPS, where no new one comes at that refresh, always
    // (Majora's Mask 3D: a frame with parts of something else in it).
    bool hold = missing > 0;
    if (hold) {
        const bool another =
            picture[0] != 0 ? picture[0] != held_picture[0] : picture[1] != held_picture[1];
        if (another) {
            held_length = held_refreshes - held_start; // How long the one before it lasted
            held_start = held_refreshes;
        }
        const bool too_long = held_refreshes >= MAX_REFRESHES ||
                              (another && held_refreshes + held_length > MAX_REFRESHES);
        if (too_long || fg_swaps < hold_again) {
            if (too_long) {
                hold_again = fg_swaps + (PAUSE << hold_failed);
                hold_failed = std::min(hold_failed + 1, 4u);
            }
            for (const u64 number : picture) {
                rasterizer.ForgetMissingDraws(number);
            }
            held_log[2]++;
            hold = false;
        } else {
            held_picture = picture;
            held_refreshes++;
            if (another) {
                held_log[0]++;
                held_log[1] += missing;
            }
        }
    }
    if (!hold) {
        if (held_refreshes > 0 && missing == 0 && hold_failed > 0) {
            hold_failed--; // It was enough: what is shown now has all its parts
        }
        held_refreshes = held_start = 0;
        held_picture = {};
    }
    const auto now = std::chrono::steady_clock::now();
    if (held_log[0] + held_log[2] > 0 && !hold && now - held_logged >= std::chrono::seconds{1}) {
        held_logged = now;
        LOG_INFO(Render,
                 "Hold Frame While Shaders Build: {} pictures were not shown because {} of their "
                 "draws were left out, {} were shown all the same",
                 held_log[0], held_log[1], held_log[2]);
        held_log = {};
    }
    return hold;
}

void RendererMetal::SwapBuffers() {
    MICROPROFILE_SCOPE(Metal_RenderFrame);
    system.perf_stats->StartSwap();

    // The CPU time this thread used since the previous frame: the emulation (the game's CPU
    // code, the GPU commands, the renderer) without the time it sleeps or waits.
    if (StatisticsEnabled()) {
        thread_local u64 last_cpu_ns = 0;
        const u64 now_ns = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID);
        if (last_cpu_ns != 0 && now_ns > last_cpu_ns && now_ns - last_cpu_ns < 200'000'000) {
            const u64 used = now_ns - last_cpu_ns;
            GpuStats& stats = Stats();
            stats.cpu_ns.fetch_add(used, std::memory_order_relaxed);
            stats.cpu_frames.fetch_add(1, std::memory_order_relaxed);
            u64 worst = stats.cpu_max_ns.load(std::memory_order_relaxed);
            while (used > worst && !stats.cpu_max_ns.compare_exchange_weak(worst, used)) {
            }
            // A slow frame (over 12 ms of the thread's CPU time): what it spent its time on, so
            // the stutters (mostly while a game loads) can be told apart. At most 5 a second.
            const auto costs = Common::FrameCost::Take();
            thread_local u32 logged_this_second = 0;
            thread_local u64 second_start_ns = 0;
            if (now_ns - second_start_ns > 1'000'000'000) {
                second_start_ns = now_ns;
                logged_this_second = 0;
            }
            if (used > 12'000'000 && logged_this_second < 5) {
                logged_this_second++;
                const auto ms = [](u64 ns) { return static_cast<double>(ns) / 1e6; };
                const u64 known = costs[0] + costs[1] + costs[2] + costs[3] + costs[4];
                LOG_INFO(Render,
                         "Slow frame: {:.1f} ms of CPU; textures {:.1f} ms, shaders {:.1f} ms, "
                         "file reads {:.1f} ms, waiting for the GPU {:.1f} ms, JIT compiling new "
                         "game code {:.1f} ms, the rest (the game's code, services, everything "
                         "else) about {:.1f} ms",
                         ms(used), ms(costs[0]), ms(costs[1]), ms(costs[2]), ms(costs[3]),
                         ms(costs[4]), ms(used > known ? used - known : 0));
            }
        }
        last_cpu_ns = now_ns;
    }

    const Layout::FramebufferLayout& layout = render_window.GetFramebufferLayout();
    PrepareRendertarget();
    RenderScreenshot();
    fg_swaps++;
    NoteFrameRhythm();

    // A picture with a draw that was skipped (shader still being built) would show up with parts
    // missing for a moment: keep the previous one instead.
    if (std::exchange(held_update, false)) {
        Core::PerfStats::game_frames_updated = true; // Kept back at the refresh before
    }
    const bool hold_frame = HoldPicture();
    if (hold_frame) {
        held_update = std::exchange(Core::PerfStats::game_frames_updated, false);
        // The game's motion goes from the picture kept back to the next one, not from the one on
        // screen: no frame is made between those two.
        fg_prev = -1;
    }

    // The frame cap and Steady 30 FPS show new frames of the game only (a repeated one would take
    // a slot).
    const bool skip_duplicates = Settings::values.use_skip_duplicate_frames.GetValue() ||
                                 (FrameHold() > 0 && GetQualityOptions().frame_generation == 0);
    if (!hold_frame && (!skip_duplicates || Core::PerfStats::game_frames_updated)) {
        if (layer_dirty) {
            AcquireLayer();
        }
        RenderToLayer(layer, layout, true);
        // The secondary window (an external display) shows the other part of the layout.
        if (secondary_window != nullptr) {
            if (second_layer_dirty) {
                second_layer_dirty = false;
                second_layer = ConfigureLayer(secondary_window->GetWindowInfo().render_surface);
            }
            if (second_layer != nil) {
                RenderToLayer(second_layer, secondary_window->GetFramebufferLayout(), false);
            }
        }
        Core::PerfStats::game_frames_updated = false;
    }

    scheduler.Flush();
    WaitForPreviousFrame();
    Stats().frames.fetch_add(1, std::memory_order_relaxed);
    Stats().adapt_frames.fetch_add(1, std::memory_order_relaxed);

    system.perf_stats->EndSwap();
    rasterizer.TickFrame();
    EndFrame();
}

} // Anonymous namespace

namespace {
// The options in use. They are replaced as a whole and what was replaced is kept: the threads that
// build shaders and the display link read them too, whenever they like.
const QualityOptions g_quality_options_default{};
std::mutex g_quality_options_mutex;
std::deque<QualityOptions> g_quality_options_made;
std::atomic<const QualityOptions*> g_quality_options{&g_quality_options_default};
} // namespace

void SetFrameGeneratorHooks(FrameGeneratorHooks hooks) {
    g_fg_hooks = std::move(hooks);
}

namespace {
// The display's refresh grid, from the display link (display sync). Written on the display link's
// thread, read by the emulation thread when the frame limiter wakes up.
std::atomic<double> g_refresh_anchor{0.0}; ///< A time a refresh callback came (smoothed)
std::atomic<double> g_refresh_period{0.0}; ///< Time between refreshes
std::atomic<double> g_refresh_seen{0.0};   ///< When the last callback came
double g_last_presentation = 0.0;          ///< Display link thread only
double g_period_candidate = 0.0;           ///< Display link thread only
} // namespace

void NoteDisplayCallback(double now, double presentation) {
    double period = g_refresh_period.load(std::memory_order_relaxed);
    if (period <= 0.0) {
        period = 1.0 / std::clamp(GetQualityOptions().display_hz, 30, 240);
    }
    // The refresh interval from the times the refreshes reach the screen. A different interval
    // is taken only when two in a row agree, so one late callback does not count as a new rate.
    if (g_last_presentation > 0.0) {
        const double interval = presentation - g_last_presentation;
        if (interval > 1.0 / 250.0 && interval < 1.0 / 20.0) {
            if (std::abs(interval - period) < period * 0.2) {
                period = period * 0.95 + interval * 0.05;
            } else if (g_period_candidate > 0.0 &&
                       std::abs(interval - g_period_candidate) < g_period_candidate * 0.05) {
                period = interval;
            }
            g_period_candidate = interval;
        }
    }
    g_last_presentation = presentation;

    // Where the callbacks fall, smoothed so the jitter of a single callback does not move it.
    double anchor = g_refresh_anchor.load(std::memory_order_relaxed);
    const double seen = g_refresh_seen.load(std::memory_order_relaxed);
    if (anchor <= 0.0 || now - seen > 0.5) {
        anchor = now;
    } else {
        const double predicted = anchor + std::round((now - anchor) / period) * period;
        anchor = predicted + (now - predicted) * 0.1;
    }
    g_refresh_period.store(period, std::memory_order_relaxed);
    g_refresh_anchor.store(anchor, std::memory_order_relaxed);
    g_refresh_seen.store(now, std::memory_order_relaxed);
}

std::chrono::steady_clock::time_point SnapDeadlineToDisplay(
    std::chrono::steady_clock::time_point deadline) {
    const double now_media = CACurrentMediaTime();
    const double seen = g_refresh_seen.load(std::memory_order_relaxed);
    const double period = g_refresh_period.load(std::memory_order_relaxed);
    const double anchor = g_refresh_anchor.load(std::memory_order_relaxed);
    if (seen <= 0.0 || now_media - seen > 0.25 || period <= 0.0) {
        return deadline; // The display link is not running
    }
    const auto now = std::chrono::steady_clock::now();
    const double wanted = now_media + std::chrono::duration<double>(deadline - now).count();
    // Just after a refresh callback: the frame has nearly a whole refresh before the next one
    // picks it up, and it lands at the same place every time instead of drifting.
    constexpr double wake_after = 0.001;
    const double snapped =
        anchor + std::round((wanted - anchor - wake_after) / period) * period + wake_after;
    return now + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                     std::chrono::duration<double>(snapped - now_media));
}

bool FrameGenerationDepthInUse() {
    return CACurrentMediaTime() - g_depth_asked_at.load(std::memory_order_relaxed) < 1.0;
}

void SetQualityOptions(const QualityOptions& options) {
    {
        std::scoped_lock lock{g_quality_options_mutex};
        if (options != *g_quality_options.load(std::memory_order_relaxed)) {
            g_quality_options.store(&g_quality_options_made.emplace_back(options),
                                    std::memory_order_release);
        }
    }
    // Frame pacing locks to the refreshes of this display (60 Hz, or 120 on a ProMotion one).
    SetPacingDisplayHz(options.display_hz >= 100 ? 120 : 60);
}

const QualityOptions& GetQualityOptions() {
    return *g_quality_options.load(std::memory_order_acquire);
}

std::string TakeFrameGenerationSummary() {
    const InterpolationLoad::Report report = g_interpolation.TakeReport();
    const InterpolationLoad::Times times = g_interpolation.GetTimes();
    if (report.pictures == 0) {
        // Made by MetalFX, or none at all.
        if (report.made == 0 && report.gpu_behind == 0) {
            return {};
        }
        return fmt::format(
            "MetalFX made {} frames; {} left out because the GPU was behind, {} game frames "
            "dropped. {:.1f} ms of the GPU for one (of the last {} 95% within {:.1f}, 99% within "
            "{:.1f}, longest {:.1f}, with {:.1f} between two frames of the game), and the display "
            "got it {:.1f} ms after the game's frame (longest {:.1f})",
            report.made, report.gpu_behind, report.dropped, times.average, times.count, times.p95,
            times.p99, times.longest,
            g_interpolation_interval.load(std::memory_order_relaxed) * 1000.0,
            report.shown > 0 ? report.shown_sum / report.shown : 0.0, report.shown_longest);
    }
    return fmt::format(
        "VideoToolbox made {} frames{}; {} left out because the GPU was behind, {} because "
        "VideoToolbox still had two, {} game frames dropped. After the game's frame the GPU needed "
        "{:.1f} ms for the picture (longest {:.1f}), then VideoToolbox {:.1f} ms (of the last {} "
        "95% within {:.1f}, 99% within {:.1f}, longest {:.1f}; its own work {:.1f}, 95% within "
        "{:.1f}, of {:.1f} between two frames of the game; at most {} at once, {:.2f} ms for the "
        "call), and the display got it after {:.1f} ms (longest {:.1f})",
        report.made, report.failed > 0 ? fmt::format(" and failed at {}", report.failed) : "",
        report.gpu_behind, report.busy, report.dropped, report.picture_sum / report.pictures,
        report.picture_longest, times.average, times.count, times.p95, times.p99, times.longest,
        times.own_average, times.own_p95,
        g_interpolation_interval.load(std::memory_order_relaxed) * 1000.0, report.most_pending,
        report.longest_call, report.shown > 0 ? report.shown_sum / report.shown : 0.0,
        report.shown_longest);
}

FrameStats TakeFrameStats() {
    GpuStats& stats = Stats();
    FrameStats result;
    result.frames = stats.frames.exchange(0);
    result.presented = static_cast<double>(stats.presented.exchange(0));
    const u64 cpu_ns = stats.cpu_ns.exchange(0);
    const u32 cpu_frames = stats.cpu_frames.exchange(0);
    result.cpu_max_ms = static_cast<double>(stats.cpu_max_ns.exchange(0)) / 1e6;
    if (cpu_frames > 0) {
        result.cpu_ms = static_cast<double>(cpu_ns) / 1e6 / cpu_frames;
    }
    const u64 gpu_ns = stats.gpu_ns.exchange(0);
    const u64 present_ns = stats.present_ns.exchange(0);
    const u64 lane_ns = stats.lane_ns.exchange(0);
    const u64 stall_ns = stats.stall_ns.exchange(0);
    const u32 stalls = stats.stalls.exchange(0);
    const u32 draws = stats.draws.exchange(0);
    const u32 skipped = stats.skipped.exchange(0);
    const u32 render_passes = stats.render_passes.exchange(0);
    const u32 msaa_refreshes = stats.msaa_refreshes.exchange(0);
    const u32 msaa_plain_passes = stats.msaa_plain_passes.exchange(0);
    const u32 blit_passes = stats.blit_passes.exchange(0);
    const u32 feedback_copies = stats.feedback_copies.exchange(0);
    const u64 drawable_ns = stats.drawable_ns.exchange(0);
    const u32 intervals = stats.present_intervals.exchange(0);
    const u64 interval_us = stats.present_interval_us.exchange(0);
    const u64 interval_sq_us = stats.present_interval_sq_us.exchange(0);
    result.present_late = static_cast<double>(stats.present_late.exchange(0));
    {
        const u32 count = stats.phase_count.exchange(0);
        const double cos_sum = static_cast<double>(stats.phase_cos_micro.exchange(0)) / 1e6;
        const double sin_sum = static_cast<double>(stats.phase_sin_micro.exchange(0)) / 1e6;
        if (count > 0) {
            const double refresh = GetQualityOptions().display_hz >= 100 ? 1.0 / 120.0 : 1.0 / 60.0;
            double mean = std::atan2(sin_sum, cos_sum) / (2.0 * M_PI) * refresh;
            if (mean < 0.0) {
                mean += refresh;
            }
            result.phase_ms = mean * 1000.0;
            result.phase_lock = std::hypot(cos_sum, sin_sum) / count;
        }
    }
    const u64 fg_ns = stats.fg_ns.exchange(0);
    const u32 fg_made = stats.fg_made.exchange(0);
    result.fg_made = static_cast<double>(fg_made);
    result.fg_made_vt = static_cast<double>(stats.fg_made_vt.exchange(0));
    result.fg_skipped = static_cast<double>(stats.fg_skipped.exchange(0));
    result.fg_in_line = static_cast<double>(stats.fg_in_line.exchange(0));
    if (fg_made > 0) {
        result.fg_ms = static_cast<double>(fg_ns) / 1e6 / fg_made;
    }
    if (intervals > 1) {
        const double n = static_cast<double>(intervals);
        const double mean = static_cast<double>(interval_us) / n;
        const double variance =
            std::max(0.0, static_cast<double>(interval_sq_us) / n - mean * mean);
        result.present_interval_ms = mean / 1000.0;
        result.present_jitter_ms = std::sqrt(variance) / 1000.0;
    }
    if (result.frames > 0) {
        const double frames = static_cast<double>(result.frames);
        result.gpu_ms = static_cast<double>(gpu_ns) / 1e6 / frames;
        result.present_ms = static_cast<double>(present_ns) / 1e6 / frames;
        result.lane_ms = static_cast<double>(lane_ns) / 1e6 / frames;
        result.stall_ms = static_cast<double>(stall_ns) / 1e6 / frames;
        result.stalls = static_cast<double>(stalls) / frames;
        result.draws = static_cast<double>(draws) / frames;
        result.skipped = static_cast<double>(skipped) / frames;
        result.render_passes = static_cast<double>(render_passes) / frames;
        result.msaa_refreshes = static_cast<double>(msaa_refreshes) / frames;
        result.msaa_plain_passes = static_cast<double>(msaa_plain_passes) / frames;
        result.blit_passes = static_cast<double>(blit_passes) / frames;
        result.feedback_copies = static_cast<double>(feedback_copies) / frames;
        result.drawable_ms = static_cast<double>(drawable_ns) / 1e6 / frames;
    }
    return result;
}

void SetPostProcessing(int effect, int anaglyph_mode) {
    g_post_effect.store(effect, std::memory_order_relaxed);
    g_anaglyph_mode.store(anaglyph_mode, std::memory_order_relaxed);
}

void SetScreenStyle(int sharpen_method, int scale_filter, int grid_strength, int saturation,
                    int contrast, int brightness) {
    g_sharpen_method.store(std::clamp(sharpen_method, 0, 1), std::memory_order_relaxed);
    g_scale_filter.store(std::clamp(scale_filter, 0, 2), std::memory_order_relaxed);
    g_grid_strength.store(std::clamp(grid_strength, 0, 100), std::memory_order_relaxed);
    g_saturation.store(std::clamp(saturation, -100, 100), std::memory_order_relaxed);
    g_contrast.store(std::clamp(contrast, -100, 100), std::memory_order_relaxed);
    g_brightness.store(std::clamp(brightness, -100, 100), std::memory_order_relaxed);
}

void SetSharpness(bool sharp_pixels, int sharpness) {
    g_sharp_pixels.store(sharp_pixels ? 1 : 0, std::memory_order_relaxed);
    g_sharpness.store(std::clamp(sharpness, 0, 100), std::memory_order_relaxed);
}

void SetCustomPostShader(const std::string& path) {
    std::scoped_lock lock{g_custom_post_mutex};
    g_custom_post_path = path;
}

void SetUpscalerMode(UpscalerMode mode) {
    g_upscaler_mode.store(static_cast<int>(mode), std::memory_order_relaxed);
}

void SetUpscaleFactor(float factor) {
    g_upscale_factor.store(std::clamp(factor, 0.0f, 8.0f), std::memory_order_relaxed);
}

bool IsUpscalingSupported() {
#if AZAHAR_HAS_METALFX
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    return device != nil && MetalFXSupported(device);
#else
    return false;
#endif
}

std::unique_ptr<VideoCore::RendererBase> CreateRenderer(Core::System& system, Pica::PicaCore& pica,
                                                        Frontend::EmuWindow& window,
                                                        Frontend::EmuWindow* secondary_window) {
    return std::make_unique<RendererMetal>(system, pica, window, secondary_window);
}

} // namespace Metal
