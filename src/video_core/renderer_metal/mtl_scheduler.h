// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include <atomic>
#include <chrono>
#include <deque>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <cstdint>
#include <vector>
#include "common/math_util.h"
#include "video_core/renderer_metal/mtl_common.h"

namespace Metal4 {
class Lane;
struct StageClock;
} // namespace Metal4

namespace Metal {

class Instance;

/// Counters of what the GPU and the emulation thread spent time on, see TakeFrameStats.
struct GpuStats {
    std::atomic<u64> gpu_ns{};     ///< GPU execution time of the command buffers
    std::atomic<u64> present_ns{}; ///< Part of gpu_ns spent in the presentation (MetalFX, screens)
    std::atomic<u64> lane_ns{};    ///< Part of gpu_ns spent in Metal 4 command buffers (Metal4::Lane)
    std::atomic<u64> stall_ns{};   ///< Time the emulation thread waited for the GPU
    std::atomic<u32> stalls{};     ///< Number of those waits
    std::atomic<u32> draws{};      ///< Draw calls
    std::atomic<u32> skipped{};    ///< Draws skipped because their pipeline was not built yet
    std::atomic<u32> frame_skipped{}; ///< Those into a picture the size of a screen
    std::atomic<u32> frames{};     ///< Presented frames
    std::atomic<u32> render_passes{}; ///< Render encoders, each loads and stores its attachments
    std::atomic<u32> msaa_refreshes{}; ///< Multisampled copies refreshed from their texture
    /// Game passes drawn straight into a texture that has a multisampled copy (MSAA)
    std::atomic<u32> msaa_plain_passes{};
    std::atomic<u32> blit_passes{};   ///< Blit encoders, each one splits the render pass around it
    std::atomic<u32> feedback_copies{}; ///< Copies of a render target sampled while drawn to
    std::atomic<u64> drawable_ns{};   ///< Time spent waiting for a drawable from the layer
    // Intervals between frames reaching the display (see Scheduler::PresentDrawable)
    std::atomic<u32> present_intervals{};
    std::atomic<u64> present_interval_us{};    ///< Sum of the intervals
    std::atomic<u64> present_interval_sq_us{}; ///< Sum of their squares
    std::atomic<u32> present_late{};           ///< Intervals well above the frame time
    /// Where on the display's refresh a paced frame landed: how long after the time it was due
    /// it was shown, as an angle on the circle of one refresh (the sums of cos and sin, in
    /// millionths), see Scheduler::Flush.
    std::atomic<s64> phase_cos_micro{};
    std::atomic<s64> phase_sin_micro{};
    std::atomic<u32> phase_count{};
    std::atomic<u32> presented{};              ///< Frames that reached the screen
    std::atomic<u64> fg_ns{};      ///< GPU time of making frames (frame generation)
    std::atomic<u32> fg_made{};    ///< Frames made
    std::atomic<u32> fg_made_vt{}; ///< Of those, made by VideoToolbox (not MetalFX)
    std::atomic<u32> fg_skipped{}; ///< Frames not made because the previous one was not done yet
    std::atomic<u32> fg_in_line{}; ///< Frames without one that waited for those being made before
    // The same for adaptive frame generation, read once a second by the renderer itself.
    std::atomic<u64> adapt_fg_ns{};
    std::atomic<u32> adapt_fg_made{};
    std::atomic<u32> adapt_fg_skipped{};
    std::atomic<u64> adapt_gpu_ns{}; ///< GPU time of the game's command buffers
    /// When the GPU last finished an interpolation's buffer and a game command buffer (host time,
    /// seconds). A buffer that waited on the other starts its own work only then, so its GPU time
    /// is counted from there and not from when it began waiting.
    std::atomic<double> interpolation_end{0.0};
    std::atomic<double> game_end{0.0};
    std::atomic<u32> adapt_frames{}; ///< Frames of the game drawn
    std::atomic<u64> cpu_ns{};     ///< CPU time of the emulation thread between presented frames
    std::atomic<u64> cpu_max_ns{}; ///< The longest of those since the last report
    std::atomic<u32> cpu_frames{};
};

/// Notes a hardware vertex shader draw for the statistics: 0 native, 1 corner by corner with
/// lighting, 2 corner by corner otherwise, and the vertices it draws.
void NoteHardwareDraw(int kind, u32 vertices);

/// What the pixel shader of a draw of the game does that keeps the GPU from skipping hidden
/// pixels (hidden surface removal), for the render pass statistics.
struct PixelTraits {
    bool depth_stencil_only; ///< Color writes off or no color buffer
    bool no_fragment;        ///< Drawn without a fragment function
    bool writes_depth;       ///< The fragment shader outputs the depth
    bool conservative_depth; ///< ... with a conservative output (hidden pixels still rejected early)
    bool alpha_test;         ///< The fragment shader may discard (alpha test)
    bool scissor_test;       ///< The fragment shader may discard (scissor test)
    bool lit;
    bool blended;
    bool blend_dropped; ///< Blending was on but kept the source color, drawn without it
    // What the pixel shader computes, to tell which effects are expensive in a scene.
    u8 textures;      ///< Textures 0 to 2 sampled
    bool proctex;     ///< Procedural texture (texture 3)
    bool cube_map;    ///< Texture 0 is a cube map (environment reflections)
    bool projection;  ///< Texture 0 is sampled with projection
    bool fog;
    bool bump;        ///< Normal or tangent mapping in the lighting
    u8 lights;        ///< Lights of a lit draw
};
void NotePixelTraits(const PixelTraits& traits);

/// Counts a frame of the main display that reached the screen at this time (the presentedTime
/// of its drawable), for the statistics of the intervals between frames.
void RecordPresentedTime(double time, double held = 0.0);

/// Turns the collecting of the statistics for the log (render passes, CPU time) on or off. Off,
/// the renderer does not do the work of keeping them.
void SetStatisticsEnabled(bool enabled);
bool StatisticsEnabled();

/// Turns even frame pacing on or off, see Scheduler::PresentDrawable.
void SetFramePacing(bool enabled);

/// Delay (milliseconds) the frame pacing adds so slow frames still meet their slot, 0 for none.
void SetPacingBuffer(int milliseconds);

/// The refresh rate of the display (60 or 120), for locking the pacing to its refreshes.
void SetPacingDisplayHz(int hz);

GpuStats& Stats();

/// A command buffer ran on the GPU from `start` to `end` (host time, seconds), on any queue. The
/// buffers overlap, so the sum of their times says little about how busy the GPU is: this counts
/// the time during which at least one of them ran.
void NoteGpuBusy(double start, double end);

/// Seconds the GPU was busy with this app's command buffers since the last call.
double TakeGpuBusy();

/// What is asking for the data of a surface while it is read back from the GPU (every readback
/// makes the emulation thread wait for the GPU), to tell where the waits come from.
inline thread_local const char* g_readback_reason = nullptr;

struct ReadbackReason {
    explicit ReadbackReason(const char* reason) : previous{g_readback_reason} {
        g_readback_reason = reason;
    }
    ~ReadbackReason() {
        g_readback_reason = previous;
    }
    const char* previous;
};

/// Adds a readback (what was read, how long the thread waited, how many bytes) to the summary.
void RecordReadback(const std::string& what, double wait_ms, u64 bytes);

/// The readbacks since the last call, the ones that cost the most first, one line each. Empty
/// when there were none.
std::vector<std::string> TakeReadbackSummary(std::size_t max_lines);

/// What the render passes since the last call were (targets, why they ended, how many reopened
/// the target the previous pass used), one line each. Empty when there were none.
std::vector<std::string> TakeRenderPassSummary(std::size_t max_lines);

/// Describes the attachments of a render pass.
struct RenderTarget {
    id<MTLTexture> color = nil;
    u32 color_level = 0;
    u32 color_slice = 0;
    id<MTLTexture> depth = nil;
    u32 depth_level = 0;
    bool has_stencil = false;
    /// Render area size, the intersection of the attachment sizes.
    u32 width = 0;
    u32 height = 0;
    /// MSAA samples. Above 1 the pass draws into multisampled copies of the attachments (kept by
    /// the scheduler, see Scheduler::MsaaTexture) and resolves them into `color` and `depth`.
    u32 samples = 1;
    /// A stencil view of `depth`, to refresh its multisampled copy (MSAA only).
    id<MTLTexture> stencil_view = nil;
    /// The game's motion vectors as a second color attachment (RG16Float, the size of `color`),
    /// see QualityOptions::game_motion; `motion_clear` clears it at the start of the pass. Not part
    /// of the comparison: whether a pass really has it is the scheduler's call (PassHasMotion).
    id<MTLTexture> motion = nil;
    bool motion_clear = false;

    bool operator==(const RenderTarget& other) const noexcept {
        return color == other.color && color_level == other.color_level &&
               color_slice == other.color_slice && depth == other.depth &&
               depth_level == other.depth_level && has_stencil == other.has_stencil &&
               width == other.width && height == other.height && samples == other.samples;
    }
};

/// The GPU timestamps of the render passes of one command buffer (Scheduler::AttachPassTiming).
struct PassTimingBatch;

/**
 * Records Metal commands on the GPU thread. Command buffers are identified by monotonically
 * increasing ticks which are used to know when resources (stream buffer regions, surfaces pending
 * deletion) are no longer in use by the GPU.
 */
class Scheduler {
public:
    explicit Scheduler(const Instance& instance);
    ~Scheduler();

    Scheduler(const Scheduler&) = delete;
    Scheduler& operator=(const Scheduler&) = delete;

    /// A clear of a whole texture level (done as the load action of the next pass on it), or of a
    /// rectangle of it (`partial`, drawn as a quad at the start of a pass on it).
    struct PendingClear {
        id<MTLTexture> texture = nil;
        u32 level = 0;
        u32 slice = 0;
        bool is_depth = false;
        bool has_stencil = false;
        MTLClearColor color{};
        double depth = 0.0;
        u32 stencil = 0;
        bool partial = false;
        Common::Rectangle<u32> rect{};
        /// Kept waiting past a pass that did not draw into its texture (Defer Clears).
        bool deferred = false;
    };
    /// Draws a partial clear into a render pass with the given attachment formats (installed by
    /// the texture runtime, which has the utility pipelines).
    using RectClearDrawer =
        std::function<void(id<MTLRenderCommandEncoder>, const PendingClear&, MTLPixelFormat color,
                           MTLPixelFormat depth, MTLPixelFormat stencil, u32 samples)>;
    void SetRectClearDrawer(RectClearDrawer drawer) {
        rect_clear_drawer = std::move(drawer);
    }

    /// Copies a texture (and, for depth, its stencil through `stencil_view`) into its
    /// multisampled copy, every sample taking the pixel's value (installed by the texture runtime).
    using MsaaRefresher = std::function<void(id<MTLTexture> resolved, id<MTLTexture> stencil_view,
                                             id<MTLTexture> msaa, bool is_depth)>;
    void SetMsaaRefresher(MsaaRefresher refresher) {
        msaa_refresher = std::move(refresher);
    }

    /**
     * Notes that a texture was written outside of a multisampled pass (an upload, a copy, a blit,
     * a clear of its own, shadow rendering): its multisampled copy, if it has one, no longer has
     * its contents and is refreshed from it before the next pass loads it.
     */
    /// Returns true when the texture had a multisampled copy. `reason` (a string literal) is
    /// counted when the copy is refreshed, for the log.
    bool NoteWritten(id<MTLTexture> texture, const char* reason);

    /// Metal 4 tracks nothing by itself and its encoders see bindings, not what a shader does with
    /// them. To be called for every texture a fragment shader writes, and once vertex shaders have
    /// written a buffer that those of later passes read (see Metal4::Lane).
    void NoteShaderWrite(id<MTLTexture> texture);
    void NoteVertexWrites();

    /// Drops the multisampled copies of textures that no longer exist. Once a frame.
    void SweepMsaaTextures();

    /// Returns the command buffer currently being recorded, creating it if needed.
    id<MTLCommandBuffer> CommandBuffer();

    /// The current command buffer waits for the frame generation's buffer (an event it encoded):
    /// its GPU time is counted from when that one finished (GpuStats::interpolation_end).
    void NoteWaitForInterpolation();

    /// Returns a blit encoder, ending any other active encoder.
    id<MTLBlitCommandEncoder> BlitEncoder();

    /**
     * Returns a render encoder for the provided target. If the same target is already being
     * rendered to, the active encoder is reused. Attachments are loaded and stored.
     */
    id<MTLRenderCommandEncoder> BeginRendering(const RenderTarget& target);

    /// Begins a render pass using a custom descriptor (clears, presentation). Always starts a new
    /// encoder.
    id<MTLRenderCommandEncoder> BeginRendering(MTLRenderPassDescriptor* descriptor);

    /// Returns the active render encoder or nil.
    id<MTLRenderCommandEncoder> RenderEncoder() const {
        return render_encoder;
    }

    /// The target of the active render pass, or null when none is being rendered to.
    const RenderTarget* ActiveTarget() const {
        return render_encoder != nil && has_render_target ? &current_target : nullptr;
    }

    /// Returns true if the provided target is the one being rendered to.
    bool IsRenderingTo(const RenderTarget& target) const {
        return render_encoder != nil && has_render_target && current_target == target;
    }

    /// Whether the pass the target is drawn in (the current one, or the one BeginRendering would
    /// begin) has the motion attachment: the target asks for it, and the pass does not start with
    /// partial clears (drawn with pipelines that have one color attachment).
    bool PassHasMotion(const RenderTarget& target) const;

    /// Incremented every time a new render encoder begins. Used to rebind encoder state.
    u64 EncoderGeneration() const {
        return encoder_generation;
    }

    /// Ends the active encoder, if any. With Defer Clears (QualityOptions::defer_clears), the
    /// clears still waiting for a pass are done first: whoever ends the encoding to record work
    /// of its own may read any texture.
    void EndEncoding();

    /// A draw is about to sample `texture` (or a view of it): a clear of it still waiting for a
    /// pass (Defer Clears) is done first.
    void FlushClearsBeforeSampling(id<MTLTexture> texture);

    /**
     * Clears a whole texture level, later: when the next render pass draws to it, the clear
     * becomes the pass's load action instead of a pass of its own. Anything else that comes
     * first (another pass, a blit, a submit) performs the clear before it.
     */
    void ClearColor(id<MTLTexture> texture, u32 level, u32 slice, MTLClearColor color);
    void ClearDepthStencil(id<MTLTexture> texture, u32 level, bool stencil, double depth,
                           u32 stencil_value);

    /**
     * Clears a rectangle of a texture level. Drawn into the active pass when it renders to that
     * texture, otherwise at the start of the next pass that does, and only as a pass of its own
     * when something else uses the texture first. Each pass loads and stores its attachments, so
     * a clear on its own cost two whole round trips of the target.
     */
    void ClearColorRect(id<MTLTexture> texture, u32 level, u32 slice,
                        const Common::Rectangle<u32>& rect, MTLClearColor color);
    void ClearDepthStencilRect(id<MTLTexture> texture, u32 level, bool stencil,
                               const Common::Rectangle<u32>& rect, double depth,
                               u32 stencil_value);

    /// A number that changes each time the depth texture is cleared (whole or a rectangle): the
    /// rasterizer keeps one temporal jitter for what is drawn into a depth buffer between clears.
    u64 DepthClears(id<MTLTexture> texture) const {
        const auto it = depth_clears.find((__bridge void*)texture);
        return it == depth_clears.end() ? 0 : it->second;
    }

    /// Names the next utility pass (BeginRendering with a descriptor) in the render pass
    /// statistics, so they say what asked for it. Utility passes draw their own quad, which is not
    /// counted as a draw of the game.
    void SetPassLabel(const char* label) {
        pass_label = label;
    }

    /// Counts a draw in the active render pass, for the render pass statistics.
    void NoteDraw() {
        pass_draws++;
    }

    /// Schedules a drawable to be presented when the current command buffer is committed. With
    /// frame pacing on, it is held on screen for the time of an emulated frame, which keeps the
    /// frames evenly spaced on displays that refresh faster than the game runs. `measure` adds the
    /// presentation to the frame interval statistics (the main display only).
    void PresentDrawable(id<CAMetalDrawable> drawable, bool measure = true, u32 swaps = 1);

    /// Commits the current command buffer to the GPU.
    void Flush();

    /// Marks the command buffer being recorded as the presentation one for GpuStats::present_ns.
    void MarkPresentation();

    /// Commits the current command buffer and waits for all GPU work to complete.
    void Finish();

    /// Waits until the command buffer with the provided tick has completed. On Metal 4 it gives up
    /// when the GPU is stuck (Metal4::Lane::WaitFor), then IsFree(tick) stays false.
    void Wait(u64 tick);

    /// Returns true when the command buffer with the provided tick has completed.
    bool IsFree(u64 tick) const {
        return KnownGpuTick() >= tick;
    }

    /// Tick of the command buffer being recorded.
    u64 CurrentTick() const {
        return current_tick;
    }

    /// Tick of the latest command buffer known to have completed.
    u64 KnownGpuTick() const {
        return gpu_tick->load(std::memory_order_acquire);
    }

    /// Registers a callback invoked before a command buffer is committed.
    void RegisterOnSubmit(std::function<void()>&& func) {
        on_submit.emplace_back(std::move(func));
    }

    /// Pushes and pops a debug group on the active command buffer.
    void PushDebugGroup(std::string_view label);
    void PopDebugGroup();

    /// Whether the renderer records on the Metal 4 queue (see Metal4::Lane).
    bool UsesMetal4() const {
        return m4_lane != nullptr;
    }

    /// A drawable that a pass will draw into (call it before the pass): with Metal 4 the queue
    /// waits until the display is done with it.
    void UseDrawable(id<CAMetalDrawable> drawable);

    /// With Metal 4: the Metal 4 command buffer to encode a MetalFX Metal 4 effect (made with
    /// Metal4Compiler) into, its textures resident and all earlier work done before it. Nil
    /// without Metal 4.
    id Metal4CommandBufferForEffect(id effect);

    /// With Metal 4: the MTL4Compiler for MetalFX's Metal 4 effects. Nil without Metal 4.
    id Metal4Compiler();

    /// With Metal 4: what is recorded until the next Flush is a made frame of frame generation,
    /// whose GPU time is not the game's (Metal4::Lane::MarkFrameGeneration).
    void MarkMetal4FrameGeneration();

    /// Times the stages of what is recorded into the Metal 4 queue (Metal4::Lane::NewStageClock,
    /// Metal4::Lane::Stamp). Nullptr without it.
    std::shared_ptr<Metal4::StageClock> NewStageClock();
    void StampStage(Metal4::StageClock& clock, u32 stage);

private:
    void PruneInFlight();
    /// The classic command buffer being recorded, made when there is none.
    id<MTLCommandBuffer> ClassicCommandBuffer();
    /// Opens the scheduler's own encoders: on the Metal 4 queue when it is in use, else (and for
    /// passes into a drawable) on the classic command buffer.
    id<MTLRenderCommandEncoder> OpenRenderEncoder(MTLRenderPassDescriptor* descriptor);
    id<MTLBlitCommandEncoder> OpenBlitEncoder();
    void AddPendingClear(const PendingClear& clear);
    /// Performs the clears that are waiting, each as a pass of its own.
    void FlushPendingClears();
    /// Ends the active encoder without doing the waiting clears (EndEncoding does them first).
    void EndPass();
    /// Whether a clear waiting for a pass is of the texture (or the one it is a view of).
    bool HasPendingClearOn(id<MTLTexture> texture) const;
    /// Whether a clear waiting for a pass is of one of the target's attachments.
    bool PendingClearsTouch(const RenderTarget& target) const;
    /// Defer Clears: a clear of a texture the active pass does not draw into waits, without
    /// ending the pass, for a pass that does (it becomes that pass's load action) or until the
    /// texture is read; those draws are recorded after the pass's own anyway.
    bool DeferClearOf(id<MTLTexture> texture) const;

    void BeginPassStats(u32 width, u32 height, bool color, bool depth, bool stencil, bool game,
                        const RenderTarget* target);
    /// Asks the GPU to time the pass about to begin with the descriptor (timestamps at the start
    /// and end of its vertex and fragment stages). Returns false when it is not timed.
    bool AttachPassTiming(MTLRenderPassDescriptor* descriptor);
    /// Gives the pass timed last its name in the statistics (the pass key).
    void NamePassTiming();
    /// Counts a frame for the per-frame GPU times of TakePassTimingSummary.
    static void NotePassTimingFrame();
    void EndPassStats();
    /// Notes a pass that renders to a depth texture (cleared or loaded) for the statistics of
    /// depth stores nothing needed again.
    void NoteDepthPass(id<MTLTexture> texture, u32 level, u32 width, u32 height, bool stencil,
                       bool cleared);

private:
    void NoteDepthClear(id<MTLTexture> texture) {
        if (depth_clears.size() > 256) {
            depth_clears.clear(); // Textures let go of; their clears start over
        }
        depth_clears[(__bridge void*)texture] = ++depth_clear_serial;
    }
    std::unordered_map<void*, u64> depth_clears; ///< DepthClears
    u64 depth_clear_serial = 0;

    /// Per depth texture level: the last pass stored it (see NoteDepthPass).
    std::unordered_map<std::uintptr_t, bool> depth_stored;
    id<MTLCommandQueue> queue;
    id<MTLCommandBuffer> command_buffer = nil;
    /// The Metal 4 queue of the Metal 4 renderer, null with the Metal renderer.
    std::unique_ptr<Metal4::Lane> m4_lane;
    /// Ticks that ended on the Metal 4 queue, with the lane serial that completes them.
    std::deque<std::pair<u64, u64>> lane_ticks;
    std::shared_ptr<std::atomic<bool>> command_buffer_waits; ///< See NoteWaitForInterpolation
    id<MTLRenderCommandEncoder> render_encoder = nil;
    id<MTLBlitCommandEncoder> blit_encoder = nil;
    RenderTarget current_target{};
    bool has_render_target{};
    u64 encoder_generation{};
    u64 current_tick{1};
    u64 presentation_tick{};
    /// Shared with the command buffers' completion handlers: they may still run after the wait for
    /// their command buffer is over, also the last one when the game closes.
    std::shared_ptr<std::atomic<u64>> gpu_tick = std::make_shared<std::atomic<u64>>(0);
    std::deque<std::pair<u64, id<MTLCommandBuffer>>> in_flight;
    std::vector<std::function<void()>> on_submit;
    struct PendingDrawable {
        id<CAMetalDrawable> drawable;
        bool measure;
        u32 swaps; ///< Refreshes of the game (1/60 s) this frame lasts: 2 for a 30 FPS game
    };
    /// When the last paced frame was due on the display (CACurrentMediaTime), the next one is due
    /// a whole number of the game's refreshes later (see Flush).
    double pace_last_target{0.0};
    std::vector<PendingDrawable> pending_drawables;
    u32 debug_group_depth{};

    std::vector<PendingClear> pending_clears;
    RectClearDrawer rect_clear_drawer;
    MsaaRefresher msaa_refresher;
    /// Samples of the active render pass, for the clears drawn into it.
    u32 pass_samples{1};

    /// The multisampled copy of a render target texture, made the first time a multisampled pass
    /// renders to it. It is what the passes draw into: they load it, store it and resolve it into
    /// the texture, so the next pass continues with every sample (edges stay smooth across passes).
    /// `valid` is cleared when the texture is written another way (NoteWritten).
    struct MsaaTexture {
        __weak id<MTLTexture> owner = nil;
        id<MTLTexture> msaa = nil;
        bool valid = false;
        const char* stale_reason = "new copy"; ///< What made it out of date (for the log)
    };
    /// Refreshes by what made the copies out of date, logged every few seconds.
    std::unordered_map<std::string, u32> msaa_refresh_reasons;
    std::chrono::steady_clock::time_point msaa_reasons_logged{};
    std::unordered_map<std::uintptr_t, MsaaTexture> msaa_textures;
    /// The multisampled copies of the motion attachments (RenderTarget::motion) for MSAA passes,
    /// resolved into them at the end of each pass. Only the motion passes write the attachments,
    /// so a copy stays up to date once a pass has cleared or drawn it.
    struct MotionMsaa {
        id<MTLTexture> owner = nil;
        id<MTLTexture> msaa = nil;
        bool valid = false; ///< Holds what the last pass resolved (else the next pass clears)
    };
    std::unordered_map<std::uintptr_t, MotionMsaa> motion_msaa;
    bool motion_msaa_failed = false; ///< A copy could not be made: MSAA passes get no motion
    MotionMsaa* MotionMsaaFor(id<MTLTexture> motion, u32 samples);
    /// The multisampled copy of `texture`, made or remade as needed. Refreshes it from the texture
    /// unless `will_clear` (the pass clears it anyway).
    id<MTLTexture> MsaaFor(id<MTLTexture> texture, id<MTLTexture> stencil_view, u32 samples,
                           bool is_depth, bool will_clear);
    void NoteWholeClearInPass();
    /// Draws a partial clear into the active encoder (with the formats of the current target).
    void DrawRectClear(id<MTLRenderCommandEncoder> encoder, const PendingClear& clear,
                       MTLPixelFormat color, MTLPixelFormat depth, MTLPixelFormat stencil,
                       u32 pass_width, u32 pass_height, bool in_game_pass = true,
                       bool counted = true);

    // Render pass statistics.
    const char* end_reason = nullptr; ///< Why the active pass is about to end, null: its caller
    const char* last_end_reason = "";
    std::string pass_key;
    u64 pass_bytes{};
    u32 pass_draws{};
    const char* pass_label = nullptr;
    bool pass_open{};
    bool last_pass_was_target{};
    RenderTarget last_pass_target{};
    /// The timestamps of the passes of the command buffer being recorded (AttachPassTiming).
    std::shared_ptr<PassTimingBatch> timing_batch;
    bool timing_attached{};
};

} // namespace Metal
