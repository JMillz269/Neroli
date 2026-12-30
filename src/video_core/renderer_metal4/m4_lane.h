// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#import <Metal/Metal.h>

#include <array>
#include <memory>
#include "common/common_types.h"

namespace Metal4 {

/// Whether the Metal 4 lane should run: the Metal 4 renderer is selected in the settings and the
/// device and system can run Metal 4 (see IsSupported in renderer_metal4.h).
bool LaneRequested();

/// When the parts of a command buffer were done on the GPU (Lane::NewStageClock, Lane::Stamp).
struct StageClock;
constexpr std::size_t STAGE_STAMPS = 8;

/// Once the GPU is done with the command buffer: the times in seconds, only good for the time
/// between two of them, and 0 for those the GPU did not note.
std::array<double, STAGE_STAMPS> ReadStageClock(const StageClock& clock);

/**
 * A Metal 4 queue with everything needed to record on it like on a classic one.
 *
 * With the Metal 4 renderer selected, the scheduler records everything in one: its own render
 * passes (game draws, clears, texture conversions) and copies, and what is recorded into
 * Scheduler::CommandBuffer() (presentation, MetalFX, frame generation). The display pacer and the
 * callbacks that show frame generation's frames have one each. See the README for who uses which.
 * A lane is used by one thread at a time.
 *
 * The encoders returned here are adapters that take the classic encoder calls the renderer makes
 * (setFragmentTexture:atIndex:, setVertexBytes:length:atIndex:, copyFromTexture:..., ...) and
 * record them the Metal 4 way: bindings go into argument tables, inline data into an upload ring,
 * and every resource touched is kept alive and made resident until the GPU is done with it. Metal 4
 * does not track hazards, so every pass waits for the passes before it (a full barrier) and every
 * copy for the earlier work it conflicts with.
 *
 * Only include from Objective-C++. No Metal 4 type appears here, so the scheduler builds with the
 * classic SDK types; the lane is only created once Metal 4 is known to be available.
 */
class Lane {
public:
    /// A lane, or nullptr when Metal did not make everything it needs (the log says what): classic
    /// Metal does its work then.
    static std::unique_ptr<Lane> Create(id<MTLDevice> device);
    /// Waits for the GPU. What it is not done with even then is kept until it is.
    ~Lane();

    Lane(const Lane&) = delete;
    Lane& operator=(const Lane&) = delete;

    /// How many lanes there are: none before a game starts.
    static int Count();

    /// Whether the lane can record this pass: not when an attachment is a drawable (the
    /// presentation stays classic).
    static bool CanRender(MTLRenderPassDescriptor* descriptor);

    /// Opens a render pass in the lane. The previous encoder must have been ended.
    id<MTLRenderCommandEncoder> OpenRenderEncoder(MTLRenderPassDescriptor* descriptor);

    /// Opens a copy encoder in the lane. The previous encoder must have been ended.
    id<MTLBlitCommandEncoder> OpenBlitEncoder();

    /// Opens a compute encoder in the lane (dispatches wait for everything before them).
    id<MTLComputeCommandEncoder> OpenComputeEncoder();

    /// A fragment shader of the pass being recorded writes `texture` (bound as a texture, not as
    /// an attachment): a later copy of it has to wait. Encoders only see that it is bound.
    void NoteShaderWrite(id<MTLTexture> texture);

    /// Vertex shaders wrote a buffer that those of later passes read: the vertex work of the next
    /// render pass waits for the vertex work before it (otherwise only its fragment work waits).
    void NoteVertexWrites();

    // Presentation on Metal 4: everything the renderer records into Scheduler::CommandBuffer()
    // goes into the lane too, through CommandBufferAdapter().

    /// An object taking the classic command buffer calls the renderer makes on
    /// Scheduler::CommandBuffer() (encoders, events, completion handlers) and recording them in
    /// the lane. The scheduler ends its own encoders before handing it out.
    id<MTLCommandBuffer> CommandBufferAdapter();

    /// After the work recorded so far: `event` takes `value` (submits what was recorded).
    void SignalEvent(id<MTLEvent> event, u64 value);

    /// Before the work recorded from now on: waits for `event` to reach `value`.
    void WaitForEvent(id<MTLEvent> event, u64 value);

    /// Runs `handler` once all the work recorded so far is done on the GPU.
    void AddCompletedHandler(MTLCommandBufferHandler handler);

    /// The drawable a pass will draw into: the command buffer with the first pass into its
    /// texture waits until the display is done with it, and SignalDrawable follows the submit.
    void UseDrawable(id<MTLDrawable> drawable);

    /// After the submit that drew into `drawable`: the drawable can be presented.
    void SignalDrawable(id<MTLDrawable> drawable);

    /// The Metal 4 command buffer being recorded (an id<MTL4CommandBuffer>), for MetalFX's
    /// Metal 4 effects: `effect`'s textures are made resident first (MetalFX's Metal 4 effects
    /// write nothing when they are not), and the effect waits for all work before it.
    id CommandBufferForEffect(id effect);

    /// The MTL4Compiler MetalFX's Metal 4 effects are made with.
    id Compiler();

    /// The command buffer being recorded is frame generation's (a made frame), not the game's:
    /// its GPU time is not counted as the game's (frame generation measures it itself, from its
    /// completion handler's GPU times).
    void MarkFrameGeneration();

    /// The next command buffer submitted with work in it is the presentation (GpuStats::
    /// present_ns), whether Submit or an event (SignalEvent, WaitForEvent) submits it. Call it
    /// before recording, with nothing recorded since the last submit.
    void MarkPresentation();

    /// A clock for the command buffer being recorded, nullptr when Metal makes none. Whoever holds
    /// on to it can read it; it is used again after that.
    std::shared_ptr<StageClock> NewStageClock();

    /// The GPU notes the time in place `index` once all the work recorded so far is done. Between
    /// two encoders. Unlike a submit for each part, the work after it does not wait.
    void Stamp(StageClock& clock, u32 index);

    /// Whether completion handlers wait for a submit (Flush submits even without work then).
    bool HasPendingHandlers() const;

    /// Whether commands were recorded since the last submit.
    bool HasWork() const;

    /// The event the classic queue signals for the lane (see NextClassicToLaneValue).
    id<MTLSharedEvent> ClassicToLaneEvent() const;

    /// The event the lane signals for the classic queue (see Submit).
    id<MTLSharedEvent> LaneToClassicEvent() const;

    /// A new value for ClassicToLaneEvent(), for the classic queue to signal. The lane's next
    /// submit waits for it.
    u64 NextClassicToLaneValue();

    /**
     * Submits what was recorded and returns the value of LaneToClassicEvent() the lane signals
     * once that work is done on the GPU (the classic queue waits for it). Returns 0 when nothing
     * was recorded.
     */
    u64 Submit(bool presentation = false);

    /// The serial of the last submit (see IsDone, WaitFor).
    u64 LastSerial() const;

    /// Whether the submit with this serial is done on the GPU.
    bool IsDone(u64 serial) const;

    /// Waits until the submit with this serial is done on the GPU. False when it is not, because
    /// the GPU finished nothing for 20 s: it may still use what was submitted.
    [[nodiscard]] bool WaitFor(u64 serial);

    /// Waits until everything submitted to the lane is done on the GPU (false: see WaitFor).
    [[nodiscard]] bool WaitIdle();

    struct Impl;

private:
    explicit Lane(id<MTLDevice> device);

    std::unique_ptr<Impl> impl;
};

} // namespace Metal4
