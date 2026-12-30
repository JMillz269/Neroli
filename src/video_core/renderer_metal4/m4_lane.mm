// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#import <Metal/Metal.h>
#import <QuartzCore/CABase.h>
#import <QuartzCore/CAMetalLayer.h>
#include <objc/message.h>

#include <algorithm>
#include <atomic>
#include <array>
#include <bit>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "common/logging/log.h"
#include "common/settings.h"
#include "video_core/renderer_metal/mtl_scheduler.h"
#include "video_core/renderer_metal4/m4_lane.h"
#include "video_core/renderer_metal4/renderer_metal4.h"

// Everything below runs only once Metal4::IsSupported() has checked for iOS 26 / macOS 26 (the
// lane is never created otherwise), so the availability of each Metal 4 call is not checked again.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunguarded-availability"
#pragma clang diagnostic ignored "-Wunguarded-availability-new"

namespace {

/// Bindings per stage. The classic renderer binds at most a handful of each.
constexpr NSUInteger kBufferBinds = 31;
constexpr NSUInteger kTextureBinds = 31;
constexpr NSUInteger kSamplerBinds = 16;

/// The upload ring holding the classic setVertexBytes/setFragmentBytes data.
constexpr NSUInteger kUploadChunk = 512 * 1024;
constexpr NSUInteger kUploadAlign = 256;

/// Command buffers recorded but not done on the GPU yet. A lane command buffer may wait on the
/// GPU for classic work that is only submitted at the end of the frame, so the lane must never
/// wait for its own slots while recording one frame: this is far above the hand-offs of a frame.
/// From there on it waits for the oldest, and only goes above it when that one never finishes.
constexpr std::size_t kMaxSlots = 64;

/// How long a wait for the GPU goes on without any command buffer finishing, before it is given
/// up on. In two halves: the time the app is suspended may count, and must not use up all of it.
constexpr u64 kStuckHalfMs = 10000;
/// The waits after that, as long as still nothing has finished.
constexpr u64 kStuckAgainMs = 1000;

/// A resource unused for this many submits leaves the residency set (once the GPU is done with it).
constexpr u64 kResidencyKeep = 64;
/// The same for a layer not drawn into while it still exists. Longer: a still picture is not
/// presented again and again.
constexpr u64 kLayerKeep = 1024;

constexpr MTLStages kAllWork = MTLStageVertex | MTLStageFragment | MTLStageDispatch | MTLStageBlit;
/// What a render pass waits for the earlier work in. Only the fragment stage: the renderer reads
/// no texture in vertex shaders, and its vertex data is written by the CPU, so the vertex work of
/// a pass can overlap the fragment work before it. Attachments load in the fragment stage.
constexpr MTLStages kRenderWork = MTLStageFragment;
constexpr MTLStages kCopyWork = MTLStageDispatch | MTLStageBlit;

} // Anonymous namespace

namespace Metal4 {

bool LaneRequested() {
    return Settings::values.graphics_api.GetValue() == Settings::GraphicsAPI::Metal4 &&
           IsSupported();
}

struct StageClock {
    id<MTL4CounterHeap> heap = nil;
    double seconds_per_tick = 0.0;
};

std::array<double, STAGE_STAMPS> ReadStageClock(const StageClock& clock) {
    std::array<double, STAGE_STAMPS> result{};
    NSData* data = [clock.heap resolveCounterRange:NSMakeRange(0, STAGE_STAMPS)];
    std::array<MTL4TimestampHeapEntry, STAGE_STAMPS> entries{};
    if (data == nil || data.length < sizeof(entries)) {
        return result;
    }
    std::memcpy(entries.data(), data.bytes, sizeof(entries));
    for (std::size_t i = 0; i < result.size(); i++) {
        result[i] = static_cast<double>(entries[i].timestamp) * clock.seconds_per_tick;
    }
    return result;
}

struct Lane::Impl {
    /// One command buffer being recorded or in flight, with what it needs until the GPU is done.
    struct Slot {
        id<MTL4CommandAllocator> allocator = nil;
        id<MTL4CommandBuffer> command_buffer = nil;
        /// Everything the commands use, each once: kept alive (Metal 4 command buffers do not
        /// retain) until the GPU is done, and the allocations among them made resident.
        std::unordered_set<const void*> seen;
        std::vector<id> retained;
        std::vector<id<MTLAllocation>> allocations;
        /// Drawables this command buffer draws into: the queue waits for the display to be done
        /// with them before it runs (see Lane::UseDrawable).
        std::vector<id<MTLDrawable>> drawable_waits;
        std::vector<id<MTLBuffer>> uploads;
        std::size_t upload_index = 0;
        NSUInteger upload_offset = 0;
        /// Free once done_event reaches it (0: never submitted). Never before: the GPU reads the
        /// allocator's memory and everything retained until then.
        u64 serial = 0;
        bool frame_generation = false; ///< Lane::MarkFrameGeneration
    };

    id<MTLDevice> device = nil;
    id<MTL4CommandQueue> queue = nil;
    id<MTLSharedEvent> done_event = nil;
    id<MTLSharedEvent> to_classic = nil;
    id<MTLSharedEvent> to_lane = nil;
    u64 done_value = 0;
    /// What done_event was at when a wait was given up on: while it stays there the GPU is stuck.
    std::optional<u64> stuck_at;
    u64 to_classic_value = 0;
    u64 to_lane_value = 0;
    /// The next submit waits for this value of to_lane first (0: nothing to wait for).
    u64 pending_wait = 0;
    /// One table per render stage, shared by every pass: the encoder takes a copy of the
    /// bindings at each draw, so a table can be changed between draws like classic bindings.
    /// A classic pass starts with nothing bound, a table keeps what the pass before left in it:
    /// it is emptied when a pass is opened (EmptyTable).
    id<MTL4ArgumentTable> vertex_table = nil;
    id<MTL4ArgumentTable> fragment_table = nil;
    id<MTL4ArgumentTable> compute_table = nil;

    // Presentation on Metal 4.
    bool presentation_next = false; ///< Lane::MarkPresentation

    /// The clocks made so far (see Lane::NewStageClock).
    std::vector<std::shared_ptr<StageClock>> stage_clocks;

    /// MetalFX's Metal 4 effects are made with it (see Lane::Compiler).
    id<MTL4Compiler> compiler = nil;
    /// Signalled once all work before an effect is done; the effect waits for it (its fence).
    id<MTLFence> effect_fence = nil;
    /// Completion handlers waiting for the next submit (see Lane::AddCompletedHandler).
    NSMutableArray* pending_handlers = nil;
    MTLSharedEventListener* listener = nil;
    /// Drawables given to UseDrawable that no pass drew into yet.
    std::vector<id<MTLDrawable>> drawables_to_wait;
    /// A layer that was drawn into: the queue has its residency set (its drawables' textures)
    /// until the layer is gone or no longer used, and the GPU is done with it. A queue takes 32
    /// sets at most, and what is in one stays resident.
    struct LayerResidency {
        __weak CAMetalLayer* layer = nil;
        id<MTLResidencySet> set = nil;
        u64 last_serial = 0;
    };
    std::vector<LayerResidency> layer_sets;
    id command_buffer_adapter = nil;
    std::vector<std::unique_ptr<Slot>> slots;
    Slot* current = nullptr;
    /// Changes with each command buffer begun: what was noted for the command buffer being
    /// recorded is only known under the same generation (and kept alive by it, so a pointer
    /// cannot be reused by another object within one).
    u64 generation = 0;

    /// One residency set for the queue, holding every allocation used recently. Updated only when
    /// one is new or has not been used for kResidencyKeep submits, instead of being rebuilt for
    /// every command buffer.
    struct Resident {
        id<MTLAllocation> allocation = nil; // Kept alive while resident
        u64 last_serial = 0;
    };
    id<MTLResidencySet> residency = nil;
    std::unordered_map<const void*, Resident> residents;
    u64 last_prune = 0;

    /// What each argument table index holds, to skip binding the same thing again.
    struct Bound {
        const void* object = nullptr; ///< The buffer, texture or sampler (null: bytes or nothing)
        NSUInteger offset = 0;        ///< For buffers
        MTLGPUAddress base = 0;       ///< For buffers: the buffer's address (set*BufferOffset)
        u64 generation = 0;           ///< The command buffer it was noted for
    };
    /// The indices of a table set since it was last emptied, a bit each.
    struct TableUse {
        u32 buffers = 0;
        u32 textures = 0;
        u32 samplers = 0;
    };
    static_assert(kBufferBinds <= 32 && kTextureBinds <= 32 && kSamplerBinds <= 32);
    struct TableState {
        std::array<Bound, kBufferBinds> buffers{};
        std::array<Bound, kTextureBinds> textures{};
        std::array<Bound, kSamplerBinds> samplers{};
        TableUse used;
    };
    TableState vertex_bound;
    TableState fragment_bound;
    TableUse compute_used;

    /// Takes everything out of a table that was set. A shader reading an index its pass did not
    /// set gets nothing, as on classic Metal, not what another pass had there (by now perhaps
    /// something freed, or not resident).
    static void EmptyTable(id<MTL4ArgumentTable> table, TableUse& used) {
        for (u32 left = used.buffers; left != 0; left &= left - 1) {
            [table setAddress:0 atIndex:std::countr_zero(left)];
        }
        for (u32 left = used.textures; left != 0; left &= left - 1) {
            [table setTexture:MTLResourceID{} atIndex:std::countr_zero(left)];
        }
        for (u32 left = used.samplers; left != 0; left &= left - 1) {
            [table setSamplerState:MTLResourceID{} atIndex:std::countr_zero(left)];
        }
        used = {};
    }

    /// What lane work since the last copy queue barrier read and wrote (by memory: a view counts
    /// as its parent, a buffer texture as its buffer). A copy that conflicts with it waits for
    /// all earlier work (a queue barrier); one that does not runs alongside it. A conflict seen
    /// where there is none only costs a barrier, so these err toward more entries, never fewer.
    /// Only a barrier that holds back copies empties them, not that of a render pass.
    std::unordered_set<const void*> read_since;
    std::unordered_set<const void*> written_since;
    /// A copy wrote a buffer since the last render pass that waited before its vertex stage:
    /// the next render pass also waits before vertex work (its vertex shaders read buffers).
    bool buffer_copied = false;
    /// Vertex shaders wrote a buffer later ones read (Lane::NoteVertexWrites): the next render
    /// pass's vertex work waits for the vertex work before it.
    bool vertex_wrote = false;
    struct KeyEntry {
        const void* key = nullptr;
        u64 generation = 0;
    };
    /// A texture's memory key, worked out once per command buffer (a pointer cannot stand for
    /// another texture within one: the command buffer keeps what it uses alive).
    std::unordered_map<const void*, KeyEntry> texture_keys;

    const void* TextureKey(id<MTLTexture> texture) {
        if (texture == nil) {
            return nullptr;
        }
        if (texture_keys.size() > 16384) {
            texture_keys.clear();
        }
        KeyEntry& entry = texture_keys[(__bridge const void*)texture];
        if (entry.key == nullptr || entry.generation != generation) {
            id<MTLTexture> root = texture;
            while (root.parentTexture != nil) {
                root = root.parentTexture;
            }
            id<MTLBuffer> backing = root.buffer;
            entry.key = backing != nil ? (__bridge const void*)backing : (__bridge const void*)root;
            entry.generation = generation;
        }
        return entry.key;
    }

    void NoteRead(const void* key) {
        if (key != nullptr) {
            read_since.insert(key);
        }
    }

    void NoteWrite(const void* key) {
        if (key != nullptr) {
            written_since.insert(key);
        }
    }

    /// Whether `bound` already holds `object` (at `offset`) for this command buffer; records it
    /// as bound when not.
    bool AlreadyBound(Bound& bound, id object, NSUInteger offset = 0) {
        const void* pointer = (__bridge const void*)object;
        if (object != nil && bound.object == pointer && bound.offset == offset &&
            bound.generation == generation) {
            return true;
        }
        bound = {object != nil ? pointer : nullptr, offset, 0, generation};
        return false;
    }

    Slot& Begin();
    /// One more slot, nullptr when Metal does not make its command buffer (no memory).
    Slot* AddSlot();
    /// Waits until done_event reaches `serial`. False when the GPU is stuck before it: what the
    /// command buffers up to there use may still be read and written, whenever it goes on.
    bool WaitUntilDone(u64 serial);
    /// Runs the pending completion handlers once done_event reaches `serial`.
    void RunHandlersAt(u64 serial);
    /// A pass that waits for all earlier work and then updates effect_fence, and holds back the
    /// effect after it, whether that computes, copies or renders (see
    /// Lane::CommandBufferForEffect).
    void EffectBarrier();
    /// Whether `object` is new to the command buffer being recorded (and keeps it alive).
    bool Note(id object);
    void UseObject(id object);
    void UseBuffer(id<MTLBuffer> buffer);
    void UseTexture(id<MTLTexture> texture);
    /// The command buffer being recorded draws into a drawable of `layer`.
    void UseLayer(CAMetalLayer* layer);
    /// Takes the residency sets of layers not used any more from the queue.
    void PruneLayers(u64 serial, u64 completed);
    MTLResourceID TextureID(id<MTLTexture> texture);
    MTLResourceID SamplerID(id<MTLSamplerState> sampler);
    MTLGPUAddress Upload(const void* bytes, NSUInteger length);
};

bool Lane::Impl::WaitUntilDone(u64 serial) {
    u64 reached = done_event.signaledValue;
    if (reached >= serial) {
        return true;
    }
    if (stuck_at == reached) {
        return [done_event waitUntilSignaledValue:serial timeoutMS:kStuckAgainMs];
    }
    for (int without_progress = 0; without_progress < 2;) {
        if ([done_event waitUntilSignaledValue:serial timeoutMS:kStuckHalfMs]) {
            return true;
        }
        const u64 now = done_event.signaledValue;
        without_progress = now == reached ? without_progress + 1 : 0;
        reached = now;
        LOG_ERROR(Render, "Metal 4: command buffer {} did not finish in {} s (the GPU is done up "
                          "to {})",
                  serial, kStuckHalfMs / 1000, reached);
    }
    stuck_at = reached;
    return false;
}

Lane::Impl::Slot* Lane::Impl::AddSlot() {
    auto fresh = std::make_unique<Slot>();
    fresh->allocator = [device newCommandAllocator];
    fresh->command_buffer = [device newCommandBuffer];
    if (fresh->allocator == nil || fresh->command_buffer == nil) {
        LOG_ERROR(Render, "Metal 4: could not create a command buffer (there are {})",
                  slots.size());
        return nullptr;
    }
    slots.push_back(std::move(fresh));
    return slots.back().get();
}

Lane::Impl::Slot& Lane::Impl::Begin() {
    if (current != nullptr) {
        return *current;
    }
    const u64 completed = done_event.signaledValue;
    Slot* slot = nullptr;
    for (const auto& candidate : slots) {
        if (candidate->serial <= completed) {
            slot = candidate.get();
            break;
        }
    }
    if (slot == nullptr && slots.size() < kMaxSlots) {
        slot = AddSlot();
    }
    while (slot == nullptr) {
        // There is always one, see Create.
        const auto oldest = std::min_element(
            slots.begin(), slots.end(),
            [](const auto& a, const auto& b) { return a->serial < b->serial; });
        LOG_WARNING(Render, "Metal 4: {} command buffers in flight, waiting for the oldest",
                    slots.size());
        if (WaitUntilDone((*oldest)->serial)) {
            slot = oldest->get();
        } else {
            // Still the GPU's: resetting its allocator would take the commands away under it.
            LOG_ERROR(Render, "Metal 4: the GPU is stuck, adding a command buffer");
            slot = AddSlot();
        }
    }
    [slot->allocator reset];
    slot->seen.clear();
    slot->retained.clear();
    slot->allocations.clear();
    slot->drawable_waits.clear();
    slot->upload_index = 0;
    slot->upload_offset = 0;
    slot->frame_generation = false;
    [slot->command_buffer beginCommandBufferWithAllocator:slot->allocator];
    current = slot;
    generation++;
    return *slot;
}

bool Lane::Impl::Note(id object) {
    if (object == nil || !current->seen.insert((__bridge const void*)object).second) {
        return false;
    }
    current->retained.push_back(object);
    return true;
}

void Lane::Impl::UseObject(id object) {
    Note(object);
}

void Lane::Impl::UseBuffer(id<MTLBuffer> buffer) {
    if (!Note(buffer)) {
        return; // Already used by this command buffer
    }
    current->allocations.push_back((id<MTLAllocation>)buffer);
    id<MTLHeap> heap = buffer.heap;
    if (Note(heap)) {
        current->allocations.push_back((id<MTLAllocation>)heap);
    }
}

void Lane::Impl::UseTexture(id<MTLTexture> texture) {
    // A view uses the memory of its parent, a buffer texture that of its buffer. Walked once per
    // texture and command buffer: binds of a texture already used cost one hash lookup.
    while (Note(texture)) {
        if (!texture.framebufferOnly) {
            // A drawable's texture is resident through its layer's set (see UseDrawable).
            current->allocations.push_back((id<MTLAllocation>)texture);
        }
        UseBuffer(texture.buffer);
        id<MTLHeap> heap = texture.heap;
        if (Note(heap)) {
            current->allocations.push_back((id<MTLAllocation>)heap);
        }
        texture = texture.parentTexture;
    }
}

void Lane::Impl::UseLayer(CAMetalLayer* layer) {
    SEL residency_set = NSSelectorFromString(@"residencySet");
    if (layer == nil || ![layer respondsToSelector:residency_set]) {
        return;
    }
    id<MTLResidencySet> set = ((id(*)(id, SEL))objc_msgSend)(layer, residency_set);
    if (set == nil) {
        return;
    }
    auto it = std::find_if(layer_sets.begin(), layer_sets.end(),
                           [&](const LayerResidency& entry) { return entry.set == set; });
    if (it == layer_sets.end()) {
        [queue addResidencySet:set];
        it = layer_sets.insert(layer_sets.end(), LayerResidency{layer, set, 0});
    }
    it->last_serial = done_value + 1; // That of the command buffer being recorded
}

void Lane::Impl::PruneLayers(u64 serial, u64 completed) {
    for (auto it = layer_sets.begin(); it != layer_sets.end();) {
        const bool unused = it->layer == nil || it->last_serial + kLayerKeep <= serial;
        if (!unused || it->last_serial > completed) {
            ++it;
            continue;
        }
        LOG_INFO(Render, "Metal 4: the drawables of a layer not shown any more leave the queue");
        [queue removeResidencySet:it->set];
        it = layer_sets.erase(it);
    }
}

MTLResourceID Lane::Impl::TextureID(id<MTLTexture> texture) {
    if (texture == nil) {
        return MTLResourceID{};
    }
    UseTexture(texture);
    return texture.gpuResourceID;
}

MTLResourceID Lane::Impl::SamplerID(id<MTLSamplerState> sampler) {
    if (sampler == nil) {
        return MTLResourceID{};
    }
    UseObject(sampler);
    return sampler.gpuResourceID;
}

MTLGPUAddress Lane::Impl::Upload(const void* bytes, NSUInteger length) {
    Slot& slot = *current;
    const NSUInteger size = std::max<NSUInteger>(length, 1);
    for (;;) {
        if (slot.upload_index == slot.uploads.size()) {
            id<MTLBuffer> buffer =
                [device newBufferWithLength:std::max(kUploadChunk, size)
                                    options:MTLResourceStorageModeShared |
                                            MTLResourceCPUCacheModeWriteCombined];
            buffer.label = @"Metal 4 lane uploads";
            slot.uploads.push_back(buffer);
            slot.upload_offset = 0;
        }
        if (slot.upload_offset + size <= slot.uploads[slot.upload_index].length) {
            break;
        }
        slot.upload_index++;
        slot.upload_offset = 0;
    }
    id<MTLBuffer> buffer = slot.uploads[slot.upload_index];
    if (bytes != nullptr && length != 0) {
        std::memcpy(static_cast<u8*>(buffer.contents) + slot.upload_offset, bytes, length);
    }
    const MTLGPUAddress address = buffer.gpuAddress + slot.upload_offset;
    slot.upload_offset = (slot.upload_offset + size + kUploadAlign - 1) & ~(kUploadAlign - 1);
    UseBuffer(buffer);
    return address;
}

} // namespace Metal4

/// Takes the classic render encoder calls the renderer makes and records them into a Metal 4
/// render encoder. Only the calls the renderer makes are here; any other one is logged (by its
/// name) before the usual unrecognized-selector exception.
@interface AZM4RenderEncoder : NSObject
- (instancetype)initWithLane:(Metal4::Lane::Impl*)lane
                     encoder:(id<MTL4RenderCommandEncoder>)encoder;
@end

@implementation AZM4RenderEncoder {
    Metal4::Lane::Impl* _lane;
    id<MTL4RenderCommandEncoder> _encoder;
    NSString* _label;
}

- (instancetype)initWithLane:(Metal4::Lane::Impl*)lane
                     encoder:(id<MTL4RenderCommandEncoder>)encoder {
    if ((self = [super init])) {
        _lane = lane;
        _encoder = encoder;
    }
    return self;
}

- (void)doesNotRecognizeSelector:(SEL)selector {
    LOG_CRITICAL(Render, "Metal 4: the render pass adapter has no {}",
                 NSStringFromSelector(selector).UTF8String);
    [super doesNotRecognizeSelector:selector];
}

- (id<MTLDevice>)device {
    return _lane->device;
}

- (NSString*)label {
    return _label;
}

- (void)setLabel:(NSString*)label {
    _label = [label copy];
    _encoder.label = label;
}

- (void)endEncoding {
    [_encoder endEncoding];
    _encoder = nil;
}

- (void)pushDebugGroup:(NSString*)string {
    [_encoder pushDebugGroup:string];
}

- (void)popDebugGroup {
    [_encoder popDebugGroup];
}

- (void)insertDebugSignpost:(NSString*)string {
    [_encoder insertDebugSignpost:string];
}

// State

- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)state {
    _lane->UseObject(state);
    [_encoder setRenderPipelineState:state];
}

- (void)setDepthStencilState:(id<MTLDepthStencilState>)state {
    _lane->UseObject(state);
    [_encoder setDepthStencilState:state];
}

- (void)setViewport:(MTLViewport)viewport {
    [_encoder setViewport:viewport];
}

- (void)setScissorRect:(MTLScissorRect)rect {
    [_encoder setScissorRect:rect];
}

- (void)setCullMode:(MTLCullMode)mode {
    [_encoder setCullMode:mode];
}

- (void)setFrontFacingWinding:(MTLWinding)winding {
    [_encoder setFrontFacingWinding:winding];
}

- (void)setDepthClipMode:(MTLDepthClipMode)mode {
    [_encoder setDepthClipMode:mode];
}

- (void)setTriangleFillMode:(MTLTriangleFillMode)mode {
    [_encoder setTriangleFillMode:mode];
}

- (void)setDepthBias:(float)depthBias slopeScale:(float)slopeScale clamp:(float)clamp {
    [_encoder setDepthBias:depthBias slopeScale:slopeScale clamp:clamp];
}

- (void)setStencilReferenceValue:(uint32_t)value {
    [_encoder setStencilReferenceValue:value];
}

- (void)setStencilFrontReferenceValue:(uint32_t)front backReferenceValue:(uint32_t)back {
    [_encoder setStencilFrontReferenceValue:front backReferenceValue:back];
}

- (void)setBlendColorRed:(float)red green:(float)green blue:(float)blue alpha:(float)alpha {
    [_encoder setBlendColorRed:red green:green blue:blue alpha:alpha];
}

// Vertex bindings

- (void)setVertexBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index >= kBufferBinds) {
        return;
    }
    _lane->NoteRead((__bridge const void*)buffer);
    if (_lane->AlreadyBound(_lane->vertex_bound.buffers[index], buffer, offset)) {
        return;
    }
    _lane->UseBuffer(buffer);
    _lane->vertex_bound.buffers[index].base = buffer != nil ? buffer.gpuAddress : 0;
    _lane->vertex_bound.used.buffers |= 1u << index;
    [_lane->vertex_table setAddress:buffer != nil ? buffer.gpuAddress + offset : 0 atIndex:index];
}

- (void)setVertexBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index >= kBufferBinds) {
        return;
    }
    Metal4::Lane::Impl::Bound& bound = _lane->vertex_bound.buffers[index];
    if (bound.base == 0 || bound.offset == offset) {
        return;
    }
    bound.offset = offset;
    [_lane->vertex_table setAddress:bound.base + offset atIndex:index];
}

- (void)setVertexBytes:(const void*)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    if (index >= kBufferBinds) {
        return;
    }
    _lane->vertex_bound.buffers[index] = {};
    _lane->vertex_bound.used.buffers |= 1u << index;
    [_lane->vertex_table setAddress:_lane->Upload(bytes, length) atIndex:index];
}

- (void)setVertexTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index {
    _lane->NoteRead(_lane->TextureKey(texture));
    if (index < kTextureBinds &&
        !_lane->AlreadyBound(_lane->vertex_bound.textures[index], texture)) {
        _lane->vertex_bound.used.textures |= 1u << index;
        [_lane->vertex_table setTexture:_lane->TextureID(texture) atIndex:index];
    }
}

- (void)setVertexSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index {
    if (index < kSamplerBinds &&
        !_lane->AlreadyBound(_lane->vertex_bound.samplers[index], sampler)) {
        _lane->vertex_bound.used.samplers |= 1u << index;
        [_lane->vertex_table setSamplerState:_lane->SamplerID(sampler) atIndex:index];
    }
}

// Fragment bindings

- (void)setFragmentBuffer:(id<MTLBuffer>)buffer
                   offset:(NSUInteger)offset
                  atIndex:(NSUInteger)index {
    if (index >= kBufferBinds) {
        return;
    }
    _lane->NoteRead((__bridge const void*)buffer);
    if (_lane->AlreadyBound(_lane->fragment_bound.buffers[index], buffer, offset)) {
        return;
    }
    _lane->UseBuffer(buffer);
    _lane->fragment_bound.buffers[index].base = buffer != nil ? buffer.gpuAddress : 0;
    _lane->fragment_bound.used.buffers |= 1u << index;
    [_lane->fragment_table setAddress:buffer != nil ? buffer.gpuAddress + offset : 0
                              atIndex:index];
}

- (void)setFragmentBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index >= kBufferBinds) {
        return;
    }
    Metal4::Lane::Impl::Bound& bound = _lane->fragment_bound.buffers[index];
    if (bound.base == 0 || bound.offset == offset) {
        return;
    }
    bound.offset = offset;
    [_lane->fragment_table setAddress:bound.base + offset atIndex:index];
}

- (void)setFragmentBytes:(const void*)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    if (index >= kBufferBinds) {
        return;
    }
    _lane->fragment_bound.buffers[index] = {};
    _lane->fragment_bound.used.buffers |= 1u << index;
    [_lane->fragment_table setAddress:_lane->Upload(bytes, length) atIndex:index];
}

- (void)setFragmentTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index {
    _lane->NoteRead(_lane->TextureKey(texture));
    if (index < kTextureBinds &&
        !_lane->AlreadyBound(_lane->fragment_bound.textures[index], texture)) {
        _lane->fragment_bound.used.textures |= 1u << index;
        [_lane->fragment_table setTexture:_lane->TextureID(texture) atIndex:index];
    }
}

- (void)setFragmentSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index {
    if (index < kSamplerBinds &&
        !_lane->AlreadyBound(_lane->fragment_bound.samplers[index], sampler)) {
        _lane->fragment_bound.used.samplers |= 1u << index;
        [_lane->fragment_table setSamplerState:_lane->SamplerID(sampler) atIndex:index];
    }
}

// Draws

- (void)drawPrimitives:(MTLPrimitiveType)type
           vertexStart:(NSUInteger)start
           vertexCount:(NSUInteger)count {
    [_encoder drawPrimitives:type vertexStart:start vertexCount:count];
}

- (void)drawPrimitives:(MTLPrimitiveType)type
           vertexStart:(NSUInteger)start
           vertexCount:(NSUInteger)count
         instanceCount:(NSUInteger)instances {
    [_encoder drawPrimitives:type vertexStart:start vertexCount:count instanceCount:instances];
}

- (void)drawPrimitives:(MTLPrimitiveType)type
           vertexStart:(NSUInteger)start
           vertexCount:(NSUInteger)count
         instanceCount:(NSUInteger)instances
          baseInstance:(NSUInteger)baseInstance {
    [_encoder drawPrimitives:type
                 vertexStart:start
                 vertexCount:count
               instanceCount:instances
                baseInstance:baseInstance];
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)type
                   indexCount:(NSUInteger)count
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(id<MTLBuffer>)buffer
            indexBufferOffset:(NSUInteger)offset {
    _lane->NoteRead((__bridge const void*)buffer);
    _lane->UseBuffer(buffer);
    [_encoder drawIndexedPrimitives:type
                         indexCount:count
                          indexType:indexType
                        indexBuffer:buffer.gpuAddress + offset
                  indexBufferLength:buffer.length - offset];
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)type
                   indexCount:(NSUInteger)count
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(id<MTLBuffer>)buffer
            indexBufferOffset:(NSUInteger)offset
                instanceCount:(NSUInteger)instances {
    _lane->NoteRead((__bridge const void*)buffer);
    _lane->UseBuffer(buffer);
    [_encoder drawIndexedPrimitives:type
                         indexCount:count
                          indexType:indexType
                        indexBuffer:buffer.gpuAddress + offset
                  indexBufferLength:buffer.length - offset
                      instanceCount:instances];
}

@end

/// Takes the classic blit encoder calls the renderer makes and records them into a Metal 4
/// compute encoder (which does the copies in Metal 4). Copies in one classic blit encoder are
/// ordered; Metal 4 does not order them, so each one waits for the ones before it.
@interface AZM4BlitEncoder : NSObject
- (instancetype)initWithLane:(Metal4::Lane::Impl*)lane
                     encoder:(id<MTL4ComputeCommandEncoder>)encoder;
@end

@implementation AZM4BlitEncoder {
    Metal4::Lane::Impl* _lane;
    id<MTL4ComputeCommandEncoder> _encoder;
    NSString* _label;
    /// Copies were recorded since the last barrier in the current Metal 4 encoder.
    bool _recorded;
    /// This adapter's copies wait for all earlier lane work (a queue barrier was encoded).
    bool _queueBarrier;
    /// What the copies since the last barrier in this adapter read and wrote.
    std::unordered_set<const void*> _read;
    std::unordered_set<const void*> _written;
}

- (instancetype)initWithLane:(Metal4::Lane::Impl*)lane
                     encoder:(id<MTL4ComputeCommandEncoder>)encoder {
    if ((self = [super init])) {
        _lane = lane;
        _encoder = encoder;
        _recorded = false;
        _queueBarrier = false;
    }
    return self;
}

- (void)doesNotRecognizeSelector:(SEL)selector {
    LOG_CRITICAL(Render, "Metal 4: the copy adapter has no {}",
                 NSStringFromSelector(selector).UTF8String);
    [super doesNotRecognizeSelector:selector];
}

/// Before each copy, by what it reads and writes (memory keys, see Lane::Impl::TextureKey):
/// - It conflicts with earlier lane work (reads what it wrote, writes what it read or wrote):
///   it waits for all of it with a queue barrier. That barrier must come first in its encoder,
///   so an encoder that already holds copies is ended and a new one begun.
/// - It conflicts with a copy before it in this encoder: a barrier inside the encoder.
/// - Otherwise it runs alongside the work before it (an upload into a texture nothing used yet).
- (void)orderReading:(const void*)read writing:(const void*)written {
    Metal4::Lane::Impl& lane = *_lane;
    const auto in = [](const std::unordered_set<const void*>& set, const void* key) {
        return key != nullptr && set.count(key) != 0;
    };
    const bool queue_conflict =
        in(lane.written_since, read) || in(lane.written_since, written) ||
        in(lane.read_since, written) ||
        lane.read_since.size() + lane.written_since.size() > 8192;
    if (!_queueBarrier && queue_conflict) {
        if (_recorded) {
            [_encoder endEncoding];
            _encoder = [lane.current->command_buffer computeCommandEncoder];
            if (_label != nil) {
                _encoder.label = _label;
            }
        }
        [_encoder barrierAfterQueueStages:kAllWork
                             beforeStages:kCopyWork
                        visibilityOptions:MTL4VisibilityOptionDevice];
        // Everything recorded before now is done before this and any later copy starts.
        lane.read_since.clear();
        lane.written_since.clear();
        _read.clear();
        _written.clear();
        _queueBarrier = true;
        _recorded = false;
    }
    if (_recorded && (in(_written, read) || in(_written, written) || in(_read, written))) {
        [_encoder barrierAfterEncoderStages:kCopyWork
                        beforeEncoderStages:kCopyWork
                          visibilityOptions:MTL4VisibilityOptionDevice];
        _read.clear();
        _written.clear();
    }
    if (read != nullptr) {
        _read.insert(read);
        lane.read_since.insert(read);
    }
    if (written != nullptr) {
        _written.insert(written);
        lane.written_since.insert(written);
    }
    _recorded = true;
}

- (id<MTLDevice>)device {
    return _lane->device;
}

- (NSString*)label {
    return _label;
}

- (void)setLabel:(NSString*)label {
    _label = [label copy];
    _encoder.label = label;
}

- (void)endEncoding {
    [_encoder endEncoding];
    _encoder = nil;
}

- (void)pushDebugGroup:(NSString*)string {
    [_encoder pushDebugGroup:string];
}

- (void)popDebugGroup {
    [_encoder popDebugGroup];
}

- (void)insertDebugSignpost:(NSString*)string {
    [_encoder insertDebugSignpost:string];
}

- (void)copyFromTexture:(id<MTLTexture>)source toTexture:(id<MTLTexture>)destination {
    [self orderReading:_lane->TextureKey(source) writing:_lane->TextureKey(destination)];
    _lane->UseTexture(source);
    _lane->UseTexture(destination);
    [_encoder copyFromTexture:source toTexture:destination];
}

- (void)copyFromTexture:(id<MTLTexture>)source
            sourceSlice:(NSUInteger)sourceSlice
            sourceLevel:(NSUInteger)sourceLevel
              toTexture:(id<MTLTexture>)destination
       destinationSlice:(NSUInteger)destinationSlice
       destinationLevel:(NSUInteger)destinationLevel
             sliceCount:(NSUInteger)sliceCount
             levelCount:(NSUInteger)levelCount {
    [self orderReading:_lane->TextureKey(source) writing:_lane->TextureKey(destination)];
    _lane->UseTexture(source);
    _lane->UseTexture(destination);
    [_encoder copyFromTexture:source
                  sourceSlice:sourceSlice
                  sourceLevel:sourceLevel
                    toTexture:destination
             destinationSlice:destinationSlice
             destinationLevel:destinationLevel
                   sliceCount:sliceCount
                   levelCount:levelCount];
}

- (void)copyFromTexture:(id<MTLTexture>)source
            sourceSlice:(NSUInteger)sourceSlice
            sourceLevel:(NSUInteger)sourceLevel
           sourceOrigin:(MTLOrigin)sourceOrigin
             sourceSize:(MTLSize)sourceSize
              toTexture:(id<MTLTexture>)destination
       destinationSlice:(NSUInteger)destinationSlice
       destinationLevel:(NSUInteger)destinationLevel
      destinationOrigin:(MTLOrigin)destinationOrigin {
    [self orderReading:_lane->TextureKey(source) writing:_lane->TextureKey(destination)];
    _lane->UseTexture(source);
    _lane->UseTexture(destination);
    [_encoder copyFromTexture:source
                  sourceSlice:sourceSlice
                  sourceLevel:sourceLevel
                 sourceOrigin:sourceOrigin
                   sourceSize:sourceSize
                    toTexture:destination
             destinationSlice:destinationSlice
             destinationLevel:destinationLevel
            destinationOrigin:destinationOrigin];
}

- (void)copyFromTexture:(id<MTLTexture>)source
                 sourceSlice:(NSUInteger)sourceSlice
                 sourceLevel:(NSUInteger)sourceLevel
                sourceOrigin:(MTLOrigin)sourceOrigin
                  sourceSize:(MTLSize)sourceSize
                    toBuffer:(id<MTLBuffer>)destination
           destinationOffset:(NSUInteger)destinationOffset
      destinationBytesPerRow:(NSUInteger)bytesPerRow
    destinationBytesPerImage:(NSUInteger)bytesPerImage {
    [self orderReading:_lane->TextureKey(source) writing:(__bridge const void*)destination];
    _lane->buffer_copied = true;
    _lane->UseTexture(source);
    _lane->UseBuffer(destination);
    [_encoder copyFromTexture:source
                     sourceSlice:sourceSlice
                     sourceLevel:sourceLevel
                    sourceOrigin:sourceOrigin
                      sourceSize:sourceSize
                        toBuffer:destination
               destinationOffset:destinationOffset
          destinationBytesPerRow:bytesPerRow
        destinationBytesPerImage:bytesPerImage];
}

- (void)copyFromTexture:(id<MTLTexture>)source
                 sourceSlice:(NSUInteger)sourceSlice
                 sourceLevel:(NSUInteger)sourceLevel
                sourceOrigin:(MTLOrigin)sourceOrigin
                  sourceSize:(MTLSize)sourceSize
                    toBuffer:(id<MTLBuffer>)destination
           destinationOffset:(NSUInteger)destinationOffset
      destinationBytesPerRow:(NSUInteger)bytesPerRow
    destinationBytesPerImage:(NSUInteger)bytesPerImage
                     options:(MTLBlitOption)options {
    [self orderReading:_lane->TextureKey(source) writing:(__bridge const void*)destination];
    _lane->buffer_copied = true;
    _lane->UseTexture(source);
    _lane->UseBuffer(destination);
    [_encoder copyFromTexture:source
                     sourceSlice:sourceSlice
                     sourceLevel:sourceLevel
                    sourceOrigin:sourceOrigin
                      sourceSize:sourceSize
                        toBuffer:destination
               destinationOffset:destinationOffset
          destinationBytesPerRow:bytesPerRow
        destinationBytesPerImage:bytesPerImage
                         options:options];
}

- (void)copyFromBuffer:(id<MTLBuffer>)source
          sourceOffset:(NSUInteger)sourceOffset
              toBuffer:(id<MTLBuffer>)destination
     destinationOffset:(NSUInteger)destinationOffset
                  size:(NSUInteger)size {
    [self orderReading:(__bridge const void*)source writing:(__bridge const void*)destination];
    _lane->buffer_copied = true;
    _lane->UseBuffer(source);
    _lane->UseBuffer(destination);
    [_encoder copyFromBuffer:source
                sourceOffset:sourceOffset
                    toBuffer:destination
           destinationOffset:destinationOffset
                        size:size];
}

- (void)copyFromBuffer:(id<MTLBuffer>)source
           sourceOffset:(NSUInteger)sourceOffset
      sourceBytesPerRow:(NSUInteger)bytesPerRow
    sourceBytesPerImage:(NSUInteger)bytesPerImage
             sourceSize:(MTLSize)sourceSize
              toTexture:(id<MTLTexture>)destination
       destinationSlice:(NSUInteger)destinationSlice
       destinationLevel:(NSUInteger)destinationLevel
      destinationOrigin:(MTLOrigin)destinationOrigin {
    [self orderReading:(__bridge const void*)source writing:_lane->TextureKey(destination)];
    _lane->UseBuffer(source);
    _lane->UseTexture(destination);
    [_encoder copyFromBuffer:source
                sourceOffset:sourceOffset
           sourceBytesPerRow:bytesPerRow
         sourceBytesPerImage:bytesPerImage
                  sourceSize:sourceSize
                   toTexture:destination
            destinationSlice:destinationSlice
            destinationLevel:destinationLevel
           destinationOrigin:destinationOrigin];
}

- (void)copyFromBuffer:(id<MTLBuffer>)source
           sourceOffset:(NSUInteger)sourceOffset
      sourceBytesPerRow:(NSUInteger)bytesPerRow
    sourceBytesPerImage:(NSUInteger)bytesPerImage
             sourceSize:(MTLSize)sourceSize
              toTexture:(id<MTLTexture>)destination
       destinationSlice:(NSUInteger)destinationSlice
       destinationLevel:(NSUInteger)destinationLevel
      destinationOrigin:(MTLOrigin)destinationOrigin
                options:(MTLBlitOption)options {
    [self orderReading:(__bridge const void*)source writing:_lane->TextureKey(destination)];
    _lane->UseBuffer(source);
    _lane->UseTexture(destination);
    [_encoder copyFromBuffer:source
                sourceOffset:sourceOffset
           sourceBytesPerRow:bytesPerRow
         sourceBytesPerImage:bytesPerImage
                  sourceSize:sourceSize
                   toTexture:destination
            destinationSlice:destinationSlice
            destinationLevel:destinationLevel
           destinationOrigin:destinationOrigin
                     options:options];
}

- (void)generateMipmapsForTexture:(id<MTLTexture>)texture {
    [self orderReading:_lane->TextureKey(texture) writing:_lane->TextureKey(texture)];
    _lane->UseTexture(texture);
    [_encoder generateMipmapsForTexture:texture];
}

- (void)fillBuffer:(id<MTLBuffer>)buffer range:(NSRange)range value:(uint8_t)value {
    [self orderReading:nullptr writing:(__bridge const void*)buffer];
    _lane->buffer_copied = true;
    _lane->UseBuffer(buffer);
    [_encoder fillBuffer:buffer range:range value:value];
}

@end

/// Takes the classic compute encoder calls the renderer makes on Scheduler::CommandBuffer() and
/// records them into a Metal 4 compute encoder. Each dispatch waits for the dispatches before
/// it; everything a dispatch binds counts as written (for the copies after it).
@interface AZM4ComputeEncoder : NSObject
- (instancetype)initWithLane:(Metal4::Lane::Impl*)lane
                     encoder:(id<MTL4ComputeCommandEncoder>)encoder;
@end

@implementation AZM4ComputeEncoder {
    Metal4::Lane::Impl* _lane;
    id<MTL4ComputeCommandEncoder> _encoder;
    NSString* _label;
    bool _dispatched;
    std::array<MTLGPUAddress, kBufferBinds> _bufferBase;
}

- (instancetype)initWithLane:(Metal4::Lane::Impl*)lane
                     encoder:(id<MTL4ComputeCommandEncoder>)encoder {
    if ((self = [super init])) {
        _lane = lane;
        _encoder = encoder;
        _dispatched = false;
        _bufferBase.fill(0);
    }
    return self;
}

- (void)doesNotRecognizeSelector:(SEL)selector {
    LOG_CRITICAL(Render, "Metal 4: the compute adapter has no {}",
                 NSStringFromSelector(selector).UTF8String);
    [super doesNotRecognizeSelector:selector];
}

- (id<MTLDevice>)device {
    return _lane->device;
}

- (NSString*)label {
    return _label;
}

- (void)setLabel:(NSString*)label {
    _label = [label copy];
    _encoder.label = label;
}

- (void)endEncoding {
    [_encoder endEncoding];
    _encoder = nil;
}

- (void)pushDebugGroup:(NSString*)string {
    [_encoder pushDebugGroup:string];
}

- (void)popDebugGroup {
    [_encoder popDebugGroup];
}

- (void)insertDebugSignpost:(NSString*)string {
    [_encoder insertDebugSignpost:string];
}

- (void)setComputePipelineState:(id<MTLComputePipelineState>)state {
    _lane->UseObject(state);
    [_encoder setComputePipelineState:state];
}

- (void)setTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index {
    if (index >= kTextureBinds) {
        return;
    }
    _lane->NoteWrite(_lane->TextureKey(texture));
    _lane->compute_used.textures |= 1u << index;
    [_lane->compute_table setTexture:_lane->TextureID(texture) atIndex:index];
}

- (void)setSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index {
    if (index < kSamplerBinds) {
        _lane->compute_used.samplers |= 1u << index;
        [_lane->compute_table setSamplerState:_lane->SamplerID(sampler) atIndex:index];
    }
}

- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index >= kBufferBinds) {
        return;
    }
    _lane->UseBuffer(buffer);
    _lane->NoteWrite((__bridge const void*)buffer);
    if (buffer != nil) {
        _lane->buffer_copied = true; // A shader may write it; vertex work after waits for it
    }
    _bufferBase[index] = buffer != nil ? buffer.gpuAddress : 0;
    _lane->compute_used.buffers |= 1u << index;
    [_lane->compute_table setAddress:buffer != nil ? buffer.gpuAddress + offset : 0
                             atIndex:index];
}

- (void)setBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index < kBufferBinds && _bufferBase[index] != 0) {
        [_lane->compute_table setAddress:_bufferBase[index] + offset atIndex:index];
    }
}

- (void)setBytes:(const void*)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    if (index >= kBufferBinds) {
        return;
    }
    _bufferBase[index] = 0;
    _lane->compute_used.buffers |= 1u << index;
    [_lane->compute_table setAddress:_lane->Upload(bytes, length) atIndex:index];
}

- (void)order {
    if (_dispatched) {
        [_encoder barrierAfterEncoderStages:kCopyWork
                        beforeEncoderStages:kCopyWork
                          visibilityOptions:MTL4VisibilityOptionDevice];
    }
    _dispatched = true;
}

- (void)dispatchThreadgroups:(MTLSize)groups threadsPerThreadgroup:(MTLSize)threads {
    [self order];
    [_encoder dispatchThreadgroups:groups threadsPerThreadgroup:threads];
}

- (void)dispatchThreads:(MTLSize)grid threadsPerThreadgroup:(MTLSize)threads {
    [self order];
    [_encoder dispatchThreads:grid threadsPerThreadgroup:threads];
}

@end

/// What a completion handler added through the command buffer adapter gets as its command
/// buffer: the work is done, with the GPU times and error of the submit it was in (Metal 4
/// reports them per submit, not per handler; 0 for a submit without work).
@interface AZM4Finished : NSObject
- (instancetype)initWithStart:(CFTimeInterval)start end:(CFTimeInterval)end error:(NSError*)error;
@end

@implementation AZM4Finished {
    CFTimeInterval _start;
    CFTimeInterval _end;
    NSError* _error;
}
- (instancetype)initWithStart:(CFTimeInterval)start end:(CFTimeInterval)end error:(NSError*)error {
    if ((self = [super init])) {
        _start = start;
        _end = end;
        _error = error;
    }
    return self;
}
- (MTLCommandBufferStatus)status {
    return _error != nil ? MTLCommandBufferStatusError : MTLCommandBufferStatusCompleted;
}
- (NSError*)error {
    return _error;
}
- (CFTimeInterval)GPUStartTime {
    return _start;
}
- (CFTimeInterval)GPUEndTime {
    return _end;
}
- (NSString*)label {
    return @"Metal 4 lane";
}
@end

/// Takes the classic command buffer calls the renderer makes on Scheduler::CommandBuffer() and
/// records them in the lane (see Lane::CommandBufferAdapter).
@interface AZM4CommandBufferAdapter : NSObject
- (instancetype)initWithLane:(Metal4::Lane*)lane device:(id<MTLDevice>)device;
@end

@implementation AZM4CommandBufferAdapter {
    Metal4::Lane* _lane;
    id<MTLDevice> _device;
    NSString* _label;
}

- (instancetype)initWithLane:(Metal4::Lane*)lane device:(id<MTLDevice>)device {
    if ((self = [super init])) {
        _lane = lane;
        _device = device;
    }
    return self;
}

- (void)doesNotRecognizeSelector:(SEL)selector {
    LOG_CRITICAL(Render, "Metal 4: the command buffer adapter has no {}",
                 NSStringFromSelector(selector).UTF8String);
    [super doesNotRecognizeSelector:selector];
}

- (id<MTLDevice>)device {
    return _device;
}

- (NSString*)label {
    return _label;
}

- (void)setLabel:(NSString*)label {
    _label = [label copy];
}

- (void)pushDebugGroup:(NSString*)string {
}

- (void)popDebugGroup {
}

- (id<MTLRenderCommandEncoder>)renderCommandEncoderWithDescriptor:
    (MTLRenderPassDescriptor*)descriptor {
    return _lane->OpenRenderEncoder(descriptor);
}

- (id<MTLComputeCommandEncoder>)computeCommandEncoder {
    return _lane->OpenComputeEncoder();
}

- (id<MTLBlitCommandEncoder>)blitCommandEncoder {
    return _lane->OpenBlitEncoder();
}

- (void)encodeSignalEvent:(id<MTLEvent>)event value:(uint64_t)value {
    _lane->SignalEvent(event, value);
}

- (void)encodeWaitForEvent:(id<MTLEvent>)event value:(uint64_t)value {
    _lane->WaitForEvent(event, value);
}

- (void)addCompletedHandler:(MTLCommandBufferHandler)handler {
    _lane->AddCompletedHandler(handler);
}

@end

namespace Metal4 {

static std::atomic<int> g_lanes{0};

int Lane::Count() {
    return g_lanes.load(std::memory_order_relaxed);
}

std::unique_ptr<Lane> Lane::Create(id<MTLDevice> device) {
    std::unique_ptr<Lane> lane{new Lane(device)};
    // Everything is needed, and nothing is checked again where it is used.
    const Impl& made = *lane->impl;
    const std::array<std::pair<const char*, bool>, 11> needed{{
        {"command queue", made.queue != nil},
        {"done event", made.done_event != nil},
        {"event for the classic queue", made.to_classic != nil},
        {"event from the classic queue", made.to_lane != nil},
        {"event listener", made.listener != nil},
        {"residency set", made.residency != nil},
        {"vertex argument table", made.vertex_table != nil},
        {"fragment argument table", made.fragment_table != nil},
        {"compute argument table", made.compute_table != nil},
        {"effect fence", made.effect_fence != nil},
        {"first command buffer", !made.slots.empty()},
    }};
    std::string missing;
    for (const auto& [name, there] : needed) {
        if (!there) {
            missing += missing.empty() ? "" : ", ";
            missing += name;
        }
    }
    if (!missing.empty()) {
        LOG_CRITICAL(Render, "Metal 4: could not make a queue, missing: {}", missing);
        return nullptr;
    }
    return lane;
}

Lane::Lane(id<MTLDevice> device) : impl{std::make_unique<Impl>()} {
    g_lanes.fetch_add(1, std::memory_order_relaxed);
    impl->device = device;
    impl->queue = [device newMTL4CommandQueue];
    impl->done_event = [device newSharedEvent];
    impl->to_classic = [device newSharedEvent];
    impl->to_lane = [device newSharedEvent];
    impl->done_event.label = @"Metal 4 lane done";
    impl->to_classic.label = @"Metal 4 lane to classic";
    impl->to_lane.label = @"classic to Metal 4 lane";

    MTLResidencySetDescriptor* residency_desc = [MTLResidencySetDescriptor new];
    residency_desc.initialCapacity = 1024;
    residency_desc.label = @"Metal 4 lane";
    NSError* residency_error = nil;
    impl->residency = [device newResidencySetWithDescriptor:residency_desc error:&residency_error];
    if (impl->residency == nil) {
        LOG_CRITICAL(Render, "Metal 4: could not create the residency set ({})",
                     residency_error ? residency_error.localizedDescription.UTF8String
                                     : "unknown error");
    } else {
        [impl->queue addResidencySet:impl->residency];
    }

    MTL4ArgumentTableDescriptor* table_desc = [MTL4ArgumentTableDescriptor new];
    table_desc.maxBufferBindCount = kBufferBinds;
    table_desc.maxTextureBindCount = kTextureBinds;
    table_desc.maxSamplerStateBindCount = kSamplerBinds;
    table_desc.initializeBindings = YES;
    const auto make_table = [&](NSString* label) {
        table_desc.label = label;
        NSError* error = nil;
        id<MTL4ArgumentTable> table = [device newArgumentTableWithDescriptor:table_desc
                                                                       error:&error];
        if (table == nil) {
            LOG_CRITICAL(Render, "Metal 4: could not create an argument table ({})",
                         error ? error.localizedDescription.UTF8String : "unknown error");
        }
        return table;
    };
    impl->vertex_table = make_table(@"Metal 4 vertex bindings");
    impl->fragment_table = make_table(@"Metal 4 fragment bindings");
    impl->compute_table = make_table(@"Metal 4 compute bindings");
    impl->effect_fence = [device newFence];
    impl->effect_fence.label = @"Metal 4 effect inputs ready";
    impl->listener = [[MTLSharedEventListener alloc] init];
    impl->pending_handlers = [NSMutableArray array];
    // One command buffer already, so that it is known to work before anything relies on it.
    impl->AddSlot();
}

Lane::~Lane() {
    if (impl->current != nullptr) {
        // Recorded but never submitted: close it so it can be released.
        [impl->current->command_buffer endCommandBuffer];
        impl->current = nullptr;
    }
    if (WaitIdle()) {
        g_lanes.fetch_sub(1, std::memory_order_relaxed);
        return;
    }
    // The GPU may still go on with it, and Metal 4 keeps nothing alive by itself: the queue, the
    // commands and all they use stay until it is done, for good if it never is.
    LOG_ERROR(Render, "Metal 4: the GPU is not done with a closed queue, keeping what it uses");
    const std::shared_ptr<Impl> rest{std::move(impl)};
    [rest->done_event notifyListener:rest->listener
                             atValue:rest->done_value
                               block:^(id<MTLSharedEvent>, uint64_t) {
                                 // The block holds on to all of it (`rest`) until it has run.
                                 const std::size_t count = rest->slots.size();
                                 LOG_INFO(Render, "Metal 4: the GPU is done with a closed queue "
                                                  "after all ({} command buffers)",
                                          count);
                                 g_lanes.fetch_sub(1, std::memory_order_relaxed);
                               }];
}

bool Lane::CanRender(MTLRenderPassDescriptor* descriptor) {
    const auto drawable = [](id<MTLTexture> texture) {
        return texture != nil && texture.framebufferOnly;
    };
    for (NSUInteger i = 0; i < 8; ++i) {
        MTLRenderPassColorAttachmentDescriptor* color = descriptor.colorAttachments[i];
        if (drawable(color.texture) || drawable(color.resolveTexture)) {
            return false;
        }
    }
    return !drawable(descriptor.depthAttachment.texture) &&
           !drawable(descriptor.stencilAttachment.texture);
}

id<MTLRenderCommandEncoder> Lane::OpenRenderEncoder(MTLRenderPassDescriptor* descriptor) {
    Impl::Slot& slot = impl->Begin();
    MTL4RenderPassDescriptor* pass = [MTL4RenderPassDescriptor new];
    for (NSUInteger i = 0; i < 8; ++i) {
        MTLRenderPassColorAttachmentDescriptor* color = descriptor.colorAttachments[i];
        if (color.texture == nil) {
            continue;
        }
        pass.colorAttachments[i] = color;
        impl->UseTexture(color.texture);
        impl->UseTexture(color.resolveTexture);
        impl->NoteWrite(impl->TextureKey(color.texture));
        impl->NoteWrite(impl->TextureKey(color.resolveTexture));
    }
    if (descriptor.depthAttachment.texture != nil) {
        pass.depthAttachment = descriptor.depthAttachment;
        impl->UseTexture(descriptor.depthAttachment.texture);
        impl->UseTexture(descriptor.depthAttachment.resolveTexture);
        impl->NoteWrite(impl->TextureKey(descriptor.depthAttachment.texture));
        impl->NoteWrite(impl->TextureKey(descriptor.depthAttachment.resolveTexture));
    }
    if (descriptor.stencilAttachment.texture != nil) {
        pass.stencilAttachment = descriptor.stencilAttachment;
        impl->UseTexture(descriptor.stencilAttachment.texture);
        impl->UseTexture(descriptor.stencilAttachment.resolveTexture);
        impl->NoteWrite(impl->TextureKey(descriptor.stencilAttachment.texture));
        impl->NoteWrite(impl->TextureKey(descriptor.stencilAttachment.resolveTexture));
    }
    pass.renderTargetWidth = descriptor.renderTargetWidth;
    pass.renderTargetHeight = descriptor.renderTargetHeight;
    pass.renderTargetArrayLength = descriptor.renderTargetArrayLength;
    pass.defaultRasterSampleCount = descriptor.defaultRasterSampleCount;

    // A pass into a drawable given to UseDrawable: this command buffer waits for the display to
    // be done with it, and the layer's residency set (its drawables) goes to the queue.
    for (auto it = impl->drawables_to_wait.begin(); it != impl->drawables_to_wait.end();) {
        id<CAMetalDrawable> drawable = (id<CAMetalDrawable>)*it;
        bool drawn = false;
        for (NSUInteger i = 0; i < 8 && !drawn; ++i) {
            drawn = descriptor.colorAttachments[i].texture == drawable.texture;
        }
        if (!drawn) {
            ++it;
            continue;
        }
        slot.drawable_waits.push_back(*it);
        impl->UseLayer(drawable.layer);
        it = impl->drawables_to_wait.erase(it);
    }

    id<MTL4RenderCommandEncoder> encoder =
        [slot.command_buffer renderCommandEncoderWithDescriptor:pass];
    // Nothing is tracked in Metal 4: the pass's fragment work waits for everything before it.
    // read_since and written_since stay as they are: this holds back the stages named here and
    // no copies, so a copy of something drawn before this pass still has to wait by itself.
    const MTLStages before =
        impl->buffer_copied ? (MTLStageVertex | MTLStageFragment) : kRenderWork;
    impl->buffer_copied = false;
    [encoder barrierAfterQueueStages:kAllWork
                        beforeStages:before
                   visibilityOptions:MTL4VisibilityOptionDevice];
    if (impl->vertex_wrote && (before & MTLStageVertex) == 0) {
        [encoder barrierAfterQueueStages:MTLStageVertex
                            beforeStages:MTLStageVertex
                       visibilityOptions:MTL4VisibilityOptionDevice];
    }
    impl->vertex_wrote = false;
    Impl::EmptyTable(impl->vertex_table, impl->vertex_bound.used);
    Impl::EmptyTable(impl->fragment_table, impl->fragment_bound.used);
    impl->vertex_bound = {};
    impl->fragment_bound = {};
    [encoder setArgumentTable:impl->vertex_table atStages:MTLRenderStageVertex];
    [encoder setArgumentTable:impl->fragment_table atStages:MTLRenderStageFragment];
    AZM4RenderEncoder* adapter = [[AZM4RenderEncoder alloc] initWithLane:impl.get()
                                                                 encoder:encoder];
    return (id<MTLRenderCommandEncoder>)(id)adapter;
}

id<MTLBlitCommandEncoder> Lane::OpenBlitEncoder() {
    Impl::Slot& slot = impl->Begin();
    // No barrier yet: each copy waits for the earlier work it conflicts with (orderReading:).
    id<MTL4ComputeCommandEncoder> encoder = [slot.command_buffer computeCommandEncoder];
    AZM4BlitEncoder* adapter = [[AZM4BlitEncoder alloc] initWithLane:impl.get() encoder:encoder];
    return (id<MTLBlitCommandEncoder>)(id)adapter;
}

void Lane::Impl::RunHandlersAt(u64 serial) {
    if (pending_handlers.count == 0) {
        return;
    }
    NSArray* handlers = [pending_handlers copy];
    [pending_handlers removeAllObjects];
    [done_event notifyListener:listener
                       atValue:serial
                         block:^(id<MTLSharedEvent>, uint64_t) {
                           AZM4Finished* finished = [[AZM4Finished alloc] initWithStart:0.0
                                                                                    end:0.0
                                                                                  error:nil];
                           for (MTLCommandBufferHandler handler in handlers) {
                               handler((id<MTLCommandBuffer>)(id)finished);
                           }
                         }];
}

void Lane::Impl::EffectBarrier() {
    id<MTL4ComputeCommandEncoder> encoder = [current->command_buffer computeCommandEncoder];
    encoder.label = @"Metal 4 effect inputs ready";
    // The fragment stage as well: the spatial scaler is a render pass, and what it reads may come
    // from an effect that updated the same fence itself. Without it the scaler could start while
    // the frame interpolator was still writing (a barrier may name stages this encoder does not
    // have, they count for the encoders after it).
    [encoder barrierAfterQueueStages:kAllWork
                        beforeStages:kCopyWork | MTLStageFragment
                   visibilityOptions:MTL4VisibilityOptionDevice];
    [encoder updateFence:effect_fence afterEncoderStages:kCopyWork];
    [encoder endEncoding];
    // Everything before is done for this and later dispatches and copies.
    read_since.clear();
    written_since.clear();
}

id<MTLComputeCommandEncoder> Lane::OpenComputeEncoder() {
    Impl::Slot& slot = impl->Begin();
    id<MTL4ComputeCommandEncoder> encoder = [slot.command_buffer computeCommandEncoder];
    [encoder barrierAfterQueueStages:kAllWork
                        beforeStages:kCopyWork
                   visibilityOptions:MTL4VisibilityOptionDevice];
    Impl::EmptyTable(impl->compute_table, impl->compute_used);
    [encoder setArgumentTable:impl->compute_table];
    // As after a copy's queue barrier: what came before is done for later dispatches and copies.
    impl->read_since.clear();
    impl->written_since.clear();
    AZM4ComputeEncoder* adapter = [[AZM4ComputeEncoder alloc] initWithLane:impl.get()
                                                                   encoder:encoder];
    return (id<MTLComputeCommandEncoder>)(id)adapter;
}

id<MTLCommandBuffer> Lane::CommandBufferAdapter() {
    if (impl->command_buffer_adapter == nil) {
        impl->command_buffer_adapter =
            [[AZM4CommandBufferAdapter alloc] initWithLane:this device:impl->device];
    }
    return (id<MTLCommandBuffer>)impl->command_buffer_adapter;
}

void Lane::SignalEvent(id<MTLEvent> event, u64 value) {
    Submit();
    [impl->queue signalEvent:event value:value];
}

void Lane::WaitForEvent(id<MTLEvent> event, u64 value) {
    Submit();
    [impl->queue waitForEvent:event value:value];
}

void Lane::AddCompletedHandler(MTLCommandBufferHandler handler) {
    if (handler != nil) {
        [impl->pending_handlers addObject:[handler copy]];
    }
}

bool Lane::HasPendingHandlers() const {
    return impl->pending_handlers.count != 0;
}

void Lane::NoteShaderWrite(id<MTLTexture> texture) {
    impl->NoteWrite(impl->TextureKey(texture));
}

void Lane::NoteVertexWrites() {
    impl->vertex_wrote = true;
}

void Lane::UseDrawable(id<MTLDrawable> drawable) {
    if (drawable != nil) {
        impl->drawables_to_wait.push_back(drawable);
    }
}

void Lane::SignalDrawable(id<MTLDrawable> drawable) {
    // A drawable no pass drew into was never waited for: nothing to signal.
    const auto waiting =
        std::find(impl->drawables_to_wait.begin(), impl->drawables_to_wait.end(), drawable);
    if (waiting != impl->drawables_to_wait.end()) {
        impl->drawables_to_wait.erase(waiting);
        return;
    }
    [impl->queue signalDrawable:drawable];
}

id Lane::Compiler() {
    if (impl->compiler == nil) {
        NSError* error = nil;
        impl->compiler = [impl->device newCompilerWithDescriptor:[MTL4CompilerDescriptor new]
                                                           error:&error];
        if (impl->compiler == nil) {
            LOG_ERROR(Render, "Metal 4: could not make a compiler for MetalFX ({})",
                      error ? error.localizedDescription.UTF8String : "unknown error");
        }
    }
    return impl->compiler;
}

std::shared_ptr<StageClock> Lane::NewStageClock() {
    for (const std::shared_ptr<StageClock>& clock : impl->stage_clocks) {
        if (clock.use_count() == 1) {
            // The callback that held it last is done with it.
            std::atomic_thread_fence(std::memory_order_acquire);
            [clock->heap invalidateCounterRange:NSMakeRange(0, STAGE_STAMPS)];
            return clock;
        }
    }
    if (impl->stage_clocks.size() >= kMaxSlots) {
        return nullptr;
    }
    MTL4CounterHeapDescriptor* desc = [MTL4CounterHeapDescriptor new];
    desc.type = MTL4CounterHeapTypeTimestamp;
    desc.count = STAGE_STAMPS;
    auto clock = std::make_shared<StageClock>();
    NSError* error = nil;
    clock->heap = [impl->device newCounterHeapWithDescriptor:desc error:&error];
    const u64 frequency = [impl->device queryTimestampFrequency];
    if (clock->heap == nil || frequency == 0) {
        return nullptr;
    }
    clock->seconds_per_tick = 1.0 / static_cast<double>(frequency);
    impl->stage_clocks.push_back(clock);
    return clock;
}

void Lane::Stamp(StageClock& clock, u32 index) {
    if (index >= STAGE_STAMPS) {
        return;
    }
    Impl::Slot& slot = impl->Begin();
    impl->UseObject(clock.heap);
    [slot.command_buffer writeTimestampIntoHeap:clock.heap atIndex:index];
}

void Lane::MarkFrameGeneration() {
    impl->Begin().frame_generation = true;
}

void Lane::MarkPresentation() {
    impl->presentation_next = true;
}

id Lane::CommandBufferForEffect(id effect) {
    Impl::Slot& slot = impl->Begin();
    // The textures of MetalFX's effects (scalers and the frame interpolator) by their property
    // names; the output ones are written.
    static constexpr std::array<std::pair<const char*, bool>, 12> kTextures{{
        {"colorTexture", false},
        {"depthTexture", false},
        {"motionTexture", false},
        {"reactiveMaskTexture", false},
        {"exposureTexture", false},
        {"transparencyAndCompositionMaskTexture", false},
        {"prevColorTexture", false},
        {"uiTexture", false},
        {"diffuseAlbedoTexture", false},
        {"specularAlbedoTexture", false},
        {"normalTexture", false},
        {"outputTexture", true},
    }};
    std::vector<std::pair<const void*, bool>> keys;
    for (const auto& [name, written] : kTextures) {
        SEL getter = NSSelectorFromString(@(name));
        if (![effect respondsToSelector:getter]) {
            continue;
        }
        id<MTLTexture> texture = ((id(*)(id, SEL))objc_msgSend)(effect, getter);
        if (texture == nil) {
            continue;
        }
        impl->UseTexture(texture);
        keys.emplace_back(impl->TextureKey(texture), written);
    }
    SEL set_fence = NSSelectorFromString(@"setFence:");
    if ([effect respondsToSelector:set_fence]) {
        ((void (*)(id, SEL, id))objc_msgSend)(effect, set_fence, impl->effect_fence);
    }
    impl->EffectBarrier();
    for (const auto& [key, written] : keys) {
        if (written) {
            impl->NoteWrite(key);
        } else {
            impl->NoteRead(key);
        }
    }
    return slot.command_buffer;
}

bool Lane::HasWork() const {
    return impl->current != nullptr;
}

id<MTLSharedEvent> Lane::ClassicToLaneEvent() const {
    return impl->to_lane;
}

id<MTLSharedEvent> Lane::LaneToClassicEvent() const {
    return impl->to_classic;
}

u64 Lane::NextClassicToLaneValue() {
    impl->pending_wait = ++impl->to_lane_value;
    return impl->pending_wait;
}

u64 Lane::Submit(bool presentation) {
    if (impl->current == nullptr) {
        if (impl->pending_handlers.count == 0) {
            return 0;
        }
        // Nothing recorded, handlers to run: once everything submitted so far is done.
        const u64 serial = ++impl->done_value;
        [impl->queue signalEvent:impl->done_event value:serial];
        impl->RunHandlersAt(serial);
        const u64 handoff = ++impl->to_classic_value;
        [impl->queue signalEvent:impl->to_classic value:handoff];
        return handoff;
    }
    Impl::Slot& slot = *impl->current;
    impl->current = nullptr;
    if (impl->presentation_next) {
        presentation = true;
        impl->presentation_next = false;
    }

    const u64 serial = ++impl->done_value;
    bool residency_changed = false;
    for (id<MTLAllocation> allocation : slot.allocations) {
        auto [it, inserted] = impl->residents.try_emplace((__bridge const void*)allocation);
        if (inserted) {
            it->second.allocation = allocation;
            [impl->residency addAllocation:allocation];
            residency_changed = true;
        }
        it->second.last_serial = serial;
    }
    if (serial - impl->last_prune >= kResidencyKeep) {
        // Drop what has not been used for a while and is done on the GPU.
        impl->last_prune = serial;
        const u64 completed = impl->done_event.signaledValue;
        for (auto it = impl->residents.begin(); it != impl->residents.end();) {
            const u64 last = it->second.last_serial;
            if (last + kResidencyKeep <= serial && last <= completed) {
                [impl->residency removeAllocation:it->second.allocation];
                it = impl->residents.erase(it);
                residency_changed = true;
            } else {
                ++it;
            }
        }
        impl->PruneLayers(serial, completed);
    }
    if (residency_changed) {
        [impl->residency commit];
    }
    [slot.command_buffer endCommandBuffer];

    if (impl->pending_wait != 0) {
        [impl->queue waitForEvent:impl->to_lane value:impl->pending_wait];
        impl->pending_wait = 0;
    }
    for (id<MTLDrawable> drawable : slot.drawable_waits) {
        [impl->queue waitForDrawable:drawable];
    }
    // The completion handlers of this submit run once it is done on the GPU (done_event) and its
    // feedback has come (its GPU times, which frame generation measures a made frame by),
    // whichever is last.
    struct HandlerRun {
        NSArray* handlers = nil;
        std::atomic<int> remaining{2};
        CFTimeInterval start = 0.0;
        CFTimeInterval end = 0.0;
        NSError* error = nil;
        void Arrive() {
            if (remaining.fetch_sub(1, std::memory_order_acq_rel) != 1) {
                return;
            }
            AZM4Finished* finished = [[AZM4Finished alloc] initWithStart:start
                                                                     end:end
                                                                   error:error];
            for (MTLCommandBufferHandler handler in handlers) {
                handler((id<MTLCommandBuffer>)(id)finished);
            }
        }
    };
    const bool game = !slot.frame_generation;
    std::shared_ptr<HandlerRun> run;
    if (impl->pending_handlers.count != 0) {
        run = std::make_shared<HandlerRun>();
        run->handlers = [impl->pending_handlers copy];
        [impl->pending_handlers removeAllObjects];
    }
    const double committed = CACurrentMediaTime();
    MTL4CommitOptions* options = [MTL4CommitOptions new];
    [options addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
      if (feedback.error != nil) {
          LOG_CRITICAL(Render, "Metal 4 command buffer {} failed: {}", serial,
                       feedback.error.localizedDescription.UTF8String);
      }
      // The game's GPU time, like the classic command buffers' (see Scheduler::CommandBuffer);
      // a made frame's is frame generation's (MarkFrameGeneration).
      const double start = feedback.GPUStartTime;
      const double end = feedback.GPUEndTime;
      Metal::NoteGpuBusy(start, end); // All of them, also the display link's own
      // Several frames' worth: the game stood still for it. Either the GPU had this much to do or
      // was busy with something else (the system comes first), or it did not get to it.
      if (Metal::StatisticsEnabled() && end - committed > 0.06) {
          LOG_INFO(Render,
                   "Long GPU work: {} took {:.0f} ms on the GPU and began {:.0f} ms after it was "
                   "handed over",
                   !game          ? "a command buffer of the display link or a made frame"
                   : presentation ? "a frame's presentation"
                                  : "a command buffer of the game",
                   (end - start) * 1e3, (start - committed) * 1e3);
      }
      if (game && end > start) {
          const u64 ns = static_cast<u64>((end - start) * 1e9);
          Metal::GpuStats& stats = Metal::Stats();
          stats.gpu_ns.fetch_add(ns, std::memory_order_relaxed);
          stats.adapt_gpu_ns.fetch_add(ns, std::memory_order_relaxed);
          stats.lane_ns.fetch_add(ns, std::memory_order_relaxed);
          if (presentation) {
              stats.present_ns.fetch_add(ns, std::memory_order_relaxed);
          }
          double known_end = stats.game_end.load(std::memory_order_relaxed);
          while (known_end < end &&
                 !stats.game_end.compare_exchange_weak(known_end, end, std::memory_order_relaxed)) {
          }
      }
      if (run) {
          run->start = start;
          run->end = end;
          run->error = feedback.error;
          run->Arrive();
      }
    }];
    id<MTL4CommandBuffer> buffer = slot.command_buffer;
    [impl->queue commit:&buffer count:1 options:options];
    [impl->queue signalEvent:impl->done_event value:serial];
    slot.serial = serial;
    if (run) {
        [impl->done_event notifyListener:impl->listener
                                 atValue:serial
                                   block:^(id<MTLSharedEvent>, uint64_t) {
                                     run->Arrive();
                                   }];
    }

    const u64 handoff = ++impl->to_classic_value;
    [impl->queue signalEvent:impl->to_classic value:handoff];
    return handoff;
}

u64 Lane::LastSerial() const {
    return impl->done_value;
}

bool Lane::IsDone(u64 serial) const {
    return impl->done_event.signaledValue >= serial;
}

bool Lane::WaitFor(u64 serial) {
    return impl->WaitUntilDone(serial);
}

bool Lane::WaitIdle() {
    return impl->WaitUntilDone(impl->done_value);
}

} // namespace Metal4

#pragma clang diagnostic pop
