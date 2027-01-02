// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include <array>
#include <chrono>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "video_core/rasterizer_accelerated.h"
#include "video_core/renderer_metal/mtl_motion_match.h"
#include "video_core/renderer_metal/mtl_pipeline_cache.h"
#include "video_core/renderer_metal/mtl_stream_buffer.h"
#include "video_core/renderer_metal/mtl_texture_runtime.h"
#include "video_core/shader/generator/msl_shader_gen.h"
#include "video_core/shader/generator/shader_uniforms.h"

namespace VideoCore {
class CustomTexManager;
class RendererBase;
} // namespace VideoCore

namespace Pica {
struct FramebufferConfig;
}

namespace Metal {

class Instance;
class Scheduler;

/// Texture the presentation code draws for one of the 3DS screens.
struct ScreenInfo {
    id<MTLTexture> texture = nil;
    Common::Rectangle<f32> texcoords{0.f, 0.f, 1.f, 1.f};
    u32 width = 0;
    u32 height = 0;
    /// The depth buffer the game drew the screen's picture with (for MetalFX frame
    /// interpolation), nil when it is not known. `depth_texcoords` are the screen's part of it,
    /// like `texcoords` for the picture; `depth_reversed` when nearer things have larger values
    /// (the game's depth test is mostly "greater").
    id<MTLTexture> depth = nil;
    Common::Rectangle<f32> depth_texcoords{0.f, 0.f, 1.f, 1.f};
    bool depth_reversed = false;
    /// The game's motion vectors of the screen's picture (RG16Float, from the pixel to where it
    /// was in the frame before, in normalized device coordinates of the buffer it was drawn in),
    /// laid out like `depth` (`depth_texcoords`); nil when not known.
    id<MTLTexture> motion = nil;
    bool hud_background = false; ///< This motion snapshot may carry pre-HUD color.
    /// The color buffer the game drew the screen's 3D picture in (with `depth`), nil when not
    /// known: temporal anti-aliasing jitters only the draws into it.
    id<MTLTexture> scene_color = nil;
    /// The temporal jitter the picture was drawn with (pixels of `depth`'s buffer), and a number
    /// that changes with each new picture copied out (0 when not known): a game drawing two
    /// pictures a frame through the same buffer (the two eyes of 3D) draws each with its own.
    std::array<f32, 2> jitter{};
    u64 picture = 0;
    /// Redraw frames: the same picture drawn half way from the one before (laid out like
    /// `texture`), and a number that changes with each; nil when there is none.
    id<MTLTexture> between = nil;
    u64 between_number = 0;
};

class RasterizerMetal : public VideoCore::RasterizerAccelerated {
public:
    explicit RasterizerMetal(Memory::MemorySystem& memory, Pica::PicaCore& pica,
                             VideoCore::CustomTexManager& custom_tex_manager,
                             VideoCore::RendererBase& renderer, const Instance& instance,
                             Scheduler& scheduler);
    ~RasterizerMetal() override;

    void TickFrame();
    void LoadDefaultDiskResources(const std::atomic_bool& stop_loading,
                                  const VideoCore::DiskResourceLoadCallback& callback) override;

    void DrawTriangles() override;
    bool AccelerateDrawBatch(bool is_indexed) override;
    void FlushAll() override;
    void FlushRegion(PAddr addr, u32 size) override;
    void InvalidateRegion(PAddr addr, u32 size) override;
    void FlushAndInvalidateRegion(PAddr addr, u32 size) override;
    void ClearAll(bool flush) override;
    bool AccelerateDisplayTransfer(const Pica::DisplayTransferConfig& config) override;
    bool AccelerateTextureCopy(const Pica::DisplayTransferConfig& config) override;
    bool AccelerateFill(const Pica::MemoryFillConfig& config) override;
    bool AccelerateDisplay(const Pica::FramebufferConfig& config, PAddr framebuffer_addr,
                           u32 pixel_stride, ScreenInfo& screen_info);

private:
    /// Binding of a fragment texture slot.
    struct TextureBinding {
        id<MTLTexture> texture = nil;
        id<MTLSamplerState> sampler = nil;
    };

    /// Builds the vertex descriptor matching HardwareVertex.
    static MTLVertexDescriptor* MakeVertexDescriptor();

    /// Builds the pipeline and depth/stencil keys from the PICA registers.
    void SyncFixedState(const Framebuffer& framebuffer, u64 fs_hash, PipelineKey& pipeline_key,
                        DepthStencilKey& depth_stencil_key) const;

    /// Syncs all enabled PICA texture units
    void SyncTextureUnits(const Framebuffer& framebuffer);

    /// Binds the PICA shadow cube or texture cube to texture unit 0
    void BindShadowCube(const Pica::TexturingRegs::FullTextureConfig& texture,
                        id<MTLTexture> null_storage);
    void BindTextureCube(const Pica::TexturingRegs::FullTextureConfig& texture);

    /// Syncs and uploads the lighting, fog and proctex LUTs
    void SyncAndUploadLUTs();
    void SyncAndUploadLUTsLF();

    /// A draw whose vertices are processed by a hardware vertex shader.
    struct HardwareDraw {
        PipelineCache::ShaderHandle vertex;
        bool is_indexed{};
        /// Drawn natively by the GPU (see QualityOptions::vertex_reuse), not corner by corner.
        bool direct{};
        bool strip{};
        VertexArrayInfo vertex_info{};
        u32 vertex_count{}; ///< Vertices drawn, three per triangle.
        u32 upload_size{};  ///< Bytes of vertex and index data.
        // Filled by UploadHardwareVertices.
        Pica::Shader::Generator::MSL::VSVertexLayout layout{};
        u32 data_offset{};
        const u8* data{};  ///< The vertex data as uploaded (for the overlay fingerprint)
        u32 data_bytes{};
        /// The shader keeps and reads clip positions for the game's motion vectors
        /// (MSL::VSHardwareMotion): its buffers must be bound.
        bool motion{};
    };

    /// Copies the PICA vertex and index data of a hardware draw to the vertex buffer.
    void UploadHardwareVertices(HardwareDraw& draw);

    /**
     * Draws the software vertex batch, or the current PICA draw call with a hardware vertex shader
     * when `hw_draw` is provided.
     */
    bool Draw(HardwareDraw* hw_draw = nullptr);

    /// A draw of the frame, kept to be made once more for the in-between picture. Textures and
    /// buffers are read again when it is replayed, as they are then.
    struct RedrawDraw {
        id<MTLTexture> color = nil; ///< nil for a draw that only touches depth and stencil
        id<MTLTexture> depth = nil;
        u64 depth_clears = 0; ///< Scheduler::DepthClears of `depth` at the draw
        PipelineKey key{};
        PipelineCache::ShaderHandle vertex;
        PipelineCache::ShaderHandle fragment;
        id<MTLDepthStencilState> depth_stencil = nil;
        MTLWinding winding{};
        MTLCullMode cull{};
        u32 stencil_reference = 0;
        std::array<f32, 4> blend_color{};
        MTLViewport viewport{};
        MTLScissorRect scissor{};
        bool depth_in_vs = false;
        Pica::Shader::Generator::MSL::VSDepthData depth_data{};
        Pica::Shader::Generator::VSUniformData vs_data{};
        Pica::Shader::Generator::FSUniformData fs_data{};
        std::array<id<MTLTexture>, 10> textures{};
        std::array<id<MTLSamplerState>, 10> samplers{};
        bool hardware = false;
        bool indexed = false;
        bool direct = false;
        bool strip = false;
        bool motion = false;
        u32 vertex_offset = 0; ///< Software path: where its vertices are
        u32 data_offset = 0;   ///< Hardware path
        u32 index_offset = 0;
        u32 num_vertices = 0;
        u32 first_vertex = 0;
        u32 vertex_count = 0;
        Pica::Shader::Generator::MSL::VSVertexLayout layout{};
        Pica::Shader::Generator::VSPicaUniformData pica_data{};
        Pica::Shader::Generator::MSL::VSHardwareMotion hw_motion{};
    };
    std::vector<RedrawDraw> redraw_draws;
    /// Redraw frames: the color buffer whose redrawn picture waits for the copy to the screen.
    id<MTLTexture> redraw_for = nil;
    /// The redrawn pictures copied out, by the framebuffer they went to.
    struct RedrawShown {
        PAddr output = 0;
        TextureRuntime::Mirrored pictures;
        u64 number = 0;
        u64 made = 0; ///< swap_frames
    };
    std::array<RedrawShown, 4> redraw_shown{};
    u64 redraw_number = 0;
    id<MTLTexture> redraw_color = nil;
    id<MTLTexture> redraw_depth = nil;
    id<MTLDepthStencilState> redraw_no_depth = nil;
    /// Since the last log line.
    struct RedrawStats {
        u32 pictures = 0;
        u32 draws = 0;
        u32 moved = 0;    ///< Drawn half way
        u32 still = 0;    ///< Hardware draws with no positions of the frame before
        u32 software = 0; ///< Software path draws (drawn where they are)
        u32 camera = 0;   ///< Moved by the camera's motion alone
        u32 not_ready = 0;
    } redraw_stats;

    /// Works out on the GPU how the camera moved, from the draws of the picture in `color` that
    /// have their positions of the frame before: the projective transform of a clip position of
    /// this frame to the one of the frame before that most of their vertices follow. nil when it
    /// cannot (the classic Metal renderer, or too few draws). See VS_MOTION_CAMERA.
    id<MTLBuffer> EncodeCameraFit(id<MTLTexture> color);
    static constexpr u32 CAMERA_SAMPLES = 2048;
    struct CameraFit {
        id<MTLBuffer> samples = nil; ///< CAMERA_SAMPLES pairs of positions (now, before)
        id<MTLBuffer> result = nil;  ///< Five float4, see VS_MOTION_CAMERA
    };
    std::array<CameraFit, 8> camera_fits{}; ///< In turn: the GPU may still read the last ones
    u32 camera_fit_index = 0;
    id<MTLComputePipelineState> camera_fit_pipeline = nil;
    bool camera_fit_failed = false;
    float camera_fit_share = 0.0f; ///< Summed over the fits read back since the last log line
    u32 camera_fit_reads = 0;
    u32 camera_fit_founds = 0;     ///< Of those, the ones that found the camera

    /// Draws the recorded draws of the picture in `color` (depth `depth`) again, half way from the
    /// frame before, and puts the result into `color` in place of the picture.
    void EncodeRedraw(id<MTLTexture> color, id<MTLTexture> depth);

private:
    Scheduler& scheduler;
    TextureRuntime runtime;
    RasterizerCache res_cache;
    PipelineCache pipeline_cache;

    StreamBuffer vertex_buffer;     ///< Vertex data of the software vertex path
    StreamBuffer texture_buffer;    ///< Proctex LUTs (float2 + float4)
    StreamBuffer texture_lf_buffer; ///< Lighting and fog LUTs (float2)
    /// R16Float view of texture_lf_buffer with rows of 256 entries, for the lighting LUTs when
    /// they are read through a texture (QualityOptions::lut_textures).
    id<MTLTexture> lut_texture = nil;

    Pica::Shader::Generator::VSPicaUniformData vs_pica_data{};

    /**
     * What the current render encoder already has bound. Metal keeps the state of an encoder
     * between draws, so most of it does not need to be sent again: a game draws hundreds of
     * objects with the same pipeline, textures and uniforms, and every call costs CPU time on the
     * emulation thread. Reset whenever a new encoder begins.
     */
    struct EncoderCache {
        id<MTLRenderPipelineState> pipeline = nil;
        id<MTLDepthStencilState> depth_stencil = nil;
        MTLWinding winding{};
        MTLCullMode cull{};
        u32 stencil_reference{};
        std::array<f32, 4> blend_color{};
        MTLViewport viewport{};
        MTLScissorRect scissor{};
        bool state_valid{};
        std::array<id<MTLTexture>, 10> textures{};
        std::array<id<MTLSamplerState>, 3> samplers{};
        id<MTLTexture> shadow_buffer = nil;
        bool depth_valid{};
        Pica::Shader::Generator::MSL::VSDepthData depth{};
        bool vs_uniforms_valid{};
        std::array<u8, sizeof(Pica::Shader::Generator::VSUniformData)> vs_uniforms{};
        bool fs_uniforms_valid{};
        std::array<u8, sizeof(Pica::Shader::Generator::FSUniformData)> fs_uniforms{};
        bool pica_uniforms_valid{};
        std::array<u8, sizeof(Pica::Shader::Generator::VSPicaUniformData)> pica_uniforms{};
    };
    EncoderCache encoder_cache;

    std::array<TextureBinding, 10> texture_bindings{};
    u64 bound_generation{~0ULL};

    /// The depth buffers drawn with since the last display transfer (the game copying a finished
    /// picture out), with the color buffer each was drawn with and how many draws wrote depth.
    struct DepthCandidate {
        id<MTLTexture> color = nil;
        id<MTLTexture> depth = nil;
        u32 draws = 0;
        u32 greater = 0; ///< Draws whose depth test keeps larger values
        u32 less = 0;    ///< Draws whose depth test keeps smaller values
        PAddr address = 0; ///< The game's address of the color buffer (its draws' register)
        /// The jitter most of its jittered draws were drawn with (a majority vote: votes for
        /// it less those for others), none while jitter_votes is 0: the picture's own, which
        /// the jitter of the moment of the copy is not when its draws took the jitter of a depth
        /// buffer drawn before (Majora's Mask 3D draws two pictures a frame into one).
        std::array<f32, 2> jitter{};
        u32 jitter_votes = 0;
    };
    std::array<DepthCandidate, 8> depth_candidates{};
    /// A copy of the depth of a picture the game copied out with a display transfer, kept for
    /// MetalFX frame interpolation (ScreenInfo::depth) until the picture is shown: by then the
    /// game has often cleared its depth buffer for the next frame.
    struct DepthSnapshot {
        PAddr output = 0; ///< Where the display transfer wrote the picture
        u32 out_bytes = 0; ///< How much it wrote from there (0: unknown, see TransferOutputBytes)
        PAddr input = 0;  ///< Where it read it from
        id<MTLTexture> texture = nil;
        u32 out_width = 0; ///< The size of the picture the transfer wrote (before upscaling)
        u32 out_height = 0;
        /// The part of the depth buffer (of its width and height) the transfer copied: a game
        /// drawing 480 pixels wide in a buffer 512 wide copies 480/512 of it.
        f32 part_x = 1.0f;
        f32 part_y = 1.0f;
        bool flip = false;
        bool reversed = false;
        u32 draws = 0;
        id<MTLTexture> motion = nil; ///< Copy of the motion vectors, when the game's are on
        bool has_motion = false;
        bool hud_background = false;
        id<MTLTexture> scene_color = nil; ///< The color buffer the picture was drawn in
        std::array<f32, 2> jitter{}; ///< The temporal jitter it was drawn with
        u64 picture = 0;             ///< Which picture it is (a new number at each fresh copy)
        u64 made = 0;    ///< swap_frames when the picture was drawn (its fresh copy)
        u64 written = 0; ///< swap_frames when this slot was last written
    };
    std::array<DepthSnapshot, 8> depth_snapshots{};
    u64 swap_frames = 0; ///< Frames swapped (TickFrame), the age of the snapshots
    int motion_reason_logged = -1; ///< SnapshotDepth: why the top picture has (no) motion
    u64 top_copies_frame = 0; ///< swap_frames of top_copies
    u32 top_copies = 0;       ///< Copies of the top screen's picture in that frame (for the log)

    void NoteDepthDraw(id<MTLTexture> color, id<MTLTexture> depth, PAddr address, bool greater,
                       bool less);
    /// The jitter the draw just noted (NoteDepthDraw) was drawn with, if any.
    void NoteDepthJitter(id<MTLTexture> color, id<MTLTexture> depth, std::array<f32, 2> jitter);

public:
    /// Ends the frame's overlay fingerprint (called when the screens are prepared). True when
    /// the 2D drawing over the 3D picture differs from the frame before: a text box, a menu or a
    /// HUD changed, which frame generation must not morph between.
    bool EndOverlayFrame();
    // HUD marks share the game's motion attachment. Collect it for slow MetalFX games
    // even when optical flow supplies the vectors passed to the interpolator.
    void SetFrameGenerationMask(bool enabled, bool capture_background) {
        frame_generation_mask = enabled;
        capture_hud_background = enabled && capture_background;
    }
    bool CollectMotion() const;
    /// The picture a screen shows from `framebuffer`: a number of its own (each display transfer
    /// makes a new one; 0 when no transfer known wrote it) and how many of its draws were left out
    /// (their shader was still being built).
    struct ShownPicture {
        u64 number = 0;
        u32 missing = 0;
    };
    ShownPicture FindShownPicture(PAddr framebuffer) const;
    /// The picture is shown as it is.
    void ForgetMissingDraws(u64 number);
    /// Nothing of the 3D picture of the frame EndOverlayFrame ended moved since the frame before:
    /// each of its draws with the game's motion vectors had the same vertex data and uniforms (or
    /// positions) as its draw of the frame before. A frame made between the two would be the same
    /// picture.
    bool FrameStill() const {
        return frame_still;
    }
    /// The temporal jitter of the frame drawn next (temporal_jitter).
    std::array<f32, 2> TemporalJitter() const {
        return temporal_jitter;
    }
    /// The temporal jitter the frame EndOverlayFrame ended was drawn with.
    std::array<f32, 2> FrameJitter() const {
        return frame_jitter;
    }
    /// The viewport (width, height, in pixels of the render target) of the last draw that got
    /// the jitter: what the jitter's pixels are pixels of (for the temporal anti-aliasing log).
    std::array<f32, 2> JitterViewport() const {
        return jitter_viewport;
    }
    /// Frames ended with the game's motion vectors on (a new one at each EndOverlayFrame that
    /// ended a frame with draws).
    u64 MotionFrame() const {
        return motion_frame;
    }
    /// Frames that drew the top screen's 3D (the jitter targets, or any 3D while they are not
    /// known): a new picture for temporal anti-aliasing.
    u64 PictureFrame() const {
        return picture_frame;
    }
    /// The framebuffers the screens show (the display configuration: both of each double
    /// buffer). The top screen's picture is the one copied into one of the top screen's left
    /// eye framebuffers (with new draws since the last copy), the one shown, and the color buffer
    /// its draws went to is the top screen's (top_sources). The right eye's copy is no picture of
    /// its own: Majora's Mask 3D draws both eyes into one color buffer and copies each out, and
    /// with the right eye's copy ending a picture its frames of motion matched the left eye to the
    /// right eye of the frame before, and the jitter stepped twice a frame (speckles standing
    /// still). By the game's addresses, not by the textures drawn into: the rasterizer cache moves
    /// textures between surfaces, and Majora's Mask 3D, whose bottom screen is copied out of an
    /// address inside the top screen's buffer, after some loads of Clock Town drew its bottom
    /// screen into a texture that had been the top screen's, and its copy was taken for the end
    /// of the top screen's picture (every edge doubled, from one visit to the next).
    /// The last few of each are kept (a game may move its framebuffers around and copy into one
    /// before the display shows it); one another screen (or eye) shows now is dropped, and a right
    /// eye framebuffer that is also a left one (3D off) counts as the left one.
    void SetScreenAddresses(const std::array<PAddr, 2>& top_left,
                            const std::array<PAddr, 2>& top_right,
                            const std::array<PAddr, 2>& bottom) {
        const auto remember = [](auto& history, PAddr address) {
            if (address == 0) {
                return;
            }
            for (const PAddr known : history) {
                if (known == address) {
                    return;
                }
            }
            for (std::size_t i = history.size() - 1; i > 0; --i) {
                history[i] = history[i - 1];
            }
            history[0] = address;
        };
        const auto forget = [](auto& history, PAddr address) {
            for (PAddr& known : history) {
                if (address != 0 && known == address) {
                    known = 0;
                }
            }
        };
        const auto is_left = [&top_left](PAddr address) {
            return address != 0 && (address == top_left[0] || address == top_left[1]);
        };
        for (const PAddr address : top_left) {
            forget(top_right_addresses, address);
            forget(bottom_screen_addresses, address);
        }
        for (const PAddr address : top_right) {
            if (!is_left(address)) {
                forget(top_screen_addresses, address);
                forget(bottom_screen_addresses, address);
            }
        }
        for (const PAddr address : bottom) {
            forget(top_screen_addresses, address);
            forget(top_right_addresses, address);
        }
        for (const PAddr address : top_left) {
            remember(top_screen_addresses, address);
        }
        for (const PAddr address : top_right) {
            if (!is_left(address)) {
                remember(top_right_addresses, address);
            }
        }
        for (const PAddr address : bottom) {
            remember(bottom_screen_addresses, address);
        }
    }
    /// Without the game's motion vectors the top screen's pictures are not followed.
    void ClearJitterTargets() {
        top_sources = {};
        bottom_sources = {};
    }
    /// No jitter from the next picture on (a zero offset) while temporal anti-aliasing cannot
    /// take it out again: pictures without the game's depth or motion (a title screen) showed
    /// it as it was, the picture trembling.
    void PauseJitter(bool paused) {
        jitter_paused = paused;
    }
    /// A picture of the top screen is done: its jitter is FrameJitter, the next one gets the next
    /// of the sequence.
    void EndPicture();
    /// A frame of the game's motion vectors ends: its positions become those of the frame before.
    void EndMotionFrame();
    u32 refreshes_without_motion_end = 0;
    u64 pictures_copied = 0; ///< Fresh copies at display transfers (DepthSnapshot::picture)

private:
    /// Fingerprint of this frame's 2D drawing over the 3D picture: draws without depth test or
    /// depth writes into a color buffer the 3D scene was drawn into this frame.
    /// Fingerprints a draw into its color buffer's fingerprint of the frame, and, when it is 2D
    /// drawing over the 3D picture, into the overlay's, with what was drawn into the texture it
    /// shows.
    void NoteDrawFingerprint(id<MTLTexture> color, u64 data_hash, bool hardware, bool overlay);
    std::unordered_map<void*, u64> target_fingerprints;
    u64 overlay_hash = 0;
    u64 overlay_hash_before = 0;
    /// Each 2D draw over the picture, by what it shows and how many such draws came before it in
    /// the frame. A HUD that is animated (Majora's Mask's beating hearts and pulsing buttons)
    /// changes every frame and would stop frame generation for good: a draw that changed in every
    /// frame for a while is left out of the overlay check until it holds still again.
    struct OverlayDraw {
        u64 hash = 0;
        u64 last_frame = 0;
        u32 history = 0;       ///< Whether it changed, one bit per frame it was drawn in (newest lowest)
        u32 appearances = 0;   ///< Frames it was drawn in (up to 1000)
        u32 stable_streak = 0; ///< Frames in a row it stayed the same
        bool seen = false;
        bool animated = false;
    };
    std::unordered_map<u64, OverlayDraw> overlay_draws;
    std::unordered_map<u64, u32> overlay_draw_counts;
    u64 overlay_frame = 0;
    u32 overlay_animated_logged = 0;
    /// Draws since the last EndOverlayFrame: the screens are shown at every refresh of the 3DS
    /// (60 times a second), a game at 30 FPS draws a new frame at every other one.
    u32 draws_this_frame = 0;
    bool frame_generation_mask = false;
    bool capture_hud_background = false;

    // The game's motion vectors (QualityOptions::game_motion), software vertex path.
    /// The motion texture of a color buffer (RG16Float, its size), cleared once a frame.
    id<MTLTexture> MotionTextureFor(id<MTLTexture> color, bool& clear);
    struct MotionTexture {
        id<MTLTexture> texture = nil;
        u64 cleared_frame = ~0ULL;
        /// The last frame with a hardware vertex shader draw of the 3D scene into this color
        /// buffer (those draws have no motion of their own, only zero), if any.
        bool hardware_seen = false;
        u64 hardware_frame = 0;
        /// Whether this frame's draws into it get no motion, decided at its first draw of the
        /// frame (so a pass does not change its mind halfway).
        u64 decided_frame = ~0ULL;
        bool no_motion = false;
        /// The last frame the 3D scene (a draw writing depth) was drawn into it: 2D drawn after
        /// that is over the picture (text, menus, HUDs) and gets the 2D mark, 2D drawn before it
        /// is a background (a sky).
        u64 scene_frame = ~0ULL;
        u64 background_frame = ~0ULL; ///< Draws with pre-HUD capture on this target.
        /// The last frame 2D was drawn into it without depth while it was not a 3D scene's color
        /// buffer, but the size of one (Majora's Mask draws its HUD into another buffer than the
        /// 3D scene's, the one the screen shows). Its motion then holds the 2D mark of that 2D
        /// alone, merged into the scene's motion at the display transfer from it (address).
        u64 hud_frame = ~0ULL;
        PAddr address = 0;
    };
    std::unordered_map<void*, MotionTexture> motion_textures;
    u64 motion_frame = 0;
    /// The clip positions of each software vertex draw of this frame and of the frame before, by
    /// a key of where its vertices come from (and how many such draws came before in the frame).
    std::unordered_map<u64, std::vector<Common::Vec4f>> motion_now;
    std::unordered_map<u64, std::vector<Common::Vec4f>> motion_before;
    std::unordered_map<u64, u32> motion_draw_counts;
    /// The same of the frame before, and how many draws since the last log came after a change
    /// in such a count (a diagnostic).
    std::unordered_map<u64, u32> motion_draw_counts_before;
    u32 motion_count_changes = 0;
    /// Hardware draws of meshes by a key without the address of their vertices, and how many
    /// found their positions so (vertices written anew each frame elsewhere).
    std::unordered_map<u64, u32> motion_moved_counts;
    u32 hw_motion_moved = 0;
    /// Layers over the picture whose vertex data changed since the frame before (effects the
    /// game writes anew each frame, often sorted by distance): their own motion is not trusted.
    u32 hw_motion_rewritten = 0;
    u32 hw_motion_textured = 0; ///< Of those, the only ones with their texture (their own motion)
    /// Hardware vertex shader draws: where in hw_motion_buffer each draw of this frame and of the
    /// frame before keeps the clip positions of its vertices (by the same key).
    struct HardwareMotionRange {
        u32 offset; ///< In float4s
        u32 count;
        u64 data_hash;      ///< Of the draw's vertex data
        u32 uniforms;       ///< Its float uniforms in hw_uniforms_now / _before (~0u: none)
        bool taken = false; ///< A draw of this frame has its positions already
    };
    /// The float uniforms of each hardware draw of this frame and of the frame before, and where
    /// those of the frame before should be now, to tell which of them a draw of a mesh drawn
    /// several times is (MotionTwins).
    std::vector<DrawUniforms> hw_uniforms_now;
    std::vector<DrawUniforms> hw_uniforms_before;
    std::vector<DrawUniforms> hw_uniforms_expected;
    /// For each of hw_uniforms_now: what MotionTwins::Expect wants to know, and its key without the
    /// count (HardwareMotionBaseKey).
    std::vector<MotionTwins::Draw> hw_motion_draws;
    std::vector<u64> hw_motion_bases;
    std::vector<MotionTwins::Before> twin_candidates; ///< Of the draw being made, kept for its room
    std::vector<std::unordered_map<u64, HardwareMotionRange>::iterator> twin_ranges;
    u32 hw_motion_twins = 0;     ///< Draws that are one of several of their kind
    u32 hw_motion_reordered = 0; ///< Of those, at another place in the order than before
    u32 hw_motion_unsure = 0;    ///< and that could not be told
    /// How far (UniformDistance) the draws moved from the frame before, each measured against the
    /// draw in its own place: the camera's own motion this frame (three quarters of the way up),
    /// and of the frame before, which MotionTwins measures against. -1 when there were none.
    std::vector<f32> motion_unique_distances;
    f32 motion_camera_distance = -1.0f;
    u32 frame_still_draws = 0; ///< Draws of this frame that did not move (FrameStill)
    u32 frame_moved_draws = 0; ///< and that did, or have no draw of the frame before
    bool frame_still = false;
    std::unordered_map<u64, HardwareMotionRange> hw_motion_now;
    std::unordered_map<u64, HardwareMotionRange> hw_motion_before;
    /// Three slots of hw_motion_capacity float4s: a frame writes one, reads the one of the frame
    /// before, and the GPU may still read the third.
    id<MTLBuffer> hw_motion_buffer = nil;
    u32 hw_motion_capacity = 0;
    u32 hw_motion_used = 0;     ///< Of this frame's slot
    bool hw_motion_full = false; ///< This frame had more vertices than a slot holds
    u32 hw_motion_matched = 0;
    u32 hw_motion_unmatched = 0;
    u32 motion_matched = 0;   ///< Software draws of the last frames that found their positions
    u32 motion_unmatched = 0; ///< and that did not
    std::array<id<MTLTexture>, 4> scene_targets{};
    std::array<id<MTLTexture>, 4> scene_targets_before{}; ///< Those of the frame before
    /// The temporal jitter of this frame's 3D picture in pixels of its render target (x right, y
    /// down, -0.5 to 0.5; QualityOptions::temporal_jitter), and its place in the sequence.
    std::array<f32, 2> temporal_jitter{};
    std::array<f32, 2> frame_jitter{}; ///< That of the last frame that drew the top screen's 3D
    bool jitter_paused = false;        ///< PauseJitter
    /// 1 + the picture in which a draw into the top screen's buffer last pasted a rendered
    /// picture (0: never): other color buffers get the jitter only shortly after.
    u64 jitter_paste_picture = 0;
    bool jitter_others_logged = true;
    std::array<f32, 2> jitter_viewport{}; ///< JitterViewport
    std::array<PAddr, 6> top_screen_addresses{};    ///< Left eye, SetScreenAddresses (0: none)
    std::array<PAddr, 6> top_right_addresses{};     ///< SetScreenAddresses (0: none)
    std::array<PAddr, 4> bottom_screen_addresses{}; ///< SetScreenAddresses (0: none)
    /// The last display transfers and the draws left out of what they copied (FindShownPicture).
    struct CopiedPicture {
        PAddr output = 0;
        u32 bytes = 0;
        u64 number = 0;
        u32 missing = 0;
    };
    std::array<CopiedPicture, 12> copied_pictures{};
    u64 copied_count = 0;
    std::array<u32, 2> missing_draws{}; ///< Since the last copy to the top and the bottom screen
    /// A color buffer (its address) the pictures of a screen were drawn in, and the swap_frames
    /// it was last seen: the top screen's (with temporal anti-aliasing the draws into one get the
    /// jitter) and the bottom screen's (no jitter; temporal anti-aliasing covers the top only).
    struct ScreenSource {
        PAddr address = 0;
        u64 seen = 0;
    };
    std::array<ScreenSource, 4> top_sources{};
    std::array<ScreenSource, 2> bottom_sources{};
    /// Seen within this many frames (SourceKnown): one left behind for longer (the game showing
    /// only 2D) is no longer the screen's.
    static constexpr u64 SOURCE_FRAMES = 60;
    bool SourceKnown(const ScreenSource& source) const {
        return source.address != 0 && swap_frames - source.seen <= SOURCE_FRAMES;
    }
    template <std::size_t N>
    bool IsSource(const std::array<ScreenSource, N>& sources, PAddr address) const {
        for (const auto& source : sources) {
            if (SourceKnown(source) && source.address == address) {
                return true;
            }
        }
        return false;
    }
    /// The top screen's color buffer is known: its pictures end at their copies, and only draws
    /// into it get the jitter.
    bool TopSourceKnown() const {
        for (const auto& source : top_sources) {
            if (SourceKnown(source)) {
                return true;
            }
        }
        return false;
    }
    /// Seen now; whether it is a new one (for the log).
    template <std::size_t N>
    bool NoteSource(std::array<ScreenSource, N>& sources, PAddr address) {
        if (address == 0) {
            return false;
        }
        ScreenSource* slot = &sources[0];
        for (auto& source : sources) {
            if (source.address == address) {
                slot = &source;
                break;
            }
            if (source.seen < slot->seen) {
                slot = &source; // The one seen longest ago makes room
            }
        }
        const bool fresh = slot->address != address;
        *slot = {.address = address, .seen = swap_frames};
        return fresh;
    }
    bool drew_jitter_target = false;                 ///< This frame drew into one of them
    u64 picture_frame = 0;                           ///< PictureFrame
    u32 jitter_index = 0;
    /// One temporal jitter per depth buffer from clear to clear (Draw): what is drawn testing
    /// its depth takes the jitter of the draws that wrote it, whatever its own would be.
    struct DepthJitter {
        void* depth = nullptr;
        u64 cleared = 0; ///< Scheduler::DepthClears when it was first written
        u64 picture = 0; ///< picture_frame then
        u64 touched = 0; ///< picture_frame of the last draw that tested or wrote it
        /// picture_frame when a clear of it was last seen (DepthClears moved on). A game that
        /// clears it for every picture always has a recent one.
        u64 clear_picture = 0;
        bool jittered = false;
        bool wanted = false; ///< The color draws over it would have had the jitter
        std::array<f32, 2> value{};
    };
    std::array<DepthJitter, 8> depth_jitters{};
    /// Draws that took the jitter of their depth buffer instead of their own, for the log
    /// (EndOverlayFrame): drawing only depth, pasting a jittered picture, after the picture's
    /// jitter moved on (copied out midway), any other reason.
    std::array<u32, 4> depth_jitter_fixes{};
    /// Depth buffers the game does not clear (DepthJitter::clear_picture), by the first draw into
    /// them in a picture, for the log: started over by it, and kept the jitter they had.
    std::array<u32, 2> depth_jitter_uncleared{};
    /// The jitter of this draw (temporal_jitter, or that of its depth buffer).
    std::array<f32, 2> draw_jitter{};
    /// The draw samples one of scene_targets, or another rendered picture the size of its color
    /// buffer (SyncTextureUnits): a picture made from the 3D scene, not 2D over it.
    bool samples_scene = false;
    /// The draw samples a picture drawn with the temporal jitter this frame or the one before
    /// (jittered_now / _before), or any rendered picture.
    bool samples_jittered = false;
    bool samples_rendered = false;
    std::array<id<MTLTexture>, 16> jittered_now{};
    std::array<id<MTLTexture>, 16> jittered_before{};
    /// What went into the top screen's picture with temporal anti-aliasing, for the log: [0] its
    /// buffer, [1] the others (and the sizes of those that got the jitter).
    struct JitterStats {
        u32 draws = 0;
        u32 jittered = 0;
        u32 depth = 0;
        u32 pastes = 0;
        u32 pastes_of_jittered = 0;
        u32 bottom_viewport = 0; ///< Left without the jitter: a viewport of the bottom screen
    };
    std::array<JitterStats, 2> jitter_stats{};
    std::array<std::array<u32, 2>, 4> jitter_other_sizes{};
    u32 jitter_stats_frames = 0;
    /// Draws over the picture since the last log: without and with the depth test, made from the
    /// 3D picture, and without depth into a color buffer that has no motion this frame.
    std::array<u32, 5> layer_counts{};
    /// A hardware vertex shader draw's key for its motion positions (hw_motion_now), without the
    /// number of draws of its kind before it in the frame.
    u64 HardwareMotionBaseKey(u32 count) const;
    /// Layers over the picture drawn with a hardware vertex shader: where their vertices end up
    /// is only known on the GPU. The clip positions they keep for the game's motion
    /// (hw_motion_buffer) are measured there once the frame is drawn, and the layers found over
    /// nearly the whole picture (a fog, a tint) are known by their key from a frame or two later
    /// on, as on the software vertex path.
    void DispatchLayerProbes();
    struct LayerProbeResults {
        std::mutex mutex;
        std::vector<u64> covering; ///< Of the last frame measured
        bool ready = false;
    };
    std::shared_ptr<LayerProbeResults> layer_probe_results =
        std::make_shared<LayerProbeResults>();
    std::vector<std::array<u32, 2>> layer_probes; ///< This frame's: offset and vertex count
    std::vector<u64> layer_probe_keys;
    std::unordered_set<u64> hw_covering; ///< Keys of the layers over nearly the whole picture
    id<MTLComputePipelineState> layer_probe_pipeline = nil;
    bool layer_probe_failed = false;
    id<MTLCommandQueue> layer_probe_queue = nil; ///< Waits for the frame on its own
    id<MTLEvent> layer_probe_event = nil;
    u64 layer_probe_value = 0;

    /// QualityOptions::cost_probe: whether the current phase leaves out this draw.
    bool CostProbeSkips(u64 fragment_hash, bool alpha_test, bool blended, bool lit);
    struct CostProbe {
        int phase = -1; ///< Even: everything drawn; odd: `group` left out
        int group = 0;
        int next_group = 0;
        std::chrono::steady_clock::time_point start{};
        std::unordered_map<u64, u32> draws; ///< Per fragment shader, while everything is drawn
        std::vector<std::pair<u64, u32>> top;
    } cost_probe;
    void SnapshotDepth(const Pica::DisplayTransferConfig& config);
    /// Whether depth or motion vectors are saved at the display transfers.
    bool SnapshotsWanted() const;
    /// A draw into a picture the size of a screen was left out.
    void NoteMissingDraw();
    /// A display transfer copies a picture out (FindShownPicture).
    void NoteCopiedPicture(const Pica::DisplayTransferConfig& config);
    /// Whether the draw's viewport has the bottom screen's proportions (240x320).
    bool BottomScreenViewport() const;
    /// Draws a depth buffer into an R32Float texture of any size (the whole of it).
    bool EncodeDepthCopy(id<MTLTexture> depth, id<MTLTexture> target);
    id<MTLRenderPipelineState> depth_copy_pipeline = nil;
    bool depth_copy_failed = false;
    /// The motion of the 3D scene with the 2D mark of another color buffer of the same size
    /// (MotionTexture::hud_frame) over it, into target.
    bool EncodeMotionMerge(id<MTLTexture> scene, id<MTLTexture> marks, id<MTLTexture> target);
    /// For RG16Float and RGBA16Float motion (PipelineKey::motion_wide).
    std::array<id<MTLRenderPipelineState>, 2> motion_merge_pipelines{};
    bool motion_merge_failed = false;
    u32 motion_merges = 0; ///< Since the last log
    void FindScreenDepth(ScreenInfo& screen_info, PAddr framebuffer_addr, bool covers_surface);
};

} // namespace Metal
