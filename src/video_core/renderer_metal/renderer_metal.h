// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include <chrono>
#include <functional>

#include <memory>
#include <string>
#include <vector>
#include "common/common_types.h"

// Public entry point of the native Metal renderer. This header is plain C++ so it can be included
// from the rest of the code base; the implementation is Objective-C++.

namespace Core {
class System;
}

namespace Frontend {
class EmuWindow;
}

namespace Pica {
class PicaCore;
}

namespace VideoCore {
class RendererBase;
}

namespace Metal {

/// How the 3DS screens are scaled up to the display.
enum class UpscalerMode : int {
    /// Plain texture filtering.
    Off = 0,
    /// MetalFX spatial upscaling: each screen is rendered at the game's internal resolution and
    /// scaled to its size on the display by the GPU's upscaler. Applies from the next frame.
    Spatial = 1,
    /// MetalFX temporal upscaling of the top screen's 3D (with the game's motion and depth, and
    /// the picture jittered from frame to frame: temporal anti-aliasing at the size the screen is
    /// shown at); the other screens, and the top one without the game's motion, as Spatial.
    Temporal = 2,
};

void SetUpscalerMode(UpscalerMode mode);

/// How far MetalFX scales a screen up, as a factor of the size it is drawn at (1.5, 2, 2.5 ...).
/// The result is stretched to the screen's size on the display. 0 scales to the size on the
/// display directly. Applies from the next frame.
void SetUpscaleFactor(float factor);

/// Built-in post-processing (0 none, 1 sharpen, 2 LCD grid, 3 scanlines) and the anaglyph variant
/// (0 Dubois, 1 gray, 2 half color, 3 color). Both apply at once.
void SetPostProcessing(int effect, int anaglyph_mode);

/// Sharp pixels (a screen's pixels stay crisp when it is enlarged) and a sharpening amount from 0
/// (off) to 100 percent. Both apply to the screens as they are drawn, after MetalFX, from the
/// next frame.
void SetSharpness(bool sharp_pixels, int sharpness);

/// How the screens look: the sharpening method (0 unsharp mask, 1 contrast adaptive), the filter
/// used when a screen is enlarged (0 bilinear, 1 bicubic, 2 Lanczos), how dark the gaps of the LCD
/// grid are (0 default, 1-100), and a color adjustment (-100 to 100 each, 0 for none).
void SetScreenStyle(int sharpen_method, int scale_filter, int grid_strength, int saturation,
                    int contrast, int brightness);

/// A Metal file with a post_effect function that replaces the built-in effect, applied to games
/// started afterwards. See the post-processing section of the iOS settings. Empty for none.
void SetCustomPostShader(const std::string& path);

/// Holds each frame on screen for the time of an emulated frame so frames are evenly spaced.
void SetFramePacing(bool enabled);

/// Delay (milliseconds) the frame pacing adds so slow frames still meet their slot, 0 for none.
void SetPacingBuffer(int milliseconds);

/// The refresh rate of the display (60 or 120), for locking the pacing to its refreshes.
void SetPacingDisplayHz(int hz);

/// Called by the display link at every refresh: the time it was called and the time that
/// refresh reaches the screen (both CACurrentMediaTime). Keeps the display's refresh grid.
void NoteDisplayCallback(double now, double presentation);

/// For the frame limiter (Core::FrameLimiter::SetDeadlineSnap): the wake-up deadline moved to
/// just after the nearest refresh of the display, so each frame is made right after a refresh
/// and is ready well before the next one. Unchanged when the display link is not running.
std::chrono::steady_clock::time_point SnapDeadlineToDisplay(
    std::chrono::steady_clock::time_point deadline);

/// How textures are kept in GPU memory, see Surface::CreateTexture.
enum class TextureCompression : int {
    Off = 0,
    Lossless = 1, ///< The GPU's lossless compression, identical results
    Lossy = 2,    ///< Lossy compression (A15 and later), lossless on older GPUs
};

/// Hooks of the frame generator, which the app provides (see AZFrameGenerating). Textures and
/// command buffers are passed as the Objective-C objects behind the pointers.
struct FrameGeneratorHooks {
    /// Gets ready for frames of this size (the device is an id<MTLDevice>), with this many slots.
    /// Returns the generation of the slots, a number that is not used again, or 0 when it is not
    /// possible. Frames still being made keep the slots (and the session) they were started with.
    std::function<u64(void* device, u32 width, u32 height, u32 slots)> prepare;
    /// A plane of a slot (id<MTLTexture>): 0 luma (R8), 1 chroma (RG8, half size). The frames are
    /// 4:2:0 YCbCr, the only format the interpolation takes. nullptr when there is none.
    std::function<void*(u32 slot, u32 plane)> texture;
    /// After frames were given up on: the slots become a new generation, with new textures when a
    /// frame is still being made in the old ones. Returns it, or 0 when that failed.
    std::function<u64()> renew;
    /// Lets go of the slots of this generation and of the session, if they are still in use.
    std::function<void(u64 generation)> finish;
    /// Starts making the frame between `previous` and `current` into `destination` (the planes
    /// must be written already). `previous_time` and `time` are when those two are on screen, in
    /// nanoseconds from any start: `time` is `previous_time` of the next frame (two can be on
    /// their way at once, and may start in either order). `generation` is that of the slots when
    /// the frame was drawn into them. `done` is called on another thread when it is finished, with
    /// whether it worked. Returns false when it could not start, or the slots are of another
    /// generation by now (`done` is not called then).
    std::function<bool(u32 previous, u32 current, u32 destination, s64 previous_time, s64 time,
                       u64 generation, std::function<void(bool made)> done)>
        interpolate;
};
void SetFrameGeneratorHooks(FrameGeneratorHooks hooks);

/// Fragment shader math and texture sampling options. They apply to games started afterwards.
struct QualityOptions {
    /// Compile fragment shaders with fast math (assumes no NaN/Inf, allows reassociation). Faster,
    /// but can change the result of a shader that relies on exact floating point behaviour.
    bool fast_math = false;
    /// Fragment lighting in half precision with fast normalization. Faster on Apple GPUs, the
    /// lighting can come out very slightly different (lookup table positions are less exact).
    bool fast_lighting = false;
    /// Lighting lookup tables read through a filtered texture, see MetalFSConfig::lut_texture.
    bool lut_textures = false;
    /// Map the depth in the vertex shader so fragment shaders do not write it, which keeps the
    /// hidden surface removal of Apple GPUs working (not for W-buffering).
    bool vertex_depth = false;
    /// Lit draws that throw pixels away (alpha test, or blending where an alpha of 0 changes
    /// nothing) compute the alpha before the lighting and throw those pixels away unlit
    /// (MetalFSConfig::early_discard).
    bool early_discard = true;
    /// W-buffered draws keep the GPU's early depth test: the vertices go to their exact W-buffer
    /// depth and the fragment shader writes the exact depth with a conservative output, see
    /// MSL::MetalFSConfig::conservative_w_depth. Experimental: an unusual projection could hide
    /// pixels that should show.
    bool conservative_w_depth = false;
    /// Draw-time optimizations: depth/stencil-only draws without a fragment function, the
    /// scissor test inside the box as the GPU scissor rectangle, and blending that keeps the
    /// source color drawn unblended. Off draws as before they existed.
    bool draw_optimizations = true;
    /// A clear of a texture that the game's next pass does not draw into waits for a pass that
    /// does (it becomes that pass's load action) instead of being a pass of its own and ending
    /// the active one; it is done first when anything reads the texture (Scheduler::EndEncoding).
    bool defer_clears = false;
    /// Waits each frame until the GPU finished the one before the previous one, so the emulation is
    /// never more than two frames ahead of the GPU. Off lets it run further ahead (Azahar's default
    /// on other renderers since its frames-ahead limit became optional).
    bool wait_for_gpu = true;
    /// GPU timestamps for every render pass, for the GPU time per pass in the log. A diagnostic:
    /// it can keep passes from overlapping on the GPU.
    bool gpu_pass_timing = false;
    /// Diagnostic: show each picture of the top screen redrawn half way to it from the one before
    /// (the in-between picture made from the game's own draws) in place of the picture.
    bool redraw_preview = false;
    /// Test: show that redrawn picture between the real ones, for twice the frames. Not with frame
    /// generation.
    bool redraw_frames = false;
    /// Keeps the MSL source of the programs and writes the most used ones to
    /// shader_dump/<title id>/ every 10 seconds or so, to study the generated code.
    bool dump_shaders = false;
    /// Diagnostic: every 3 seconds the rasterizer leaves out another group of draws (alpha-tested,
    /// blended, lit, then each of the most used fragment shaders) and logs which, so the GPU time
    /// in the log shows what each costs. Things disappear from the screen while it runs.
    bool cost_probe = false;
    /// Texture combiners in half precision.
    bool fast_color = false;
    /// Fast versions of the math functions in fragment shaders, without fast math's assumptions
    /// about NaN and infinity (iOS 18).
    bool fast_functions = false;
    /// The vertex color goes from the vertex to the fragment stage in half precision.
    bool half_interpolants = false;
    /// The stream buffers the CPU writes and the GPU reads are not tracked by Metal (they track
    /// their own reuse), which saves CPU time at every draw.
    bool untracked_buffers = false;
    /// Hardware vertex shader draws without lit surfaces are drawn natively (with an index buffer
    /// where the game has one), so a vertex shared by several triangles is shaded once instead of
    /// once for every triangle that uses it.
    bool vertex_reuse = false;
    /// Fast versions of the math functions in hardware vertex shaders (iOS 18), without fast
    /// math's assumptions about NaN and infinity (the accurate multiplication still works).
    bool vertex_fast_functions = false;
    /// Hardware vertex shaders compiled with fast math. It assumes there is no NaN or infinity,
    /// which the accurate multiplication relies on, so that is switched off with it.
    bool vertex_fast_math = false;
    /// Textures of dropped surfaces are kept and reused by the next surfaces of the same kind.
    bool texture_pool = false;
    TextureCompression texture_compression = TextureCompression::Off;
    /// Small depth areas the CPU reads every frame get the previous frame's values instead of
    /// waiting for the GPU (Mario Kart 7's sun glare check).
    bool async_depth_readback = false;
    /// Surfaces the game copies to memory with the GSP (a display transfer or texture copy of a
    /// render target) get the previous frame's contents instead of waiting for the GPU, so the
    /// emulation thread does not stop for the GPU every frame (Mario Kart 7 copies a 256x264
    /// target each frame). A game that uses the copy at once can show it a frame late.
    bool async_transfer_readback = false;
    /// Maximum anisotropic filtering level for linearly filtered textures, 1 disables it.
    int max_anisotropy = 4;
    /// A frame in which a draw was skipped (its shader was still being built) is not shown, the
    /// previous frame stays (at most three in a row), instead of a frame with parts missing.
    bool hold_frames_for_shaders = false;
    /// Frame generation: 0 off, 1 for games below 40 FPS only, 2 for every game.
    int frame_generation = 0;
    /// Size the frames are made at: 0 full, 1 half, 2 three eighths, 3 a quarter, 4 three quarters
    /// of the screen, 5 adaptive (starts at half, goes smaller while the made frames come too
    /// late and back up when there is room again).
    /// Smaller is faster (less work for the interpolation) and softer.
    int frame_generation_size = 1;
    /// Frame generation pauses (the game's own frames are shown) while the made frames come too
    /// late even at the smallest size it may use, and comes back when the scene gets lighter.
    bool frame_generation_pause = false;
    /// The display link keeps one more frame waiting before it shows them, so a frame that comes
    /// a little late still makes its refresh (steadier, one refresh more latency).
    bool frame_generation_buffer = false;
    /// Make frames for the top screen only; the bottom screen shows the game's own frames.
    bool frame_generation_top_only = false;
    /// Frames without frame generation go to the screen through the display link, and the
    /// emulation makes them in step with the display's refreshes (see SnapDeadlineToDisplay).
    bool display_sync = false;
    /// With display sync, each new frame of the game is shown for this many of the 3DS's
    /// refreshes (2: a steady 30 FPS), whatever its own timing was. 0 follows the game.
    int frame_cap = 0;
    /// With display sync and no frame cap: once the game is seen drawing at 30 FPS (a new frame
    /// every second refresh of the 3DS, counted in emulated time), each of its frames is shown for
    /// two refreshes, as with frame_cap 2, until it draws at 60 again. Without it a 30 FPS game
    /// that hands over its frames unevenly (one after 1 refresh, the next after 3) judders.
    bool steady_thirty = false;
    /// With display sync: the display link presents the frame on screen again at every refresh
    /// that has no new frame, so a ProMotion display stays at the refresh rate asked for (it may
    /// slow down while a 30 FPS game presents only every fourth refresh at 120 Hz). Costs a small
    /// copy of the screen per refresh.
    bool present_every_refresh = false;
    /// Frame generation with MetalFX's own frame interpolator instead of VideoToolbox's.
    bool frame_generation_metalfx = false;
    /// MetalFX interpolation gets motion vectors from an optical flow pass over the two real
    /// frames instead of a texture of zeros.
    bool frame_generation_flow = false;
    /// MetalFX interpolation gets the game's depth buffer for the top screen (saved when the game
    /// copies its picture out) instead of a texture of one value.
    bool frame_generation_depth = false;
    /// The game's motion vectors: the 3D scene's passes get a motion attachment that the software
    /// vertex path (Hardware Shaders off) writes from the positions of the frame before.
    bool game_motion = false;
    /// Diagnostic: the game's motion vectors drawn over the top screen as colors.
    bool motion_view = false;
    /// Display the raw interpolator output beside the finished 30-to-60 frame.
    bool compare_metalfx_frames = false;
    /// Temporal jitter: the 3D picture shifts by less than a pixel each frame (another place of
    /// a sequence of 8), as a temporal scaler needs it. The game's motion vectors leave it out.
    /// Alone it makes the picture tremble; a test until the temporal scaler uses it.
    bool temporal_jitter = false;
    /// Temporal anti-aliasing of the top screen with a MetalFX temporal scaler at 1:1, from the
    /// jittered picture, the game's depth and motion (needs game_motion and temporal_jitter).
    bool temporal_aa = false;
    /// Diagnostic: the share of the jitter (how far the picture moved, in its pixels) temporal
    /// anti-aliasing gives MetalFX, in percent (100 as it is, negative turned around, 0 none).
    int temporal_aa_jitter_percent = 100;
    /// Sharpening of temporal anti-aliasing's output (contrast adaptive, before the 2D is put
    /// back), in percent: 0 off. MetalFX's temporal scaler at 1:1 comes out soft.
    int temporal_aa_sharpness = 50;
    /// Frames of frame generation are shown by a display link at the display's refreshes.
    bool frame_generation_display_paced = false;
    /// Highest refresh rate of the display, frame generation for 60 FPS games needs 100 or more.
    int display_hz = 60;
    /// How long (microseconds) a draw waits for its shader to build before it is skipped.
    u32 shader_wait_us = 0;

    bool operator==(const QualityOptions&) const = default;
};
void SetQualityOptions(const QualityOptions& options);
const QualityOptions& GetQualityOptions();

/// Whether MetalFX frame interpolation asked for the game's depth in the last second: the
/// rasterizer saves it only then (QualityOptions::frame_generation_depth alone is the setting,
/// also while frame generation is off or made by VideoToolbox).
bool FrameGenerationDepthInUse();

/// Averages per presented frame since the previous call.
struct FrameStats {
    double gpu_ms = 0.0;   ///< GPU time
    double present_ms = 0.0; ///< Part of the GPU time spent presenting (MetalFX, screens)
    double lane_ms = 0.0;    ///< Part of the GPU time spent in Metal 4 command buffers
    double stall_ms = 0.0; ///< Time the emulation thread waited for the GPU (readbacks, pacing)
    double stalls = 0.0;   ///< Number of those waits
    double draws = 0.0;    ///< Draw calls
    double skipped = 0.0;  ///< Draws skipped while their pipeline was being built
    double render_passes = 0.0;   ///< Render passes (each loads and stores its attachments)
    double msaa_refreshes = 0.0;  ///< Multisampled copies refreshed (MSAA), each an extra pass
    double msaa_plain_passes = 0.0; ///< Game passes without MSAA into textures that have a copy
    double blit_passes = 0.0;     ///< Blit passes (copies, uploads), each splits a render pass
    double feedback_copies = 0.0; ///< Copies of a render target that is also sampled
    double drawable_ms = 0.0;     ///< Time waiting for the layer to hand out a drawable
    double present_interval_ms = 0.0; ///< Average time between frames reaching the display
    double present_jitter_ms = 0.0;   ///< Standard deviation of that time
    double fg_ms = 0.0;      ///< GPU time per made frame (frame generation)
    double fg_made = 0.0;    ///< Frames made in the interval
    double fg_made_vt = 0.0; ///< Of those, made by VideoToolbox (the others by MetalFX)
    double fg_skipped = 0.0; ///< Frames not made because the previous one was still being made
    double fg_in_line = 0.0; ///< Frames without one that waited for those being made before them
    double present_late = 0.0;        ///< Frames shown clearly later than the frame time, per second
    /// Where frames land within a display refresh (ms after their due time, mean) and how
    /// tightly (1 all in the same place, 0 spread over the whole refresh).
    double phase_ms = 0.0;
    double phase_lock = 0.0;
    double presented = 0.0;  ///< Frames that reached the screen in the interval
    double cpu_ms = 0.0;     ///< Emulation thread CPU time per frame (without waiting)
    double cpu_max_ms = 0.0; ///< The longest frame of those
    u32 frames = 0;
};
FrameStats TakeFrameStats();

/// Where the time of the frames VideoToolbox made since the last call went, and why some were left
/// out. Empty when there were none.
std::string TakeFrameGenerationSummary();

/// Turns the collecting of the statistics for the log (render passes, CPU time) on or off. Off,
/// the renderer does not do the work of keeping them. Defined in mtl_scheduler.mm.
void SetStatisticsEnabled(bool enabled);
bool StatisticsEnabled();

/// Seconds the GPU was busy with this app's command buffers since the last call (the time during
/// which at least one of them ran, see NoteGpuBusy in mtl_scheduler.h).
double TakeGpuBusy();

/// Where the GPU readbacks of the last interval came from, see mtl_scheduler.h.
std::vector<std::string> TakeReadbackSummary(std::size_t max_lines);

/// What the render passes of the last interval were, see mtl_scheduler.h.
std::vector<std::string> TakeRenderPassSummary(std::size_t max_lines);

/// How long the GPU spent on each kind of render pass over the last interval, per frame, from
/// the GPU's own timestamps (see Scheduler::AttachPassTiming). Empty when the GPU cannot time
/// passes.
std::vector<std::string> TakePassTimingSummary(std::size_t max_lines);

/// Whether MetalFX upscaling can be used on this device.
bool IsUpscalingSupported();

/**
 * Creates the Metal renderer. The render surface of the window (WindowSystemInfo::render_surface)
 * must be a CAMetalLayer, which the renderer configures and presents to.
 */
std::unique_ptr<VideoCore::RendererBase> CreateRenderer(Core::System& system, Pica::PicaCore& pica,
                                                        Frontend::EmuWindow& window,
                                                        Frontend::EmuWindow* secondary_window);

} // namespace Metal
