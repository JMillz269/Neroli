// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include <array>
#include <string>
#include "common/common_types.h"
#include "common/vector_math.h"
#include "video_core/shader/generator/pica_fs_config.h"
#include "video_core/shader/generator/shader_gen.h"

namespace Pica {
struct ShaderSetup;
}

/**
 * Metal Shading Language (MSL) shader generators used by the native Metal renderer.
 *
 * The Metal renderer follows the Vulkan conventions of the other backends (top-left framebuffer
 * origin, [0, 1] depth range, same memory layout of the rasterizer cache surfaces). The only
 * difference is that Metal's normalized device coordinates have +Y pointing up while Vulkan's
 * point down, so the vertex shader negates Y compared to the Vulkan backend.
 *
 * Resource binding model (shared between the generators and the Metal rasterizer):
 */
namespace Pica::Shader::Generator::MSL {

/// Vertex stage buffer indices.
enum VSBuffer : u32 {
    VS_BUFFER_UNIFORMS = 0,      ///< VSUniformData
    VS_BUFFER_PICA_UNIFORMS = 1, ///< VSPicaUniformData (hardware vertex shaders)
    VS_BUFFER_VERTEX_LAYOUT = 2, ///< VSVertexLayout (hardware vertex shaders)
    VS_BUFFER_VERTEX_DATA = 3,   ///< Raw PICA vertex and index data (hardware vertex shaders)
    VS_BUFFER_DEPTH = 4,         ///< VSDepthData
    /// float4: half the viewport's width and height and its center, in pixels of the render
    /// target (the motion vertex shader of the game's motion vectors).
    VS_BUFFER_MOTION_VIEWPORT = 5,
    /// The hardware vertex shaders with the game's motion vectors: VSHardwareMotion at
    /// VS_BUFFER_MOTION_VIEWPORT, and the buffer of clip positions they write and read.
    VS_BUFFER_MOTION_POSITIONS = 6,
    /// Vertex buffers are placed after the uniform buffers in the argument table.
    VS_BUFFER_VERTEX_BASE = 16,
    /// The clip positions the vertices of a software vertex draw had in the frame before
    /// (float4 each, attribute 8), for the game's motion vectors.
    VS_BUFFER_VERTEX_PREVIOUS = 17,
};

/// The motion flat 2D over the picture writes instead of its own (MetalFSConfig::motion_output
/// 3): far beyond any real motion, so frame generation tells it apart (more than
/// MOTION_OVERLAY_THRESHOLD, also after MSAA averages it with the other samples of a pixel), and
/// shows the real frame there.
constexpr float MOTION_OVERLAY_MARK = 60000.0f;
constexpr float MOTION_OVERLAY_THRESHOLD = 10000.0f;

/// Fragment stage buffer indices.
enum FSBuffer : u32 {
    FS_BUFFER_UNIFORMS = 0, ///< FSUniformData
    FS_BUFFER_LUT_LF = 1,   ///< float2 lighting + fog LUT
    FS_BUFFER_LUT_RG = 2,   ///< float2 proctex noise/color-map/alpha-map LUT
    FS_BUFFER_LUT_RGBA = 3, ///< float4 proctex color LUT
};

/// Fragment stage texture indices. Shadow cube maps use slots [0, 5] for texture unit 0.
enum FSTexture : u32 {
    FS_TEXTURE_0 = 0,
    FS_TEXTURE_1 = 6,
    FS_TEXTURE_2 = 7,
    FS_TEXTURE_NORMAL = 8,
    FS_TEXTURE_SHADOW_BUFFER = 9,
    FS_TEXTURE_LIGHTING_LUT = 10, ///< R16Float view of the lighting LUT rows (lut_texture)
};

/// Bytes of one row of the lighting LUT texture: 256 half values.
constexpr u32 LIGHTING_LUT_ROW_BYTES = 256 * 2;

/// Fragment stage sampler indices.
enum FSSampler : u32 {
    FS_SAMPLER_0 = 0,
    FS_SAMPLER_1 = 1,
    FS_SAMPLER_2 = 2,
    FS_SAMPLER_NORMAL = 3,
};

/// Name of the entry points of the generated programs.
constexpr const char* VS_ENTRY_POINT = "vs_main";
constexpr const char* FS_ENTRY_POINT = "fs_main";

/**
 * Additional state the Metal backend needs to generate a fragment shader that is not part of the
 * PICA configuration.
 */
struct MetalFSConfig {
    /// True if a color attachment is bound, so framebuffer fetch ([[color(0)]]) can be used to
    /// emulate logic ops and min/max blending with factors.
    bool has_color_attachment = true;
    /// True if a depth attachment is bound. Metal rejects a pipeline whose fragment shader declares
    /// a [[depth]] output when no depth attachment is present, so the output is only emitted when a
    /// depth buffer will be attached.
    bool has_depth_attachment = true;
    /// Fragment lighting with half precision directions and fast normalization, see
    /// QualityOptions::fast_lighting.
    bool fast_lighting = false;
    /// The vertex shader already maps the depth to the PICA depth range (VSDepthData::enabled),
    /// so the fragment shader does not write [[depth]]. Not for W-buffering.
    bool vertex_depth = false;
    /// The texture combiners and the fog compute in half precision, see
    /// QualityOptions::fast_color.
    bool fast_color = false;
    /// The lighting and fog lookup tables (FS_BUFFER_LUT_LF) hold half2 instead of float2
    /// entries. Set for every shader while fast lighting is on, the buffer is shared.
    bool half_luts = false;
    /// The vertex color goes from the vertex to the fragment stage as half4. The vertex shaders
    /// are generated with the same setting.
    bool half_interpolants = false;
    /// Lit shaders do the per-triangle sign correction of the normal quaternions themselves
    /// (QUATERNION_FIX_MSL), so the vertex shaders can share vertices between triangles. Needs
    /// barycentric coordinates. Only used when lighting is enabled.
    bool fragment_quaternion_fix = false;
    /// The scissor test that keeps the pixels inside the box is the GPU's scissor rectangle
    /// (set by the rasterizer), the shader only does the one keeping the pixels outside it.
    bool hardware_scissor = false;
    /// The lighting lookup tables are read through a texture with hardware linear filtering
    /// (FS_TEXTURE_LIGHTING_LUT, one row per table and one more in signed order), one sample per
    /// lookup instead of a load and the interpolation in the shader. fs.lighting_lut_offset holds
    /// the row of each table. The ends of a table are clamped instead of extrapolated.
    bool lut_texture = false;
    /// W-buffered depth with a conservative depth output (QualityOptions::conservative_w_depth):
    /// 0 off, 1 [[depth(less)]], 2 [[depth(greater)]]. The vertex shader puts each vertex at its
    /// exact W-buffer depth (VSDepthData::w_buffer), the fragment shader still writes the exact
    /// depth (VSOutput::w_depth, interpolated with perspective correction, clamped to the promise),
    /// and promises the GPU on which side of the rasterized depth it is so hidden fragments can be
    /// rejected before shading.
    u8 conservative_w_depth = 0;
    /// The draw blends so that a pixel with an alpha of 0 leaves the framebuffer as it was
    /// (source factor "source alpha", destination factor "one minus source alpha" or "one", both
    /// adding) and writes neither depth nor stencil: a lit draw then computes the alpha before
    /// the lighting and throws such pixels away without lighting them.
    bool skip_transparent = false;
    /// The combiners' alpha and the alpha test once before the lighting, when the alpha does not
    /// need it (WriteEarlyAlphaTest); with skip_transparent also the test for an alpha of 0.
    bool early_discard = true;
    /// 2D textures are sampled with the GPU's own level of detail (from the screen-space
    /// derivatives, plus the PICA LOD bias) instead of the PICA formula computed in the shader
    /// and passed as an explicit level. An explicit level turns off the sampler's anisotropic
    /// filtering, so this is set while anisotropic filtering is on. The GPU's formula can pick a
    /// slightly different mip level than the PICA's on surfaces seen at an angle.
    bool hardware_lod = false;
    /// The game's motion vectors as a second output ([[color(1)]], RG16Float, in pixels of the
    /// render target from the pixel to where it was), for frame
    /// generation: 0 none, 1 from the two positions the vertex shader passes on (the software
    /// vertex path, GenerateTrivialVertexShader with motion), 2 zero (draws without them, into a
    /// pass that has the output), 3 a layer over the picture (drawn after the 3D scene without
    /// writing depth: text, menus, HUDs, glows, sprites). Each pixel of a layer decides: flat 2D
    /// (its w is 1, see motion_untested) writes the 2D mark (MOTION_OVERLAY_MARK, for the
    /// per-pixel 2D mask of frame generation) where it shows, 3D writes its own motion where it
    /// is mostly opaque, and
    /// elsewhere the motion of what is behind it stays. The output is a float4 whose w (0 or 1)
    /// the motion attachment blends with, so a pixel can leave it as it is. The attachment is
    /// RGBA16Float: z is 1 + the depth of a layer where it wrote its own motion (it writes no
    /// depth into the depth buffer). With capture_hud_background the negative HUD mark carries
    /// red in x, green in y and blue in negative z. Other pixels use zero for z.
    u8 motion_output = 0;
    /// With motion_output 3, how much a pixel shows by its color (the draw's blending):
    /// 0 its alpha (source alpha, and blending not otherwise known), 1 its brightest color
    /// channel (added), 2 the larger of those (premultiplied), 3 always fully, 4 its brightest
    /// color channel times its alpha (added by its alpha).
    u8 motion_contribution = 0;
    /// With motion_output 3, the draw has no depth test (drawn over everything): a pixel is also
    /// flat 2D where its w is the same over the whole triangle (drawn facing the screen with an
    /// orthographic projection whose w is not 1), it mostly covers what is behind it and it stays
    /// in place on the screen (a sprite facing the camera is like that only at its core). A
    /// depth-tested layer is flat only with a w of 1.
    bool motion_untested = false;
    /// Save the first HUD fragment's underlying color in the wide motion attachment.
    /// Only used with single-sample MetalFX midpoint inputs.
    bool capture_hud_background = false;
};

/// MSL of FixQuaternion(float4 interpolated, float3 barycentric), which corrects opposite
/// quaternions per triangle in the fragment shader (MetalFSConfig::fragment_quaternion_fix).
extern const std::string_view QUATERNION_FIX_MSL;

/// Depth mapping done in the vertex shader instead of the fragment shader. Writing [[depth]] in a
/// fragment shader turns off the hidden surface removal of Apple GPUs, so every hidden fragment
/// is shaded too. With `enabled` the clip space Z becomes z * scale + offset * w, which gives the
/// same depth as the fragment shader computes, and clip distances keep the PICA clip volume.
struct VSDepthData {
    float scale;
    float offset;
    u32 enabled;
    /// W-buffering (MetalFSConfig::conservative_w_depth): the clip space Z is that depth times w,
    /// so the rasterized depth is the W-buffer depth at each vertex.
    u32 w_buffer;
    /// Temporal jitter: a shift of less than a pixel of the whole 3D picture, another each frame,
    /// in normalized device coordinates (x right, y up), added to the clip position times w. The
    /// positions kept for the game's motion vectors stay without it, and the motion the fragment
    /// shader writes leaves it out (the vertex shader shifts motion_before by as much).
    float jitter_x;
    float jitter_y;
};
static_assert(sizeof(VSDepthData) == 24, "VSDepthData must match VSDepth in the generated MSL");

/**
 * Where the hardware vertex shader finds one PICA vertex shader input register. The vertex data is
 * fetched by the shader itself ("vertex pulling") from the raw PICA attribute buffers.
 */
struct VSVertexAttribute {
    /// Byte offset in VS_BUFFER_VERTEX_DATA of the attribute of the vertex `vertex_min`.
    u32 offset;
    /// Distance in bytes between two vertices.
    u32 stride;
    /// Pica::PipelineRegs::VertexAttributeFormat, or VS_ATTRIBUTE_DEFAULT to use
    /// VSVertexLayout::defaults.
    u32 format;
    /// Number of components, the missing ones read as (0, 0, 0, 1).
    u32 size;
};

constexpr u32 VS_ATTRIBUTE_DEFAULT = 4;

/// How VSVertexLayout::topology numbers the vertices of each triangle.
enum VSTopology : u32 {
    VS_TOPOLOGY_LIST = 0,
    VS_TOPOLOGY_STRIP = 1,
    VS_TOPOLOGY_FAN = 2,
};

/// Index buffer format of VSVertexLayout::index_format.
enum VSIndexFormat : u32 {
    VS_INDEX_NONE = 0,
    VS_INDEX_U8 = 1,
    VS_INDEX_U16 = 2,
};

/**
 * Describes how a hardware vertex shader loads its inputs. Hardware vertex shaders are drawn as
 * non-indexed triangle lists: vertex N is corner N % 3 of triangle N / 3 of the PICA primitive
 * stream, which lets the shader apply the per-triangle quaternion correction that would otherwise
 * need a geometry shader (Metal has none). Must match VertexLayout in the generated MSL.
 */
struct VSVertexLayout {
    std::array<VSVertexAttribute, 16> attributes;
    std::array<Common::Vec4f, 16> defaults;
    /// Lowest vertex index referenced by the draw, the attribute offsets are relative to it.
    u32 vertex_min;
    /// First vertex of a non-indexed draw.
    u32 vertex_base;
    /// Byte offset of the indices in VS_BUFFER_VERTEX_DATA.
    u32 index_offset;
    u32 index_format; ///< VSIndexFormat
    u32 topology;     ///< VSTopology
    /// 1 when the GPU assembles the triangles (a native, possibly indexed draw): the vertex id is
    /// then the PICA vertex index itself, and a vertex used by several triangles is shaded once.
    u32 direct;
    u32 pad[2];
};
static_assert(sizeof(VSVertexLayout) == 544, "VSVertexLayout must match the MSL structure");

/**
 * The game's motion vectors of a hardware vertex shader draw (VS_BUFFER_MOTION_VIEWPORT). Its
 * vertices write their clip positions to VS_BUFFER_MOTION_POSITIONS (from `write_offset`, one
 * float4 per PICA vertex index from VSVertexLayout::vertex_min), and the same draw of the next
 * frame reads them there as the positions of the frame before. Must match HardwareMotion in the
 * generated MSL.
 */
struct VSHardwareMotion {
    /// Half the viewport's width and height and its center, in pixels of the render target.
    Common::Vec4f viewport;
    u32 write_offset; ///< In float4s
    u32 read_offset;  ///< In float4s
    u32 flags;        ///< VS_MOTION_WRITE | VS_MOTION_READ | VS_MOTION_NONE | VS_MOTION_UNSURE
    u32 count;        ///< Vertex indices of the draw, vertex_max - vertex_min + 1
};
static_assert(sizeof(VSHardwareMotion) == 32, "VSHardwareMotion must match the MSL structure");

constexpr u32 VS_MOTION_WRITE = 1;
constexpr u32 VS_MOTION_READ = 2;
/// The draw's own motion is not known (the motion_before it passes on is zero): a layer over the
/// picture (MetalFSConfig::motion_output 3) keeps the motion behind it, others get none.
constexpr u32 VS_MOTION_NONE = 4;
/// Its motion is a guess (the positions of another draw of its kind, or none, see
/// RasterizerMetal): marked for temporal anti-aliasing's reactive mask (motion_before.w).
constexpr u32 VS_MOTION_UNSURE = 8;
/// Draw the vertex half way between the position it had in the frame before and this one (the
/// in-between picture, see RasterizerMetal::EncodeRedraw). With VS_MOTION_READ; draws whose
/// motion is not known (VS_MOTION_NONE, VS_MOTION_UNSURE) stay where they are.
constexpr u32 VS_MOTION_MIDPOINT = 16;
/// The in-between picture, a draw without positions of the frame before: half way by the camera's
/// motion alone. The buffer at VS_BUFFER_MOTION_POSITIONS is then the camera fit, not positions:
/// four rows that take a position of this frame to the one of the frame before, and (valid, scale,
/// share of vertices that follow it, vertices), see RasterizerMetal::EncodeCameraFit.
constexpr u32 VS_MOTION_CAMERA = 32;

/**
 * Generates a hardware vertex shader from the PICA vertex shader program. Returns an empty string
 * if the program cannot be translated, in which case the draw must use the software path.
 */
std::string GenerateVertexShader(const Pica::ShaderSetup& setup, const PicaVSConfig& config,
                                 bool use_clip_planes, bool sanitize_mul,
                                 bool half_interpolants = false,
                                 bool fragment_quaternion_fix = false, u32 fixed_bools_mask = 0,
                                 u32 fixed_bools = 0, bool motion = false);

/// Returns the vertex shader used by the software (CPU) vertex processing path.
/// With `motion`, the vertices also take the clip position they had in the frame before
/// (VS_BUFFER_VERTEX_PREVIOUS) and pass both on for the game's motion vectors.
std::string GenerateTrivialVertexShader(bool use_clip_planes, bool half_interpolants = false,
                                        bool motion = false);

/**
 * Generates the MSL fragment shader program source code for the current Pica state.
 * @param config Configuration generated from the current Pica state. Only use the state in this
 *               struct, not the Pica registers.
 */
std::string GenerateFragmentShader(const FSConfig& config, const UserConfig& user,
                                   const Profile& profile, const MetalFSConfig& metal_config);

} // namespace Pica::Shader::Generator::MSL
