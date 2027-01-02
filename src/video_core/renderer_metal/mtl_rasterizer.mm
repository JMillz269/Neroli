// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <optional>
#include <utility>
#include <boost/container/small_vector.hpp>
#include "common/alignment.h"
#include "common/hash.h"
#include "common/literals.h"
#include "common/logging/log.h"
#include "common/math_util.h"
#include "common/microprofile.h"
#include "common/settings.h"
#include "core/core.h"
#include "core/loader/loader.h"
#include "core/memory.h"
#include "video_core/pica/pica_core.h"
#include "video_core/pica/regs_shader.h"
#include "video_core/renderer_metal/mtl_instance.h"
#include "video_core/renderer_metal/mtl_rasterizer.h"
#include "video_core/renderer_metal/mtl_scheduler.h"
#include "video_core/renderer_metal/mtl_utility_shaders.h"
#include "video_core/renderer_metal/pica_to_mtl.h"
#include "video_core/renderer_metal/renderer_metal.h"
#include "video_core/shader/generator/msl_shader_gen.h"
#include "video_core/shader/generator/shader_gen.h"
#include "video_core/texture/texture_decode.h"

MICROPROFILE_DEFINE(Metal_Drawing, "Metal", "Drawing", MP_RGB(128, 128, 192));

namespace Metal {

namespace {

using namespace Common::Literals;
using namespace Pica::Shader::Generator;
using VideoCore::SurfaceType;
using TextureType = Pica::TexturingRegs::TextureConfig::TextureType;

constexpr u64 VERTEX_BUFFER_SIZE = 32_MiB;
constexpr u64 TEXTURE_BUFFER_SIZE = 2_MiB;

/// Converts the PICA RGBA color write mask (bit 0 = red) to a MTLColorWriteMask.
MTLColorWriteMask ColorWriteMask(u32 pica_mask) {
    MTLColorWriteMask mask = MTLColorWriteMaskNone;
    if (pica_mask & 1) {
        mask |= MTLColorWriteMaskRed;
    }
    if (pica_mask & 2) {
        mask |= MTLColorWriteMaskGreen;
    }
    if (pica_mask & 4) {
        mask |= MTLColorWriteMaskBlue;
    }
    if (pica_mask & 8) {
        mask |= MTLColorWriteMaskAlpha;
    }
    return mask;
}

} // Anonymous namespace

RasterizerMetal::RasterizerMetal(Memory::MemorySystem& memory, Pica::PicaCore& pica,
                                 VideoCore::CustomTexManager& custom_tex_manager,
                                 VideoCore::RendererBase& renderer, const Instance& instance_,
                                 Scheduler& scheduler_)
    : RasterizerAccelerated{memory, pica}, scheduler{scheduler_}, runtime{instance_, scheduler_},
      res_cache{memory, custom_tex_manager, runtime, regs, renderer},
      pipeline_cache{instance_, MakeVertexDescriptor()},
      vertex_buffer{instance_, scheduler_, VERTEX_BUFFER_SIZE, "Vertex buffer"},
      texture_buffer{instance_, scheduler_, TEXTURE_BUFFER_SIZE, "Proctex LUT buffer"},
      texture_lf_buffer{instance_, scheduler_, TEXTURE_BUFFER_SIZE, "Lighting/fog LUT buffer"} {
    if (scheduler.UsesMetal4()) {
        // Metal 4's pipelines only draw on the Metal 4 queue, which every draw goes to then.
        pipeline_cache.UseMetal4Compiler();
    }
}

RasterizerMetal::~RasterizerMetal() = default;

MTLVertexDescriptor* RasterizerMetal::MakeVertexDescriptor() {
    MTLVertexDescriptor* desc = [MTLVertexDescriptor vertexDescriptor];
    const auto set_attribute = [&](u32 index, MTLVertexFormat format, std::size_t offset) {
        desc.attributes[index].format = format;
        desc.attributes[index].offset = offset;
        desc.attributes[index].bufferIndex = MSL::VS_BUFFER_VERTEX_BASE;
    };
    set_attribute(ATTRIBUTE_POSITION, MTLVertexFormatFloat4, offsetof(HardwareVertex, position));
    set_attribute(ATTRIBUTE_COLOR, MTLVertexFormatFloat4, offsetof(HardwareVertex, color));
    set_attribute(ATTRIBUTE_TEXCOORD0, MTLVertexFormatFloat2, offsetof(HardwareVertex, tex_coord0));
    set_attribute(ATTRIBUTE_TEXCOORD1, MTLVertexFormatFloat2, offsetof(HardwareVertex, tex_coord1));
    set_attribute(ATTRIBUTE_TEXCOORD2, MTLVertexFormatFloat2, offsetof(HardwareVertex, tex_coord2));
    set_attribute(ATTRIBUTE_TEXCOORD0_W, MTLVertexFormatFloat,
                  offsetof(HardwareVertex, tex_coord0_w));
    set_attribute(ATTRIBUTE_NORMQUAT, MTLVertexFormatFloat4, offsetof(HardwareVertex, normquat));
    set_attribute(ATTRIBUTE_VIEW, MTLVertexFormatFloat3, offsetof(HardwareVertex, view));
    desc.layouts[MSL::VS_BUFFER_VERTEX_BASE].stride = sizeof(HardwareVertex);
    desc.layouts[MSL::VS_BUFFER_VERTEX_BASE].stepFunction = MTLVertexStepFunctionPerVertex;
    return desc;
}

void RasterizerMetal::TickFrame() {
    swap_frames++;
    res_cache.TickFrame();
    runtime.TickFrame();
    pipeline_cache.TickFrame();
}

void RasterizerMetal::LoadDefaultDiskResources(
    const std::atomic_bool& stop_loading, const VideoCore::DiskResourceLoadCallback& callback) {
    if (callback) {
        callback(VideoCore::LoadCallbackStage::Prepare, 0, 0, "");
    }
    u64 program_id{};
    if (Core::System::GetInstance().GetAppLoader().ReadProgramId(program_id) !=
        Loader::ResultStatus::Success) {
        program_id = 0;
    }
    // The accurate multiplication of the setting or of a game hack (GPU::ApplyPerProgramSettings).
    pipeline_cache.SetAccurateMul(accurate_mul);
    pipeline_cache.SetAccurateColorTruncation(accurate_color_truncation);
    pipeline_cache.LoadDiskCache(program_id, stop_loading, callback);
    if (callback) {
        callback(VideoCore::LoadCallbackStage::Complete, 0, 0, "");
    }
}

void RasterizerMetal::SyncFixedState(const Framebuffer& framebuffer, u64 fs_hash, PipelineKey& key,
                                     DepthStencilKey& ds_key) const {
    const auto& output_merger = regs.framebuffer.output_merger;
    const auto& fb_regs = regs.framebuffer.framebuffer;

    key = {};
    key.fs_hash = fs_hash;

    const bool shadow_rendering = regs.framebuffer.IsShadowRendering();
    id<MTLTexture> color = framebuffer.Attachment(SurfaceType::Color);
    id<MTLTexture> depth = framebuffer.Attachment(SurfaceType::Depth);
    key.color_format = static_cast<u32>(
        (color != nil && !shadow_rendering) ? color.pixelFormat : MTLPixelFormatInvalid);
    key.depth_format = static_cast<u32>(
        (depth != nil && !shadow_rendering) ? depth.pixelFormat : MTLPixelFormatInvalid);
    key.stencil_format = static_cast<u32>((depth != nil && !shadow_rendering &&
                                           depth.pixelFormat == MTLPixelFormatDepth32Float_Stencil8)
                                              ? depth.pixelFormat
                                              : MTLPixelFormatInvalid);

    // Blending
    bool rgb_emulation = false;
    bool alpha_emulation = false;
    pipeline_cache.QueryBlendEmulation(regs, rgb_emulation, alpha_emulation);

    const auto& blending = output_merger.alpha_blending;
    key.blend_enable = output_merger.alphablend_enable;
    key.rgb_op = static_cast<u8>(PicaToMTL::BlendEquation(blending.blend_equation_rgb));
    key.alpha_op = static_cast<u8>(PicaToMTL::BlendEquation(blending.blend_equation_a));
    key.src_rgb = static_cast<u8>(PicaToMTL::BlendFunc(blending.factor_source_rgb));
    key.dst_rgb = static_cast<u8>(PicaToMTL::BlendFunc(blending.factor_dest_rgb));
    key.src_alpha = static_cast<u8>(PicaToMTL::BlendFunc(blending.factor_source_a));
    key.dst_alpha = static_cast<u8>(PicaToMTL::BlendFunc(blending.factor_dest_a));
    if (rgb_emulation) {
        // The fragment shader computes the blended color through framebuffer fetch.
        key.rgb_op = static_cast<u8>(MTLBlendOperationAdd);
        key.src_rgb = static_cast<u8>(MTLBlendFactorOne);
        key.dst_rgb = static_cast<u8>(MTLBlendFactorZero);
    }
    if (alpha_emulation) {
        key.alpha_op = static_cast<u8>(MTLBlendOperationAdd);
        key.src_alpha = static_cast<u8>(MTLBlendFactorOne);
        key.dst_alpha = static_cast<u8>(MTLBlendFactorZero);
    }
    // Blending that gives the fragment's own color (source times one plus or minus destination
    // times zero) is no blending. Games often leave it on for opaque draws, and a blended draw
    // keeps the GPU from skipping the pixels it hides.
    const auto keeps_source = [](u8 op, u8 src, u8 dst) {
        return (op == static_cast<u8>(MTLBlendOperationAdd) ||
                op == static_cast<u8>(MTLBlendOperationSubtract)) &&
               src == static_cast<u8>(MTLBlendFactorOne) &&
               dst == static_cast<u8>(MTLBlendFactorZero);
    };
    if (GetQualityOptions().draw_optimizations && key.blend_enable &&
        keeps_source(key.rgb_op, key.src_rgb, key.dst_rgb) &&
        keeps_source(key.alpha_op, key.src_alpha, key.dst_alpha)) {
        key.blend_enable = 0;
    }
    if (!key.blend_enable) {
        // Unused: the same pipeline for every such state.
        key.rgb_op = key.alpha_op = 0;
        key.src_rgb = key.dst_rgb = key.src_alpha = key.dst_alpha = 0;
    }

    const u32 color_mask =
        fb_regs.allow_color_write != 0 ? (output_merger.depth_color_mask >> 8) & 0xF : 0;
    key.write_mask =
        static_cast<u8>(shadow_rendering ? MTLColorWriteMaskNone : ColorWriteMask(color_mask));

    // Depth test
    const bool depth_test = output_merger.depth_test_enable == 1;
    const bool depth_write =
        fb_regs.allow_depth_stencil_write != 0 && output_merger.depth_write_enable == 1;
    ds_key = {};
    ds_key.depth_compare =
        static_cast<u8>(depth_test ? PicaToMTL::CompareFunc(output_merger.depth_test_func.Value())
                                   : MTLCompareFunctionAlways);
    ds_key.depth_write = depth_write && key.depth_format != MTLPixelFormatInvalid;

    // Stencil test
    const auto& stencil_test = output_merger.stencil_test;
    const bool stencil_enable = stencil_test.enable && regs.framebuffer.HasStencil() &&
                                key.stencil_format != MTLPixelFormatInvalid;
    ds_key.stencil_enable = stencil_enable;
    if (stencil_enable) {
        ds_key.stencil_compare = static_cast<u8>(PicaToMTL::CompareFunc(stencil_test.func));
        ds_key.stencil_fail =
            static_cast<u8>(PicaToMTL::StencilOp(stencil_test.action_stencil_fail));
        ds_key.depth_fail = static_cast<u8>(PicaToMTL::StencilOp(stencil_test.action_depth_fail));
        ds_key.depth_pass = static_cast<u8>(PicaToMTL::StencilOp(stencil_test.action_depth_pass));
        ds_key.read_mask = static_cast<u8>(stencil_test.input_mask);
        ds_key.write_mask =
            fb_regs.allow_depth_stencil_write != 0 ? static_cast<u8>(stencil_test.write_mask) : 0;
    }
}

void RasterizerMetal::DrawTriangles() {
    if (vertex_batch.empty()) {
        return;
    }
    Draw();
    vertex_batch.clear();
}

bool RasterizerMetal::AccelerateDrawBatch(bool is_indexed) {
    using Topology = Pica::PipelineRegs::TriangleTopology;

    // Geometry shaders keep running on the CPU, Metal has no geometry stage.
    if (regs.pipeline.use_gs != Pica::PipelineRegs::UseGS::No) {
        return false;
    }

    HardwareDraw draw;
    draw.is_indexed = is_indexed;
    draw.motion = CollectMotion();
    draw.vertex = pipeline_cache.UseVertexShader(regs, pica.vs_setup, draw.motion);
    if (!draw.vertex) {
        return false;
    }

    const u32 num_vertices = regs.pipeline.num_vertices;
    const auto topology = regs.pipeline.triangle_topology.Value();
    u32 triangles = 0;
    switch (topology) {
    case Topology::List:
    case Topology::Shader:
        triangles = num_vertices / 3;
        break;
    case Topology::Strip:
    case Topology::Fan:
        triangles = num_vertices >= 3 ? num_vertices - 2 : 0;
        break;
    default:
        return false;
    }

    draw.vertex_info = AnalyzeVertexArray(is_indexed);
    if (draw.vertex_info.Invalid() || triangles == 0) {
        // Nothing to draw.
        return true;
    }
    draw.vertex_count = triangles * 3;

    // Native draws let the GPU reuse the shaded vertices. The per-triangle quaternion correction
    // of lit draws needs the first corner of every triangle: unless the fragment shader does it
    // (iOS 26), those keep the corner by corner draw. So do fans (Metal has none). A strip
    // index of 0xFFFF would restart the strip.
    const bool index_u16 = regs.pipeline.index_array.format != 0;
    draw.direct = GetQualityOptions().vertex_reuse &&
                  (regs.lighting.disable.Value() != 0 ||
                   pipeline_cache.FragmentQuaternionFix()) &&
                  topology != Topology::Fan &&
                  !(is_indexed && topology == Topology::Strip &&
                    draw.vertex_info.vs_input_index_max >= 0xFFFFu);
    draw.strip = topology == Topology::Strip;
    // Metal has no 8 bit indices, those are widened.
    const u32 index_size =
        is_indexed ? num_vertices * (index_u16 || draw.direct ? 2 : 1) : 0;
    draw.upload_size = draw.vertex_info.vs_input_size + Common::AlignUp(index_size, 4);
    if (draw.upload_size > VERTEX_BUFFER_SIZE / 4) {
        // Implausibly large, let the software path deal with it.
        return false;
    }

    return Draw(&draw);
}

void RasterizerMetal::UploadHardwareVertices(HardwareDraw& draw) {
    using namespace Pica::Shader::Generator::MSL;
    const auto& vertex_attributes = regs.pipeline.vertex_attributes;
    const PAddr base_address = vertex_attributes.GetPhysicalBaseAddress();
    const u32 vertex_min = draw.vertex_info.vs_input_index_min;
    const u32 vertex_num = draw.vertex_info.vs_input_index_max - vertex_min + 1;

    auto [buffer, offset, _] = vertex_buffer.Map(draw.upload_size, 16);
    draw.data_offset = offset;

    VSVertexLayout& layout = draw.layout;
    layout = {};
    for (u32 reg = 0; reg < 16; reg++) {
        layout.attributes[reg] = {0, 0, VS_ATTRIBUTE_DEFAULT, 4};
        layout.defaults[reg] = Common::MakeVec(0.0f, 0.0f, 0.0f, 1.0f);
    }
    std::array<bool, 16> loaded{};

    // The 12 attribute loaders each read an interleaved array of attributes, see
    // RasterizerVulkan::SetupVertexArray.
    u32 used = 0;
    for (const auto& loader : vertex_attributes.attribute_loaders) {
        if (loader.component_count == 0 || loader.byte_count == 0) {
            continue;
        }

        u32 attribute_offset = 0;
        for (u32 comp = 0; comp < loader.component_count && comp < 12; comp++) {
            const u32 attribute_index = loader.GetComponent(comp);
            if (attribute_index >= 12) {
                // Attribute ids 12 to 15 are 4, 8, 12 and 16 byte paddings.
                attribute_offset = Common::AlignUp(attribute_offset, 4);
                attribute_offset += (attribute_index - 11) * 4;
                continue;
            }
            const u32 size = vertex_attributes.GetNumElements(attribute_index);
            if (size == 0) {
                continue;
            }
            attribute_offset = Common::AlignUp(
                attribute_offset, vertex_attributes.GetElementSizeInBytes(attribute_index));

            const u32 reg = regs.vs.GetRegisterForAttribute(attribute_index);
            layout.attributes[reg] = {
                .offset = used + attribute_offset,
                .stride = static_cast<u32>(loader.byte_count),
                .format = static_cast<u32>(vertex_attributes.GetFormat(attribute_index)),
                .size = size,
            };
            loaded[reg] = true;
            attribute_offset += vertex_attributes.GetStride(attribute_index);
        }

        const PAddr data_addr =
            base_address + loader.data_offset + vertex_min * static_cast<u32>(loader.byte_count);
        const u32 data_size = static_cast<u32>(loader.byte_count) * vertex_num;
        {
            const ReadbackReason reason{"vertex data"};
            res_cache.FlushRegion(data_addr, data_size);
        }

        const MemoryRef source = memory.GetPhysicalRef(data_addr);
        const u32 available = static_cast<u32>(std::min<std::size_t>(source.GetSize(), data_size));
        if (available < data_size) {
            LOG_ERROR(Render, "Vertex buffer size {} exceeds available space {} at address {:#010x}",
                      data_size, available, data_addr);
            std::memset(buffer + used + available, 0, data_size - available);
        }
        if (available > 0) {
            std::memcpy(buffer + used, source.GetPtr(), available);
        }
        used += Common::AlignUp(data_size, 4);
    }

    draw.data = buffer;
    draw.data_bytes = used;

    // Attributes without a loader use their fixed value.
    for (u32 i = 0; i < 16; i++) {
        if (!vertex_attributes.IsDefaultAttribute(i)) {
            continue;
        }
        const u32 reg = regs.vs.GetRegisterForAttribute(i);
        if (loaded[reg]) {
            continue;
        }
        const auto& value = pica.input_default_attributes[i];
        layout.defaults[reg] = Common::MakeVec(value.x.ToFloat32(), value.y.ToFloat32(),
                                               value.z.ToFloat32(), value.w.ToFloat32());
        loaded[reg] = true;
    }

    // Indices, already flushed by AnalyzeVertexArray.
    layout.index_format = VS_INDEX_NONE;
    if (draw.is_indexed) {
        const bool index_u16 = regs.pipeline.index_array.format != 0;
        const u32 source_size = regs.pipeline.num_vertices * (index_u16 ? 2 : 1);
        const u32 index_size = regs.pipeline.num_vertices * (index_u16 || draw.direct ? 2 : 1);
        const u8* indices =
            memory.GetPhysicalPointer(base_address + regs.pipeline.index_array.offset);
        if (indices == nullptr) {
            std::memset(buffer + used, 0, index_size);
        } else if (draw.direct && !index_u16) {
            // Widened to 16 bits.
            u16* wide = reinterpret_cast<u16*>(buffer + used);
            for (u32 i = 0; i < regs.pipeline.num_vertices; i++) {
                wide[i] = indices[i];
            }
        } else {
            std::memcpy(buffer + used, indices, source_size);
        }
        layout.index_offset = used;
        layout.index_format = index_u16 ? VS_INDEX_U16 : VS_INDEX_U8;
        used += Common::AlignUp(index_size, 4);
    }
    layout.direct = draw.direct ? 1 : 0;

    layout.vertex_min = vertex_min;
    layout.vertex_base = regs.pipeline.vertex_offset;
    switch (regs.pipeline.triangle_topology.Value()) {
    case Pica::PipelineRegs::TriangleTopology::Strip:
        layout.topology = VS_TOPOLOGY_STRIP;
        break;
    case Pica::PipelineRegs::TriangleTopology::Fan:
        layout.topology = VS_TOPOLOGY_FAN;
        break;
    default:
        layout.topology = VS_TOPOLOGY_LIST;
        break;
    }

    vertex_buffer.Commit(used);
}

bool RasterizerMetal::Draw(HardwareDraw* hw_draw) {
    MICROPROFILE_SCOPE(Metal_Drawing);
    draws_this_frame++;
    SyncDrawUniforms();

    const auto& output_merger = regs.framebuffer.output_merger;
    const auto& fb_regs = regs.framebuffer.framebuffer;
    const bool shadow_rendering = regs.framebuffer.IsShadowRendering();
    const bool has_stencil = regs.framebuffer.HasStencil();

    const u32 color_mask =
        fb_regs.allow_color_write != 0 ? (output_merger.depth_color_mask >> 8) & 0xF : 0;
    const bool write_color_fb = shadow_rendering || color_mask != 0;
    const bool write_depth_fb =
        fb_regs.allow_depth_stencil_write != 0 && output_merger.depth_write_enable;
    const bool stencil_test = output_merger.stencil_test.enable && has_stencil;
    const bool using_color_fb = fb_regs.GetColorBufferPhysicalAddress() != 0 && write_color_fb;
    const bool using_depth_fb =
        !shadow_rendering && fb_regs.GetDepthBufferPhysicalAddress() != 0 &&
        (write_depth_fb || output_merger.depth_test_enable != 0 || stencil_test);

    const auto fb_helper = res_cache.GetFramebufferSurfaces(using_color_fb, using_depth_fb);
    const Framebuffer* framebuffer = fb_helper.Framebuffer();
    if (!framebuffer->IsValid()) {
        return true;
    }

    const auto draw_rect = fb_helper.DrawRect();
    if (draw_rect.GetArea() == 0) {
        return true;
    }

    // Update scissor uniforms
    const auto [scissor_x1, scissor_y2, scissor_x2, scissor_y1] = fb_helper.Scissor();
    fs_data.scissor_x1 = scissor_x1;
    fs_data.scissor_x2 = scissor_x2;
    fs_data.scissor_y1 = scissor_y1;
    fs_data.scissor_y2 = scissor_y2;

    // Sync the texture units. This may record blits so it must happen before rendering begins.
    SyncTextureUnits(*framebuffer);
    // Defer Clears: a clear of a texture this draw samples that still waits for a pass is done
    // now, before the pass and its attachments are decided.
    if (GetQualityOptions().defer_clears) {
        for (const auto& binding : texture_bindings) {
            scheduler.FlushClearsBeforeSampling(binding.texture);
        }
        if (regs.framebuffer.IsShadowRendering()) {
            scheduler.FlushClearsBeforeSampling(framebuffer->ShadowBuffer());
        }
    }

    // Sync and compile the fragment shader
    const bool has_color = framebuffer->Attachment(SurfaceType::Color) != nil && !shadow_rendering;
    const bool has_depth = framebuffer->Attachment(SurfaceType::Depth) != nil && !shadow_rendering;
    if ((GetQualityOptions().frame_generation > 0 || GetQualityOptions().temporal_jitter) &&
        has_color) {
        id<MTLTexture> color = framebuffer->Attachment(SurfaceType::Color);
        if (has_depth && write_depth_fb) {
            // The 3D scene is drawn into this color buffer.
            bool known = false;
            for (auto& target : scene_targets) {
                if (target == color) {
                    known = true;
                    break;
                }
            }
            if (!known) {
                for (auto& target : scene_targets) {
                    if (target == nil) {
                        target = color;
                        break;
                    }
                }
            }
        }
    }
    // 2D drawing over the picture (text boxes, menus, HUDs): no depth test and no depth writes.
    const bool overlay_draw =
        has_color && !write_depth_fb &&
        (output_merger.depth_test_enable == 0 ||
         output_merger.depth_test_func.Value() == Pica::FramebufferRegs::CompareFunc::Always);
    if (has_color && has_depth && write_depth_fb) {
        using CompareFunc = Pica::FramebufferRegs::CompareFunc;
        const CompareFunc func = output_merger.depth_test_func.Value();
        const bool test = output_merger.depth_test_enable != 0;
        NoteDepthDraw(framebuffer->Attachment(SurfaceType::Color),
                      framebuffer->Attachment(SurfaceType::Depth),
                      fb_regs.GetColorBufferPhysicalAddress(),
                      test && (func == CompareFunc::GreaterThan ||
                               func == CompareFunc::GreaterThanOrEqual),
                      test && (func == CompareFunc::LessThan ||
                               func == CompareFunc::LessThanOrEqual));
    }
    // The game's motion vectors: the 3D scene's passes (color and depth; with MSAA through a
    // multisampled copy, see Scheduler::MotionMsaaFor) get a motion attachment. The draws write
    // their motion (their vertex shaders take the positions of the frame before), 2D over the
    // picture the 2D mark (MSL::MOTION_OVERLAY_MARK).
    id<MTLTexture> motion_texture = nil;
    bool motion_clear = false;
    bool motion_pass = false;
    bool separate_hud_target = false;
    bool over_scene = false; ///< Drawn after this frame's 3D scene into the same color buffer
    if (CollectMotion() && has_color && !has_depth && !write_depth_fb &&
        !shadow_rendering && pipeline_cache.MotionVertexShaderReady()) {
        // 2D drawn over the picture in a pass of its own, without the depth buffer (text boxes
        // and HUDs often are): the pass gets the motion attachment the 3D scene of this frame
        // drew into, to mark it.
        RenderTarget probe = framebuffer->Target();
        if (probe.color != nil) {
            const auto it = motion_textures.find((__bridge void*)probe.color);
            bool scene_color = false;
            bool scene_size = false;
            for (const auto& target : scene_targets) {
                scene_color |= target != nil && target == probe.color;
                scene_size |= target != nil && target.width == probe.color.width &&
                              target.height == probe.color.height;
            }
            if (it != motion_textures.end() && it->second.cleared_frame == motion_frame &&
                it->second.scene_frame == motion_frame && !it->second.no_motion &&
                it->second.texture != nil) {
                motion_texture = it->second.texture;
                probe.motion = motion_texture;
                probe.motion_clear = false;
                motion_pass = scheduler.PassHasMotion(probe);
                over_scene = true;
            } else if (!scene_color && scene_size) {
                // Another color buffer the size of the scene's, drawn after it: maybe the one the
                // screen shows, with the picture copied in and 2D over it. It gets a motion
                // attachment of its own (cleared to no motion) for the 2D mark, which the display
                // transfer from it merges into the scene's motion (SnapshotDepth).
                motion_texture = MotionTextureFor(probe.color, motion_clear);
                probe.motion = motion_texture;
                probe.motion_clear = motion_clear;
                motion_pass = motion_texture != nil && scheduler.PassHasMotion(probe);
                MotionTexture& entry = motion_textures[(__bridge void*)probe.color];
                separate_hud_target = true;
                entry.hud_frame = motion_frame;
                entry.address = fb_regs.GetColorBufferPhysicalAddress();
                over_scene = true;
            }
        }
    }
    if (CollectMotion() && has_color && has_depth && !shadow_rendering &&
        pipeline_cache.MotionVertexShaderReady()) {
        RenderTarget probe = framebuffer->Target();
        // A hardware vertex shader made without the motion outputs (MSL::VSHardwareMotion) has
        // no motion: zero motion over the screen would tell the interpolation that nothing moved,
        // and leave out the optical flow. A frame with such draws has no game motion, and the
        // next frames none of the attachment's work either.
        bool hardware_scene = false;
        if (probe.color != nil) {
            MotionTexture& entry = motion_textures[(__bridge void*)probe.color];
            if (entry.decided_frame != motion_frame) {
                entry.decided_frame = motion_frame;
                entry.no_motion = entry.hardware_seen && entry.hardware_frame + 1 == motion_frame;
            }
            if (hw_draw != nullptr && !hw_draw->motion && write_depth_fb) {
                entry.hardware_seen = true;
                entry.hardware_frame = motion_frame;
            }
            hardware_scene = entry.no_motion;
        }
        if (probe.color != nil && !hardware_scene) {
            motion_texture = MotionTextureFor(probe.color, motion_clear);
            probe.motion = motion_texture;
            probe.motion_clear = motion_clear;
            motion_pass = motion_texture != nil && scheduler.PassHasMotion(probe);
            MotionTexture& entry = motion_textures[(__bridge void*)probe.color];
            over_scene = entry.scene_frame == motion_frame;
            if (write_depth_fb) {
                entry.scene_frame = motion_frame;
            }
        }
    }
    // Translucent drawing over the scene (glows, light shafts, shadows, text boxes drawn with the
    // depth test): blended, tested against the depth buffer but not writing it. It keeps the
    // motion of what is behind it, as the depth does; its own motion would replace the surface's
    // with that of a see-through layer (colored blocks over text boxes in Show Game Motion,
    // smeared edges in the made frames). It also saves the motion work for those pixels (many
    // layers of them in the church).
    using BlendFactor = Pica::FramebufferRegs::BlendFactor;
    const auto& blend_regs = output_merger.alpha_blending;
    const bool translucent_draw =
        has_color && !write_depth_fb && !overlay_draw && output_merger.alphablend_enable != 0 &&
        !(blend_regs.factor_source_rgb.Value() == BlendFactor::One &&
          blend_regs.factor_dest_rgb.Value() == BlendFactor::Zero);
    // Layers over the picture (drawn after the 3D scene without writing depth): text boxes, menus
    // and HUDs, with or without the depth test, and 3D sprites and glows (a fairy). Each pixel
    // decides in the shader (MetalFSConfig::motion_output 3): flat 2D writes the 2D mark where it
    // shows, and frame generation shows the real frame there (2D does not move with the scene, and
    // a text box whose text changes would seem to move its letters); a 3D layer writes its own
    // motion where it is mostly opaque; elsewhere the motion of what is behind it stays.
    // Also those drawn without blending (an alpha-tested HUD, decals): the shader decides by
    // their w alone. Not a picture made from the 3D scene itself (bloom, blur, a color filter or
    // a copy pasted over it: it samples the scene's color buffer): it shows the scene, whose
    // motion stays, and drawn over the whole screen like 2D it would mark all of it.
    const bool layer_draw = has_color && !write_depth_fb && !shadow_rendering;
    if (CollectMotion() && layer_draw && !has_depth && !motion_pass) {
        layer_counts[3]++;
    }
    const bool hw_without_motion = hw_draw != nullptr && !hw_draw->motion;
    u8 motion_output = 0;
    bool covering_layer = false; ///< A layer over nearly the whole picture (no 2D mark)
    if (motion_pass) {
        // A layer over (nearly) the whole picture (a fog, a tint, a glow drawn as one quad over the
        // screen) is no HUD: flat as 2D, with the 2D mark it hid all of the picture from frame
        // generation and temporal anti-aliasing (Dragon Quest VIII). Its vertices are known on
        // the software vertex path: where they cover more than 80% of the screen it keeps the
        // motion behind it.
        // With a hardware vertex shader, from the GPU's measure of the same draw in a frame
        // before (DispatchLayerProbes), by the key of its motion positions.
        bool covers_screen = false;
        if (layer_draw && over_scene && hw_draw != nullptr && hw_draw->motion &&
            !hw_covering.empty()) {
            const u64 base_key = HardwareMotionBaseKey(hw_draw->vertex_info.vs_input_index_max -
                                                       hw_draw->vertex_info.vs_input_index_min + 1);
            const auto drawn = motion_draw_counts.find(base_key);
            covers_screen = hw_covering.contains(Common::HashCombine(
                base_key, drawn != motion_draw_counts.end() ? drawn->second : 0u));
        }
        if (layer_draw && over_scene && hw_draw == nullptr && !vertex_batch.empty()) {
            f32 left = 1.0f, right = -1.0f, bottom = 1.0f, top = -1.0f;
            for (const auto& vertex : vertex_batch) {
                const Common::Vec4f& p = vertex.position;
                if (!(p.w > 1e-6f)) {
                    continue;
                }
                const f32 x = std::clamp(p.x / p.w, -1.0f, 1.0f);
                const f32 y = std::clamp(p.y / p.w, -1.0f, 1.0f);
                left = std::min(left, x);
                right = std::max(right, x);
                bottom = std::min(bottom, y);
                top = std::max(top, y);
            }
            covers_screen = right > left && top > bottom &&
                            (right - left) * (top - bottom) >= 0.8f * 4.0f;
        }
        if (layer_draw && over_scene && (samples_scene || covers_screen)) {
            motion_output = 0;
            covering_layer = covers_screen;
            layer_counts[covers_screen ? 4 : 2]++;
        } else if (layer_draw && over_scene && !hw_without_motion) {
            motion_output = 3;
            const bool tested =
                has_depth && output_merger.depth_test_enable != 0 &&
                output_merger.depth_test_func.Value() != Pica::FramebufferRegs::CompareFunc::Always;
            layer_counts[tested ? 1 : 0]++;
        } else if (translucent_draw) {
            motion_output = 0;
        } else if (hw_without_motion) {
            motion_output = 2;
        } else {
            // A background drawn like 2D before the scene (a sky) moves with the camera.
            motion_output = 1;
        }
    }
    // Temporal jitter (QualityOptions::temporal_jitter): every draw of the 3D picture, the same
    // shift (also those without the game's motion: an equal depth test of a decal must meet its
    // surface). Not 2D drawn over the picture (text, menus, HUDs), which would shimmer, nor shadow
    // maps and other pictures that are not the 3D scene's color buffer of this or the last frame.
    bool jitter = false;
    if (GetQualityOptions().temporal_jitter && has_color && !shadow_rendering) {
        id<MTLTexture> color = framebuffer->Attachment(SurfaceType::Color);
        bool scene_now = false;    // The 3D scene was drawn into it this frame already
        bool scene_before = false; // or in the frame before
        for (std::size_t i = 0; i < scene_targets.size(); ++i) {
            scene_now |= scene_targets[i] != nil && scene_targets[i] == color;
            scene_before |= scene_targets_before[i] != nil && scene_targets_before[i] == color;
        }
        // By the game's address of the color buffer, not the texture (see SetScreenAddresses).
        const PAddr color_address = fb_regs.GetColorBufferPhysicalAddress();
        const bool known = TopSourceKnown();
        const bool into_target = known && IsSource(top_sources, color_address);
        if (known) {
            // With temporal anti-aliasing (the top screen's color buffer is known,
            // TopSourceKnown): the top screen's picture and the 3D of other color buffers (a
            // game drawing its 3D in a buffer of its own and pasting it into the picture), but
            // not the bottom screen's 3D (its own color buffer, bottom_sources).
            // A draw pasting a picture drawn with the jitter gets none (it would have it twice);
            // one pasting 2D drawn without it (a HUD drawn in a texture of its own) does.
            const bool bottom = !into_target && IsSource(bottom_sources, color_address);
            // Nor the bottom screen's 3D drawn into the top screen's buffer (Pokemon X and Y
            // draw both screens in one 512x1024 buffer, the bottom screen's after the top's is
            // copied out): known by its viewport, of the bottom screen's proportions (240x320,
            // the top's are 240x400). Jittered it trembled on the bottom screen, which temporal
            // anti-aliasing does not take out.
            const bool bottom_viewport = BottomScreenViewport();
            // 2D over the scene gets none: it is put back over the scaler's output as drawn.
            // Other color buffers only while the top screen's picture pastes rendered pictures
            // (seen in the last 120 pictures): a buffer that never goes into it (Majora's Mask
            // 3D's South Clock Town drew 600 draws a frame into others, none pasted) showed its
            // jitter some other way, which temporal anti-aliasing cannot take out: the picture
            // speckled there and nowhere else in the town.
            if (into_target && samples_rendered) {
                jitter_paste_picture = picture_frame + 1;
            }
            const bool others_pasted =
                jitter_paste_picture != 0 && jitter_paste_picture + 120 > picture_frame;
            if (others_pasted != jitter_others_logged) {
                jitter_others_logged = others_pasted;
                LOG_INFO(Render,
                         "Temporal jitter: other color buffers {} (the top screen's picture {})",
                         others_pasted ? "jittered again" : "left without it",
                         others_pasted ? "pastes a rendered picture"
                                       : "has pasted no rendered picture in 120 pictures");
            }
            jitter = (into_target || ((scene_now || scene_before) && !bottom && others_pasted)) &&
                     !bottom_viewport && !samples_jittered && !(overlay_draw && scene_now);
            // What goes into the top screen's picture, for the log (EndOverlayFrame).
            JitterStats& stats = into_target ? jitter_stats[0] : jitter_stats[1];
            stats.draws++;
            stats.jittered += jitter ? 1 : 0;
            stats.depth += write_depth_fb ? 1 : 0;
            stats.pastes += samples_rendered ? 1 : 0;
            stats.pastes_of_jittered += samples_jittered ? 1 : 0;
            stats.bottom_viewport += bottom_viewport ? 1 : 0;
            if (!into_target && jitter) {
                const std::array<u32, 2> size{static_cast<u32>(color.width),
                                              static_cast<u32>(color.height)};
                for (auto& other : jitter_other_sizes) {
                    if (other == size) {
                        break;
                    }
                    if (other[0] == 0) {
                        other = size;
                        break;
                    }
                }
            }
        } else {
            // 2D over the scene: no depth test, no depth writes, after the scene's draws.
            jitter = (scene_now || scene_before) && !(overlay_draw && scene_now);
        }
    }
    // A depth buffer keeps one jitter from clear to clear: a draw testing against depth drawn
    // with another shift fails its test in whole triangles where it should pass (an equal or
    // less-equal test of a second pass over the same mesh). Pokemon Y's battle models lost
    // patches of their bodies, the background showing through, every few frames. So what is
    // drawn testing the depth takes the jitter of the draws that wrote it: a depth-only pass
    // (none of its own, it has no color), a draw pasting a jittered picture (none either), and
    // draws after the picture's jitter moved on (the top screen copied out midway).
    draw_jitter = temporal_jitter;
    if (GetQualityOptions().temporal_jitter && has_depth) {
        id<MTLTexture> depth = framebuffer->Attachment(SurfaceType::Depth);
        void* const key = (__bridge void*)depth;
        const u64 cleared = scheduler.DepthClears(depth);
        using CompareFunc = Pica::FramebufferRegs::CompareFunc;
        const CompareFunc func = output_merger.depth_test_func.Value();
        const bool tests = output_merger.depth_test_enable != 0 && func != CompareFunc::Always &&
                           func != CompareFunc::Never;
        DepthJitter* entry = nullptr;
        for (auto& candidate : depth_jitters) {
            if (candidate.depth == key) {
                entry = &candidate;
                break;
            }
        }
        const bool clear_seen = entry != nullptr && entry->cleared != cleared;
        // A game may draw over the depth of the picture before instead of clearing it (Mario Kart
        // 7): no clear is ever seen, and the depth buffer kept the jitter of one picture for
        // three, so temporal anti-aliasing got a new sample position only every third frame. In
        // such a game a picture's first draw into the depth buffer starts it over when it writes
        // the depth without testing it. Only where no clear was seen in the last pictures: a game
        // that clears its depth and goes on drawing after the top screen was copied out (Pokemon
        // X and Y) keeps one jitter from clear to clear as before.
        constexpr u64 UNCLEARED_PICTURES = 8;
        const bool first_uncleared = entry != nullptr && !clear_seen &&
                                     (tests || write_depth_fb) &&
                                     entry->touched != picture_frame &&
                                     entry->clear_picture + UNCLEARED_PICTURES < picture_frame;
        const bool drawn_over = first_uncleared && write_depth_fb && !tests;
        if (first_uncleared) {
            depth_jitter_uncleared[drawn_over ? 0 : 1]++;
        }
        const bool current = entry != nullptr && !clear_seen && !drawn_over &&
                             entry->picture + 2 >= picture_frame;
        if (current && (tests || write_depth_fb)) {
            entry->touched = picture_frame;
            if (entry->jittered != jitter || (jitter && entry->value != temporal_jitter)) {
                const std::size_t reason = !has_color                  ? 0
                                           : samples_jittered          ? 1
                                           : jitter && entry->jittered ? 2
                                                                       : 3;
                depth_jitter_fixes[reason]++;
            }
            if (has_color) {
                entry->wanted |= jitter;
            }
            jitter = entry->jittered;
            draw_jitter = entry->value;
        } else if (write_depth_fb) {
            // The first draw into it since its clear. Drawing only depth, it has no jitter of
            // its own: that the color draws over it wanted before (a depth pre-pass of the
            // jittered scene).
            const bool jittered = has_color ? jitter : entry != nullptr && entry->wanted;
            const u64 clear_picture =
                entry == nullptr || clear_seen ? picture_frame : entry->clear_picture;
            if (entry == nullptr) {
                entry = &depth_jitters[0];
                for (auto& candidate : depth_jitters) {
                    if (candidate.picture < entry->picture) {
                        entry = &candidate;
                    }
                }
            }
            *entry = {.depth = key,
                      .cleared = cleared,
                      .picture = picture_frame,
                      .touched = picture_frame,
                      .clear_picture = clear_picture,
                      .jittered = jittered,
                      .wanted = has_color && jitter,
                      .value = temporal_jitter};
            jitter = jittered;
        }
    }
    if (jitter && has_color && has_depth && write_depth_fb) {
        NoteDepthJitter(framebuffer->Attachment(SurfaceType::Color),
                        framebuffer->Attachment(SurfaceType::Depth), draw_jitter);
    }
    if ((jitter || samples_jittered) && has_color && !shadow_rendering) {
        // Pictures with the jitter in them this frame (samples_jittered): drawn with it, or made
        // from such a picture (a bloom: the scene shrunk and blurred, pasted back over it, which
        // with the jitter again had it twice, a glow trembling over the whole picture).
        id<MTLTexture> color = framebuffer->Attachment(SurfaceType::Color);
        for (auto& target : jittered_now) {
            if (target == color) {
                break;
            }
            if (target == nil) {
                target = color;
                break;
            }
        }
    }
    if (has_color && !shadow_rendering) {
        // A new picture of the top screen's 3D this frame (EndOverlayFrame).
        drew_jitter_target |= IsSource(top_sources, fb_regs.GetColorBufferPhysicalAddress());
    }
    // Capture only on the scene target. A separate HUD buffer may contain
    // transparent black underneath its text, and an MSAA resolve mixes tags.
    const bool capture_hud = motion_output == 3 && capture_hud_background &&
                             !separate_hud_target && framebuffer->Target().samples <= 1 &&
                             motion_texture.pixelFormat == MTLPixelFormatRGBA16Float;
    const auto fragment = pipeline_cache.UseFragmentShader(
        regs, user_config, has_color, has_depth, motion_output, capture_hud);
    const bool vertex_depth = pipeline_cache.UsesVertexDepth(regs, has_depth);
    const bool conservative_depth = pipeline_cache.ConservativeWDepth(regs, has_depth) != 0;
    const auto& vertex =
        hw_draw ? hw_draw->vertex
                : pipeline_cache.TrivialVertexShader(motion_output == 1 || motion_output == 3);

    // Sync the LUTs within the texture buffers
    SyncAndUploadLUTs();
    SyncAndUploadLUTsLF();

    // Draws that only touch depth and stencil (stencil shadow volumes, depth pre-passes) get a
    // framebuffer without the color buffer. Between color draws on the same depth buffer that
    // would end the render pass and start a new one each time (Luigi's Mansion does it about 36
    // times a frame), and every pass loads and stores its attachments. Keep drawing in the
    // active pass instead, with color writes off. Not for textured draws: a texture could be
    // the color buffer of the pass, which the feedback handling above did not see.
    RenderTarget target = framebuffer->Target();
    if (motion_texture != nil) {
        target.motion = motion_texture;
        target.motion_clear = motion_clear;
    }
    bool in_color_pass = false;
    const auto& tex_config = regs.texturing.main_config;
    const bool textured = tex_config.texture0_enable || tex_config.texture1_enable ||
                          tex_config.texture2_enable;
    if (const RenderTarget* active = scheduler.ActiveTarget();
        active != nullptr && !shadow_rendering && !textured && target.color == nil &&
        target.depth != nil &&
        active->color != nil && active->depth == target.depth &&
        active->depth_level == target.depth_level && active->has_stencil == target.has_stencil &&
        active->width == target.width && active->height == target.height) {
        target = *active;
        in_color_pass = true;
    }

    PipelineKey key;
    DepthStencilKey ds_key;
    SyncFixedState(*framebuffer, PipelineCache::HashOf(fragment), key, ds_key);
    if (in_color_pass) {
        key.color_format = static_cast<u32>(target.color.pixelFormat);
        key.write_mask = static_cast<u8>(MTLColorWriteMaskNone);
        key.blend_enable = 0;
    }
    key.samples = target.samples > 1 ? static_cast<u8>(target.samples) : 0;
    // The pipeline declares the pass's motion attachment, written only by the shaders that have
    // the output (and the pass decides the same way the shader was chosen).
    if (scheduler.PassHasMotion(target)) {
        key.motion = motion_output != 0 && !in_color_pass ? (motion_output == 3 ? 3 : 1) : 2;
        const RenderTarget* active = scheduler.ActiveTarget();
        id<MTLTexture> pass_motion =
            target.motion != nil ? target.motion : (active != nullptr ? active->motion : nil);
        key.motion_wide = pass_motion != nil &&
                          pass_motion.pixelFormat == MTLPixelFormatRGBA16Float;
    } else {
        key.motion = 0;
    }
    key.vs_hash = PipelineCache::HashOf(vertex);

    // A draw that writes no color (stencil shadow volumes, depth pre-passes) needs its fragment
    // function only to discard pixels or to output the depth. Otherwise it is drawn without one:
    // the PICA keeps the lighting and texturing state of the draws before, and the GPU ran all of
    // it for every covered pixel only to throw the color away.
    PixelTraits traits{};
    traits.depth_stencil_only =
        !shadow_rendering &&
        (key.write_mask == static_cast<u8>(MTLColorWriteMaskNone) ||
         key.color_format == static_cast<u32>(MTLPixelFormatInvalid));
    traits.writes_depth = has_depth && !shadow_rendering && !vertex_depth;
    traits.conservative_depth = traits.writes_depth && conservative_depth;
    traits.alpha_test =
        output_merger.alpha_test.enable.Value() != 0 &&
        output_merger.alpha_test.func.Value() != Pica::FramebufferRegs::CompareFunc::Always;
    // Only while the log is written: its result is nowhere else, and its switch is greyed out
    // without the log, while parts of the picture went on disappearing.
    if (GetQualityOptions().cost_probe && StatisticsEnabled() && !shadow_rendering &&
        CostProbeSkips(PipelineCache::HashOf(fragment), traits.alpha_test, key.blend_enable != 0,
                       regs.lighting.disable == 0)) {
        return true;
    }
    // Only the test that keeps the pixels outside the box is done in the fragment shader.
    const bool optimize = GetQualityOptions().draw_optimizations;
    traits.scissor_test =
        optimize ? regs.rasterizer.scissor_test.mode.Value() ==
                       Pica::RasterizerRegs::ScissorMode::Exclude
                 : regs.rasterizer.scissor_test.mode.Value() !=
                       Pica::RasterizerRegs::ScissorMode::Disabled;
    traits.lit = regs.lighting.disable.Value() == 0;
    traits.blended = key.blend_enable != 0;
    traits.blend_dropped = output_merger.alphablend_enable != 0 && key.blend_enable == 0;
    {
        const auto& texturing = regs.texturing;
        const auto& main = texturing.main_config;
        traits.textures = static_cast<u8>(main.texture0_enable + main.texture1_enable +
                                          main.texture2_enable);
        traits.proctex = main.texture3_enable != 0;
        const auto type0 = texturing.texture0.type.Value();
        traits.cube_map = main.texture0_enable != 0 &&
                          type0 == Pica::TexturingRegs::TextureConfig::TextureCube;
        traits.projection = main.texture0_enable != 0 &&
                            type0 == Pica::TexturingRegs::TextureConfig::Projection2D;
        traits.fog = texturing.fog_mode.Value() != Pica::TexturingRegs::FogMode::None;
        traits.bump = traits.lit && regs.lighting.config0.bump_mode.Value() !=
                                        Pica::LightingRegs::LightingBumpMode::None;
        traits.lights = traits.lit ? static_cast<u8>(regs.lighting.max_light_index + 1) : 0;
    }
    traits.no_fragment = optimize && traits.depth_stencil_only && !traits.writes_depth &&
                         !traits.alpha_test && !traits.scissor_test;
    NotePixelTraits(traits);
    PipelineCache::ShaderHandle fragment_used = fragment;
    if (traits.no_fragment) {
        key.no_fragment = 1;
        key.fs_hash = 0;
        key.blend_enable = 0;
        fragment_used = nullptr;
        if (key.motion == 1 || key.motion == 3) {
            key.motion = 2; // Nothing writes the motion attachment without a fragment function
        }
    }
    // With async shader compilation a draw whose pipeline is still being built is skipped, but
    // small draws (fullscreen passes, UI quads) wait: skipping them is much more visible.
    const u32 draw_vertices =
        hw_draw ? regs.pipeline.num_vertices : static_cast<u32>(vertex_batch.size());
    if (GetQualityOptions().dump_shaders) {
        pipeline_cache.NoteShaderUse(vertex, fragment_used, draw_vertices);
    }
    id<MTLRenderPipelineState> pipeline =
        pipeline_cache.GetPipeline(key, vertex, fragment_used, draw_vertices <= 6);
    if (pipeline == nil) {
        Stats().skipped.fetch_add(1, std::memory_order_relaxed);
        // Only a hole in a target the size of a screen makes a frame worth holding back; shadow
        // maps and small off-screen textures are not seen as a flicker.
        const u32 native_width = framebuffer->Width() / std::max(framebuffer->Scale(), 1u);
        const u32 native_height = framebuffer->Height() / std::max(framebuffer->Scale(), 1u);
        if (has_color && native_width >= 240 && native_height >= 320) {
            NoteMissingDraw();
        }
        return true;
    }
    id<MTLDepthStencilState> depth_stencil = pipeline_cache.GetDepthStencilState(ds_key);

    // Upload the vertices before beginning rendering, as waiting on the stream buffer may
    // submit the current command buffer.
    u32 vertex_count = 0;
    u32 vertex_offset = 0;
    if (hw_draw) {
        UploadHardwareVertices(*hw_draw);
        vertex_count = hw_draw->vertex_count;
        if (pica.vs_setup.uniforms_dirty) {
            vs_pica_data.SetFromRegs(pica.vs_setup);
            pica.vs_setup.uniforms_dirty = false;
        }
    } else {
        vertex_count = static_cast<u32>(vertex_batch.size());
        const u32 vertex_size = vertex_count * static_cast<u32>(sizeof(HardwareVertex));
        const auto [vertex_data, offset, _] = vertex_buffer.Map(vertex_size, 16);
        std::memcpy(vertex_data, vertex_batch.data(), vertex_size);
        vertex_buffer.Commit(vertex_size);
        vertex_offset = offset;
    }
    // Fingerprints for frame generation (EndOverlayFrame), with the vertex data uploaded.
    u64 data_hash = 0;
    if (GetQualityOptions().frame_generation > 0 && has_color) {
        const u8* data = hw_draw != nullptr ? hw_draw->data
                                            : reinterpret_cast<const u8*>(vertex_batch.data());
        const std::size_t bytes = hw_draw != nullptr
                                      ? hw_draw->data_bytes
                                      : vertex_batch.size() * sizeof(HardwareVertex);
        if (data != nullptr) {
            data_hash = Common::ComputeHash64(data, bytes);
            NoteDrawFingerprint(framebuffer->Attachment(SurfaceType::Color), data_hash,
                                hw_draw != nullptr, overlay_draw);
        }
    }
    // The positions these vertices had in the frame before: the same draw (where its vertices
    // come from, and how many such draws came before it in the frame) with as many vertices.
    // Without one the vertices did not move.
    u32 previous_offset = 0;
    // The motion vertex shader reads them, whatever the pass then does with its output.
    const bool uses_previous = hw_draw == nullptr && (motion_output == 1 || motion_output == 3);
    if (uses_previous) {
        const auto& attributes = regs.pipeline.vertex_attributes;
        u64 draw_key = Common::HashCombine(
            static_cast<u64>(attributes.GetPhysicalBaseAddress()),
            static_cast<u64>(regs.pipeline.index_array.offset.Value()),
            static_cast<u64>(regs.pipeline.num_vertices),
            static_cast<u64>(regs.vs.main_offset.Value()), static_cast<u64>(vertex_count));
        draw_key = Common::HashCombine(draw_key, motion_draw_counts[draw_key]++);
        std::vector<Common::Vec4f>& now = motion_now[draw_key];
        now.resize(vertex_count);
        for (u32 i = 0; i < vertex_count; ++i) {
            now[i] = vertex_batch[i].position;
        }
        const auto before = motion_before.find(draw_key);
        const bool matched = before != motion_before.end() && before->second.size() == vertex_count;
        (matched ? motion_matched : motion_unmatched)++;
        // Still: the same positions as in the frame before (FrameStill).
        const bool same = matched && std::memcmp(before->second.data(), now.data(),
                                                 vertex_count * sizeof(Common::Vec4f)) == 0;
        (same ? frame_still_draws : frame_moved_draws)++;
        const std::vector<Common::Vec4f>& source = matched ? before->second : now;
        const u32 size = vertex_count * static_cast<u32>(sizeof(Common::Vec4f));
        const auto [previous_data, offset, _] = vertex_buffer.Map(size, 16);
        std::memcpy(previous_data, source.data(), size);
        vertex_buffer.Commit(size);
        previous_offset = offset;
    }
    // A hardware vertex shader draw keeps the clip positions of its vertices on the GPU, one
    // float4 per PICA vertex index of the draw, and reads those of the same draw of the frame
    // before (MSL::VSHardwareMotion). The buffers are bound whenever the program has the motion
    // outputs; with no flags it reads and writes nothing.
    Pica::Shader::Generator::MSL::VSHardwareMotion hw_motion{};
    // A layer found over nearly the whole picture keeps writing its positions: they are measured
    // again each frame (its pixels keep the motion behind them all the same).
    const bool hw_covering_layer = hw_draw != nullptr && covering_layer;
    const bool hw_layer = motion_output == 3 || hw_covering_layer;
    // The in-between picture moves every draw it can, also those without motion of their own.
    const bool redraw = (GetQualityOptions().redraw_preview || GetQualityOptions().redraw_frames) &&
                        !shadow_rendering;
    if (hw_draw != nullptr && hw_draw->motion &&
        (motion_output == 1 || motion_output == 3 || hw_covering_layer || redraw)) {
        using namespace Pica::Shader::Generator::MSL;
        const u32 count =
            hw_draw->vertex_info.vs_input_index_max - hw_draw->vertex_info.vs_input_index_min + 1;
        if (hw_motion_buffer == nil) {
            if (hw_motion_capacity == 0) {
                hw_motion_capacity = 256 * 1024; // 4 MiB a slot
            }
            hw_motion_buffer = [vertex_buffer.Handle().device
                newBufferWithLength:static_cast<NSUInteger>(hw_motion_capacity) * 3 * 16
                            options:MTLResourceStorageModePrivate |
                                    MTLResourceHazardTrackingModeUntracked];
            hw_motion_now.clear();
            hw_motion_before.clear();
            hw_uniforms_now.clear();
            hw_uniforms_before.clear();
            hw_uniforms_expected.clear();
            hw_motion_draws.clear();
            hw_motion_bases.clear();
            hw_motion_used = 0;
        }
        if (hw_motion_buffer != nil) {
            u64 draw_key = HardwareMotionBaseKey(count);
            const u32 ordinal = motion_draw_counts[draw_key]++;
            const u64 base_key = draw_key; ///< Without the count
            // The only draw of its kind in this frame so far and in the frame before: it cannot
            // have taken the positions of another one.
            const auto drawn_before = motion_draw_counts_before.find(draw_key);
            const bool only_one = ordinal == 0 && drawn_before != motion_draw_counts_before.end() &&
                                  drawn_before->second == 1;
            // Layers over the picture also by the texture they show: of the sprites a game writes
            // into one buffer each frame (a fairy's body, wings and glow; ripples), one that is the
            // only one with its texture is the same sprite as in the frame before, even when it
            // is not the only one of its kind (the ripples all show the same texture).
            u64 textured_key = 0;
            bool only_one_textured = false;
            if (hw_layer) {
                const u64 textured_base = Common::HashCombine(
                    0x4A14'D000'0000'0000ULL, draw_key,
                    static_cast<u64>(regs.texturing.texture0.address.Value()));
                const u32 textured_ordinal = motion_draw_counts[textured_base]++;
                const auto textured_before = motion_draw_counts_before.find(textured_base);
                only_one_textured = textured_ordinal == 0 &&
                                    textured_before != motion_draw_counts_before.end() &&
                                    textured_before->second == 1;
                textured_key = Common::HashCombine(textured_base, textured_ordinal);
            }
            draw_key = Common::HashCombine(draw_key, ordinal);
            // The same draw with its vertices somewhere else: a mesh whose vertices the game
            // writes anew each frame into one of two buffers (a character posed on the CPU) has
            // another address every frame, and without its positions it had no motion (a ghost
            // of it in the made frames). Only for meshes: sprites and particles share their
            // index lists, and one would take another's positions.
            u64 moved_key = 0;
            if (count >= 64) {
                moved_key = Common::HashCombine(
                    0x4A13'D000'0000'0000ULL,
                    static_cast<u64>(regs.pipeline.index_array.offset.Value()),
                    static_cast<u64>(regs.pipeline.num_vertices),
                    static_cast<u64>(regs.vs.main_offset.Value()), static_cast<u64>(count));
                moved_key = Common::HashCombine(moved_key, motion_moved_counts[moved_key]++);
            }
            hw_motion.count = count;
            auto before = hw_motion_before.find(draw_key);
            bool matched = before != hw_motion_before.end() && before->second.count == count;
            bool unsure = false; ///< One of several, and none of those before clearly fits
            u32 from = MotionTwins::NONE; ///< Which draw of the frame before it is (uniforms)
            const auto& uniforms_now = vs_pica_data.f;
            if (drawn_before != motion_draw_counts_before.end() &&
                (drawn_before->second > 1 || ordinal > 0)) {
                // A mesh drawn several times: by where each of them should be by now, not by the
                // order they are drawn in (MotionTwins).
                if (matched && before->second.uniforms < hw_uniforms_before.size() &&
                    motion_unique_distances.size() < 8192) {
                    motion_unique_distances.push_back(UniformDistance(
                        uniforms_now, hw_uniforms_before[before->second.uniforms]));
                }
                twin_candidates.clear();
                twin_ranges.clear();
                // As many places before and after its own as there may be of them out of view.
                constexpr u32 MOST_AWAY = 48;
                const u32 first = ordinal > MOST_AWAY ? ordinal - MOST_AWAY : 0;
                const u32 last = std::min(drawn_before->second, ordinal + MOST_AWAY + 1);
                for (u32 other = first; other < last; ++other) {
                    const auto it = hw_motion_before.find(
                        Common::HashCombine(base_key, static_cast<u64>(other)));
                    if (it == hw_motion_before.end() || it->second.count != count ||
                        it->second.uniforms >= hw_uniforms_before.size() ||
                        it->second.uniforms >= hw_uniforms_expected.size()) {
                        continue;
                    }
                    twin_candidates.push_back({&hw_uniforms_before[it->second.uniforms],
                                               &hw_uniforms_expected[it->second.uniforms],
                                               it->second.taken});
                    twin_ranges.push_back(it);
                }
                const MotionTwins::Choice choice =
                    MotionTwins::Choose(uniforms_now, twin_candidates, motion_camera_distance);
                hw_motion_twins++;
                if (choice.sure) {
                    hw_motion_reordered += twin_ranges[choice.index] != before ? 1 : 0;
                    before = twin_ranges[choice.index];
                    matched = true;
                    from = before->second.uniforms;
                } else {
                    // New in this frame, or it cannot be told: the one in its place in the order,
                    // if that is still free, as a guess.
                    unsure = true;
                    hw_motion_unsure++;
                    matched = matched && !before->second.taken;
                }
                if (matched) {
                    before->second.taken = true;
                }
            } else if (matched) {
                from = before->second.uniforms;
            }
            if (!matched && moved_key != 0) {
                before = hw_motion_before.find(moved_key);
                matched = before != hw_motion_before.end() && before->second.count == count;
                hw_motion_moved += matched ? 1 : 0;
            }
            (matched ? hw_motion_matched : hw_motion_unmatched)++;
            // One of several that cannot be told, or none before it (new in this frame): its
            // motion is a guess, so temporal anti-aliasing takes it from this frame, and frame
            // generation shows the real frame where it does not fit (VS_MOTION_UNSURE).
            if (unsure || !matched) {
                hw_motion.flags |= VS_MOTION_UNSURE;
            }
            // The camera's motion: draws that cannot have taken another's positions.
            if (matched && only_one && before->second.uniforms < hw_uniforms_before.size() &&
                motion_unique_distances.size() < 8192) {
                motion_unique_distances.push_back(
                    UniformDistance(uniforms_now, hw_uniforms_before[before->second.uniforms]));
            }
            // Still: the same vertex data and uniforms as the draw of the frame before, so the
            // same positions (FrameStill).
            const bool same =
                matched && data_hash != 0 && before->second.data_hash == data_hash &&
                before->second.uniforms < hw_uniforms_before.size() &&
                std::memcmp(hw_uniforms_before[before->second.uniforms].data(),
                            uniforms_now.data(), sizeof(uniforms_now)) == 0;
            (same ? frame_still_draws : frame_moved_draws)++;
            if (matched) {
                hw_motion.read_offset = before->second.offset;
                hw_motion.flags |= VS_MOTION_READ;
                // A layer over the picture whose vertices the game wrote anew (ripples, sparks,
                // glows: effects it often sorts by distance each frame) may have taken the
                // positions of another one, and its own motion would be a block of wrong motion
                // over the surface behind it. It keeps that surface's motion instead. Meshes
                // placed by their uniforms keep the same vertex data and their own motion, and
                // so does a draw with no others of its kind (a fairy facing the camera, whose
                // vertices are written anew each frame: with the motion behind it, it was drawn
                // twice in the made frames).
                if (motion_output == 3 && data_hash != 0 && !only_one &&
                    before->second.data_hash != data_hash) {
                    const auto textured = only_one_textured
                                              ? hw_motion_before.find(textured_key)
                                              : hw_motion_before.end();
                    if (textured != hw_motion_before.end() && textured->second.count == count) {
                        // The only one with its texture: that one's positions.
                        hw_motion.read_offset = textured->second.offset;
                        hw_motion_textured++;
                    } else {
                        hw_motion.flags |= VS_MOTION_NONE;
                        hw_motion_rewritten++;
                    }
                }
            }
            if (hw_motion_used + count <= hw_motion_capacity) {
                const u32 offset =
                    static_cast<u32>(motion_frame % 3) * hw_motion_capacity + hw_motion_used;
                hw_motion_used += count;
                const u32 uniforms_index = static_cast<u32>(hw_uniforms_now.size());
                hw_uniforms_now.push_back(uniforms_now);
                hw_motion_draws.push_back({.from = from});
                hw_motion_bases.push_back(base_key);
                hw_motion_now[draw_key] = {offset, count, data_hash, uniforms_index};
                if (moved_key != 0) {
                    hw_motion_now[moved_key] = {offset, count, data_hash, uniforms_index};
                }
                if (textured_key != 0) {
                    hw_motion_now[textured_key] = {offset, count, data_hash, uniforms_index};
                }
                hw_motion.write_offset = offset;
                hw_motion.flags |= VS_MOTION_WRITE;
                // Few vertices (a quad, a strip): the indices of the draw's range are all its
                // own, none left from another draw in this slot.
                if (hw_layer && count <= 64 && layer_probes.size() < 1024) {
                    layer_probes.push_back({offset, count});
                    layer_probe_keys.push_back(draw_key);
                }
            } else {
                hw_motion_full = true;
            }
        }
    }

    // The scissor rectangle of a placement of the viewport: its part of the render area. The
    // PICA scissor test keeping the pixels inside the box is the GPU's own scissor rectangle (the
    // fragment shaders leave it out, see MetalFSConfig::hardware_scissor). A discard in the
    // fragment shader kept the GPU from skipping hidden pixels.
    const bool hardware_scissor =
        GetQualityOptions().draw_optimizations &&
        regs.rasterizer.scissor_test.mode.Value() == Pica::RasterizerRegs::ScissorMode::Include;
    const auto clip = [&](const Common::Rectangle<u32>& rect) -> std::optional<MTLScissorRect> {
        u32 x = std::min(rect.left, target.width);
        u32 y = std::min(rect.bottom, target.height);
        u32 w = std::min(rect.GetWidth(), target.width - x);
        u32 h = std::min(rect.GetHeight(), target.height - y);
        if (hardware_scissor) {
            const s64 x1 = std::max<s64>(x, fs_data.scissor_x1);
            const s64 y1 = std::max<s64>(y, fs_data.scissor_y1);
            const s64 x2 = std::min<s64>(static_cast<s64>(x) + w, fs_data.scissor_x2);
            const s64 y2 = std::min<s64>(static_cast<s64>(y) + h, fs_data.scissor_y2);
            if (x2 <= x1 || y2 <= y1) {
                return std::nullopt;
            }
            x = static_cast<u32>(x1);
            y = static_cast<u32>(y1);
            w = static_cast<u32>(x2 - x1);
            h = static_cast<u32>(y2 - y1);
        }
        if (w == 0 || h == 0) {
            return std::nullopt;
        }
        return MTLScissorRect{x, y, w, h};
    };
    // The PICA's viewport wraps around (FramebufferHelper::Placements): a viewport reaching past
    // the coordinate range lands on the framebuffer again from the other side. The draw is made
    // once for every placement that reaches the render area, nearly always one. The first is
    // the one the motion and jitter work with.
    boost::container::small_vector<std::pair<VideoCore::ViewportInfo, MTLScissorRect>, 4>
        placements;
    for (const auto& placement : fb_helper.Placements()) {
        if (const auto scissor = clip(placement.draw_rect)) {
            placements.emplace_back(placement.viewport, *scissor);
        }
    }
    if (placements.empty()) {
        return true;
    }

    // The pass only gets the motion attachment when the pipeline was made with it.
    if (key.motion == 0) {
        target.motion = nil;
    }
    id<MTLRenderCommandEncoder> encoder = scheduler.BeginRendering(target);
    {
        // The pass and the pipeline must agree on the attachments. They are decided the same way,
        // but uploading the vertices can submit the command buffer and end the pass, and the one
        // begun again may decide otherwise (partial clears at its start): that draw is left out.
        const RenderTarget* active = scheduler.ActiveTarget();
        const bool pass_motion = active != nullptr && active->motion != nil;
        if (pass_motion != (key.motion != 0)) {
            Stats().skipped.fetch_add(1, std::memory_order_relaxed);
            if (has_color && framebuffer->Width() / std::max(framebuffer->Scale(), 1u) >= 240 &&
                framebuffer->Height() / std::max(framebuffer->Scale(), 1u) >= 320) {
                NoteMissingDraw();
            }
            return true;
        }
    }
    if ((motion_clear || capture_hud) && motion_texture != nil &&
        scheduler.ActiveTarget() != nullptr && scheduler.ActiveTarget()->motion == motion_texture) {
        auto& entry = motion_textures[(__bridge void*)framebuffer->Attachment(SurfaceType::Color)];
        if (motion_clear) {
            entry.cleared_frame = motion_frame;
            entry.background_frame = ~0ULL;
        }
        if (capture_hud) {
            entry.background_frame = motion_frame;
        }
    }
    if (scheduler.EncoderGeneration() != bound_generation) {
        bound_generation = scheduler.EncoderGeneration();
        encoder_cache = {};
        [encoder setFragmentBuffer:texture_lf_buffer.Handle()
                            offset:0
                           atIndex:MSL::FS_BUFFER_LUT_LF];
        [encoder setFragmentBuffer:texture_buffer.Handle() offset:0 atIndex:MSL::FS_BUFFER_LUT_RG];
        [encoder setFragmentBuffer:texture_buffer.Handle()
                            offset:0
                           atIndex:MSL::FS_BUFFER_LUT_RGBA];
        [encoder setVertexBuffer:vertex_buffer.Handle()
                          offset:0
                         atIndex:MSL::VS_BUFFER_VERTEX_BASE];
        if (lut_texture != nil) {
            [encoder setFragmentTexture:lut_texture atIndex:MSL::FS_TEXTURE_LIGHTING_LUT];
        }
    }

    // Only send what changed since the previous draw on this encoder.
    EncoderCache& cache = encoder_cache;
    if (pipeline != cache.pipeline) {
        [encoder setRenderPipelineState:pipeline];
        cache.pipeline = pipeline;
    }
    if (depth_stencil != cache.depth_stencil) {
        [encoder setDepthStencilState:depth_stencil];
        cache.depth_stencil = depth_stencil;
    }
    const MTLWinding winding = PicaToMTL::FrontFace(regs.rasterizer.cull_mode);
    const MTLCullMode cull = PicaToMTL::CullMode(regs.rasterizer.cull_mode, fb_regs.IsFlipped());
    const u32 stencil_reference = output_merger.stencil_test.reference_value;
    const auto blend_color = PicaToMTL::ColorRGBA8(output_merger.blend_const.raw);
    const std::array<f32, 4> blend_color_array{blend_color.x, blend_color.y, blend_color.z,
                                               blend_color.w};
    const auto& viewport = placements[0].first;
    const MTLViewport mtl_viewport{
        .originX = static_cast<double>(viewport.x),
        .originY = static_cast<double>(viewport.y),
        .width = static_cast<double>(viewport.width),
        .height = static_cast<double>(viewport.height),
        .znear = 0.0,
        .zfar = 1.0,
    };
    const MTLScissorRect mtl_scissor = placements[0].second;
    if (!cache.state_valid || winding != cache.winding) {
        [encoder setFrontFacingWinding:winding];
        cache.winding = winding;
    }
    if (!cache.state_valid || cull != cache.cull) {
        [encoder setCullMode:cull];
        cache.cull = cull;
    }
    if (!cache.state_valid || stencil_reference != cache.stencil_reference) {
        [encoder setStencilReferenceValue:stencil_reference];
        cache.stencil_reference = stencil_reference;
    }
    if (!cache.state_valid || blend_color_array != cache.blend_color) {
        [encoder setBlendColorRed:blend_color.x
                            green:blend_color.y
                             blue:blend_color.z
                            alpha:blend_color.w];
        cache.blend_color = blend_color_array;
    }
    if (!cache.state_valid || std::memcmp(&mtl_viewport, &cache.viewport, sizeof(MTLViewport))) {
        [encoder setViewport:mtl_viewport];
        cache.viewport = mtl_viewport;
    }
    if (!cache.state_valid || std::memcmp(&mtl_scissor, &cache.scissor, sizeof(MTLScissorRect))) {
        [encoder setScissorRect:mtl_scissor];
        cache.scissor = mtl_scissor;
    }
    cache.state_valid = true;
    fs_data.blend_color = blend_color;

    // Depth mapped in the vertex shader: the depth is clamped instead of clipped, the clip
    // distances of the vertex shader keep the PICA clip volume. With the conservative W-buffer
    // depth the vertices go to their exact W-buffer depth (the fragment shader writes the depth).
    const bool depth_in_vs = vertex_depth || conservative_depth;
    // The temporal jitter in pixels of the render target, to normalized device coordinates (as
    // the motion vertex shader maps them back: half the viewport, y down the rows).
    const f32 half_width = static_cast<f32>(mtl_viewport.width * 0.5);
    const f32 half_height = static_cast<f32>(mtl_viewport.height * 0.5);
    const bool jittered = jitter && half_width > 0.0f && half_height > 0.0f;
    if (jittered) {
        jitter_viewport = {half_width * 2.0f, half_height * 2.0f};
    }
    const MSL::VSDepthData depth_data{
        .scale = depth_in_vs ? fs_data.depth_scale : 0.0f,
        .offset = depth_in_vs ? fs_data.depth_offset : 0.0f,
        .enabled = depth_in_vs ? 1u : 0u,
        .w_buffer = conservative_depth ? 1u : 0u,
        .jitter_x = jittered ? draw_jitter[0] / half_width : 0.0f,
        .jitter_y = jittered ? -draw_jitter[1] / half_height : 0.0f,
    };
    if (!cache.depth_valid || cache.depth.enabled != depth_data.enabled) {
        [encoder setDepthClipMode:depth_in_vs ? MTLDepthClipModeClamp : MTLDepthClipModeClip];
    }
    if (!cache.depth_valid ||
        std::memcmp(&depth_data, &cache.depth, sizeof(MSL::VSDepthData)) != 0) {
        [encoder setVertexBytes:&depth_data
                         length:sizeof(depth_data)
                        atIndex:MSL::VS_BUFFER_DEPTH];
        cache.depth = depth_data;
        cache.depth_valid = true;
    }

    // Uniforms are small enough to be pushed inline, but only when they changed.
    if (!cache.vs_uniforms_valid ||
        std::memcmp(&vs_data, cache.vs_uniforms.data(), sizeof(vs_data)) != 0) {
        [encoder setVertexBytes:&vs_data length:sizeof(vs_data) atIndex:MSL::VS_BUFFER_UNIFORMS];
        std::memcpy(cache.vs_uniforms.data(), &vs_data, sizeof(vs_data));
        cache.vs_uniforms_valid = true;
    }
    if (!cache.fs_uniforms_valid ||
        std::memcmp(&fs_data, cache.fs_uniforms.data(), sizeof(fs_data)) != 0) {
        [encoder setFragmentBytes:&fs_data length:sizeof(fs_data) atIndex:MSL::FS_BUFFER_UNIFORMS];
        std::memcpy(cache.fs_uniforms.data(), &fs_data, sizeof(fs_data));
        cache.fs_uniforms_valid = true;
    }
    vs_data_dirty = false;
    fs_data_dirty = false;

    for (u32 slot = 0; slot < texture_bindings.size(); slot++) {
        id<MTLTexture> texture = texture_bindings[slot].texture;
        if (texture != nil && texture != cache.textures[slot]) {
            [encoder setFragmentTexture:texture atIndex:slot];
            cache.textures[slot] = texture;
        }
    }
    const auto bind_sampler = [&](u32 texture_slot, u32 sampler_slot) {
        id<MTLSamplerState> sampler = texture_bindings[texture_slot].sampler;
        if (sampler != nil && sampler != cache.samplers[sampler_slot]) {
            [encoder setFragmentSamplerState:sampler atIndex:sampler_slot];
            cache.samplers[sampler_slot] = sampler;
        }
    };
    bind_sampler(MSL::FS_TEXTURE_0, MSL::FS_SAMPLER_0);
    bind_sampler(MSL::FS_TEXTURE_1, MSL::FS_SAMPLER_1);
    bind_sampler(MSL::FS_TEXTURE_2, MSL::FS_SAMPLER_2);
    if (shadow_rendering) {
        id<MTLTexture> shadow_buffer = framebuffer->ShadowBuffer();
        // Written by the shader, not through a multisampled pass (MSAA).
        scheduler.NoteWritten(shadow_buffer, "shadow rendering");
        scheduler.NoteShaderWrite(shadow_buffer);
        if (shadow_buffer != cache.shadow_buffer) {
            [encoder setFragmentTexture:shadow_buffer atIndex:MSL::FS_TEXTURE_SHADOW_BUFFER];
            cache.shadow_buffer = shadow_buffer;
        }
    }

    if (hw_draw) {
        [encoder setVertexBuffer:vertex_buffer.Handle()
                          offset:hw_draw->data_offset
                         atIndex:MSL::VS_BUFFER_VERTEX_DATA];
        [encoder setVertexBytes:&hw_draw->layout
                         length:sizeof(hw_draw->layout)
                        atIndex:MSL::VS_BUFFER_VERTEX_LAYOUT];
        if (!cache.pica_uniforms_valid ||
            std::memcmp(&vs_pica_data, cache.pica_uniforms.data(), sizeof(vs_pica_data)) != 0) {
            [encoder setVertexBytes:&vs_pica_data
                             length:sizeof(vs_pica_data)
                            atIndex:MSL::VS_BUFFER_PICA_UNIFORMS];
            std::memcpy(cache.pica_uniforms.data(), &vs_pica_data, sizeof(vs_pica_data));
            cache.pica_uniforms_valid = true;
        }
        if (hw_draw->motion) {
            hw_motion.viewport = {static_cast<f32>(mtl_viewport.width * 0.5),
                                  static_cast<f32>(mtl_viewport.height * 0.5),
                                  static_cast<f32>(mtl_viewport.originX + mtl_viewport.width * 0.5),
                                  static_cast<f32>(mtl_viewport.originY +
                                                   mtl_viewport.height * 0.5)};
            [encoder setVertexBytes:&hw_motion
                             length:sizeof(hw_motion)
                            atIndex:MSL::VS_BUFFER_MOTION_VIEWPORT];
            // Any buffer when there is none: without flags the shader does not touch it.
            [encoder setVertexBuffer:hw_motion_buffer != nil ? hw_motion_buffer
                                                             : vertex_buffer.Handle()
                              offset:0
                             atIndex:MSL::VS_BUFFER_MOTION_POSITIONS];
        }
    } else {
        [encoder setVertexBufferOffset:vertex_offset atIndex:MSL::VS_BUFFER_VERTEX_BASE];
        if (uses_previous) {
            [encoder setVertexBuffer:vertex_buffer.Handle()
                              offset:previous_offset
                             atIndex:MSL::VS_BUFFER_VERTEX_PREVIOUS];
            // Half the viewport's size and its center: the motion vertex shader turns the
            // positions of the frame before into pixels of the render target with it, and the
            // fragment shader takes the difference to its own pixel position.
            const std::array<f32, 4> motion_viewport{
                static_cast<f32>(mtl_viewport.width * 0.5),
                static_cast<f32>(mtl_viewport.height * 0.5),
                static_cast<f32>(mtl_viewport.originX + mtl_viewport.width * 0.5),
                static_cast<f32>(mtl_viewport.originY + mtl_viewport.height * 0.5)};
            [encoder setVertexBytes:motion_viewport.data()
                             length:sizeof(motion_viewport)
                            atIndex:MSL::VS_BUFFER_MOTION_VIEWPORT];
        }
    }
    if (hw_draw) {
        NoteHardwareDraw(hw_draw->direct ? 0 : (regs.lighting.disable.Value() == 0 ? 1 : 2),
                         hw_draw->direct ? regs.pipeline.num_vertices : hw_draw->vertex_count);
    }
    const auto draw = [&] {
        if (hw_draw && hw_draw->direct) {
            const MTLPrimitiveType primitive =
                hw_draw->strip ? MTLPrimitiveTypeTriangleStrip : MTLPrimitiveTypeTriangle;
            if (hw_draw->is_indexed) {
                [encoder
                    drawIndexedPrimitives:primitive
                               indexCount:regs.pipeline.num_vertices
                                indexType:MTLIndexTypeUInt16
                              indexBuffer:vertex_buffer.Handle()
                        indexBufferOffset:hw_draw->data_offset + hw_draw->layout.index_offset];
            } else {
                [encoder drawPrimitives:primitive
                            vertexStart:regs.pipeline.vertex_offset
                            vertexCount:regs.pipeline.num_vertices];
            }
        } else {
            [encoder drawPrimitives:MTLPrimitiveTypeTriangle
                        vertexStart:0
                        vertexCount:vertex_count];
        }
    };
    draw();
    if (redraw && redraw_draws.size() < 3000) {
        RedrawDraw& record = redraw_draws.emplace_back();
        record.color = framebuffer->Attachment(SurfaceType::Color);
        record.depth = framebuffer->Attachment(SurfaceType::Depth);
        record.depth_clears = record.depth != nil ? scheduler.DepthClears(record.depth) : 0;
        // Without the motion attachment, and its fragment shader without the outputs for it.
        record.key = key;
        record.key.motion = 0;
        record.key.motion_wide = 0;
        record.key.samples = 0;
        if (!traits.no_fragment) {
            record.fragment =
                pipeline_cache.UseFragmentShader(regs, user_config, has_color, has_depth, 0, false);
            record.key.fs_hash = PipelineCache::HashOf(record.fragment);
        }
        record.vertex = hw_draw ? hw_draw->vertex : pipeline_cache.TrivialVertexShader(false);
        record.key.vs_hash = PipelineCache::HashOf(record.vertex);
        record.depth_stencil = depth_stencil;
        record.winding = winding;
        record.cull = cull;
        record.stencil_reference = stencil_reference;
        record.blend_color = blend_color_array;
        record.viewport = mtl_viewport;
        record.scissor = mtl_scissor;
        record.depth_in_vs = depth_in_vs;
        record.depth_data = depth_data;
        record.depth_data.jitter_x = 0.0f;
        record.depth_data.jitter_y = 0.0f;
        record.vs_data = vs_data;
        record.fs_data = fs_data;
        for (u32 slot = 0; slot < texture_bindings.size(); slot++) {
            record.textures[slot] = texture_bindings[slot].texture;
            record.samplers[slot] = texture_bindings[slot].sampler;
        }
        record.vertex_offset = vertex_offset;
        record.vertex_count = vertex_count;
        if (hw_draw) {
            record.hardware = true;
            record.indexed = hw_draw->is_indexed;
            record.direct = hw_draw->direct;
            record.strip = hw_draw->strip;
            record.motion = hw_draw->motion;
            record.data_offset = hw_draw->data_offset;
            record.index_offset = hw_draw->layout.index_offset;
            record.num_vertices = regs.pipeline.num_vertices;
            record.first_vertex = regs.pipeline.vertex_offset;
            record.layout = hw_draw->layout;
            record.pica_data = vs_pica_data;
            record.hw_motion = hw_motion;
            record.hw_motion.viewport = {
                static_cast<f32>(mtl_viewport.width * 0.5),
                static_cast<f32>(mtl_viewport.height * 0.5),
                static_cast<f32>(mtl_viewport.originX + mtl_viewport.width * 0.5),
                static_cast<f32>(mtl_viewport.originY + mtl_viewport.height * 0.5)};
        }
    }
    // The other placements of a wrapped viewport: the same draw at another place.
    for (std::size_t i = 1; i < placements.size(); ++i) {
        const auto& [other, scissor] = placements[i];
        const MTLViewport other_viewport{
            .originX = static_cast<double>(other.x),
            .originY = static_cast<double>(other.y),
            .width = static_cast<double>(other.width),
            .height = static_cast<double>(other.height),
            .znear = 0.0,
            .zfar = 1.0,
        };
        [encoder setViewport:other_viewport];
        [encoder setScissorRect:scissor];
        cache.viewport = other_viewport;
        cache.scissor = scissor;
        // The motion shaders map the positions of the frame before with the viewport too.
        const std::array<f32, 4> motion_viewport{
            static_cast<f32>(other_viewport.width * 0.5),
            static_cast<f32>(other_viewport.height * 0.5),
            static_cast<f32>(other_viewport.originX + other_viewport.width * 0.5),
            static_cast<f32>(other_viewport.originY + other_viewport.height * 0.5)};
        if (hw_draw && hw_draw->motion) {
            hw_motion.viewport = {motion_viewport[0], motion_viewport[1], motion_viewport[2],
                                  motion_viewport[3]};
            [encoder setVertexBytes:&hw_motion
                             length:sizeof(hw_motion)
                            atIndex:MSL::VS_BUFFER_MOTION_VIEWPORT];
        } else if (!hw_draw && uses_previous) {
            [encoder setVertexBytes:motion_viewport.data()
                             length:sizeof(motion_viewport)
                            atIndex:MSL::VS_BUFFER_MOTION_VIEWPORT];
        }
        draw();
    }
    Stats().draws.fetch_add(1, std::memory_order_relaxed);
    scheduler.NoteDraw();
    return true;
}

void RasterizerMetal::SyncTextureUnits(const Framebuffer& framebuffer) {
    const auto pica_textures = regs.texturing.GetTextures();
    const auto texture0_type = regs.texturing.texture0.type.Value();

    // Take the fallback resources by value. Looking up a texture surface or sampler below may
    // create a new cache entry and grow the slot storage, which moves every entry and leaves
    // references to cache entries dangling.
    id<MTLTexture> null_texture = res_cache.GetSurface(VideoCore::NULL_SURFACE_ID).Texture();
    id<MTLTexture> null_storage = res_cache.GetSurface(VideoCore::NULL_SURFACE_ID).StorageTexture();
    id<MTLTexture> null_cube_texture =
        res_cache.GetSurface(VideoCore::NULL_SURFACE_CUBE_ID).Texture();
    id<MTLSamplerState> null_sampler = res_cache.GetSampler(VideoCore::NULL_SAMPLER_ID).Handle();
    id<MTLTexture> color_attachment = framebuffer.Attachment(SurfaceType::Color);

    // Alpha-tested draws (grass, leaves, fences, hair) sample without anisotropic filtering. They
    // are cut-outs: most of what anisotropic filtering samples extra lands on pixels the test
    // throws away, and on their hard edges it shows little. It is what makes them expensive where
    // they are seen at a grazing angle in layers: Dragon Quest VIII draws its ground grass as
    // about 20 alpha-tested layers over the whole ground, which took 10 ms a frame at 2x with
    // 16x anisotropic filtering.
    const auto& alpha_test = regs.framebuffer.output_merger.alpha_test;
    const bool cutout = alpha_test.enable != 0 &&
                        alpha_test.func.Value() != Pica::FramebufferRegs::CompareFunc::Always;
    const auto handle = [cutout](Sampler& sampler) {
        return cutout ? sampler.CutoutHandle() : sampler.Handle();
    };

    texture_bindings = {};
    samples_scene = false;
    samples_jittered = false;
    samples_rendered = false;

    const auto bind_2d = [&](u32 slot, const Pica::TexturingRegs::FullTextureConfig& texture) {
        if (!texture.enabled) {
            texture_bindings[slot] = {null_texture, null_sampler};
            return;
        }
        Surface& surface = res_cache.GetTextureSurface(texture);
        Sampler& sampler = res_cache.GetSampler(texture.config);
        id<MTLTexture> view = surface.Texture();
        if (view != nil) {
            for (const auto& target : scene_targets) {
                samples_scene |= target == view;
            }
            // A whole picture rendered before, the size of the one drawn into: the scene copied
            // into another color buffer (through a copy of its own, which is not the scene's).
            samples_scene |= color_attachment != nil &&
                             True(surface.flags & VideoCore::SurfaceFlagBits::RenderTarget) &&
                             view.width == color_attachment.width &&
                             view.height == color_attachment.height;
            // A picture drawn with the temporal jitter (this frame or the one before).
            for (std::size_t i = 0; i < jittered_now.size(); ++i) {
                samples_jittered |= (jittered_now[i] != nil && jittered_now[i] == view) ||
                                    (jittered_before[i] != nil && jittered_before[i] == view);
            }
            samples_rendered |= True(surface.flags & VideoCore::SurfaceFlagBits::RenderTarget);
        }
        if (view == nil) {
            view = null_texture;
        } else if (view == color_attachment) {
            // Sampling the render target being drawn to is undefined, sample a copy instead.
            view = surface.CopyTexture();
        }
        texture_bindings[slot] = {view, handle(sampler)};
    };

    switch (texture0_type) {
    case TextureType::Texture2D:
    case TextureType::Projection2D:
        bind_2d(MSL::FS_TEXTURE_0, pica_textures[0]);
        break;
    case TextureType::TextureCube:
        if (pica_textures[0].enabled) {
            BindTextureCube(pica_textures[0]);
        } else {
            texture_bindings[MSL::FS_TEXTURE_0] = {null_cube_texture, null_sampler};
        }
        break;
    case TextureType::Shadow2D:
        if (pica_textures[0].enabled) {
            Surface& surface = res_cache.GetTextureSurface(pica_textures[0]);
            surface.flags |= VideoCore::SurfaceFlagBits::ShadowSource;
            id<MTLTexture> storage = surface.StorageTexture();
            texture_bindings[MSL::FS_TEXTURE_0].texture = storage != nil ? storage : null_storage;
        } else {
            texture_bindings[MSL::FS_TEXTURE_0].texture = null_storage;
        }
        break;
    case TextureType::ShadowCube:
        if (pica_textures[0].enabled) {
            BindShadowCube(pica_textures[0], null_storage);
        } else {
            for (u32 face = 0; face < 6; face++) {
                texture_bindings[MSL::FS_TEXTURE_0 + face].texture = null_storage;
            }
        }
        break;
    default:
        break;
    }

    bind_2d(MSL::FS_TEXTURE_1, pica_textures[1]);
    bind_2d(MSL::FS_TEXTURE_2, pica_textures[2]);
}

void RasterizerMetal::BindShadowCube(const Pica::TexturingRegs::FullTextureConfig& texture,
                                     id<MTLTexture> null_storage) {
    using CubeFace = Pica::TexturingRegs::CubeFace;
    auto info = Pica::Texture::TextureInfo::FromPicaRegister(texture.config, texture.format);
    constexpr std::array faces = {
        CubeFace::PositiveX, CubeFace::NegativeX, CubeFace::PositiveY,
        CubeFace::NegativeY, CubeFace::PositiveZ, CubeFace::NegativeZ,
    };

    for (CubeFace face : faces) {
        const u32 binding = static_cast<u32>(face);
        info.physical_address = regs.texturing.GetCubePhysicalAddress(face);

        const VideoCore::SurfaceId surface_id = res_cache.GetTextureSurface(info);
        Surface& surface = res_cache.GetSurface(surface_id);
        surface.flags |= VideoCore::SurfaceFlagBits::ShadowSource;
        id<MTLTexture> storage = surface.StorageTexture();
        texture_bindings[MSL::FS_TEXTURE_0 + binding].texture =
            storage != nil ? storage : null_storage;
    }
}

void RasterizerMetal::BindTextureCube(const Pica::TexturingRegs::FullTextureConfig& texture) {
    using CubeFace = Pica::TexturingRegs::CubeFace;
    const VideoCore::TextureCubeConfig config = {
        .px = regs.texturing.GetCubePhysicalAddress(CubeFace::PositiveX),
        .nx = regs.texturing.GetCubePhysicalAddress(CubeFace::NegativeX),
        .py = regs.texturing.GetCubePhysicalAddress(CubeFace::PositiveY),
        .ny = regs.texturing.GetCubePhysicalAddress(CubeFace::NegativeY),
        .pz = regs.texturing.GetCubePhysicalAddress(CubeFace::PositiveZ),
        .nz = regs.texturing.GetCubePhysicalAddress(CubeFace::NegativeZ),
        .width = texture.config.width,
        .levels = texture.config.lod.max_level + 1,
        .format = texture.format,
    };

    Surface& surface = res_cache.GetTextureCube(config);
    Sampler& sampler = res_cache.GetSampler(texture.config);
    texture_bindings[MSL::FS_TEXTURE_0] = {surface.Texture(), sampler.Handle()};
}

void RasterizerMetal::SyncAndUploadLUTsLF() {
    using Pica::Shader::Generator::MSL::LIGHTING_LUT_ROW_BYTES;
    const bool rows = GetQualityOptions().lut_textures;
    // Lighting LUTs as rows of the texture view: a row in table order and one in signed order.
    const std::size_t max_size =
        (rows ? 2 * LIGHTING_LUT_ROW_BYTES : sizeof(Common::Vec2f) * 256) *
            Pica::LightingRegs::NumLightingSampler +
        sizeof(Common::Vec2f) * 128; // fog

    if (rows && lut_texture == nil) {
        id<MTLBuffer> handle = texture_lf_buffer.Handle();
        MTLTextureDescriptor* desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR16Float
                                                               width:256
                                                              height:std::min<NSUInteger>(
                                                                         handle.length /
                                                                             LIGHTING_LUT_ROW_BYTES,
                                                                         16384)
                                                           mipmapped:NO];
        desc.usage = MTLTextureUsageShaderRead;
        desc.resourceOptions = handle.resourceOptions;
        lut_texture = [handle newTextureWithDescriptor:desc
                                                offset:0
                                           bytesPerRow:LIGHTING_LUT_ROW_BYTES];
        if (lut_texture == nil) {
            LOG_ERROR(Render, "Unable to make the lighting LUT texture");
        }
    }

    if (!pica.lighting.lut_dirty && !pica.fog.lut_dirty) {
        return;
    }

    std::size_t bytes_used = 0;
    auto [buffer, offset, invalidate] = texture_lf_buffer.Map(
        max_size, rows ? LIGHTING_LUT_ROW_BYTES : sizeof(Common::Vec4f));

    if (invalidate) {
        pica.lighting.lut_dirty = pica.lighting.LutAllDirty;
        pica.fog.lut_dirty = true;
    }

    // With fast lighting the entries are half2, half the bytes for every lookup (the 3DS tables
    // are 12-bit values, half precision holds them almost exactly). See MetalFSConfig::half_luts.
    struct HalfPair {
        _Float16 value;
        _Float16 diff;
    };
    const bool half = GetQualityOptions().fast_lighting;
    const std::size_t entry_size = half ? sizeof(HalfPair) : sizeof(Common::Vec2f);
    const auto write = [&](std::size_t index, float value, float diff) {
        if (half) {
            reinterpret_cast<HalfPair*>(buffer + bytes_used)[index] = {
                static_cast<_Float16>(value), static_cast<_Float16>(diff)};
        } else {
            reinterpret_cast<Common::Vec2f*>(buffer + bytes_used)[index] = {value, diff};
        }
    };

    // Sync the lighting luts
    while (pica.lighting.lut_dirty) {
        u32 index = std::countr_zero(pica.lighting.lut_dirty);
        pica.lighting.lut_dirty &= ~(1 << index);

        const auto& source_lut = pica.lighting.luts[index];
        if (rows) {
            // Values only, the texture filtering blends neighbours: entry order, then signed order
            // (-128..-1 then 0..127).
            auto* values = reinterpret_cast<_Float16*>(buffer + bytes_used);
            for (u32 i = 0; i < 256; i++) {
                values[i] = static_cast<_Float16>(source_lut[i].ToFloat());
                values[256 + i] = static_cast<_Float16>(source_lut[(i + 128) % 256].ToFloat());
            }
            fs_data.lighting_lut_offset[index / 4][index % 4] =
                static_cast<int>((offset + bytes_used) / LIGHTING_LUT_ROW_BYTES);
            bytes_used += 2 * LIGHTING_LUT_ROW_BYTES;
            continue;
        }
        for (u32 i = 0; i < source_lut.size(); i++) {
            write(i, source_lut[i].ToFloat(), source_lut[i].DiffToFloat());
        }
        fs_data.lighting_lut_offset[index / 4][index % 4] =
            static_cast<int>((offset + bytes_used) / entry_size);
        bytes_used += source_lut.size() * entry_size;
    }

    // Sync the fog lut
    if (pica.fog.lut_dirty) {
        for (u32 i = 0; i < pica.fog.lut.size(); i++) {
            write(i, pica.fog.lut[i].ToFloat(), pica.fog.lut[i].DiffToFloat());
        }
        fs_data.fog_lut_offset = static_cast<int>((offset + bytes_used) / entry_size);
        bytes_used += pica.fog.lut.size() * entry_size;
        pica.fog.lut_dirty = false;
    }

    texture_lf_buffer.Commit(static_cast<u32>(bytes_used));
}

void RasterizerMetal::SyncAndUploadLUTs() {
    const auto& proctex = pica.proctex;
    constexpr std::size_t max_size =
        sizeof(Common::Vec2f) * 128 * 3 + // proctex: noise + color + alpha
        sizeof(Common::Vec4f) * 256 +     // proctex
        sizeof(Common::Vec4f) * 256;      // proctex diff

    if (!pica.proctex.table_dirty) {
        return;
    }

    std::size_t bytes_used = 0;
    auto [buffer, offset, invalidate] = texture_buffer.Map(max_size, sizeof(Common::Vec4f));

    if (invalidate) {
        pica.proctex.table_dirty = pica.proctex.TableAllDirty;
    }

    // helper function for SyncProcTexNoiseLUT/ColorMap/AlphaMap
    const auto sync_proctex_value_lut =
        [&](const std::array<Pica::PicaCore::ProcTex::ValueEntry, 128>& lut, int& lut_offset) {
            Common::Vec2f* new_data = reinterpret_cast<Common::Vec2f*>(buffer + bytes_used);
            for (u32 i = 0; i < lut.size(); i++) {
                new_data[i] = {lut[i].ToFloat(), lut[i].DiffToFloat()};
            }
            lut_offset = static_cast<int>((offset + bytes_used) / sizeof(Common::Vec2f));
            bytes_used += lut.size() * sizeof(Common::Vec2f);
        };

    if (pica.proctex.noise_lut_dirty) {
        sync_proctex_value_lut(proctex.noise_table, fs_data.proctex_noise_lut_offset);
    }
    if (pica.proctex.color_map_dirty) {
        sync_proctex_value_lut(proctex.color_map_table, fs_data.proctex_color_map_offset);
    }
    if (pica.proctex.alpha_map_dirty) {
        sync_proctex_value_lut(proctex.alpha_map_table, fs_data.proctex_alpha_map_offset);
    }

    // The float4 tables must be aligned to their element size since they share the buffer.
    bytes_used = Common::AlignUp(bytes_used, sizeof(Common::Vec4f));

    if (pica.proctex.color_lut_dirty) {
        Common::Vec4f* new_data = reinterpret_cast<Common::Vec4f*>(buffer + bytes_used);
        for (u32 i = 0; i < proctex.color_table.size(); i++) {
            new_data[i] = proctex.color_table[i].ToVector() / 255.0f;
        }
        fs_data.proctex_lut_offset =
            static_cast<int>((offset + bytes_used) / sizeof(Common::Vec4f));
        bytes_used += proctex.color_table.size() * sizeof(Common::Vec4f);
    }

    if (pica.proctex.color_diff_lut_dirty) {
        Common::Vec4f* new_data = reinterpret_cast<Common::Vec4f*>(buffer + bytes_used);
        for (u32 i = 0; i < proctex.color_diff_table.size(); i++) {
            new_data[i] = proctex.color_diff_table[i].ToVector() / 255.0f;
        }
        fs_data.proctex_diff_lut_offset =
            static_cast<int>((offset + bytes_used) / sizeof(Common::Vec4f));
        bytes_used += proctex.color_diff_table.size() * sizeof(Common::Vec4f);
    }

    pica.proctex.table_dirty = 0;
    texture_buffer.Commit(static_cast<u32>(bytes_used));
}

void RasterizerMetal::FlushAll() {
    const ReadbackReason reason{"flush all"};
    res_cache.FlushAll();
}

void RasterizerMetal::FlushRegion(PAddr addr, u32 size) {
    const ReadbackReason reason{size <= 8 ? "CPU access to GPU memory" : "memory transfer (GSP)"};
    res_cache.FlushRegion(addr, size, {}, /*local_depth_read=*/true);
}

void RasterizerMetal::InvalidateRegion(PAddr addr, u32 size) {
    const ReadbackReason reason{"CPU write to GPU memory"};
    res_cache.InvalidateRegion(addr, size);
}

void RasterizerMetal::FlushAndInvalidateRegion(PAddr addr, u32 size) {
    const ReadbackReason reason{"flush and invalidate"};
    res_cache.FlushRegion(addr, size);
    res_cache.InvalidateRegion(addr, size);
}

void RasterizerMetal::ClearAll(bool flush) {
    res_cache.ClearAll(flush);
}

void RasterizerMetal::NoteDrawFingerprint(id<MTLTexture> color, u64 data_hash, bool hardware,
                                          bool overlay) {
    // Where it is (the vertices, and with the hardware vertex shader the uniforms that place
    // them) and what it shows (the texture).
    u64 hash = data_hash;
    if (hardware) {
        const auto& f = pica.vs_setup.uniforms.f;
        hash = Common::HashCombine(hash, Common::ComputeHash64(f.data(), sizeof(f)));
    }
    hash = Common::HashCombine(hash, static_cast<u64>(regs.texturing.texture0.address.Value()));
    // Everything drawn into each color buffer this frame: a text box may be drawn into a texture
    // of its own and then pasted over the picture with the same quad every frame.
    u64& drawn = target_fingerprints[(__bridge void*)color];
    drawn = Common::HashCombine(drawn, hash);
    if (!overlay) {
        return;
    }
    bool scene = false;
    for (const auto& target : scene_targets) {
        scene |= target != nil && target == color;
    }
    if (!scene) {
        return;
    }
    // What was drawn into the texture it shows, this frame.
    id<MTLTexture> shown = texture_bindings[MSL::FS_TEXTURE_0].texture;
    if (shown != nil) {
        const auto it = target_fingerprints.find((__bridge void*)shown);
        if (it != target_fingerprints.end()) {
            hash = Common::HashCombine(hash, it->second);
        }
    }
    // The same draw in the frames before: what it shows, in which color buffer, and how many
    // such draws came before it (more letters of a text box do not shift the others).
    u64 key = Common::HashCombine(static_cast<u64>(regs.texturing.texture0.address.Value()),
                                  reinterpret_cast<u64>((__bridge void*)color));
    key = Common::HashCombine(key, overlay_draw_counts[key]++);
    OverlayDraw& draw = overlay_draws[key];
    const bool changed = !draw.seen || draw.hash != hash;
    draw.seen = true;
    draw.hash = hash;
    draw.last_frame = overlay_frame;
    draw.history = (draw.history << 1) | (changed ? 1u : 0u);
    draw.appearances = std::min(draw.appearances + 1, 1000u);
    draw.stable_streak = changed ? 0 : draw.stable_streak + 1;
    // A draw that changed in most of its last 32 frames (about a second at 30 FPS) is an
    // animation (a minimap, a compass turning with the camera); half a second unchanged and it
    // counts again. The letters of a text box are draws of their own that change once, when they
    // appear, and a menu fades in for less. It took three seconds of change in every frame
    // before: a HUD animated at an uneven rate (one unchanged frame started the count over) was
    // learned only after 7 seconds whenever a new area brought new draws, with no frames made in
    // between.
    constexpr u32 WINDOW = 32;
    constexpr int ANIMATED_CHANGES = 24;
    constexpr u32 STILL_FRAMES = 15;
    if (draw.appearances >= WINDOW && std::popcount(draw.history) >= ANIMATED_CHANGES) {
        draw.animated = true;
    } else if (draw.stable_streak >= STILL_FRAMES) {
        draw.animated = false;
    }
    if (draw.animated) {
        return;
    }
    overlay_hash = Common::HashCombine(overlay_hash, Common::HashCombine(key, hash));
}

id<MTLTexture> RasterizerMetal::MotionTextureFor(id<MTLTexture> color, bool& clear) {
    MotionTexture& entry = motion_textures[(__bridge void*)color];
    // The fourth channel carries the match confidence, even with game depth off.
    // Keep the narrow format for 60-to-120 when neither depth nor TAA needs it.
    const auto& options = GetQualityOptions();
    const bool wide = options.frame_generation_depth || options.temporal_aa ||
                      (frame_generation_mask && options.game_motion);
    const MTLPixelFormat format = wide ? MTLPixelFormatRGBA16Float : MTLPixelFormatRG16Float;
    if (entry.texture == nil || entry.texture.width != color.width ||
        entry.texture.height != color.height || entry.texture.pixelFormat != format) {
        MTLTextureDescriptor* desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                               width:color.width
                                                              height:color.height
                                                           mipmapped:NO];
        desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        desc.storageMode = MTLStorageModePrivate;
        entry.texture = [color.device newTextureWithDescriptor:desc];
        entry.cleared_frame = ~0ULL;
    }
    clear = entry.cleared_frame != motion_frame;
    return entry.texture;
}

bool RasterizerMetal::EndOverlayFrame() {
    // The screens are shown again without a new frame (a 30 FPS game, every other refresh):
    // nothing changed, and this frame is not over yet.
    if (draws_this_frame == 0) {
        return false;
    }
    draws_this_frame = 0;
    // The next temporal jitter: the Halton (2, 3) sequence over 8 frames, centered on the pixel.
    // Only after a frame that drew the top screen's 3D (or, while its color buffer is not known,
    // any 3D): a frame that only drew the bottom screen keeps the jitter, so the picture and the
    // jitter it was drawn with stay together.
    const bool known_target = TopSourceKnown();
    bool any_scene = false;
    for (const auto& target : scene_targets) {
        any_scene |= target != nil;
    }
    const bool new_picture = known_target ? drew_jitter_target : any_scene;
    drew_jitter_target = false;
    jittered_before = jittered_now;
    jittered_now = {};
    if (known_target && new_picture && ++jitter_stats_frames >= 600) {
        const auto& top = jitter_stats[0];
        const auto& other = jitter_stats[1];
        std::string sizes;
        for (const auto& size : jitter_other_sizes) {
            if (size[0] != 0) {
                sizes += fmt::format(" {}x{}", size[0], size[1]);
            }
        }
        LOG_INFO(Render,
                 "Temporal jitter over {} pictures: the top screen's buffer {} draws ({} jittered, "
                 "{} with depth, {} pasting a rendered picture, {} of them one with the jitter); "
                 "other buffers {} draws ({} jittered, {} with depth, {} pasting, {} of jittered "
                 "ones), jittered ones:{}; draws that took the jitter of their depth buffer: {} "
                 "drawing only depth, {} pasting a jittered picture, {} after the jitter moved on "
                 "(picture copied out midway), {} other; left without it in a viewport of the "
                 "bottom screen: {} into the top screen's buffer, {} into others; pictures over a "
                 "depth buffer the game does not clear: {} started it over, {} kept its jitter",
                 jitter_stats_frames, top.draws, top.jittered, top.depth, top.pastes,
                 top.pastes_of_jittered, other.draws, other.jittered, other.depth, other.pastes,
                 other.pastes_of_jittered, sizes.empty() ? " none" : sizes, depth_jitter_fixes[0],
                 depth_jitter_fixes[1], depth_jitter_fixes[2], depth_jitter_fixes[3],
                 top.bottom_viewport, other.bottom_viewport, depth_jitter_uncleared[0],
                 depth_jitter_uncleared[1]);
        jitter_stats = {};
        depth_jitter_fixes = {};
        depth_jitter_uncleared = {};
        jitter_other_sizes = {};
        jitter_stats_frames = 0;
    }
    // With the top screen's color buffer known, a picture ends when it is copied out (EndPicture
    // from SnapshotDepth), not at the refresh: a game at 30 FPS may spread a picture's draws over
    // two refreshes, and half of it was drawn with another jitter (Dragon Quest VIII trembled at
    // any share of the jitter).
    if (new_picture && !known_target) {
        EndPicture();
    }
    if (!GetQualityOptions().temporal_jitter) {
        temporal_jitter = {0.0f, 0.0f};
    }
    // Nothing of the 3D picture moved (FrameStill).
    frame_still = frame_still_draws > 0 && frame_moved_draws == 0;
    frame_still_draws = frame_moved_draws = 0;
    // The game's motion vectors: this frame's positions are the next one's frame before. With
    // the top screen's color buffer known, a frame of them ends when its picture is copied out
    // (SnapshotDepth): a game at 30 FPS may spread a picture's draws over two refreshes, and its
    // second half was matched to its first (wrong motion where nothing moved, and temporal
    // anti-aliasing threw its history away there: Dragon Quest VIII's edges flickered). At the
    // refresh while it is not known, or when no picture was copied out for a few refreshes.
    const bool motion_target_known = TopSourceKnown();
    if (!motion_target_known || ++refreshes_without_motion_end > 3) {
        EndMotionFrame();
    }
    const bool changed = overlay_hash != overlay_hash_before;
    overlay_hash_before = overlay_hash;
    overlay_hash = 0;
    target_fingerprints.clear();
    scene_targets_before = scene_targets;
    scene_targets.fill(nil);
    overlay_draw_counts.clear();
    overlay_frame++;
    if (overlay_frame % 300 == 0) {
        // Draws not seen for a while (another scene), and how many are left out as animations.
        u32 animated = 0;
        for (auto it = overlay_draws.begin(); it != overlay_draws.end();) {
            if (it->second.last_frame + 300 < overlay_frame) {
                it = overlay_draws.erase(it);
                continue;
            }
            animated += it->second.animated ? 1 : 0;
            ++it;
        }
        if (animated != overlay_animated_logged) {
            LOG_INFO(Render,
                     "Frame generation: {} 2D draws over the picture change in every frame "
                     "(animations), left out of the check for text boxes and menus",
                     animated);
            overlay_animated_logged = animated;
        }
    }
    return changed;
}

bool RasterizerMetal::CostProbeSkips(u64 fragment_hash, bool alpha_test, bool blended, bool lit) {
    // Every other phase draws everything, so each group left out sits between two measurements
    // of the whole scene, also when the camera moves a little. Groups: alpha-tested, blended, lit,
    // then each of the most used fragment shaders (counted while everything is drawn).
    constexpr int FIXED_GROUPS = 3;
    const auto now = std::chrono::steady_clock::now();
    CostProbe& probe = cost_probe;
    if (probe.phase < 0 || now - probe.start >= std::chrono::seconds{2}) {
        const bool was_baseline = probe.phase >= 0 && probe.phase % 2 == 0;
        if (was_baseline && probe.next_group == 0) {
            // A new round: the most used fragment shaders since the last one.
            probe.top.assign(probe.draws.begin(), probe.draws.end());
            std::sort(probe.top.begin(), probe.top.end(),
                      [](const auto& a, const auto& b) { return a.second > b.second; });
            if (probe.top.size() > 8) {
                probe.top.resize(8);
            }
            probe.draws.clear();
        }
        probe.phase = probe.phase < 0 ? 0 : probe.phase + 1;
        probe.start = now;
        if (probe.phase % 2 == 0) {
            LOG_INFO(Render, "GPU cost probe: drawing everything");
        } else {
            const int groups = FIXED_GROUPS + static_cast<int>(probe.top.size());
            probe.group = probe.next_group % groups;
            probe.next_group = probe.group + 1;
            switch (probe.group) {
            case 0:
                LOG_INFO(Render, "GPU cost probe: leaving out alpha-tested draws");
                break;
            case 1:
                LOG_INFO(Render, "GPU cost probe: leaving out blended draws (not alpha-tested)");
                break;
            case 2:
                LOG_INFO(Render,
                         "GPU cost probe: leaving out lit draws (not alpha-tested or blended)");
                break;
            default: {
                const auto& [hash, count] = probe.top[probe.group - FIXED_GROUPS];
                LOG_INFO(Render,
                         "GPU cost probe: leaving out fragment shader {:016x} ({} draws while "
                         "everything was drawn)",
                         hash, count);
                break;
            }
            }
            // The round starts over (and the shaders are counted again) after the last group.
            if (probe.next_group >= groups) {
                probe.next_group = 0;
            }
        }
    }
    if (probe.phase % 2 == 0) {
        probe.draws[fragment_hash]++;
        return false;
    }
    switch (probe.group) {
    case 0:
        return alpha_test;
    case 1:
        return blended && !alpha_test;
    case 2:
        return lit && !alpha_test && !blended;
    default:
        return fragment_hash == probe.top[probe.group - FIXED_GROUPS].first;
    }
}

void RasterizerMetal::NoteDepthDraw(id<MTLTexture> color, id<MTLTexture> depth, PAddr address,
                                    bool greater, bool less) {
    if (!SnapshotsWanted()) {
        return;
    }
    DepthCandidate* slot = nullptr;
    for (auto& candidate : depth_candidates) {
        if (candidate.depth == depth && candidate.color == color) {
            slot = &candidate;
            break;
        }
        if (slot == nullptr && candidate.depth == nil) {
            slot = &candidate;
        }
    }
    if (slot == nullptr) {
        return; // More than eight pairs before a transfer: the main picture is among the first
    }
    if (slot->depth == nil) {
        slot->color = color;
        slot->depth = depth;
    }
    slot->address = address;
    slot->draws++;
    slot->greater += greater ? 1 : 0;
    slot->less += less ? 1 : 0;
}

void RasterizerMetal::NoteDepthJitter(id<MTLTexture> color, id<MTLTexture> depth,
                                      std::array<f32, 2> jitter) {
    if (!SnapshotsWanted()) {
        return;
    }
    for (auto& candidate : depth_candidates) {
        if (candidate.depth == depth && candidate.color == color) {
            if (candidate.jitter_votes == 0) {
                candidate.jitter = jitter;
                candidate.jitter_votes = 1;
            } else if (candidate.jitter == jitter) {
                candidate.jitter_votes++;
            } else {
                candidate.jitter_votes--;
            }
            return;
        }
    }
}

namespace {
/// Whether two sizes have the same proportions (within 1%).
bool SameAspect(u64 width_a, u64 height_a, u64 width_b, u64 height_b) {
    if (width_a == 0 || height_a == 0 || width_b == 0 || height_b == 0) {
        return false;
    }
    const u64 a = width_a * height_b;
    const u64 b = width_b * height_a;
    return (a > b ? a - b : b - a) * 100 <= std::max(a, b);
}

/// The bytes a display transfer writes from its output address: output_width x output_height,
/// halved in width (ScaleX) or in both (ScaleXY) as the cache does. 0 for an output format the
/// PICA does not have.
u32 TransferOutputBytes(const Pica::DisplayTransferConfig& config) {
    u32 bytes_per_pixel = 0;
    switch (config.output_format.Value()) {
    case Pica::PixelFormat::RGBA8:
        bytes_per_pixel = 4;
        break;
    case Pica::PixelFormat::RGB8:
        bytes_per_pixel = 3;
        break;
    case Pica::PixelFormat::RGB565:
    case Pica::PixelFormat::RGB5A1:
    case Pica::PixelFormat::RGBA4:
        bytes_per_pixel = 2;
        break;
    default:
        break;
    }
    const u32 out_width = config.output_width.Value();
    const u32 out_height = config.output_height.Value();
    const u32 width = config.scaling != config.NoScale ? out_width / 2 : out_width;
    const u32 height = config.scaling == config.ScaleXY ? out_height / 2 : out_height;
    return width * height * bytes_per_pixel;
}

/// How far into what a transfer wrote (from `output`, `bytes` long) `address` is: a screen's
/// framebuffer can start inside it (Mario Kart 7 copies a 256x416 picture to 0x18090000 and shows
/// 240x400 of it from 0x18092000). None when it is outside, or when the size is unknown and it is
/// not the output address itself.
std::optional<u32> OffsetInto(PAddr output, u32 bytes, PAddr address) {
    if (address == 0 || output == 0 || address < output) {
        return std::nullopt;
    }
    const u32 offset = address - output;
    if (offset == 0 || offset < bytes) {
        return offset;
    }
    return std::nullopt;
}

/// Whether two written ranges share memory (the same start when a size is unknown).
bool Overlaps(PAddr a, u32 a_bytes, PAddr b, u32 b_bytes) {
    if (a == 0 || b == 0) {
        return false;
    }
    if (a_bytes == 0 || b_bytes == 0) {
        return a == b;
    }
    return a < b + b_bytes && b < a + a_bytes;
}
} // Anonymous namespace

bool RasterizerMetal::BottomScreenViewport() const {
    // The viewport's size in the buffer's orientation (the screens are stored turned: 240 wide,
    // 400 or 320 tall).
    const f32 width =
        Pica::f24::FromRaw(regs.rasterizer.viewport_size_x.Value()).ToFloat32() * 2.0f;
    const f32 height =
        Pica::f24::FromRaw(regs.rasterizer.viewport_size_y.Value()).ToFloat32() * 2.0f;
    return width > 0.0f && std::abs(height * 3.0f - width * 4.0f) <= width * 0.08f;
}

void RasterizerMetal::NoteMissingDraw() {
    Stats().frame_skipped.fetch_add(1, std::memory_order_relaxed);
    // Which screen's picture it is missing from: by the viewport (the screens are stored turned,
    // 240x400 and 240x320, or twice as wide and halved by the copy, as in Majora's Mask 3D), both
    // when it is neither.
    const f32 width =
        Pica::f24::FromRaw(regs.rasterizer.viewport_size_x.Value()).ToFloat32() * 2.0f;
    const f32 height =
        Pica::f24::FromRaw(regs.rasterizer.viewport_size_y.Value()).ToFloat32() * 2.0f;
    const auto shaped = [&](f32 screen_height) {
        return width > 0.0f && (std::abs(height * 240.0f - width * screen_height) <= width * 8.0f ||
                                std::abs(height * 480.0f - width * screen_height) <= width * 8.0f);
    };
    const bool top = shaped(400.0f);
    const bool bottom = shaped(320.0f);
    missing_draws[0] += bottom ? 0 : 1;
    missing_draws[1] += top ? 0 : 1;
}

void RasterizerMetal::NoteCopiedPicture(const Pica::DisplayTransferConfig& config) {
    const PAddr output = config.GetPhysicalOutputAddress();
    const u32 bytes = TransferOutputBytes(config);
    const auto written = [&](const auto& addresses) {
        return std::any_of(addresses.begin(), addresses.end(), [&](PAddr address) {
            return OffsetInto(output, bytes, address).has_value();
        });
    };
    // The draws since the last copy to the same screen (either eye's) are in this picture. A copy
    // to somewhere else may be one the game shows later: it counts as missing what is missing so
    // far, and so does the next copy to a screen.
    u32 missing = 0;
    bool to_screen = true;
    if (written(top_screen_addresses) || written(top_right_addresses)) {
        missing = std::exchange(missing_draws[0], 0u);
    } else if (written(bottom_screen_addresses)) {
        missing = std::exchange(missing_draws[1], 0u);
    } else {
        missing = std::max(missing_draws[0], missing_draws[1]);
        to_screen = false;
    }
    CopiedPicture* slot = nullptr;
    for (auto& picture : copied_pictures) {
        if (Overlaps(picture.output, picture.bytes, output, bytes)) {
            picture = {}; // Written over
        }
        if (slot == nullptr || picture.number < slot->number) {
            slot = &picture;
        }
    }
    if (to_screen || missing > 0) {
        *slot = {output, bytes, ++copied_count, missing};
    }
}

void RasterizerMetal::ForgetMissingDraws(u64 number) {
    for (auto& picture : copied_pictures) {
        if (picture.number == number) {
            picture.missing = 0;
        }
    }
}

RasterizerMetal::ShownPicture RasterizerMetal::FindShownPicture(PAddr framebuffer) const {
    const CopiedPicture* found = nullptr;
    u32 nearest = std::numeric_limits<u32>::max();
    for (const auto& picture : copied_pictures) {
        const auto offset = OffsetInto(picture.output, picture.bytes, framebuffer);
        if (offset && *offset < nearest) {
            nearest = *offset;
            found = &picture;
        }
    }
    return found != nullptr ? ShownPicture{found->number, found->missing} : ShownPicture{};
}

bool RasterizerMetal::CollectMotion() const {
    const auto& options = GetQualityOptions();
    return options.game_motion || options.redraw_preview || options.redraw_frames ||
           (frame_generation_mask && options.frame_generation > 0 &&
            options.frame_generation_metalfx);
}

bool RasterizerMetal::SnapshotsWanted() const {
    return (GetQualityOptions().frame_generation_depth && FrameGenerationDepthInUse()) ||
           CollectMotion();
}

u64 RasterizerMetal::HardwareMotionBaseKey(u32 count) const {
    const auto& attributes = regs.pipeline.vertex_attributes;
    return Common::HashCombine(
        0x4A12'D000'0000'0000ULL, static_cast<u64>(attributes.GetPhysicalBaseAddress()),
        static_cast<u64>(regs.pipeline.index_array.offset.Value()),
        static_cast<u64>(regs.pipeline.num_vertices),
        static_cast<u64>(regs.vs.main_offset.Value()), static_cast<u64>(count));
}

void RasterizerMetal::DispatchLayerProbes() {
    if (layer_probes.empty() || hw_motion_buffer == nil || layer_probe_failed) {
        layer_probes.clear();
        layer_probe_keys.clear();
        return;
    }
    id<MTLDevice> device = hw_motion_buffer.device;
    if (layer_probe_pipeline == nil) {
        static constexpr const char* source = R"(
#include <metal_stdlib>
using namespace metal;
// The box in normalized device coordinates of the clip positions a draw kept (left, bottom,
// right, top), inside the screen.
kernel void layer_probe(device const float4* positions [[buffer(0)]],
                        device const uint2* probes [[buffer(1)]],
                        device float4* boxes [[buffer(2)]],
                        constant uint& n [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
    if (i >= n) {
        return;
    }
    const uint2 probe = probes[i];
    float4 box = float4(1.0f, 1.0f, -1.0f, -1.0f);
    for (uint v = 0; v < probe.y; ++v) {
        const float4 p = positions[probe.x + v];
        if (p.w > 1e-6f) {
            const float2 q = clamp(p.xy / p.w, -1.0f, 1.0f);
            box.xy = min(box.xy, q);
            box.zw = max(box.zw, q);
        }
    }
    boxes[i] = box;
}
)";
        NSError* error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:@(source)
                                                      options:[MTLCompileOptions new]
                                                        error:&error];
        if (library != nil) {
            id<MTLFunction> function = [library newFunctionWithName:@"layer_probe"];
            layer_probe_pipeline = [device newComputePipelineStateWithFunction:function
                                                                         error:&error];
        }
        // A queue and event of its own only on the classic queue (on the Metal 4 queue it is
        // recorded with the frame).
        const bool own_queue = !scheduler.UsesMetal4();
        if (own_queue) {
            layer_probe_queue = [device newCommandQueue];
            layer_probe_event = [device newEvent];
        }
        if (layer_probe_pipeline == nil ||
            (own_queue && (layer_probe_queue == nil || layer_probe_event == nil))) {
            layer_probe_failed = true;
            LOG_WARNING(Render,
                        "Game motion vectors: no layer measure ({}), layers over the whole "
                        "picture drawn with hardware shaders get the 2D mark",
                        error ? error.localizedDescription.UTF8String : "unknown error");
            layer_probes.clear();
            layer_probe_keys.clear();
            return;
        }
        layer_probe_queue.label = @"game motion layer measure";
    }
    const u32 n = static_cast<u32>(layer_probes.size());
    id<MTLBuffer> probes = [device newBufferWithBytes:layer_probes.data()
                                               length:n * sizeof(layer_probes[0])
                                              options:MTLResourceStorageModeShared];
    id<MTLBuffer> boxes = [device newBufferWithLength:n * 4 * sizeof(f32)
                                              options:MTLResourceStorageModeShared];
    layer_probes.clear();
    std::vector<u64> keys = std::move(layer_probe_keys);
    layer_probe_keys.clear();
    if (probes == nil || boxes == nil) {
        return;
    }
    // The positions are written without hazard tracking: the measure waits for all of this
    // frame's work so far on the GPU, on a queue of its own (the emulator's queue never waits
    // for it). With the Metal 4 renderer it goes into the Metal 4 queue instead, after this
    // frame's work (a compute pass waits for everything before it there): a small dispatch, and
    // no submit in the middle of the frame for a signal to another queue.
    scheduler.EndEncoding();
    const bool metal4 = scheduler.UsesMetal4();
    id<MTLCommandBuffer> command_buffer = nil;
    if (metal4) {
        command_buffer = scheduler.CommandBuffer();
    } else {
        [scheduler.CommandBuffer() encodeSignalEvent:layer_probe_event value:++layer_probe_value];
        command_buffer = [layer_probe_queue commandBuffer];
        command_buffer.label = @"game motion layer measure";
        [command_buffer encodeWaitForEvent:layer_probe_event value:layer_probe_value];
    }
    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    [encoder setComputePipelineState:layer_probe_pipeline];
    [encoder setBuffer:hw_motion_buffer offset:0 atIndex:0];
    [encoder setBuffer:probes offset:0 atIndex:1];
    [encoder setBuffer:boxes offset:0 atIndex:2];
    [encoder setBytes:&n length:sizeof(n) atIndex:3];
    constexpr NSUInteger group = 64;
    [encoder dispatchThreadgroups:MTLSizeMake((n + group - 1) / group, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
    [encoder endEncoding];
    const std::shared_ptr<LayerProbeResults> results = layer_probe_results;
    [command_buffer addCompletedHandler:^(id<MTLCommandBuffer> buffer) {
      if (buffer.status != MTLCommandBufferStatusCompleted) {
          return;
      }
      const f32* box = static_cast<const f32*>(boxes.contents);
      std::vector<u64> covering;
      for (std::size_t i = 0; i < keys.size(); ++i, box += 4) {
          // Over more than 80% of the screen, as on the software vertex path (Draw).
          const f32 width = box[2] - box[0];
          const f32 height = box[3] - box[1];
          if (width > 0.0f && height > 0.0f && width * height >= 0.8f * 4.0f) {
              covering.push_back(keys[i]);
          }
      }
      std::scoped_lock lock{results->mutex};
      results->covering = std::move(covering);
      results->ready = true;
    }];
    if (!metal4) {
        [command_buffer commit]; // (On the Metal 4 queue it goes with the frame's submit.)
    }
}

bool RasterizerMetal::EncodeDepthCopy(id<MTLTexture> depth, id<MTLTexture> target) {
    if (depth_copy_pipeline == nil) {
        if (depth_copy_failed) {
            return false;
        }
        static constexpr const char* source = R"(
#include <metal_stdlib>
using namespace metal;
struct DepthCopyOut {
    float4 position [[position]];
    float2 uv;
};
vertex DepthCopyOut depth_copy_vs(uint vid [[vertex_id]]) {
    // One triangle over the whole target; the texture coordinates have y down.
    const float2 p = float2((vid << 1) & 2, vid & 2);
    DepthCopyOut o;
    o.position = float4(p * 2.0f - 1.0f, 0.0f, 1.0f);
    o.uv = float2(p.x, 1.0f - p.y);
    return o;
}
fragment float depth_copy_fs(DepthCopyOut in [[stage_in]], depth2d<float> depth [[texture(0)]]) {
    constexpr sampler s(filter::nearest, address::clamp_to_edge);
    return depth.sample(s, in.uv);
}
)";
        id<MTLDevice> device = depth.device;
        NSError* error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:@(source)
                                                      options:[MTLCompileOptions new]
                                                        error:&error];
        if (library != nil) {
            MTLRenderPipelineDescriptor* desc = [MTLRenderPipelineDescriptor new];
            desc.vertexFunction = [library newFunctionWithName:@"depth_copy_vs"];
            desc.fragmentFunction = [library newFunctionWithName:@"depth_copy_fs"];
            desc.colorAttachments[0].pixelFormat = MTLPixelFormatR32Float;
            depth_copy_pipeline = [device newRenderPipelineStateWithDescriptor:desc error:&error];
        }
        if (depth_copy_pipeline == nil) {
            depth_copy_failed = true;
            LOG_WARNING(Render, "Frame generation depth: no copy pipeline ({}), MetalFX gets none",
                        error ? error.localizedDescription.UTF8String : "unknown error");
            return false;
        }
    }
    scheduler.EndEncoding();
    MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = target;
    pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> encoder =
        [scheduler.CommandBuffer() renderCommandEncoderWithDescriptor:pass];
    encoder.label = @"frame generation depth copy";
    [encoder setRenderPipelineState:depth_copy_pipeline];
    [encoder setFragmentTexture:depth atIndex:0];
    [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [encoder endEncoding];
    return true;
}

bool RasterizerMetal::EncodeMotionMerge(id<MTLTexture> scene, id<MTLTexture> marks,
                                        id<MTLTexture> target) {
    const std::size_t wide = target.pixelFormat == MTLPixelFormatRGBA16Float ? 1 : 0;
    __strong id<MTLRenderPipelineState>& motion_merge_pipeline = motion_merge_pipelines[wide];
    if (motion_merge_pipeline == nil) {
        if (motion_merge_failed) {
            return false;
        }
        static constexpr const char* source = R"(
#include <metal_stdlib>
using namespace metal;
vertex float4 motion_merge_vs(uint vid [[vertex_id]]) {
    const float2 p = float2((vid << 1) & 2, vid & 2);
    return float4(p * 2.0f - 1.0f, 0.0f, 1.0f);
}
fragment float4 motion_merge_fs(float4 position [[position]],
                                texture2d<float> scene [[texture(0)]],
                                texture2d<float> marks [[texture(1)]]) {
    const uint2 pixel = uint2(position.xy);
    const float4 mark = marks.read(pixel);
    // The 2D mark (MSL::MOTION_OVERLAY_MARK) where the 2D shows, the scene's motion elsewhere.
    return abs(mark.x) > 10000.0f ? float4(mark.xy, 0.0f, 0.0f) : scene.read(pixel);
}
)";
        id<MTLDevice> device = scene.device;
        NSError* error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:@(source)
                                                      options:[MTLCompileOptions new]
                                                        error:&error];
        if (library != nil) {
            MTLRenderPipelineDescriptor* desc = [MTLRenderPipelineDescriptor new];
            desc.vertexFunction = [library newFunctionWithName:@"motion_merge_vs"];
            desc.fragmentFunction = [library newFunctionWithName:@"motion_merge_fs"];
            desc.colorAttachments[0].pixelFormat = target.pixelFormat;
            motion_merge_pipeline = [device newRenderPipelineStateWithDescriptor:desc
                                                                           error:&error];
        }
        if (motion_merge_pipeline == nil) {
            motion_merge_failed = true;
            LOG_WARNING(Render, "Game motion vectors: no merge pipeline ({}), the 2D of another "
                                "color buffer is left out",
                        error ? error.localizedDescription.UTF8String : "unknown error");
            return false;
        }
    }
    scheduler.EndEncoding();
    MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = target;
    pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> encoder =
        [scheduler.CommandBuffer() renderCommandEncoderWithDescriptor:pass];
    encoder.label = @"game motion 2D merge";
    [encoder setRenderPipelineState:motion_merge_pipeline];
    [encoder setFragmentTexture:scene atIndex:0];
    [encoder setFragmentTexture:marks atIndex:1];
    [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [encoder endEncoding];
    return true;
}

void RasterizerMetal::EndMotionFrame() {
    refreshes_without_motion_end = 0;
    if (!CollectMotion()) {
        return;
    }
    // Before the positions buffer may be made anew below. A frame without such layers forgets
    // the ones measured before.
    const bool measured = !layer_probes.empty();
    DispatchLayerProbes();
    if (!measured) {
        hw_covering.clear();
    }
    {
        std::scoped_lock lock{layer_probe_results->mutex};
        if (layer_probe_results->ready) {
            layer_probe_results->ready = false;
            hw_covering.clear();
            hw_covering.insert(layer_probe_results->covering.begin(),
                               layer_probe_results->covering.end());
        }
    }
    if (!motion_unique_distances.empty()) {
        // Three quarters of the way up, not the middle: the camera follows the character, whose
        // many draws (and what they carry) hardly move between frames. The middle read the
        // camera as still while the town around turned, and 20000 shifts of 10 s still passed.
        auto middle = motion_unique_distances.begin() +
                      static_cast<std::ptrdiff_t>(motion_unique_distances.size() * 3 / 4);
        std::nth_element(motion_unique_distances.begin(), middle, motion_unique_distances.end());
        motion_camera_distance = *middle;
    } else {
        motion_camera_distance = -1.0f;
    }
    motion_unique_distances.clear();
    std::swap(motion_before, motion_now);
    motion_now.clear();
    // Where the meshes drawn several times should be in the next frame.
    const auto drawn = [](const std::unordered_map<u64, u32>& counts, u64 key) {
        const auto it = counts.find(key);
        return it != counts.end() ? it->second : 0u;
    };
    for (std::size_t i = 0; i < hw_motion_draws.size(); ++i) {
        const u32 now = drawn(motion_draw_counts, hw_motion_bases[i]);
        const u32 before = drawn(motion_draw_counts_before, hw_motion_bases[i]);
        hw_motion_draws[i].twin = now > 1 || before > 1;
        hw_motion_draws[i].single = now == 1 && before == 1;
        if (now > 1 && before == 1) {
            // The first of them took its positions before it was known that there are more.
            hw_motion_draws[i].from = MotionTwins::NONE;
        }
    }
    MotionTwins::Expect(hw_uniforms_expected, hw_uniforms_now, hw_uniforms_before,
                        hw_motion_draws);
    hw_motion_draws.clear();
    hw_motion_bases.clear();
    std::swap(hw_motion_before, hw_motion_now);
    std::swap(hw_uniforms_before, hw_uniforms_now);
    hw_uniforms_now.clear();
    hw_motion_now.clear();
    if (hw_motion_used != 0) {
        // The next frame's vertex shaders read the positions this frame's wrote.
        scheduler.NoteVertexWrites();
    }
    hw_motion_used = 0;
    if (hw_motion_full) {
        // A bigger buffer for the next frames (the positions kept so far are lost with it).
        hw_motion_full = false;
        if (hw_motion_capacity < 4 * 1024 * 1024) {
            hw_motion_capacity *= 2;
            hw_motion_buffer = nil;
            LOG_INFO(Render, "Game motion vectors: room for {} vertices a frame on the GPU",
                     hw_motion_capacity);
        }
    }
    // Meshes drawn a different number of times than in the frame before (a diagnostic).
    for (const auto& [key, draws] : motion_draw_counts) {
        const auto it = motion_draw_counts_before.find(key);
        if (it != motion_draw_counts_before.end() && it->second != draws) {
            motion_count_changes += std::min(draws, it->second);
        }
    }
    std::swap(motion_draw_counts_before, motion_draw_counts);
    motion_draw_counts.clear();
    motion_moved_counts.clear();
    motion_frame++;
    if (motion_frame % 300 == 0 && motion_matched + motion_unmatched > 0) {
        LOG_INFO(Render,
                 "Game motion vectors: {} of {} software vertex draws found their positions "
                 "of the frame before",
                 motion_matched, motion_matched + motion_unmatched);
        motion_matched = motion_unmatched = 0;
    }
    if (motion_frame % 300 == 0 && hw_motion_matched + hw_motion_unmatched > 0) {
        LOG_INFO(Render,
                 "Game motion vectors: {} of {} hardware vertex shader draws found their "
                 "positions of the frame before ({} of them with their vertices at another "
                 "address); {} draws of meshes drawn a different number of times than in "
                 "the frame before; {} layers over the picture with vertices written anew "
                 "kept the motion behind them, {} more were the only ones with their texture "
                 "and kept their own; {} draws were one of several of their kind, {} of them "
                 "at another place in the order than in the frame before, {} could not be told",
                 hw_motion_matched, hw_motion_matched + hw_motion_unmatched, hw_motion_moved,
                 motion_count_changes, hw_motion_rewritten, hw_motion_textured,
                 hw_motion_twins, hw_motion_reordered, hw_motion_unsure);
        hw_motion_matched = hw_motion_unmatched = 0;
        hw_motion_twins = 0;
        hw_motion_reordered = 0;
        hw_motion_moved = 0;
        hw_motion_rewritten = 0;
        hw_motion_textured = 0;
        hw_motion_unsure = 0;
        motion_count_changes = 0;
    }
    if (motion_frame % 600 == 0 &&
        std::any_of(layer_counts.begin(), layer_counts.end(), [](u32 n) { return n > 0; })) {
        LOG_INFO(Render,
                 "Game motion vectors: draws over the picture in the last 600 frames: {} "
                 "without the depth test and {} with it (2D marked where flat, else their own "
                 "motion), {} made from the 3D picture (bloom, filters: its motion stays), {} "
                 "without depth into a color buffer the 3D scene was not drawn into this "
                 "frame (no motion there), {} over nearly the whole picture (a fog, a tint: "
                 "the motion behind stays); the 2D of another color buffer merged into the "
                 "motion at {} display transfers",
                 layer_counts[0], layer_counts[1], layer_counts[2], layer_counts[3],
                 layer_counts[4], motion_merges);
        layer_counts.fill(0);
        motion_merges = 0;
    }
    if (motion_textures.size() > 32) {
        motion_textures.clear(); // Old color buffers; the ones in use are made again
    }
}

id<MTLBuffer> RasterizerMetal::EncodeCameraFit(id<MTLTexture> color) {
    using namespace Pica::Shader::Generator;
    // (The classic renderer would need fences for the positions, written without hazard tracking.)
    if (!scheduler.UsesMetal4() || hw_motion_buffer == nil || camera_fit_failed) {
        return nil;
    }
    id<MTLDevice> device = vertex_buffer.Handle().device;
    if (camera_fit_pipeline == nil) {
        NSError* error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:@(Shaders::CAMERA_FIT)
                                                      options:[MTLCompileOptions new]
                                                        error:&error];
        if (library != nil) {
            id<MTLFunction> function = [library newFunctionWithName:@"camera_fit"];
            camera_fit_pipeline = [device newComputePipelineStateWithFunction:function
                                                                        error:&error];
        }
        if (camera_fit_pipeline == nil) {
            camera_fit_failed = true;
            LOG_WARNING(Render, "Redraw preview: no camera fit ({})",
                        error ? error.localizedDescription.UTF8String : "unknown error");
            return nil;
        }
    }

    // The draws that have their positions of the frame before. As many vertices of each, whatever
    // its size: a character of many detailed parts would otherwise outweigh the few large
    // surfaces of the scenery.
    const auto usable = [&](const RedrawDraw& record) {
        constexpr u32 FLAGS = MSL::VS_MOTION_WRITE | MSL::VS_MOTION_READ | MSL::VS_MOTION_NONE |
                              MSL::VS_MOTION_UNSURE;
        return record.hardware && record.motion && record.color == color && record.depth != nil &&
               (record.hw_motion.flags & FLAGS) == (MSL::VS_MOTION_WRITE | MSL::VS_MOTION_READ);
    };
    u32 draws = 0;
    for (const RedrawDraw& record : redraw_draws) {
        draws += usable(record) ? 1 : 0;
    }
    if (draws == 0) {
        return nil;
    }
    CameraFit& fit = camera_fits[camera_fit_index++ % camera_fits.size()];
    if (fit.samples == nil) {
        fit.samples = [device newBufferWithLength:CAMERA_SAMPLES * 2 * sizeof(u32)
                                          options:MTLResourceStorageModeShared];
        fit.result = [device newBufferWithLength:5 * 4 * sizeof(f32)
                                         options:MTLResourceStorageModeShared];
        if (fit.samples == nil || fit.result == nil) {
            return nil;
        }
        std::memset(fit.result.contents, 0, fit.result.length);
    } else {
        // What the fit made several pictures ago found, for the log.
        const f32* info = static_cast<const f32*>(fit.result.contents) + 16;
        if (info[3] > 0.0f) {
            camera_fit_founds += info[0] > 0.5f ? 1 : 0;
            camera_fit_share += info[2];
            camera_fit_reads++;
        }
    }
    u32* samples = static_cast<u32*>(fit.samples.contents);
    const u32 per_draw = std::clamp(CAMERA_SAMPLES / draws, 4u, 32u);
    u32 count = 0;
    for (const RedrawDraw& record : redraw_draws) {
        if (!usable(record)) {
            continue;
        }
        const u32 vertices = record.hw_motion.count;
        const u32 taken = std::min(vertices, per_draw);
        for (u32 i = 0; i < taken && count < CAMERA_SAMPLES; ++i) {
            const u32 vertex = static_cast<u32>(static_cast<u64>(i) * vertices / taken);
            samples[count * 2] = record.hw_motion.write_offset + vertex;
            samples[count * 2 + 1] = record.hw_motion.read_offset + vertex;
            count++;
        }
    }

    scheduler.EndEncoding();
    // On the Metal 4 queue a compute pass waits for all before it (the positions), and the next
    // render pass waits for it.
    id<MTLComputeCommandEncoder> encoder = [scheduler.CommandBuffer() computeCommandEncoder];
    [encoder setComputePipelineState:camera_fit_pipeline];
    [encoder setBuffer:hw_motion_buffer offset:0 atIndex:0];
    [encoder setBuffer:fit.samples offset:0 atIndex:1];
    [encoder setBuffer:fit.result offset:0 atIndex:2];
    [encoder setBytes:&count length:sizeof(count) atIndex:3];
    [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [encoder endEncoding];
    return fit.result;
}

void RasterizerMetal::EncodeRedraw(id<MTLTexture> color, id<MTLTexture> depth) {
    using namespace Pica::Shader::Generator;
    if (color == nil || depth == nil || redraw_draws.empty()) {
        return;
    }
    id<MTLDevice> device = vertex_buffer.Handle().device;
    const auto twin = [device](id<MTLTexture> of, __strong id<MTLTexture>& texture) {
        if (texture != nil && texture.width == of.width && texture.height == of.height &&
            texture.pixelFormat == of.pixelFormat) {
            return;
        }
        MTLTextureDescriptor* descriptor =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:of.pixelFormat
                                                               width:of.width
                                                              height:of.height
                                                           mipmapped:NO];
        descriptor.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        descriptor.storageMode = MTLStorageModePrivate;
        texture = [device newTextureWithDescriptor:descriptor];
    };
    twin(color, redraw_color);
    twin(depth, redraw_depth);
    if (redraw_color == nil || redraw_depth == nil) {
        return;
    }
    if (redraw_no_depth == nil) {
        MTLDepthStencilDescriptor* descriptor = [MTLDepthStencilDescriptor new];
        descriptor.depthCompareFunction = MTLCompareFunctionAlways;
        descriptor.depthWriteEnabled = NO;
        redraw_no_depth = [device newDepthStencilStateWithDescriptor:descriptor];
    }
    const bool has_stencil = depth.pixelFormat == MTLPixelFormatDepth32Float_Stencil8;
    // The far end of the depth: what the depth tests of this picture start from.
    double far_depth = 1.0;
    for (const auto& candidate : depth_candidates) {
        if (candidate.depth == depth && candidate.greater > candidate.less) {
            far_depth = 0.0;
        }
    }

    id<MTLBuffer> camera = EncodeCameraFit(color);
    id<MTLRenderCommandEncoder> encoder = nil;
    u64 cleared = 0;
    u32 drawn = 0;
    for (const RedrawDraw& record : redraw_draws) {
        const bool into_picture = record.color == color || record.color == nil;
        if (!into_picture || (record.depth != depth && record.depth != nil) ||
            (record.color == nil && record.depth == nil)) {
            continue;
        }
        PipelineKey key = record.key;
        key.color_format = static_cast<u32>(color.pixelFormat);
        key.depth_format = static_cast<u32>(depth.pixelFormat);
        key.stencil_format =
            static_cast<u32>(has_stencil ? depth.pixelFormat : MTLPixelFormatInvalid);
        if (record.color == nil) {
            key.write_mask = static_cast<u8>(MTLColorWriteMaskNone);
            key.blend_enable = 0;
        }
        // What moves it half way: its own positions of the frame before, else the camera's
        // motion (right for what stands still: scenery that cannot be told from its twins),
        // else nothing.
        const u32 flags = record.motion ? record.hw_motion.flags : 0;
        const bool own = record.motion && (flags & (MSL::VS_MOTION_READ | MSL::VS_MOTION_NONE |
                                                    MSL::VS_MOTION_UNSURE)) == MSL::VS_MOTION_READ;
        const bool by_camera = !own && record.motion && (flags & MSL::VS_MOTION_NONE) == 0 &&
                               camera != nil && record.depth != nil;
        id<MTLRenderPipelineState> pipeline =
            pipeline_cache.GetPipeline(key, record.vertex, record.fragment, false);
        if (pipeline == nil) {
            redraw_stats.not_ready++;
            continue;
        }
        // The game cleared its depth buffer between these draws (the other eye's picture, or a
        // layer drawn over the scene): so does the in-between picture.
        const bool clear_depth =
            encoder != nil && record.depth != nil && record.depth_clears != cleared;
        if (encoder == nil || clear_depth) {
            MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
            pass.colorAttachments[0].texture = redraw_color;
            pass.colorAttachments[0].loadAction =
                encoder == nil ? MTLLoadActionClear : MTLLoadActionLoad;
            pass.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 1.0);
            pass.colorAttachments[0].storeAction = MTLStoreActionStore;
            pass.depthAttachment.texture = redraw_depth;
            pass.depthAttachment.loadAction = MTLLoadActionClear;
            pass.depthAttachment.clearDepth = far_depth;
            pass.depthAttachment.storeAction = MTLStoreActionStore;
            if (has_stencil) {
                pass.stencilAttachment.texture = redraw_depth;
                pass.stencilAttachment.loadAction = MTLLoadActionClear;
                pass.stencilAttachment.clearStencil = 0;
                pass.stencilAttachment.storeAction = MTLStoreActionStore;
            }
            encoder = scheduler.BeginRendering(pass);
            [encoder setFragmentBuffer:texture_lf_buffer.Handle()
                                offset:0
                               atIndex:MSL::FS_BUFFER_LUT_LF];
            [encoder setFragmentBuffer:texture_buffer.Handle()
                                offset:0
                               atIndex:MSL::FS_BUFFER_LUT_RG];
            [encoder setFragmentBuffer:texture_buffer.Handle()
                                offset:0
                               atIndex:MSL::FS_BUFFER_LUT_RGBA];
            if (lut_texture != nil) {
                [encoder setFragmentTexture:lut_texture atIndex:MSL::FS_TEXTURE_LIGHTING_LUT];
            }
        }
        if (record.depth != nil) {
            cleared = record.depth_clears;
        }

        [encoder setRenderPipelineState:pipeline];
        [encoder setDepthStencilState:record.depth != nil ? record.depth_stencil : redraw_no_depth];
        [encoder setFrontFacingWinding:record.winding];
        [encoder setCullMode:record.cull];
        [encoder setStencilReferenceValue:record.stencil_reference];
        [encoder setBlendColorRed:record.blend_color[0]
                            green:record.blend_color[1]
                             blue:record.blend_color[2]
                            alpha:record.blend_color[3]];
        [encoder setViewport:record.viewport];
        [encoder setScissorRect:record.scissor];
        [encoder
            setDepthClipMode:record.depth_in_vs ? MTLDepthClipModeClamp : MTLDepthClipModeClip];
        [encoder setVertexBytes:&record.depth_data
                         length:sizeof(record.depth_data)
                        atIndex:MSL::VS_BUFFER_DEPTH];
        [encoder setVertexBytes:&record.vs_data
                         length:sizeof(record.vs_data)
                        atIndex:MSL::VS_BUFFER_UNIFORMS];
        [encoder setFragmentBytes:&record.fs_data
                           length:sizeof(record.fs_data)
                          atIndex:MSL::FS_BUFFER_UNIFORMS];
        for (u32 slot = 0; slot < record.textures.size(); slot++) {
            if (record.textures[slot] != nil) {
                [encoder setFragmentTexture:record.textures[slot] atIndex:slot];
            }
        }
        if (record.samplers[MSL::FS_TEXTURE_0] != nil) {
            [encoder setFragmentSamplerState:record.samplers[MSL::FS_TEXTURE_0]
                                     atIndex:MSL::FS_SAMPLER_0];
        }
        if (record.samplers[MSL::FS_TEXTURE_1] != nil) {
            [encoder setFragmentSamplerState:record.samplers[MSL::FS_TEXTURE_1]
                                     atIndex:MSL::FS_SAMPLER_1];
        }
        if (record.samplers[MSL::FS_TEXTURE_2] != nil) {
            [encoder setFragmentSamplerState:record.samplers[MSL::FS_TEXTURE_2]
                                     atIndex:MSL::FS_SAMPLER_2];
        }
        if (!record.hardware) {
            [encoder setVertexBuffer:vertex_buffer.Handle()
                              offset:record.vertex_offset
                             atIndex:MSL::VS_BUFFER_VERTEX_BASE];
            [encoder drawPrimitives:MTLPrimitiveTypeTriangle
                        vertexStart:0
                        vertexCount:record.vertex_count];
            redraw_stats.software++;
        } else {
            [encoder setVertexBuffer:vertex_buffer.Handle()
                              offset:record.data_offset
                             atIndex:MSL::VS_BUFFER_VERTEX_DATA];
            [encoder setVertexBytes:&record.layout
                             length:sizeof(record.layout)
                            atIndex:MSL::VS_BUFFER_VERTEX_LAYOUT];
            [encoder setVertexBytes:&record.pica_data
                             length:sizeof(record.pica_data)
                            atIndex:MSL::VS_BUFFER_PICA_UNIFORMS];
            if (record.motion) {
                // Positions read or the camera fit, nothing written.
                MSL::VSHardwareMotion motion = record.hw_motion;
                motion.flags = (motion.flags & ~MSL::VS_MOTION_WRITE) | MSL::VS_MOTION_MIDPOINT;
                id<MTLBuffer> positions =
                    hw_motion_buffer != nil ? hw_motion_buffer : vertex_buffer.Handle();
                if (by_camera) {
                    motion.flags = MSL::VS_MOTION_CAMERA;
                    positions = camera;
                }
                [encoder setVertexBytes:&motion
                                 length:sizeof(motion)
                                atIndex:MSL::VS_BUFFER_MOTION_VIEWPORT];
                [encoder setVertexBuffer:positions
                                  offset:0
                                 atIndex:MSL::VS_BUFFER_MOTION_POSITIONS];
            }
            redraw_stats.camera += by_camera ? 1 : 0;
            if (!by_camera) {
                (own ? redraw_stats.moved : redraw_stats.still)++;
            }
            if (!record.direct) {
                [encoder drawPrimitives:MTLPrimitiveTypeTriangle
                            vertexStart:0
                            vertexCount:record.vertex_count];
            } else {
                const MTLPrimitiveType primitive =
                    record.strip ? MTLPrimitiveTypeTriangleStrip : MTLPrimitiveTypeTriangle;
                if (record.indexed) {
                    [encoder drawIndexedPrimitives:primitive
                                        indexCount:record.num_vertices
                                         indexType:MTLIndexTypeUInt16
                                       indexBuffer:vertex_buffer.Handle()
                                 indexBufferOffset:record.data_offset + record.index_offset];
                } else {
                    [encoder drawPrimitives:primitive
                                vertexStart:record.first_vertex
                                vertexCount:record.num_vertices];
                }
            }
        }
        drawn++;
    }
    if (drawn == 0) {
        return;
    }
    const bool between =
        GetQualityOptions().redraw_frames && GetQualityOptions().frame_generation == 0;
    if (between) {
        redraw_for = color; // Shown between the real pictures (AccelerateDisplayTransfer)
    } else {
        // In place of the picture, for the copy to the screen that follows.
        [scheduler.BlitEncoder() copyFromTexture:redraw_color
                                     sourceSlice:0
                                     sourceLevel:0
                                    sourceOrigin:MTLOriginMake(0, 0, 0)
                                      sourceSize:MTLSizeMake(color.width, color.height, 1)
                                       toTexture:color
                                destinationSlice:0
                                destinationLevel:0
                               destinationOrigin:MTLOriginMake(0, 0, 0)];
        scheduler.NoteWritten(color, "redraw preview");
    }

    redraw_stats.pictures++;
    redraw_stats.draws += drawn;
    if (redraw_stats.pictures >= 120) {
        LOG_INFO(Render,
                 "Redraw preview: {} pictures, {} draws: {} drawn half way, {} by the camera's "
                 "motion alone, {} not moved, {} on the software path, {} more left out while "
                 "their pipeline was built. Camera motion found in {} of {} pictures checked, "
                 "followed by {:.0f}% of the vertices",
                 redraw_stats.pictures, redraw_stats.draws, redraw_stats.moved, redraw_stats.camera,
                 redraw_stats.still, redraw_stats.software, redraw_stats.not_ready,
                 camera_fit_founds, camera_fit_reads,
                 camera_fit_reads != 0 ? 100.0f * camera_fit_share / camera_fit_reads : 0.0f);
        camera_fit_founds = 0;
        camera_fit_share = 0.0f;
        camera_fit_reads = 0;
        redraw_stats = {};
    }
}

void RasterizerMetal::EndPicture() {
    frame_jitter = temporal_jitter;
    picture_frame++;
    if (!GetQualityOptions().temporal_jitter || jitter_paused) {
        temporal_jitter = {0.0f, 0.0f};
        return;
    }
    // The next temporal jitter: the Halton (2, 3) sequence over 8 pictures, centered on the pixel.
    const auto halton = [](u32 index, u32 base) {
        f32 result = 0.0f;
        f32 fraction = 1.0f / static_cast<f32>(base);
        for (u32 i = index; i > 0; i /= base) {
            result += static_cast<f32>(i % base) * fraction;
            fraction /= static_cast<f32>(base);
        }
        return result;
    };
    jitter_index = jitter_index % 8 + 1;
    temporal_jitter = {halton(jitter_index, 2) - 0.5f, halton(jitter_index, 3) - 0.5f};
}

void RasterizerMetal::SnapshotDepth(const Pica::DisplayTransferConfig& config) {
    if (!SnapshotsWanted()) {
        return;
    }
    // The picture copied out is the one most draws went into since the last transfer, with the
    // proportions of the copy.
    const u32 in_width = config.input_width.Value();
    const u32 in_height = config.input_height.Value();
    const DepthCandidate* best = nullptr;
    for (const auto& candidate : depth_candidates) {
        if (candidate.depth == nil || candidate.draws < 4 ||
            !SameAspect(candidate.color.width, candidate.color.height, in_width, in_height) ||
            !SameAspect(candidate.depth.width, candidate.depth.height, candidate.color.width,
                        candidate.color.height)) {
            continue;
        }
        if (best == nullptr || candidate.draws > best->draws) {
            best = &candidate;
        }
    }
    // The top screen's picture: copied into one of the top screen's left eye framebuffers (either
    // of its double buffer: the game's addresses, SetScreenAddresses) with draws since the last
    // copy (best); a copy into the right eye's is neither (see SetScreenAddresses). The picture
    // is done (its jitter is the one its draws had, DepthCandidate::jitter), and the next one gets
    // the next; the color buffer its draws went to is the top screen's (top_sources). A copy into the bottom screen's is the bottom
    // screen's picture, whatever texture it was drawn in: Majora's Mask 3D copies it first each
    // frame, out of an address inside the top screen's buffer, and taken for the top screen's
    // it ended the picture in the middle of the frame. Followed with the game's motion vectors.
    // The screen copied to: the one whose framebuffer is at the output address, or else the one
    // whose framebuffer starts nearest after it inside what the copy writes. While only the exact
    // address counted, Mario Kart 7's top screen (shown from 0x2000 bytes into each copy) never
    // ended a picture, and temporal anti-aliasing never ran in it.
    const PAddr output_address = config.GetPhysicalOutputAddress();
    const u32 output_bytes = TransferOutputBytes(config);
    enum class CopiedTo { None, Top, TopRight, Bottom };
    CopiedTo copied_to = CopiedTo::None;
    u32 nearest = std::numeric_limits<u32>::max();
    const auto consider = [&](const auto& addresses, CopiedTo screen) {
        for (const PAddr address : addresses) {
            const auto offset = OffsetInto(output_address, output_bytes, address);
            if (offset && *offset < nearest) {
                nearest = *offset;
                copied_to = screen;
            }
        }
    };
    consider(top_screen_addresses, CopiedTo::Top);
    consider(top_right_addresses, CopiedTo::TopRight);
    consider(bottom_screen_addresses, CopiedTo::Bottom);
    bool top_picture = false;
    if (best != nullptr && CollectMotion()) {
        if (copied_to == CopiedTo::Top) {
            top_picture = true;
            if (NoteSource(top_sources, best->address)) {
                LOG_INFO(Render,
                         "Temporal jitter: the top screen's picture is drawn at {:#010x} ({}x{}, "
                         "copied to {:#010x})",
                         best->address, best->color.width, best->color.height, output_address);
            }
        } else if (copied_to == CopiedTo::Bottom) {
            if (NoteSource(bottom_sources, best->address)) {
                LOG_INFO(Render,
                         "Temporal jitter: the bottom screen's picture is drawn at {:#010x} "
                         "({}x{}, copied to {:#010x})",
                         best->address, best->color.width, best->color.height, output_address);
            }
        }
    }
    // Every copy of the top screen's (left eye's) picture with new draws ends one: once a frame
    // in Majora's Mask 3D, whose right eye is drawn after it into the same color buffer and goes
    // into the next frame of motion, in the same place in each.
    const bool picture_ends = top_picture;
    if (picture_ends) {
        // Before the copy that takes the picture to the screen.
        if (GetQualityOptions().redraw_preview || GetQualityOptions().redraw_frames) {
            EncodeRedraw(best->color, best->depth);
        }
        redraw_draws.clear();
        EndPicture();
    }
    if (top_picture) {
        if (top_copies_frame != swap_frames) {
            top_copies_frame = swap_frames;
            top_copies = 0;
        }
        top_copies++;
    }
    const PAddr output = config.GetPhysicalOutputAddress();
    const PAddr input = config.GetPhysicalInputAddress();
    // A picture copied out again without a draw in between (Dragon Quest VIII copies each frame
    // to two framebuffers, Pokemon X and Y draws a text box between the copies): the depth saved
    // at the first copy is its depth too. Only in the frame it was drawn (or the one after, at 30
    // FPS): a buffer copied out frame after frame with no picture drawn with depth in it (Pokemon
    // X and Y's battle intro, 2D over the buffer the field was drawn in) shows new pictures, and
    // the old snapshot kept its number, so temporal anti-aliasing showed the field's last frame.
    const DepthSnapshot* again = nullptr;
    if (best == nullptr) {
        for (const auto& snapshot : depth_snapshots) {
            if (snapshot.output != 0 && snapshot.input == input && snapshot.texture != nil &&
                swap_frames - snapshot.made <= 2) {
                again = &snapshot;
                break;
            }
        }
    }
    if (best != nullptr || again != nullptr) {
        DepthSnapshot* slot = nullptr;
        for (auto& snapshot : depth_snapshots) {
            if (snapshot.output == output) {
                slot = &snapshot;
                break;
            }
        }
        if (slot == nullptr) {
            // A free slot, or the one written longest ago that is not the one copied from. (Taking
            // them in turn took the slot of a screen still shown when the game copies out to more
            // framebuffers than there are slots: that screen lost its depth for a frame, and
            // temporal anti-aliasing started over, a flicker.)
            for (auto& snapshot : depth_snapshots) {
                if (&snapshot == again) {
                    continue;
                }
                if (snapshot.output == 0) {
                    slot = &snapshot;
                    break;
                }
                if (slot == nullptr || snapshot.written < slot->written) {
                    slot = &snapshot;
                }
            }
        }
        if (slot == again) {
            depth_candidates.fill({});
            return; // The copy goes where the picture already was: its depth is there
        }
        // A new picture's depth is drawn at its full size into a float texture (3.3 MB at
        // 1024x800, less than a copy of the whole depth and stencil buffer). At half the size the
        // depth of an object's outline was a pixel or two off the picture where MetalFX decides
        // what is in front, and it left a fringe around moving characters. A picture copied out
        // again gets a copy of that.
        const bool fresh = best != nullptr;
        id<MTLTexture> source = fresh ? best->depth : again->texture;
        const NSUInteger width = source.width;
        const NSUInteger height = source.height;
        if (slot->texture == nil || slot->texture.width != width ||
            slot->texture.height != height) {
            MTLTextureDescriptor* desc =
                [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
                                                                   width:width
                                                                  height:height
                                                               mipmapped:NO];
            desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
            desc.storageMode = MTLStorageModePrivate;
            slot->texture = [source.device newTextureWithDescriptor:desc];
        }
        bool copied = false;
        if (slot->texture != nil) {
            if (fresh) {
                copied = EncodeDepthCopy(source, slot->texture);
            } else {
                [scheduler.BlitEncoder() copyFromTexture:source toTexture:slot->texture];
                copied = true;
            }
        }
        if (copied) {
            if (best != nullptr) {
                // The transfer reads output_width x output_height pixels of rows input_width
                // wide (input_height of them in the buffer) and writes them halved in width
                // (ScaleX) or in both (ScaleXY), as the cache does
                // (RasterizerCache::AccelerateDisplayTransfer).
                const u32 out_width = config.output_width.Value();
                const u32 out_height = config.output_height.Value();
                slot->out_width = config.scaling != config.NoScale ? out_width / 2 : out_width;
                slot->out_height = config.scaling == config.ScaleXY ? out_height / 2 : out_height;
                slot->part_x = in_width > 0 ? std::min(1.0f, static_cast<f32>(out_width) /
                                                                 static_cast<f32>(in_width))
                                            : 1.0f;
                slot->part_y = in_height > 0 ? std::min(1.0f, static_cast<f32>(out_height) /
                                                                  static_cast<f32>(in_height))
                                             : 1.0f;
                // The cache flips the picture when it copies between a tiled and a linear
                // surface (their rows run in opposite directions in its textures), and again
                // for the transfer's own flip (RasterizerCache::AccelerateDisplayTransfer). A
                // render target copied to a linear framebuffer without the flip flag is upside
                // down relative to its depth buffer.
                const bool src_tiled = !config.input_linear;
                const bool dst_tiled = config.input_linear != config.dont_swizzle;
                slot->flip = (src_tiled != dst_tiled) != (config.flip_vertically != 0);
                slot->reversed = best->greater > best->less;
                slot->draws = best->draws;
                slot->scene_color = best->color;
                // The jitter its draws were drawn with (NoteDepthJitter), not the one of the
                // moment: those testing a depth buffer drawn before took that one's (a second
                // picture drawn over the first one's depth), and told the other one temporal
                // anti-aliasing doubled every edge.
                slot->jitter = best->jitter_votes > 0 ? best->jitter
                                                      : std::array<f32, 2>{0.0f, 0.0f};
                slot->picture = ++pictures_copied;
                slot->made = swap_frames;
            } else {
                const DepthSnapshot copy = *again;
                slot->out_width = copy.out_width;
                slot->out_height = copy.out_height;
                slot->part_x = copy.part_x;
                slot->part_y = copy.part_y;
                slot->flip = copy.flip;
                slot->reversed = copy.reversed;
                slot->draws = copy.draws;
                slot->scene_color = copy.scene_color;
                slot->jitter = copy.jitter;
                slot->picture = copy.picture;
                slot->made = copy.made;
            }
            // The motion vectors of the same picture, copied as they are.
            id<MTLTexture> motion_source = nil;
            bool hud_background = false;
            if (best != nullptr) {
                const auto it = motion_textures.find((__bridge void*)best->color);
                if (it != motion_textures.end() && it->second.cleared_frame == motion_frame &&
                    !(it->second.hardware_seen && it->second.hardware_frame == motion_frame)) {
                    motion_source = it->second.texture;
                    // Depth selection can use an aspect-ratio match. A scene
                    // color sample must be from the exact transfer source.
                    hud_background = best->address == input &&
                                     it->second.background_frame == motion_frame;
                }
            } else if (again->has_motion) {
                motion_source = again->motion;
                hud_background = again->hud_background;
            }
            slot->has_motion = false;
            slot->hud_background = false;
            if (best != nullptr && top_picture && CollectMotion()) {
                // Logged when the reason the top screen's picture has (no) motion changes.
                const auto it = motion_textures.find((__bridge void*)best->color);
                const int reason =
                    motion_source != nil                       ? 0
                    : it == motion_textures.end()              ? 1
                    : it->second.cleared_frame != motion_frame ? 2
                                                               : 3;
                if (reason != motion_reason_logged) {
                    motion_reason_logged = reason;
                    static constexpr std::array<const char*, 4> REASONS{
                        "has them",
                        "has none: no draw of this frame had a motion attachment",
                        "has none: its motion was not cleared in this frame of motion",
                        "has none: a hardware vertex shader draw without motion outputs"};
                    LOG_INFO(Render,
                             "Game motion vectors: the top screen's picture {} (picture {}, {} "
                             "draws, motion frame {}, {}x{} copied from {:#010x} to {:#010x}, "
                             "copy {} of the top screen's in this frame; its motion last cleared "
                             "in motion frame {})",
                             REASONS[reason], slot->picture, best->draws, motion_frame,
                             config.output_width.Value(), config.output_height.Value(), input,
                             output, top_copies,
                             it == motion_textures.end() ? 0 : it->second.cleared_frame);
                }
            }
            if (motion_source != nil && CollectMotion()) {
                if (slot->motion == nil || slot->motion.width != motion_source.width ||
                    slot->motion.height != motion_source.height ||
                    slot->motion.pixelFormat != motion_source.pixelFormat) {
                    MTLTextureDescriptor* desc = [MTLTextureDescriptor
                        texture2DDescriptorWithPixelFormat:motion_source.pixelFormat
                                                     width:motion_source.width
                                                    height:motion_source.height
                                                 mipmapped:NO];
                    desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
                    desc.storageMode = MTLStorageModePrivate;
                    slot->motion = [motion_source.device newTextureWithDescriptor:desc];
                }
                // The 2D of another color buffer, the one copied out here (MotionTexture::
                // hud_frame), over the scene's motion.
                id<MTLTexture> marks = nil;
                if (best != nullptr) {
                    for (const auto& [color, entry] : motion_textures) {
                        if (color != (__bridge void*)best->color && entry.address == input &&
                            entry.hud_frame == motion_frame &&
                            entry.cleared_frame == motion_frame && entry.texture != nil && entry.texture.width == motion_source.width &&
                            entry.texture.height == motion_source.height) {
                            marks = entry.texture;
                            break;
                        }
                    }
                }
                if (slot->motion != nil) {
                    if (marks != nil && marks.pixelFormat == slot->motion.pixelFormat &&
                        EncodeMotionMerge(motion_source, marks, slot->motion)) {
                        motion_merges++;
                    } else {
                        [scheduler.BlitEncoder() copyFromTexture:motion_source
                                                       toTexture:slot->motion];
                    }
                    slot->has_motion = true;
                    // An independently composited buffer has no reliable underlay.
                    slot->hud_background = hud_background && marks == nil;
                }
            }
            // What this copy wrote over is gone: a snapshot there no longer is a picture on a
            // screen (they are found by what they wrote, see FindScreenDepth).
            for (auto& snapshot : depth_snapshots) {
                if (&snapshot != slot &&
                    Overlaps(snapshot.output, snapshot.out_bytes, output, output_bytes)) {
                    snapshot.output = 0;
                }
            }
            slot->output = output;
            slot->out_bytes = output_bytes;
            slot->input = input;
            slot->written = swap_frames;
        } else {
            slot->output = 0;
        }
    } else {
        // Nothing drawn with depth went into this picture (a 2D screen, a menu), over whatever
        // was there.
        for (auto& snapshot : depth_snapshots) {
            if (Overlaps(snapshot.output, snapshot.out_bytes, output, output_bytes)) {
                snapshot.output = 0;
            }
        }
    }
    depth_candidates.fill({});
    // The top screen's picture is out, with its motion copied: the next draws are the next frame
    // of the game's motion vectors (see EndOverlayFrame).
    if (picture_ends) {
        EndMotionFrame();
    }
}

void RasterizerMetal::FindScreenDepth(ScreenInfo& screen_info, PAddr framebuffer_addr,
                                      bool covers_surface) {
    screen_info.depth = nil;
    screen_info.motion = nil;
    screen_info.hud_background = false;
    screen_info.scene_color = nil;
    screen_info.jitter = {};
    screen_info.picture = 0;
    if (!SnapshotsWanted()) {
        return;
    }
    id<MTLTexture> shown = screen_info.texture;
    id<MTLTexture> depth = nil;
    bool flip = false;
    bool reversed = false;
    u32 draws = 0;
    f32 part_x = 1.0f;
    f32 part_y = 1.0f;
    const char* source = "";
    // A picture the game copied here with a display transfer: the depth saved then, when the
    // copy is the whole picture at the same proportions (its texture coordinates are then those
    // of the shown one). The framebuffer is where the copy wrote, or starts inside it (Mario Kart
    // 7 shows its top screen from 0x2000 bytes into each copy): the nearest such copy.
    const DepthSnapshot* found = nullptr;
    u32 nearest = std::numeric_limits<u32>::max();
    for (const auto& snapshot : depth_snapshots) {
        const auto offset = OffsetInto(snapshot.output, snapshot.out_bytes, framebuffer_addr);
        if (offset && *offset < nearest && snapshot.texture != nil && covers_surface &&
            SameAspect(snapshot.out_width, snapshot.out_height, shown.width, shown.height)) {
            nearest = *offset;
            found = &snapshot;
        }
    }
    if (found != nullptr) {
        const DepthSnapshot& snapshot = *found;
        depth = snapshot.texture;
        screen_info.motion = snapshot.has_motion ? snapshot.motion : nil;
        screen_info.hud_background = snapshot.hud_background;
        screen_info.scene_color = snapshot.scene_color;
        screen_info.jitter = snapshot.jitter;
        screen_info.picture = snapshot.picture;
        flip = snapshot.flip;
        part_x = snapshot.part_x;
        part_y = snapshot.part_y;
        reversed = snapshot.reversed;
        draws = snapshot.draws;
        source = "saved at the display transfer";
    }
    if (depth == nil) {
        // The game drew right into the picture that is shown.
        for (const auto& candidate : depth_candidates) {
            if (candidate.color == shown && candidate.draws >= 4 && candidate.draws > draws &&
                SameAspect(candidate.depth.width, candidate.depth.height, shown.width,
                           shown.height)) {
                depth = candidate.depth;
                reversed = candidate.greater > candidate.less;
                draws = candidate.draws;
                source = "drawn into the shown picture";
            }
        }
    }
    if (depth != nil) {
        screen_info.depth = depth;
        screen_info.depth_reversed = reversed;
        // The shown picture's coordinates in the part of the depth buffer the transfer copied.
        // The screens are stored rotated: the texture's x is in `top` and `bottom`, its y in
        // `left` and `right` (see AccelerateDisplay).
        const auto& tc = screen_info.texcoords;
        auto& dc = screen_info.depth_texcoords;
        dc.top = tc.top * part_x;
        dc.bottom = tc.bottom * part_x;
        dc.left = (flip ? 1.0f - tc.left : tc.left) * part_y;
        dc.right = (flip ? 1.0f - tc.right : tc.right) * part_y;
    }

    // Logged whenever what a screen gets changes.
    struct Logged {
        const ScreenInfo* screen;
        u64 signature;
    };
    static std::array<Logged, 3> logged{};
    // The screens of an earlier run of a game (another renderer) are not these: start over with
    // them, or the screens of this run are never logged.
    bool known_screen = false;
    for (const auto& entry : logged) {
        known_screen |= entry.screen == &screen_info || entry.screen == nullptr;
    }
    if (!known_screen) {
        logged.fill({});
    }
    const u64 signature =
        depth == nil ? 0
                     : ((static_cast<u64>(depth.width) << 40) ^
                        (static_cast<u64>(depth.height) << 20) ^ (source[0] == 's' ? 1 : 2) ^
                        (flip ? 4 : 0) ^ (reversed ? 8 : 0) ^ (1ULL << 63) ^
                        (static_cast<u64>(part_x * 1000.0f) << 4));
    for (auto& entry : logged) {
        if (entry.screen == &screen_info || entry.screen == nullptr) {
            if (entry.screen == nullptr || entry.signature != signature) {
                entry.screen = &screen_info;
                entry.signature = signature;
                if (depth == nil) {
                    LOG_INFO(Render,
                             "Frame generation depth: screen {:#010x} ({}x{}) gets none (no "
                             "picture drawn with depth matches it)",
                             framebuffer_addr, static_cast<u32>(shown.width),
                             static_cast<u32>(shown.height));
                } else {
                    LOG_INFO(Render,
                             "Frame generation depth: screen {:#010x} ({}x{}) gets a {}x{} "
                             "depth buffer ({}, {} draws{}, {:.0f}% x {:.0f}% of it), nearer is "
                             "{}",
                             framebuffer_addr, static_cast<u32>(shown.width),
                             static_cast<u32>(shown.height), static_cast<u32>(depth.width),
                             static_cast<u32>(depth.height), source, draws,
                             flip ? ", flipped like the picture" : "", part_x * 100.0f,
                             part_y * 100.0f, reversed ? "larger" : "smaller");
                }
            }
            break;
        }
    }
}

bool RasterizerMetal::AccelerateDisplayTransfer(const Pica::DisplayTransferConfig& config) {
    NoteCopiedPicture(config);
    SnapshotDepth(config);
    // What was redrawn for this framebuffer before is not its picture any more.
    const PAddr output = config.GetPhysicalOutputAddress();
    for (RedrawShown& shown : redraw_shown) {
        if (shown.output == output) {
            shown = {};
        }
    }
    if (redraw_for != nil) {
        runtime.Mirror(redraw_for, redraw_color);
    }
    const bool accelerated = res_cache.AccelerateDisplayTransfer(config);
    if (redraw_for != nil) {
        redraw_for = nil;
        const TextureRuntime::Mirrored pictures = runtime.TakeMirrored();
        if (accelerated && pictures.copy != nil) {
            RedrawShown* slot = &redraw_shown[0];
            for (RedrawShown& shown : redraw_shown) {
                if (shown.made < slot->made) {
                    slot = &shown;
                }
            }
            *slot = {output, pictures, ++redraw_number, swap_frames};
        } else {
            static u32 missed = 0;
            if (missed++ % 300 == 0) {
                LOG_WARNING(Render, "Redraw frames: a picture did not reach the screen's copy ({})",
                            missed);
            }
        }
    }
    // The first transfers show whether the game's display transfers run on the GPU at all.
    static u32 logged_transfers = 0;
    if (logged_transfers < 24) {
        logged_transfers++;
        LOG_INFO(Render, "Display transfer {:#010x} -> {:#010x} {}x{} -> {}x{}: {}",
                 config.GetPhysicalInputAddress(), config.GetPhysicalOutputAddress(),
                 config.input_width.Value(), config.input_height.Value(),
                 config.output_width.Value(), config.output_height.Value(),
                 accelerated ? "accelerated" : "NOT accelerated (CPU path)");
    }
    return accelerated;
}

bool RasterizerMetal::AccelerateTextureCopy(const Pica::DisplayTransferConfig& config) {
    return res_cache.AccelerateTextureCopy(config);
}

bool RasterizerMetal::AccelerateFill(const Pica::MemoryFillConfig& config) {
    return res_cache.AccelerateFill(config);
}

bool RasterizerMetal::AccelerateDisplay(const Pica::FramebufferConfig& config,
                                        PAddr framebuffer_addr, u32 pixel_stride,
                                        ScreenInfo& screen_info) {
    if (framebuffer_addr == 0) [[unlikely]] {
        return false;
    }

    VideoCore::SurfaceParams src_params;
    src_params.addr = framebuffer_addr;
    src_params.width = std::min(config.width.Value(), pixel_stride);
    src_params.height = config.height;
    src_params.stride = pixel_stride;
    src_params.is_tiled = false;
    src_params.pixel_format = VideoCore::PixelFormatFromGPUPixelFormat(config.color_format);
    src_params.UpdateParams();

    const auto [src_surface_id, src_rect] =
        res_cache.GetSurfaceSubRect(src_params, VideoCore::ScaleMatch::Ignore, true);

    if (!src_surface_id) {
        return false;
    }

    Surface& src_surface = res_cache.GetSurface(src_surface_id);
    const u32 scaled_width = src_surface.GetScaledWidth();
    const u32 scaled_height = src_surface.GetScaledHeight();

    screen_info.texcoords = Common::Rectangle<f32>(
        (float)src_rect.bottom / (float)scaled_height, (float)src_rect.left / (float)scaled_width,
        (float)src_rect.top / (float)scaled_height, (float)src_rect.right / (float)scaled_width);
    screen_info.texture = src_surface.Texture();
    screen_info.between = nil;
    for (const RedrawShown& shown : redraw_shown) {
        if (shown.pictures.destination == screen_info.texture && swap_frames - shown.made <= 4) {
            screen_info.between = shown.pictures.copy;
            screen_info.between_number = shown.number;
        }
    }
    screen_info.width = config.width;
    screen_info.height = config.height;
    // The depth buffer it was drawn with, for MetalFX frame interpolation. The candidates are
    // those of this frame until the next draw.
    FindScreenDepth(screen_info, framebuffer_addr,
                    src_rect.GetWidth() * 10 >= scaled_width * 9 &&
                        src_rect.GetHeight() * 10 >= scaled_height * 9);

    // Log what is displayed whenever it changes: a screen shown from a surface that is not at the
    // internal resolution looks blurry however it is scaled afterwards.
    struct Logged {
        const ScreenInfo* screen;
        u64 signature;
    };
    static std::array<Logged, 3> logged{};
    const u64 signature = (static_cast<u64>(screen_info.texture.width) << 40) |
                          (static_cast<u64>(screen_info.texture.height) << 16) |
                          static_cast<u64>(src_surface.res_scale);
    for (auto& entry : logged) {
        if (entry.screen == &screen_info || entry.screen == nullptr) {
            if (entry.signature != signature) {
                entry.screen = &screen_info;
                entry.signature = signature;
                LOG_INFO(Render,
                         "Display {:#010x} {}x{} fmt {}: surface res scale {} (setting {}x), "
                         "texture {}x{}, covers {}x{}",
                         framebuffer_addr, config.width.Value(), config.height.Value(),
                         static_cast<u32>(config.color_format.Value()), src_surface.res_scale,
                         Settings::values.resolution_factor.GetValue(),
                         static_cast<u32>(screen_info.texture.width),
                         static_cast<u32>(screen_info.texture.height), src_rect.GetWidth(),
                         src_rect.GetHeight());
            }
            break;
        }
    }
    return true;
}

} // namespace Metal
