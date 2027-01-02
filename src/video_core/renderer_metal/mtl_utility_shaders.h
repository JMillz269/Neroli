// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include <string_view>

// Metal Shading Language sources of the fixed utility programs used by the Metal renderer. Kept
// in a plain C++ header so they can be validated offline by CI (see tests/msl_corpus.cpp).

namespace Metal::Shaders {

/// Blits, partial clears and format reinterpretation.
constexpr std::string_view UTILITY = R"(
#include <metal_stdlib>
using namespace metal;

struct BlitParams {
    float4 src_rect; // Source coordinates (x0, y0, x1, y1) of the destination corners.
    float4 color;
    float depth;
    float lod;
    float2 pad;
};

struct BlitVOut {
    float4 position [[position]];
    float2 uv;
};

vertex BlitVOut blit_vs(uint vid [[vertex_id]], constant BlitParams& p [[buffer(0)]]) {
    float2 corner = float2(float(vid & 1u), float(vid >> 1u));
    BlitVOut o;
    // corner (0, 0) is the top-left of the viewport.
    o.position = float4(corner.x * 2.0f - 1.0f, 1.0f - corner.y * 2.0f, 0.0f, 1.0f);
    o.uv = mix(p.src_rect.xy, p.src_rect.zw, corner);
    return o;
}

fragment float4 blit_color_fs(BlitVOut in [[stage_in]], texture2d<float> src [[texture(0)]],
                              sampler s [[sampler(0)]]) {
    return src.sample(s, in.uv, level(0.0f));
}

struct DepthOut {
    float depth [[depth(any)]];
};

fragment DepthOut blit_depth_fs(BlitVOut in [[stage_in]], depth2d<float> src [[texture(0)]],
                                sampler s [[sampler(0)]]) {
    DepthOut o;
    o.depth = src.sample(s, in.uv, level(0.0f));
    return o;
}

fragment float4 clear_color_fs(constant BlitParams& p [[buffer(0)]]) {
    return p.color;
}

fragment DepthOut clear_depth_fs(constant BlitParams& p [[buffer(0)]]) {
    DepthOut o;
    o.depth = p.depth;
    return o;
}

// Reinterprets a D24S8 depth-stencil surface as RGBA8, matching the Vulkan backend's compute
// shader. src_rect.xy holds the offset to add to the destination pixel to get the source pixel.
fragment float4 d24s8_to_rgba8_fs(BlitVOut in [[stage_in]], depth2d<float> depth [[texture(0)]],
                                  texture2d<uint> stencil [[texture(1)]],
                                  constant BlitParams& p [[buffer(0)]]) {
    uint2 coord = uint2(int2(in.position.xy) + int2(p.src_rect.xy));
    uint depth_val = uint(depth.read(coord) * (exp2(32.0f) - 1.0f));
    uint stencil_val = stencil.read(coord).x;
    uint4 components = uint4(stencil_val, (uint3(depth_val) >> uint3(24u, 16u, 8u)) & 0xFFu);
    return float4(components) / 255.0f;
}

// Reinterprets the bits of a RGB565 (0), RGB5A1 (1) or RGBA4 (2) surface as another of these
// formats (Azahar's color16_reinterpret.frag). They are all stored as RGBA8 with the PICA's bits
// repeated into the low bits, so the 16 bits are taken from the high bits of each channel and
// laid out again. src_rect.xy holds the offset to add to the destination pixel to get the source
// pixel.
template <int SRC, int DST>
float4 color16_reinterpret(BlitVOut in, texture2d<float> source, constant BlitParams& p) {
    uint2 coord = uint2(int2(in.position.xy) + int2(p.src_rect.xy));
    uint4 color = uint4(round(source.read(coord) * 255.0f));
    uint raw;
    if (SRC == 0) {
        uint3 src = (color.rgb >> uint3(3u, 2u, 3u)) << uint3(11u, 5u, 0u);
        raw = src.r | src.g | src.b;
    } else if (SRC == 1) {
        uint4 src = (color >> uint4(3u, 3u, 3u, 7u)) << uint4(11u, 6u, 1u, 0u);
        raw = src.r | src.g | src.b | src.a;
    } else {
        uint4 src = (color >> 4u) << uint4(12u, 8u, 4u, 0u);
        raw = src.r | src.g | src.b | src.a;
    }
    // Repeat the bits as the PICA does.
    uint4 result;
    if (DST == 0) {
        uint3 dst = (uint3(raw) >> uint3(11u, 5u, 0u)) & uint3(0x1Fu, 0x3Fu, 0x1Fu);
        result = uint4((dst << uint3(3u, 2u, 3u)) | (dst >> uint3(2u, 4u, 2u)), 255u);
    } else if (DST == 1) {
        uint4 dst = (uint4(raw) >> uint4(11u, 6u, 1u, 0u)) & uint4(0x1Fu, 0x1Fu, 0x1Fu, 0x1u);
        result = uint4((dst.rgb << 3u) | (dst.rgb >> 2u), dst.a * 255u);
    } else {
        result = ((uint4(raw) >> uint4(12u, 8u, 4u, 0u)) & 0xFu) * 17u;
    }
    return float4(result) / 255.0f;
}

#define COLOR16_REINTERPRET(name, src, dst)                                                       \
    fragment float4 name(BlitVOut in [[stage_in]], texture2d<float> source [[texture(0)]],       \
                         constant BlitParams& p [[buffer(0)]]) {                                 \
        return color16_reinterpret<src, dst>(in, source, p);                                      \
    }
COLOR16_REINTERPRET(rgb565_to_rgb5a1_fs, 0, 1)
COLOR16_REINTERPRET(rgb565_to_rgba4_fs, 0, 2)
COLOR16_REINTERPRET(rgb5a1_to_rgb565_fs, 1, 0)
COLOR16_REINTERPRET(rgb5a1_to_rgba4_fs, 1, 2)
COLOR16_REINTERPRET(rgba4_to_rgb565_fs, 2, 0)
COLOR16_REINTERPRET(rgba4_to_rgb5a1_fs, 2, 1)
)";

/// Depth-stencil blits, requires stencil export support ([[stencil]]).
constexpr std::string_view STENCIL = R"(
#include <metal_stdlib>
using namespace metal;

struct BlitVOut {
    float4 position [[position]];
    float2 uv;
};

struct BlitParams {
    float4 src_rect;
    float4 color;
    float depth;
    float lod;
    float2 pad;
};

struct DepthStencilOut {
    float depth [[depth(any)]];
    uint stencil [[stencil]];
};

fragment DepthStencilOut blit_depth_stencil_fs(BlitVOut in [[stage_in]],
                                               depth2d<float> src [[texture(0)]],
                                               texture2d<uint> stencil [[texture(1)]],
                                               sampler s [[sampler(0)]]) {
    DepthStencilOut o;
    o.depth = src.sample(s, in.uv, level(0.0f));
    uint2 size = uint2(stencil.get_width(), stencil.get_height());
    uint2 coord = min(uint2(clamp(in.uv, 0.0f, 1.0f) * float2(size)), size - 1u);
    o.stencil = stencil.read(coord).x;
    return o;
}
)";

/// Presentation of the 3DS screens to the CAMetalLayer.
constexpr std::string_view PRESENT = R"(
#include <metal_stdlib>
using namespace metal;

struct PresentUniforms {
    float4 o_resolution; // layout width, height, 1/width, 1/height
    float4 fill_color;
    int use_fill;
    int reverse_interlaced;
    float interlace_rows; // stereo screens: the extent the interlacing alternates over
    int interlace_use_y;  // 1 when the rows run along the texture's y axis (upscaled screens)
    int effect;           // post-processing: 0 none, 1 sharpen, 2 LCD grid, 3 scanlines
    int anaglyph_mode;    // 0 Dubois, 1 gray, 2 half color, 3 color
    int sharp_pixels;     // 1: the screen's pixels stay crisp when it is enlarged ("sharp bilinear")
    int sharpness;        // 0 off (effect 1 uses its own amount), 1-100: sharpening amount in percent
    int sharpen_method;   // 0 unsharp mask, 1 contrast adaptive sharpening
    int scale_filter;     // when a screen is enlarged: 0 bilinear, 1 bicubic (Catmull-Rom), 2 Lanczos
    int grid_strength;    // LCD grid: 0 the default depth, 1-100 how dark the gaps are
    int saturation;       // color adjustment, -100 to 100 (0 none)
    int contrast;
    int brightness;
    int pad0;
    int pad1;
};

struct PresentVertex {
    float2 position;
    float2 tex_coord;
};

struct PresentVOut {
    float4 position [[position]];
    float2 tex_coord;
};

vertex PresentVOut present_vs(uint vid [[vertex_id]],
                              constant PresentVertex* vertices [[buffer(0)]],
                              constant PresentUniforms& u [[buffer(1)]]) {
    PresentVOut o;
    float2 pos = vertices[vid].position;
    // Layout coordinates have the origin at the top-left corner and +Y pointing down.
    o.position = float4(pos.x * 2.0f * u.o_resolution.z - 1.0f,
                        1.0f - pos.y * 2.0f * u.o_resolution.w, 0.0f, 1.0f);
    o.tex_coord = vertices[vid].tex_coord;
    return o;
}

// Bicubic (Catmull-Rom) filtering in nine bilinear reads. Keeps edges crisper than bilinear when
// a screen is enlarged. It can ring a little at hard edges, so the result is clamped.
float3 present_catmull_rom(texture2d<float> tex, sampler s, float2 uv) {
    float2 size = float2(tex.get_width(), tex.get_height());
    float2 pos = uv * size;
    float2 center = floor(pos - 0.5f) + 0.5f;
    float2 f = pos - center;
    float2 w0 = f * (-0.5f + f * (1.0f - 0.5f * f));
    float2 w1 = 1.0f + f * f * (-2.5f + 1.5f * f);
    float2 w2 = f * (0.5f + f * (2.0f - 1.5f * f));
    float2 w3 = f * f * (-0.5f + 0.5f * f);
    float2 w12 = w1 + w2;
    float2 t0 = (center - 1.0f) / size;
    float2 t12 = (center + w2 / w12) / size;
    float2 t3 = (center + 2.0f) / size;
    float3 result =
        (tex.sample(s, float2(t0.x, t0.y)).rgb * w0.x + tex.sample(s, float2(t12.x, t0.y)).rgb * w12.x +
         tex.sample(s, float2(t3.x, t0.y)).rgb * w3.x) * w0.y +
        (tex.sample(s, float2(t0.x, t12.y)).rgb * w0.x + tex.sample(s, float2(t12.x, t12.y)).rgb * w12.x +
         tex.sample(s, float2(t3.x, t12.y)).rgb * w3.x) * w12.y +
        (tex.sample(s, float2(t0.x, t3.y)).rgb * w0.x + tex.sample(s, float2(t12.x, t3.y)).rgb * w12.x +
         tex.sample(s, float2(t3.x, t3.y)).rgb * w3.x) * w3.y;
    return clamp(result, 0.0f, 1.0f);
}

// The four weights of Lanczos (two lobes) for the texels at -1, 0, 1 and 2 around a sample point
// that is f (0 to 1) past the center of texel 0. The sines are the same for all four texels up to
// a sign (sin(pi (f - i)) is sin(pi f) with the sign of i), so three sine and cosine calls give all
// four weights instead of eight.
float4 present_lanczos_weights(float f) {
    const float pi = 3.14159265f;
    const float a = sin(pi * f);
    const float b = sin(pi * 0.5f * f);
    const float c = cos(pi * 0.5f * f);
    const float k = 2.0f / (pi * pi);
    float4 w;
    w.x = -k * a * c / ((f + 1.0f) * (f + 1.0f));
    w.y = f < 1e-4f ? 1.0f : k * a * b / (f * f);
    w.z = (1.0f - f) < 1e-4f ? 1.0f : k * a * c / ((f - 1.0f) * (f - 1.0f));
    w.w = -k * a * b / ((f - 2.0f) * (f - 2.0f));
    return w;
}

// Lanczos (two lobes) over the 4x4 nearest texels: sharper than bicubic, a little more ringing.
// The weights are separable: four for x and four for y, multiplied per texel.
float3 present_lanczos(texture2d<float> tex, float2 uv) {
    constexpr sampler nearest_sampler(filter::nearest, address::clamp_to_edge);
    float2 size = float2(tex.get_width(), tex.get_height());
    float2 pos = uv * size;
    float2 base = floor(pos - 0.5f);
    float2 f = pos - base - 0.5f;
    float4 wx = present_lanczos_weights(f.x);
    float4 wy = present_lanczos_weights(f.y);
    half3 sum = half3(0.0h);
    for (int j = 0; j < 4; j++) {
        for (int i = 0; i < 4; i++) {
            float2 texel = base + float2(i - 1, j - 1);
            sum += half3(tex.sample(nearest_sampler, (texel + 0.5f) / size).rgb) *
                   half(wx[i] * wy[j]);
        }
    }
    const float total = (wx.x + wx.y + wx.z + wx.w) * (wy.x + wy.y + wy.z + wy.w);
    return clamp(float3(sum) / max(total, 1e-4f), 0.0f, 1.0f);
}

// Contrast adaptive sharpening of a pixel from its four neighbours, strength 0 to 1: sharpens
// where the picture is soft and leaves strong edges alone (fewer halos than an unsharp mask).
//
// After AMD FidelityFX CAS (https://github.com/GPUOpen-Effects/FidelityFX-CAS):
// Copyright (c) 2017-2019 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
static half3 cas_sharpen(half3 center, half3 left, half3 right, half3 up, half3 down,
                         float strength) {
    half3 mn = min(min(min(left, right), min(up, down)), center);
    half3 mx = max(max(max(left, right), max(up, down)), center);
    half3 amp = sqrt(clamp(min(mn, half(2.0f) - mx) / max(mx, half(0.001f)), half(0.0f),
                           half(1.0f)));
    half peak = half(-1.0f / mix(8.0f, 5.0f, strength));
    half3 w = amp * peak;
    return clamp((center + (left + right + up + down) * w) / (half(1.0f) + half(4.0f) * w),
                 half(0.0f), half(1.0f));
}

// A screen shown smaller than it is drawn by more than 2x (an internal resolution above the
// display's: supersampling): one bilinear sample reads only 2x2 of the texels under the display
// pixel and skips the rest, which shimmers and loses the smoothing the higher resolution paid
// for. This averages all of them: bilinear samples placed every 2 texels each average a 2x2
// block, spread over the pixel's footprint (texels it covers along each axis).
static float3 present_area(texture2d<float> screen, sampler s, float2 uv, float2 footprint) {
    const float2 size = float2(screen.get_width(), screen.get_height());
    const int2 taps = int2(clamp(ceil(footprint * 0.5f), float2(1.0f), float2(8.0f)));
    const float2 step = footprint / float2(taps) / size;
    const float2 start = uv - 0.5f * footprint / size + 0.5f * step;
    float3 sum = float3(0.0f);
    for (int y = 0; y < taps.y; y++) {
        for (int x = 0; x < taps.x; x++) {
            sum += screen.sample(s, start + float2(x, y) * step).rgb;
        }
    }
    return sum / float(taps.x * taps.y);
}

fragment float4 present_fs(PresentVOut in [[stage_in]], texture2d<float> screen [[texture(0)]],
                           sampler s [[sampler(0)]], constant PresentUniforms& u [[buffer(1)]]) {
    if (u.use_fill != 0) {
        return u.fill_color;
    }
    float2 uv = in.tex_coord;
    if (u.sharp_pixels != 0) {
        // Sharp bilinear: inside a source pixel the color is flat, and only about one display
        // pixel at its edge blends with the next one. That keeps pixels crisp at any scale
        // without the unevenly wide pixels of plain nearest filtering.
        float2 size = float2(screen.get_width(), screen.get_height());
        float2 p = uv * size;
        float2 scale = 1.0f / max(fwidth(p), float2(1e-5f));
        float2 base = floor(p);
        float2 blend = clamp((p - base - 0.5f) * scale + 0.5f, 0.0f, 1.0f);
        uv = (base + blend) / size;
    }
    // Texels under this display pixel along each texture axis (rotated screens included).
    const float2 footprint =
        fwidth(in.tex_coord * float2(screen.get_width(), screen.get_height()));
    float3 color;
    if (u.sharp_pixels == 0 && max(footprint.x, footprint.y) > 2.0f) {
        color = present_area(screen, s, uv, footprint);
    } else if (u.sharp_pixels == 0 && u.scale_filter == 1) {
        color = present_catmull_rom(screen, s, uv);
    } else if (u.sharp_pixels == 0 && u.scale_filter == 2) {
        color = present_lanczos(screen, uv);
    } else {
        color = screen.sample(s, uv).rgb;
    }
    // Sharpening. The effect "Sharpen" has a fixed amount, the sharpness setting an adjustable
    // one (and works with the other effects and MetalFX).
    const float amount = u.sharpness > 0 ? float(u.sharpness) * 0.015f
                                         : (u.effect == 1 ? 0.8f : 0.0f);
    if (amount > 0.0f) {
        float2 texel = 1.0f / float2(screen.get_width(), screen.get_height());
        // The arithmetic is half precision (twice the rate on this GPU), the coordinates stay
        // full precision.
        half3 center = half3(color);
        half3 right = half3(screen.sample(s, uv + float2(texel.x, 0.0f)).rgb);
        half3 left = half3(screen.sample(s, uv - float2(texel.x, 0.0f)).rgb);
        half3 down = half3(screen.sample(s, uv + float2(0.0f, texel.y)).rgb);
        half3 up = half3(screen.sample(s, uv - float2(0.0f, texel.y)).rgb);
        if (u.sharpen_method == 1) {
            // Contrast adaptive sharpening (cas_sharpen): sharpens where the picture is soft and
            // leaves strong edges alone, so there are fewer halos than with the unsharp mask. The
            // amount (0.015 per percent) maps to its strength 0 to 1.
            center = cas_sharpen(center, left, right, up, down, clamp(amount / 1.2f, 0.0f, 1.0f));
        } else {
            // Unsharp mask: add the difference to the average of the four neighbours.
            half3 around = right + left + down + up;
            center = clamp(center + (center - around * half(0.25f)) * half(amount), half(0.0f),
                           half(1.0f));
        }
        color = float3(center);
    }
    if (u.effect == 2) {
        // LCD grid: darken the gaps between the pixels of the console's screen.
        float2 cell = fract(in.tex_coord * float2(screen.get_width(), screen.get_height()));
        float2 edge = smoothstep(0.0f, 0.18f, cell) * smoothstep(0.0f, 0.18f, 1.0f - cell);
        const float depth = u.grid_strength > 0 ? float(u.grid_strength) * 0.008f : 0.45f;
        color *= mix(1.0f - depth, 1.0f, edge.x * edge.y);
    } else if (u.effect == 3) {
        // Scanlines: every other row of the console's screen is a little darker.
        float row = fract(in.tex_coord.y * float(screen.get_height()));
        color *= mix(0.6f, 1.0f, smoothstep(0.0f, 0.5f, row) * smoothstep(0.0f, 0.5f, 1.0f - row));
    }
    // Color adjustment (half precision).
    if (u.saturation != 0 || u.contrast != 0 || u.brightness != 0) {
        half3 c = half3(color);
        const half luma = dot(c, half3(0.2126h, 0.7152h, 0.0722h));
        c = mix(half3(luma), c, half(1.0f + float(u.saturation) * 0.01f));
        c = (c - half(0.5f)) * half(1.0f + float(u.contrast) * 0.01f) + half(0.5f);
        c += half(float(u.brightness) * 0.005f);
        color = float3(clamp(c, half(0.0f), half(1.0f)));
    }
    return float4(color, 1.0f);
}

// Red/cyan anaglyph from the left (texture 0) and right (texture 1) eye, same matrices as the
// other backends.
fragment float4 present_anaglyph_fs(PresentVOut in [[stage_in]], texture2d<float> left [[texture(0)]],
                                    texture2d<float> right [[texture(1)]],
                                    sampler s [[sampler(0)]],
                                    constant PresentUniforms& u [[buffer(1)]]) {
    const float3x3 l = float3x3(float3(0.437, 0.449, 0.164), float3(-0.062, -0.062, -0.024),
                                float3(-0.048, -0.050, -0.017));
    const float3x3 r = float3x3(float3(-0.011, -0.032, -0.007), float3(0.377, 0.761, 0.009),
                                float3(-0.026, -0.093, 1.234));
    float4 color_l = left.sample(s, in.tex_coord);
    float4 color_r = right.sample(s, in.tex_coord);
    const float3 luma = float3(0.299f, 0.587f, 0.114f);
    if (u.anaglyph_mode == 1) {
        // Gray: both eyes as luminance, red from the left and cyan from the right.
        return float4(dot(color_l.rgb, luma), dot(color_r.rgb, luma), dot(color_r.rgb, luma),
                      1.0f);
    } else if (u.anaglyph_mode == 2) {
        // Half color: the left eye as luminance, the right eye in color.
        return float4(dot(color_l.rgb, luma), color_r.g, color_r.b, 1.0f);
    } else if (u.anaglyph_mode == 3) {
        // Color: red from the left eye, green and blue from the right eye.
        return float4(color_l.r, color_r.g, color_r.b, 1.0f);
    }
    return float4(color_l.rgb * l + color_r.rgb * r, 1.0f);
}

// Interleaves the eyes row by row.
fragment float4 present_interlaced_fs(PresentVOut in [[stage_in]],
                                      texture2d<float> left [[texture(0)]],
                                      texture2d<float> right [[texture(1)]],
                                      sampler s [[sampler(0)]],
                                      constant PresentUniforms& u [[buffer(1)]]) {
    float screen_row = u.interlace_rows * (u.interlace_use_y != 0 ? in.tex_coord.y : in.tex_coord.x);
    float3 color = (int(screen_row) % 2 == u.reverse_interlaced)
                       ? left.sample(s, in.tex_coord).rgb
                       : right.sample(s, in.tex_coord).rgb;
    return float4(color, 1.0f);
}

// Frame generation: the real frame over the made one where no motion explains the change between
// the two real frames (MetalFX would morph one into the other there). The texture coordinates are
// those of the area in the made frame; fill_color holds the area's place in the real picture
// (x, y, width, height, as texture coordinates). The misfit texture has one value per 8x8 block:
// the average luma difference of its best match.
fragment float4 made_fallback_fs(PresentVOut in [[stage_in]], texture2d<float> real [[texture(0)]],
                                 texture2d<float> misfit [[texture(1)]],
                                 constant PresentUniforms& u [[buffer(1)]],
                                 constant float4& game_area [[buffer(2)]]) {
    // The area with the game's own motion (shares of the frame generation area) is left alone.
    if (game_area.z > 0.0f && all(in.tex_coord >= game_area.xy) &&
        all(in.tex_coord <= game_area.xy + game_area.zw)) {
        discard_fragment();
    }
    constexpr sampler linear_sampler(filter::linear, address::clamp_to_edge);
    const float2 step = 1.0f / float2(misfit.get_width(), misfit.get_height());
    float m = 0.0f;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            m = max(m, misfit.sample(linear_sampler, in.tex_coord + float2(x, y) * step).r);
        }
    }
    const float show = smoothstep(0.08f, 0.18f, m);
    if (show <= 0.0f) {
        discard_fragment();
    }
    const float2 uv = u.fill_color.xy + in.tex_coord * u.fill_color.zw;
    return float4(real.sample(linear_sampler, uv).rgb, show);
}

// Diagnostic: the game's motion vectors over the screen. Red to the right, green downwards (by
// where the pixel was in the frame before), stronger the further it moved; still pixels stay
// clear.
fragment float4 motion_view_fs(PresentVOut in [[stage_in]], texture2d<float> motion [[texture(0)]]) {
    constexpr sampler nearest_sampler(filter::nearest, address::clamp_to_edge);
    const float2 raw = motion.sample(nearest_sampler, in.tex_coord).rg;
    if (abs(raw.x) > 10000.0f) {
        // The 2D mark (MSL::MOTION_OVERLAY_MARK): white, frame generation shows the real frame.
        return float4(1.0f, 1.0f, 1.0f, 0.55f);
    }
    // In pixels of the render target: 16 of them is full color.
    const float2 m = raw / 16.0f;
    const float strength = clamp(length(m), 0.0f, 1.0f);
    if (strength < 0.02f) {
        discard_fragment();
    }
    return float4(0.5f + 0.5f * clamp(m.x, -1.0f, 1.0f), 0.5f + 0.5f * clamp(m.y, -1.0f, 1.0f),
                  1.0f - 0.5f * strength, 0.75f * strength);
}

// The game's motion vectors of a screen drawn into the motion input of MetalFX frame interpolation
// (RG16Float, pixels of that input). The motion is stored in pixels of the game's render target;
// this quad maps the input's pixels to the render target's texture coordinates (rotated, maybe
// flipped, cropped and scaled), and how they change from one pixel to the next (constant over
// the quad) turns the one into the other.
// Also the per-pixel masks (RG8). The first: where text, menus and HUDs were drawn over the picture
// (the 2D mark, MSL::MOTION_OVERLAY_MARK, more than MSL::MOTION_OVERLAY_THRESHOLD). Those pixels
// get no motion, and the made frame shows the real frame there (made_overlay_fs). The second: where
// one motion cannot be right for all that shows, or is a guess (made_check_fs): layers one can see
// through, whose pixels have their own motion or that of what is behind them, whichever shows more,
// and draws without a sure match in the frame before (the third and the fourth channel of the
// game's motion, see the generator's motion_output 1 and 3; with only two of them there are none).
struct GameMotionOut {
    float2 motion [[color(0)]];
    float2 mask [[color(1)]];
};

static GameMotionOut game_motion_layout(PresentVOut in, texture2d<float> motion, float2 jx,
                                        float2 jy, bool validate, bool reject_guesses) {
    constexpr sampler nearest_sampler(filter::nearest, address::clamp_to_edge);
    const float4 here = motion.sample(nearest_sampler, in.tex_coord);
    const float2 m = here.rg;
    GameMotionOut out;
    out.motion = float2(0.0f);
    // Half a pixel of the input to each side as well, so thin strokes of letters are not missed
    // when the input is smaller than the game's picture.
    bool is_2d = abs(m.x) > 10000.0f;
    bool unsure = here.b > 0.99f || here.a > 1.02f;
    // motion_output 1 marks an ambiguous geometry match with alpha 2. A sprite
    // carries its depth in blue and a translucent layer can raise alpha slightly.
    // Only test the center. A neighboring guess must not freeze a trusted surface.
    const bool guessed = reject_guesses && here.a >= 1.5f && here.b < 0.99f;
    bool corroborated = false;
    float nearest_error = 1e20f;
    int neighbors = 0;
    for (int i = 0; i < 4; ++i) {
        const float2 offset = ((i & 1) != 0 ? 0.5f : -0.5f) * jx + ((i & 2) != 0 ? 0.5f : -0.5f) * jy;
        const float4 near = motion.sample(nearest_sampler, in.tex_coord + offset);
        // Reuse the mask taps. At a silhouette even one nearby vector supporting
        // the center is enough. Never average foreground and background motion.
        if (validate && all(abs(near.rg) < 10000.0f)) {
            const float2 error = near.rg - m;
            const float error2 = dot(error, error);
            nearest_error = min(nearest_error, error2);
            // A whole repeated mesh can share the same wrong motion. Only a
            // confident sample within two source pixels can confirm the guess.
            if (guessed && near.a >= 0.99f && near.a <= 1.02f && near.b < 0.99f &&
                error2 <= 4.0f) {
                corroborated = true;
            }
            ++neighbors;
        }
        is_2d = is_2d || abs(near.r) > 10000.0f;
        unsure = unsure || near.b > 0.99f || near.a > 1.02f;
    }
    out.mask = float2(is_2d ? 1.0f : 0.0f, unsure ? 1.0f : 0.0f);
    if (abs(m.x) > 10000.0f || (guessed && !corroborated)) {
        return out;
    }
    const float2 duv = m / float2(motion.get_width(), motion.get_height());
    if (validate) {
        const float2 previous = in.tex_coord + duv;
        // A newly exposed pixel has no previous sample. Also reject isolated
        // jumps (>8 source pixels and >half the motion) with no local support.
        const bool isolated = neighbors >= 3 && nearest_error > max(64.0f, 0.25f * dot(m, m));
        if (!all(previous >= 0.0f) || !all(previous <= 1.0f) || isolated) {
            out.mask.y = 1.0f;
            return out;
        }
    }
    // Solve jx * d.x + jy * d.y = duv for the move d in pixels of the input.
    const float det = jx.x * jy.y - jy.x * jx.y;
    if (abs(det) < 1e-12f) {
        return out;
    }
    out.motion =
        float2((duv.x * jy.y - jy.x * duv.y) / det, (jx.x * duv.y - duv.x * jx.y) / det);
    return out;
}

fragment GameMotionOut game_motion_layout_fs(PresentVOut in [[stage_in]],
                                             texture2d<float> motion [[texture(0)]]) {
    return game_motion_layout(in, motion, dfdx(in.tex_coord), dfdy(in.tex_coord), true, false);
}

// Second draw in the existing downsample pass. Only replace the first HUD
// fragment's pixels, using the same five nearest taps as game_motion_layout.
// Interpolating the packed tag itself would mix it with neighboring vectors.
fragment float4 hud_background_fs(PresentVOut in [[stage_in]],
                                   texture2d<float> motion [[texture(0)]]) {
    constexpr sampler nearest_s(filter::nearest, address::clamp_to_edge);
    const float2 dx = 0.5f * dfdx(in.tex_coord);
    const float2 dy = 0.5f * dfdy(in.tex_coord);
    for (int i = 0; i < 5; ++i) {
        const float2 offset = i == 0 ? float2(0.0f)
                                     : ((i & 1) != 0 ? dx : -dx) + ((i & 2) != 0 ? dy : -dy);
        const float3 tag = motion.sample(nearest_s, in.tex_coord + offset).rgb;
        if (tag.r <= -32768.0f && tag.r >= -49152.0f && tag.b <= -1.0f && tag.b >= -2.0f) {
            return float4((-tag.r - 32768.0f) / 16384.0f, tag.g, -tag.b - 1.0f, 1.0f);
        }
        if (abs(tag.r) > 10000.0f) {
            break; // Mask only. A later layer invalidated the saved color.
        }
    }
    discard_fragment();
    return float4(0.0f);
}

// Keep the same HUD footprint without writing into the optical flow texture.
fragment float2 hud_mask_fs(PresentVOut in [[stage_in]], texture2d<float> motion [[texture(0)]]) {
    return game_motion_layout(in, motion, dfdx(in.tex_coord), dfdy(in.tex_coord), false, false).mask;
}

// The per-pixel 2D mask over a made frame: where the real frame after it or the one before it
// has text, a menu or a HUD (game_motion_layout_fs), the real frame after it is shown instead of
// what MetalFX made. 2D changes at the game's own frame rate and is never scrambled; the 3D
// picture around it keeps all made frames. use_fill: the mask of the frame before is valid.
// Also next to the 2D, where the picture moves: MetalFX takes a made pixel from the real frames
// half its motion away to either side, and where that is the 2D it made a copy of it there, moved
// by the scene's motion (a second, broken A button beside the one of Majora's Mask while the
// camera turns). With paired depth these pixels request midpoint repair. The other paths
// show the real frame there, fading out to the motion's full length.
// How much of the real frame each pixel shows is worked out at the size of the masks (that of
// the interpolation's input) by made_overlay_alpha_fs, and made_overlay_fs only looks it up for
// each pixel of the screen.
static float made_overlay_mask(texture2d<float> mask_now, texture2d<float> mask_before,
                               bool before, float2 uv) {
    constexpr sampler linear_sampler(filter::linear, address::clamp_to_edge);
    float value = mask_now.sample(linear_sampler, uv).r;
    if (before) {
        value = max(value, mask_before.sample(linear_sampler, uv).r);
    }
    return value;
}

// Whether the picture jumped from the real frame before to this one (a cut to another camera, a
// door), drawn into one pixel: 1 when it did. Nothing moved from the one to the other then, and
// the made frame would be a mix of both, on screen for a moment. The game's motion says where each
// of 336 points was in the frame before. In a scene that goes on nearly all of them look the same
// there, however fast it moves; after a jump many do not, or most are said to come from out of
// view. (Two places with the same sky and ground can pass for one: the mix hardly shows then.)
// area: the part with the game's motion (its corner and size).
fragment float made_cut_fs(PresentVOut in [[stage_in]], texture2d<float> now [[texture(0)]],
                           texture2d<float> before [[texture(1)]],
                           texture2d<float> motion [[texture(2)]],
                           texture2d<float> mask [[texture(3)]],
                           constant float4& area [[buffer(2)]]) {
    constexpr sampler nearest_sampler(filter::nearest, address::clamp_to_edge);
    constexpr sampler linear_sampler(filter::linear, address::clamp_to_edge);
    const float2 size = float2(motion.get_width(), motion.get_height());
    const float2 step = 1.5f / size;
    float points = 0.0f;
    float arrived = 0.0f;
    float changed = 0.0f;
    for (int y = 0; y < 14; ++y) {
        for (int x = 0; x < 24; ++x) {
            const float2 p =
                area.xy + (float2(float(x), float(y)) + 0.5f) / float2(24.0f, 14.0f) * area.zw;
            if (mask.sample(nearest_sampler, p).r > 0.1f) {
                continue; // Text, a menu or a HUD, which has no motion
            }
            points += 1.0f;
            const float2 q = p + motion.sample(nearest_sampler, p).rg / size;
            const float2 inside = (q - area.xy) / area.zw;
            if (inside.x < 0.0f || inside.y < 0.0f || inside.x > 1.0f || inside.y > 1.0f) {
                arrived += 1.0f;
                continue;
            }
            float3 a = float3(0.0f);
            float3 b = float3(0.0f);
            for (int i = 0; i < 4; ++i) {
                const float2 offset =
                    float2((i & 1) != 0 ? step.x : -step.x, (i & 2) != 0 ? step.y : -step.y);
                a += 0.25f * now.sample(linear_sampler, p + offset).rgb;
                b += 0.25f * before.sample(linear_sampler, q + offset).rgb;
            }
            const float3 d = abs(a - b);
            changed += max(d.x, max(d.y, d.z)) > 0.08f ? 1.0f : 0.0f;
        }
    }
    if (points < 40.0f) {
        return 0.0f;
    }
    return max(smoothstep(0.55f, 0.65f, arrived / points),
               smoothstep(0.4f, 0.5f, changed / max(points - arrived, 1.0f)));
}

// Whether a made frame can be right, one pixel for each 4x4 of the masks: how far it is off (the
// first channel, 0 to 1). The second channel holds local errors with paired depth, otherwise
// uncertain motion or transparency. The motion says where a pixel was in the frame before:
//  - What a made pixel shows has to be in one of the two real frames, half its motion away. MetalFX
//    fills in what it finds no match for with what was there before that: an old floor in a white
//    one, for one frame.
//  - Where the masks say so, both real frames have to look the same at the two ends of the motion.
//    Of an item box in Mario Kart 7 a part moved with the box and the rest with the road behind it.
//  - Elsewhere it is enough that the made pixel looks like either end: what appears from behind
//    something is in one of the two only, and MetalFX knows how to take it from there.
// use_fill: the masks of the frame before are there. fill_color.xy: the size of the masks.
struct MadeBox {
    float3 low;
    float3 high;
    float3 mean;
};

static MadeBox made_box(texture2d<float> picture, float2 at, float2 step) {
    constexpr sampler linear_sampler(filter::linear, address::clamp_to_edge);
    MadeBox box;
    box.low = float3(1e9f);
    box.high = float3(-1e9f);
    box.mean = float3(0.0f);
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            const float3 color =
                picture.sample(linear_sampler, at + float2(float(x), float(y)) * step).rgb;
            box.low = min(box.low, color);
            box.high = max(box.high, color);
            box.mean += color / 9.0f;
        }
    }
    return box;
}

static float made_outside(float3 color, float3 low, float3 high) {
    const float3 d = max(max(low - color, color - high), float3(0.0f));
    return max(d.x, max(d.y, d.z));
}

static bool made_unsure(texture2d<float> mask, float2 at, float2 step) {
    constexpr sampler linear_sampler(filter::linear, address::clamp_to_edge);
    float value = 0.0f;
    for (int i = 0; i < 4; ++i) {
        const float2 offset =
            float2((i & 1) != 0 ? step.x : -step.x, (i & 2) != 0 ? step.y : -step.y);
        value = max(value, mask.sample(linear_sampler, at + offset).g);
    }
    return value > 0.2f; // (One of the four pixels each of them looks at)
}

// Layout depth is normalized with nearer values larger. A relative threshold
// keeps distant geometry useful, with a floor for half-precision rounding.
static float made_depth_gap(float a, float b) {
    const float scale = max(0.002f, max(a, b));
    return smoothstep(0.035f, 0.14f, abs(a - b) / scale);
}

static float made_color_gap(float3 a, float3 b) {
    const float3 d = abs(a - b);
    return max(d.r, max(d.g, d.b));
}

// A repeated mesh can give a whole patch the same wrong vector. Compare the
// projected surface with the stationary alternative in interpolation pixels,
// after rotation and scaling. A nearer old surface can simply be an occluder.
fragment GameMotionOut midpoint_motion_fs(PresentVOut in [[stage_in]],
                                          texture2d<float> motion [[texture(0)]],
                                          texture2d<float> now [[texture(1)]],
                                          texture2d<float> before [[texture(2)]],
                                          texture2d<float> z_now [[texture(3)]],
                                          texture2d<float> z_before [[texture(4)]],
                                          constant PresentUniforms& u [[buffer(1)]]) {
    constexpr sampler nearest_s(filter::nearest, address::clamp_to_edge);
    constexpr sampler linear_s(filter::linear, address::clamp_to_edge);
    GameMotionOut out =
        game_motion_layout(in, motion, dfdx(in.tex_coord), dfdy(in.tex_coord), true, true);
    if (u.use_fill == 0 || out.mask.r > 0.0f || dot(out.motion, out.motion) <= 4.0f) {
        return out;
    }
    const float2 projected = in.position.xy + out.motion;
    if (!all(projected >= u.fill_color.xy + 0.5f) ||
        !all(projected <= u.fill_color.zw - 0.5f)) {
        out.motion = float2(0.0f);
        out.mask.g = 1.0f;
        return out;
    }
    const float2 p = in.position.xy * u.o_resolution.zw;
    const float2 q = projected * u.o_resolution.zw;
    const float z = z_now.sample(nearest_s, p).r;
    const float old_z = z_before.sample(nearest_s, q).r;
    if (old_z < z && made_depth_gap(z, old_z) > 0.9f &&
        made_depth_gap(z, z_before.sample(nearest_s, p).r) < 0.1f) {
        const float3 current = now.sample(nearest_s, p).rgb;
        if (made_color_gap(current, before.sample(linear_s, q).rgb) > 0.18f &&
            made_color_gap(current, before.sample(nearest_s, p).rgb) < 0.045f) {
            out.motion = float2(0.0f);
            out.mask.g = 1.0f;
        }
    }
    return out;
}

// Shared by the low-resolution check and the full-resolution repair. Motion
// points from current to previous. The two samples at p +/- shift must belong
// to the same surface, except where only one frame sees the background.
struct MadeWarp {
    float2 shift;
    float old_weight; // 0 or 1 for one visible endpoint, 0.5 for both
    bool valid;
};

static bool made_in_bounds(float2 p, float2 shift) {
    return all(abs(shift) < min(p, 1.0f - p)) && all(abs(shift) <= 0.125f);
}

// A nearby vector is only a proposal. It must project the same surface onto
// this midpoint from both endpoints, with support at the actual current texel.
static MadeWarp made_candidate(texture2d<float> motion, texture2d<float> z_now,
                               texture2d<float> z_before, float2 size, float2 p,
                               float2 candidate, float depth) {
    constexpr sampler nearest_s(filter::nearest, address::clamp_to_edge);
    const float2 shift = 0.5f * candidate / size;
    if (made_in_bounds(p, shift)) {
        const float2 residual = motion.sample(nearest_s, p - shift).rg - candidate;
        const float z = z_now.sample(nearest_s, p - shift).r;
        if (dot(residual, residual) <= 4.0f && made_depth_gap(z, depth) < 0.5f &&
            made_depth_gap(z, z_before.sample(nearest_s, p + shift).r) < 0.5f) {
            return MadeWarp{shift, 0.5f, true};
        }
    }
    return MadeWarp{float2(0.0f), 0.0f, false};
}

// A trailing edge may already be background in the current frame. A thin
// object can even cross the pixel between frames. Test coverage before
// accepting a depth match, since several nearby objects can share a depth.
static MadeWarp made_foreground(texture2d<float> motion, texture2d<float> z_now,
                                texture2d<float> z_before, float2 size, float2 p,
                                float current_z, float old_z, bool diagonals) {
    constexpr sampler nearest_s(filter::nearest, address::clamp_to_edge);
    const bool trailing = old_z > current_z && made_depth_gap(old_z, current_z) > 0.5f;
    const float reach = max(4.0f, 0.05f * min(size.x, size.y));
    float2 nearby = float2(0.0f);
    float closest = 3.0f * 3.0f; // Half the diagonal of a 4x4 block, rounded up.
    for (int ring = 0; ring < 3; ++ring) {
        const float2 radius = (reach * float(1 << ring) * 0.25f) / size;
        // The block check can also find a slanted blade that misses both axes.
        for (int i = 0; i < (diagonals ? 8 : 4); ++i) {
            const float sign_value = (i & 1) != 0 ? 1.0f : -1.0f;
            const float2 axis = (i & 2) != 0 ? float2(radius.x, 0.0f) : float2(0.0f, radius.y);
            const float2 offset =
                i < 4 ? axis : radius * float2(0.707107f, (i & 2) != 0 ? 0.707107f : -0.707107f);
            const float2 pos = p + sign_value * offset;
            // A clamped edge texel is not a foreground sample at this offset.
            if (!all(abs(pos - 0.5f) <= 0.5f - 0.5f / size)) {
                continue;
            }
            const float z = z_now.sample(nearest_s, pos).r;
            if (z <= current_z || made_depth_gap(z, current_z) <= 0.5f ||
                (trailing && made_depth_gap(z, old_z) >= 0.5f)) {
                continue;
            }
            const float2 v = motion.sample(nearest_s, pos).rg;
            if (dot(v, v) > 1.0f) {
                const MadeWarp candidate = made_candidate(motion, z_now, z_before, size, p, v, z);
                if (candidate.valid) {
                    return candidate;
                }
                // A blade can miss the center but land in a corner. Retain
                // only a proposal, never coverage, for the other probes.
                if (diagonals) {
                    const float2 miss = sign_value * offset * size + 0.5f * v;
                    const float distance2 = dot(miss, miss);
                    if (distance2 < closest) {
                        nearby = 0.5f * v / size;
                        closest = distance2;
                    }
                }
            }
        }
    }
    return MadeWarp{nearby, 0.0f, false};
}

// A block proposal is not a visibility decision. Accept it only where
// motion and both depths place a nearer object at this exact midpoint.
static MadeWarp made_crossing(texture2d<float> motion, texture2d<float> z_now,
                              texture2d<float> z_before, float2 size, float2 p,
                              float2 hint, float current_z) {
    constexpr sampler nearest_s(filter::nearest, address::clamp_to_edge);
    const float2 shift = 0.5f * hint / size;
    if (dot(hint, hint) > 1.0f && made_in_bounds(p, shift)) {
        const float z = z_now.sample(nearest_s, p - shift).r;
        if (z > current_z && made_depth_gap(z, current_z) > 0.5f) {
            return made_candidate(motion, z_now, z_before, size, p, hint, z);
        }
    }
    return MadeWarp{float2(0.0f), 0.0f, false};
}

static MadeWarp made_warp(texture2d<float> motion, texture2d<float> z_now,
                          texture2d<float> z_before, float2 size, float2 p, float2 v,
                          float current_z, float old_z) {
    constexpr sampler nearest_s(filter::nearest, address::clamp_to_edge);
    const float2 half_pixel = 0.5f / size;
    const float edge = made_depth_gap(current_z, old_z);
    if (edge > 0.5f && old_z > current_z) {
        const MadeWarp foreground =
            made_foreground(motion, z_now, z_before, size, p, current_z, old_z, false);
        if (foreground.valid) {
            return foreground;
        }
    }
    const float2 shift = v * half_pixel;
    const MadeWarp unknown = {float2(0.0f), 0.0f, false};
    if (!made_in_bounds(p, shift)) {
        return unknown;
    }
    const float2 q = p - shift;
    const float2 source_v = motion.sample(nearest_s, q).rg;
    const float2 residual = source_v - v;
    const float z = z_now.sample(nearest_s, q).r;
    if (dot(residual, residual) > 4.0f) {
        // Perspective motion can vary across a wall. Refine once from the
        // projected source, checking its new position and both depths again.
        if (made_depth_gap(z, current_z) < 0.5f) {
            const MadeWarp refined =
                made_candidate(motion, z_now, z_before, size, p, source_v, current_z);
            if (refined.valid) {
                return refined;
            }
        }
        // Leading edge: the foreground hasn't reached p yet. The motion
        // just outside it can locate the background visible only before.
        const float2 bg = source_v * half_pixel;
        if (edge > 0.5f && current_z > old_z && made_in_bounds(p, bg) &&
            made_depth_gap(z, old_z) < 0.5f &&
            made_depth_gap(z, z_before.sample(nearest_s, p + bg).r) < 0.5f) {
            // If the refined background projection is visible in both
            // frames, use both. Otherwise only the old endpoint is visible.
            const MadeWarp background =
                made_candidate(motion, z_now, z_before, size, p, source_v, old_z);
            return background.valid ? background : MadeWarp{bg, 1.0f, true};
        }
        return unknown;
    }
    const float prior_z = z_before.sample(nearest_s, p + shift).r;
    if (made_depth_gap(z, prior_z) < 0.5f) {
        return MadeWarp{shift, 0.5f, true};
    }
    if (prior_z > z && made_depth_gap(z, current_z) < 0.5f) {
        // Newly exposed background. The old sample belongs to its occluder.
        return MadeWarp{shift, 0.0f, true};
    }
    return unknown;
}

static float made_support(MadeWarp warp, float3 cur, float3 old) {
    return warp.old_weight == 0.5f
               ? 1.0f - smoothstep(0.045f, 0.15f, made_color_gap(cur, old))
               : 1.0f;
}

// Background seen through a narrow gap between nearer surfaces (between the
// hilt of a sword and the head beside it, an arm and the body). Its motion can
// carry one or both projected endpoints onto those surfaces, and the made
// frame then shows a copy of them in the gap. No pair can confirm a midpoint
// there, but the depths alone tell that the copy is wrong.
struct MadeGap {
    float2 fill;   // Where the background is visible, from the midpoint
    bool from_old; // In the frame before. Otherwise in the current one
    bool hit_now;  // The current endpoint is on (or next to) a nearer surface
    bool hit_old;
    float2 at_now; // Where that surface is, from the midpoint
    float2 at_old;
    bool valid;
};

static bool made_nearer(float z, float than) {
    return z > than && made_depth_gap(z, than) > 0.5f;
}

// Whether the nearer surface moving by v covers the midpoint itself. Then it
// belongs there. Without a trusted motion assume that it does.
static bool made_covers(texture2d<float> motion, texture2d<float> flags, texture2d<float> z_now,
                        float2 size, float2 p, float2 at, float limit) {
    constexpr sampler nearest_s(filter::nearest, address::clamp_to_edge);
    if (flags.sample(nearest_s, at).g > 0.5f) {
        return true;
    }
    const float2 v = motion.sample(nearest_s, at).rg;
    return made_nearer(z_now.sample(nearest_s, p - 0.5f * v / size).r, limit);
}

// Whether the nearer surface at a place of the frame before is clear of the
// midpoint. The motion is that of the current frame, so look for the same
// surface close to where it was. False when it is not found.
static bool made_clear(texture2d<float> motion, texture2d<float> flags, texture2d<float> z_now,
                       texture2d<float> z_before, float2 size, float2 p, float2 at, float limit) {
    constexpr sampler nearest_s(filter::nearest, address::clamp_to_edge);
    const float z = z_before.sample(nearest_s, at).r;
    for (int i = 0; i < 9; ++i) {
        const float reach = i == 0 ? 0.0f : (i < 5 ? 3.0f : 8.0f);
        const float side = (i & 1) != 0 ? reach : -reach;
        const float2 near = at + ((i & 2) != 0 ? float2(side, 0.0f) : float2(0.0f, side)) / size;
        const float current = z_now.sample(nearest_s, near).r;
        if (made_nearer(current, limit) && made_depth_gap(current, z) < 0.5f) {
            return !made_covers(motion, flags, z_now, size, p, near, limit);
        }
    }
    return false;
}

static MadeGap made_gap(texture2d<float> motion, texture2d<float> flags, texture2d<float> z_now,
                        texture2d<float> z_before, float2 size, float2 p, float4 bounds) {
    constexpr sampler nearest_s(filter::nearest, address::clamp_to_edge);
    const MadeGap none = {float2(0.0f), false, false, false, float2(0.0f), float2(0.0f), false};
    float2 v = motion.sample(nearest_s, p).rg;
    if (flags.sample(nearest_s, p).g > 0.5f) {
        return none;
    }
    const float current_z = z_now.sample(nearest_s, p).r;
    const float old_z = z_before.sample(nearest_s, p).r;
    // Only what is nearer than all that shows at p in both frames is in the
    // way, unless what was at p has moved off it by the midpoint.
    float limit = max(current_z, old_z);
    if (made_nearer(old_z, current_z) &&
        made_clear(motion, flags, z_now, z_before, size, p, p, current_z)) {
        limit = current_z;
    }
    // At the leading edge the nearer surface is at p in the current frame, but
    // not yet by the midpoint. The background is at p in the frame before, and
    // just beside the edge in the current one, with its motion.
    float ground = current_z;
    if (made_nearer(current_z, old_z) &&
        !made_covers(motion, flags, z_now, size, p, p, old_z)) {
        for (int i = 0; i < 8; ++i) {
            const float side = ((i & 1) != 0 ? 1.0f : -1.0f) * (i < 4 ? 3.0f : 8.0f);
            const float2 near = p + ((i & 2) != 0 ? float2(0.0f, side) : float2(side, 0.0f)) / size;
            if (made_depth_gap(z_now.sample(nearest_s, near).r, old_z) < 0.5f &&
                flags.sample(nearest_s, near).g <= 0.5f) {
                v = motion.sample(nearest_s, near).rg;
                limit = old_z;
                ground = old_z;
                break;
            }
        }
    }
    if (dot(v, v) <= 4.0f) {
        return none;
    }
    const float2 shift = 0.5f * v / size;
    const float2 q = p - shift;
    const float2 r = p + shift;
    const bool now_inside = all(q > bounds.xy) && all(q < bounds.zw);
    const bool old_inside = all(r > bounds.xy) && all(r < bounds.zw);
    // One texel around the endpoints as well: a copy has a soft edge.
    bool hit_now = false;
    bool hit_old = false;
    float2 at_now = q;
    float2 at_old = r;
    for (int i = 0; i < 5; ++i) {
        const float2 d = i == 0 ? float2(0.0f)
                                : float2((i & 1) != 0 ? 1.0f : -1.0f, (i & 2) != 0 ? 1.0f : -1.0f) /
                                      size;
        if (now_inside && !hit_now && made_nearer(z_now.sample(nearest_s, q + d).r, limit)) {
            hit_now = true;
            at_now = q + d;
        }
        if (old_inside && !hit_old && made_nearer(z_before.sample(nearest_s, r + d).r, limit)) {
            hit_old = true;
            at_old = r + d;
        }
    }
    if (!hit_now && !hit_old) {
        return none;
    }
    if (hit_now && made_covers(motion, flags, z_now, size, p, at_now, limit)) {
        return none;
    }
    if (hit_old && !made_clear(motion, flags, z_now, z_before, size, p, at_old, limit)) {
        return none;
    }
    // The endpoint that still shows the background has it where it belongs.
    // With neither, p itself in the frame that shows the background there: off
    // by half its motion, for one made frame and only inside the gap.
    const float2 residual = motion.sample(nearest_s, q).rg - v;
    if (now_inside && !hit_now && dot(residual, residual) <= 4.0f) {
        return MadeGap{-shift, false, hit_now, hit_old, at_now - p, at_old - p, true};
    }
    if (old_inside && !hit_old &&
        made_depth_gap(z_before.sample(nearest_s, r).r, ground) < 0.5f) {
        return MadeGap{shift, true, hit_now, hit_old, at_now - p, at_old - p, true};
    }
    // At the center of the texel whose depth says so: the picture is finer, and
    // the edge of a texel can already show the surface beside it.
    const float2 center = (floor(p * size) + 0.5f) / size;
    return MadeGap{center - p,  made_nearer(current_z, ground), hit_now, hit_old,
                   at_now - p, at_old - p, true};
}

// How much of the surface in the way shows in the made color, instead of the
// background: nothing is changed where MetalFX already found the background.
static float made_gap_trace(float3 color, float3 fill, float3 blocker) {
    const float3 d = blocker - fill;
    const float share = dot(color - fill, d) / max(dot(d, d), 0.0001f);
    return smoothstep(0.3f, 0.5f, share) * smoothstep(0.04f, 0.1f, made_color_gap(color, fill));
}

// BA carries one signed motion proposal in input pixels. It is never
// interpolated between blocks. For both check and repair, sharpness selects
// the wide target with game motion. The compact target drops BA.
fragment float4 made_check_fs(PresentVOut in [[stage_in]], texture2d<float> now [[texture(0)]],
                              texture2d<float> before [[texture(1)]],
                              texture2d<float> made [[texture(2)]],
                              texture2d<float> motion [[texture(3)]],
                              texture2d<float> mask_now [[texture(4)]],
                              texture2d<float> mask_before [[texture(5)]],
                              texture2d<float> z_now [[texture(6)]],
                              texture2d<float> z_before [[texture(7)]],
                              constant PresentUniforms& u [[buffer(1)]]) {
    constexpr sampler linear_sampler(filter::linear, address::clamp_to_edge);
    constexpr sampler nearest_s(filter::nearest, address::clamp_to_edge);
    const float2 size = u.fill_color.xy;
    const float2 pixel = 1.0f / size;
    const float2 corner = floor(in.position.xy) * 4.0f;
    float worst = 0.0f;
    float local_error = 0.0f;
    float2 proposal = float2(0.0f);
    bool any_unsure = false;
    for (int i = 0; i < 4; ++i) {
        const float2 at =
            min(corner + float2((i & 1) != 0 ? 3.0f : 1.0f, (i & 2) != 0 ? 3.0f : 1.0f),
                size - 1.0f);
        // Paired depth and motion are read by integer texel index. Compare
        // the color at that texel's center, away from the adjacent surface.
        const float2 p = (u.effect == 2 ? at + 0.5f : at) * pixel;
        if (u.effect != 0) {
            // A bad vector can bring a distant copy of the character into a stationary
            // background. Check the same location without trusting that vector. Only
            // reject colors outside both neighborhoods where the endpoints agree.
            const MadeBox a = made_box(now, p, 1.5f * pixel);
            const MadeBox b = made_box(before, p, 1.5f * pixel);
            const float3 delta = abs(a.mean - b.mean);
            const float agreement =
                1.0f - smoothstep(0.04f, 0.12f, max(delta.r, max(delta.g, delta.b)));
            const float3 color = made.sample(linear_sampler, p).rgb;
            const float off = made_outside(color, min(a.low, b.low), max(a.high, b.high));
            worst = max(worst, agreement * off);
            if (u.effect == 2) {
                // Keep a strong local signal even when the camera moved and
                // the two neighborhoods differ. Only the paired repair can
                // recheck this against the generated color at full resolution.
                local_error = max(local_error, off);
                // A rotating shield can keep nearly constant depth while its
                // texture moves. Check both that case and moving silhouettes.
                const uint2 pos = uint2(at);
                const float current_z = z_now.read(pos).r;
                const float old_z = z_before.read(pos).r;
                const float2 v = motion.read(pos).rg;
                const float edge = made_depth_gap(current_z, old_z);
                // If a thin object crossed this block completely, both
                // endpoints at p show background. Probe once per block even
                // when the background itself has no motion or color error.
                MadeWarp warp = {float2(0.0f), 0.0f, false};
                if (i == 0 && edge < 0.5f && u.sharpness == 0) {
                    warp = made_foreground(motion, z_now, z_before, size, p, current_z, old_z, false);
                } else if (i == 0 && edge < 0.5f) {
                    const float2 center = min(corner + 2.5f, size - 0.5f) * pixel;
                    const MadeWarp probe =
                        made_foreground(motion, z_now, z_before, size, center, current_z, old_z, true);
                    proposal = 2.0f * probe.shift * size;
                }
                if (u.sharpness != 0 && edge < 0.5f) {
                    warp = made_crossing(motion, z_now, z_before, size, p, proposal, current_z);
                }
                const bool crossing = warp.valid;
                if (!warp.valid && (dot(v, v) > 1.0f || edge > 0.0f)) {
                    warp = made_warp(motion, z_now, z_before, size, p, v, current_z, old_z);
                }
                if (u.sharpness != 0 && !crossing && (!warp.valid || warp.old_weight != 0.5f)) {
                    const MadeGap gap = made_gap(motion, mask_now, z_now, z_before, size, p,
                                                 float4(0.0f, 0.0f, 1.0f, 1.0f));
                    if (gap.valid) {
                        const float3 fill = gap.from_old
                                                ? before.sample(linear_sampler, p + gap.fill).rgb
                                                : now.sample(linear_sampler, p + gap.fill).rgb;
                        if (gap.hit_now) {
                            const float3 hit = now.sample(linear_sampler, p + gap.at_now).rgb;
                            local_error = max(local_error, made_gap_trace(color, fill, hit));
                        }
                        if (gap.hit_old) {
                            const float3 hit = before.sample(linear_sampler, p + gap.at_old).rgb;
                            local_error = max(local_error, made_gap_trace(color, fill, hit));
                        }
                    }
                }
                if (warp.valid) {
                    // A crossing can cover only part of this block. A visible
                    // edge at another probe can supply the missing motion.
                    if (u.sharpness != 0 && edge > 0.5f && warp.old_weight == 0.5f &&
                        dot(proposal, proposal) == 0.0f &&
                        made_depth_gap(z_now.sample(nearest_s, p - warp.shift).r,
                                       max(current_z, old_z)) < 0.5f) {
                        proposal = 2.0f * warp.shift * size;
                    }
                    const float3 cur = now.sample(linear_sampler, p - warp.shift).rgb;
                    const float3 old = before.sample(linear_sampler, p + warp.shift).rgb;
                    const float3 expected = mix(cur, old, warp.old_weight);
                    const float error = made_color_gap(color, expected);
                    const float supported = error * made_support(warp, cur, old);
                    worst = max(worst, supported);
                    local_error = max(local_error, supported);
                }
            }
            continue;
        }
        const float2 v = motion.read(uint2(at)).rg * pixel;
        const bool unsure = made_unsure(mask_now, p, pixel) ||
                            (u.use_fill != 0 && (made_unsure(mask_before, p, pixel) ||
                                                 made_unsure(mask_before, p + v, pixel)));
        any_unsure = any_unsure || unsure;
        // The two ends of the motion of what is here in the real frame after the made one.
        const MadeBox a = made_box(now, p, pixel);
        const MadeBox b = made_box(before, p + v, pixel);
        const float ends =
            max(made_outside(a.mean, b.low, b.high), made_outside(b.mean, a.low, a.high));
        // And what the made one shows here, half way.
        const float3 color = made.sample(linear_sampler, p).rgb;
        const MadeBox c = made_box(now, p - 0.5f * v, 1.5f * pixel);
        const MadeBox d = made_box(before, p + 0.5f * v, 1.5f * pixel);
        float off = made_outside(color, min(c.low, d.low), max(c.high, d.high));
        if (unsure) {
            off = max(off, ends);
        } else {
            off = max(off, min(ends, min(made_outside(color, c.low, c.high),
                                         made_outside(color, d.low, d.high))));
        }
        worst = max(worst, off);
    }
    const float direct = u.effect == 2 ? smoothstep(0.09f, 0.18f, local_error)
                                       : (any_unsure ? 1.0f : 0.0f);
    return float4(smoothstep(0.05f, 0.12f, worst), direct, proposal);
}

// How much of the real frame to show there (made_overlay_alpha_fs), from made_check_fs. Single
// spots go (a line that moves by less than a pixel), and what one can see through is taken whole: a
// box with some of its parts from the one frame and some from the other looks as broken as before.
fragment float made_spread_fs(PresentVOut in [[stage_in]],
                              texture2d<float> check [[texture(0)]],
                              constant PresentUniforms& u [[buffer(1)]]) {
    const int2 last = int2(check.get_width(), check.get_height()) - 1;
    const int2 here = int2(in.position.xy);
    float sum = 0.0f;
    float weights = 0.0f;
    float around = 0.0f; ///< The most of the blocks around that are part of the same thing
    bool part = false;   ///< One next to it is
    // Preserve strong paired-depth errors in their own block only. A lone
    // bad block (e.g. a hilt) falls below the 5x5 filter's lower threshold.
    if (u.effect != 0) {
        constexpr float taps[3] = {1.0f, 0.7066483f, 0.2493522f};
        for (int y = -2; y <= 2; ++y) {
            for (int x = -2; x <= 2; ++x) {
                const float w = taps[abs(x)] * taps[abs(y)];
                sum += w * check.read(uint2(clamp(here + int2(x, y), int2(0), last))).r;
                weights += w;
            }
        }
        const float direct = u.effect == 2 ? check.read(uint2(here)).g : 0.0f;
        return max(direct, smoothstep(0.12f, 0.3f, sum / weights));
    }
    for (int y = -3; y <= 3; ++y) {
        for (int x = -3; x <= 3; ++x) {
            const float2 value = check.read(uint2(clamp(here + int2(x, y), int2(0), last))).rg;
            const int away = max(abs(x), abs(y));
            if (away <= 2) {
                const float weight = exp(-float(x * x + y * y) / 2.88f);
                sum += weight * value.x;
                weights += weight;
            }
            part = part || (away <= 1 && value.y > 0.5f);
            around = max(around, value.x);
        }
    }
    const float spread = smoothstep(0.12f, 0.3f, sum / weights);
    return part ? max(spread, around) : spread;
}

// R is the original expanded coverage (also used by the single-channel paths).
// G keeps only direct HUD coverage and cuts for the paired-depth repair.
fragment float2 made_overlay_alpha_fs(PresentVOut in [[stage_in]],
                                      texture2d<float> mask_now [[texture(0)]],
                                      texture2d<float> mask_before [[texture(1)]],
                                      texture2d<float> motion [[texture(2)]],
                                      texture2d<float> cut [[texture(3)]],
                                      texture2d<float> misfit [[texture(4)]],
                                      constant PresentUniforms& u [[buffer(1)]]) {
    constexpr sampler nearest_sampler(filter::nearest, address::clamp_to_edge);
    constexpr sampler linear_sampler(filter::linear, address::clamp_to_edge);
    const float2 size = float2(mask_now.get_width(), mask_now.get_height());
    const float2 step = 0.75f / size;
    const bool before = u.use_fill != 0;
    float m = 0.0f;
    for (int i = 0; i < 4; ++i) {
        const float2 offset = float2((i & 1) != 0 ? step.x : -step.x, (i & 2) != 0 ? step.y : -step.y);
        m = max(m, made_overlay_mask(mask_now, mask_before, before, in.tex_coord + offset));
    }
    const float hud = smoothstep(0.0f, 0.5f, m);
    float alpha = hud;
    if (alpha < 0.99f) {
        // The motion of this pixel (pixels of the motion input, the mask's size), to either side.
        const float2 d = motion.sample(nearest_sampler, in.tex_coord).rg / size;
        if (dot(d * size, d * size) > 1.0f) {
            for (int i = 1; i <= 4; ++i) {
                const float t = 0.25f * float(i);
                const float weight = t <= 0.5f ? 1.0f : (t < 1.0f ? 0.6f : 0.3f);
                const float near =
                    max(made_overlay_mask(mask_now, mask_before, before, in.tex_coord + t * d),
                        made_overlay_mask(mask_now, mask_before, before, in.tex_coord - t * d));
                alpha = max(alpha, weight * smoothstep(0.0f, 0.5f, near));
            }
        }
    }
    // Where the made frame cannot be right (made_spread_fs, sharpness: there is one), here and
    // where what is here now was in the made frame. A pixel of it is 4x4 of the masks.
    if (u.sharpness != 0) {
        const float2 blocks = float2(misfit.get_width(), misfit.get_height()) * 4.0f;
        const float2 at = in.tex_coord * size;
        const float2 v = motion.sample(nearest_sampler, in.tex_coord).rg;
        alpha = max(alpha, max(misfit.sample(linear_sampler, at / blocks).r,
                               misfit.sample(linear_sampler, (at - 0.5f * v) / blocks).r));
    }
    // The picture jumped (made_cut_fs, effect: there is one): the real frame everywhere.
    const float jump = u.effect != 0 ? cut.sample(nearest_sampler, float2(0.5f)).r : 0.0f;
    return max(float2(alpha, hud), float2(jump));
}

// The depth pair belongs to the top screen, which may end inside the
// rounded interpolation area. Both projected sample footprints must fit.
// Fade the 3D correction over the last few input texels to avoid a hard seam.
static float made_border_support(float2 p, float2 shift, float2 size, float4 bounds) {
    const float2 margin = (min(p - bounds.xy, bounds.zw - p) - abs(shift)) * size;
    return smoothstep(0.5f, 3.0f, min(margin.x, margin.y));
}

// A coarse block flags possible errors, not every pixel in the block. Only
// correct colors outside the range of the two motion-aligned samples. At a
// moving tip the unshifted samples can both show the background.
static float made_limit(float3 color, float3 cur, float3 old) {
    const float3 limited = clamp(color, min(cur, old), max(cur, old));
    return smoothstep(0.04f, 0.12f, made_color_gap(color, limited));
}

// At a moving silhouette only one endpoint may show the background.
// Require a nearby patch of that surface visible in both frames, moving
// with the proposed vector. Otherwise a missed blade could be painted out.
static float made_reveal(texture2d<float> motion, texture2d<float> flags,
                         texture2d<float> z_now, texture2d<float> z_before,
                         texture2d<float> overlay, float2 p, float2 shift,
                         float2 size, float4 bounds, bool use_old, float3 color,
                         float3 cur, float3 old) {
    constexpr sampler nearest_s(filter::nearest, address::clamp_to_edge);
    const float3 visible = use_old ? old : cur;
    const float3 hidden = use_old ? cur : old;
    const float error = made_color_gap(color, visible);
    // Only remove a trace of the occluder, not unrelated detail.
    if (error < 0.08f || made_color_gap(color, hidden) >= error) {
        return 0.0f;
    }
    const float2 q = p - shift;
    const float2 r = p + shift;
    const float z = z_now.sample(nearest_s, q).r;
    const float prior = z_before.sample(nearest_s, r).r;
    const float background = use_old ? prior : z;
    if ((use_old ? z <= prior : prior <= z) || made_depth_gap(z, prior) < 0.9f ||
        (!use_old && flags.sample(nearest_s, q).g > 0.5f)) {
        return 0.0f;
    }
    const float2 v = 2.0f * shift * size;
    for (int i = 0; i < 4; ++i) {
        const float step = (i & 1) != 0 ? 2.0f : -2.0f;
        const float2 d = ((i & 2) != 0 ? float2(step, 0.0f) : float2(0.0f, step)) / size;
        if (made_border_support(p + d, shift, size, bounds) <= 0.0f ||
            made_depth_gap(background, z_now.sample(nearest_s, q + d).r) > 0.1f ||
            made_depth_gap(background, z_before.sample(nearest_s, r + d).r) > 0.1f) {
            continue;
        }
        const float2 residual = motion.sample(nearest_s, q + d).rg - v;
        if (dot(residual, residual) < 1.0f && flags.sample(nearest_s, q + d).g < 0.5f &&
            overlay.sample(nearest_s, q + d).g < 0.1f &&
            overlay.sample(nearest_s, r + d).g < 0.1f) {
            return smoothstep(0.08f, 0.20f, error - made_color_gap(color, hidden));
        }
    }
    return 0.0f;
}

// A HUD copy can extend past the last usable motion vector. Only look inward
// from a nearby screen edge, and only count direct HUD coverage (not its halo).
static bool made_edge_hud(texture2d<float> overlay, float2 p, float2 size, float4 bounds) {
    constexpr sampler linear_s(filter::linear, address::clamp_to_edge);
    const float2 lo = (p - bounds.xy) * size;
    const float2 hi = (bounds.zw - p) * size;
    const float2 margin = min(lo, hi);
    const float2 extent = (bounds.zw - bounds.xy) * size;
    const float reach = 0.06f * min(extent.x, extent.y);
    if (min(margin.x, margin.y) > reach || min(margin.x, margin.y) < 0.5f) {
        return false;
    }
    const float2 step = float2(lo.x < hi.x ? 1.0f : -1.0f, lo.y < hi.y ? 1.0f : -1.0f) *
                        (reach / 8.0f) / size;
    for (int i = 1; i <= 8; ++i) {
        const float2 d = float(i) * step;
        if ((margin.x <= reach && overlay.sample(linear_s, p + float2(d.x, 0.0f)).g > 0.5f) ||
            (margin.y <= reach && overlay.sample(linear_s, p + float2(0.0f, d.y)).g > 0.5f)) {
            return true;
        }
    }
    return false;
}

// Only a large outlier against both real neighborhoods can be a duplicate.
// Preserve texture variation by clipping just the unsupported color channels.
static float4 made_echo(texture2d<float> now, texture2d<float> before, float2 uv, float2 pixel,
                        float3 color, float3 real, float amount) {
    constexpr sampler linear_s(filter::linear, address::clamp_to_edge);
    const float3 prior = before.sample(linear_s, uv).rgb;
    float3 lo = min(real, prior);
    float3 hi = max(real, prior);
    if (made_color_gap(color, clamp(color, lo, hi)) <= 0.10f) {
        return float4(color, 0.0f);
    }
    for (int i = 0; i < 4; ++i) {
        const float2 d = float2((i & 1) != 0 ? 1.5f : -1.5f, (i & 2) != 0 ? 1.5f : -1.5f);
        const float3 a = now.sample(linear_s, uv + d * pixel).rgb;
        const float3 b = before.sample(linear_s, uv + d * pixel).rgb;
        lo = min(lo, min(a, b));
        hi = max(hi, max(a, b));
    }
    const float3 limited = clamp(color, lo, hi);
    const float error = made_color_gap(color, limited);
    return float4(limited, amount * smoothstep(0.10f, 0.22f, error));
}

// Immediate 30-to-60 composition only. HUD and cuts retain their real-frame
// coverage. For suspect 3D pixels, reconstruct halfway in full-resolution color.
fragment float4 made_repair_fs(PresentVOut in [[stage_in]], texture2d<float> now [[texture(0)]],
                               texture2d<float> overlay [[texture(1)]],
                               texture2d<float> before [[texture(2)]],
                               texture2d<float> motion [[texture(3)]],
                               texture2d<float> repair [[texture(4)]],
                               texture2d<float> z_now [[texture(5)]],
                               texture2d<float> z_before [[texture(6)]],
                               texture2d<float> made [[texture(7)]],
                               texture2d<float> motion_flags [[texture(8)]],
                               texture2d<float> check [[texture(9)]],
                               constant PresentUniforms& u [[buffer(1)]],
                               constant float4& bounds [[buffer(2)]]) {
    constexpr sampler linear_s(filter::linear, address::clamp_to_edge);
    constexpr sampler nearest_s(filter::nearest, address::clamp_to_edge);
    const float2 p = in.tex_coord;
    const float2 size = float2(motion.get_width(), motion.get_height());
    const float2 blocks = 4.0f * float2(repair.get_width(), repair.get_height());
    const bool separate_hud = u.effect == 2;
    const float2 mask = overlay.sample(linear_s, p).rg;
    const float hud = separate_hud ? mask.g : mask.r;
    const float amount = repair.sample(linear_s, p * size / blocks).r;
    // Only the HUD itself must advance to the next real frame. Use its
    // motion-expanded border as a request to reconstruct the scene instead.
    const float alpha = max(mask.r, amount);
    if (alpha < 0.01f) {
        discard_fragment();
        return float4(0.0f);
    }
    const float2 uv = u.fill_color.xy + p * u.fill_color.zw;
    const float3 real = now.sample(linear_s, uv).rgb;
    if (hud >= alpha) {
        return float4(real, alpha);
    }
    // Motion points from current to previous in input pixels.
    const float2 v = motion.sample(nearest_s, p).rg;
    if (u.effect != 0) {
        const float current_z = z_now.sample(nearest_s, p).r;
        const float old_z = z_before.sample(nearest_s, p).r;
        MadeWarp warp = made_warp(motion, z_now, z_before, size, p, v, current_z, old_z);
        const float edge = made_depth_gap(current_z, old_z);
        bool crossing = false;
        if (separate_hud && amount > 0.1f && edge < 0.5f) {
            // The broad search already ran once per 4x4 input block. Verify
            // coverage here, where a tip can be much narrower than the block.
            MadeWarp foreground = {float2(0.0f), 0.0f, false};
            if (u.sharpness != 0) {
                const float2 hint = check.sample(nearest_s, p * size / blocks).ba;
                foreground = made_crossing(motion, z_now, z_before, size, p, hint, current_z);
            } else {
                foreground =
                    made_foreground(motion, z_now, z_before, size, p, current_z, old_z, false);
            }
            if (foreground.valid) {
                warp = foreground;
                crossing = true;
            } else if (!warp.valid || (u.use_fill != 0 && dot(v, v) < 0.01f &&
                                       motion_flags.sample(nearest_s, p).g > 0.5f)) {
                // A rejected vector in the middle of a moving surface can
                // borrow a neighbor's motion if it projects back onto it.
                for (int i = 0; i < 4; ++i) {
                    const float2 d = float2((i & 1) != 0 ? 2.0f : -2.0f,
                                            (i & 2) != 0 ? 2.0f : -2.0f);
                    const float2 neighbor = p + d / size;
                    if (made_border_support(neighbor, float2(0.0f), size, bounds) <= 0.0f) {
                        continue;
                    }
                    const float2 other = motion.sample(nearest_s, neighbor).rg;
                    if (dot(other, other) > 1.0f) {
                        const MadeWarp candidate =
                            made_candidate(motion, z_now, z_before, size, p, other, current_z);
                        if (candidate.valid &&
                            made_border_support(p, candidate.shift, size, bounds) > 0.0f &&
                            (u.use_fill == 0 ||
                             motion_flags.sample(nearest_s, p - candidate.shift).g <= 0.5f)) {
                            warp = candidate;
                            break;
                        }
                    }
                }
            }
        }
        // With game vectors only: they say where the background went.
        if (separate_hud && u.sharpness != 0 && hud == 0.0f && !crossing &&
            (!warp.valid || warp.old_weight != 0.5f)) {
            const MadeGap gap = made_gap(motion, motion_flags, z_now, z_before, size, p, bounds);
            if (gap.valid) {
                float3 fill = real;
                // (Not from under the HUD.)
                if (overlay.sample(linear_s, p + gap.fill).g < 0.1f) {
                    const float2 from = uv + gap.fill * u.fill_color.zw;
                    fill = gap.from_old ? before.sample(linear_s, from).rgb
                                        : now.sample(linear_s, from).rgb;
                }
                const float3 color = made.sample(linear_s, p).rgb;
                float trace = 0.0f;
                if (gap.hit_now) {
                    const float2 at = uv + gap.at_now * u.fill_color.zw;
                    trace = made_gap_trace(color, fill, now.sample(linear_s, at).rgb);
                }
                if (gap.hit_old) {
                    const float2 at = uv + gap.at_old * u.fill_color.zw;
                    const float3 hit = before.sample(linear_s, at).rgb;
                    trace = max(trace, made_gap_trace(color, fill, hit));
                }
                if (trace > 0.0f) {
                    return float4(fill, trace * smoothstep(0.02f, 0.2f, alpha));
                }
            }
        }
        // A clipped projection cannot remove a swept HUD outline. Look for
        // a nearby real HUD only on flagged pixels, outside the HUD itself.
        if (separate_hud && hud == 0.0f && !crossing && edge < 0.5f &&
            (!warp.valid || dot(warp.shift, warp.shift) == 0.0f ||
             made_border_support(p, warp.shift, size, bounds) < 1.0f) &&
            made_edge_hud(overlay, p, size, bounds)) {
            const float3 color = made.sample(linear_s, p).rgb;
            // Keep the neighborhood inside the game image even with layout padding.
            const float2 room = min(p - bounds.xy, bounds.zw - p) - 0.5f / size;
            const float2 pixel = min(1.0f / size, room / 1.5f) * u.fill_color.zw;
            const float4 echo = made_echo(now, before, uv, pixel, color, real, alpha);
            if (echo.a > 0.0f) {
                return echo;
            }
        }
        float border = 1.0f;
        bool hud_endpoint = false;
        if (separate_hud && (warp.valid || mask.r > hud)) {
            // Motion is zero under the HUD, so a covered current endpoint can
            // invalidate an otherwise good warp. Try the visible endpoint at
            // half the local motion, but only on the same depth layer.
            const float2 shift = warp.valid ? warp.shift : 0.5f * v / size;
            border = made_border_support(p, shift, size, bounds);
            if (!made_in_bounds(p, shift) || border <= 0.0f) {
                return float4(real, hud);
            }
            const bool covered_now = overlay.sample(linear_s, p - shift).g > 0.1f;
            const bool covered_before = overlay.sample(linear_s, p + shift).g > 0.1f;
            if (covered_now || covered_before) {
                hud_endpoint = true;
                if (covered_now && !covered_before && (!warp.valid || warp.old_weight > 0.0f) &&
                    made_depth_gap(current_z, z_before.sample(nearest_s, p + shift).r) < 0.5f) {
                    warp = MadeWarp{shift, 1.0f, true};
                } else if (covered_before && !covered_now && warp.valid && warp.old_weight < 1.0f &&
                           made_depth_gap(current_z, z_now.sample(nearest_s, p - shift).r) < 0.5f) {
                    warp = MadeWarp{shift, 0.0f, true};
                } else {
                    return float4(real, hud);
                }
            }
        }
        if (!warp.valid) {
            if (separate_hud) {
                // A failed projection inside a stable surface can leave a
                // duplicate. Never override a valid moving projection, even
                // when its colors disagree, or sample across the screen edge.
                if (mask.r == 0.0f && amount > 0.35f && edge < 0.1f &&
                    made_in_bounds(p, 0.5f * v / size) &&
                    made_border_support(p, (0.5f * abs(v) + 1.5f) / size, size, bounds) >= 1.0f &&
                    made_color_gap(real, before.sample(linear_s, uv).rgb) < 0.075f) {
                    return made_echo(now, before, uv, u.fill_color.zw / size,
                                     made.sample(linear_s, p).rgb, real, amount);
                }
                return float4(real, hud);
            }
            const float3 prior = before.sample(linear_s, uv).rgb;
            const float stable =
                (1.0f - edge) * (1.0f - smoothstep(0.01f, 0.04f, made_color_gap(real, prior)));
            return float4(real, mix(hud, max(hud, amount), stable));
        }
        // Uncertain 3D coverage stays with MetalFX. Pasting an unwarped
        // patch of the next frame here splits moving objects in two.
        if (!separate_hud && (overlay.sample(linear_s, p - warp.shift).r > 0.1f ||
                              overlay.sample(linear_s, p + warp.shift).r > 0.1f)) {
            return float4(real, hud);
        }
        const float2 offset = warp.shift * u.fill_color.zw;
        const float3 cur = now.sample(linear_s, uv - offset).rgb;
        const float3 old = before.sample(linear_s, uv + offset).rgb;
        const float support = made_support(warp, cur, old);
        float weight = (alpha - hud) * support;
        if (separate_hud && !hud_endpoint && amount > mask.r) {
            // Keep the HUD expansion separate. A trace of expanded coverage
            // must not give the entire 3D repair block full confidence.
            const float expanded = (mask.r - hud) * support;
            float confidence = 0.0f;
            // Use a pair at the pixel itself, or a neighboring background
            // pair at an occlusion boundary with trusted game vectors.
            if (warp.old_weight == 0.5f && support > 0.0f) {
                const float2 q = p - warp.shift;
                const float2 r = p + warp.shift;
                // With game vectors, zero can also mean a rejected match.
                if (u.use_fill == 0 || motion_flags.sample(nearest_s, q).g <= 0.5f) {
                    confidence = made_limit(made.sample(linear_s, p).rgb, cur, old);
                }
                if (confidence > 0.0f) {
                    // A filtered vector that disagrees with the warp indicates
                    // mixed surfaces at the silhouette. Keep depth point-sampled
                    // so that the R32Float fallback needs no filter support.
                    const float2 residual =
                        motion.sample(linear_s, q).rg - 2.0f * warp.shift * size;
                    const float depth_error = made_depth_gap(z_now.sample(nearest_s, q).r,
                                                             z_before.sample(nearest_s, r).r);
                    // At a silhouette linear filtering mixes unrelated
                    // vectors. Trust the point sample only when both projected
                    // colors and depths independently agree on the surface.
                    float error2 = dot(residual, residual);
                    if (error2 > 0.25f && edge > 0.5f && support > 0.9f &&
                        depth_error < 0.1f && u.use_fill != 0) {
                        const float2 point_error =
                            motion.sample(nearest_s, q).rg - 2.0f * warp.shift * size;
                        error2 = min(error2, dot(point_error, point_error));
                    }
                    confidence *= (1.0f - smoothstep(0.25f, 4.0f, error2)) * (1.0f - depth_error);
                }
            } else if (warp.old_weight != 0.5f && u.use_fill != 0 &&
                       (warp.old_weight == 0.0f || edge > 0.9f) && amount > 0.1f && hud == 0.0f) {
                // A pan can put background at p in both frames while the
                // previous projected endpoint hits a nearer object. For a
                // current-only warp let made_reveal test the projected depths
                // and require independent support from nearby background.
                confidence = made_reveal(motion, motion_flags, z_now, z_before, overlay, p,
                                         warp.shift, size, bounds, warp.old_weight == 1.0f,
                                         made.sample(linear_s, p).rgb, cur, old);
            }
            weight = mix(expanded, weight, confidence);
        }
        weight *= border;
        const float coverage = hud + weight;
        const float3 midpoint = mix(cur, old, warp.old_weight);
        return float4(mix(real, midpoint, weight / max(coverage, 0.0001f)), coverage);
    }
    // Without a consecutive depth pair keep the original color-only repair.
    const float2 half_step = 0.5f * v / size;
    const float2 q = p - half_step;
    const float2 r = p + half_step;
    if (!all(abs(half_step) <= min(p, 1.0f - p)) || any(abs(v) > size * 0.25f)) {
        return float4(real, alpha);
    }
    const float2 mismatch = motion.sample(nearest_s, q).rg - v;
    if (dot(mismatch, mismatch) > 4.0f || overlay.sample(linear_s, q).r > 0.1f ||
        overlay.sample(linear_s, r).r > 0.1f) {
        return float4(real, alpha);
    }
    const float2 offset = half_step * u.fill_color.zw;
    const float3 a = now.sample(linear_s, uv - offset).rgb;
    const float3 b = before.sample(linear_s, uv + offset).rgb;
    const float confidence = 1.0f - smoothstep(0.045f, 0.15f, made_color_gap(a, b));
    const float weight = confidence * (alpha - hud) / max(alpha, 0.01f);
    return float4(mix(real, 0.5f * (a + b), weight), alpha);
}

fragment float4 made_overlay_fs(PresentVOut in [[stage_in]], texture2d<float> real [[texture(0)]],
                                texture2d<float> overlay_alpha [[texture(1)]],
                                constant PresentUniforms& u [[buffer(1)]]) {
    constexpr sampler linear_sampler(filter::linear, address::clamp_to_edge);
    const float alpha = overlay_alpha.sample(linear_sampler, in.tex_coord).r;
    const float2 uv = u.fill_color.xy + in.tex_coord * u.fill_color.zw;
    // Shrunk (the small pictures of FrameWatch) all of what is under a pixel counts, as in
    // present_fs: else a made frame looked unlike the real ones where it shows them.
    const float2 footprint = fwidth(uv * float2(real.get_width(), real.get_height()));
    if (alpha < 0.01f) {
        discard_fragment();
    }
    if (max(footprint.x, footprint.y) > 2.0f) {
        return float4(present_area(real, linear_sampler, uv, footprint), alpha);
    }
    return float4(real.sample(linear_sampler, uv).rgb, alpha);
}

// Temporal anti-aliasing: where the picture has text, menus or HUDs (the 2D mask, half a pixel of
// the picture around it as well), the picture as the game drew it over the scaler's output. 2D
// is drawn without the jitter, and the scaler, which turns the jitter back over the whole
// picture, moved it the other way; fine pixel art (a time-of-day bar) also changes its shape
// with each shift, which history-less pixels (the reactive mask) cannot steady.
fragment float4 taa_overlay_fs(PresentVOut in [[stage_in]], texture2d<float> real [[texture(0)]],
                               texture2d<float> mask [[texture(1)]]) {
    constexpr sampler nearest_sampler(filter::nearest, address::clamp_to_edge);
    const float2 step = 0.75f / float2(mask.get_width(), mask.get_height());
    float m = mask.sample(nearest_sampler, in.tex_coord).r;
    for (int i = 0; i < 4; ++i) {
        const float2 offset =
            float2((i & 1) != 0 ? step.x : -step.x, (i & 2) != 0 ? step.y : -step.y);
        m = max(m, mask.sample(nearest_sampler, in.tex_coord + offset).r);
    }
    if (m < 0.5f) {
        discard_fragment();
    }
    // Filtered: with MetalFX Temporal the output is larger than the picture (at the same size
    // this samples the texel centers, as nearest did).
    constexpr sampler linear_sampler(filter::linear, address::clamp_to_edge);
    return float4(real.sample(linear_sampler, in.tex_coord).rgb, 1.0f);
}

// Temporal anti-aliasing's output sharpened (cas_sharpen), pixel for pixel: MetalFX's temporal
// scaler at 1:1 has no sharpness of its own and comes out softer than the picture it was given.
// sharpness: 1-100 percent, the strength 0 to 1.
fragment float4 taa_sharpen_fs(PresentVOut in [[stage_in]], texture2d<float> src [[texture(0)]],
                               constant PresentUniforms& u [[buffer(1)]]) {
    const int2 size = int2(src.get_width(), src.get_height());
    const int2 p = clamp(int2(in.position.xy), int2(0), size - 1);
    const float4 c = src.read(uint2(p));
    const half3 left = half3(src.read(uint2(max(p.x - 1, 0), p.y)).rgb);
    const half3 right = half3(src.read(uint2(min(p.x + 1, size.x - 1), p.y)).rgb);
    const half3 up = half3(src.read(uint2(p.x, max(p.y - 1, 0))).rgb);
    const half3 down = half3(src.read(uint2(p.x, min(p.y + 1, size.y - 1))).rgb);
    const float strength = clamp(float(u.sharpness) / 100.0f, 0.0f, 1.0f);
    return float4(float3(cas_sharpen(half3(c.rgb), left, right, up, down, strength)), c.a);
}

// The game's depth buffer of a screen drawn into the depth input of MetalFX frame interpolation
// (R32Float), with the screen's own vertices. MetalFX takes "nearer is larger": a game whose
// depth test keeps smaller values (use_fill set here) has it turned around. With fill_color.x,
// where a layer over the picture drawn without writing depth (a fairy) wrote its own motion, its
// depth from the motion of the same picture (z: 1 + its depth, MetalFSConfig::motion_output 3).
static float depth_layout(float2 uv, texture2d<float> depth, texture2d<float> layers,
                          constant PresentUniforms& u) {
    constexpr sampler nearest_sampler(filter::nearest, address::clamp_to_edge);
    float d = depth.sample(nearest_sampler, uv).r;
    if (u.fill_color.x != 0.0f) {
        const float layer = layers.sample(nearest_sampler, uv).b;
        if (layer >= 1.0f) {
            d = layer - 1.0f;
        }
    }
    return u.use_fill != 0 ? 1.0f - d : d;
}

fragment float depth_layout_fs(PresentVOut in [[stage_in]], texture2d<float> depth [[texture(0)]],
                               texture2d<float> layers [[texture(1)]],
                               constant PresentUniforms& u [[buffer(1)]]) {
    return depth_layout(in.tex_coord, depth, layers, u);
}

// What MetalFX's temporal scaler takes for temporal anti-aliasing, all in one pass: the game's
// motion and the 2D mask (game_motion_layout), the depth (depth_layout), and the shown part of the
// picture where not all of it is shown (Mario Kart 7 draws 256x416 and shows 240x400 of it).
// The mask, MetalFX's reactive mask here, also takes the see-through layers (rain, sparks,
// glows): their mark is the fourth channel of the motion, 1 + how much they show (the motion of a
// layer, see the generator's motion_output 3). There the picture is taken from this frame instead
// of moved along from the frames before.
struct TaaInputs {
    float2 motion [[color(0)]];
    float mask [[color(1)]];
    float depth [[color(2)]];
};

struct TaaInputsPicture {
    float2 motion [[color(0)]];
    float mask [[color(1)]];
    float depth [[color(2)]];
    float4 picture [[color(3)]];
};

static TaaInputs taa_inputs(float2 uv, GameMotionOut layout, texture2d<float> motion,
                            texture2d<float> depth, constant PresentUniforms& u) {
    constexpr sampler nearest_sampler(filter::nearest, address::clamp_to_edge);
    TaaInputs out;
    out.motion = layout.motion;
    // Two channels (without temporal anti-aliasing's mark) read as an alpha of 1: no mark.
    const float w = motion.sample(nearest_sampler, uv).a;
    out.mask = max(layout.mask.x, clamp(w - 1.0f, 0.0f, 1.0f));
    out.depth = depth_layout(uv, depth, motion, u);
    return out;
}

fragment TaaInputs taa_inputs_fs(PresentVOut in [[stage_in]], texture2d<float> motion [[texture(0)]],
                                 texture2d<float> depth [[texture(1)]],
                                 constant PresentUniforms& u [[buffer(1)]]) {
    return taa_inputs(in.tex_coord,
                      game_motion_layout(in, motion, dfdx(in.tex_coord), dfdy(in.tex_coord), false, false),
                      motion, depth, u);
}

// fill_color.yz: where the shown part starts in the picture, in its pixels.
fragment TaaInputsPicture taa_inputs_picture_fs(PresentVOut in [[stage_in]],
                                                texture2d<float> motion [[texture(0)]],
                                                texture2d<float> depth [[texture(1)]],
                                                texture2d<float> picture [[texture(2)]],
                                                constant PresentUniforms& u [[buffer(1)]]) {
    const TaaInputs inputs =
        taa_inputs(in.tex_coord,
                   game_motion_layout(in, motion, dfdx(in.tex_coord), dfdy(in.tex_coord), false, false),
                   motion, depth, u);
    TaaInputsPicture out;
    out.motion = inputs.motion;
    out.mask = inputs.mask;
    out.depth = inputs.depth;
    out.picture = picture.read(uint2(in.position.xy) + uint2(u.fill_color.yz));
    return out;
}
)";

/// Appended to PRESENT and the user's post-processing shader (which defines post_effect).
constexpr std::string_view PRESENT_POST_WRAPPER = R"(
fragment float4 present_post_fs(PresentVOut in [[stage_in]], texture2d<float> screen [[texture(0)]],
                                sampler s [[sampler(0)]], constant PresentUniforms& u [[buffer(1)]]) {
    if (u.use_fill != 0) {
        return u.fill_color;
    }
    return float4(post_effect(in.tex_coord, screen, s, u.o_resolution).rgb, 1.0f);
}
)";

/// A post-processing shader as the user writes one, also used by the shader tests.
constexpr std::string_view POST_EXAMPLE = R"(
// A post-processing shader for Azahar. Define post_effect: it gets the position in the screen
// (0 to 1), the picture of the screen, a sampler and the size of the window (width, height,
// 1/width, 1/height), and returns the color of that point.
float4 post_effect(float2 uv, texture2d<float> screen, sampler s, float4 resolution) {
    float3 color = screen.sample(s, uv).rgb;
    float gray = dot(color, float3(0.299f, 0.587f, 0.114f));
    // A little more color than the original.
    return float4(mix(float3(gray), color, 1.25f), 1.0f);
}
)";

/// Texture upscaling filters, run when a texture is uploaded at an internal resolution above 1x.
/// They are ports of the shaders in host_shaders/texture_filtering. The vertex stage and the
/// parameters are the ones of the utility blits: `uv` is the source position of the pixel and
/// BlitParams::lod carries the resolution scale for xBRZ.
constexpr std::string_view FILTERS = R"(
#include <metal_stdlib>
using namespace metal;

struct BlitParams {
    float4 src_rect;
    float4 color;
    float depth;
    float lod;
    float2 pad;
};

struct BlitVOut {
    float4 position [[position]];
    float2 uv;
};

// ---- Bicubic

static float4 cubic4(float v) {
    float4 n = float4(1.0, 2.0, 3.0, 4.0) - v;
    float4 s = n * n * n;
    float x = s.x;
    float y = s.y - 4.0 * s.x;
    float z = s.z - 4.0 * s.y + 6.0 * s.x;
    float w = 6.0 - x - y - z;
    return float4(x, y, z, w) * (1.0 / 6.0);
}

static float4 texture_bicubic(texture2d<float> tex, sampler smp, float2 tex_coords) {
    float2 tex_size = float2(tex.get_width(), tex.get_height());
    float2 inv_tex_size = 1.0 / tex_size;

    tex_coords = tex_coords * tex_size - 0.5;

    float2 fxy = fract(tex_coords);
    tex_coords -= fxy;

    float4 xcubic = cubic4(fxy.x);
    float4 ycubic = cubic4(fxy.y);

    float4 c = tex_coords.xxyy + float4(-0.5, +1.5, -0.5, +1.5);

    float4 s = float4(xcubic.xz + xcubic.yw, ycubic.xz + ycubic.yw);
    float4 offset = c + float4(xcubic.yw, ycubic.yw) / s;

    offset *= inv_tex_size.xxyy;

    float4 sample0 = tex.sample(smp, offset.xz, level(0.0f));
    float4 sample1 = tex.sample(smp, offset.yz, level(0.0f));
    float4 sample2 = tex.sample(smp, offset.xw, level(0.0f));
    float4 sample3 = tex.sample(smp, offset.yw, level(0.0f));

    float sx = s.x / (s.x + s.y);
    float sy = s.z / (s.z + s.w);

    return mix(mix(sample3, sample2, sx), mix(sample1, sample0, sx), sy);
}

fragment float4 filter_bicubic_fs(BlitVOut in [[stage_in]], texture2d<float> tex [[texture(0)]],
                                  sampler smp [[sampler(0)]]) {
    return texture_bicubic(tex, smp, in.uv);
}

// ---- ScaleForce (from https://github.com/BreadFish64/ScaleFish/tree/master/scale_force)
//
// MIT License
//
// Copyright (c) 2020 BreadFish64
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.


static float4 sf_color_dist(float4 A, float4 B, float4 C, float4 D, float4 cc) {
    // https://en.wikipedia.org/wiki/YCbCr#ITU-R_BT.2020_conversion
    const float3 K = float3(0.2627, 0.6780, 0.0593);
    const float LUMINANCE_WEIGHT = .6;
    // The sum of the components of YCBCR_MATRIX * (color - center) is the dot product of the
    // color difference with the sums of the columns of the matrix.
    const float3 col0 = K * LUMINANCE_WEIGHT;
    const float3 col1 = float3(-.5 * K.x / (1.0 - K.z), -.5 * K.y / (1.0 - K.z), .5);
    const float3 col2 = float3(.5, -.5 * K.y / (1.0 - K.x), -.5 * K.z / (1.0 - K.x));
    const float3 w = float3(col0.x + col0.y + col0.z, col1.x + col1.y + col1.z,
                            col2.x + col2.y + col2.z);

    float4 color_dist = float4(dot(w, A.rgb - cc.rgb), dot(w, B.rgb - cc.rgb),
                               dot(w, C.rgb - cc.rgb), dot(w, D.rgb - cc.rgb));
    color_dist *= color_dist;
    float4 alpha = float4(A.a, B.a, C.a, D.a);
    float4 center_alpha = float4(cc.a);

    return sqrt((color_dist + abs(center_alpha - alpha)) * alpha * center_alpha);
}

#define SF_TAP(x, y) tex.sample(smp, in.uv, level(0.0f), int2(x, y))

fragment float4 filter_scale_force_fs(BlitVOut in [[stage_in]], texture2d<float> tex [[texture(0)]],
                                      sampler smp [[sampler(0)]]) {
    float4 bl = SF_TAP(-1, -1);
    float4 bc = SF_TAP(0, -1);
    float4 br = SF_TAP(1, -1);
    float4 cl = SF_TAP(-1, 0);
    float4 cc = tex.sample(smp, in.uv, level(0.0f));
    float4 cr = SF_TAP(1, 0);
    float4 tl = SF_TAP(-1, 1);
    float4 tc = SF_TAP(0, 1);
    float4 tr = SF_TAP(1, 1);

    float2 tex_size = float2(tex.get_width(), tex.get_height());
    float2 inv_tex_size = 1.0 / tex_size;

    float4 offset_tl = sf_color_dist(tl, tc, tr, cr, cc);
    float4 offset_br = sf_color_dist(br, bc, bl, cl, cc);

    // Calculate how different cc is from the texels around it
    float total_dist = dot(offset_tl + offset_br, float4(1.0));

    // Add together all the distances with direction taken into account
    float4 tmp = offset_tl - offset_br;
    float2 total_offset = tmp.wy + tmp.zz + float2(-tmp.x, tmp.x);

    if (total_dist == 0.0) {
        // Doing bicubic filtering just past the edges where the offset is 0 causes black floaters
        // and it doesn't really matter which filter is used when the colors aren't changing.
        return cc;
    }
    // When the image has thin points, they tend to split apart. This keeps the offset in bounds.
    float clamp_val = length(total_offset) / total_dist;
    float2 final_offset = clamp(total_offset, -clamp_val, clamp_val) * inv_tex_size;
    return texture_bicubic(tex, smp, in.uv - final_offset);
}

// ---- Anime4K refinement (from https://github.com/bloc97/Anime4K)
//
// MIT License
//
// Copyright (c) 2019 bloc97
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//
// Like the Vulkan backend, the red channel stands in for
// the luminance texture.

#define A4K_TAP(x, y) tex.sample(smp, in.uv, level(0.0f), int2(x, y))

struct RGBAL {
    float4 c;
    float l;
};

static float4 a4k_average(float4 cc, float4 a, float4 b, float4 c) {
    const float STRENGTH = 0.6;
    return cc * (1.0 - STRENGTH) + ((a + b + c) / 3.0) * STRENGTH;
}

#define GetRGBAL(x_offset, y_offset)                                                               \
    RGBAL{A4K_TAP(x_offset, y_offset), A4K_TAP(x_offset, y_offset).x}

static float min3v(float a, float b, float c) {
    return min(min(a, b), c);
}

static float max3v(float a, float b, float c) {
    return max(max(a, b), c);
}

fragment float4 filter_anime4k_fs(BlitVOut in [[stage_in]], texture2d<float> tex [[texture(0)]],
                                  sampler smp [[sampler(0)]]) {
    const float LINE_DETECT_THRESHOLD = 0.4;
    RGBAL cc = RGBAL{tex.sample(smp, in.uv, level(0.0f)), tex.sample(smp, in.uv, level(0.0f)).x};
    if (cc.l > LINE_DETECT_THRESHOLD) {
        return cc.c;
    }

    RGBAL tl = GetRGBAL(-1, -1);
    RGBAL t = GetRGBAL(0, -1);
    RGBAL tr = GetRGBAL(1, -1);
    RGBAL l = GetRGBAL(-1, 0);
    RGBAL r = GetRGBAL(1, 0);
    RGBAL bl = GetRGBAL(-1, 1);
    RGBAL b = GetRGBAL(0, 1);
    RGBAL br = GetRGBAL(1, 1);

    // Kernel 0 and 4
    float maxDark = max3v(br.l, b.l, bl.l);
    float minLight = min3v(tl.l, t.l, tr.l);

    if (minLight > cc.l && minLight > maxDark) {
        return a4k_average(cc.c, tl.c, t.c, tr.c);
    } else {
        maxDark = max3v(tl.l, t.l, tr.l);
        minLight = min3v(br.l, b.l, bl.l);
        if (minLight > cc.l && minLight > maxDark) {
            return a4k_average(cc.c, br.c, b.c, bl.c);
        }
    }

    // Kernel 1 and 5
    maxDark = max3v(cc.l, l.l, b.l);
    minLight = min3v(r.l, t.l, tr.l);

    if (minLight > maxDark) {
        return a4k_average(cc.c, r.c, t.c, tr.c);
    } else {
        maxDark = max3v(cc.l, r.l, t.l);
        minLight = min3v(bl.l, l.l, b.l);
        if (minLight > maxDark) {
            return a4k_average(cc.c, bl.c, l.c, b.c);
        }
    }

    // Kernel 2 and 6
    maxDark = max3v(l.l, tl.l, bl.l);
    minLight = min3v(r.l, br.l, tr.l);

    if (minLight > cc.l && minLight > maxDark) {
        return a4k_average(cc.c, r.c, br.c, tr.c);
    } else {
        maxDark = max3v(r.l, br.l, tr.l);
        minLight = min3v(l.l, tl.l, bl.l);
        if (minLight > cc.l && minLight > maxDark) {
            return a4k_average(cc.c, l.c, tl.c, bl.c);
        }
    }

    // Kernel 3 and 7
    maxDark = max3v(cc.l, l.l, t.l);
    minLight = min3v(r.l, br.l, b.l);

    if (minLight > maxDark) {
        return a4k_average(cc.c, r.c, br.c, b.c);
    } else {
        maxDark = max3v(cc.l, r.l, b.l);
        minLight = min3v(t.l, l.l, tl.l);
        if (minLight > maxDark) {
            return a4k_average(cc.c, t.c, l.c, tl.c);
        }
    }

    return cc.c;
}

// ---- MMPX

#define src(x, y) tex.sample(smp, coord + float2(x, y) * 1.0 / source_size, level(0.0f))

static float luma(float4 col) {
    return dot(col.rgb, float3(0.2126, 0.7152, 0.0722)) * (1.0 - col.a);
}
static bool same(float4 B, float4 A0) { return all(B == A0); }
static bool notsame(float4 B, float4 A0) { return any(B != A0); }
static bool all_eq2(float4 B, float4 A0, float4 A1) { return (same(B,A0) && same(B,A1)); }
static bool all_eq3(float4 B, float4 A0, float4 A1, float4 A2) {
    return (same(B,A0) && same(B,A1) && same(B,A2));
}
static bool all_eq4(float4 B, float4 A0, float4 A1, float4 A2, float4 A3) {
    return (same(B,A0) && same(B,A1) && same(B,A2) && same(B,A3));
}
static bool any_eq3(float4 B, float4 A0, float4 A1, float4 A2) {
    return (same(B,A0) || same(B,A1) || same(B,A2));
}
static bool none_eq2(float4 B, float4 A0, float4 A1) { return (notsame(B,A0) && notsame(B,A1)); }
static bool none_eq4(float4 B, float4 A0, float4 A1, float4 A2, float4 A3) {
    return (notsame(B,A0) && notsame(B,A1) && notsame(B,A2) && notsame(B,A3));
}

fragment float4 filter_mmpx_fs(BlitVOut in [[stage_in]], texture2d<float> tex [[texture(0)]],
                               sampler smp [[sampler(0)]]) {

    float2 source_size = float2(tex.get_width(), tex.get_height());
    float2 pos = fract(in.uv * source_size) - float2(0.5, 0.5);
    float2 coord = in.uv - pos / source_size;

    float4 E = src(0.0,0.0);

    float4 A = src(-1.0,-1.0);
    float4 B = src(0.0,-1.0);
    float4 C = src(1.0,-1.0);

    float4 D = src(-1.0,0.0);
    float4 F = src(1.0,0.0);

    float4 G = src(-1.0,1.0);
    float4 H = src(0.0,1.0);
    float4 I = src(1.0,1.0);

    float4 J = E;
    float4 K = E;
    float4 L = E;
    float4 M = E;

    if(same(E,A) && same(E,B) && same(E,C) && same(E,D) && same(E,F) && same(E,G) && same(E,H) && same(E,I)) return E;

    float4 P  = src(0.0,2.0);
    float4 Q  = src(-2.0,0.0);
    float4 R  = src(2.0,0.0);
    float4 S  = src(0.0,2.0);

    float Bl = luma(B);
    float Dl = luma(D);
    float El = luma(E);
    float Fl = luma(F);
    float Hl = luma(H);

    if (((same(D,B) && notsame(D,H) && notsame(D,F))) && ((El>=Dl) || same(E,A)) && any_eq3(E,A,C,G) && ((El<Dl) || notsame(A,D) || notsame(E,P) || notsame(E,Q))) J=mix(D, J, 0.5);
    if (((same(B,F) && notsame(B,D) && notsame(B,H))) && ((El>=Bl) || same(E,C)) && any_eq3(E,A,C,I) && ((El<Bl) || notsame(C,B) || notsame(E,P) || notsame(E,R))) K=mix(B, K, 0.5);
    if (((same(H,D) && notsame(H,F) && notsame(H,B))) && ((El>=Hl) || same(E,G)) && any_eq3(E,A,G,I) && ((El<Hl) || notsame(G,H) || notsame(E,S) || notsame(E,Q))) L=mix(H, L, 0.5);
    if (((same(F,H) && notsame(F,B) && notsame(F,D))) && ((El>=Fl) || same(E,I)) && any_eq3(E,C,G,I) && ((El<Fl) || notsame(I,H) || notsame(E,R) || notsame(E,S))) M=mix(F, M, 0.5);

    if ((notsame(E,F) && all_eq4(E,C,I,D,Q) && all_eq2(F,B,H)) && notsame(F,src(3.0,0.0))) {M=mix(M, F, 0.5); K=mix(K, M, 0.5);};
    if ((notsame(E,D) && all_eq4(E,A,G,F,R) && all_eq2(D,B,H)) && notsame(D,src(-3.0,0.0))) {L=mix(L, D, 0.5); J=mix(J, L, 0.5);};
    if ((notsame(E,H) && all_eq4(E,G,I,B,P) && all_eq2(H,D,F)) && notsame(H,src(0.0,3.0))) {M=mix(M, H, 0.5); L=mix(L, M, 0.5);};
    if ((notsame(E,B) && all_eq4(E,A,C,H,S) && all_eq2(B,D,F)) && notsame(B,src(0.0,-3.0))) {K=mix(K, B, 0.5); J=mix(J, K, 0.5);};

    if ((Bl<El) && all_eq4(E,G,H,I,S) && none_eq4(E,A,D,C,F)) {K=mix(K, B, 0.5); J=mix(J, K, 0.5);}
    if ((Hl<El) && all_eq4(E,A,B,C,P) && none_eq4(E,D,G,I,F)) {M=mix(M, H, 0.5); L=mix(L, M, 0.5);}
    if ((Fl<El) && all_eq4(E,A,D,G,Q) && none_eq4(E,B,C,I,H)) {M=mix(M, F, 0.5); K=mix(K, M, 0.5);}
    if ((Dl<El) && all_eq4(E,C,F,I,R) && none_eq4(E,B,A,G,H)) {L=mix(L, D, 0.5); J=mix(J, L, 0.5);}

    if (notsame(H,B)) {
        if (notsame(H,A) && notsame(H,E) && notsame(H,C)) {
            if (all_eq3(H,G,F,R) && none_eq2(H,D,src(2.0,-1.0))) L=mix(M, L, 0.5);
            if (all_eq3(H,I,D,Q) && none_eq2(H,F,src(-2.0,-1.0))) M=mix(L, M, 0.5);
        }

        if (notsame(B,I) && notsame(B,G) && notsame(B,E)) {
            if (all_eq3(B,A,F,R) && none_eq2(B,D,src(2.0,1.0))) J=mix(K, L, 0.5);
            if (all_eq3(B,C,D,Q) && none_eq2(B,F,src(-2.0,1.0))) K=mix(J, K, 0.5);
        }
    }

    if (notsame(F,D)) {
        if (notsame(D,I) && notsame(D,E) && notsame(D,C)) {
            if (all_eq3(D,A,H,S) && none_eq2(D,B,src(1.0,2.0))) J=mix(L, J, 0.5);
            if (all_eq3(D,G,B,P) && none_eq2(D,H,src(1.0,2.0))) L=mix(J, L, 0.5);
        }

        if (notsame(F,E) && notsame(F,A) && notsame(F,G)) {
            if (all_eq3(F,C,H,S) && none_eq2(F,B,src(-1.0,2.0))) K=mix(M, K, 0.5);
            if (all_eq3(F,I,B,P) && none_eq2(F,H,src(-1.0,-2.0))) M=mix(K, M, 0.5);
        }
    }

    float2 a = fract(in.uv * source_size);
    float4 colour = (a.x < 0.5) ? (a.y < 0.5 ? J : L) : (a.y < 0.5 ? K : M);
    return colour;
}

// ---- xBRZ (freescale)

constant int BLEND_NONE = 0;
constant int BLEND_NORMAL = 1;
constant int BLEND_DOMINANT = 2;
constant float LUMINANCE_WEIGHT = 1.0;
constant float EQUAL_COLOR_TOLERANCE = 30.0 / 255.0;
constant float STEEP_DIRECTION_THRESHOLD = 2.2;
constant float DOMINANT_DIRECTION_THRESHOLD = 3.6;

static bool eq(float4 a, float4 b) {
    return all(a == b);
}

static float xbrz_dist(float4 a, float4 b) {
    // https://en.wikipedia.org/wiki/YCbCr#ITU-R_BT.2020_conversion
    const float3 K = float3(0.2627, 0.6780, 0.0593);
    const float3x3 MATRIX = float3x3(K, float3(-.5 * K.x / (1.0 - K.z), -.5 * K.y / (1.0 - K.z), .5),
                                     float3(.5, -.5 * K.y / (1.0 - K.x), -.5 * K.z / (1.0 - K.x)));
    float4 diff = a - b;
    float3 YCbCr = diff.rgb * MATRIX;
    float d = length(YCbCr);
    return sqrt(a.a * b.a * d * d + diff.a * diff.a);
}

static bool IsPixEqual(float4 pixA, float4 pixB) {
    return xbrz_dist(pixA, pixB) < EQUAL_COLOR_TOLERANCE;
}

static float GetLeftRatio(float2 center, float2 origin, float2 direction, float scale) {
    float2 P0 = center - origin;
    float2 proj = direction * (dot(P0, direction) / dot(direction, direction));
    float2 distv = P0 - proj;
    float2 orth = float2(-direction.y, direction.x);
    float side = sign(dot(P0, orth));
    float v = side * length(distv * scale);
    return smoothstep(-sqrt(2.0) / 2.0, sqrt(2.0) / 2.0, v);
}

#define P(x, y) tex.sample(smp, coord, level(0.0f), int2(x, y))

fragment float4 filter_xbrz_fs(BlitVOut in [[stage_in]], texture2d<float> tex [[texture(0)]],
                               sampler smp [[sampler(0)]], constant BlitParams& params [[buffer(0)]]) {
    const float scale = params.lod;

    float2 source_size = float2(tex.get_width(), tex.get_height());
    float2 pos = fract(in.uv * source_size) - float2(0.5, 0.5);
    float2 coord = in.uv - pos / source_size;

    //---------------------------------------
    // Input Pixel Mapping:  -|x|x|x|-
    //                       x|A|B|C|x
    //                       x|D|E|F|x
    //                       x|G|H|I|x
    //                       -|x|x|x|-
    float4 A = P(-1, -1);
    float4 B = P(0, -1);
    float4 C = P(1, -1);
    float4 D = P(-1, 0);
    float4 E = P(0, 0);
    float4 F = P(1, 0);
    float4 G = P(-1, 1);
    float4 H = P(0, 1);
    float4 I = P(1, 1);
    // blendResult Mapping: x|y|
    //                      w|z|
    int4 blendResult = int4(BLEND_NONE, BLEND_NONE, BLEND_NONE, BLEND_NONE);
    // Preprocess corners
    // Pixel Tap Mapping: -|-|-|-|-
    //                    -|-|B|C|-
    //                    -|D|E|F|x
    //                    -|G|H|I|x
    //                    -|-|x|x|-
    if (!((eq(E, F) && eq(H, I)) || (eq(E, H) && eq(F, I)))) {
        float dist_H_F = xbrz_dist(G, E) + xbrz_dist(E, C) + xbrz_dist(P(0, 2), I) +
                         xbrz_dist(I, P(2, 0)) + (4.0 * xbrz_dist(H, F));
        float dist_E_I = xbrz_dist(D, H) + xbrz_dist(H, P(1, 2)) + xbrz_dist(B, F) +
                         xbrz_dist(F, P(2, 1)) + (4.0 * xbrz_dist(E, I));
        bool dominantGradient = (DOMINANT_DIRECTION_THRESHOLD * dist_H_F) < dist_E_I;
        blendResult.z = ((dist_H_F < dist_E_I) && !eq(E, F) && !eq(E, H))
                            ? ((dominantGradient) ? BLEND_DOMINANT : BLEND_NORMAL)
                            : BLEND_NONE;
    }
    // Pixel Tap Mapping: -|-|-|-|-
    //                    -|A|B|-|-
    //                    x|D|E|F|-
    //                    x|G|H|I|-
    //                    -|x|x|-|-
    if (!((eq(D, E) && eq(G, H)) || (eq(D, G) && eq(E, H)))) {
        float dist_G_E = xbrz_dist(P(-2, 1), D) + xbrz_dist(D, B) + xbrz_dist(P(-1, 2), H) +
                         xbrz_dist(H, F) + (4.0 * xbrz_dist(G, E));
        float dist_D_H = xbrz_dist(P(-2, 0), G) + xbrz_dist(G, P(0, 2)) + xbrz_dist(A, E) +
                         xbrz_dist(E, I) + (4.0 * xbrz_dist(D, H));
        bool dominantGradient = (DOMINANT_DIRECTION_THRESHOLD * dist_D_H) < dist_G_E;
        blendResult.w = ((dist_G_E > dist_D_H) && !eq(E, D) && !eq(E, H))
                            ? ((dominantGradient) ? BLEND_DOMINANT : BLEND_NORMAL)
                            : BLEND_NONE;
    }
    // Pixel Tap Mapping: -|-|x|x|-
    //                    -|A|B|C|x
    //                    -|D|E|F|x
    //                    -|-|H|I|-
    //                    -|-|-|-|-
    if (!((eq(B, C) && eq(E, F)) || (eq(B, E) && eq(C, F)))) {
        float dist_E_C = xbrz_dist(D, B) + xbrz_dist(B, P(1, -2)) + xbrz_dist(H, F) +
                         xbrz_dist(F, P(2, -1)) + (4.0 * xbrz_dist(E, C));
        float dist_B_F = xbrz_dist(A, E) + xbrz_dist(E, I) + xbrz_dist(P(0, -2), C) +
                         xbrz_dist(C, P(2, 0)) + (4.0 * xbrz_dist(B, F));
        bool dominantGradient = (DOMINANT_DIRECTION_THRESHOLD * dist_B_F) < dist_E_C;
        blendResult.y = ((dist_E_C > dist_B_F) && !eq(E, B) && !eq(E, F))
                            ? ((dominantGradient) ? BLEND_DOMINANT : BLEND_NORMAL)
                            : BLEND_NONE;
    }
    // Pixel Tap Mapping: -|x|x|-|-
    //                    x|A|B|C|-
    //                    x|D|E|F|-
    //                    -|G|H|-|-
    //                    -|-|-|-|-
    if (!((eq(A, B) && eq(D, E)) || (eq(A, D) && eq(B, E)))) {
        float dist_D_B = xbrz_dist(P(-2, 0), A) + xbrz_dist(A, P(0, -2)) + xbrz_dist(G, E) +
                         xbrz_dist(E, C) + (4.0 * xbrz_dist(D, B));
        float dist_A_E = xbrz_dist(P(-2, -1), D) + xbrz_dist(D, H) + xbrz_dist(P(-1, -2), B) +
                         xbrz_dist(B, F) + (4.0 * xbrz_dist(A, E));
        bool dominantGradient = (DOMINANT_DIRECTION_THRESHOLD * dist_D_B) < dist_A_E;
        blendResult.x = ((dist_D_B < dist_A_E) && !eq(E, D) && !eq(E, B))
                            ? ((dominantGradient) ? BLEND_DOMINANT : BLEND_NORMAL)
                            : BLEND_NONE;
    }
    float4 res = E;
    // Pixel Tap Mapping: -|-|-|-|-
    //                    -|-|B|C|-
    //                    -|D|E|F|x
    //                    -|G|H|I|x
    //                    -|-|x|x|-
    if (blendResult.z != BLEND_NONE) {
        float dist_F_G = xbrz_dist(F, G);
        float dist_H_C = xbrz_dist(H, C);
        bool doLineBlend = (blendResult.z == BLEND_DOMINANT ||
                            !((blendResult.y != BLEND_NONE && !IsPixEqual(E, G)) ||
                              (blendResult.w != BLEND_NONE && !IsPixEqual(E, C)) ||
                              (IsPixEqual(G, H) && IsPixEqual(H, I) && IsPixEqual(I, F) &&
                               IsPixEqual(F, C) && !IsPixEqual(E, I))));
        float2 origin = float2(0.0, 1.0 / sqrt(2.0));
        float2 direction = float2(1.0, -1.0);
        if (doLineBlend) {
            bool haveShallowLine =
                (STEEP_DIRECTION_THRESHOLD * dist_F_G <= dist_H_C) && !eq(E, G) && !eq(D, G);
            bool haveSteepLine =
                (STEEP_DIRECTION_THRESHOLD * dist_H_C <= dist_F_G) && !eq(E, C) && !eq(B, C);
            origin = haveShallowLine ? float2(0.0, 0.25) : float2(0.0, 0.5);
            direction.x += haveShallowLine ? 1.0 : 0.0;
            direction.y -= haveSteepLine ? 1.0 : 0.0;
        }
        float4 blendPix = mix(H, F, step(xbrz_dist(E, F), xbrz_dist(E, H)));
        res = mix(res, blendPix, GetLeftRatio(pos, origin, direction, scale));
    }
    // Pixel Tap Mapping: -|-|-|-|-
    //                    -|A|B|-|-
    //                    x|D|E|F|-
    //                    x|G|H|I|-
    //                    -|x|x|-|-
    if (blendResult.w != BLEND_NONE) {
        float dist_H_A = xbrz_dist(H, A);
        float dist_D_I = xbrz_dist(D, I);
        bool doLineBlend = (blendResult.w == BLEND_DOMINANT ||
                            !((blendResult.z != BLEND_NONE && !IsPixEqual(E, A)) ||
                              (blendResult.x != BLEND_NONE && !IsPixEqual(E, I)) ||
                              (IsPixEqual(A, D) && IsPixEqual(D, G) && IsPixEqual(G, H) &&
                               IsPixEqual(H, I) && !IsPixEqual(E, G))));
        float2 origin = float2(-1.0 / sqrt(2.0), 0.0);
        float2 direction = float2(1.0, 1.0);
        if (doLineBlend) {
            bool haveShallowLine =
                (STEEP_DIRECTION_THRESHOLD * dist_H_A <= dist_D_I) && !eq(E, A) && !eq(B, A);
            bool haveSteepLine =
                (STEEP_DIRECTION_THRESHOLD * dist_D_I <= dist_H_A) && !eq(E, I) && !eq(F, I);
            origin = haveShallowLine ? float2(-0.25, 0.0) : float2(-0.5, 0.0);
            direction.y += haveShallowLine ? 1.0 : 0.0;
            direction.x += haveSteepLine ? 1.0 : 0.0;
        }
        origin = origin;
        direction = direction;
        float4 blendPix = mix(H, D, step(xbrz_dist(E, D), xbrz_dist(E, H)));
        res = mix(res, blendPix, GetLeftRatio(pos, origin, direction, scale));
    }
    // Pixel Tap Mapping: -|-|x|x|-
    //                    -|A|B|C|x
    //                    -|D|E|F|x
    //                    -|-|H|I|-
    //                    -|-|-|-|-
    if (blendResult.y != BLEND_NONE) {
        float dist_B_I = xbrz_dist(B, I);
        float dist_F_A = xbrz_dist(F, A);
        bool doLineBlend = (blendResult.y == BLEND_DOMINANT ||
                            !((blendResult.x != BLEND_NONE && !IsPixEqual(E, I)) ||
                              (blendResult.z != BLEND_NONE && !IsPixEqual(E, A)) ||
                              (IsPixEqual(I, F) && IsPixEqual(F, C) && IsPixEqual(C, B) &&
                               IsPixEqual(B, A) && !IsPixEqual(E, C))));
        float2 origin = float2(1.0 / sqrt(2.0), 0.0);
        float2 direction = float2(-1.0, -1.0);
        if (doLineBlend) {
            bool haveShallowLine =
                (STEEP_DIRECTION_THRESHOLD * dist_B_I <= dist_F_A) && !eq(E, I) && !eq(H, I);
            bool haveSteepLine =
                (STEEP_DIRECTION_THRESHOLD * dist_F_A <= dist_B_I) && !eq(E, A) && !eq(D, A);
            origin = haveShallowLine ? float2(0.25, 0.0) : float2(0.5, 0.0);
            direction.y -= haveShallowLine ? 1.0 : 0.0;
            direction.x -= haveSteepLine ? 1.0 : 0.0;
        }
        float4 blendPix = mix(F, B, step(xbrz_dist(E, B), xbrz_dist(E, F)));
        res = mix(res, blendPix, GetLeftRatio(pos, origin, direction, scale));
    }
    // Pixel Tap Mapping: -|x|x|-|-
    //                    x|A|B|C|-
    //                    x|D|E|F|-
    //                    -|G|H|-|-
    //                    -|-|-|-|-
    if (blendResult.x != BLEND_NONE) {
        float dist_D_C = xbrz_dist(D, C);
        float dist_B_G = xbrz_dist(B, G);
        bool doLineBlend = (blendResult.x == BLEND_DOMINANT ||
                            !((blendResult.w != BLEND_NONE && !IsPixEqual(E, C)) ||
                              (blendResult.y != BLEND_NONE && !IsPixEqual(E, G)) ||
                              (IsPixEqual(C, B) && IsPixEqual(B, A) && IsPixEqual(A, D) &&
                               IsPixEqual(D, G) && !IsPixEqual(E, A))));
        float2 origin = float2(0.0, -1.0 / sqrt(2.0));
        float2 direction = float2(-1.0, 1.0);
        if (doLineBlend) {
            bool haveShallowLine =
                (STEEP_DIRECTION_THRESHOLD * dist_D_C <= dist_B_G) && !eq(E, C) && !eq(F, C);
            bool haveSteepLine =
                (STEEP_DIRECTION_THRESHOLD * dist_B_G <= dist_D_C) && !eq(E, G) && !eq(H, G);
            origin = haveShallowLine ? float2(0.0, -0.25) : float2(0.0, -0.5);
            direction.x -= haveShallowLine ? 1.0 : 0.0;
            direction.y += haveSteepLine ? 1.0 : 0.0;
        }
        float4 blendPix = mix(D, B, step(xbrz_dist(E, B), xbrz_dist(E, D)));
        res = mix(res, blendPix, GetLeftRatio(pos, origin, direction, scale));
    }
    return res;
}
)";

/// How the camera moved between two frames (RasterizerMetal::EncodeCameraFit): one thread, at most
/// a few thousand vertices a few times over. A weighted least squares fit, the weights taken again
/// from how far off each vertex is, so that what moves by itself (the character) stops counting.
inline constexpr const char* CAMERA_FIT = R"(
#include <metal_stdlib>
using namespace metal;
kernel void camera_fit(device const float4* positions [[buffer(0)]],
                       device const uint2* samples [[buffer(1)]],
                       device float4* result [[buffer(2)]],
                       constant uint& n [[buffer(3)]]) {
    float scale = 0.0f;
    uint used = 0;
    for (uint i = 0; i < n; ++i) {
        const float4 a = positions[samples[i].x];
        const float4 b = positions[samples[i].y];
        if (all(isfinite(a)) && all(isfinite(b)) && a.w > 1e-3f && b.w > 1e-3f &&
            abs(a.w - 1.0f) > 1e-5f) {
            scale += a.w;
            ++used;
        }
    }
    // (The last value says the fit was made, whether it found the camera or not.)
    result[4] = float4(0.0f, 0.0f, 0.0f, float(used) + 1.0f);
    if (used < 32) {
        return;
    }
    scale /= float(used);
    float4 rows[4];
    const float limits[6] = {0.1f, 0.05f, 0.02f, 0.01f, 0.005f, 0.003f};
    float share = 0.0f;
    for (uint pass = 0; pass <= 6; ++pass) {
        // m: the normal equations (left 4x4) and their four right hand sides.
        float m[4][8] = {};
        uint follow = 0;
        for (uint i = 0; i < n; ++i) {
            const float4 a = positions[samples[i].x];
            const float4 b = positions[samples[i].y];
            if (!(all(isfinite(a)) && all(isfinite(b)) && a.w > 1e-3f && b.w > 1e-3f &&
                  abs(a.w - 1.0f) > 1e-5f)) {
                continue;
            }
            const float4 q = float4(a.x / scale, a.y / scale, a.w / scale - 1.0f, 1.0f);
            float weight = 1.0f;
            if (pass > 0) {
                const float4 p = float4(dot(rows[0], q), dot(rows[1], q), dot(rows[2], q),
                                        dot(rows[3], q));
                const float off = p.w > 1e-6f ? length(p.xy / p.w - b.xy / b.w) : 1.0f;
                follow += off < 0.005f ? 1 : 0;
                const float r = off / limits[min(pass - 1, 5u)];
                // Nothing at all beyond the limit: what moves by itself must not be what
                // says how the camera moved off a flat floor.
                const float inside = max(0.0f, 1.0f - r * r);
                weight = inside * inside;
            }
            // Solved for the change from no motion (which takes q to x, y, w, w; z is not a
            // function of q alone and is solved for whole): a still camera then comes out exact.
            const float4 target = b / scale - float4(q.x, q.y, 0.0f, q.z + q.w);
            for (uint row = 0; row < 4; ++row) {
                for (uint column = 0; column < 4; ++column) {
                    m[row][column] += weight * q[row] * q[column];
                    m[row][column + 4] += weight * q[row] * target[column];
                }
            }
        }
        share = float(follow) / float(used);
        if (pass == 6) {
            break;
        }
        for (uint k = 0; k < 4; ++k) {
            uint best = k;
            for (uint row = k + 1; row < 4; ++row) {
                if (abs(m[row][k]) > abs(m[best][k])) {
                    best = row;
                }
            }
            // Samples all on one flat surface (or nearly) do not say how the camera moved off
            // it. (A flat floor left a pivot of 1e-4 a sample, a room 1e-2 and more.)
            if (!(abs(m[best][k]) > 3e-4f * float(used))) {
                return;
            }
            for (uint column = 0; column < 8; ++column) {
                const float swapped = m[k][column];
                m[k][column] = m[best][column];
                m[best][column] = swapped;
            }
            const float inverse = 1.0f / m[k][k];
            for (uint column = 0; column < 8; ++column) {
                m[k][column] *= inverse;
            }
            for (uint row = 0; row < 4; ++row) {
                if (row != k) {
                    const float factor = m[row][k];
                    for (uint column = 0; column < 8; ++column) {
                        m[row][column] -= factor * m[k][column];
                    }
                }
            }
        }
        // Column c of the solution makes component c of the position before.
        for (uint c = 0; c < 4; ++c) {
            rows[c] = float4(m[0][c + 4], m[1][c + 4], m[2][c + 4], m[3][c + 4]);
        }
        rows[0].x += 1.0f;
        rows[1].y += 1.0f;
        rows[3].z += 1.0f;
        rows[3].w += 1.0f;
    }
    for (uint c = 0; c < 4; ++c) {
        result[c] = rows[c];
    }
    // Used only when a good part of the vertices follow it.
    result[4] = float4(share >= 0.3f ? 1.0f : 0.0f, scale, share, float(used));
}

)";

} // namespace Metal::Shaders
