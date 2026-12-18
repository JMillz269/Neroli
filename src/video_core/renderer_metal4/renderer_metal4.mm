// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#import <Metal/Metal.h>

#include "common/logging/log.h"
#include "video_core/renderer_base.h"
#include "video_core/renderer_metal/renderer_metal.h"
#include "video_core/renderer_metal4/renderer_metal4.h"

namespace Metal4 {

bool IsSupported() {
    if (@available(iOS 26.0, macOS 26.0, *)) {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        return device != nil && [device supportsFamily:MTLGPUFamilyMetal4];
    }
    return false;
}

std::unique_ptr<VideoCore::RendererBase> CreateRenderer(Core::System& system, Pica::PicaCore& pica,
                                                        Frontend::EmuWindow& window,
                                                        Frontend::EmuWindow* secondary_window) {
    if (!IsSupported()) {
        LOG_WARNING(Render, "Metal 4 is not available on this device, using the Metal renderer");
        return Metal::CreateRenderer(system, pica, window, secondary_window);
    }
    // The Metal renderer, whose scheduler records the game's passes and copies on a Metal 4
    // queue when this renderer is selected (see Metal4::Lane). Presentation, MetalFX and frame
    // generation stay on the classic queue.
    LOG_INFO(Render, "Metal 4 is available, using the Metal 4 lane");
    return Metal::CreateRenderer(system, pica, window, secondary_window);
}

} // namespace Metal4
