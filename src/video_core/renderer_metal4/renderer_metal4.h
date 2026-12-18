// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include <memory>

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

namespace Metal4 {

/// Whether this device and OS can run the Metal 4 API (iOS 26 or later, and a GPU of the Metal 4
/// family: A14 and newer on iPhone, M1 and newer on iPad).
bool IsSupported();

/**
 * Creates the Metal 4 renderer, or the classic Metal renderer when Metal 4 is not available.
 *
 * Stage 0 (this file): the selection, the availability check and the fallback. The returned
 * renderer is the classic Metal renderer until the stages in docs/metal4-port.md are done.
 */
std::unique_ptr<VideoCore::RendererBase> CreateRenderer(Core::System& system, Pica::PicaCore& pica,
                                                        Frontend::EmuWindow& window,
                                                        Frontend::EmuWindow* secondary_window);

} // namespace Metal4
