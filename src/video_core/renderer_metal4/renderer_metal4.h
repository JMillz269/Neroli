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
 * With Metal 4 available this is the Metal renderer running its scheduler's passes and copies
 * on a Metal 4 queue (see Metal4::Lane in m4_lane.h).
 */
std::unique_ptr<VideoCore::RendererBase> CreateRenderer(Core::System& system, Pica::PicaCore& pica,
                                                        Frontend::EmuWindow& window,
                                                        Frontend::EmuWindow* secondary_window);

} // namespace Metal4
