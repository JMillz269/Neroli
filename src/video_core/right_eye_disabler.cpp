// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#include "common/logging/log.h"
#include "common/settings.h"
#include "right_eye_disabler.h"
#include "video_core/gpu.h"
#include "video_core/gpu_impl.h"

namespace VideoCore {
bool RightEyeDisabler::ShouldAllowCmdQueueTrigger(PAddr addr, u32 size) {
    if (!enabled || !enable_for_frame)
        return true;

    constexpr u32 top_screen_size = 0x00469000;

    if (report_end_frame_pending) {
        ReportEndFrame();
        report_end_frame_pending = false;
    }
    cmd_queue_trigger_happened = true;

    auto guess = gpu.impl->pica.GuessCmdRenderProperties(addr, size);
    if (tracing) {
        trace += fmt::format(" | list ({}; taken for {} at {:#x}, viewport {:#x})",
                             gpu.impl->pica.DescribeCmdList(addr, size),
                             guess.has_draw ? "draws" : "no draws", guess.paddr, guess.vp_height);
    }
    if (guess.has_draw && guess.vp_height == top_screen_size && !top_screen_blocked) {
        if (top_screen_buf == 0) {
            top_screen_buf = guess.paddr;
        }
        top_screen_drawn = true;
        if (top_screen_transfered) {
            cmd_trigger_blocked = true;
            if (tracing) {
                trace += " SKIPPED";
            }
            return false;
        }
    }

    cmd_trigger_blocked = false;
    return true;
}
bool RightEyeDisabler::ShouldAllowDisplayTransfer(PAddr src_address, size_t size) {
    if (!enabled || !enable_for_frame)
        return true;

    if (tracing) {
        trace += fmt::format(" | copy {:#x} -> {:#x}, height {}", src_address,
                             gpu.impl->pica.regs.display_transfer_config.GetPhysicalOutputAddress(),
                             size);
    }

    if (size >= 400 && !top_screen_blocked) {
        if (top_screen_drawn && src_address == top_screen_buf) {
            top_screen_transfered = true;
        }

        if (src_address == top_screen_buf && cmd_trigger_blocked) {
            top_screen_blocked = true;
            if (tracing) {
                trace += " SKIPPED";
            }
            return false;
        }
    }

    if (cmd_queue_trigger_happened)
        display_tranfer_happened = true;
    return true;
}
void RightEyeDisabler::ReportEndFrame() {
    if (!enabled)
        return;

    enable_for_frame = Settings::values.disable_right_eye_render.GetValue();

    if (display_tranfer_happened) {
        EndTracedFrame();
        top_screen_drawn = false;
        top_screen_transfered = false;
        top_screen_blocked = false;
        cmd_queue_trigger_happened = false;
        cmd_trigger_blocked = false;
        display_tranfer_happened = false;
        top_screen_buf = 0;
    } else {
        report_end_frame_pending = true;
    }
}

void RightEyeDisabler::EndTracedFrame() {
    if (tracing) {
        LOG_INFO(Render, "Disable Right Eye Render, one frame of the game:{}", trace);
        trace.clear();
        tracing = false;
        traces_done++;
    }
    if (enable_for_frame && traces_done < MAX_TRACES && ++trace_frames % TRACE_INTERVAL == 0) {
        tracing = true;
    }
}
} // namespace VideoCore
