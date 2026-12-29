# Metal 4 renderer

Selected with `Settings::GraphicsAPI::Metal4` (iOS: Settings > Image Quality > Metal 4 Renderer).
`Metal4::CreateRenderer` checks `Metal4::IsSupported()` (iOS 26+, `MTLGPUFamilyMetal4`) and falls back
to the classic Metal renderer when Metal 4 is not available.

## What runs on Metal 4 (the lane)

With the toggle on, the Metal renderer's scheduler creates a `Metal4::Lane` (`m4_lane.h/.mm`) and
records everything on its Metal 4 queue:

- **Passes and copies:** the scheduler's own passes, copies and clears (the game's draws,
  uploads, downloads, conversions).
- **The command buffer adapter:** everything the renderer records into
  `Scheduler::CommandBuffer()`. That includes render and compute encoders (TAA's motion and
  sharpening, frame generation's depth), event signals and waits, and completion handlers (a
  shared-event listener runs them once the work before them is done).
- **MetalFX:** the screens' spatial upscaling and TAA use MetalFX's Metal 4 effects
  (`newSpatialScalerWithDevice:compiler:`, `newTemporalScalerWithDevice:compiler:`), encoded
  into the lane's command buffer through `Scheduler::Metal4CommandBufferForEffect`. Before an
  effect, all its textures go into the residency set (the Metal 4 effects write nothing when they
  are not resident), and a pass waits for all earlier work and updates the effect's fence.
- **Presentation:** the pass into a drawable waits for the display to be done with it
  (`waitForDrawable:`, set up by `Scheduler::UseDrawable`). After the submit the queue signals
  the drawable, and it is presented directly (`present`, `presentAtTime:` for pacing). The
  layer's residency set goes to the queue, and leaves it when the layer is gone or no longer used
  (a queue takes 32 at most).
- **Frame generation with MetalFX:** the Metal 4 frame interpolator is encoded into the main lane,
  as a submit of its own right after the game's frame. No events between two queues.
- **Pipelines:** one that is not in the binary archive is built with an `MTL4Compiler`, as a
  flexible pipeline that is then specialized (`PipelineCache::BuildMetal4Pipeline`). The archive still
  gets the classic descriptor.

Every tick ends on the lane, so waits and readbacks wait on its completion event.

## The lanes

Each has a Metal 4 queue of its own, with its own argument tables, residency and command buffers,
and is only used by one thread at a time:

- **The main lane** (`Scheduler`, the emulation thread): everything above. An external display is
  always drawn here.
- **The display pacer's** (`DisplayPacer::m4`, the display link's thread): draws the finished frames
  into the drawables with display-driven pacing (Sync to Display Refresh, or frame generation). Made
  anew with each pacer.
- **Frame generation's** (`fg_show_lane`, the callbacks that show frames, one at a time): what they
  draw themselves. That is a VideoToolbox frame, and both frames without display-driven pacing.

Frames go from one lane to another either finished (their completion handler has run) or with an
event the other lane waits for.

`Lane::Create` returns nullptr when Metal cannot make all of it. Without the main lane the game runs
on classic Metal, without one of the other two just that part does.

The scheduler's encoders are adapters (`AZM4RenderEncoder`, `AZM4BlitEncoder`) that take the
classic encoder calls and record them the Metal 4 way:

- **Bindings:** a vertex and a fragment `MTL4ArgumentTable`, read by the encoder at each draw.
- **Inline data:** `set*Bytes` is copied into a per-command-buffer upload ring and bound by GPU
  address.
- **Retention and residency:** every resource an adapter touches is kept alive until the GPU is done
  with it, and put in the lane's residency set, which it leaves after 64 submits without use.
- **Hazards:** Metal 4 tracks none. A render pass waits for all earlier work before its fragment
  stage (and before its vertex stage after a copy into a buffer). A copy only waits when it
  conflicts with earlier work: it reads what that work wrote, or writes what it read or wrote.
  Views count as their parent texture and buffer textures as their buffer, so a missed conflict
  can't come from aliasing; an unneeded wait only costs a barrier.
  - A barrier holds back only the stages it names. That of a render pass does not hold back copies,
    so it must not empty `read_since` / `written_since`: a copy of what was drawn two passes ago
    would no longer wait for it.
  - The encoders see what is bound, not what a shader writes. A texture written by a fragment
    shader needs `NoteShaderWrite`, a buffer written by vertex shaders for later ones
    `NoteVertexWrites`.

A call the adapters do not implement is logged as `Metal 4: the render pass adapter has no <selector>`
before the app stops. Add that call to the adapter.

## Still classic

- **A classic frame interpolator** on `fx_queue`, when MetalFX has no Metal 4 one for the device.
- **VideoToolbox** makes its frames outside of Metal. They are shown as described above.
- **The lighting self-test** of the pipeline cache, once at the start.

## Not yet

- **GPU statistics:** the lanes' GPU time is counted, but pass timing (GPU Pass Timing) and the
  stages of a made frame are only measured on classic Metal.
- **Render pass barriers:** still wait for all earlier work (before the fragment stage). Narrowing
  them needs a pass's texture reads before its first draw.
