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

Every tick ends on the lane, so waits and readbacks wait on its completion event. Frame
generation (`fx_queue`, the frame interpolator) and the display pacer still commit to classic
queues. Events order them with the lane, and a work-free marker command buffer on the classic
queue waits for each tick, so what they commit there comes after it, as before.

The scheduler's encoders are adapters (`AZM4RenderEncoder`, `AZM4BlitEncoder`) that take the
classic encoder calls and record them the Metal 4 way:

- **Bindings:** a vertex and a fragment `MTL4ArgumentTable`, read by the encoder at each draw.
- **Inline data:** `set*Bytes` is copied into a per-command-buffer upload ring and bound by GPU
  address.
- **Retention and residency:** every resource an adapter touches is kept alive and put in that
  command buffer's residency set until the GPU is done with it.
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

## Not yet

- **GPU statistics:** pass timing is off in the lane, and the GPU time in the statistics only
  counts classic command buffers.
- **Render pass barriers:** still wait for all earlier work (before the fragment stage). Narrowing
  them needs a pass's texture reads before its first draw.
- **Pipelines:** these are still built with the classic API. `MTL4Compiler` would move shader
  compiles off the render thread.
- **Frame generation:** its queue, the frame interpolator and the display pacer's queue would need
  the Metal 4 frame interpolator. That is stage 2.
