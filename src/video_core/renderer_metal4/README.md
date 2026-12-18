# Metal 4 renderer

Selected with `Settings::GraphicsAPI::Metal4` (iOS: Settings > Image Quality > Metal 4 Renderer).
`Metal4::CreateRenderer` checks `Metal4::IsSupported()` (iOS 26+, `MTLGPUFamilyMetal4`) and falls back
to the classic Metal renderer when Metal 4 is not available.

## What runs on Metal 4 (the lane)

With the toggle on, the Metal renderer's scheduler creates a `Metal4::Lane` (`m4_lane.h/.mm`):

- **On the Metal 4 queue:** every pass and copy the scheduler opens itself (`BeginRendering`,
  `BlitEncoder`, the clears): the game's draws, texture uploads, downloads and conversions.
- **On the classic queue:** everything recorded directly into `Scheduler::CommandBuffer()`, which is
  presentation, MetalFX upscaling and TAA, frame generation, game motion, and any pass into a
  drawable.

The two queues are ordered with two shared events, one for each direction. Every tick still ends
with a classic command buffer that waits for the lane, so ticks, `Wait`, readbacks and the stream
buffers work as before.

The scheduler's encoders are adapters (`AZM4RenderEncoder`, `AZM4BlitEncoder`) that take the
classic encoder calls and record them the Metal 4 way:

- **Bindings:** a vertex and a fragment `MTL4ArgumentTable`, read by the encoder at each draw.
- **Inline data:** `set*Bytes` is copied into a per-command-buffer upload ring and bound by GPU
  address.
- **Retention and residency:** every resource an adapter touches is kept alive and put in that
  command buffer's residency set until the GPU is done with it.
- **Hazards:** Metal 4 tracks none, so every pass waits for all work before it on the queue, and
  every copy waits for the copies before it in its encoder. This is conservative.

A call the adapters do not implement is logged as `Metal 4: the render pass adapter has no <selector>`
before the app stops. Add that call to the adapter.

## Not yet

- **GPU statistics:** pass timing is off in the lane, and the GPU time in the statistics only
  counts classic command buffers.
- **Barriers:** they are full barriers. Narrowing them (per-resource or per-stage) is the next
  performance step once the lane is correct.
- **Pipelines:** these are still built with the classic API. `MTL4Compiler` would move shader
  compiles off the render thread.
- **The rest of the frame:** presentation, MetalFX and frame generation would need the Metal 4
  MetalFX classes.
