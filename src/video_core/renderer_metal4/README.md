# Metal 4 backend (work in progress)

Selected with `Settings::GraphicsAPI::Metal4` (iOS: Settings > Image Quality > Metal 4 Renderer).
`Metal4::CreateRenderer` checks `Metal4::IsSupported()` (iOS 26+, `MTLGPUFamilyMetal4`) and falls back
to the classic Metal renderer when Metal 4 is not available.

## Status

Stage 0 only: setting, availability check, fallback. The renderer returned is still the classic
Metal renderer. Nothing here has been compiled or run on a device yet.

## Port plan (classic Metal -> Metal 4)

Check every class and selector against the iOS 26 SDK headers before use.

1. Queue and submission (`mtl_instance.mm`, `mtl_scheduler.mm`): `MTL4CommandQueue`,
   `MTL4CommandAllocator`, `MTL4CommandBuffer` replace `newCommandQueue` / `commandBuffer`.
   Allocators are reset per frame, command buffers are reused. Completion moves to shared events.
2. Residency (`mtl_texture_runtime.mm`, `mtl_stream_buffer.mm`): `MTLResidencySet` holding the
   render targets, texture cache and stream buffers, attached to the queue.
3. Bindings (`mtl_rasterizer.mm`): `MTL4ArgumentTable` for buffers, textures and samplers in place
   of per-encoder `setVertexBuffer` / `setFragmentTexture` calls.
4. Encoders (`mtl_scheduler.mm`, `renderer_metal.mm`): `MTL4RenderCommandEncoder` and
   `MTL4ComputeCommandEncoder`, with explicit barriers where the classic encoders rely on
   automatic hazard tracking.
5. Pipelines (`mtl_pipeline_cache.mm`): `MTL4Compiler` for pipeline creation, so shader compiles can
   run off the render thread without blocking a draw.
6. Presentation and MetalFX (`renderer_metal.mm`): keep the existing present path and the MetalFX
   upscaling, frame interpolation and TAA, adapted to Metal 4 command buffers.

Each stage should leave the game playable with the toggle on, so it can be tested on a device before
the next one starts.
