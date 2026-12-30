// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

NS_ASSUME_NONNULL_BEGIN

/// Makes the frame between two finished frames. Implemented by the app (with Apple's frame
/// interpolation), called by the renderer on its thread. The frames live in numbered slots of
/// textures that the generator owns, because the interpolation reads and writes pixel buffers.
///
/// The slots have a generation, a number that goes up whenever they are replaced or given to other
/// frames. A frame being made keeps the slots and the session it was started with until it is
/// done, however late, so it never writes into those of a later generation.
@protocol AZFrameGenerating <NSObject>

/// Gets ready for frames of this size: a new session with this many new slots. Returns their
/// generation, or 0 when interpolation is not possible.
- (int64_t)prepareWithDevice:(id<MTLDevice>)device
                       width:(NSInteger)width
                      height:(NSInteger)height
                       slots:(NSInteger)slots NS_SWIFT_NAME(prepare(device:width:height:slots:));

/// A plane of a slot: 0 the luma (R8), 1 the chroma (RG8, half the size). The frames are 4:2:0
/// YCbCr, which is what the interpolation takes. The renderer writes and reads these.
- (nullable id<MTLTexture>)textureForSlot:(NSInteger)slot
                                    plane:(NSInteger)plane NS_SWIFT_NAME(texture(slot:plane:));

/// For after frames were given up on: the slots become a new generation, with new textures when a
/// frame is still being made in the old ones. The session goes on. Returns the generation, or 0
/// when that was not possible.
- (int64_t)renewSlots NS_SWIFT_NAME(renewSlots());

/// Lets go of the session and the slots, unless they are of another generation by now.
- (void)finishGeneration:(int64_t)generation NS_SWIFT_NAME(finish(generation:));

/// Starts making the frame between the frames in the `previous` and `current` slots into
/// `destination`. `previousTime` and `time` are when these two are on screen, in nanoseconds from
/// any start (the `time` of a frame is the `previousTime` of the next one): the renderer can have
/// two on their way at once and calls this from any thread, in either order. `generation` is that
/// of the slots the frames were drawn into. `completion` is called (on any thread) once it is
/// written, with whether it worked. Returns NO, without calling `completion`, when it could not
/// start or the generation is not the current one.
- (BOOL)interpolateFromSlot:(NSInteger)previous
                     toSlot:(NSInteger)current
                   intoSlot:(NSInteger)destination
               previousTime:(int64_t)previousTime
                       time:(int64_t)time
                 generation:(int64_t)generation
                 completion:(void (^)(BOOL made))completion
    NS_SWIFT_NAME(interpolate(from:to:into:previousTime:time:generation:completion:));

@end

NS_ASSUME_NONNULL_END
