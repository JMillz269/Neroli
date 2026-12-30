// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

import AzaharCore
import CoreMedia
import CoreVideo
import Metal
import VideoToolbox
import os

/// Makes the frame between two finished frames with Apple's low-latency frame interpolation
/// (VideoToolbox, iOS 26). The renderer draws each frame into one of the slots; a slot is a Metal
/// texture on top of a pixel buffer, because the interpolation works on pixel buffers.
///
/// interpolate runs on the GPU's completion threads, for up to two frames at once, everything else
/// on the renderer's thread. A frame being made can outlast the slots it was started with (another
/// size, a frame given up on, the game closed), so it holds on to them and to its session: the
/// slots of a later generation are other buffers, and a session ends after its last frame.
final class FrameGenerator: NSObject, AZFrameGenerating, @unchecked Sendable {
    static let shared = FrameGenerator()

    /// Whether this iOS version and device can interpolate frames.
    static var isSupported: Bool {
        if #available(iOS 26.0, *) {
            return VTLowLatencyFrameInterpolationConfiguration.isSupported
        }
        return false
    }

    /// A frame as the interpolation takes it: 4:2:0 YCbCr in two planes.
    private struct Slot {
        let buffer: CVPixelBuffer
        let luma: MTLTexture
        let chroma: MTLTexture
    }

    private static let pixelFormat = kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange

    /// The slots of a generation. Every frame being made holds on to its set, so a set only
    /// referenced here is one nothing is written into any more.
    private final class SlotSet: @unchecked Sendable {
        let slots: [Slot]

        init(_ slots: [Slot]) { self.slots = slots }
    }

    /// A started session. Every frame being made holds on to it as well.
    private final class Session: @unchecked Sendable {
        /// The VTFrameProcessor, kept as AnyObject so this file also builds for older iOS versions.
        let processor: AnyObject
        /// What new slots are made with.
        let device: MTLDevice
        let width: Int
        let height: Int
        /// As many slots as the renderer uses.
        let slotCount: Int
        let attributes: [String: Any]
        private var ended = false

        init(processor: AnyObject, device: MTLDevice, width: Int, height: Int, slotCount: Int,
             attributes: [String: Any]) {
            self.processor = processor
            self.device = device
            self.width = width
            self.height = height
            self.slotCount = slotCount
            self.attributes = attributes
        }

        /// Only for a session nothing else holds on to.
        func end() {
            ended = true
            if #available(iOS 26.0, *) { (processor as? VTFrameProcessor)?.endSession() }
        }

        deinit {
            guard !ended, #available(iOS 26.0, *),
                  let processor = processor as? VTFrameProcessor else { return }
            // The last to let go can be the processor's own callback, and ending the session
            // finishes what is pending: not from there.
            DispatchQueue.global(qos: .utility).async { processor.endSession() }
        }
    }

    /// Guards the three below. Never held while the processor is called.
    private let lock = NSLock()
    private var session: Session?
    private var slotSet: SlotSet?
    /// The number of the current slots, 0 before the first ones. Never used twice.
    private var generation: Int64 = 0
    /// Held while a frame is handed to the processor (two callbacks can come at once).
    private let starting = NSLock()
    /// Frames that failed, only for the log. With a lock of its own: the processor calls back on
    /// any thread, two frames at once, and possibly while a frame is being handed to it.
    private static let failures = OSAllocatedUnfairLock(initialState: 0)

    func prepare(device: MTLDevice, width: Int, height: Int, slots: Int) -> Int64 {
        // Ended before the next one starts, unless a frame is still being made: then it ends
        // after that one.
        var old = release()
        if isKnownUniquelyReferenced(&old) { old?.end() }
        old = nil
        guard #available(iOS 26.0, *),
              let session = startSession(device: device, width: width, height: height,
                                         slotCount: slots)
        else { return 0 }
        guard let slotSet = makeSlots(for: session) else { return 0 }
        lock.lock()
        defer { lock.unlock() }
        self.session = session
        self.slotSet = slotSet
        generation += 1
        return generation
    }

    func renewSlots() -> Int64 {
        lock.lock()
        // From here on no frame starts in the slots of the generation before.
        generation += 1
        let renewed = generation
        let session = session
        let idle = isKnownUniquelyReferenced(&slotSet)
        lock.unlock()
        guard let session else { return 0 }
        if idle { return renewed }

        Self.log("a frame is still being made, the next ones get new buffers")
        let slotSet = makeSlots(for: session)
        lock.lock()
        self.slotSet = slotSet
        lock.unlock()
        return slotSet == nil ? 0 : renewed
    }

    func finish(generation: Int64) {
        lock.lock()
        let current = generation == self.generation
        lock.unlock()
        // The session ends in the background, closing a game does not wait for it.
        if current { _ = release() }
    }

    /// Lets go of the session and the slots. Frames still being made keep theirs.
    private func release() -> Session? {
        lock.lock()
        defer { lock.unlock() }
        let old = session
        session = nil
        slotSet = nil
        return old
    }

    @available(iOS 26.0, *)
    private func startSession(device: MTLDevice, width: Int, height: Int,
                              slotCount: Int) -> Session? {
        guard VTLowLatencyFrameInterpolationConfiguration.isSupported,
              let configuration = VTLowLatencyFrameInterpolationConfiguration(
                frameWidth: width, frameHeight: height, numberOfInterpolatedFrames: 1)
        else {
            Self.log("frame interpolation does not take \(width)x\(height) frames")
            return nil
        }
        let formats = configuration.supportedPixelFormats
        Self.log("frame interpolation pixel formats: "
                 + formats.map { String(format: "0x%08X", $0) }.joined(separator: ", "))
        // The renderer converts its frames into this format.
        guard formats.contains(Self.pixelFormat) else {
            Self.log("frame interpolation does not take 4:2:0 YCbCr frames")
            return nil
        }

        // The buffers have to be what the processor asks for (its attributes), for the frames it
        // reads and for the one it writes, since every slot takes both roles.
        var attributes: [String: Any] = [:]
        for (key, value) in configuration.sourcePixelBufferAttributes { attributes[key] = value }
        for (key, value) in configuration.destinationPixelBufferAttributes {
            attributes[key] = value
        }
        Self.log("frame interpolation buffer attributes: "
                 + attributes.keys.sorted().joined(separator: ", "))

        let processor = VTFrameProcessor()
        do {
            // Loads the model, which can take a moment.
            try processor.startSession(configuration: configuration)
        } catch {
            Self.log("starting frame interpolation failed: \(error)")
            return nil
        }
        Self.log("frame interpolation started for \(width)x\(height) frames")
        return Session(processor: processor, device: device, width: width, height: height,
                       slotCount: slotCount, attributes: attributes)
    }

    private func makeSlots(for session: Session) -> SlotSet? {
        var created: [Slot] = []
        for _ in 0..<session.slotCount {
            guard let slot = makeSlot(device: session.device, width: session.width,
                                      height: session.height, required: session.attributes)
            else {
                Self.log("frame interpolation could not make its "
                         + "\(session.width)x\(session.height) buffers")
                return nil
            }
            created.append(slot)
        }
        return SlotSet(created)
    }

    private func makeSlot(device: MTLDevice, width: Int, height: Int,
                          required: [String: Any]) -> Slot? {
        var attributes = required
        attributes[kCVPixelBufferPixelFormatTypeKey as String] = Self.pixelFormat
        attributes[kCVPixelBufferWidthKey as String] = width
        attributes[kCVPixelBufferHeightKey as String] = height
        if attributes[kCVPixelBufferIOSurfacePropertiesKey as String] == nil {
            attributes[kCVPixelBufferIOSurfacePropertiesKey as String] = [String: Any]()
        }
        attributes[kCVPixelBufferMetalCompatibilityKey as String] = true
        var buffer: CVPixelBuffer?
        guard CVPixelBufferCreate(kCFAllocatorDefault, width, height, Self.pixelFormat,
                                  attributes as CFDictionary, &buffer) == kCVReturnSuccess,
              let buffer,
              let surface = CVPixelBufferGetIOSurface(buffer)?.takeUnretainedValue()
        else { return nil }

        // The renderer writes BT.709 video range; video processors read the color description
        // from these attachments.
        CVBufferSetAttachment(buffer, kCVImageBufferColorPrimariesKey,
                              kCVImageBufferColorPrimaries_ITU_R_709_2, .shouldPropagate)
        CVBufferSetAttachment(buffer, kCVImageBufferTransferFunctionKey,
                              kCVImageBufferTransferFunction_ITU_R_709_2, .shouldPropagate)
        CVBufferSetAttachment(buffer, kCVImageBufferYCbCrMatrixKey,
                              kCVImageBufferYCbCrMatrix_ITU_R_709_2, .shouldPropagate)

        func plane(_ index: Int, format: MTLPixelFormat) -> MTLTexture? {
            let descriptor = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: format, width: CVPixelBufferGetWidthOfPlane(buffer, index),
                height: CVPixelBufferGetHeightOfPlane(buffer, index), mipmapped: false)
            descriptor.usage = [.shaderRead, .shaderWrite]
            descriptor.storageMode = .shared
            return device.makeTexture(descriptor: descriptor, iosurface: surface,
                                      plane: index)
        }
        guard let luma = plane(0, format: .r8Unorm), let chroma = plane(1, format: .rg8Unorm)
        else { return nil }
        return Slot(buffer: buffer, luma: luma, chroma: chroma)
    }

    /// Into the emulator log, which is the one users send.
    private static func log(_ message: String) {
        AZEmulator.log("Frame generation: " + message)
    }

    func texture(slot: Int, plane: Int) -> MTLTexture? {
        lock.lock()
        defer { lock.unlock() }
        guard let slots = slotSet?.slots, slots.indices.contains(slot) else { return nil }
        return plane == 0 ? slots[slot].luma : slots[slot].chroma
    }

    func interpolate(from previous: Int, to current: Int, into destination: Int,
                     previousTime: Int64, time: Int64, generation: Int64,
                     completion: @escaping (Bool) -> Void) -> Bool {
        guard #available(iOS 26.0, *) else { return false }
        // What the frame holds on to until it is done, whatever happens to the slots meanwhile.
        lock.lock()
        let isCurrent = generation == self.generation
        let session = session
        let slotSet = slotSet
        lock.unlock()
        guard isCurrent, let session, let slotSet else { return false }
        return start(from: previous, to: current, into: destination, previousTime: previousTime,
                     time: time, session: session, slotSet: slotSet, completion: completion)
    }

    @available(iOS 26.0, *)
    private func start(from previous: Int, to current: Int, into destination: Int,
                       previousTime: Int64, time: Int64, session: Session, slotSet: SlotSet,
                       completion: @escaping (Bool) -> Void) -> Bool {
        let slots = slotSet.slots
        guard let processor = session.processor as? VTFrameProcessor,
              slots.indices.contains(previous), slots.indices.contains(current),
              slots.indices.contains(destination)
        else { return false }

        // The renderer's times: as far apart as the game's frames are (a 30 and a 60 FPS game
        // differ), and the same for a frame in both pairs it is part of. The made frame sits
        // halfway between its neighbours.
        func at(_ nanoseconds: Int64) -> CMTime {
            CMTime(value: nanoseconds, timescale: 1_000_000_000)
        }
        guard let previousFrame = VTFrameProcessorFrame(
                buffer: slots[previous].buffer, presentationTimeStamp: at(previousTime)),
              let sourceFrame = VTFrameProcessorFrame(
                buffer: slots[current].buffer, presentationTimeStamp: at(time)),
              let destinationFrame = VTFrameProcessorFrame(
                buffer: slots[destination].buffer,
                presentationTimeStamp: at(previousTime + (time - previousTime) / 2)),
              let parameters = VTLowLatencyFrameInterpolationParameters(
                sourceFrame: sourceFrame, previousFrame: previousFrame,
                interpolationPhase: [0.5], destinationFrames: [destinationFrame])
        else { return false }

        // The interpolation does not run on the renderer's GPU queue: wait for it to be done
        // before the made frame is shown.
        starting.lock()
        defer { starting.unlock() }
        processor.process(parameters: parameters) { _, error in
            withExtendedLifetime((session, slotSet)) {
                if let error {
                    // Log the first ones, then now and then: it fails for every frame when it
                    // fails.
                    let count = Self.failures.withLock { count -> Int in
                        count += 1
                        return count
                    }
                    if count <= 3 || count % 600 == 0 {
                        Self.log("making a frame failed (\(count) so far): \(error)")
                    }
                }
                completion(error == nil)
            }
        }
        return true
    }
}
