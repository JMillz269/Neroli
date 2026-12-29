// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

import Compression
import Foundation

/// A small reader and writer of ZIP files, for the save data of games: a folder is written as a
/// ZIP without compression (saves are small), and ZIPs from other tools (stored or deflated) can
/// be read. No ZIP64, encryption or multi-disk archives. Files go through in pieces, none is held
/// in memory as a whole.
enum ZipArchive {
    enum ZipError: LocalizedError {
        case notAZip
        case unsupported(String)
        case corrupt(String)
        case tooBig
        case tooMuch
        case unreadable(String, String)

        var errorDescription: String? {
            switch self {
            case .notAZip: return "That file is not a ZIP archive."
            case .unsupported(let what): return "The ZIP uses something that is not supported (\(what))."
            case .corrupt(let name): return "The ZIP is damaged (\(name))."
            case .tooBig: return "The folder is too big for a ZIP."
            case .tooMuch: return "The ZIP holds far more than the save data of a game."
            case .unreadable(let name, let reason):
                return "No ZIP was made: \(name) could not be read. \(reason)"
            }
        }
    }

    /// The most a ZIP may hold, extracted (saves are a few megabytes at most). There is no limit
    /// on how well a file is compressed: a save that is mostly empty shrinks to a thousandth.
    static let maximumExtractedSize = 1 << 30
    /// The largest size and offset a ZIP can hold (0xFFFFFFFF stands for ZIP64).
    static let maximumArchiveSize = 0xFFFF_FFFE
    private static let pieceSize = 1 << 18
    /// More than 65535 entries with long names take, the directory is read as a whole.
    private static let maximumDirectorySize = 1 << 26

    // MARK: CRC-32

    private static let crcTable: [UInt32] = (0..<256).map { index -> UInt32 in
        var value = UInt32(index)
        for _ in 0..<8 {
            value = value & 1 != 0 ? 0xEDB8_8320 ^ (value >> 1) : value >> 1
        }
        return value
    }

    private struct CRC32 {
        private var state: UInt32 = 0xFFFF_FFFF
        var value: UInt32 { ~state }

        mutating func update(_ bytes: UnsafeRawBufferPointer) {
            state = crcTable.withUnsafeBufferPointer { table in
                bytes.reduce(state) { table[Int(($0 ^ UInt32($1)) & 0xFF)] ^ ($0 >> 8) }
            }
        }
    }

    // MARK: Writing

    /// Writes the contents of a folder (not the folder itself) as a ZIP. The ZIP only appears at
    /// its place once all of it is written, and not at all when one of the files cannot be read.
    static func write(contentsOf directory: URL, to destination: URL,
                      limit: Int = maximumArchiveSize) throws {
        let fileManager = FileManager.default
        let files: [(path: String, isFolder: Bool)]
        do {
            files = try contents(of: directory).map { ($0.value == nil ? $0.key + "/" : $0.key,
                                                       $0.value == nil) }
                .sorted { $0.0 < $1.0 }
        } catch {
            throw ZipError.unreadable(directory.lastPathComponent, error.localizedDescription)
        }
        guard files.count < 0xFFFF else { throw ZipError.tooBig }

        let partial = fileManager.temporaryDirectory
            .appendingPathComponent("zip-\(UUID().uuidString)")
        defer { try? fileManager.removeItem(at: partial) }
        try Data().write(to: partial)
        let output = try FileHandle(forWritingTo: partial)
        defer { try? output.close() }

        let (date, time) = dosDateTime(Date())
        var position = 0
        var central = Data()
        for entry in files {
            let name = Data(entry.path.utf8)
            let offset = position
            // The checksum and the size are filled in once the file has gone through.
            try output.write(contentsOf: localHeader(name: name, date: date, time: time))
            position += 30 + name.count
            guard position <= limit else { throw ZipError.tooBig }
            var crc = CRC32()
            var size = 0
            if !entry.isFolder {
                let url = directory.appendingPathComponent(entry.path)
                try readPieces(of: url, name: entry.path) { piece in
                    guard piece.count <= limit - position else { throw ZipError.tooBig }
                    piece.withUnsafeBytes { crc.update($0) }
                    try output.write(contentsOf: piece)
                    size += piece.count
                    position += piece.count
                }
                var sizes = Data()
                sizes.appendLE(crc.value)
                sizes.appendLE(UInt32(size))
                sizes.appendLE(UInt32(size))
                try output.seek(toOffset: UInt64(offset + 14))
                try output.write(contentsOf: sizes)
                try output.seek(toOffset: UInt64(position))
            }
            central.appendLE(UInt32(0x0201_4B50))
            central.appendLE(UInt16(20))
            central.appendLE(UInt16(20))
            central.appendLE(UInt16(0x0800))
            central.appendLE(UInt16(0))
            central.appendLE(time)
            central.appendLE(date)
            central.appendLE(crc.value)
            central.appendLE(UInt32(size))
            central.appendLE(UInt32(size))
            central.appendLE(UInt16(name.count))
            central.appendLE(UInt16(0))
            central.appendLE(UInt16(0))
            central.appendLE(UInt16(0))
            central.appendLE(UInt16(0))
            central.appendLE(entry.isFolder ? UInt32(0x10) : UInt32(0)) // MS-DOS directory bit
            central.appendLE(UInt32(offset))
            central.append(name)
        }
        guard central.count <= limit - position else { throw ZipError.tooBig }
        var end = Data()
        end.appendLE(UInt32(0x0605_4B50))
        end.appendLE(UInt16(0))
        end.appendLE(UInt16(0))
        end.appendLE(UInt16(files.count))
        end.appendLE(UInt16(files.count))
        end.appendLE(UInt32(central.count))
        end.appendLE(UInt32(position))
        end.appendLE(UInt16(0))
        try output.write(contentsOf: central + end)
        try output.synchronize()
        try output.close()
        if fileManager.fileExists(atPath: destination.path) {
            try fileManager.removeItem(at: destination)
        }
        try fileManager.moveItem(at: partial, to: destination)
    }

    /// Everything in a folder by its path in it, with the size of the files (nil: a folder).
    /// Fails when a part of it cannot be looked at, instead of leaving that out.
    static func contents(of directory: URL) throws -> [String: Int?] {
        let fileManager = FileManager.default
        var contents: [String: Int?] = [:]
        func add(_ folder: String) throws {
            for name in try fileManager.contentsOfDirectory(
                atPath: directory.appendingPathComponent(folder).path) {
                let path = folder + name
                let attributes = try fileManager.attributesOfItem(
                    atPath: directory.appendingPathComponent(path).path)
                if attributes[.type] as? FileAttributeType == .typeDirectory {
                    contents.updateValue(nil, forKey: path)
                    try add(path + "/")
                } else {
                    contents[path] = (attributes[.size] as? NSNumber)?.intValue ?? 0
                }
            }
        }
        try add("")
        return contents
    }

    private static func localHeader(name: Data, date: UInt16, time: UInt16) -> Data {
        var header = Data()
        header.appendLE(UInt32(0x0403_4B50))
        header.appendLE(UInt16(20))
        header.appendLE(UInt16(0x0800)) // UTF-8 names
        header.appendLE(UInt16(0))      // stored
        header.appendLE(time)
        header.appendLE(date)
        header.appendLE(UInt32(0))      // CRC-32, compressed and full size: see write
        header.appendLE(UInt32(0))
        header.appendLE(UInt32(0))
        header.appendLE(UInt16(name.count))
        header.appendLE(UInt16(0))
        header.append(name)
        return header
    }

    /// Reads a file from start to end. What goes wrong with reading it names the file; what
    /// `body` throws is passed on.
    private static func readPieces(of url: URL, name: String,
                                   _ body: (Data) throws -> Void) throws {
        func reading<T>(_ work: () throws -> T) throws -> T {
            do { return try work() } catch {
                throw ZipError.unreadable(name, error.localizedDescription)
            }
        }
        let input = try reading { try FileHandle(forReadingFrom: url) }
        defer { try? input.close() }
        var atEnd = false
        while !atEnd {
            try autoreleasepool {
                let piece = try reading { try input.read(upToCount: pieceSize) } ?? Data()
                atEnd = piece.isEmpty
                if !atEnd { try body(piece) }
            }
        }
    }

    private static func dosDateTime(_ date: Date) -> (UInt16, UInt16) {
        let parts = Calendar(identifier: .gregorian).dateComponents(
            [.year, .month, .day, .hour, .minute, .second], from: date)
        let year: Int = min(max((parts.year ?? 1980) - 1980, 0), 127)
        let month: Int = parts.month ?? 1
        let day: Int = parts.day ?? 1
        let hour: Int = parts.hour ?? 0
        let minute: Int = parts.minute ?? 0
        let second: Int = (parts.second ?? 0) / 2
        let dosDate = UInt16((year << 9) | (month << 5) | day)
        let dosTime = UInt16((hour << 11) | (minute << 5) | second)
        return (dosDate, dosTime)
    }

    // MARK: Reading

    /// A file or folder in a ZIP, from its directory.
    private struct Entry {
        let name: String
        let target: URL
        let method: UInt16
        let crc: UInt32
        let compressedSize: Int
        let size: Int
        let localOffset: Int
    }

    /// The archive being read, a part at a time.
    private struct Archive {
        let file: FileHandle
        let size: Int

        func read(at offset: Int, count: Int, name: String) throws -> Data {
            guard offset >= 0, count >= 0, count <= size - offset else {
                throw ZipError.corrupt(name)
            }
            try file.seek(toOffset: UInt64(offset))
            var data = Data()
            while data.count < count {
                guard let piece = try file.read(upToCount: count - data.count),
                      !piece.isEmpty else { throw ZipError.corrupt(name) }
                data.append(piece)
            }
            return data
        }
    }

    /// Extracts a ZIP into a folder (which is created). Names that would leave the folder are
    /// refused, and the junk of macOS (`__MACOSX`, `.DS_Store`) is skipped. Nothing is extracted
    /// from a ZIP that says it holds more than `limit`, and no file gets larger than the ZIP says.
    static func extract(_ zip: URL, to destination: URL,
                        limit: Int = maximumExtractedSize) throws {
        let file = try FileHandle(forReadingFrom: zip)
        defer { try? file.close() }
        let archive = Archive(file: file, size: Int(try file.seekToEnd()))
        let entries = try self.entries(of: archive, in: destination)
        var total = 0
        for entry in entries {
            total += entry.size
            guard total <= limit else { throw ZipError.tooMuch }
        }

        let fileManager = FileManager.default
        try fileManager.createDirectory(at: destination, withIntermediateDirectories: true)
        for entry in entries {
            if entry.name.hasSuffix("/") {
                try fileManager.createDirectory(at: entry.target, withIntermediateDirectories: true)
                continue
            }
            try fileManager.createDirectory(at: entry.target.deletingLastPathComponent(),
                                            withIntermediateDirectories: true)
            try extract(entry, from: archive)
        }
    }

    private static func entries(of archive: Archive, in destination: URL) throws -> [Entry] {
        guard archive.size >= 22 else { throw ZipError.notAZip }
        // The end of central directory record is in the last 64 KiB.
        let tailStart = max(0, archive.size - 22 - 0xFFFF)
        let tail = try archive.read(at: tailStart, count: archive.size - tailStart, name: "end")
        var end = tail.count - 22
        while end >= 0, tail.u32(at: end) != 0x0605_4B50 { end -= 1 }
        guard end >= 0 else { throw ZipError.notAZip }
        let count = Int(tail.u16(at: end + 10))
        let directory = Int(tail.u32(at: end + 16))
        if count == 0xFFFF || directory == 0xFFFF_FFFF { throw ZipError.unsupported("ZIP64") }
        // The directory lies before its end record.
        let directorySize = tailStart + end - directory
        guard directorySize <= maximumDirectorySize else { throw ZipError.corrupt("directory") }
        let data = try archive.read(at: directory, count: directorySize, name: "directory")
        var position = 0

        let root = destination.standardizedFileURL.path
        var entries: [Entry] = []
        for _ in 0..<count {
            guard position + 46 <= data.count, data.u32(at: position) == 0x0201_4B50 else {
                throw ZipError.corrupt("directory")
            }
            let flags = data.u16(at: position + 8)
            let method = data.u16(at: position + 10)
            let crc = data.u32(at: position + 16)
            let compressedSize = Int(data.u32(at: position + 20))
            let size = Int(data.u32(at: position + 24))
            let nameLength = Int(data.u16(at: position + 28))
            let extraLength = Int(data.u16(at: position + 30))
            let commentLength = Int(data.u16(at: position + 32))
            let localOffset = Int(data.u32(at: position + 42))
            guard position + 46 + nameLength <= data.count else { throw ZipError.corrupt("directory") }
            let name = String(decoding: data[(position + 46)..<(position + 46 + nameLength)], as: UTF8.self)
            position += 46 + nameLength + extraLength + commentLength
            if flags & 1 != 0 { throw ZipError.unsupported("encryption") }
            if compressedSize == 0xFFFF_FFFF || size == 0xFFFF_FFFF { throw ZipError.unsupported("ZIP64") }

            let components = name.split(separator: "/", omittingEmptySubsequences: true)
            if components.contains("..") || name.hasPrefix("/") || name.contains("\\") {
                throw ZipError.corrupt(name)
            }
            if components.first == "__MACOSX" || components.last == ".DS_Store" { continue }
            let target = destination.appendingPathComponent(components.joined(separator: "/"))
            guard target.standardizedFileURL.path.hasPrefix(root) else { throw ZipError.corrupt(name) }
            entries.append(Entry(name: name, target: target, method: method, crc: crc,
                                 compressedSize: compressedSize, size: size,
                                 localOffset: localOffset))
        }
        return entries
    }

    private static func extract(_ entry: Entry, from archive: Archive) throws {
        let header = try archive.read(at: entry.localOffset, count: 30, name: entry.name)
        guard header.u32(at: 0) == 0x0403_4B50 else { throw ZipError.corrupt(entry.name) }
        var position = entry.localOffset + 30 + Int(header.u16(at: 26)) + Int(header.u16(at: 28))
        var left = entry.compressedSize
        /// The next piece of the entry's data, and whether it is the last one.
        let next = { () -> (Data, Bool) in
            let piece = try archive.read(at: position, count: min(left, pieceSize),
                                         name: entry.name)
            position += piece.count
            left -= piece.count
            return (piece, left == 0)
        }

        try Data().write(to: entry.target)
        let output = try FileHandle(forWritingTo: entry.target)
        defer { try? output.close() }
        var crc = CRC32()
        var written = 0
        let write = { (piece: Data) in
            guard piece.count <= entry.size - written else { throw ZipError.corrupt(entry.name) }
            piece.withUnsafeBytes { crc.update($0) }
            try output.write(contentsOf: piece)
            written += piece.count
        }
        switch entry.method {
        case 0:
            while left > 0 { try autoreleasepool { try write(next().0) } }
        case 8:
            if entry.size != 0 { try inflate(name: entry.name, next, write) }
        default:
            throw ZipError.unsupported("compression method \(entry.method)")
        }
        guard written == entry.size, crc.value == entry.crc else {
            throw ZipError.corrupt(entry.name)
        }
        try output.close()
    }

    /// Decompresses what `next` returns (piece by piece, with whether it is the last) into `write`.
    private static func inflate(name: String, _ next: () throws -> (Data, Bool),
                                _ write: (Data) throws -> Void) throws {
        let stream = UnsafeMutablePointer<compression_stream>.allocate(capacity: 1)
        defer { stream.deallocate() }
        guard compression_stream_init(stream, COMPRESSION_STREAM_DECODE, COMPRESSION_ZLIB)
                == COMPRESSION_STATUS_OK else { throw ZipError.corrupt(name) }
        defer { compression_stream_destroy(stream) }
        let output = UnsafeMutablePointer<UInt8>.allocate(capacity: pieceSize)
        defer { output.deallocate() }

        var status = COMPRESSION_STATUS_OK
        while status == COMPRESSION_STATUS_OK {
            try autoreleasepool {
                let (input, isLast) = try next()
                // The end is only reported once the stream knows that nothing follows.
                let flags = isLast ? Int32(COMPRESSION_STREAM_FINALIZE.rawValue) : 0
                try input.withUnsafeBytes { (bytes: UnsafeRawBufferPointer) in
                    guard let first = bytes.bindMemory(to: UInt8.self).baseAddress,
                          !bytes.isEmpty else { throw ZipError.corrupt(name) }
                    stream.pointee.src_ptr = first
                    stream.pointee.src_size = bytes.count
                    repeat {
                        stream.pointee.dst_ptr = output
                        stream.pointee.dst_size = pieceSize
                        let before = stream.pointee.src_size
                        status = compression_stream_process(stream, flags)
                        let count = pieceSize - stream.pointee.dst_size
                        if count > 0 { try write(Data(bytes: output, count: count)) }
                        // Nothing read, nothing written and not at the end: it ends too early.
                        guard status == COMPRESSION_STATUS_END
                                || status == COMPRESSION_STATUS_OK
                                && (count > 0 || stream.pointee.src_size < before) else {
                            throw ZipError.corrupt(name)
                        }
                    } while status == COMPRESSION_STATUS_OK
                        && (isLast || stream.pointee.src_size > 0 || stream.pointee.dst_size == 0)
                }
            }
        }
    }
}

private extension Data {
    mutating func appendLE<T: FixedWidthInteger>(_ value: T) {
        var little = value.littleEndian
        Swift.withUnsafeBytes(of: &little) { append(contentsOf: $0) }
    }

    func u16(at offset: Int) -> UInt16 {
        UInt16(self[startIndex + offset]) | UInt16(self[startIndex + offset + 1]) << 8
    }

    func u32(at offset: Int) -> UInt32 {
        UInt32(u16(at: offset)) | UInt32(u16(at: offset + 2)) << 16
    }
}
