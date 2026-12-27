// Copyright 2014 Citra Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <optional>
#include <span>
#include <vector>
#include <boost/icl/interval_set.hpp>
#include <boost/serialization/export.hpp>
#include "common/common_types.h"
#include "common/serialization/boost_interval_set.hpp"

namespace Kernel {

struct AddressMapping;
class VMManager;

struct MemoryRegionInfo {
    u32 base; // Not an address, but offset from start of FCRAM
    u32 size;
    u32 used;

    // The domain of the interval_set are offsets from start of FCRAM
    using IntervalSet = boost::icl::interval_set<u32>;
    using Interval = IntervalSet::interval_type;

    IntervalSet free_blocks;

    // When locked, Free calls will be ignored, while Allocate calls will hit an assert. A memory
    // region locks itself after deserialization.
    bool is_locked{};

    /**
     * Reset the allocator state
     * @param base The base offset the beginning of FCRAM.
     * @param size The region size this allocator manages
     */
    void Reset(u32 base, u32 size);

    /**
     * Allocates memory from the heap.
     * @param size The size of memory to allocate.
     * @returns The set of blocks that make up the allocation request. Empty set if there is no
     *     enough space.
     */
    IntervalSet HeapAllocate(u32 size);

    /**
     * Allocates memory from the linear heap with specific address and size.
     * @param offset the address offset to the beginning of FCRAM.
     * @param size size of the memory to allocate.
     * @returns true if the allocation is successful. false if the requested region is not free.
     */
    bool LinearAllocate(u32 offset, u32 size);

    /**
     * Allocates memory from the linear heap with only size specified.
     * @param size size of the memory to allocate.
     * @returns the address offset to the beginning of FCRAM; null if there is no enough space
     */
    std::optional<u32> LinearAllocate(u32 size);

    /**
     * Allocates memory from the linear heap with only size specified.
     * @param size size of the memory to allocate.
     * @returns the address offset to the found block, searching from the end of FCRAM; null if
     * there is no enough space
     */
    std::optional<u32> RLinearAllocate(u32 size);

    /**
     * Frees one segment of memory. The memory must have been allocated as heap or linear heap.
     * @param offset the region address offset to the beginning of FCRAM.
     * @param size the size of the region to free.
     */
    void Free(u32 offset, u32 size);

    /**
     * Unlock the MemoryRegion. Used after loading is completed.
     */
    void Unlock();

private:
    friend class boost::serialization::access;
    template <class Archive>
    void serialize(Archive& ar, const unsigned int);
};

/// A part of a process's address space and where it is in FCRAM (offset from its start).
struct MemoryPlacement {
    VAddr addr;
    u32 offset;
    u32 size;

    bool operator==(const MemoryPlacement&) const = default;
};

/**
 * Places the parts of a program (code, read-only data, data, stack), or a block of its heap, in
 * FCRAM right below `top`, so the host can map as much of them as possible one to one into a mirror
 * of the address space (fastmem). The host maps memory in pieces larger than the 3DS's pages (16
 * KiB on iOS), and only where address and FCRAM offset agree within a piece. Put below each other
 * in order, as the kernel's heap allocations are, that is a matter of luck for each part.
 *
 * The same FCRAM is used as in that order, [top - all sizes, top), only what is where in it
 * differs: whole pieces first, the pages left over (the ends of the parts) where they fill up. So
 * what the process allocates later ends up exactly where it did before.
 *
 * @param parts Address and size of each part, page aligned, in order of their addresses.
 * @param top End of the free FCRAM to use.
 * @param piece_size The size the host maps memory in, a power of two.
 * @returns The placements in order of their addresses, empty when the parts do not allow it.
 */
std::vector<MemoryPlacement> PlaceInWholePieces(std::span<const std::pair<VAddr, u32>> parts,
                                                u32 top, u32 piece_size);

/// How many bytes of the placements (in order of their addresses) the host can map one to one.
u32 BytesInWholePieces(std::span<const MemoryPlacement> placements, u32 piece_size);

} // namespace Kernel

BOOST_CLASS_EXPORT_KEY(Kernel::MemoryRegionInfo)
