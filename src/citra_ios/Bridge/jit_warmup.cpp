// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#include <algorithm>
#include <array>
#include <compare>
#include <deque>
#include <mutex>
#include <optional>
#include <unordered_set>
#include <utility>
#include <vector>
#ifdef __APPLE__
#include <TargetConditionals.h>
#endif

#include "citra_ios/Bridge/jit_warmup.h"
#include "common/file_util.h"
#include "common/hash.h"
#include "common/logging/log.h"
#include "core/core.h"
#include "core/hle/kernel/process.h"
#include "core/memory.h"
#if defined(__aarch64__) && defined(__APPLE__) && TARGET_OS_IPHONE
#include "core/arm/dynarmic/arm_dynarmic.h"
#define AZAHAR_JIT_WARMUP 1
#endif
#ifdef HAVE_FASTINTERP
#include "core/arm/fastinterp/fastinterp.h"
#endif
#if defined(AZAHAR_JIT_WARMUP) || defined(HAVE_FASTINTERP)
#define AZAHAR_CODE_WARMUP 1
#endif

namespace JitWarmup {

namespace {

using Clock = std::chrono::steady_clock;

constexpr u32 FILE_MAGIC = 0x504A574E; // "NWJP"
/// 2: each block with a hash of the first bytes of its code (version 1 had none and is discarded).
constexpr u32 FILE_VERSION = 2;
/// A profile never grows beyond this many blocks (16 bytes each).
constexpr std::size_t MAX_ENTRIES = 400'000;
/// The code cache of the core games run on is 64 MiB, 32 MiB when code memory is short (see
/// ARM_Dynarmic::MakeJit). Compiling ahead of time stops while less than this is left, so it never
/// fills the cache: a full cache is thrown away as a whole, which would cost far more than it
/// saves.
[[maybe_unused]] constexpr std::size_t KEEP_FREE = 12 * 1024 * 1024;
/// The same for the fast interpreter's block arena (24 MiB, see fastinterp_cache.h): once it is
/// full its oldest blocks make room, which may be code the game runs.
constexpr std::size_t KEEP_FREE_INTERP = 8 * 1024 * 1024;
/// A module this big or bigger loaded while the cache is past the limit above gets the cache
/// cleared, once, for its blocks (see IdleWork). Smaller loads (patches) do not.
constexpr std::size_t MIN_MODULE_SIZE = 64 * 1024;
/// Compiling ahead of time stops this long before the frame limiter's deadline, so the next frame
/// starts on time even when a block takes long.
constexpr auto DEADLINE_MARGIN = std::chrono::microseconds{2000};
/// Loads of code smaller than this (patched words, relocations) do not queue the profile again.
constexpr std::size_t MIN_REQUEUE_RANGE = 4096;
/// How many bytes from the start of a block its fingerprint covers.
constexpr std::size_t CODE_HASH_BYTES = 16;

/// A block of game code as the profile keeps it: dynarmic's location descriptor and a hash of the
/// code at its start, so it is only compiled ahead of time while that same code is in memory.
/// Games that load modules (CROs) put different code, or data, at the same addresses at different
/// times; compiling what happened to be there is wasted at best, and bytes that are not code can
/// stop dynarmic on one of its internal checks (Pokemon Y crashed so).
struct Entry {
    u64 descriptor;
    u64 code_hash;
};

/// A memory access of a block that faulted with fastmem (memory the GPU's cache owns, I/O, pages
/// iOS can not map one by one): it takes the page table from the start in the next run.
struct SlowAccess {
    u64 descriptor;
    u64 code_hash; ///< As in Entry: the same code was there
    u32 access;    ///< Which access of the block, dynarmic's number for it
    u32 reserved = 0;

    auto operator<=>(const SlowAccess&) const = default;
};
static_assert(sizeof(SlowAccess) == 24);
constexpr u32 SLOW_FILE_MAGIC = 0x41534A4E; // "NJSA"
/// Raised when more of the game's memory is reached directly than before, which discards what was
/// recorded until then: those accesses would stay slow. 2: the program is laid out for it
/// (Process::MapImage). 3: its heap too (Process::HeapAllocate).
constexpr u32 SLOW_FILE_VERSION = 3;
constexpr std::size_t MAX_SLOW = 400'000;
/// Every run forgets one in this many of them, a different part each time. An access may have
/// faulted only because its memory was the GPU's at that moment; without this it would never use
/// fastmem again. Those that still fault are found out again.
constexpr u32 FORGET_ONE_IN = 16;

/// The faults since the last look (TakeFaults), with the core each happened on.
struct Fault {
    u64 descriptor;
    u32 access;
    u32 core;
};
std::mutex g_faults_mutex;
std::vector<Fault> g_faults;

struct State {
    Core::System* system = nullptr;
    bool active = false;  ///< Between Start and Stop
    bool enabled = false; ///< Recording and compiling ahead of time
    std::string path;

    std::unordered_set<u64> known; ///< Descriptors in the file or recorded since
    std::vector<Entry> fresh;      ///< Recorded since the last save
    std::string slow_path;
    std::vector<SlowAccess> slow;       ///< Of earlier runs, in order
    std::vector<SlowAccess> fresh_slow; ///< Recorded since the last save
    std::size_t slow_count = 0;         ///< In the file and recorded since
    /// The blocks of the profile file in its order (the order earlier runs first ran them), and by
    /// guest address with their place in that order, for queueing a range of them again.
    std::vector<Entry> profile;
    struct ProfileBlock {
        u32 address;
        u32 order;
        Entry entry;
    };
    std::vector<ProfileBlock> by_address;
    std::deque<Entry> queue; ///< Blocks to compile ahead of time
    /// Blocks of code just loaded (a module), compiled before the queue.
    std::deque<Entry> module_queue;
    /// All the blocks queued for modules since the cache was last cleared for one, compiled again
    /// first when it is (some of them already were, and are thrown away with it).
    std::vector<Entry> module_blocks;
    /// A module was loaded since the cache was last cleared for one: when the cache is too full
    /// for its blocks, it is cleared (IdleWork).
    bool module_clear_allowed = false;
    bool cache_low = false;
    bool module_cache_low = false; ///< The module queue stopped at KEEP_FREE
    bool precompiling = false;

    // Since the last log line.
    u64 compiled = 0;
    u64 compiled_ns = 0;
    u64 compiled_elsewhere = 0; ///< Of these, for the cores the warm-up does not compile for
    u64 faults = 0;             ///< Accesses that faulted on the core the game runs on
    u64 faults_elsewhere = 0;
    u64 ahead = 0;
    u64 ahead_ns = 0;
    u64 requeued = 0;
    u64 skipped = 0; ///< Not compiled ahead of time: other code (or none) at that address now
    u64 cleared_for_module = 0;
    Clock::time_point last_log{};
    Clock::time_point last_save{};
};

State g_state;

u32 AddressOf(u64 descriptor) {
    return static_cast<u32>(descriptor);
}

bool IsSingleStep(u64 descriptor) {
    return ((descriptor >> 32) & 4) != 0;
}

/// The fingerprint of the code at a block's start in the current process, if it is mapped.
std::optional<u64> CodeHash(u32 address) {
    if (g_state.system == nullptr) {
        return std::nullopt;
    }
    const auto process = g_state.system->Kernel().GetCurrentProcess();
    if (!process) {
        return std::nullopt;
    }
    Memory::MemorySystem& memory = g_state.system->Memory();
    const u32 last = address + static_cast<u32>(CODE_HASH_BYTES) - 1;
    if (last < address || !memory.IsValidVirtualAddress(*process, address) ||
        !memory.IsValidVirtualAddress(*process, last)) {
        return std::nullopt;
    }
    std::array<u8, CODE_HASH_BYTES> bytes{};
    memory.ReadBlock(*process, address, bytes.data(), bytes.size());
    return Common::ComputeHash64(bytes.data(), bytes.size());
}

void Load() {
    FileUtil::IOFile file(g_state.path, "rb");
    if (!file.IsOpen()) {
        return;
    }
    u32 header[2]{};
    if (file.ReadArray(header, 2) != 2 || header[0] != FILE_MAGIC || header[1] != FILE_VERSION) {
        LOG_WARNING(Frontend, "Code warm-up: {} is not a profile of this version, starting over",
                    g_state.path);
        file.Close();
        FileUtil::Delete(g_state.path);
        return;
    }
    const std::size_t count =
        std::min<std::size_t>((file.GetSize() - sizeof(header)) / sizeof(Entry), MAX_ENTRIES);
    std::vector<Entry> entries(count);
    entries.resize(file.ReadArray(entries.data(), count));
    for (const Entry& entry : entries) {
        if (!IsSingleStep(entry.descriptor) && g_state.known.insert(entry.descriptor).second) {
            g_state.queue.push_back(entry);
            g_state.by_address.push_back({AddressOf(entry.descriptor),
                                          static_cast<u32>(g_state.profile.size()), entry});
            g_state.profile.push_back(entry);
        }
    }
    std::sort(g_state.by_address.begin(), g_state.by_address.end(),
              [](const auto& a, const auto& b) { return a.address < b.address; });
}

/// Reads the accesses that faulted in earlier runs, forgets some of them (FORGET_ONE_IN) and writes
/// the rest back.
void LoadSlowAccesses() {
    u32 header[4]{};
    std::vector<SlowAccess>& slow = g_state.slow;
    {
        FileUtil::IOFile file(g_state.slow_path, "rb");
        if (!file.IsOpen()) {
            return;
        }
        if (file.ReadArray(header, 4) == 4 && header[0] == SLOW_FILE_MAGIC &&
            header[1] == SLOW_FILE_VERSION) {
            const std::size_t count = std::min<std::size_t>(
                (file.GetSize() - sizeof(header)) / sizeof(SlowAccess), MAX_SLOW);
            slow.resize(count);
            slow.resize(file.ReadArray(slow.data(), count));
        }
    }
    std::sort(slow.begin(), slow.end());
    slow.erase(std::unique(slow.begin(), slow.end()), slow.end());
    const u32 run = header[2] + 1;
    std::erase_if(slow, [run](const SlowAccess& item) {
        const u64 mixed =
            (item.descriptor ^ (static_cast<u64>(item.access) << 40)) * 0x9E3779B97F4A7C15ULL;
        return (static_cast<u32>(mixed >> 32) + run) % FORGET_ONE_IN == 0;
    });
    g_state.slow_count = slow.size();
    // Next to the old file first, so there is always a whole one.
    const std::string new_path = g_state.slow_path + ".new";
    {
        FileUtil::IOFile file(new_path, "wb");
        const u32 new_header[4]{SLOW_FILE_MAGIC, SLOW_FILE_VERSION, run, 0};
        if (!file.IsOpen() || file.WriteArray(new_header, 4) != 4 ||
            file.WriteArray(slow.data(), slow.size()) != slow.size()) {
            LOG_WARNING(Frontend, "Code warm-up: could not write {}", new_path);
            return;
        }
    }
    FileUtil::Rename(new_path, g_state.slow_path);
}

void SaveSlowAccesses() {
    if (g_state.fresh_slow.empty()) {
        return;
    }
    const bool exists = FileUtil::Exists(g_state.slow_path);
    if (!exists) {
        FileUtil::CreateFullPath(g_state.slow_path);
    }
    FileUtil::IOFile file(g_state.slow_path, exists ? "ab" : "wb");
    if (!file.IsOpen()) {
        LOG_WARNING(Frontend, "Code warm-up: could not write {}", g_state.slow_path);
        return;
    }
    if (!exists) {
        const u32 header[4]{SLOW_FILE_MAGIC, SLOW_FILE_VERSION, 0, 0};
        file.WriteArray(header, 4);
    }
    file.WriteArray(g_state.fresh_slow.data(), g_state.fresh_slow.size());
    g_state.fresh_slow.clear();
}

/// Writes down the accesses that faulted since the last call.
void TakeFaults() {
    std::vector<Fault> faults;
    {
        std::scoped_lock lock{g_faults_mutex};
        faults.swap(g_faults);
    }
    for (const Fault& fault : faults) {
        // The warm-up compiles for the core the game runs on (core 0) only.
        if (fault.core != 0) {
            g_state.faults_elsewhere++;
            continue;
        }
        g_state.faults++;
        if (!g_state.enabled || IsSingleStep(fault.descriptor) || g_state.slow_count >= MAX_SLOW) {
            continue;
        }
        if (const auto hash = CodeHash(AddressOf(fault.descriptor))) {
            const SlowAccess item{fault.descriptor, *hash, fault.access};
            // Known already when the game ran the block before the warm-up came to it.
            if (!std::binary_search(g_state.slow.begin(), g_state.slow.end(), item)) {
                g_state.fresh_slow.push_back(item);
                g_state.slow_count++;
            }
        }
    }
}

void Save() {
    SaveSlowAccesses();
    if (g_state.fresh.empty()) {
        return;
    }
    const bool exists = FileUtil::Exists(g_state.path);
    if (!exists) {
        FileUtil::CreateFullPath(g_state.path);
    }
    FileUtil::IOFile file(g_state.path, exists ? "ab" : "wb");
    if (!file.IsOpen()) {
        LOG_WARNING(Frontend, "Code warm-up: could not write {}", g_state.path);
        return;
    }
    if (!exists) {
        const u32 header[2]{FILE_MAGIC, FILE_VERSION};
        file.WriteArray(header, 2);
    }
    file.WriteArray(g_state.fresh.data(), g_state.fresh.size());
    g_state.fresh.clear();
}

#ifdef AZAHAR_CODE_WARMUP
/// Prepares a block on the core the game runs on (core 0): compiled by the JIT, or decoded by the
/// fast interpreter. Results as Precompile's: 0 done, 1 the cache is getting full, 2 not now.
int PrecompileOnAppCore(u64 descriptor) {
    if (g_state.system == nullptr || g_state.system->GetNumCores() == 0) {
        return 2;
    }
    Core::ARM_Interface& core = g_state.system->GetCore(0);
#ifdef AZAHAR_JIT_WARMUP
    if (auto* const jit = dynamic_cast<Core::ARM_Dynarmic*>(&core)) {
        return jit->Precompile(descriptor, KEEP_FREE);
    }
#endif
#ifdef HAVE_FASTINTERP
    if (auto* const interp = dynamic_cast<Core::FastInterp::ARM_FastInterp*>(&core)) {
        return interp->Precompile(descriptor, KEEP_FREE_INTERP);
    }
#endif
    return 1; // A core that has nothing to prepare
}

/// Tells the JIT which accesses of a block faulted in earlier runs, before it is compiled.
void MarkSlowAccesses([[maybe_unused]] const Entry& entry) {
#ifdef AZAHAR_JIT_WARMUP
    const SlowAccess first{entry.descriptor, entry.code_hash, 0};
    auto it = std::lower_bound(g_state.slow.begin(), g_state.slow.end(), first);
    if (it == g_state.slow.end() || it->descriptor != entry.descriptor ||
        it->code_hash != entry.code_hash) {
        return;
    }
    auto* const jit = dynamic_cast<Core::ARM_Dynarmic*>(&g_state.system->GetCore(0));
    for (; jit != nullptr && it != g_state.slow.end() && it->descriptor == entry.descriptor &&
           it->code_hash == entry.code_hash;
         ++it) {
        jit->MarkDoNotFastmem(it->descriptor, it->access);
    }
#endif
}

void IdleWork(Clock::time_point deadline) {
    if (!g_state.enabled || (g_state.module_queue.empty() && (g_state.queue.empty() ||
                                                              g_state.cache_low))) {
        return;
    }
    const Clock::time_point stop = deadline - DEADLINE_MARGIN;
    g_state.precompiling = true;
    // The module just loaded first, then the rest of the profile.
    while (Clock::now() < stop) {
        const bool module = !g_state.module_queue.empty();
        if (!module && (g_state.queue.empty() || g_state.cache_low)) {
            break;
        }
        std::deque<Entry>& queue = module ? g_state.module_queue : g_state.queue;
        const Entry entry = queue.front();
        // Only the code it was recorded from: anything else at that address now (another
        // module, data, nothing mapped) is left alone, the game compiles what it really runs.
        if (CodeHash(AddressOf(entry.descriptor)) != entry.code_hash) {
            queue.pop_front();
            g_state.skipped++;
            continue;
        }
        MarkSlowAccesses(entry);
        const int result = PrecompileOnAppCore(entry.descriptor);
        if (result == 2) {
            break; // Executing, try again at the next frame
        }
        if (result == 1) {
            if (module && g_state.module_clear_allowed && g_state.system != nullptr) {
                // The game just loaded a module (a scene change: Pokemon Y's field and battle
                // are modules at the same address), and the cache is full of code of the scenes
                // before. It would fill up as the new scene runs and be thrown away then, in the
                // middle of it (a stutter right after a battle ended); thrown away now, during the
                // load, the new module's blocks are compiled first and then the rest of the
                // profile, while the game shows its transition.
                g_state.module_clear_allowed = false;
                g_state.system->GetCore(0).ClearInstructionCache();
                g_state.cache_low = false;
                g_state.module_cache_low = false;
                g_state.queue.assign(g_state.profile.begin(), g_state.profile.end());
                g_state.module_queue.assign(g_state.module_blocks.begin(),
                                            g_state.module_blocks.end());
                g_state.cleared_for_module++;
                LOG_INFO(Frontend,
                         "Code warm-up: the code cache was cleared for the code just loaded, {} of "
                         "its blocks are compiled first, then the {} of the profile",
                         queue.size(), g_state.queue.size());
                continue;
            }
            if (module) {
                g_state.module_cache_low = true;
                LOG_INFO(Frontend,
                         "Code warm-up: the code cache is nearly full, {} blocks of the code just "
                         "loaded are left to be compiled when the game needs them",
                         queue.size());
            } else {
                g_state.cache_low = true;
                LOG_INFO(Frontend,
                         "Code warm-up: the code cache is getting full, {} blocks of earlier runs "
                         "are left to be compiled when the game needs them",
                         queue.size());
            }
            queue.clear();
            continue;
        }
        queue.pop_front();
    }
    g_state.precompiling = false;
}

void CodeInvalidated(u32 start, std::size_t length) {
    if (!g_state.enabled || length < MIN_REQUEUE_RANGE) {
        return;
    }
    if (length >= MIN_MODULE_SIZE) {
        g_state.module_clear_allowed = true;
    }
    // New code was loaded there (a module): its blocks from earlier runs are compiled again from
    // it. Blocks compiled from that range before were thrown away by the invalidation.
    const u64 end = static_cast<u64>(start) + length;
    auto it = std::lower_bound(g_state.by_address.begin(), g_state.by_address.end(), start,
                               [](const State::ProfileBlock& item, u32 address) {
                                   return item.address < address;
                               });
    // In the order earlier runs first ran them: what the new scene runs first is ready first.
    std::vector<const State::ProfileBlock*> blocks;
    for (; it != g_state.by_address.end() && it->address < end; ++it) {
        blocks.push_back(&*it);
    }
    std::sort(blocks.begin(), blocks.end(),
              [](const auto* a, const auto* b) { return a->order < b->order; });
    for (const auto* block : blocks) {
        g_state.module_queue.push_back(block->entry);
        g_state.module_blocks.push_back(block->entry);
        g_state.requeued++;
    }
}
#endif

} // Anonymous namespace

void Start(Core::System& system, const std::string& path, bool enabled) {
    g_state = State{};
    g_state.system = &system;
    g_state.active = true;
    g_state.path = path;
    // "<game>.slow.bin" next to "<game>.bin"
    g_state.slow_path = path.substr(0, path.rfind('.')) + ".slow.bin";
    {
        std::scoped_lock lock{g_faults_mutex};
        g_faults.clear();
    }
    g_state.last_log = g_state.last_save = Clock::now();
#ifdef AZAHAR_CODE_WARMUP
    g_state.enabled = enabled;
#else
    g_state.enabled = false;
#endif
    if (!g_state.enabled) {
        return;
    }
    Load();
    LoadSlowAccesses();
#ifdef AZAHAR_CODE_WARMUP
    system.RegisterIdleWork(IdleWork);
    system.RegisterCodeInvalidated(CodeInvalidated);
#endif
    LOG_INFO(Frontend,
             "Code warm-up: {} blocks of game code from earlier runs are prepared ahead of time "
             "while the game waits for the next frame, {} memory accesses are known not to be "
             "reachable directly",
             g_state.queue.size(), g_state.slow.size());
}

void Stop() {
    if (!g_state.active) {
        return;
    }
    if (g_state.system != nullptr) {
        g_state.system->RegisterIdleWork({});
        g_state.system->RegisterCodeInvalidated({});
    }
    if (g_state.enabled) {
        TakeFaults();
        Save();
    }
    g_state = State{};
}

void OnFastmemFault(u64 descriptor, u32 access) {
    // The emulation thread is stopped at the access, in game code: what it uses can be read here,
    // and it does not hold the lock.
    if (g_state.system == nullptr) {
        return;
    }
    const u32 core = g_state.system->GetRunningCore().GetID();
    std::scoped_lock lock{g_faults_mutex};
    if (g_faults.size() < MAX_SLOW) {
        g_faults.push_back({descriptor, access, core});
    }
}

void CodeCacheCleared() {
    if (!g_state.active) {
        return;
    }
    // Later module loads start a list of their own (the blocks queued before stay queued).
    g_state.module_blocks.clear();
    // All the room is back: compiling ahead of time can go on (with what is still queued, and the
    // blocks of modules loaded from now on).
    g_state.cache_low = false;
    g_state.module_cache_low = false;
}

bool OnBlockCompiled(u64 descriptor, u64 nanoseconds) {
    if (g_state.precompiling) {
        g_state.ahead++;
        g_state.ahead_ns += nanoseconds;
        return true;
    }
    g_state.compiled++;
    g_state.compiled_ns += nanoseconds;
    if (g_state.system != nullptr && g_state.system->GetRunningCore().GetID() != 0) {
        g_state.compiled_elsewhere++;
    }
    // The blocks of the core the game runs on (core 0), the warm-up compiles for that one.
    if (g_state.enabled && !IsSingleStep(descriptor) && g_state.system != nullptr &&
        g_state.system->GetRunningCore().GetID() == 0 && g_state.known.size() < MAX_ENTRIES &&
        !g_state.known.contains(descriptor)) {
        // The code is in memory right now (it is being compiled to run), its fingerprint
        // tells later runs whether the same code is there. Not added to by_address: a block
        // recorded now is compiled already, and stays so unless its code is loaded again.
        if (const auto hash = CodeHash(AddressOf(descriptor))) {
            g_state.known.insert(descriptor);
            g_state.fresh.push_back(Entry{descriptor, *hash});
        }
    }
    return false;
}

void Tick() {
    if (!g_state.active) {
        return;
    }
    const Clock::time_point now = Clock::now();
    TakeFaults();
    if (g_state.enabled && now - g_state.last_save > std::chrono::seconds{30}) {
        g_state.last_save = now;
        Save();
    }
    if (now - g_state.last_log < std::chrono::seconds{10} ||
        (g_state.compiled == 0 && g_state.ahead == 0 && g_state.skipped == 0)) {
        return;
    }
    g_state.last_log = now;
    const auto average_us = [](u64 ns, u64 count) {
        return count > 0 ? static_cast<double>(ns) / static_cast<double>(count) / 1000.0 : 0.0;
    };
    LOG_INFO(Frontend,
             "Code: {} blocks prepared while playing ({:.0f} us each, {:.1f} ms in all), {} ahead "
             "of time ({:.0f} us each); warm-up: {} waiting, {} queued again after code loads, "
             "{} skipped (other code at their address now), {} blocks known; {} of those prepared "
             "while playing for the other cores; {} memory accesses faulted (their blocks are "
             "prepared again), {} more on the other cores, {} known",
             g_state.compiled, average_us(g_state.compiled_ns, g_state.compiled),
             static_cast<double>(g_state.compiled_ns) / 1e6, g_state.ahead,
             average_us(g_state.ahead_ns, g_state.ahead),
             g_state.queue.size() + g_state.module_queue.size(), g_state.requeued, g_state.skipped,
             g_state.known.size(), g_state.compiled_elsewhere, g_state.faults,
             g_state.faults_elsewhere, g_state.slow_count);
    g_state.compiled = g_state.compiled_ns = g_state.ahead = g_state.ahead_ns = 0;
    g_state.requeued = g_state.skipped = 0;
    g_state.compiled_elsewhere = g_state.faults = g_state.faults_elsewhere = 0;
}

} // namespace JitWarmup
