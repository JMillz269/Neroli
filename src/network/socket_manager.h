// Copyright 2024 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once
#include "atomic"
#include "common/common_types.h"

namespace Network {
class SocketManager {
public:
#ifdef _WIN32
    using Socket = unsigned long long;
#else
    using Socket = int;
#endif

    static void EnableSockets();
    static void DisableSockets();

    /// Ends what a TCP socket is used for on another thread at the moment: reading, writing or
    /// connecting, also a connect that is only about to start. The socket still has to be closed.
    static void EndConnection(Socket socket);

private:
    SocketManager();
    static std::atomic<u32> count;
};
} // namespace Network