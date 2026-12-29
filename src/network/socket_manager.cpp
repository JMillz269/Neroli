// Copyright 2024 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#define SHUT_RDWR SD_BOTH
#else
#include <sys/socket.h>
#endif

#include "socket_manager.h"

namespace Network {
std::atomic<u32> SocketManager::count = 0;

void SocketManager::EnableSockets() {
    if (count++ == 0) {
#ifdef _WIN32
        WSADATA data;
        WSAStartup(MAKEWORD(2, 2), &data);
#endif
    }
}

void SocketManager::DisableSockets() {
    if (--count == 0) {
#ifdef _WIN32
        WSACleanup();
#endif
    }
}

void SocketManager::EndConnection(Socket socket) {
    if (::shutdown(socket, SHUT_RDWR) == 0) {
        return;
    }
    // Not connected, and not connecting yet either. A socket that listens cannot connect anymore.
    if (::listen(socket, 0) != 0) {
        ::shutdown(socket, SHUT_RDWR); // It started to connect in between
    }
}
} // namespace Network