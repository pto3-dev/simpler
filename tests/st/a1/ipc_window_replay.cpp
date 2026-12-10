// Copyright (c) PyPTO Contributors.
// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
// One process per device. The socket only carries bootstrap and teardown messages.
#include "peer_window.h"
#include "platform_comm/comm_context.h"
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <sys/socket.h>

namespace {
constexpr size_t kWords = 128;
constexpr uint32_t kNotifyTimeoutMs = 10000;
using Payload = std::array<uint32_t, kWords>;
void Check(aclError rc, const char* operation) {
    if (rc != ACL_SUCCESS) throw std::runtime_error(std::string(operation) + " rc=" + std::to_string(rc));
}
#define ACL_CALL(call) Check((call), #call)

template<class T> T Exchange(int fd, const T& local) {
    T remote{};
    if (send(fd, &local, sizeof(T), MSG_NOSIGNAL) != static_cast<ssize_t>(sizeof(T)) ||
        recv(fd, &remote, sizeof(T), MSG_TRUNC) != static_cast<ssize_t>(sizeof(T)))
        throw std::runtime_error("peer disconnected during bootstrap or teardown");
    return remote;
}

void CheckLocalExport(int device) {
    ACL_CALL(aclInit(nullptr));
    ACL_CALL(aclrtSetDevice(device));
    A1PeerWindow *window{};
    A1PeerKeys keys{};
    int32_t pid{};
    void *base{};
    ACL_CALL(a1_peer_window_create(0, 2 * sizeof(Payload), &window, &keys, &pid, &base));
    if (!base || pid <= 0 || !keys.memory[0] || !keys.ready[0] || !keys.consumed[0])
        throw std::runtime_error("incomplete TP2 export");
    if (a1_peer_window_authorize(window, -1) == ACL_SUCCESS)
        throw std::runtime_error("invalid PID accepted");
    ACL_CALL(a1_peer_window_destroy(window));
    window = nullptr;
    ACL_CALL(a1_peer_window_create_memory(1, sizeof(Payload), &window, &keys, &pid, &base));
    if (!base || !keys.memory[0] || keys.ready[0] || keys.consumed[0])
        throw std::runtime_error("device-signaled window has incorrect IPC keys");
    Payload initial;
    initial.fill(0xffffffffU);
    ACL_CALL(aclrtMemcpy(initial.data(), sizeof(initial), base, sizeof(initial), ACL_MEMCPY_DEVICE_TO_HOST));
    for (auto word : initial) {
        if (word != 0) throw std::runtime_error("device-signaled window must start at epoch zero");
    }
    ACL_CALL(a1_peer_window_destroy(window));
    ACL_CALL(aclrtResetDevice(device));
    ACL_CALL(aclFinalize());
    std::puts("P2P memory and both notify keys exported and closed");
}

void Run(int self, int peer, int rank, int fd) {
    ACL_CALL(aclInit(nullptr));
    ACL_CALL(aclrtSetDevice(self));
    if (self != peer) {
        int32_t accessible = 0;
        ACL_CALL(aclrtDeviceCanAccessPeer(&accessible, self, peer));
        const auto other_accessible = Exchange(fd, accessible);
        if (!accessible || !other_accessible) throw std::runtime_error("no bidirectional P2P on selected pair");
    }
    // Qualify memory-only authorization using the actual other process's bare PID.
    A1PeerWindow *memory_only{};
    A1PeerKeys memory_keys{};
    int32_t owner{};
    void *local{};
    ACL_CALL(a1_peer_window_create_memory(rank, sizeof(Payload), &memory_only, &memory_keys, &owner, &local));
    const auto importer = Exchange(fd, owner);
    if (importer == owner) throw std::runtime_error("expected two separate processes");
    ACL_CALL(a1_peer_window_authorize(memory_only, importer));
    ACL_CALL(a1_peer_window_authorize(memory_only, importer));
    const auto key = Exchange(fd, memory_keys);
    void *peer_payload{}, *context{};
    ACL_CALL(a1_peer_window_connect(memory_only, &key, &peer_payload, &context));
    Payload outbound{}, received{};
    for (size_t i = 0; i < kWords; ++i) outbound[i] = rank * kWords + i;
    ACL_CALL(aclrtMemcpy(peer_payload, sizeof(outbound), outbound.data(), sizeof(outbound), ACL_MEMCPY_HOST_TO_DEVICE));
    Exchange(fd, rank);
    ACL_CALL(aclrtMemcpy(received.data(), sizeof(received), local, sizeof(received), ACL_MEMCPY_DEVICE_TO_HOST));
    for (size_t i = 0; i < kWords; ++i) {
        if (received[i] != (1U - rank) * kWords + i) throw std::runtime_error("incorrect peer window payload");
    }
    ACL_CALL(a1_peer_window_disconnect(memory_only));
    Exchange(fd, rank);
    ACL_CALL(a1_peer_window_destroy(memory_only));
    if (self == peer) {
        ACL_CALL(aclrtResetDevice(self));
        ACL_CALL(aclFinalize());
        std::puts("two-process memory window payload matched");
        return;
    }
    aclrtStream stream{};
    ACL_CALL(aclrtCreateStream(&stream));
    A1PeerWindow *window{};
    A1PeerKeys keys{};
    void *base{}, *remote{}, *device_ctx{};
    int32_t local_pid{};
    ACL_CALL(a1_peer_window_create(rank, 2 * sizeof(Payload), &window, &keys, &local_pid, &base));
    auto remote_pid = Exchange(fd, local_pid);
    ACL_CALL(a1_peer_window_authorize(window, remote_pid));
    auto other = Exchange(fd, keys);
    ACL_CALL(a1_peer_window_connect(window, &other, &remote, &device_ctx));
    CommContext ctx{};
    ACL_CALL(aclrtMemcpy(&ctx, sizeof(ctx), device_ctx, sizeof(ctx), ACL_MEMCPY_DEVICE_TO_HOST));
    if (ctx.rankNum != 2 || ctx.rankId != static_cast<unsigned>(rank) || ctx.winSize != 2 * sizeof(Payload) ||
        ctx.windowsIn[rank] != reinterpret_cast<uint64_t>(base) ||
        ctx.windowsIn[1-rank] != reinterpret_cast<uint64_t>(remote))
        throw std::runtime_error("incorrect rank-local device context");
    void* pulled{};
    ACL_CALL(aclrtMalloc(&pulled, sizeof(Payload), ACL_MEM_MALLOC_HUGE_FIRST));
    auto inbox = static_cast<uint32_t*>(base) + kWords;
    auto peer_inbox = static_cast<uint32_t*>(remote) + kWords;
    auto enqueue = [&] {
        ACL_CALL(aclrtMemcpyAsync(peer_inbox, sizeof(Payload), base, sizeof(Payload), ACL_MEMCPY_DEVICE_TO_DEVICE, stream));
        ACL_CALL(a1_peer_window_fence(window, A1PeerFence::Ready, stream, kNotifyTimeoutMs));
        ACL_CALL(aclrtMemcpyAsync(pulled, sizeof(Payload), remote, sizeof(Payload), ACL_MEMCPY_DEVICE_TO_DEVICE, stream));
        ACL_CALL(a1_peer_window_fence(window, A1PeerFence::Consumed, stream, kNotifyTimeoutMs));
    };
    aclmdlRI graph{};
    for (unsigned epoch = 0; epoch < 4; ++epoch) {
        Payload data{}, expected{}, from_push{}, from_pull{};
        for (size_t i = 0; i < kWords; ++i) {
            data[i] = (epoch << 20) + rank * kWords + i;
            expected[i] = (epoch << 20) + (1 - rank) * kWords + i;
        }
        ACL_CALL(aclrtMemcpy(base, sizeof(data), data.data(), sizeof(data), ACL_MEMCPY_HOST_TO_DEVICE));
        if (epoch == 0) {
            enqueue();
        } else {
            if (epoch == 1) {
                ACL_CALL(aclmdlRICaptureBegin(stream, ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL));
                enqueue();
                ACL_CALL(aclmdlRICaptureEnd(stream, &graph));
            }
            ACL_CALL(aclmdlRIExecuteAsync(graph, stream));
        }
        ACL_CALL(aclrtSynchronizeStreamWithTimeout(stream, 20000));
        ACL_CALL(aclrtMemcpy(from_push.data(), sizeof(data), inbox, sizeof(data), ACL_MEMCPY_DEVICE_TO_HOST));
        ACL_CALL(aclrtMemcpy(from_pull.data(), sizeof(data), pulled, sizeof(data), ACL_MEMCPY_DEVICE_TO_HOST));
        if (from_push != expected || from_pull != expected) throw std::runtime_error("remote payload mismatch");
        // Release this inbox only after the verifier has sampled both local buffers.
        if (Exchange(fd, epoch) != epoch) throw std::runtime_error("replay epoch mismatch");
        std::printf("rank=%d epoch=%u push=pull=exact\n", rank, epoch);
    }
    ACL_CALL(aclmdlRIDestroy(graph));
    ACL_CALL(a1_peer_window_disconnect(window));
    Exchange(fd, rank);
    ACL_CALL(aclrtFree(pulled));
    ACL_CALL(a1_peer_window_destroy(window));
    ACL_CALL(aclrtDestroyStream(stream));
    ACL_CALL(aclrtResetDevice(self));
    ACL_CALL(aclFinalize());
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 2 && argc != 5) return 2;
    const int rank = argc == 5 ? std::atoi(argv[3]) : 0;
    try {
        if (argc == 2) {
            CheckLocalExport(std::stoi(argv[1]));
            return 0;
        }
        Run(std::atoi(argv[1]), std::atoi(argv[2]), rank, std::atoi(argv[4]));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "rank=%d %s\n", rank, e.what());
        return 1;
    }
    return 0;
}
