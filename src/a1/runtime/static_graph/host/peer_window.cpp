// Copyright (c) PyPTO Contributors.
// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
#include "peer_window.h"
#include "platform_comm/comm_context.h"

#include <cstring>
#include <memory>
#include <new>

struct A1PeerWindow {
    uint32_t rank{};
    size_t bindings{};
    size_t bytes{};
    void *local{}, *remote{}, *device_ctx{};
    aclrtNotify ready{}, consumed{}, peer_ready{}, peer_consumed{};
    A1PeerKeys keys{}, peer_keys{};
    int32_t authorized_pid{};
};

namespace {
constexpr aclError invalid = ACL_ERROR_INVALID_PARAM;

void remember(aclError &first, aclError next) {
    if (first == ACL_SUCCESS) first = next;
}

aclError clear_imports(A1PeerWindow &w) {
    aclError status = ACL_SUCCESS;
    if (w.device_ctx) {
        auto rc = aclrtFree(w.device_ctx);
        if (rc == ACL_SUCCESS) w.device_ctx = nullptr;
        remember(status, rc);
    }
    if (w.peer_consumed) {
        auto rc = aclrtDestroyNotify(w.peer_consumed);
        if (rc == ACL_SUCCESS) w.peer_consumed = nullptr;
        remember(status, rc);
    }
    if (w.peer_ready) {
        auto rc = aclrtDestroyNotify(w.peer_ready);
        if (rc == ACL_SUCCESS) w.peer_ready = nullptr;
        remember(status, rc);
    }
    if (w.remote) {
        auto rc = aclrtIpcMemClose(w.peer_keys.memory);
        if (rc == ACL_SUCCESS) w.remote = nullptr;
        remember(status, rc);
    }
    return status;
}

aclError clear_exports(A1PeerWindow &w) {
    aclError status = ACL_SUCCESS;
    if (w.keys.memory[0]) {
        auto rc = aclrtIpcMemClose(w.keys.memory);
        if (rc == ACL_SUCCESS) w.keys.memory[0] = 0;
        remember(status, rc);
    }
    if (w.consumed) {
        auto rc = aclrtDestroyNotify(w.consumed);
        if (rc == ACL_SUCCESS) w.consumed = nullptr;
        remember(status, rc);
    }
    if (w.ready) {
        auto rc = aclrtDestroyNotify(w.ready);
        if (rc == ACL_SUCCESS) w.ready = nullptr;
        remember(status, rc);
    }
    if (w.local && !w.keys.memory[0]) {
        auto rc = aclrtFree(w.local);
        if (rc == ACL_SUCCESS) w.local = nullptr;
        remember(status, rc);
    }
    return status;
}

bool valid_key(const char (&key)[65]) {
    return key[0] != 0 && std::memchr(key, 0, sizeof(key)) != nullptr;
}
aclError create_window(bool host_fences, uint32_t rank, size_t bytes, A1PeerWindow **out,
                               A1PeerKeys *keys, int32_t *pid, void **local) {
    if (rank > 1 || !bytes || !out || !keys || !pid || !local) return invalid;
    *out = nullptr;
    *local = nullptr;
    std::unique_ptr<A1PeerWindow> w(new(std::nothrow) A1PeerWindow{});
    if (!w) return ACL_ERROR_BAD_ALLOC;
    w->rank = rank;
    w->bytes = bytes;
    int32_t device{};
    auto rc = aclrtGetDevice(&device);
    if (!rc) rc = aclrtDeviceGetBareTgid(pid);
    if (!rc) rc = aclrtMalloc(&w->local, bytes, ACL_MEM_MALLOC_HUGE_FIRST_P2P);
    if (!rc && !host_fences) rc = aclrtMemset(w->local, bytes, 0, bytes);
    if (!rc && host_fences) rc = aclrtCreateNotify(&w->ready, device);
    if (!rc && host_fences) rc = aclrtCreateNotify(&w->consumed, device);
    if (!rc) rc = aclrtIpcMemGetExportKey(w->local, bytes, w->keys.memory, sizeof(w->keys.memory), 0);
    if (!rc && host_fences) rc = aclrtNotifyGetExportKey(w->ready, w->keys.ready, sizeof(w->keys.ready), 0);
    if (!rc && host_fences) rc = aclrtNotifyGetExportKey(w->consumed, w->keys.consumed, sizeof(w->keys.consumed), 0);
    if (rc) {
        clear_exports(*w);
        return rc;
    }
    w->keys.window_bytes = bytes;
    w->keys.rank = rank;
    w->keys.owner_pid = *pid;
    *local = w->local;
    *keys = w->keys;
    *out = w.release();
    return ACL_SUCCESS;
}

} // namespace

aclError a1_peer_window_create(uint32_t rank, size_t bytes, A1PeerWindow **out,
                               A1PeerKeys *keys, int32_t *pid, void **local) {
    return create_window(true, rank, bytes, out, keys, pid, local);
}

aclError a1_peer_window_create_memory(uint32_t rank, size_t bytes, A1PeerWindow **out,
                                      A1PeerKeys *keys, int32_t *pid, void **local) {
    return create_window(false, rank, bytes, out, keys, pid, local);
}

aclError a1_peer_window_authorize(A1PeerWindow *w, int32_t pid) {
    if (!w || pid <= 0 || (w->authorized_pid && w->authorized_pid != pid)) return invalid;
    if (w->authorized_pid == pid) return ACL_SUCCESS;
    auto rc = aclrtIpcMemSetImportPid(w->keys.memory, &pid, 1);
    if (!rc && w->ready) rc = aclrtNotifySetImportPid(w->ready, &pid, 1);
    if (!rc && w->consumed) rc = aclrtNotifySetImportPid(w->consumed, &pid, 1);
    if (!rc) w->authorized_pid = pid;
    return rc;
}

aclError a1_peer_window_connect(A1PeerWindow *w, const A1PeerKeys *keys, void **remote, void **device_ctx) {
    if (!w || !w->authorized_pid || w->remote || w->peer_ready || w->peer_consumed || w->device_ctx ||
        !keys || keys->rank != 1 - w->rank || keys->window_bytes != w->bytes ||
        keys->owner_pid != w->authorized_pid || !remote || !device_ctx || !valid_key(keys->memory)) return invalid;
    if (w->ready ? (!valid_key(keys->ready) || !valid_key(keys->consumed))
                 : (keys->ready[0] || keys->consumed[0])) return invalid;
    *remote = nullptr;
    *device_ctx = nullptr;
    w->peer_keys = *keys;
    auto rc = aclrtIpcMemImportByKey(&w->remote, w->peer_keys.memory, ACL_RT_IPC_MEM_IMPORT_FLAG_ENABLE_PEER_ACCESS);
    if (!rc && w->ready) rc = aclrtNotifyImportByKey(&w->peer_ready, w->peer_keys.ready, ACL_RT_NOTIFY_IMPORT_FLAG_ENABLE_PEER_ACCESS);
    if (!rc && w->ready) rc = aclrtNotifyImportByKey(&w->peer_consumed, w->peer_keys.consumed, ACL_RT_NOTIFY_IMPORT_FLAG_ENABLE_PEER_ACCESS);
    CommContext ctx{};
    ctx.rankId = w->rank;
    ctx.rankNum = 2;
    ctx.winSize = w->bytes;
    ctx.windowsIn[w->rank] = reinterpret_cast<uint64_t>(w->local);
    ctx.windowsIn[1 - w->rank] = reinterpret_cast<uint64_t>(w->remote);
    if (!rc) rc = aclrtMalloc(&w->device_ctx, sizeof(ctx), ACL_MEM_MALLOC_HUGE_FIRST);
    if (!rc) rc = aclrtMemcpy(w->device_ctx, sizeof(ctx), &ctx, sizeof(ctx), ACL_MEMCPY_HOST_TO_DEVICE);
    if (rc) {
        clear_imports(*w);
        return rc;
    }
    *remote = w->remote;
    *device_ctx = w->device_ctx;
    return ACL_SUCCESS;
}

aclError a1_peer_window_fence(A1PeerWindow *w, A1PeerFence phase, aclrtStream stream, uint32_t timeout_ms) {
    if (!w || !w->ready || !w->device_ctx || !stream || !timeout_ms ||
        (phase != A1PeerFence::Ready && phase != A1PeerFence::Consumed)) return invalid;
    auto rc = aclrtRecordNotify(phase == A1PeerFence::Ready ? w->peer_ready : w->peer_consumed, stream);
    if (rc) return rc;
    return aclrtWaitAndResetNotify(phase == A1PeerFence::Ready ? w->ready : w->consumed, stream, timeout_ms);
}

aclError a1_peer_window_publish(A1PeerWindow *w, const void *source, size_t bytes,
                                aclrtStream stream, uint32_t timeout_ms) {
    if (!w || !w->ready || !w->device_ctx || !source || !bytes || bytes > w->bytes || !stream || !timeout_ms) return invalid;
    auto rc = aclrtMemcpyAsync(w->local, w->bytes, source, bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, stream);
    return rc ? rc : a1_peer_window_fence(w, A1PeerFence::Ready, stream, timeout_ms);
}

aclError a1_peer_window_exchange_tensor(A1PeerWindow *w, const void *source, void *received,
                                        size_t bytes, aclrtStream stream, uint32_t timeout_ms) {
    if (!w || !w->remote || !received) return invalid;
    auto rc = a1_peer_window_publish(w, source, bytes, stream, timeout_ms);
    if (!rc) rc = aclrtMemcpyAsync(received, bytes, w->remote, bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, stream);
    return rc ? rc : a1_peer_window_fence(w, A1PeerFence::Consumed, stream, timeout_ms);
}

aclError a1_peer_window_pin(A1PeerWindow *w, size_t bytes) {
    if (!w || !w->remote || !w->ready || !w->consumed || !bytes || bytes > w->bytes) return invalid;
    ++w->bindings;
    return ACL_SUCCESS;
}

void a1_peer_window_unpin(A1PeerWindow *w) { --w->bindings; }

aclError a1_peer_window_disconnect(A1PeerWindow *w) {
    return w && !w->bindings ? clear_imports(*w) : invalid;
}

aclError a1_peer_window_destroy(A1PeerWindow *w) {
    if (!w || w->device_ctx || w->remote || w->peer_ready || w->peer_consumed) return invalid;
    auto rc = clear_exports(*w);
    if (!rc) delete w;
    return rc;
}
