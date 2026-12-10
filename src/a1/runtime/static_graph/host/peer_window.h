// Copyright (c) PyPTO Contributors.
// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
#pragma once

#include <acl/acl.h>
#include <cstddef>
#include <cstdint>

// A TP2 window belongs to the calling ACL context. Exchange only keys and
// bare PIDs during bootstrap. All payloads and epoch fences stay on device.
struct A1PeerWindow;
struct A1PeerKeys {
    uint64_t window_bytes;
    uint32_t rank;
    int32_t owner_pid;
    char memory[65], ready[65], consumed[65];
};

enum class A1PeerFence : uint32_t { Ready, Consumed };

extern "C" {
aclError a1_peer_window_create(uint32_t rank, size_t bytes, A1PeerWindow **out,
                               A1PeerKeys *keys, int32_t *pid, void **local);
// Zero-initialized shared memory for in-kernel notify/wait. No ACL notify resources.
aclError a1_peer_window_create_memory(uint32_t rank, size_t bytes, A1PeerWindow **out,
                                      A1PeerKeys *keys, int32_t *pid, void **local);
aclError a1_peer_window_authorize(A1PeerWindow *window, int32_t peer_pid);
// Call after both ranks have authorized the other. The device context has
// the same CommContext layout as on 910B. Its windowsIn[] uses TP rank order.
aclError a1_peer_window_connect(A1PeerWindow *window, const A1PeerKeys *keys,
                                void **remote, void **device_ctx);
// Stage the active rank-local shard before Ready. The import is read directly
// by the peer kernel. The same window can serve smaller buckets on one stream.
aclError a1_peer_window_publish(A1PeerWindow *window, const void *source, size_t bytes,
                                aclrtStream stream, uint32_t timeout_ms);
// Append a signal to the peer followed by a local wait to the caller stream.
// Use Ready after publishing data and Consumed after its last device read.
aclError a1_peer_window_fence(A1PeerWindow *window, A1PeerFence phase, aclrtStream stream, uint32_t timeout_ms);
// Exchange contiguous rank-local payloads on the supplied stream. Cores consume only local HBM.
// Both ranks must call once per epoch with the same active size, using a notification-enabled window.
aclError a1_peer_window_exchange_tensor(A1PeerWindow *window, const void *source, void *received,
                                        size_t bytes, aclrtStream stream, uint32_t timeout_ms);
// Prepared graph nodes pin imported mappings and notification resources until finalization.
aclError a1_peer_window_pin(A1PeerWindow *window, size_t bytes);
void a1_peer_window_unpin(A1PeerWindow *window);
// Synchronize all replay streams before disconnecting. Both ranks must
// release their imports before either rank destroys its exported objects.
aclError a1_peer_window_disconnect(A1PeerWindow *window);
aclError a1_peer_window_destroy(A1PeerWindow *window);
}
