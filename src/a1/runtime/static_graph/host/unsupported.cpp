// Copyright (c) PyPTO Contributors.
// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
#include "call_config.h"
#include "runtime_c_api.h"
#include "platform_comm/comm.h"

extern "C" int comm_alloc_domain_windows( CommHandle h, uint64_t allocation_id, const uint32_t *rank_ids, size_t rank_count, uint32_t domain_rank, size_t window_size, uint64_t *device_ctx_out, uint64_t *local_window_base_out ) { (void)h; (void)allocation_id; (void)rank_ids; (void)rank_count; (void)domain_rank; (void)window_size; (void)device_ctx_out; (void)local_window_base_out; return PTO_RUNTIME_ERR_UNSUPPORTED; }
extern "C" int comm_alloc_windows(CommHandle h, size_t win_size, uint64_t *device_ctx_out) { (void)h; (void)win_size; (void)device_ctx_out; return PTO_RUNTIME_ERR_UNSUPPORTED; }
extern "C" int comm_barrier(CommHandle h) { (void)h; return PTO_RUNTIME_ERR_UNSUPPORTED; }
extern "C" int comm_derive_context( CommHandle h, const uint32_t *rank_ids, size_t rank_count, uint32_t domain_rank, size_t window_offset, size_t window_size, uint64_t *device_ctx_out ) { (void)h; (void)rank_ids; (void)rank_count; (void)domain_rank; (void)window_offset; (void)window_size; (void)device_ctx_out; return PTO_RUNTIME_ERR_UNSUPPORTED; }
extern "C" int comm_destroy(CommHandle h) { (void)h; return PTO_RUNTIME_ERR_UNSUPPORTED; }
extern "C" int comm_get_local_window_base(CommHandle h, uint64_t *base_out) { (void)h; (void)base_out; return PTO_RUNTIME_ERR_UNSUPPORTED; }
extern "C" int comm_get_window_size(CommHandle h, size_t *size_out) { (void)h; (void)size_out; return PTO_RUNTIME_ERR_UNSUPPORTED; }
extern "C" int comm_global_domain_import( uint64_t domain_id, const CommGlobalDomainDescriptor *descriptors, size_t descriptor_count, uint64_t *device_ctx_out ) { (void)domain_id; (void)descriptors; (void)descriptor_count; (void)device_ctx_out; return PTO_RUNTIME_ERR_UNSUPPORTED; }
extern "C" int comm_global_domain_prepare( uint64_t domain_id, uint32_t domain_rank, uint32_t rank_count, size_t window_size, uint32_t profile, CommGlobalDomainDescriptor *descriptor_out, uint64_t *local_window_base_out ) { (void)domain_id; (void)domain_rank; (void)rank_count; (void)window_size; (void)profile; (void)descriptor_out; (void)local_window_base_out; return PTO_RUNTIME_ERR_UNSUPPORTED; }
extern "C" int comm_global_domain_release(uint64_t domain_id) { (void)domain_id; return PTO_RUNTIME_ERR_UNSUPPORTED; }
extern "C" CommHandle comm_init(int rank, int nranks, void *stream, const char *rootinfo_path) { (void)rank; (void)nranks; (void)stream; (void)rootinfo_path; return nullptr; }
extern "C" int comm_release_domain_windows(CommHandle h, uint64_t allocation_id, size_t rank_count, uint32_t domain_rank) { (void)h; (void)allocation_id; (void)rank_count; (void)domain_rank; return PTO_RUNTIME_ERR_UNSUPPORTED; }
extern "C" void *create_comm_stream_ctx(void *ctx) { (void)ctx; return nullptr; }
extern "C" int destroy_comm_stream_ctx(void *ctx, void *stream) { (void)ctx; (void)stream; return PTO_RUNTIME_ERR_UNSUPPORTED; }
extern "C" int device_borrow_caller_buffers_ctx( DeviceContextHandle ctx, const CallerBufferSpan *spans, uint32_t count, uint64_t borrow_id ) { (void)ctx; (void)spans; (void)count; (void)borrow_id; return PTO_RUNTIME_ERR_UNSUPPORTED; }
extern "C" void device_release_caller_buffers_ctx(DeviceContextHandle ctx, uint64_t borrow_id, int keep) { (void)ctx; (void)borrow_id; (void)keep; }
extern "C" int ensure_acl_ready_ctx(void *ctx, int device) { (void)ctx; (void)device; return PTO_RUNTIME_ERR_UNSUPPORTED; }
extern "C" size_t get_aicpu_dlopen_count(DeviceContextHandle ctx) { (void)ctx; return 0; }
extern "C" uint64_t get_arena_bank_gm_heap_base_ctx(DeviceContextHandle ctx, uint32_t bank_id) { (void)ctx; (void)bank_id; return 0; }
extern "C" size_t get_host_dlopen_count(DeviceContextHandle ctx) { (void)ctx; return 0; }
extern "C" uint64_t get_retained_temp_addr_ctx(DeviceContextHandle ctx, uint32_t slot_id) { (void)ctx; (void)slot_id; return 0; }
extern "C" int simpler_kernel_mode_launch(DeviceContextHandle ctx, int32_t callable_id, const void *args, void *caller_stream) { (void)ctx; (void)callable_id; (void)args; (void)caller_stream; return PTO_RUNTIME_ERR_UNSUPPORTED; }
extern "C" int simpler_kernel_mode_prepare_callable( DeviceContextHandle ctx, int32_t callable_id, const void *callable, size_t callable_size ) { (void)ctx; (void)callable_id; (void)callable; (void)callable_size; return PTO_RUNTIME_ERR_UNSUPPORTED; }
extern "C" int simpler_kernel_mode_supported(DeviceContextHandle ctx) { (void)ctx; return 0; }
extern "C" int simpler_launch_run_joined(DeviceContextHandle ctx, RuntimeHandle runtime, RuntimeHandle predecessor) { (void)ctx; (void)runtime; (void)predecessor; return PTO_RUNTIME_ERR_UNSUPPORTED; }
extern "C" int supports_concurrent_native_prepare_ctx(DeviceContextHandle ctx) { (void)ctx; return 0; }
extern "C" int supports_joined_native_launch_ctx(DeviceContextHandle ctx) { (void)ctx; return 0; }
