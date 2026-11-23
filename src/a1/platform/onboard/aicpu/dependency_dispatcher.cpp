/* Copyright (c) PyPTO Contributors.
 * SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
 */
#include "mailbox_dispatcher.h"

namespace simpler::a1 {
namespace {
uint64_t Tick() {
    uint64_t value;
    asm volatile("isb\n\tmrs %0, cntvct_el0\n\tisb" : "=r"(value)::"memory");
    return value;
}

class MailboxIO {
public:
    explicit MailboxIO(uint64_t timeout_us) {
        uint64_t frequency;
        asm volatile("mrs %0, cntfrq_el0" : "=r"(frequency));
        deadline_ = Tick() + frequency * (timeout_us <= 1000000 ? timeout_us : 0) / 1000000;
    }

    template <typename T> void Refresh(T *lines, uint32_t count = 1) {
        for (uint32_t item = 0; item < count; ++item)
            for (uint64_t offset = 0; offset < DependencyPayloadBytes<T>(); offset += 64) {
                const auto address = reinterpret_cast<uint64_t>(lines + item) + offset;
                asm volatile("dc civac, %0" ::"r"(address):"memory");
            }
        // Complete the whole observation batch before reading any worker.
        // This follows the common AICPU range-maintenance barrier pattern.
        asm volatile("dsb sy\n\tisb" :::"memory");
    }

    template <typename T> void PublishDeferred(T *line) {
        for (uint64_t offset = 0; offset < DependencyPayloadBytes<T>(); offset += 64) {
            const auto address = reinterpret_cast<uint64_t>(line) + offset;
            asm volatile("dc cvac, %0" ::"r"(address):"memory");
        }
        pending_publications_ = true;
    }

    void FlushPublications() {
        if (!pending_publications_) return;
        asm volatile("dsb sy\n\tisb" :::"memory");
        pending_publications_ = false;
    }

    template <typename T> void Publish(T *line) {
        PublishDeferred(line);
        FlushPublications();
    }

    bool Poll() const { return Tick() < deadline_; }

private:
    uint64_t deadline_;
    bool pending_publications_ = false;
};
}  // namespace
}  // namespace simpler::a1

extern "C" uint32_t simpler_aicpu_init(void *) { return 0; }

extern "C" uint32_t simpler_aicpu_exec(void *payload) {
    if (!payload) return 1;
    const uint64_t address = *static_cast<const uint64_t *>(payload);
    if (!address || address % alignof(simpler::a1::DependencyMailboxHeader)) return 1;
    auto *header = reinterpret_cast<simpler::a1::DependencyMailboxHeader *>(address);
    simpler::a1::MailboxIO io(header->timeout_us);
    io.Refresh(header);
    simpler::a1::DispatchDependencyMailbox(header, io);
    return 0;
}
