/* Copyright (c) PyPTO Contributors.
 * SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
 */
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

#include "core_task_dag_wire.h"

namespace {
void Require(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}

void Dump(const char *filename) {
    using namespace simpler::a1::per_core;
    std::ifstream input(filename, std::ios::binary | std::ios::ate);
    Require(static_cast<bool>(input), "Cannot open dependency capture");
    const auto length = input.tellg();
    Require(length >= static_cast<std::streamoff>(sizeof(GmDagHeader)) && length <= (1LL << 30),
            "Invalid dependency capture size");
    const auto size = static_cast<size_t>(length);
    std::unique_ptr<void, decltype(&std::free)> storage(std::aligned_alloc(128, GmDagAlign(size)), &std::free);
    Require(static_cast<bool>(storage), "Cannot allocate dependency reader");
    input.seekg(0);
    input.read(static_cast<char *>(storage.get()), size);
    Require(static_cast<bool>(input), "Truncated dependency capture");
    auto *header = static_cast<GmDagHeader *>(storage.get());
    Require(ValidGmDagHeader(header), "Invalid dependency header");
    const GmDagLayout layout(header->node_count, header->edge_count, header->part_count, header->core_count);
    Require(header->capacity_bytes == size && layout.bytes == size, "Dependency layout/size mismatch");
    const auto view = BindGmDag(header, layout);
    Require(header->status == static_cast<uint32_t>(GmDagStatus::Complete) &&
                header->completed_nodes == header->node_count && header->completed_parts == header->part_count &&
                view.control->epoch == header->done_epoch && header->done_epoch != 0 &&
                view.control->abort_epoch == 0, "Dependency capture is incomplete or aborted");
    std::vector<std::vector<uint32_t>> parents(header->node_count);
    uint64_t parts = 0;
    for (uint32_t node = 0; node < header->node_count; ++node) {
        const auto &dependency = view.dependencies[node];
        Require(dependency.fanout_begin <= header->edge_count &&
                    dependency.fanout_count <= header->edge_count - dependency.fanout_begin,
                "Invalid dependency edge range");
        Require(ValidNode(view.nodes[node], header->function_count) &&
                    view.nodes[node].logical_count == dependency.block_count,
                "Invalid dependency node");
        parts += dependency.block_count;
        for (uint32_t index = 0; index < dependency.fanout_count; ++index) {
            const auto child = view.edges[dependency.fanout_begin + index];
            Require(child != node && child < header->node_count, "Invalid dependency edge");
            parents[child].push_back(node);
        }
    }
    Require(parts == header->part_count, "Incomplete dependency logical coverage");
    std::cout << "{\"epoch\":" << view.control->epoch << ",\"records\":[";
    for (uint32_t node = 0; node < header->node_count; ++node) {
        const auto &dependency = view.dependencies[node];
        Require(parents[node].size() == dependency.wait_count, "Dependency predecessor count mismatch");
        if (node) std::cout << ',';
        std::cout << "{\"node\":" << node << ",\"function\":" << view.nodes[node].function
                  << ",\"kind\":" << static_cast<uint32_t>(view.nodes[node].kind)
                  << ",\"logical_count\":" << view.nodes[node].logical_count
                  << ",\"early_resolve\":" << dependency.allow_early_resolve << ",\"parents\":[";
        for (size_t index = 0; index < parents[node].size(); ++index) {
            if (index) std::cout << ',';
            std::cout << parents[node][index];
        }
        std::cout << "]}";
    }
    std::cout << "]}\n";
}
}  // namespace

int main(int argc, char **argv) {
    try {
        Require(argc == 2, "Usage: a1_dependency_dump dependency.wire");
        Dump(argv[1]);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
