// Test-only CPU cache hook. This does not model hardware cache coherence.
#pragma once
#include <cstdint>
#define __gm__
#define __aicore__
inline constexpr int PIPE_ALL = 0;
enum class cache_line_t { ENTIRE_DATA_CACHE };
void TestDcci(void *address);
inline void pipe_barrier(int) {}
template <typename T, typename K>
inline void dcci(T *address, K) { TestDcci(address); }
