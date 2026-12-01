# Architecture: SIMON-64/128 Bitsliced AVX2 CTR Engine

## Overview

`simon::Simon64128Engine` (`simon_ctr_encryption.hpp`) implements **SIMON-64/128** (64-bit block, 128-bit key, 44 rounds) in **CTR mode** using **AVX2** (`__m256i`) intrinsics and **bitsliced** round logic.

The design prioritizes:
- **Throughput:** Encrypts 64 parallel 64-bit blocks (**512 bytes** per `encrypt_ctr` call) using 256-bit SIMD lanes.
- **Portability:** Uses standard C++17 (`if constexpr` + `std::integral_constant`) instead of compiler-specific loop unroll pragmas, and `std::memcpy` for safe byte/word memory access without strict-aliasing or alignment violations.
- **Constant-time behavior:** Avoids plaintext- or key-dependent branches, secret-indexed lookup tables, or data-dependent control flow in the round and CTR keystream paths.

---

## Core Components

### 1. Compile-Time Helpers (`simon::detail`)
- `v_flags[40]` (`inline constexpr`): Round-constant selector bits for SIMON-64/128 rounds `4..43`, placed at `detail` namespace scope so compile-time unrolled lambdas evaluate it cleanly without local-variable warnings.
- `unroll_range<Start, End, Step>(fn)`: Recursive `if constexpr` template helper that expands fixed-bound loops at compile time across GCC, Clang, and MSVC.

### 2. Bit Matrix Transposition (`transpose_from_linear`)
- Converts between linear SIMD lanes and bitsliced bit-planes using a 3-stage bit-matrix swap (4-bit, 2-bit, and 1-bit masks) based on Hacker's Delight (Chapter 7).
- Applied to initial key words in `expandkey`, and to state `a` / `b` before and after `core_encryption` in `encrypt_ctr`.

### 3. Key Schedule (`Simon64128Engine` constructor / `expandkey` / `roundkey`)
- Expands the 128-bit `master_key` (`uint32_t[4]`) into 44 bitsliced round keys (`round_keys[44][8]`) upon engine construction.
- Each `roundkey` step computes the next round key across all 8 bit-slices using byte rotations (`rotr8` / `rotl8` via `_mm256_shuffle_epi8`), XORs, and round constants (`c`, `d`, and `V`).
