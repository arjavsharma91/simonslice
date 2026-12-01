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

### 4. Bitsliced Round Function (`core_encryption`)
- Runs all 44 rounds in 22 even/odd pairs (`step = 2`) over bitsliced state arrays `a[8]` and `b[8]`.
- Uses only bitwise AND, XOR, and byte-lane rotations—no data-dependent branches or table lookups.

### 5. CTR Mode & Chunking (`encrypt_ctr` and `encrypt`)
- **`encrypt_ctr`**: Builds 64 counter blocks (`once[0]` increments by `64` per call, `once[1]` holds `session_id`), transposes into bitsliced form, runs `core_encryption`, transposes back, packs the 64-bit blocks into 512 bytes of keystream, and XORs with `in` when provided (or writes raw keystream when `in == nullptr`).
- **`encrypt`**: Processes full `512`-byte chunks via `encrypt_ctr`, then handles any trailing `remaining` bytes (`1..511`) through a `512`-byte stack-aligned `tailgate` buffer.
  - *Note:* Branching on `length` and `remaining` depends on message length/size rather than plaintext byte values.

---

## Build & Verification

- **Requirements:** C++17 compiler with AVX2 enabled (`-mavx2` on GCC/Clang, `/arch:AVX2` on MSVC).
- **Functional verification:** `main.cpp` checks round keys (`rk[0..43]`), intermediate round states (`Pt_1..Pt_44`), and final ciphertext against the official NSA SIMON-64/128 test vector.
- **Timing verification:** Constant-time behavior is empirically evaluated using `dudect` (e.g., comparing `0x00` vs. random `512`-byte inputs across optimization levels with core pinning).
