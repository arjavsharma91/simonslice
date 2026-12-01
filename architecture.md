# Architecture: SIMON-64/128 Bitsliced AVX2 CTR Engine

## Overview

`simon::Simon64128Engine` (`simon_ctr_encryption.hpp`) implements **SIMON-64/128** (64-bit block, 128-bit key, 44 rounds) in **CTR mode** using **AVX2** (`__m256i`) intrinsics and **bitsliced** round logic.

The design prioritizes:
- **Throughput:** Encrypts 64 parallel 64-bit blocks (**512 bytes** per `encrypt_ctr` call) using 256-bit SIMD lanes.
- **Portability:** Uses standard C++17 (`if constexpr` + `std::integral_constant`) instead of compiler-specific loop unroll pragmas, and `std::memcpy` for safe byte/word memory access without strict-aliasing or alignment violations.
- **Constant-time behavior:** Avoids plaintext- or key-dependent branches, secret-indexed lookup tables, or data-dependent control flow in the round and CTR keystream paths.
