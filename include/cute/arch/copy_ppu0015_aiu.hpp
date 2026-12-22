/*
 * Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
 * All rights reserved.
 *
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 */

#pragma once

#include <cute/config.hpp>

#include <cute/arch/copy.hpp>
// definition of AiuDesc
#include "cute/arch/copy_aiu_base.hpp"

namespace cute
{

// struct AiuDesc {
//   const uint8_t* gmem_ptr;
//   int dim_h;
//   int dim_w;
//   // stride in GemmArgs is int now
//   int stride_w;

//   CUTE_HOST_DEVICE void
//   print() {
//     printf("dim: %d, %d, stride: %d, ptr: %p\n", dim_h, dim_w, stride_w, gmem_ptr);
//   }
// };

// L2 cache keep-policy for PPU0015 AIU 2D bulk-tensor loads:
//   Default   (1): cached load (kp1)
//   Streaming (3): streaming / .rt load (kp3)
struct PPU0015AiuCachePolicy {
  static constexpr int Default   = 1;
  static constexpr int Streaming = 3;
};

#define CUTE_PPU0015_AIU_LOAD_2D_ASM(MODIFIERS)                                   \
  asm volatile(                                                                   \
    "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile." MODIFIERS               \
    "[%0], [%1], {%2, %3, %4}, {%5, %6, %7}, {%8, %9}, {%10, %11, %12}, %13;\n"   \
    :: "r"(smem_ptr), "l"(gmem_ptr),                                              \
       "r"(desc.dim_w), "r"(desc.dim_h), "r"(1),                                  \
       "r"(CUBE_W), "r"(CUBE_H), "r"(1),                                          \
       "l"(tensor_stride_w), "l"(tensor_stride_n),                                \
       "r"(coord_w), "r"(coord_h), "r"(0),                                        \
       "r"(swzl_mode)                                                             \
  )

template <class NumBitsPerTMA, int ElemSize, int CUBE_H, int CUBE_W, bool Swzl = true,
          int CachePolicy = PPU0015AiuCachePolicy::Default>
struct PPU0015_AIU_LOAD_IMPL;

template <class NumBitsPerTMA, int CUBE_H, int CUBE_W, bool Swzl, int CachePolicy>
struct PPU0015_AIU_LOAD_IMPL<NumBitsPerTMA, 8, CUBE_H, CUBE_W, Swzl, CachePolicy> {
  static_assert(CachePolicy == PPU0015AiuCachePolicy::Default ||
                CachePolicy == PPU0015AiuCachePolicy::Streaming,
                "Unsupported PPU0015 AIU cache policy: expected 1 (default/kp1) or 3 (streaming/.rt/kp3)");

  static constexpr int swzl_mode = CUBE_W * 1 == 128 ? 0 : 1;

  CUTE_HOST_DEVICE void operator()(void *smem_ptr, const void* gmem_ptr, AiuDesc desc, int coord_w, int coord_h, int coord_n) {
    #if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
      uint64_t tensor_stride_w = desc.stride_w * 1;
      uint64_t tensor_stride_n = tensor_stride_w * desc.dim_h;
      if constexpr (Swzl) {
        if constexpr (CachePolicy == PPU0015AiuCachePolicy::Streaming) {
          CUTE_PPU0015_AIU_LOAD_2D_ASM("rt.LLC::128B.padz.swzl.b8");
        } else {
          CUTE_PPU0015_AIU_LOAD_2D_ASM("LLC::128B.padz.swzl.b8");
        }
      } else {
        if constexpr (CachePolicy == PPU0015AiuCachePolicy::Streaming) {
          CUTE_PPU0015_AIU_LOAD_2D_ASM("rt.padz.linear.b8");
        } else {
          CUTE_PPU0015_AIU_LOAD_2D_ASM("padz.linear.b8");
        }
      }
    #else
        CUTE_INVALID_CONTROL_PATH("Support for AIU_LOAD has not been enabled for PPU0015_AIU_LOAD_IMPL");
    #endif
  }
};

template <class NumBitsPerTMA, int CUBE_H, int CUBE_W, bool Swzl, int CachePolicy>
struct PPU0015_AIU_LOAD_IMPL<NumBitsPerTMA, 16, CUBE_H, CUBE_W, Swzl, CachePolicy> {
  static_assert(CachePolicy == PPU0015AiuCachePolicy::Default ||
                CachePolicy == PPU0015AiuCachePolicy::Streaming,
                "Unsupported PPU0015 AIU cache policy: expected 1 (default/kp1) or 3 (streaming/.rt/kp3)");

  static constexpr int swzl_mode = CUBE_W * 2 == 128 ? 0 : 1;

  CUTE_HOST_DEVICE void operator()(void *smem_ptr, const void* gmem_ptr, AiuDesc desc, int coord_w, int coord_h, int coord_n) {
    #if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
      uint64_t tensor_stride_w = desc.stride_w * 2;
      uint64_t tensor_stride_n = tensor_stride_w * desc.dim_h;
      if constexpr (Swzl) {
        if constexpr (CachePolicy == PPU0015AiuCachePolicy::Streaming) {
          CUTE_PPU0015_AIU_LOAD_2D_ASM("rt.LLC::128B.padz.swzl.b16");
        } else {
          CUTE_PPU0015_AIU_LOAD_2D_ASM("LLC::128B.padz.swzl.b16");
        }
      } else {
        if constexpr (CachePolicy == PPU0015AiuCachePolicy::Streaming) {
          CUTE_PPU0015_AIU_LOAD_2D_ASM("rt.padz.linear.b16");
        } else {
          CUTE_PPU0015_AIU_LOAD_2D_ASM("padz.linear.b16");
        }
      }
    #else
        CUTE_INVALID_CONTROL_PATH("Support for AIU_LOAD has not been enabled for PPU0015_AIU_LOAD_IMPL");
    #endif
  }
};

template <class NumBitsPerTMA, int CUBE_H, int CUBE_W, bool Swzl, int CachePolicy>
struct PPU0015_AIU_LOAD_IMPL<NumBitsPerTMA, 32, CUBE_H, CUBE_W, Swzl, CachePolicy> {
  static_assert(CachePolicy == PPU0015AiuCachePolicy::Default ||
                CachePolicy == PPU0015AiuCachePolicy::Streaming,
                "Unsupported PPU0015 AIU cache policy: expected 1 (default/kp1) or 3 (streaming/.rt/kp3)");

  static constexpr int swzl_mode = CUBE_W * 4 == 128 ? 0 : 1;

  CUTE_HOST_DEVICE void operator()(void *smem_ptr, const void* gmem_ptr, AiuDesc desc, int coord_w, int coord_h, int coord_n) {
    #if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
      uint64_t tensor_stride_w = desc.stride_w * 4;
      uint64_t tensor_stride_n = tensor_stride_w * desc.dim_h;
      if constexpr (Swzl) {
        if constexpr (CachePolicy == PPU0015AiuCachePolicy::Streaming) {
          CUTE_PPU0015_AIU_LOAD_2D_ASM("rt.LLC::128B.padz.swzl.b32");
        } else {
          CUTE_PPU0015_AIU_LOAD_2D_ASM("LLC::128B.padz.swzl.b32");
        }
      } else {
        if constexpr (CachePolicy == PPU0015AiuCachePolicy::Streaming) {
          CUTE_PPU0015_AIU_LOAD_2D_ASM("rt.padz.linear.b32");
        } else {
          CUTE_PPU0015_AIU_LOAD_2D_ASM("padz.linear.b32");
        }
      }
    #else
        CUTE_INVALID_CONTROL_PATH("Support for AIU_LOAD has not been enabled for PPU0015_AIU_LOAD_IMPL");
    #endif
  }
};

#undef CUTE_PPU0015_AIU_LOAD_2D_ASM

template <class NumBitsPerTMA, typename Element, bool Trans, int CUBE_H, int CUBE_W, bool Swzl = true,
          int CachePolicy = PPU0015AiuCachePolicy::Default>
struct PPU0015_AIU_LOAD;

template <class NumBitsPerTMA, typename Element, int CUBE_H, int CUBE_W, bool Swzl, int CachePolicy>
struct PPU0015_AIU_LOAD<NumBitsPerTMA, Element, false, CUBE_H, CUBE_W, Swzl, CachePolicy>
{
  static_assert(CachePolicy == PPU0015AiuCachePolicy::Default ||
                CachePolicy == PPU0015AiuCachePolicy::Streaming,
                "Unsupported PPU0015 AIU cache policy: expected 1 (default/kp1) or 3 (streaming/.rt/kp3)");

  CUTE_HOST_DEVICE static void
  copy(void *smem_ptr, const void* gmem_ptr, AiuDesc desc, int coord_w, int coord_h, int coord_n = 0)
  {
    PPU0015_AIU_LOAD_IMPL<NumBitsPerTMA, sizeof_bits<Element>::value, CUBE_H, CUBE_W, Swzl, CachePolicy>()(smem_ptr, gmem_ptr, desc, coord_w, coord_h, coord_n);
  }
};

template <class NumBitsPerTMA, typename Element, int CUBE_H, int CUBE_W, bool Swzl, int CachePolicy>
struct PPU0015_AIU_LOAD<NumBitsPerTMA, Element, true, CUBE_H, CUBE_W, Swzl, CachePolicy>
{
  static_assert(CachePolicy == PPU0015AiuCachePolicy::Default ||
                CachePolicy == PPU0015AiuCachePolicy::Streaming,
                "Unsupported PPU0015 AIU cache policy: expected 1 (default/kp1) or 3 (streaming/.rt/kp3)");

  CUTE_HOST_DEVICE static void
  copy(void *smem_ptr, const void* gmem_ptr, AiuDesc desc, int coord_h, int coord_w, int coord_n = 0)
  {
    PPU0015_AIU_LOAD_IMPL<NumBitsPerTMA, sizeof_bits<Element>::value, CUBE_H, CUBE_W, Swzl, CachePolicy>()(smem_ptr, gmem_ptr, desc, coord_w, coord_h, coord_n);
  }
};

// only 32b use Swap32 to represent swap vregs, 16b use lbo/sbo
template <typename Element, bool Trans, bool Swap32 = false>
struct PPU0015_TSM_LD_SWZL_IMPL;

template <typename Element>
struct PPU0015_TSM_LD_SWZL_IMPL<Element, false> {
  CUTE_HOST_DEVICE void operator()(int *vreg, int tsm_add, int lbo, int sbo, int swzl_mode) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
asm volatile(
    "ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0, %1, %2, %3}, [%4], %5, %6, %7;"
      : "=r"(vreg[0]), "=r"(vreg[1]), "=r"(vreg[2]), "=r"(vreg[3])
      : "l"(tsm_add), "r"(lbo), "r"(sbo), "r"(swzl_mode)
    );
#else
    CUTE_INVALID_CONTROL_PATH("Support for TSM_LD_SWZL has not been enabled for Trans=false");
#endif
  }
};

template <>
struct PPU0015_TSM_LD_SWZL_IMPL<half_t, true> {
  CUTE_HOST_DEVICE void operator()(int *vreg, int tsm_add, int lbo, int sbo, int swzl_mode) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
asm volatile(
    "ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16.trans {%0, %1, %2, %3}, [%4], %5, %6, %7;"
      : "=r"(vreg[0]), "=r"(vreg[1]), "=r"(vreg[2]), "=r"(vreg[3])
      : "l"(tsm_add), "r"(lbo), "r"(sbo), "r"(swzl_mode)
    );
#else
    CUTE_INVALID_CONTROL_PATH("Support for TSM_LD_SWZL has not been enabled for Trans=true");
#endif
  }
};

template <>
struct PPU0015_TSM_LD_SWZL_IMPL<bfloat16_t, true> {
  CUTE_HOST_DEVICE void operator()(int *vreg, int tsm_add, int lbo, int sbo, int swzl_mode) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
asm volatile(
    "ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16.trans {%0, %1, %2, %3}, [%4], %5, %6, %7;"
      : "=r"(vreg[0]), "=r"(vreg[1]), "=r"(vreg[2]), "=r"(vreg[3])
      : "l"(tsm_add), "r"(lbo), "r"(sbo), "r"(swzl_mode)
    );
#else
    CUTE_INVALID_CONTROL_PATH("Support for TSM_LD_SWZL has not been enabled for Trans=true");
#endif
  }
};

template <>
struct PPU0015_TSM_LD_SWZL_IMPL<float, true> {
  CUTE_HOST_DEVICE void operator()(int *vreg, int tsm_add, int lbo, int sbo, int swzl_mode) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
asm volatile(
    "ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x2.b32.trans {%0, %1, %2, %3}, [%4], %5;"
      : "=r"(vreg[0]), "=r"(vreg[1]), "=r"(vreg[2]), "=r"(vreg[3])
      : "l"(tsm_add), "r"(swzl_mode)
    );
#else
    CUTE_INVALID_CONTROL_PATH("Support for TSM_LD_SWZL has not been enabled for Trans=true");
#endif
  }
};

template <>
struct PPU0015_TSM_LD_SWZL_IMPL<float, true, true> {
  CUTE_HOST_DEVICE void operator()(int *vreg, int tsm_add, int lbo, int sbo, int swzl_mode) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
asm volatile(
    "ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x2.b32.trans.diagswap {%0, %1, %2, %3}, [%4], %5;"
      : "=r"(vreg[0]), "=r"(vreg[1]), "=r"(vreg[2]), "=r"(vreg[3])
      : "l"(tsm_add), "r"(swzl_mode)
    );
#else
    CUTE_INVALID_CONTROL_PATH("Support for TSM_LD_SWZL has not been enabled for Trans=true");
#endif
  }
};

template <typename Element, int CUBE_H, int CUBE_W, int LBO, int SBO, bool trans, int InstNum, int SwzlMode, bool Swap32>
struct PPU0015_TSM_LD_SWZL_DISPATCH;

template <typename Element, int CUBE_H, int CUBE_W, int LBO, int SBO, int InstNum, int SwzlMode, bool Swap32>
struct PPU0015_TSM_LD_SWZL_DISPATCH<Element, CUBE_H, CUBE_W, LBO, SBO, false, InstNum, SwzlMode, Swap32> {
  CUTE_HOST_DEVICE void
  operator()(void *frag_ptr, void *smem_base, int coord_w, int coord_h, int stage, int cube_in_stage)
  {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
    Element *stage_base = reinterpret_cast<Element*>(smem_base);
    stage_base += CUBE_H * CUBE_W * (cube_in_stage + stage * InstNum);
    // static constexpr int alignment = 16 / sizeof(Element);
    stage_base += coord_h * CUBE_W + coord_w;
    int tsm_add = reinterpret_cast<uintptr_t>(stage_base) / 16;
    int *vreg = reinterpret_cast<int *>(frag_ptr);
    PPU0015_TSM_LD_SWZL_IMPL<Element, false, Swap32>()(vreg, tsm_add, LBO, SBO, SwzlMode);
#else
    CUTE_INVALID_CONTROL_PATH("Support for TSM_LD_SWZL has not been enabled for PPU0015_TSM_LD_SWZL_IMPL");
#endif
  }
};


template <typename Element, int CUBE_H, int CUBE_W, int LBO, int SBO, int InstNum, int SwzlMode, bool Swap32>
struct PPU0015_TSM_LD_SWZL_DISPATCH<Element, CUBE_H, CUBE_W, LBO, SBO, true, InstNum, SwzlMode, Swap32> {
  CUTE_HOST_DEVICE void
  operator()(void *frag_ptr, void *smem_base, int coord_h, int coord_w, int stage, int cube_in_stage)
  {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
    Element *stage_base = reinterpret_cast<Element*>(smem_base);
    stage_base += CUBE_H * CUBE_W * (cube_in_stage + stage * InstNum);
    stage_base += coord_h * CUBE_W + coord_w;
    int tsm_add = reinterpret_cast<uintptr_t>(stage_base) / 16;
    int *vreg = reinterpret_cast<int *>(frag_ptr);
    PPU0015_TSM_LD_SWZL_IMPL<Element, true, Swap32>()(vreg, tsm_add, LBO, SBO, SwzlMode);
#else
    CUTE_INVALID_CONTROL_PATH("Support for TSM_LD_SWZL has not been enabled for PPU0015_TSM_LD_SWZL_IMPL");
#endif
  }
};

template <typename Element, int CUBE_H, int CUBE_W, bool Swap, bool Trans, int InstNum>
struct PPU0015_TSM_LD_SWZL {
// struct PPU0015_TSM_LD_SWZL<Element, CUBE_H, CUBE_W, Swap, Trans, InstNum> {

  static constexpr int row_stride = 8 * CUBE_W * sizeof(Element) / 16;
  static constexpr int lbo = (Swap != Trans) ? row_stride : 1;
  static constexpr int sbo = (Swap != Trans) ? 1 : row_stride;
  static constexpr int swzl_mode = CUBE_W * sizeof(Element) == 128 ? 0 : 1;
  // 32 trans only use lbo to describe swap or not
  static constexpr bool Swap32 = Swap && Trans && sizeof(Element) == 4;

  // will not transfer cube_in_stage when only one inst
  CUTE_HOST_DEVICE static void
  copy(void *frag_ptr, void *smem_base, int coord_h, int coord_w, int cube_in_stage = 0, int stage = 0)
  {
    PPU0015_TSM_LD_SWZL_DISPATCH<Element, CUBE_H, CUBE_W, lbo, sbo, Trans, InstNum, swzl_mode, Swap32>()(
      frag_ptr, smem_base, coord_h, coord_w, stage, cube_in_stage
    );

    // if (thread0()) {
    //   printf("==========\n");
    //   // printf("tsm_add: %p, val: %f, vreg_val: %f\n", tmp, float(*tmp), float(*vreg_tmp));
    //   printf("coord_h: %d, coord_w: %d, cube_in_stage: %d, stage: %d\n", coord_h, coord_w, cube_in_stage, stage);
    //   printf("smem_base: %d, lbo: %d, sbo: %d, swzl_mode: %d\n", smem_base, lbo, sbo, swzl_mode);
    // }
  }
};

template <typename Element, int CUBE_H, int CUBE_W, int LBO, int SBO, bool trans, int SmemLayoutStageStride, int SwzlMode, bool Swap32>
struct PPU0015_TSM_LD_SWZL_DISPATCH_SmemStageStride;

template <typename Element, int CUBE_H, int CUBE_W, int LBO, int SBO, int SmemLayoutStageStride, int SwzlMode, bool Swap32>
struct PPU0015_TSM_LD_SWZL_DISPATCH_SmemStageStride<Element, CUBE_H, CUBE_W, LBO, SBO, false, SmemLayoutStageStride, SwzlMode, Swap32> {
  CUTE_HOST_DEVICE void
  operator()(void *frag_ptr, void *smem_base, int coord_w, int coord_h, int stage, int cube_in_stage)
  {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
    Element *stage_base = reinterpret_cast<Element*>(smem_base);
    stage_base += CUBE_H * CUBE_W * cube_in_stage + stage * SmemLayoutStageStride;
    // static constexpr int alignment = 16 / sizeof(Element);
    stage_base += coord_h * CUBE_W + coord_w;
    int tsm_add = reinterpret_cast<uintptr_t>(stage_base) / 16;
    int *vreg = reinterpret_cast<int *>(frag_ptr);
    PPU0015_TSM_LD_SWZL_IMPL<Element, false, Swap32>()(vreg, tsm_add, LBO, SBO, SwzlMode);
#else
    CUTE_INVALID_CONTROL_PATH("Support for TSM_LD_SWZL has not been enabled for PPU0015_TSM_LD_SWZL_IMPL");
#endif
  }
};


template <typename Element, int CUBE_H, int CUBE_W, int LBO, int SBO, int SmemLayoutStageStride, int SwzlMode, bool Swap32>
struct PPU0015_TSM_LD_SWZL_DISPATCH_SmemStageStride<Element, CUBE_H, CUBE_W, LBO, SBO, true, SmemLayoutStageStride, SwzlMode, Swap32> {
  CUTE_HOST_DEVICE void
  operator()(void *frag_ptr, void *smem_base, int coord_h, int coord_w, int stage, int cube_in_stage)
  {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
    Element *stage_base = reinterpret_cast<Element*>(smem_base);
    stage_base += CUBE_H * CUBE_W * cube_in_stage + stage * SmemLayoutStageStride;
    stage_base += coord_h * CUBE_W + coord_w;
    int tsm_add = reinterpret_cast<uintptr_t>(stage_base) / 16;
    int *vreg = reinterpret_cast<int *>(frag_ptr);
    PPU0015_TSM_LD_SWZL_IMPL<Element, true, Swap32>()(vreg, tsm_add, LBO, SBO, SwzlMode);
#else
    CUTE_INVALID_CONTROL_PATH("Support for TSM_LD_SWZL has not been enabled for PPU0015_TSM_LD_SWZL_IMPL");
#endif
  }
};

template <typename Element, int CUBE_H, int CUBE_W, bool Swap, bool Trans, int SmemLayoutStageStride>
struct PPU0015_TSM_LD_SWZL_SmemStageStride {
  static constexpr int row_stride = 8 * CUBE_W * sizeof(Element) / 16;
  static constexpr int lbo = (Swap != Trans) ? row_stride : 1;
  static constexpr int sbo = (Swap != Trans) ? 1 : row_stride;
  static constexpr int swzl_mode = CUBE_W * sizeof(Element) == 128 ? 0 : 1;
  // 32 trans only use lbo to describe swap or not
  static constexpr bool Swap32 = Swap && Trans && sizeof(Element) == 4;

  // will not transfer cube_in_stage when only one inst
  CUTE_HOST_DEVICE static void
  copy(void *frag_ptr, void *smem_base, int coord_w, int coord_h, int cube_in_stage = 0, int stage = 0)
  {
    PPU0015_TSM_LD_SWZL_DISPATCH_SmemStageStride<Element, CUBE_H, CUBE_W, lbo, sbo, Trans, SmemLayoutStageStride, swzl_mode, Swap32>()(
      frag_ptr, smem_base, coord_w, coord_h, stage, cube_in_stage
    );
  }
};

} // namespace cute
