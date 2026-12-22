/***************************************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD. All rights reserved.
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
 **************************************************************************************************/

#include "cutlass_unit_test.h"

#include <algorithm>
#include <cstdint>
#include <type_traits>
#include <vector>

#include "cutlass/util/device_memory.h"
#include <cute/tensor.hpp>
#include "ppu_include.hpp"

using namespace cute;

namespace {

// Compile-time numeric contract, backward-compatibility, and Copy_Traits checks.
static_assert(PPU0015AiuCachePolicy::Default == 1, "Default cache policy must match kp1 (1)");
static_assert(PPU0015AiuCachePolicy::Streaming == 3, "Streaming cache policy must match kp3/.rt (3)");

using DefaultAiu5 = PPU0015_AIU_LOAD<Int<16 * 128 * 8>, uint8_t, false, 16, 128>;
using DefaultAiu6 = PPU0015_AIU_LOAD<Int<16 * 128 * 8>, uint8_t, false, 16, 128, true>;
using DefaultAiu7 = PPU0015_AIU_LOAD<Int<16 * 128 * 8>, uint8_t, false, 16, 128, true, PPU0015AiuCachePolicy::Default>;
using StreamAiu7  = PPU0015_AIU_LOAD<Int<16 * 128 * 8>, uint8_t, false, 16, 128, true, PPU0015AiuCachePolicy::Streaming>;

static_assert(std::is_same_v<DefaultAiu5, DefaultAiu6>, "Default Swzl must remain true");
static_assert(std::is_same_v<DefaultAiu6, DefaultAiu7>, "Default CachePolicy must remain kp1 (1)");
static_assert(!std::is_same_v<DefaultAiu7, StreamAiu7>, "Streaming CachePolicy must produce a distinct atom type");
static_assert(std::is_same_v<typename Copy_Traits<DefaultAiu7>::ThrID, Layout<_1>>, "Copy_Traits default match");
static_assert(std::is_same_v<typename Copy_Traits<StreamAiu7>::ThrID, Layout<_1>>, "Copy_Traits streaming match");

template <typename Element, bool Trans, int CUBE_H, int CUBE_W, bool Swzl, int CachePolicy, bool UseMixIterator>
__global__ void aiu_load_ppu0015_kernel(
    Element const* gmem_in,
    Element* gmem_out,
    int dim_h,
    int dim_w,
    int stride_w,
    int coord_h,
    int coord_w) {
  constexpr int kNumElems = CUBE_H * CUBE_W;
  constexpr int kBits = kNumElems * sizeof_bits<Element>::value;
  __shared__ alignas(128) Element smem[kNumElems];

  // Fill SMEM with non-zero sentinel (0xA5) to validate padz zero-fill and real copies.
  uint8_t* smem_bytes = reinterpret_cast<uint8_t*>(smem);
  for (int i = threadIdx.x; i < kNumElems * static_cast<int>(sizeof(Element)); i += blockDim.x) {
    smem_bytes[i] = 0xA5;
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    using CopyOp = PPU0015_AIU_LOAD<Int<kBits>, Element, Trans, CUBE_H, CUBE_W, Swzl, CachePolicy>;
    // make_mix_tensor maps 2D layout (d0, d1) via stride (_D1, _D0) -> coord (d1, d0),
    // whereas make_identity_tensor maps (d0, d1) -> coord (d0, d1).
    // PPU0015_AIU_LOAD<Trans=false> expects coord (coord_w, coord_h);
    // PPU0015_AIU_LOAD<Trans=true>  expects coord (coord_h, coord_w).
    constexpr bool kDim0IsH = (Trans != UseMixIterator);
    using TileShape = cute::conditional_t<
        kDim0IsH,
        Shape<Int<CUBE_H>, Int<CUBE_W>>,
        Shape<Int<CUBE_W>, Int<CUBE_H>>>;

    auto tiled_copy = make_tiled_copy(
        Copy_Atom<CopyOp, Element>{},
        Layout<Shape<_1, _1>, Stride<_1, _1>>{},
        Layout<TileShape>{});
    // For mix_iterator, leave desc_.gmem_ptr null to verify Copy_Traits reads src.data().ptr_.
    tiled_copy.desc_.init(
        UseMixIterator ? nullptr : reinterpret_cast<uint8_t const*>(gmem_in),
        dim_h, dim_w, stride_w);

    auto thr_copy = tiled_copy.get_slice(0);
    Tensor s_tile = make_tensor(make_smem_ptr(smem), make_layout(TileShape{}));
    Tensor tDs = thr_copy.partition_D(s_tile);

    auto full_shape = make_shape(
        kDim0IsH ? (coord_h + CUBE_H) : (coord_w + CUBE_W),
        kDim0IsH ? (coord_w + CUBE_W) : (coord_h + CUBE_H));
    auto tile_coord = make_coord(
        kDim0IsH ? (coord_h / CUBE_H) : (coord_w / CUBE_W),
        kDim0IsH ? (coord_w / CUBE_W) : (coord_h / CUBE_H));

    if constexpr (UseMixIterator) {
      auto g_full = make_mix_tensor(make_gmem_ptr(gmem_in), make_layout(full_shape));
      auto g_coord = local_tile(g_full, TileShape{}, tile_coord);
      Tensor tSg = thr_copy.partition_S(g_coord);
      cute::copy(tiled_copy, tSg, tDs);
    } else {
      auto g_id = make_identity_tensor(full_shape);
      auto g_coord = local_tile(g_id, TileShape{}, tile_coord);
      Tensor tSg = thr_copy.partition_S(g_coord);
      cute::copy(tiled_copy, tSg, tDs);
    }
    cute::cp_async_fence();
    cute::cp_async_wait<0>();
  }
  __syncthreads();

  for (int i = threadIdx.x; i < kNumElems; i += blockDim.x) {
    gmem_out[i] = smem[i];
  }
}

template <typename Element, bool Trans, int CUBE_H, int CUBE_W, bool Swzl, bool UseMixIterator>
void run_and_verify_case(int dim_h, int dim_w, int stride_w, int coord_h, int coord_w) {
  constexpr int kNumElems = CUBE_H * CUBE_W;
  int const total_in = dim_h * stride_w;

  // Give each tile quadrant a distinct value distribution (and exclude 0 / 0xA5 sentinel)
  // so swizzled multiset checks catch no-ops, wrong tile origin (0,0), and reversed coords.
  std::vector<Element> h_in(total_in);
  for (int r = 0; r < dim_h; ++r) {
    for (int c = 0; c < stride_w; ++c) {
      int const tile_id = (r / CUBE_H) * 2 + (c / CUBE_W);
      uint32_t v;
      if constexpr (sizeof(Element) == 1) {
        // Partition uint8 range into disjoint non-zero, non-0xA5 bands per tile quadrant.
        v = static_cast<uint32_t>(1 + tile_id * 50 + ((r * 7 + c * 3) % 45));
        if (v == 0xA5u) v = 0xA6u;
      } else {
        v = static_cast<uint32_t>(tile_id * 4096 + r * 131 + c * 17 + 7);
        if ((v & 0xFFu) == 0xA5u) v ^= 1u;
      }
      h_in[r * stride_w + c] = static_cast<Element>(v);
    }
  }

  std::vector<Element> expected(kNumElems);
  for (int r = 0; r < CUBE_H; ++r) {
    for (int c = 0; c < CUBE_W; ++c) {
      int gr = coord_h + r;
      int gc = coord_w + c;
      expected[r * CUBE_W + c] = (gr < dim_h && gc < dim_w) ? h_in[gr * stride_w + gc] : Element(0);
    }
  }

  cutlass::DeviceAllocation<Element> d_in(total_in);
  cutlass::DeviceAllocation<Element> d_out_kp1(kNumElems);
  cutlass::DeviceAllocation<Element> d_out_kp3(kNumElems);
  d_in.copy_from_host(h_in.data());

  aiu_load_ppu0015_kernel<Element, Trans, CUBE_H, CUBE_W, Swzl, PPU0015AiuCachePolicy::Default, UseMixIterator>
      <<<1, 32>>>(d_in.get(), d_out_kp1.get(), dim_h, dim_w, stride_w, coord_h, coord_w);
  ASSERT_EQ(hggcGetLastError(), hggcSuccess);
  ASSERT_EQ(hggcDeviceSynchronize(), hggcSuccess);

  aiu_load_ppu0015_kernel<Element, Trans, CUBE_H, CUBE_W, Swzl, PPU0015AiuCachePolicy::Streaming, UseMixIterator>
      <<<1, 32>>>(d_in.get(), d_out_kp3.get(), dim_h, dim_w, stride_w, coord_h, coord_w);
  ASSERT_EQ(hggcGetLastError(), hggcSuccess);
  ASSERT_EQ(hggcDeviceSynchronize(), hggcSuccess);

  std::vector<Element> h_kp1(kNumElems), h_kp3(kNumElems);
  d_out_kp1.copy_to_host(h_kp1.data());
  d_out_kp3.copy_to_host(h_kp3.data());

  // Both policies must produce bit-identical SMEM contents.
  for (int i = 0; i < kNumElems; ++i) {
    ASSERT_EQ(h_kp3[i], h_kp1[i]) << "kp3 vs kp1 mismatch at index " << i;
  }

  if constexpr (!Swzl) {
    // Exact element-by-element verification including padz OOB zero-fill.
    for (int i = 0; i < kNumElems; ++i) {
      ASSERT_EQ(h_kp1[i], expected[i]) << "linear kp1 mismatch at flat index " << i;
    }
  } else {
    // Hardware swizzling is a permutation of the tile elements: compare sorted multisets
    // against the expected tile (proves real copy, right tile origin, and right coord order).
    std::vector<Element> got_sorted = h_kp1;
    std::vector<Element> exp_sorted = expected;
    std::sort(got_sorted.begin(), got_sorted.end());
    std::sort(exp_sorted.begin(), exp_sorted.end());
    ASSERT_EQ(got_sorted, exp_sorted) << "swizzled tile multiset mismatch against expected input tile";
  }
}

}  // namespace

TEST(PPU0015_CuTe_PPU, Aiu_Load_CachePolicy_Linear_B8_B16_B32) {
  // Include strided GMEM, non-zero tile coords, and padz OOB tail on both dims.
  run_and_verify_case<uint8_t,  false, 16, 128, false, false>(28, 224, 256, 16, 128);
  run_and_verify_case<uint8_t,  true,  16, 128, false, true >(28, 224, 256, 16, 128);
  run_and_verify_case<uint16_t, false, 16,  64, false, true >(28, 112, 128, 16,  64);
  run_and_verify_case<uint16_t, true,  16,  64, false, false>(28, 112, 128, 16,  64);
  run_and_verify_case<uint32_t, false, 16,  32, false, false>(28,  56,  64, 16,  32);
  run_and_verify_case<uint32_t, true,  16,  32, false, true >(28,  56,  64, 16,  32);
}

TEST(PPU0015_CuTe_PPU, Aiu_Load_CachePolicy_Swzl_B8_B16_B32) {
  // Cover both swzl_mode=0 (128B tile width) and swzl_mode=1 (64B tile width),
  // using asymmetric tile coords (coord_h != coord_w) where possible to catch coord swaps.
  run_and_verify_case<uint8_t,  false, 16, 128, true, false>(32, 256, 256, 16, 128);
  run_and_verify_case<uint8_t,  true,  16,  64, true, true >(32, 128, 128, 16,  64);
  run_and_verify_case<uint16_t, false, 16,  64, true, true >(32, 128, 128, 16,  64);
  run_and_verify_case<uint16_t, true,  16,  32, true, false>(32,  64,  64, 16,  32);
  run_and_verify_case<uint32_t, false, 16,  32, true, false>(32,  64,  64, 16,  32);
  run_and_verify_case<uint32_t, true,  16,  16, true, true >(48,  32,  32, 32,  16);
}
