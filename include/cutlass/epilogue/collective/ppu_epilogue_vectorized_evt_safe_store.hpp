/***************************************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD. All rights reserved. 
 * Copyright (c) 2023 - 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

/*! \file
  \brief PPU EVT epilogue with bounds-checked and alignment-checked D stores.
*/

#pragma once

#include "cutlass/epilogue/collective/ppu_epilogue_vectorized_evt.hpp"

/////////////////////////////////////////////////////////////////////////////////////////////////

namespace cutlass {
namespace epilogue {
namespace collective {

/////////////////////////////////////////////////////////////////////////////////////////////////

namespace detail {

template <class, class, class CopyAtom>
struct PpuCheckedDStore {
  static constexpr int kAlignmentD = PpuEvtCopyAlignment<CopyAtom>::value;
  static_assert(kAlignmentD > 0, "Safe store output copy alignment must be positive.");

protected:
  template <int FragmentSize, class, class>
  CUTLASS_DEVICE static void validate() {
    static_assert(FragmentSize > 0, "Safe store output fragment must be nonempty.");
    static_assert(kAlignmentD % FragmentSize == 0 || FragmentSize % kAlignmentD == 0,
                  "Safe store fragment and copy alignment must be divisible.");
  }

  template <int FragmentSize, class Src, class Dst, class Coords, class Residue>
  CUTLASS_DEVICE static void store(Src const& src, Dst dst, Coords const& coords, Residue const& residue) {
    constexpr int StoreAlignment = kAlignmentD > FragmentSize ? kAlignmentD : FragmentSize;
    constexpr int VectorBytes = sizeof(typename CopyAtom::ValType) * StoreAlignment;
    bool vector_safe = reinterpret_cast<uintptr_t>(&dst(0)) % VectorBytes == 0;
    // The shared epilogue already checked the first element before running EVT.
    CUTLASS_PRAGMA_UNROLL
    for (int v = 1; v < FragmentSize; ++v) {
      vector_safe = vector_safe && cute::elem_less(coords(v), residue);
    }
    if (vector_safe) {
      cute::copy(CopyAtom{}, src, dst);
    } else {
      dst(0) = src(0);
      CUTLASS_PRAGMA_UNROLL
      for (int v = 1; v < FragmentSize; ++v) {
        if (cute::elem_less(coords(v), residue)) {
          dst(v) = src(v);
        }
      }
    }
  }
};

} // namespace detail

template <
  class StrideC_,
  class StrideD_,
  class FusionCallbacks_,
  class SmemLayout_,
  class CopyAtomR2S_,
  class TiledCopyS2R_,
  class CopyAtomR2G_,
  class EpilogueScheduleType_,
  class CopyAtomG2R_ = CopyAtomR2G_
>
class EpilogueEvtSafeStore : public detail::PpuEpilogueEvtImpl<
    detail::PpuCheckedDStore, StrideC_, StrideD_, FusionCallbacks_, SmemLayout_,
    CopyAtomR2S_, TiledCopyS2R_, CopyAtomR2G_, EpilogueScheduleType_, CopyAtomG2R_> {
  using Base = detail::PpuEpilogueEvtImpl<
      detail::PpuCheckedDStore, StrideC_, StrideD_, FusionCallbacks_, SmemLayout_,
      CopyAtomR2S_, TiledCopyS2R_, CopyAtomR2G_, EpilogueScheduleType_, CopyAtomG2R_>;
public:
  using Base::Base;
};

/////////////////////////////////////////////////////////////////////////////////////////////////

} // namespace collective
} // namespace epilogue
} // namespace cutlass

/////////////////////////////////////////////////////////////////////////////////////////////////
