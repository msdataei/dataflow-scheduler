//===-- FloatConversions.h --------------------------------------*- c++ -*-===//
//
// Part of the Dataflow Scheduler project.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===----------------------------------------------------------------------===//
//
// Conversions between f16 and f32, and the element arrangements of the views
// they load from and store to.
//
// The compute unit converts within each slice of a vector. Of every slice of
// S_n f16 lanes, f32 vector h holds the S_w lanes S_w·h .. S_w·h + S_w - 1, for
// h = 0 .. K - 1 with K = S_n / S_w. So one f16 vector of V_n lanes becomes K
// f32 vectors of V_w = V_n / K lanes, or K of them become one, and the f32
// elements are not in the order of the f16 ones.
//
// A view declares the order of the elements in its innermost dim with the
// element arrangement attribute: a list of (logical stride, count) pairs,
// fastest first. Physical position q, written in the mixed radix of the counts
// as digits d_0, d_1, .., holds the logical element sum(d_j · stride_j). A view
// without one is sequential.
//
// Converting f16 to f32 and storing the K vectors one after the other gives
// the 16→32 arrangement (1, S_w) (S_n, G) (S_w, K) (V_n, W / V_n) of an
// innermost dim of W elements, with G slices per vector. Its inverse is the
// 32→16 arrangement (1, S_w) (V_w, K) (S_w, G) (V_n, W / V_n). A conversion
// is correct when the f32 view is in the 16→32 arrangement and the f16 one is
// sequential, or the f16 view is in the 32→16 arrangement and the f32 one is
// sequential, in either direction. When neither view of a conversion declares
// an arrangement, the first is assumed.
//
//===----------------------------------------------------------------------===//

#ifndef DATAFLOW_SCHEDULER_DIALECT_KTDF_UTILS_FLOATCONVERSIONS_H_
#define DATAFLOW_SCHEDULER_DIALECT_KTDF_UTILS_FLOATCONVERSIONS_H_

#include <llvm/ADT/ArrayRef.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/ADT/StringRef.h>
#include <mlir/Dialect/Linalg/IR/Linalg.h>
#include <mlir/IR/Attributes.h>
#include <mlir/IR/BuiltinAttributes.h>
#include <mlir/IR/MLIRContext.h>

#include <cstdint>
#include <optional>

#include "dataflow-scheduler/Dialect/KTDFArch/KTDFArchIntrinsics.h"

namespace scheduler {

/// Name of the attribute of a `ktdp.construct_memory_view` that declares the
/// element arrangement of its innermost dim.
inline constexpr llvm::StringLiteral kElementArrangementAttrName =
    "dataflow_scheduler.element_arrangement";

/// One level of an element arrangement: @c count physical positions in a row
/// that hold logical elements @c stride apart.
struct ArrangementLevel {
  int64_t stride;
  int64_t count;

  friend auto operator==(const ArrangementLevel& lhs,
                         const ArrangementLevel& rhs) -> bool {
    return lhs.stride == rhs.stride && lhs.count == rhs.count;
  }
};

/// The levels of an element arrangement, fastest first.
using ElementArrangement = llvm::SmallVector<ArrangementLevel, 4>;

/// The lanes the compute unit converts between f16 and f32 with.
struct FloatConversionLanes {
  /// Lanes of an f16 vector (V_n).
  int64_t narrow_lanes;
  /// Lanes of an f32 vector (V_w).
  int64_t wide_lanes;
  /// Lanes of an f16 slice (S_n).
  int64_t narrow_lanes_per_slice;
  /// Lanes of an f32 slice (S_w).
  int64_t wide_lanes_per_slice;

  /// Gets the number of slices of a vector (G).
  [[nodiscard]] auto getSlices() const -> int64_t {
    return narrow_lanes / narrow_lanes_per_slice;
  }
  /// Gets the number of f32 vectors one f16 vector converts to (K).
  [[nodiscard]] auto getParts() const -> int64_t {
    return narrow_lanes / wide_lanes;
  }
};

/// Gets whether @p op converts between f16 and f32 and does nothing else: it
/// has one input, one output, identity maps and only parallel loops, and its
/// body yields an `arith.extf` from f16 to f32, or an `arith.truncf` from f32
/// to f16, of its input.
[[nodiscard]] auto isFloatConversion(mlir::linalg::GenericOp op) -> bool;

/// Gets the lanes @p simd converts between f16 and f32 with.
///
/// @returns  The lanes, or `std::nullopt` unless @p simd declares lanes and
///           lanes per slice for both types, with as many slices in an f32
///           vector as in an f16 one, and more than one f32 vector per f16
///           one.
[[nodiscard]] auto getFloatConversionLanes(mlir::ktdf_arch::feature::SIMD simd,
                                           mlir::MLIRContext* context)
    -> std::optional<FloatConversionLanes>;

/// Gets the 16→32 arrangement of an innermost dim of @p width elements.
///
/// @pre  @p width is a multiple of the lanes of an f16 vector.
[[nodiscard]] auto getWideningArrangement(const FloatConversionLanes& lanes,
                                          int64_t width) -> ElementArrangement;

/// Gets the 32→16 arrangement of an innermost dim of @p width elements.
///
/// @pre  @p width is a multiple of the lanes of an f16 vector.
[[nodiscard]] auto getNarrowingArrangement(const FloatConversionLanes& lanes,
                                           int64_t width) -> ElementArrangement;

/// Parses the value of an element arrangement attribute.
///
/// @returns  The arrangement, or `std::nullopt` unless @p attr is a list of
///           [stride, count] pairs of integers with positive counts.
[[nodiscard]] auto parseElementArrangement(mlir::Attribute attr)
    -> std::optional<ElementArrangement>;

/// Gets the value of an element arrangement attribute for @p arrangement .
[[nodiscard]] auto getElementArrangementAttr(
    mlir::MLIRContext* context, llvm::ArrayRef<ArrangementLevel> arrangement)
    -> mlir::ArrayAttr;

/// Gets the logical element at each physical position of an innermost dim of
/// @p width elements in @p arrangement .
///
/// @returns  The logical elements, or `std::nullopt` unless @p arrangement
///           puts each of the @p width elements at exactly one position.
[[nodiscard]] auto getElementOrder(llvm::ArrayRef<ArrangementLevel> arrangement,
                                   int64_t width)
    -> std::optional<llvm::SmallVector<int64_t>>;

}  // namespace scheduler

#endif  // DATAFLOW_SCHEDULER_DIALECT_KTDF_UTILS_FLOATCONVERSIONS_H_
