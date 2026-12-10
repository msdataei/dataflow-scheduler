//===-- FloatConversions.cpp ------------------------------------*- c++ -*-===//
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

#include "dataflow-scheduler/Dialect/KTDF/Utils/FloatConversions.h"

#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/SmallBitVector.h>
#include <llvm/ADT/SmallVectorExtras.h>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/IR/AffineMap.h>
#include <mlir/IR/Builders.h>
#include <mlir/IR/BuiltinTypes.h>

#include <cassert>

namespace {

/// Gets whether @p from and @p to are the element types of a conversion
/// between f16 and f32, in either direction.
[[nodiscard]] auto isF16F32Pair(mlir::Type from, mlir::Type to) -> bool {
  return (from.isF16() && to.isF32()) || (from.isF32() && to.isF16());
}

}  // namespace

//===----------------------------------------------------------------------===//
// scheduler::isFloatConversion
//===----------------------------------------------------------------------===//

auto scheduler::isFloatConversion(mlir::linalg::GenericOp op) -> bool {
  if (op.getNumDpsInputs() != 1 || op.getNumDpsInits() != 1 ||
      op.getNumParallelLoops() != op.getNumLoops() ||
      !llvm::all_of(op.getIndexingMapsArray(),
                    [](mlir::AffineMap map) { return map.isIdentity(); })) {
    return false;
  }

  // The body is the conversion of the input and the yield of it.
  mlir::Block& body = op.getRegion().front();
  if (!llvm::hasSingleElement(body.without_terminator())) {
    return false;
  }
  mlir::Operation& conversion = body.front();
  if (!mlir::isa<mlir::arith::ExtFOp, mlir::arith::TruncFOp>(conversion) ||
      conversion.getOperand(0) != body.getArgument(0) ||
      body.getTerminator()->getOperands() !=
          mlir::ValueRange(conversion.getResult(0))) {
    return false;
  }

  return isF16F32Pair(conversion.getOperand(0).getType(),
                      conversion.getResult(0).getType());
}

//===----------------------------------------------------------------------===//
// scheduler::getFloatConversionLanes
//===----------------------------------------------------------------------===//

auto scheduler::getFloatConversionLanes(mlir::ktdf_arch::feature::SIMD simd,
                                        mlir::MLIRContext* context)
    -> std::optional<FloatConversionLanes> {
  if (!simd) {
    return std::nullopt;
  }

  const auto narrow = mlir::Float16Type::get(context);
  const auto wide = mlir::Float32Type::get(context);
  const FloatConversionLanes lanes{
      .narrow_lanes = simd.getLanes(narrow),
      .wide_lanes = simd.getLanes(wide),
      .narrow_lanes_per_slice = simd.getLanesPerSlice(narrow),
      .wide_lanes_per_slice = simd.getLanesPerSlice(wide)};
  if (lanes.narrow_lanes <= 0 || lanes.wide_lanes <= 0 ||
      lanes.narrow_lanes_per_slice <= 0 || lanes.wide_lanes_per_slice <= 0) {
    return std::nullopt;
  }

  // Both vectors have the same slices, and each f32 vector holds part of every
  // f16 slice.
  if (lanes.narrow_lanes % lanes.narrow_lanes_per_slice != 0 ||
      lanes.wide_lanes % lanes.wide_lanes_per_slice != 0 ||
      lanes.wide_lanes / lanes.wide_lanes_per_slice != lanes.getSlices() ||
      lanes.narrow_lanes_per_slice % lanes.wide_lanes_per_slice != 0 ||
      lanes.getParts() <= 1) {
    return std::nullopt;
  }

  return lanes;
}

//===----------------------------------------------------------------------===//
// scheduler::get(Widening|Narrowing)Arrangement
//===----------------------------------------------------------------------===//

auto scheduler::getWideningArrangement(const FloatConversionLanes& lanes,
                                       int64_t width) -> ElementArrangement {
  assert(width % lanes.narrow_lanes == 0 && "width is not whole vectors");
  return {{.stride = 1, .count = lanes.wide_lanes_per_slice},
          {.stride = lanes.narrow_lanes_per_slice, .count = lanes.getSlices()},
          {.stride = lanes.wide_lanes_per_slice, .count = lanes.getParts()},
          {.stride = lanes.narrow_lanes, .count = width / lanes.narrow_lanes}};
}

auto scheduler::getNarrowingArrangement(const FloatConversionLanes& lanes,
                                        int64_t width) -> ElementArrangement {
  assert(width % lanes.narrow_lanes == 0 && "width is not whole vectors");
  return {{.stride = 1, .count = lanes.wide_lanes_per_slice},
          {.stride = lanes.wide_lanes, .count = lanes.getParts()},
          {.stride = lanes.wide_lanes_per_slice, .count = lanes.getSlices()},
          {.stride = lanes.narrow_lanes, .count = width / lanes.narrow_lanes}};
}

//===----------------------------------------------------------------------===//
// scheduler::(parseElementArrangement|getElementArrangementAttr)
//===----------------------------------------------------------------------===//

auto scheduler::parseElementArrangement(mlir::Attribute attr)
    -> std::optional<ElementArrangement> {
  auto levels = mlir::dyn_cast_if_present<mlir::ArrayAttr>(attr);
  if (!levels) {
    return std::nullopt;
  }

  ElementArrangement arrangement;
  for (const auto level_attr : levels) {
    auto level = mlir::dyn_cast<mlir::ArrayAttr>(level_attr);
    if (!level || level.size() != 2) {
      return std::nullopt;
    }
    auto stride = mlir::dyn_cast<mlir::IntegerAttr>(level[0]);
    auto count = mlir::dyn_cast<mlir::IntegerAttr>(level[1]);
    if (!stride || !count || count.getInt() <= 0) {
      return std::nullopt;
    }
    arrangement.push_back({.stride = stride.getInt(), .count = count.getInt()});
  }

  return arrangement;
}

auto scheduler::getElementArrangementAttr(
    mlir::MLIRContext* context, llvm::ArrayRef<ArrangementLevel> arrangement)
    -> mlir::ArrayAttr {
  mlir::Builder builder(context);
  return builder.getArrayAttr(llvm::map_to_vector(
      arrangement, [&](const ArrangementLevel& level) -> mlir::Attribute {
        return builder.getI64ArrayAttr({level.stride, level.count});
      }));
}

//===----------------------------------------------------------------------===//
// scheduler::getElementOrder
//===----------------------------------------------------------------------===//

auto scheduler::getElementOrder(llvm::ArrayRef<ArrangementLevel> arrangement,
                                int64_t width)
    -> std::optional<llvm::SmallVector<int64_t>> {
  int64_t positions = 1;
  for (const auto& level : arrangement) {
    // A level of more than one position is within the width, which also keeps
    // the sums below from overflowing.
    if (level.count <= 0 || positions > width / level.count ||
        (level.count > 1 && (level.stride < 0 || level.stride >= width))) {
      return std::nullopt;
    }
    positions *= level.count;
  }
  if (positions != width) {
    return std::nullopt;
  }

  // Write each position in the mixed radix of the counts, and sum the strides
  // of its digits.
  llvm::SmallVector<int64_t> order;
  order.reserve(width);
  llvm::SmallBitVector seen(width);
  for (int64_t position = 0; position < width; ++position) {
    int64_t element = 0;
    int64_t rest = position;
    for (const auto& level : arrangement) {
      element += (rest % level.count) * level.stride;
      rest /= level.count;
    }
    if (element < 0 || element >= width || seen.test(element)) {
      return std::nullopt;
    }
    seen.set(element);
    order.push_back(element);
  }

  return order;
}
