//===-- SplitFloatConversions.cpp -------------------------------*- c++ -*-===//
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
// Splits each tile of a conversion between f16 and f32 into the f32 vectors
// the compute unit converts one f16 vector into, or from.
//
// Widening, for a tile of 64 f16 lanes with 8 f16 and 4 f32 lanes per slice:
//
//   %x  = ktdp_lowering.load %in[%r, %c] [1, 64] [1, 1] -> tensor<1x64xf16>
//   %x3 = (reshapes of %x) : tensor<8x2x4xf16>
//   %yh = linalg.generic ins(%x3) outs(.. : tensor<8x1x4xf32>)    // part h
//   %sh = (reshapes of %yh) : tensor<1x32xf32>
//   ktdp_lowering.store %sh into %out[%r, %c + 32·h] [1, 32] [1, 1]
//
// Narrowing loads part h from %in[%r, %c + 32·h], reshapes each to
// tensor<8x1x4xf32>, and converts all of them into one tensor<8x2x4xf16>,
// whose element (g, h, i) is element (g, 0, i) of part h.
//
//===----------------------------------------------------------------------===//

#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/ADT/SmallVectorExtras.h>
#include <llvm/Support/Casting.h>
#include <llvm/Support/DebugLog.h>
#include <llvm/Support/LogicalResult.h>
#include <mlir/Dialect/Affine/IR/AffineOps.h>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/Linalg/IR/Linalg.h>
#include <mlir/Dialect/MemRef/IR/MemRef.h>
#include <mlir/Dialect/SCF/IR/SCF.h>
#include <mlir/Dialect/Tensor/IR/Tensor.h>
#include <mlir/Dialect/Utils/ReshapeOpsUtils.h>
#include <mlir/Dialect/Utils/StaticValueUtils.h>
#include <mlir/IR/AffineExpr.h>
#include <mlir/IR/AffineMap.h>
#include <mlir/IR/Builders.h>
#include <mlir/IR/BuiltinTypes.h>
#include <mlir/IR/Operation.h>
#include <mlir/IR/PatternMatch.h>
#include <mlir/IR/Value.h>
#include <mlir/Pass/Pass.h>

#include <cstdint>
#include <numeric>
#include <optional>

#include "dataflow-scheduler/Conversion/frontend/KTIRToScheduleIR/Passes.h"  // IWYU pragma: keep
#include "dataflow-scheduler/Dialect/KTDF/Utils/FloatConversions.h"
#include "dataflow-scheduler/Dialect/KTDFArch/Analysis/DeviceManager.h"
#include "dataflow-scheduler/Dialect/KTDFArch/Analysis/Mapping.h"
#include "dataflow-scheduler/Dialect/KTDFArch/KTDFArch.h"
#include "dataflow-scheduler/Dialect/KTDFArch/KTDFArchIntrinsics.h"
#include "dataflow-scheduler/Dialect/KTDPLowering/KTDPLowering.h"

#define PASS_NAME "ktir-split-float-conversions"
#define DEBUG_TYPE PASS_NAME

static llvm::cl::opt<bool> disable_this_pass(
    "disable-" PASS_NAME,
    llvm::cl::desc("Disable KTIR Split Float Conversions pass"),
    llvm::cl::init(false));

using namespace scheduler;

namespace scheduler {
#define GEN_PASS_DEF_SPLITFLOATCONVERSIONSPASS
#include "dataflow-scheduler/Conversion/frontend/KTIRToScheduleIR/Passes.h.inc"
}  // namespace scheduler

namespace {

/// Gets the element type of @p value , a tensor.
[[nodiscard]] auto getElementType(mlir::Value value) -> mlir::Type {
  return llvm::cast<mlir::ShapedType>(value.getType()).getElementType();
}

//===----------------------------------------------------------------------===//
// Alignment
//===----------------------------------------------------------------------===//

[[nodiscard]] auto getKnownDivisor(mlir::Value value, int64_t modulus)
    -> int64_t;

/// Gets the greatest divisor of @p modulus that @p expr , applied to
/// @p operands , is known to be a multiple of.
[[nodiscard]] auto getKnownDivisor(mlir::AffineExpr expr,
                                   mlir::ValueRange operands, unsigned num_dims,
                                   int64_t modulus) -> int64_t {
  if (auto constant = llvm::dyn_cast<mlir::AffineConstantExpr>(expr)) {
    return std::gcd(constant.getValue(), modulus);
  }
  if (auto dim = llvm::dyn_cast<mlir::AffineDimExpr>(expr)) {
    return getKnownDivisor(operands[dim.getPosition()], modulus);
  }
  if (auto symbol = llvm::dyn_cast<mlir::AffineSymbolExpr>(expr)) {
    return getKnownDivisor(operands[num_dims + symbol.getPosition()], modulus);
  }

  auto binary = llvm::cast<mlir::AffineBinaryOpExpr>(expr);
  const auto lhs =
      getKnownDivisor(binary.getLHS(), operands, num_dims, modulus);
  const auto rhs =
      getKnownDivisor(binary.getRHS(), operands, num_dims, modulus);
  switch (expr.getKind()) {
    case mlir::AffineExprKind::Add:
      return std::gcd(lhs, rhs);
    case mlir::AffineExprKind::Mul:
      return std::gcd(lhs * rhs, modulus);
    default:
      return 1;
  }
}

/// Gets the greatest divisor of @p modulus that @p value is known to be a
/// multiple of: @p modulus when it is one, 1 when nothing is known.
[[nodiscard]] auto getKnownDivisor(mlir::Value value, int64_t modulus)
    -> int64_t {
  if (const auto constant = mlir::getConstantIntValue(value)) {
    return std::gcd(*constant, modulus);
  }

  // An induction variable steps from its lower bound.
  if (auto arg = llvm::dyn_cast<mlir::BlockArgument>(value)) {
    auto loop = llvm::dyn_cast<mlir::scf::ForOp>(arg.getOwner()->getParentOp());
    if (!loop || arg != loop.getInductionVar()) {
      return 1;
    }
    return std::gcd(getKnownDivisor(loop.getLowerBound(), modulus),
                    getKnownDivisor(loop.getStep(), modulus));
  }

  auto* const op = value.getDefiningOp();
  if (mlir::isa<mlir::arith::AddIOp, mlir::arith::SubIOp>(op)) {
    return std::gcd(getKnownDivisor(op->getOperand(0), modulus),
                    getKnownDivisor(op->getOperand(1), modulus));
  }
  if (mlir::isa<mlir::arith::MulIOp>(op)) {
    return std::gcd(getKnownDivisor(op->getOperand(0), modulus) *
                        getKnownDivisor(op->getOperand(1), modulus),
                    modulus);
  }
  if (auto apply = llvm::dyn_cast<mlir::affine::AffineApplyOp>(op)) {
    const auto map = apply.getAffineMap();
    return getKnownDivisor(map.getResult(0), apply.getMapOperands(),
                           map.getNumDims(), modulus);
  }
  return 1;
}

/// @copydoc getKnownDivisor(mlir::Value, int64_t)
[[nodiscard]] auto getKnownDivisor(mlir::OpFoldResult value, int64_t modulus)
    -> int64_t {
  if (auto attr = llvm::dyn_cast<mlir::Attribute>(value)) {
    return std::gcd(llvm::cast<mlir::IntegerAttr>(attr).getInt(), modulus);
  }
  return getKnownDivisor(llvm::cast<mlir::Value>(value), modulus);
}

/// Gets the strides and offset of @p memref , if it has a strided layout.
[[nodiscard]] auto getStridesAndOffset(mlir::Value memref)
    -> std::optional<std::pair<llvm::SmallVector<int64_t>, int64_t>> {
  std::pair<llvm::SmallVector<int64_t>, int64_t> layout;
  if (mlir::failed(llvm::cast<mlir::MemRefType>(memref.getType())
                       .getStridesAndOffset(layout.first, layout.second))) {
    return std::nullopt;
  }
  return layout;
}

/// Checks that a tile at @p offsets of @p memref starts at a multiple of
/// @p modulus elements from the origin of the view @p memref is derived from,
/// and that the outer strides of that view are multiples of @p modulus .
///
/// Then the tile starts at a multiple of @p modulus in the innermost dim of
/// the view.
[[nodiscard]] auto isAligned(mlir::Value memref,
                             llvm::ArrayRef<mlir::OpFoldResult> offsets,
                             int64_t modulus) -> bool {
  // The tile within its memref.
  const auto layout = getStridesAndOffset(memref);
  if (!layout) {
    return false;
  }
  int64_t divisor = modulus;
  for (const auto [index, stride] : llvm::zip_equal(offsets, layout->first)) {
    if (mlir::ShapedType::isDynamic(stride)) {
      return false;
    }
    divisor = std::gcd(
        divisor, std::gcd(getKnownDivisor(index, modulus) * stride, modulus));
  }

  // The memref within its view. A reinterpret cast sets its offset from the
  // origin of the buffer, so whatever its source is offset by is replaced.
  bool from_origin = false;
  while (auto* const op = memref.getDefiningOp()) {
    if (auto cast = llvm::dyn_cast<mlir::memref::ReinterpretCastOp>(op)) {
      if (!from_origin) {
        divisor = std::gcd(
            divisor, getKnownDivisor(cast.getMixedOffsets().front(), modulus));
        from_origin = true;
      }
      memref = cast.getSource();
    } else if (auto cast =
                   llvm::dyn_cast<mlir::memref::MemorySpaceCastOp>(op)) {
      memref = cast.getSource();
    } else if (auto subview = llvm::dyn_cast<mlir::memref::SubViewOp>(op)) {
      if (!from_origin) {
        const auto source_layout = getStridesAndOffset(subview.getSource());
        if (!source_layout) {
          return false;
        }
        for (const auto [index, stride] :
             llvm::zip_equal(subview.getMixedOffsets(), source_layout->first)) {
          if (mlir::ShapedType::isDynamic(stride)) {
            return false;
          }
          divisor = std::gcd(
              divisor,
              std::gcd(getKnownDivisor(index, modulus) * stride, modulus));
        }
      }
      memref = subview.getSource();
    } else {
      break;
    }
  }

  // The view itself.
  const auto view_layout = getStridesAndOffset(memref);
  if (!view_layout) {
    return false;
  }
  const auto& [view_strides, view_offset] = *view_layout;
  if (!from_origin) {
    if (mlir::ShapedType::isDynamic(view_offset)) {
      return false;
    }
    divisor = std::gcd(divisor, std::gcd(view_offset, modulus));
  }
  if (view_strides.empty() || view_strides.back() != 1 ||
      !llvm::all_of(llvm::drop_end(view_strides), [&](int64_t stride) {
        return !mlir::ShapedType::isDynamic(stride) && stride % modulus == 0;
      })) {
    return false;
  }
  return divisor == modulus;
}

//===----------------------------------------------------------------------===//
// Splitting
//===----------------------------------------------------------------------===//

/// Gets whether @p op reshapes a tensor.
[[nodiscard]] auto isReshape(mlir::Operation* op) -> bool {
  return mlir::isa<mlir::tensor::CollapseShapeOp, mlir::tensor::ExpandShapeOp>(
      op);
}

/// Reshapes @p value to @p type , which has as many elements, through the
/// vector of all of them.
[[nodiscard]] auto reshape(mlir::OpBuilder& builder, mlir::Location loc,
                           mlir::Value value, mlir::RankedTensorType type)
    -> mlir::Value {
  const auto source_type = mlir::cast<mlir::RankedTensorType>(value.getType());
  if (source_type == type) {
    return value;
  }
  auto all_dims = [](int64_t rank) {
    return llvm::SmallVector<mlir::ReassociationIndices>{
        llvm::to_vector(llvm::seq<int64_t>(0, rank))};
  };
  if (source_type.getRank() > 1) {
    value = mlir::tensor::CollapseShapeOp::create(
        builder, loc, value, all_dims(source_type.getRank()));
  }
  if (type.getRank() > 1) {
    value = mlir::tensor::ExpandShapeOp::create(builder, loc, type, value,
                                                all_dims(type.getRank()));
  }
  return value;
}

/// Gets @p values with its last element replaced by @p last .
template <class T>
[[nodiscard]] auto withLast(llvm::ArrayRef<T> values, T last)
    -> llvm::SmallVector<T> {
  llvm::SmallVector<T> result(values);
  result.back() = last;
  return result;
}

/// Builds the split form of one tile of a conversion.
///
/// The conversion is elementwise, and a reshape keeps the order of the
/// elements, so whatever reshapes are between the conversion and its load or
/// stores, the tile is the f16 vector they access. The split form converts it
/// as [slices, parts, lanes], and reshapes each part to its access.
class ConversionSplitter {
 public:
  ConversionSplitter(mlir::linalg::GenericOp conversion,
                     const FloatConversionLanes& lanes)
      : conversion_(conversion), lanes_(lanes) {}

  /// Finds the load and stores of the conversion and checks that they access
  /// one f16 vector each, at a block of the element arrangement.
  [[nodiscard]] auto match() -> mlir::LogicalResult;

  /// Splits a widening conversion.
  void splitWidening(mlir::RewriterBase& rewriter);
  /// Splits a narrowing conversion.
  void splitNarrowing(mlir::RewriterBase& rewriter);

 private:
  /// Checks that @p access reads or writes one f16 vector of @p memref at a
  /// block of the element arrangement.
  [[nodiscard]] auto checkAccess(mlir::Operation* access, mlir::Value memref,
                                 mlir::OffsetSizeAndStrideOpInterface slice)
      -> mlir::LogicalResult;

  /// Gets the type of the tile as [slices, @p parts , lanes].
  [[nodiscard]] auto getExpandedType(int64_t parts, mlir::Type element)
      -> mlir::RankedTensorType {
    return mlir::RankedTensorType::get(
        {lanes_.getSlices(), parts, lanes_.wide_lanes_per_slice}, element);
  }

  /// Gets the map of the expanded tile that reads part @p part of it.
  [[nodiscard]] auto getPartMap(int64_t part) -> mlir::AffineMap {
    auto* const context = conversion_.getContext();
    return mlir::AffineMap::get(3, 0,
                                {mlir::getAffineDimExpr(0, context),
                                 mlir::getAffineConstantExpr(part, context),
                                 mlir::getAffineDimExpr(2, context)},
                                context);
  }

  /// Gets the offsets of part @p part of an access at @p offsets .
  [[nodiscard]] auto getPartOffsets(mlir::OpBuilder& builder,
                                    llvm::ArrayRef<mlir::OpFoldResult> offsets,
                                    int64_t part)
      -> llvm::SmallVector<mlir::OpFoldResult> {
    llvm::SmallVector<mlir::OpFoldResult> part_offsets(offsets);
    if (part != 0) {
      const auto shift = builder.getAffineDimExpr(0) + part * lanes_.wide_lanes;
      part_offsets.back() = mlir::affine::makeComposedFoldedAffineApply(
          builder, conversion_.getLoc(), shift, {offsets.back()});
    }
    return part_offsets;
  }

  /// Gets the sizes of one part of an access of @p sizes .
  [[nodiscard]] auto getPartSizes(llvm::ArrayRef<mlir::OpFoldResult> sizes)
      -> llvm::SmallVector<mlir::OpFoldResult> {
    mlir::Builder builder(conversion_.getContext());
    return withLast(
        sizes, mlir::OpFoldResult(builder.getIndexAttr(lanes_.wide_lanes)));
  }

  /// Gets the type of one part of an access of type @p type .
  [[nodiscard]] auto getPartType(mlir::Type type) -> mlir::RankedTensorType {
    const auto tensor = mlir::cast<mlir::RankedTensorType>(type);
    return mlir::RankedTensorType::get(
        withLast(tensor.getShape(), lanes_.wide_lanes),
        tensor.getElementType());
  }

  /// Creates a 'linalg.generic' like the conversion, with its attributes.
  [[nodiscard]] auto createGeneric(
      mlir::OpBuilder& builder, mlir::ValueRange inputs,
      mlir::RankedTensorType result_type,
      llvm::ArrayRef<mlir::AffineMap> input_maps,
      llvm::function_ref<void(mlir::OpBuilder&, mlir::Location,
                              mlir::ValueRange)> body)
      -> mlir::linalg::GenericOp;

  /// Erases the conversion and the reshapes and init only it used.
  void eraseConversion(mlir::RewriterBase& rewriter);

  mlir::linalg::GenericOp conversion_;
  FloatConversionLanes lanes_;
  mlir::ktdp_lowering::LoadOp load_;
  llvm::SmallVector<mlir::ktdp_lowering::StoreOp> stores_;
  /// The reshapes from the result to the stores, producers first.
  llvm::SmallVector<mlir::Operation*> result_reshapes_;
};

auto ConversionSplitter::checkAccess(mlir::Operation* access,
                                     mlir::Value memref,
                                     mlir::OffsetSizeAndStrideOpInterface slice)
    -> mlir::LogicalResult {
  const auto sizes = mlir::getConstantIntValues(slice.getMixedSizes());
  if (!sizes || sizes->back() != lanes_.narrow_lanes ||
      !llvm::all_of(llvm::drop_end(*sizes),
                    [](int64_t size) { return size == 1; }) ||
      !llvm::all_of(slice.getMixedStrides(), mlir::isOneInteger)) {
    return access->emitError()
           << "expected the access of a conversion between f16 and f32 to be "
              "one f16 vector of "
           << lanes_.narrow_lanes << " lanes in the innermost dim";
  }
  if (!isAligned(memref, slice.getMixedOffsets(), lanes_.narrow_lanes)) {
    return access->emitError()
           << "expected the access of a conversion between f16 and f32 to "
              "start at a multiple of "
           << lanes_.narrow_lanes
           << " elements in the innermost dim of its view, in a view whose "
              "outer strides are multiples of it";
  }
  return mlir::success();
}

auto ConversionSplitter::match() -> mlir::LogicalResult {
  // The load, through reshapes.
  auto input = conversion_.getDpsInputs().front();
  while (auto* const producer = input.getDefiningOp()) {
    if (!isReshape(producer)) {
      break;
    }
    input = producer->getOperand(0);
  }
  load_ = input.getDefiningOp<mlir::ktdp_lowering::LoadOp>();
  if (!load_ || !mlir::isa<mlir::MemRefType>(load_.getSource().getType())) {
    return conversion_.emitError(
        "expected a conversion between f16 and f32 of a tensor "
        "ktdp_lowering.load loads from a memref");
  }

  // The stores, through reshapes.
  llvm::SmallVector<mlir::Value> worklist{conversion_->getResult(0)};
  while (!worklist.empty()) {
    for (auto* const user : worklist.pop_back_val().getUsers()) {
      if (isReshape(user)) {
        result_reshapes_.push_back(user);
        worklist.push_back(user->getResult(0));
        continue;
      }
      auto store = mlir::dyn_cast<mlir::ktdp_lowering::StoreOp>(user);
      if (!store || !mlir::isa<mlir::MemRefType>(store.getDest().getType())) {
        return conversion_.emitError(
            "expected a conversion between f16 and f32 whose result only "
            "ktdp_lowering.store stores to a memref");
      }
      stores_.push_back(store);
    }
  }

  if (mlir::failed(checkAccess(load_, load_.getSource(), load_))) {
    return mlir::failure();
  }
  for (auto store : stores_) {
    if (mlir::failed(checkAccess(store, store.getDest(), store))) {
      return mlir::failure();
    }
  }
  return mlir::success();
}

auto ConversionSplitter::createGeneric(
    mlir::OpBuilder& builder, mlir::ValueRange inputs,
    mlir::RankedTensorType result_type,
    llvm::ArrayRef<mlir::AffineMap> input_maps,
    llvm::function_ref<void(mlir::OpBuilder&, mlir::Location, mlir::ValueRange)>
        body) -> mlir::linalg::GenericOp {
  const auto loc = conversion_.getLoc();
  auto init = mlir::tensor::EmptyOp::create(
      builder, loc, result_type.getShape(), result_type.getElementType());

  llvm::SmallVector<mlir::AffineMap> maps(input_maps);
  maps.push_back(builder.getMultiDimIdentityMap(result_type.getRank()));
  const llvm::SmallVector<mlir::utils::IteratorType> iterators(
      result_type.getRank(), mlir::utils::IteratorType::parallel);
  auto generic = mlir::linalg::GenericOp::create(builder, loc, result_type,
                                                 inputs, mlir::ValueRange(init),
                                                 maps, iterators, body);
  generic->setDiscardableAttrs(conversion_->getDiscardableAttrDictionary());
  return generic;
}

void ConversionSplitter::eraseConversion(mlir::RewriterBase& rewriter) {
  for (auto* const reshape : llvm::reverse(result_reshapes_)) {
    rewriter.eraseOp(reshape);
  }

  auto* const init = conversion_.getDpsInits().front().getDefiningOp();
  auto* input = conversion_.getDpsInputs().front().getDefiningOp();
  rewriter.eraseOp(conversion_);
  if (init && mlir::isa<mlir::tensor::EmptyOp>(init) && init->use_empty()) {
    rewriter.eraseOp(init);
  }
  while (input && input->use_empty() &&
         (isReshape(input) || input == load_.getOperation())) {
    auto* const producer = input->getOperand(0).getDefiningOp();
    rewriter.eraseOp(input);
    input = producer;
  }
}

void ConversionSplitter::splitWidening(mlir::RewriterBase& rewriter) {
  const auto loc = conversion_.getLoc();
  rewriter.setInsertionPoint(conversion_);

  // Expand the f16 vector into its parts.
  const auto f32 = rewriter.getF32Type();
  auto expanded =
      reshape(rewriter, loc, load_.getResult(),
              getExpandedType(lanes_.getParts(), rewriter.getF16Type()));

  // Convert each part.
  llvm::SmallVector<mlir::Value> parts;
  for (int64_t part = 0; part < lanes_.getParts(); ++part) {
    auto generic = createGeneric(
        rewriter, expanded, getExpandedType(1, f32), {getPartMap(part)},
        [&](mlir::OpBuilder& builder, mlir::Location body_loc,
            mlir::ValueRange args) {
          auto wide =
              mlir::arith::ExtFOp::create(builder, body_loc, f32, args.front());
          mlir::linalg::YieldOp::create(builder, body_loc, wide.getResult());
        });
    parts.push_back(generic.getResult(0));
  }

  // Store each part one f32 vector after the one before.
  for (auto store : stores_) {
    rewriter.setInsertionPoint(store);
    const auto part_type = getPartType(store.getSource().getType());
    for (const auto [part, value] : llvm::enumerate(parts)) {
      auto part_store = mlir::ktdp_lowering::StoreOp::create(
          rewriter, store.getLoc(), reshape(rewriter, loc, value, part_type),
          store.getDest(),
          getPartOffsets(rewriter, store.getMixedOffsets(), part),
          getPartSizes(store.getMixedSizes()), store.getMixedStrides());
      part_store->setDiscardableAttrs(store->getDiscardableAttrDictionary());
    }
    rewriter.eraseOp(store);
  }
  eraseConversion(rewriter);
}

void ConversionSplitter::splitNarrowing(mlir::RewriterBase& rewriter) {
  const auto loc = conversion_.getLoc();
  rewriter.setInsertionPoint(conversion_);

  // Load each part one f32 vector after the one before, and expand it.
  const auto f32 = rewriter.getF32Type();
  const auto f16 = rewriter.getF16Type();
  llvm::SmallVector<mlir::Value> parts;
  for (int64_t part = 0; part < lanes_.getParts(); ++part) {
    auto part_load = mlir::ktdp_lowering::LoadOp::create(
        rewriter, load_.getLoc(), load_.getSource(),
        getPartOffsets(rewriter, load_.getMixedOffsets(), part),
        getPartSizes(load_.getMixedSizes()), load_.getMixedStrides(), f32);
    part_load->setDiscardableAttrs(load_->getDiscardableAttrDictionary());
    parts.push_back(
        reshape(rewriter, loc, part_load.getResult(), getExpandedType(1, f32)));
  }

  // Convert the parts into one f16 vector, taking element (g, h, i) from
  // part h.
  const llvm::SmallVector<mlir::AffineMap> input_maps(lanes_.getParts(),
                                                      getPartMap(0));
  auto generic = createGeneric(
      rewriter, parts, getExpandedType(lanes_.getParts(), f16), input_maps,
      [&](mlir::OpBuilder& builder, mlir::Location body_loc,
          mlir::ValueRange args) {
        auto index = mlir::linalg::IndexOp::create(builder, body_loc, 1);
        mlir::Value selected = args[lanes_.getParts() - 1];
        for (int64_t part = lanes_.getParts() - 2; part >= 0; --part) {
          auto value =
              mlir::arith::ConstantIndexOp::create(builder, body_loc, part);
          auto condition = mlir::arith::CmpIOp::create(
              builder, body_loc, mlir::arith::CmpIPredicate::eq, index, value);
          selected = mlir::arith::SelectOp::create(builder, body_loc, condition,
                                                   args[part], selected);
        }
        auto narrow =
            mlir::arith::TruncFOp::create(builder, body_loc, f16, selected);
        mlir::linalg::YieldOp::create(builder, body_loc, narrow.getResult());
      });

  rewriter.replaceAllUsesWith(
      conversion_->getResult(0),
      reshape(rewriter, loc, generic.getResult(0),
              mlir::cast<mlir::RankedTensorType>(
                  conversion_->getResult(0).getType())));
  result_reshapes_.clear();
  eraseConversion(rewriter);
}

//===----------------------------------------------------------------------===//
// SplitFloatConversionsPass
//===----------------------------------------------------------------------===//

struct SplitFloatConversionsPass
    : public impl::SplitFloatConversionsPassBase<SplitFloatConversionsPass> {
  using SplitFloatConversionsPassBase<
      SplitFloatConversionsPass>::SplitFloatConversionsPassBase;
  void runOnOperation() override;
};

}  // namespace

void SplitFloatConversionsPass::runOnOperation() {
  if (disable_this_pass) {
    return;
  }

  llvm::SmallVector<mlir::linalg::GenericOp> conversions;
  getOperation().walk([&](mlir::linalg::GenericOp generic) {
    if (isFloatConversion(generic)) {
      conversions.push_back(generic);
    }
  });
  if (conversions.empty()) {
    return;
  }

  auto& default_device = getAnalysis<mlir::ktdf_arch::DefaultDevice>();
  if (!default_device) {
    signalPassFailure();
    return;
  }
  mlir::ktdf_arch::Mapping mapping(default_device.getRef());

  mlir::IRRewriter rewriter(&getContext());
  for (auto conversion : conversions) {
    LDBG() << "splitting " << conversion;

    // The lanes of the compute unit the conversion is mapped to.
    auto compute = mapping.resolve<mlir::ktdf_arch::ExecutionUnitOp>(
        conversion.getOperation());
    const auto lanes =
        compute ? getFloatConversionLanes(
                      compute.getFeature<mlir::ktdf_arch::feature::SIMD>(),
                      &getContext())
                : std::nullopt;
    if (!lanes) {
      conversion.emitError(
          "expected a conversion between f16 and f32 mapped to one compute "
          "unit whose SIMD feature declares lanes and lanes_per_slice for "
          "both, with the same slices per vector and more than one f32 vector "
          "per f16 one");
      signalPassFailure();
      return;
    }

    ConversionSplitter splitter(conversion, *lanes);
    if (mlir::failed(splitter.match())) {
      signalPassFailure();
      return;
    }
    if (getElementType(conversion.getDpsInputs().front()).isF16()) {
      splitter.splitWidening(rewriter);
    } else {
      splitter.splitNarrowing(rewriter);
    }
  }
}
