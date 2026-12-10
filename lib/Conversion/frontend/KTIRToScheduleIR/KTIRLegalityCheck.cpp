//===-- KTIRLegalityCheck.cpp -----------------------------------*- c++ -*-===//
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
// Rejects KTIR constructs that V1 cannot lower yet (fail-fast legality gate).
//
//===----------------------------------------------------------------------===//

#include "dataflow-scheduler/Conversion/frontend/KTIRToScheduleIR/Passes.h"
#include "dataflow-scheduler/Dialect/Dataflow/Dataflow.h"
#include "dataflow-scheduler/Dialect/KTDF/KTDFDialect.h"
#include "dataflow-scheduler/Dialect/KTDF/Utils/FloatConversions.h"
#include "dataflow-scheduler/Dialect/KTDFArch/Analysis/DeviceManager.h"
#include "dataflow-scheduler/Dialect/KTDFArch/Analysis/Mapping.h"
#include "dataflow-scheduler/Dialect/KTDFArch/KTDFArchIntrinsics.h"
#include "dataflow-scheduler/Utils/ProgramModules.h"
#include "ktir/Dialect/KTDP/KTDP.h"
#include "ktir/Dialect/SpyreOp/SpyreOpDialect.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/DebugLog.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/Operation.h"
#include "mlir/Pass/Pass.h"

#define PASS_NAME "ktir-legality-check"
#define DEBUG_TYPE PASS_NAME

static llvm::cl::opt<bool> DisableThisPass(
    "disable-" PASS_NAME, llvm::cl::desc("Disable KTIR Legality Check pass"),
    llvm::cl::init(false));

using namespace scheduler;

namespace scheduler {
#define GEN_PASS_DEF_KTIRLEGALITYCHECKPASS
#include "dataflow-scheduler/Conversion/frontend/KTIRToScheduleIR/Passes.h.inc"
}  // namespace scheduler

namespace {

/// Determines whether @p op is legal within the body of a 'linalg.generic'.
[[nodiscard]] auto isLegalGenericBodyOp(mlir::Operation* op) -> bool {
  // Accept supported arith operations and the 'linalg.yield' terminator.
  if (mlir::isa<mlir::arith::AddFOp, mlir::arith::MulFOp, mlir::arith::SubFOp,
                mlir::arith::AddIOp, mlir::arith::MaximumFOp,
                mlir::arith::MinimumFOp, mlir::arith::MaxNumFOp,
                mlir::arith::CmpFOp, mlir::arith::SelectOp, mlir::math::AbsFOp,
                mlir::math::FmaOp, mlir::linalg::YieldOp>(op)) {
    return true;
  }

  // Accept a constant the body computes against: materialize-registers puts it
  // in the register its maps_to names, so it is a value read, not an operation.
  if (mlir::isa<mlir::arith::ConstantOp>(op)) {
    return true;
  }

  // Accept 'spyreop' intrinsics.
  if (mlir::isa<mlir::spyreop::SpyreOpDialect>(op->getDialect())) {
    return true;
  }

  // Accept an index cast. A kernel holds a runtime scalar as index and casts it
  // where it is used -- the base and the stride of an address computation, say.
  if (mlir::isa<mlir::arith::IndexCastUIOp>(op)) {
    return true;
  }

  // Reject everything else.
  return false;
}

/// Determines whether @p fill can become a splat `arith.constant`, which is
/// the only form of a reduction's init the scheduler carries.
///
/// The fill value must be a constant, and the output must be statically shaped.
[[nodiscard]] auto isLegalFill(mlir::linalg::FillOp fill) -> bool {
  const auto type =
      llvm::dyn_cast<mlir::RankedTensorType>(fill.getResultTypes().front());
  const auto value = fill.getInputs().front();
  return type && type.hasStaticShape() &&
         mlir::matchPattern(value, mlir::m_Constant());
}

/// Error for a conversion between f16 and f32 that is not one of its own.
constexpr llvm::StringLiteral kMixedConversionError =
    "V1 only supports a conversion between f16 and f32, as the only op of its "
    "linalg.generic";

/// Determines whether @p op converts between f16 and f32 and does nothing
/// else: a 'linalg.generic' that isFloatConversion accepts, or an `arith.extf`
/// or `arith.truncf` of a tensor, which becomes one.
[[nodiscard]] auto isConversion(mlir::Operation* op) -> bool {
  if (auto generic = mlir::dyn_cast<mlir::linalg::GenericOp>(op)) {
    return isFloatConversion(generic);
  }
  if (!mlir::isa<mlir::arith::ExtFOp, mlir::arith::TruncFOp>(op)) {
    return false;
  }
  const auto from =
      mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(0).getType());
  const auto to =
      mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
  return from && to &&
         ((from.getElementType().isF16() && to.getElementType().isF32()) ||
          (from.getElementType().isF32() && to.getElementType().isF16()));
}

/// Gets the view @p access_tile is constructed on, if it is constructed on one.
[[nodiscard]] auto getView(mlir::Value access_tile)
    -> mlir::ktdp::ConstructMemoryViewOp {
  auto tile = access_tile.getDefiningOp<mlir::ktdp::ConstructAccessTilesOp>();
  return tile
             ? tile.getBase().getDefiningOp<mlir::ktdp::ConstructMemoryViewOp>()
             : nullptr;
}

/// The element arrangement of the innermost dim of a view, as far as a
/// conversion between f16 and f32 is concerned.
enum class Arrangement { kSequential, kWidening, kNarrowing, kOther };

/// Gets the element arrangement of @p view , which a conversion accesses.
[[nodiscard]] auto getArrangement(mlir::ktdp::ConstructMemoryViewOp view,
                                  const FloatConversionLanes& lanes)
    -> mlir::FailureOr<Arrangement> {
  // The arrangement repeats with every f16 vector of the innermost dim.
  const auto sizes = view.getStaticSizes();
  const auto strides = view.getStaticStrides();
  if (sizes.empty() || mlir::ShapedType::isDynamic(sizes.back()) ||
      strides.back() != 1) {
    return view.emitError(
        "V1 only supports a conversion between f16 and f32 on views whose "
        "innermost dim is static and contiguous");
  }
  const int64_t width = sizes.back();
  if (width % lanes.narrow_lanes != 0) {
    return view.emitError()
           << "V1 only supports a conversion between f16 and f32 on views "
              "whose innermost dim is a multiple of "
           << lanes.narrow_lanes << " elements, found " << width;
  }

  const auto attr = view->getAttr(kElementArrangementAttrName);
  if (!attr) {
    return Arrangement::kSequential;
  }
  const auto arrangement = parseElementArrangement(attr);
  const auto order =
      arrangement ? getElementOrder(*arrangement, width) : std::nullopt;
  if (!order) {
    return view.emitError()
           << "expected '" << kElementArrangementAttrName
           << "' to be [stride, count] pairs that place each of the " << width
           << " elements of the innermost dim once";
  }

  if (llvm::equal(*order, llvm::seq<int64_t>(0, width))) {
    return Arrangement::kSequential;
  }
  if (*order == getElementOrder(getWideningArrangement(lanes, width), width)) {
    return Arrangement::kWidening;
  }
  if (*order == getElementOrder(getNarrowingArrangement(lanes, width), width)) {
    return Arrangement::kNarrowing;
  }
  return Arrangement::kOther;
}

/// Checks that @p conversion between the f16 elements of @p narrow_view and
/// the f32 ones of @p wide_view leaves each element where the views say.
///
/// The compute unit puts the f32 elements in the 16→32 arrangement of the f16
/// ones. So either the f32 view declares that arrangement and the f16 view is
/// sequential, or the f16 view declares its inverse and the f32 view is
/// sequential. When neither view declares an arrangement, the f32 view is
/// assumed to be in the 16→32 one, with a warning.
[[nodiscard]] auto checkArrangements(
    mlir::Operation* conversion, mlir::ktdp::ConstructMemoryViewOp narrow_view,
    mlir::ktdp::ConstructMemoryViewOp wide_view,
    const FloatConversionLanes& lanes) -> mlir::LogicalResult {
  const auto narrow = getArrangement(narrow_view, lanes);
  if (mlir::failed(narrow)) {
    return mlir::failure();
  }
  const auto wide = getArrangement(wide_view, lanes);
  if (mlir::failed(wide)) {
    return mlir::failure();
  }
  if ((*narrow == Arrangement::kSequential &&
       *wide == Arrangement::kWidening) ||
      (*narrow == Arrangement::kNarrowing &&
       *wide == Arrangement::kSequential)) {
    return mlir::success();
  }

  auto* const context = conversion->getContext();
  const auto widening = getElementArrangementAttr(
      context,
      getWideningArrangement(lanes, wide_view.getStaticSizes().back()));
  if (!narrow_view->hasAttr(kElementArrangementAttrName) &&
      !wide_view->hasAttr(kElementArrangementAttrName)) {
    auto diag = conversion->emitWarning()
                << "neither view of this conversion between f16 and f32 "
                   "declares '"
                << kElementArrangementAttrName
                << "'; assuming the f16 view is sequential and the f32 view "
                   "has '"
                << kElementArrangementAttrName << "' = " << widening;
    diag.attachNote(narrow_view.getLoc()) << "f16 view";
    diag.attachNote(wide_view.getLoc()) << "f32 view";
    return mlir::success();
  }

  const auto narrowing = getElementArrangementAttr(
      context,
      getNarrowingArrangement(lanes, narrow_view.getStaticSizes().back()));
  auto diag = conversion->emitError()
              << "V1 only supports a conversion between f16 and f32 whose f32 "
                 "view has '"
              << kElementArrangementAttrName << "' = " << widening
              << " and whose f16 view has none, or whose f16 view has '"
              << kElementArrangementAttrName << "' = " << narrowing
              << " and whose f32 view has none";
  diag.attachNote(narrow_view.getLoc()) << "f16 view";
  diag.attachNote(wide_view.getLoc()) << "f32 view";
  return diag;
}

/// Checks that @p conversion loads from one view and stores to others, and
/// that the arrangements of the views agree with it.
[[nodiscard]] auto checkConversion(mlir::Operation* conversion,
                                   const FloatConversionLanes& lanes)
    -> mlir::LogicalResult {
  const auto input = mlir::isa<mlir::linalg::GenericOp>(conversion)
                         ? mlir::cast<mlir::linalg::GenericOp>(conversion)
                               .getDpsInputs()
                               .front()
                         : conversion->getOperand(0);
  auto load = input.getDefiningOp<mlir::ktdp::LoadOp>();
  auto source = load ? getView(load.getAccessTile()) : nullptr;
  if (!source) {
    return conversion->emitError(
        "V1 only supports a conversion between f16 and f32 of a tensor "
        "ktdp.load loads from a ktdp.construct_memory_view");
  }

  const bool widens =
      mlir::cast<mlir::ShapedType>(input.getType()).getElementType().isF16();
  for (auto* const user : conversion->getResult(0).getUsers()) {
    auto store = mlir::dyn_cast<mlir::ktdp::StoreOp>(user);
    auto dest = store ? getView(store.getAccessTile()) : nullptr;
    if (!dest) {
      return conversion->emitError(
          "V1 only supports a conversion between f16 and f32 whose result "
          "ktdp.store stores to a ktdp.construct_memory_view, and nothing "
          "else uses");
    }
    if (mlir::failed(checkArrangements(conversion, widens ? source : dest,
                                       widens ? dest : source, lanes))) {
      return mlir::failure();
    }
  }
  return mlir::success();
}

/// Checks that only conversions between f16 and f32 load from or store to
/// @p view , which declares an element arrangement.
///
/// What any other op computes would not be where the view says.
[[nodiscard]] auto checkArrangedView(mlir::ktdp::ConstructMemoryViewOp view)
    -> mlir::LogicalResult {
  auto reject = [&](mlir::Operation* user) {
    auto diag = user->emitError()
                << "V1 only supports a conversion between f16 and f32 "
                   "accessing a view with '"
                << kElementArrangementAttrName << "'";
    diag.attachNote(view.getLoc()) << "view";
    return diag;
  };

  for (auto* const view_user : view->getUsers()) {
    if (!mlir::isa<mlir::ktdp::ConstructAccessTilesOp>(view_user)) {
      return reject(view_user);
    }
    for (auto* const user : view_user->getUsers()) {
      if (mlir::isa<mlir::ktdp::LoadOp>(user)) {
        for (auto* const load_user : user->getUsers()) {
          if (!isConversion(load_user)) {
            return reject(load_user);
          }
        }
        continue;
      }
      auto store = mlir::dyn_cast<mlir::ktdp::StoreOp>(user);
      if (!store) {
        return reject(user);
      }
      auto* const producer = store.getDataTile().getDefiningOp();
      if (!producer || !isConversion(producer)) {
        return reject(store);
      }
    }
  }
  return mlir::success();
}

struct KTIRLegalityCheckPass
    : public impl::KTIRLegalityCheckPassBase<KTIRLegalityCheckPass> {
  /// Gets the lanes the default compute unit converts between f16 and f32
  /// with, or emits an error.
  [[nodiscard]] auto getConversionLanes()
      -> std::optional<FloatConversionLanes> {
    auto& device = getAnalysis<mlir::ktdf_arch::DefaultDevice>();
    if (!device) {
      return std::nullopt;
    }
    const mlir::ktdf_arch::Mapping mapping(device.getRef());
    auto compute = mapping.byKind().getDefaultCompute();
    if (!compute) {
      getOperation().emitError("no (unambiguous) default compute resource");
      return std::nullopt;
    }
    auto lanes = getFloatConversionLanes(
        compute.getFeature<mlir::ktdf_arch::feature::SIMD>(), &getContext());
    if (!lanes) {
      compute.emitError(
          "V1 only supports a conversion between f16 and f32 on a compute "
          "unit whose SIMD feature declares lanes and lanes_per_slice for "
          "both, with the same slices per vector and more than one f32 vector "
          "per f16 one");
    }
    return lanes;
  }

  /// Checks the conversions between f16 and f32 and the views with an element
  /// arrangement.
  [[nodiscard]] auto checkConversions(
      llvm::ArrayRef<mlir::Operation*> conversions,
      llvm::ArrayRef<mlir::ktdp::ConstructMemoryViewOp> arranged_views)
      -> mlir::LogicalResult {
    bool failed = false;
    for (auto view : arranged_views) {
      failed |= mlir::failed(checkArrangedView(view));
    }
    if (conversions.empty()) {
      return mlir::failure(failed);
    }

    const auto lanes = getConversionLanes();
    if (!lanes) {
      return mlir::failure();
    }
    for (auto* const conversion : conversions) {
      failed |= mlir::failed(checkConversion(conversion, *lanes));
    }
    return mlir::failure(failed);
  }

  void runOnOperation() final {
    if (DisableThisPass) return;
    LDBG(1) << "========= " PASS_NAME " =========";
    mlir::ModuleOp module = getOperation();
    bool failed = false;
    llvm::SmallVector<mlir::Operation*> conversions;
    llvm::SmallVector<mlir::ktdp::ConstructMemoryViewOp> arranged_views;

    // Inspects the body of a 'linalg.generic' or 'linalg.reduce': every op
    // must be a legal body op.
    auto check_body = [&](mlir::Region& body) -> mlir::LogicalResult {
      return mlir::failure(
          body.walk([&](mlir::Operation* inner) -> mlir::WalkResult {
                if (mlir::isa<mlir::arith::ExtFOp, mlir::arith::TruncFOp>(
                        inner)) {
                  inner->emitError(kMixedConversionError);
                  return mlir::WalkResult::interrupt();
                }
                if (!isLegalGenericBodyOp(inner)) {
                  inner->emitError(
                      "V1 only supports add/mul/sub compute ops; found "
                      "unsupported compute op");
                  return mlir::WalkResult::interrupt();
                }
                return mlir::WalkResult::advance();
              })
              .wasInterrupted());
    };

    module.walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation* op)
                                               -> mlir::WalkResult {
      // The orchestration module is not KTIR. Extraction makes it, so on a
      // first run there is none and everything is checked. On a re-run it
      // holds the kernel an earlier run left, which launches programs that are
      // already scheduled. A new kernel is in a program module of its own,
      // which is checked.
      if (auto child = mlir::dyn_cast<mlir::ModuleOp>(op);
          child && child->getParentOp() == module &&
          isOrchestratorModule(child)) {
        LDBG(1) << "  skipping the orchestration module";
        return mlir::WalkResult::skip();
      }
      // A program unit is DFIR an earlier run scheduled, not KTIR: a program
      // module that run left is checked, but the units in it are not.
      if (mlir::isa<mlir::dataflow::ProgramUnitOp>(op)) {
        LDBG(1) << "  skipping a program unit";
        return mlir::WalkResult::skip();
      }

      // Rule 1: loop-carried control flow.
      if (auto forOp = mlir::dyn_cast<mlir::scf::ForOp>(op)) {
        if (forOp.getNumRegionIterArgs() > 0) {
          forOp.emitError(
              "V1 does not support scf.for with loop-carried arguments "
              "(iter_args)");
          failed = true;
          return mlir::WalkResult::interrupt();
        }
        return mlir::WalkResult::advance();
      }
      if (auto whileOp = mlir::dyn_cast<mlir::scf::WhileOp>(op)) {
        whileOp.emitError("V1 does not support scf.while loops");
        failed = true;
        return mlir::WalkResult::interrupt();
      }

      // Rule 3 & 4: unsupported ktdp construct ops.
      if (mlir::isa<mlir::ktdp::ConstructDistributedMemoryViewOp>(op)) {
        op->emitError(
            "V1 does not support ktdp.construct_distributed_memory_view");
        failed = true;
        return mlir::WalkResult::interrupt();
      }
      if (auto view = mlir::dyn_cast<mlir::ktdp::ConstructMemoryViewOp>(op);
          view && view->hasAttr(kElementArrangementAttrName)) {
        arranged_views.push_back(view);
        return mlir::WalkResult::advance();
      }

      // Rule 5: conversions between f16 and f32, checked once all are found.
      if (isConversion(op)) {
        conversions.push_back(op);
        return mlir::WalkResult::skip();
      }
      if (mlir::isa<mlir::arith::ExtFOp, mlir::arith::TruncFOp>(op) &&
          mlir::isa<mlir::RankedTensorType>(op->getOperand(0).getType())) {
        op->emitError(kMixedConversionError);
        failed = true;
        return mlir::WalkResult::interrupt();
      }
      // Rule 2: compute ops.
      // 2a: named linalg ops (anything in the linalg dialect that is not a
      // generic/yield). Allow add/mul/sub/reduce; reject other named ops.
      if (op->getDialect() ==
          op->getContext()->getLoadedDialect<mlir::linalg::LinalgDialect>()) {
        if (mlir::isa<mlir::linalg::GenericOp>(op)) {
          if (mlir::failed(check_body(op->getRegion(0)))) {
            failed = true;
            return mlir::WalkResult::interrupt();
          }
          // skip descending again into the body (already inspected)
          return mlir::WalkResult::skip();
        }
        if (mlir::isa<mlir::linalg::AddOp, mlir::linalg::MulOp,
                      mlir::linalg::SubOp, mlir::linalg::MaxOp,
                      mlir::linalg::MinOp, mlir::linalg::YieldOp>(op)) {
          return mlir::WalkResult::advance();
        }
        if (auto fill = mlir::dyn_cast<mlir::linalg::FillOp>(op)) {
          if (!isLegalFill(fill)) {
            fill.emitError(
                "V1 only supports linalg.fill of a constant into a statically "
                "shaped tensor");
            failed = true;
            return mlir::WalkResult::interrupt();
          }
          return mlir::WalkResult::skip();
        }
        if (mlir::isa<mlir::linalg::ReduceOp>(op)) {
          if (mlir::failed(check_body(op->getRegion(0)))) {
            failed = true;
            return mlir::WalkResult::interrupt();
          }
          return mlir::WalkResult::skip();
        }
        // Any other named linalg op is unsupported.
        op->emitError(
            "V1 only supports add/mul/sub/reduce compute ops; found "
            "unsupported compute op");
        failed = true;
        return mlir::WalkResult::interrupt();
      }

      return mlir::WalkResult::advance();
    });

    if (failed || mlir::failed(checkConversions(conversions, arranged_views))) {
      signalPassFailure();
    }
  }
};

}  // namespace

std::unique_ptr<mlir::Pass> scheduler::createKTIRLegalityCheckPass() {
  return std::make_unique<KTIRLegalityCheckPass>();
}

// Made with Bob
