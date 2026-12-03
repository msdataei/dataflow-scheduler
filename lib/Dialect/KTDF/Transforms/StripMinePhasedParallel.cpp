//===-- StripMinePhasedParallel.cpp -----------------------------*- c++ -*-===//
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
// Pass: -strip-mine-phased-parallel
//
// Splits a ktdf.parallel whose induction variable feeds a ktdf.buffer_phase
// into a ktdf.parallel over its instances and an scf.for over the iterations
// each instance runs. The phase is then taken over the scf.for, which is what
// the buffer phase lowering tracks.
//
//===----------------------------------------------------------------------===//

#include "dataflow-scheduler/Dialect/KTDF/KTDF.h"
#include "dataflow-scheduler/Dialect/KTDF/Transforms/Passes.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/DebugLog.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"

#define PASS_NAME "strip-mine-phased-parallel"
#define DEBUG_TYPE PASS_NAME

static llvm::cl::opt<bool> DisableThisPass(
    "disable-" PASS_NAME,
    llvm::cl::desc("Leave a ktdf.parallel whose index feeds a buffer phase "
                   "whole"),
    llvm::cl::init(false));

using namespace mlir;

namespace mlir::ktdf {
#define GEN_PASS_DEF_STRIPMINEPHASEDPARALLELPASS
#include "dataflow-scheduler/Dialect/KTDF/Transforms/Passes.h.inc"
}  // namespace mlir::ktdf

namespace {

/// Returns true when an induction variable of \p parallel feeds a buffer
/// phase.
auto feedsPhase(ktdf::ParallelOp parallel) -> bool {
  for (unsigned dim = 0; dim < parallel.getNumLoops(); ++dim)
    for (Operation* user : parallel.getInductionVar(dim).getUsers())
      if (isa<ktdf::BufferPhaseOp>(user)) return true;
  return false;
}

/// Indexes \p transfer by \p instance * \p per_instance + \p local wherever it
/// was indexed by \p index, in the transfer's maps.
auto reindex(ktdf::DataTransferOp transfer, Value index, Value instance,
             Value local, int64_t per_instance) -> LogicalResult {
  MLIRContext* ctx = transfer.getContext();
  for (bool source : {true, false}) {
    MutableOperandRange operands = source ? transfer.getSourceIndicesMutable()
                                          : transfer.getDestIndicesMutable();
    SmallVector<Value> indices(source ? transfer.getSourceIndices()
                                      : transfer.getDestIndices());
    if (!llvm::is_contained(indices, index)) continue;
    std::optional<AffineMap> map =
        source ? transfer.getSourceMap() : transfer.getDestMap();
    AffineMap from =
        map ? *map : AffineMap::getMultiDimIdentityMap(indices.size(), ctx);
    if (from.getNumSymbols() != 0 || from.getNumDims() != indices.size())
      return failure();

    // The instance is a new dim after the others; the local index takes the
    // place of the one it replaces.
    const unsigned dims = from.getNumDims();
    AffineExpr at_instance = getAffineDimExpr(dims, ctx) * per_instance;
    SmallVector<AffineExpr> replacements;
    for (unsigned dim = 0; dim < dims; ++dim) {
      AffineExpr expr = getAffineDimExpr(dim, ctx);
      if (indices[dim] != index) {
        replacements.push_back(expr);
        continue;
      }
      replacements.push_back(expr + at_instance);
      indices[dim] = local;
    }
    indices.push_back(instance);
    auto to = AffineMapAttr::get(
        from.replaceDimsAndSymbols(replacements, {}, dims + 1, 0));
    if (source)
      transfer.setSourceMapAttr(to);
    else
      transfer.setDestMapAttr(to);
    operands.assign(indices);
  }
  return success();
}

auto stripMine(ktdf::ParallelOp parallel) -> LogicalResult {
  if (parallel.getNumLoops() != 1) {
    return parallel.emitError(PASS_NAME
                              ": a buffer phase over a ktdf.parallel of more "
                              "than one dim");
  }
  std::optional<int64_t> lower =
      getConstantIntValue(parallel.getLowerBounds()[0]);
  std::optional<int64_t> upper =
      getConstantIntValue(parallel.getUpperBounds()[0]);
  std::optional<int64_t> step = getConstantIntValue(parallel.getSteps()[0]);
  const int64_t instances = parallel.getNumInstances();
  if (!lower || !upper || !step || *lower != 0 || *step != 1 ||
      *upper % instances != 0) {
    return parallel.emitError(PASS_NAME
                              ": a buffer phase over a ktdf.parallel that is "
                              "not from 0 by 1 over a multiple of its "
                              "instances");
  }
  const int64_t per_instance = *upper / instances;

  Location loc = parallel.getLoc();
  IRRewriter rewriter(parallel.getContext());
  rewriter.setInsertionPoint(parallel);
  Value zero = arith::ConstantIndexOp::create(rewriter, loc, 0);
  Value one = arith::ConstantIndexOp::create(rewriter, loc, 1);
  Value count = arith::ConstantIndexOp::create(rewriter, loc, instances);
  Value iterations =
      arith::ConstantIndexOp::create(rewriter, loc, per_instance);

  scf::ForOp local;
  auto over_instances = ktdf::ParallelOp::create(
      rewriter, loc, ValueRange{zero}, ValueRange{count}, ValueRange{one},
      instances, [&](OpBuilder& builder, Location at, ValueRange, Value) {
        local = scf::ForOp::create(builder, at, zero, iterations, one);
        ktdf::ParallelYieldOp::create(builder, at);
      });
  Value instance = over_instances.getInductionVar(0);
  Value at = local.getInductionVar();

  // Every use of the index is a phase, which counts the iterations an
  // instance runs, or a transfer, which reads where the iteration is.
  Value index = parallel.getInductionVar(0);
  for (OpOperand& use : llvm::make_early_inc_range(index.getUses())) {
    Operation* user = use.getOwner();
    if (isa<ktdf::BufferPhaseOp>(user)) {
      use.set(at);
    } else if (auto transfer = dyn_cast<ktdf::DataTransferOp>(user)) {
      if (failed(reindex(transfer, index, instance, at, per_instance)))
        return transfer.emitError(PASS_NAME
                                  ": a transfer indexed by a phased "
                                  "ktdf.parallel through a map with symbols");
    } else {
      return user->emitError(PASS_NAME
                             ": the index of a phased ktdf.parallel feeds an "
                             "op other than a buffer phase or a transfer");
    }
  }

  Block* body = parallel.getBody();
  rewriter.eraseOp(body->getTerminator());
  rewriter.inlineBlockBefore(body, local.getBody()->getTerminator(),
                             ValueRange{at, over_instances.getInstanceId()});
  rewriter.eraseOp(parallel);
  LDBG() << "strip-mined into " << instances << " instances of " << per_instance
         << " iterations";
  return success();
}

struct StripMinePhasedParallelPass
    : public ktdf::impl::StripMinePhasedParallelPassBase<
          StripMinePhasedParallelPass> {
  void runOnOperation() override {
    if (DisableThisPass) return;
    SmallVector<ktdf::ParallelOp> phased;
    getOperation().walk([&](ktdf::ParallelOp parallel) {
      if (feedsPhase(parallel)) phased.push_back(parallel);
    });
    for (ktdf::ParallelOp parallel : phased)
      if (failed(stripMine(parallel))) return signalPassFailure();
  }
};

}  // namespace

auto mlir::ktdf::createStripMinePhasedParallelPass() -> std::unique_ptr<Pass> {
  return std::make_unique<StripMinePhasedParallelPass>();
}
