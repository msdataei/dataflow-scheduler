//===-- ReductionUtils.cpp --------------------------------------*- c++ -*-===//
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
// Definitions for the reduction utilities declared in ReductionUtils.h: the
// SIMD-dims and compute-unit queries, the combiner analysis and merge-body
// builder, and the StageFactory methods.
//
//===----------------------------------------------------------------------===//

#include "dataflow-scheduler/Dialect/KTDF/Transforms/ReductionUtils.h"

#include <optional>

#include "dataflow-scheduler/Dialect/KTDF/Utils/Utils.h"
#include "dataflow-scheduler/Dialect/KTDFArch/Analysis/Mapping.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/IRMapping.h"

namespace mlir::ktdf {

// ---------------------------------------------------------------------------
// findReductionSimdDims
// ---------------------------------------------------------------------------
FailureOr<SmallVector<unsigned>> findReductionSimdDims(
    OpOperand& input, int64_t simd_elements,
    function_ref<InFlightDiagnostic()> emit_error) {
  auto generic_op = cast<linalg::GenericOp>(input.getOwner());
  auto input_type = dyn_cast<ShapedType>(input.get().getType());
  if (!input_type || !input_type.hasRank()) return SmallVector<unsigned>();

  AffineMap input_map = generic_op.getMatchingIndexingMap(&input);
  auto iter_types = generic_op.getIteratorTypesArray();

  SmallVector<unsigned> reduction_dims;
  bool has_parallel = false;
  int64_t elements = 1;
  int64_t axis = input_type.getRank() - 1;
  for (; axis >= 0 && elements < simd_elements; --axis) {
    auto dim_expr = dyn_cast<AffineDimExpr>(input_map.getResult(axis));
    if (!dim_expr) return SmallVector<unsigned>();

    const int64_t size = input_type.getDimSize(axis);
    if (size == 1) continue;
    elements = ShapedType::isDynamic(size) ? simd_elements : elements * size;

    const unsigned loop_dim = dim_expr.getPosition();
    if (iter_types[loop_dim] == utils::IteratorType::reduction)
      reduction_dims.push_back(loop_dim);
    else
      has_parallel = true;
  }

  if (reduction_dims.empty()) return reduction_dims;

  // SIMD dims that mix reduction and parallel are not supported.
  if (has_parallel) {
    if (emit_error)
      emit_error() << "SIMD dims that mix reduction and parallel are not "
                      "supported";
    return failure();
  }

  // The SIMD axes are loaded as one vector, so they must be tightly packed:
  // each stride the product of the sizes inside it.  A tensor has no layout
  // and is always packed.
  const int64_t num_simd_axes = input_type.getRank() - 1 - axis;
  auto memref_type = dyn_cast<MemRefType>(input_type);
  if (memref_type && !memref_type.areTrailingDimsContiguous(num_simd_axes)) {
    if (emit_error)
      emit_error() << "the SIMD dims are not contiguous in memory";
    return failure();
  }
  return reduction_dims;
}

FailureOr<SmallVector<unsigned>> findReductionSimdDims(
    linalg::GenericOp generic_op, int64_t simd_elements,
    function_ref<InFlightDiagnostic()> emit_error) {
  return findReductionSimdDims(*generic_op.getDpsInputOperand(0), simd_elements,
                               emit_error);
}

// ---------------------------------------------------------------------------
// getDefaultComputeUnit
// ---------------------------------------------------------------------------
ktdf_arch::ExecutionUnitOp getDefaultComputeUnit(
    const ktdf_arch::DefaultDevice& device) {
  if (!device) return {};
  ktdf_arch::Mapping mapping(device.getRef());
  ktdf_arch::ExecutionUnitOp compute = findDefaultComputeUnit(mapping.byKind());
  if (!compute)
    mapping.getDevice().getDeclaration().emitError(
        "no (unambiguous) default compute resource");
  return compute;
}

// ---------------------------------------------------------------------------
// findDefaultComputeUnit
// ---------------------------------------------------------------------------
ktdf_arch::ExecutionUnitOp findDefaultComputeUnit(
    const ktdf_arch::ResourceKinds& kinds) {
  ktdf_arch::ExecutionUnitOp compute;
  for (const ktdf_arch::ResourceKinds::Kind& kind : kinds) {
    auto unit = dyn_cast_if_present<ktdf_arch::ExecutionUnitOp>(
        kind.getExemplar().getOperation());
    if (!unit || !unit.getFeature<ktdf_arch::feature::Compute>()) continue;
    if (compute) return {};
    compute = unit;
  }
  return compute;
}

// ---------------------------------------------------------------------------
// The operand of the two-operand `accumulates` on which the value `running`
// reaches it, either directly or through one single-operand op. nullopt where
// it reaches it on neither.
// ---------------------------------------------------------------------------
static std::optional<unsigned> findRunningOperand(Operation* accumulates,
                                                  Value running) {
  for (unsigned i = 0; i < 2; ++i) {
    Value side = accumulates->getOperand(i);
    if (side == running) return i;
    Operation* through = side.getDefiningOp();
    if (through != nullptr && through->getNumOperands() == 1 &&
        through->getOperand(0) == running)
      return i;
  }
  return std::nullopt;
}

// ---------------------------------------------------------------------------
// Whether `value`, used in the body of `generic`, depends on one of the
// body's accumulators: the block arguments of its inits.
//
// Partial results are merged by the combiner C alone, which drops f from
// C(f(inputs), g(acc)). That is the reduction only when f is a function of the
// inputs, so that the chunk generic has applied it to every element already.
// When f reads an accumulator, as in x * acc + acc, the reduction is not a
// fold of C over values of f, and a merge by C alone gives a wrong result.
//
// The walk follows the use-def chain of `value` back through the body, with a
// worklist and a `seen` set so a shared subexpression is visited once:
//   - a block argument of the body is an input element (number < the number
//     of inputs), which is fine, or an accumulator, which is the answer;
//   - a value defined above the body, e.g. a captured constant, depends on no
//     accumulator;
//   - an op in the body contributes its operands, and the operands of every
//     op nested in its regions.
// Every accumulator counts, not only the one of the result being checked: in a
// reduction with two results, the f of one must not read the other's.
//
//   acc + x * x     ->  mulf(x, x) reaches only x       ->  false
//   acc + x * %c    ->  %c is defined above the body    ->  false
//   x * acc + acc   ->  mulf(x, acc) reaches acc        ->  true
// ---------------------------------------------------------------------------
static bool dependsOnAccumulator(linalg::GenericOp generic, Value value) {
  Block* body = generic.getBody();
  const unsigned num_inputs = generic.getNumDpsInputs();
  SmallVector<Value> worklist = {value};
  llvm::DenseSet<Value> seen;
  while (!worklist.empty()) {
    Value current = worklist.pop_back_val();
    if (!seen.insert(current).second) continue;
    // The body's block arguments are the input elements, then the
    // accumulators. A block argument of a region nested in the body, such as
    // the IV of an scf.for, is neither, and is passed over.
    if (auto argument = dyn_cast<BlockArgument>(current)) {
      if (argument.getOwner() == body && argument.getArgNumber() >= num_inputs)
        return true;
      continue;
    }
    // Not a block argument, so `current` is the result of an op. A value from
    // above the body depends on no accumulator. An op in the body may use one
    // in a region of its own (an scf.if, say) without having it as an operand,
    // so every op nested in it is looked through as well. Values defined
    // inside those regions are queued too, and passed over by the check below
    // once popped, their defining ops having been walked already.
    Operation* def = current.getDefiningOp();
    if (def->getBlock() != body) continue;
    def->walk([&](Operation* nested) {
      llvm::append_range(worklist, nested->getOperands());
    });
  }
  return false;
}

// ---------------------------------------------------------------------------
// Whether `accumulates`, whose running value reaches it through `through`,
// is an absmax: a math.absf of the running value under an arith.maxnumf or
// arith.maximumf, whose other operand `input_side` is a math.absf too.
// ---------------------------------------------------------------------------
static bool isAbsMax(Operation* accumulates, Operation* through,
                     Value input_side) {
  return isa<math::AbsFOp>(through) &&
         isa<arith::MaxNumFOp, arith::MaximumFOp>(accumulates) &&
         input_side.getDefiningOp<math::AbsFOp>() != nullptr;
}

// ---------------------------------------------------------------------------
// findReductionCombiner
// ---------------------------------------------------------------------------
FailureOr<ReductionCombiner> findReductionCombiner(
    linalg::GenericOp generic, unsigned result,
    function_ref<InFlightDiagnostic()> emit_error) {
  auto fail = [&]() -> InFlightDiagnostic {
    if (emit_error) return emit_error() << "result " << result << " ";
    return InFlightDiagnostic();
  };

  Block* body = generic.getBody();
  auto yield = cast<linalg::YieldOp>(body->getTerminator());
  Operation* accumulates = yield.getOperand(result).getDefiningOp();
  BlockArgument running = generic.getMatchingBlockArgument(
      generic.getDpsInitOperand(static_cast<int64_t>(result)));

  // math.fma(x, y, acc), the body of a contraction, accumulates x * y with an
  // addf: that is its combiner, over the accumulator and the product.
  if (auto fma = dyn_cast_if_present<math::FmaOp>(accumulates);
      fma && fma->getBlock() == body) {
    if (fma.getC() != running) {
      fail() << "is not accumulated over the value running through it";
      return failure();
    }
    if (dependsOnAccumulator(generic, fma.getA()) ||
        dependsOnAccumulator(generic, fma.getB())) {
      fail() << "accumulates a value that depends on an accumulator, not on "
                "the inputs alone";
      return failure();
    }
    return ReductionCombiner{fma, /*running_operand=*/2, /*through=*/nullptr};
  }

  if (accumulates == nullptr || accumulates->getBlock() != body ||
      !isa<arith::AddFOp, arith::AddIOp, arith::MulFOp, arith::MulIOp,
           arith::MaximumFOp, arith::MinimumFOp, arith::MaxNumFOp,
           arith::MinNumFOp, arith::MaxSIOp, arith::MinSIOp, arith::MaxUIOp,
           arith::MinUIOp, arith::AndIOp, arith::OrIOp, arith::XOrIOp>(
          accumulates)) {
    fail() << "is not accumulated by an associative and commutative op";
    return failure();
  }

  std::optional<unsigned> running_operand =
      findRunningOperand(accumulates, running);
  if (!running_operand) {
    fail() << "is not accumulated over the value running through it";
    return failure();
  }
  Value running_side = accumulates->getOperand(*running_operand);
  Value input_side = accumulates->getOperand(1 - *running_operand);

  if (dependsOnAccumulator(generic, input_side)) {
    fail() << "accumulates a value that depends on an accumulator, not on the "
              "inputs alone";
    return failure();
  }

  Operation* through =
      running_side == running ? nullptr : running_side.getDefiningOp();
  if (through != nullptr && !isAbsMax(accumulates, through, input_side)) {
    fail() << "passes the running value through " << through->getName()
           << " before accumulating it, which only the math.absf of an "
              "absmax may do";
    return failure();
  }

  return ReductionCombiner{accumulates, *running_operand, through};
}

// ---------------------------------------------------------------------------
// buildReductionMergeBody
// ---------------------------------------------------------------------------
void buildReductionMergeBody(linalg::GenericOp src, linalg::GenericOp merge) {
  const unsigned results = static_cast<unsigned>(src.getNumDpsInits());

  OpBuilder builder(merge.getContext());
  Block* body = builder.createBlock(&merge.getRegion());

  // A partial result in, then the carried one out, per result.
  for (unsigned pass = 0; pass < 2; ++pass) {
    for (unsigned r = 0; r < results; ++r) {
      Type type =
          src.getMatchingBlockArgument(src.getDpsInitOperand(r)).getType();
      body->addArgument(type, merge.getLoc());
    }
  }

  builder.setInsertionPointToEnd(body);
  SmallVector<Value> accumulated;
  for (unsigned r = 0; r < results; ++r) {
    FailureOr<ReductionCombiner> combiner = findReductionCombiner(src, r);
    assert(succeeded(combiner) && "merging a result that has no combiner");

    // What stands in for a side is g rebuilt over the argument where there is
    // a g, and the argument itself where there is not.
    auto standIn = [&](Value argument) -> Value {
      if (combiner->through == nullptr) return argument;
      Operation* rebuilt = combiner->through->clone();
      rebuilt->setOperand(0, argument);
      builder.insert(rebuilt);
      return rebuilt->getResult(0);
    };

    Value partial = body->getArgument(r);
    Value carried = body->getArgument(results + r);

    // A math.fma accumulates with an addf, so the partial results are merged
    // with one: the product has been taken already.
    if (auto fma = dyn_cast<math::FmaOp>(combiner->accumulates)) {
      accumulated.push_back(arith::AddFOp::create(
          builder, fma.getLoc(), partial, carried, fma.getFastmathAttr()));
      continue;
    }

    // Stand-ins are built in operand order, and each keeps its side: the
    // carried result runs where the accumulator ran.
    SmallVector<Value, 2> operands;
    for (unsigned i = 0; i < 2; ++i) {
      operands.push_back(
          standIn(i == combiner->running_operand ? carried : partial));
    }
    Operation* combines = combiner->accumulates->clone();
    combines->setOperands(operands);
    builder.insert(combines);
    accumulated.push_back(combines->getResult(0));
  }

  linalg::YieldOp::create(builder, merge.getLoc(), accumulated);
}

// ---------------------------------------------------------------------------
// StageFactory method definitions
// ---------------------------------------------------------------------------

FifoPrivateResult StageFactory::buildFifoPrivate(
    const ChunkPipelineConfig& cfg) {
  auto tok_type = pipe_bldr_.getType<ktdf::TokenType>();

  SmallVector<Type> result_types;
  for (auto slot_type : cfg.in_slot_types) {
    result_types.push_back(slot_type);
  }
  for (auto slot_type : cfg.partial_slot_types) {
    result_types.push_back(slot_type);
  }
  for (auto slot_type : cfg.out_slot_types) {
    result_types.push_back(slot_type);
  }
  for (unsigned i = 0; i < cfg.n_tokens; ++i) {
    result_types.push_back(tok_type);
  }

  auto priv_op = ktdf::PrivateOp::create(pipe_bldr_, loc_, result_types);
  OpBuilder body_bldr(priv_op.getRegion());

  SmallVector<Value> yield_vals;
  auto alloc = [&](ktdf::FifoSlotType slot_type) {
    return ktdf::FifoAllocateOp::create(body_bldr, loc_, TypeRange{slot_type},
                                        ValueRange{})
        .getResult(0);
  };
  for (auto slot_type : cfg.in_slot_types) {
    yield_vals.push_back(alloc(slot_type));
  }
  for (auto slot_type : cfg.partial_slot_types) {
    yield_vals.push_back(alloc(slot_type));
  }
  for (auto slot_type : cfg.out_slot_types) {
    yield_vals.push_back(alloc(slot_type));
  }
  for (unsigned i = 0; i < cfg.n_tokens; ++i) {
    yield_vals.push_back(
        ktdf::CreateTokenOp::create(body_bldr, loc_, tok_type).getResult());
  }

  ktdf::PrivateYieldOp::create(body_bldr, loc_, yield_vals);

  auto n_in = static_cast<unsigned>(cfg.in_slot_types.size());
  auto n_partial = static_cast<unsigned>(cfg.partial_slot_types.size());
  auto n_out = static_cast<unsigned>(cfg.out_slot_types.size());
  FifoPrivateResult result;
  result.priv_op = priv_op;
  result.in_begin = 0;
  result.partial_begin = n_in;
  result.out_begin = n_in + n_partial;
  result.tok_begin = n_in + n_partial + n_out;
  return result;
}

void StageFactory::buildLoadStage(
    Value condition, ArrayRef<ChunkLoadInput> inputs, Value partial_memref,
    MemRefType output_memref_type, ArrayRef<int64_t> chunk_sizes,
    ArrayRef<Value> dim_ivs, const ChunkPipelineConfig& cfg) {
  assert(inputs.size() == cfg.in_slot_types.size() && "one input per in-slot");
  // token 0: Load → Compute synchronisation (ChunkPipelineConfig convention).
  auto stage =
      ktdf::StageOp::create(pipe_bldr_, loc_,
                            /*depends_in=*/ValueRange{},
                            /*depends_out=*/ValueRange{slots_.token(0)});
  if (load_units_) {
    stage.setApplicableUnitsAttr(load_units_);
  }

  OpBuilder b(stage.getBody(), stage.getBody()->end());
  Value c0 = arith::ConstantIndexOp::create(b, loc_, 0);
  Value local_slot_idx = emitLocalSlotIdx(b, c0);

  // Transfer each input's chunk into its in-slot, through a source index
  // vector and AffineMap of its own.
  //
  // dim-0 of the memref is the batch/local slot (index = local_slot_idx, size =
  // 1). dims 1..rank-1 correspond to input tensor dims 0..rank-2:
  //   - chunked dim j   → index operand = dim_ivs[j],
  //                        map result    = d_j * chunk_size[j]  (affine),
  //                        static size   = chunk_size[j]
  //   - other dim       → index operand = c0,
  //                        map result    = d_k  (identity),
  //                        static size   = full dim size
  //
  // Encoding iv * chunk_size inside the AffineMap avoids emitting an
  // arith.muli SSA value as an index operand, which the backend does not
  // support.
  for (auto [slot, input] : llvm::enumerate(inputs)) {
    int64_t input_rank = input.memref_type.getRank();
    SmallVector<Value> src_indices;
    SmallVector<int64_t> src_static_sizes;
    SmallVector<AffineExpr> map_results;
    src_indices.reserve(static_cast<size_t>(input_rank));
    src_static_sizes.reserve(static_cast<size_t>(input_rank));
    map_results.reserve(static_cast<size_t>(input_rank));

    // dim-0: batch/local slot.
    src_indices.push_back(local_slot_idx);
    src_static_sizes.push_back(1);
    map_results.push_back(getAffineDimExpr(0, b.getContext()));

    // dims 1..rank-1.
    for (int64_t i = 1; i < input_rank; ++i) {
      int64_t input_dim = i - 1;
      auto it = llvm::find(input.input_dims, input_dim);
      unsigned dim_idx = static_cast<unsigned>(i);
      if (it != input.input_dims.end()) {
        size_t j = static_cast<size_t>(it - input.input_dims.begin());
        src_indices.push_back(dim_ivs[j]);
        src_static_sizes.push_back(chunk_sizes[j]);
        // iv_j * chunk_size[j]: constant multiplication stays in the map.
        map_results.push_back(getAffineDimExpr(dim_idx, b.getContext()) *
                              chunk_sizes[j]);
      } else {
        src_indices.push_back(c0);
        src_static_sizes.push_back(input.memref_type.getDimSize(i));
        map_results.push_back(getAffineDimExpr(dim_idx, b.getContext()));
      }
    }

    AffineMap input_map =
        AffineMap::get(static_cast<unsigned>(input_rank),
                       /*symbolCount=*/0, map_results, b.getContext());

    Value fifo_in_slot = slots_.inSlot(static_cast<unsigned>(slot));
    auto fifo_type = cast<ktdf::FifoSlotType>(fifo_in_slot.getType());
    ktdf::DataTransferOp::create(
        b, loc_, input.memref, input_map, src_indices, src_static_sizes,
        fifo_in_slot, AffineMap{}, ValueRange{},
        ArrayRef<int64_t>{static_cast<int64_t>(fifo_type.getNumElements())});
  }

  // On non-first iterations, feed each partial accumulator into its partial-
  // slot so the Compute stage can read back the running result.
  if (!cfg.partial_slot_types.empty()) {
    auto if_op =
        scf::IfOp::create(b, loc_, /*resultTypes=*/TypeRange{}, condition,
                          /*withElseRegion=*/true);
    OpBuilder else_bldr =
        OpBuilder::atBlockBegin(&if_op.getElseRegion().front());
    int64_t partial_rank = output_memref_type.getRank();
    AffineMap partial_id =
        AffineMap::getMultiDimIdentityMap(partial_rank, else_bldr.getContext());
    SmallVector<Value> partial_src_indices;
    SmallVector<int64_t> partial_src_sizes;
    partial_src_indices.reserve(static_cast<size_t>(partial_rank));
    partial_src_sizes.reserve(static_cast<size_t>(partial_rank));
    partial_src_indices.push_back(local_slot_idx);
    partial_src_sizes.push_back(1);
    for (int64_t i = 1; i < partial_rank; ++i) {
      partial_src_indices.push_back(c0);
      partial_src_sizes.push_back(output_memref_type.getDimSize(i));
    }
    for (unsigned i = 0; i < cfg.partial_slot_types.size(); ++i) {
      Value fifo_partial_slot = slots_.partialSlot(i);
      auto fifo_type = cast<ktdf::FifoSlotType>(fifo_partial_slot.getType());
      ktdf::DataTransferOp::create(
          else_bldr, loc_, partial_memref, partial_id, partial_src_indices,
          partial_src_sizes, fifo_partial_slot, AffineMap{}, ValueRange{},
          ArrayRef<int64_t>{static_cast<int64_t>(fifo_type.getNumElements())});
    }
  }
}

void StageFactory::buildComputeStage(
    Value condition, ArrayRef<RankedTensorType> chunk_input_types,
    RankedTensorType output_tensor_type, linalg::GenericOp generic_op,
    const ChunkPipelineConfig& cfg) {
  // token 0:          Load → Compute (depends_in).
  // token n_tokens-1: Compute → Store (depends_out).
  auto stage = ktdf::StageOp::create(
      pipe_bldr_, loc_,
      /*depends_in=*/ValueRange{slots_.token(0)},
      /*depends_out=*/ValueRange{slots_.token(cfg.n_tokens - 1)});
  if (compute_units_) {
    stage.setApplicableUnitsAttr(compute_units_);
  }

  OpBuilder b(stage.getBody(), stage.getBody()->end());
  assert(static_cast<int64_t>(chunk_input_types.size()) ==
             generic_op.getNumDpsInputs() &&
         chunk_input_types.size() == cfg.in_slot_types.size() &&
         "one chunk type and one in-slot per input");

  // Read each input's chunk unconditionally, from its in-slot.
  IRMapping mapping;
  for (auto [i, chunk_type] : llvm::enumerate(chunk_input_types)) {
    auto in_tensor = ktdf::ReadFromFifoOp::create(
        b, loc_, chunk_type, slots_.inSlot(static_cast<unsigned>(i)));
    mapping.map(generic_op.getInputs()[i], in_tensor.getResult());
  }

  // First linalg.generic: reduce the input chunks into a fresh tensor.empty.
  // This is always computed; the conditional below determines whether to
  // accumulate it against a prior partial result.
  Value empty_tensor =
      tensor::EmptyOp::create(b, loc_, output_tensor_type.getShape(),
                              output_tensor_type.getElementType());

  // An init that states the value the accumulator starts from is counted on
  // the first chunk only: every later chunk is combined with a partial that
  // already holds it.
  //
  //   %seed = scf.if condition { <copy of the init> } else { tensor.empty }
  if (auto scalar =
          ktdf::getReductionInitScalar(generic_op.getOutputs().front())) {
    auto seed_if = scf::IfOp::create(b, loc_, TypeRange{output_tensor_type},
                                     condition, /*withElseRegion=*/true);
    {
      OpBuilder then_bldr =
          OpBuilder::atBlockBegin(&seed_if.getThenRegion().front());
      Value init = arith::ConstantOp::create(
          then_bldr, loc_, SplatElementsAttr::get(output_tensor_type, scalar));
      scf::YieldOp::create(then_bldr, loc_, init);
    }
    {
      OpBuilder else_bldr =
          OpBuilder::atBlockBegin(&seed_if.getElseRegion().front());
      scf::YieldOp::create(else_bldr, loc_, empty_tensor);
    }
    empty_tensor = seed_if.getResult(0);
  }
  {
    mapping.map(generic_op.getOutputs().front(), empty_tensor);
    empty_tensor =
        cast<linalg::GenericOp>(b.clone(*generic_op.getOperation(), mapping))
            .getResult(0);
  }

  // Guard: on the first iteration (condition == true) the first generic result
  // is the final result.  On subsequent iterations it is combined with the
  // running partial accumulator read back from fifo_partial[0].
  //
  //   then: yield first_generic_result                   (no prior partial)
  //   else: partial ← read_from_fifo(fifo_partial[0])
  //         second_generic ← linalg.generic(partial, first_generic_result)
  //         yield second_generic_result
  auto if_op = scf::IfOp::create(b, loc_, TypeRange{output_tensor_type},
                                 condition, /*withElseRegion=*/true);
  {
    OpBuilder then_bldr =
        OpBuilder::atBlockBegin(&if_op.getThenRegion().front());
    scf::YieldOp::create(then_bldr, loc_, empty_tensor);
  }
  {
    OpBuilder else_bldr =
        OpBuilder::atBlockBegin(&if_op.getElseRegion().front());
    Value partial_tensor = ktdf::ReadFromFifoOp::create(
        else_bldr, loc_, output_tensor_type, slots_.partialSlot(0));

    // The second generic combines partial_tensor (ins) with the first generic
    // result (outs).  Both are output_tensor_type, so we need identity maps
    // for both operands and all-parallel iterators — the original generic_op
    // has a higher-rank input map and cannot be cloned directly here.
    int64_t out_rank = output_tensor_type.getRank();
    AffineMap id_map =
        AffineMap::getMultiDimIdentityMap(out_rank, else_bldr.getContext());
    SmallVector<utils::IteratorType> parallel_iters(
        static_cast<size_t>(out_rank), utils::IteratorType::parallel);
    SmallVector<AffineMap> indexing_maps = {id_map, id_map};
    auto combine_generic = linalg::GenericOp::create(
        else_bldr, loc_,
        /*resultTensorTypes=*/TypeRange{output_tensor_type},
        /*inputs=*/ValueRange{partial_tensor},
        /*outputs=*/ValueRange{empty_tensor},
        /*indexingMaps=*/indexing_maps,
        /*iteratorTypes=*/parallel_iters);

    // The merge is the combiner alone: the first generic has already applied
    // the rest of the body to this chunk, and the partial holds the chunks
    // before it reduced the same way.
    buildReductionMergeBody(generic_op, combine_generic);

    scf::YieldOp::create(else_bldr, loc_, combine_generic.getResult(0));
  }

  ktdf::WriteToFifoOp::create(b, loc_, if_op.getResult(0), slots_.outSlot(0));
}

void StageFactory::buildStoreStage(Value partial_memref,
                                   const ChunkPipelineConfig& cfg) {
  // token n_tokens-1: Compute → Store (ChunkPipelineConfig convention).
  auto stage = ktdf::StageOp::create(
      pipe_bldr_, loc_,
      /*depends_in=*/ValueRange{slots_.token(cfg.n_tokens - 1)},
      /*depends_out=*/ValueRange{});
  if (store_units_) {
    stage.setApplicableUnitsAttr(store_units_);
  }

  OpBuilder b(stage.getBody(), stage.getBody()->end());
  Value c0 = arith::ConstantIndexOp::create(b, loc_, 0);
  Value local_slot_idx = emitLocalSlotIdx(b, c0);

  auto dest_memref_type = cast<MemRefType>(partial_memref.getType());
  int64_t dest_rank = dest_memref_type.getRank();
  AffineMap dest_id =
      AffineMap::getMultiDimIdentityMap(dest_rank, b.getContext());
  SmallVector<Value> dest_indices;
  SmallVector<int64_t> dest_sizes;
  dest_indices.reserve(static_cast<size_t>(dest_rank));
  dest_sizes.reserve(static_cast<size_t>(dest_rank));
  dest_indices.push_back(local_slot_idx);
  dest_sizes.push_back(1);
  for (int64_t i = 1; i < dest_rank; ++i) {
    dest_indices.push_back(c0);
    dest_sizes.push_back(dest_memref_type.getDimSize(i));
  }

  for (unsigned i = 0; i < cfg.out_slot_types.size(); ++i) {
    Value fifo_out_slot = slots_.outSlot(i);
    auto fifo_type = cast<ktdf::FifoSlotType>(fifo_out_slot.getType());
    ktdf::DataTransferOp::create(
        b, loc_, fifo_out_slot, AffineMap{}, ValueRange{},
        ArrayRef<int64_t>{static_cast<int64_t>(fifo_type.getNumElements())},
        partial_memref, dest_id, dest_indices, dest_sizes);
  }
}

Value StageFactory::emitLocalSlotIdx(OpBuilder& bldr, Value c0) {
  Value c1 = arith::ConstantIndexOp::create(bldr, loc_, 1);
  Value sub = arith::SubIOp::create(bldr, loc_, batch_iv_, c0);
  return arith::DivSIOp::create(bldr, loc_, sub, c1);
}

auto StageFactory::findLoadStage(ktdf::PipelineOp pipeline,
                                 ktdf::StageOp compute_stage) -> StageOp {
  for (Value tok : compute_stage.getDependsIn()) {
    for (auto sibling : pipeline.getStages()) {
      if (sibling == compute_stage) continue;
      for (Value out_tok : sibling.getDependsOut()) {
        if (out_tok == tok) return sibling;
      }
    }
  }
  return {};
}

auto StageFactory::findStoreStage(ktdf::PipelineOp pipeline,
                                  ktdf::StageOp compute_stage) -> StageOp {
  for (Value tok : compute_stage.getDependsOut()) {
    for (auto sibling : pipeline.getStages()) {
      if (sibling == compute_stage) continue;
      for (Value in_tok : sibling.getDependsIn()) {
        if (in_tok == tok) return sibling;
      }
    }
  }
  return {};
}

auto StageFactory::findLoadTransfer(ktdf::StageOp load_stage,
                                    linalg::GenericOp generic_op,
                                    unsigned input)
    -> std::pair<ktdf::DataTransferOp, ktdf::ReadFromFifoOp> {
  auto read_from_fifo =
      generic_op.getInputs()[input].getDefiningOp<ktdf::ReadFromFifoOp>();
  if (!read_from_fifo) return {nullptr, nullptr};

  Value fifo_in = read_from_fifo.getFifoSlot();
  ktdf::DataTransferOp load_transfer;
  load_stage.getBody()->walk([&](ktdf::DataTransferOp dt) {
    if (dt.isSourceMemRef() && dt.isDestFifo() &&
        dt.getDestination() == fifo_in) {
      load_transfer = dt;
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return {load_transfer, read_from_fifo};
}

auto StageFactory::findStoreTransfer(ktdf::StageOp compute_stage,
                                     ktdf::StageOp store_stage,
                                     linalg::GenericOp generic_op)
    -> std::pair<ktdf::DataTransferOp, ktdf::WriteToFifoOp> {
  ktdf::WriteToFifoOp write_to_fifo;
  compute_stage.getBody()->walk([&](ktdf::WriteToFifoOp write) {
    if (write.getData() == generic_op.getResult(0)) {
      write_to_fifo = write;
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  if (!write_to_fifo) return {nullptr, nullptr};

  Value fifo_out = write_to_fifo.getFifoSlot();
  ktdf::DataTransferOp store_transfer;
  store_stage.getBody()->walk([&](ktdf::DataTransferOp dt) {
    if (dt.isSourceFifo() && dt.isDestMemRef() && dt.getSource() == fifo_out) {
      store_transfer = dt;
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return {store_transfer, write_to_fifo};
}

}  // namespace mlir::ktdf
