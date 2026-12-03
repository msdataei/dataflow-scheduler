//===-- ReductionUtils.h ----------------------------------------*- c++ -*-===//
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
// Utilities for reduction-related transforms.
//
// Analysis of a reduction linalg.generic:
//   findReductionSimdDims   — the reduction dims behind an input's trailing
//                             axes that hold one SIMD vector.
//   getDefaultComputeUnit,  — the compute unit whose vector lanes size a SIMD
//   findDefaultComputeUnit    vector.
//   findReductionCombiner   — how a result accumulates: the combiner C of
//                             C(f(inputs), g(acc)) (ReductionCombiner).
//   buildReductionMergeBody — the body that merges partial results by C
//                             alone.
//
// The Load / Compute / Store three-stage chunk pipeline:
//   FifoPrivateResult    — named-accessor wrapper for a ktdf.private result
//                          list produced by StageFactory::buildFifoPrivate.
//   ChunkPipelineConfig  — describes the FIFO slot layout and token count for
//                          one chunk-pipeline iteration.
//   ChunkLoadInput       — one input as the Load stage transfers it: its
//                          buffer and the dims it is chunked along.
//   StageFactory         — builds Load / Compute / Store stages inside a
//                          ktdf.pipeline body driven by a ChunkPipelineConfig.
//                          Also exposes static pipeline-shape query methods:
//                            findLoadStage     — upstream sibling via the
//                                                token chain.
//                            findStoreStage    — downstream sibling via the
//                                                token chain.
//                            findLoadTransfer  — trace an input's
//                                                memref→fifo_in path.
//                            findStoreTransfer — trace the fifo_out→memref
//                                                path.
//
// These helpers assume the Load / Compute / Store pipeline shape produced by
// StageCoarsening and are intentionally kept in the transform layer rather
// than the dialect utilities, because they encode pipeline-shape assumptions
// that do not hold in general.
//
//===----------------------------------------------------------------------===//

#ifndef DATAFLOW_SCHEDULER_DIALECT_KTDF_TRANSFORMS_REDUCTIONUTILS_H_
#define DATAFLOW_SCHEDULER_DIALECT_KTDF_TRANSFORMS_REDUCTIONUTILS_H_

#include <optional>
#include <utility>

#include "dataflow-scheduler/Dialect/KTDF/KTDF.h"
#include "dataflow-scheduler/Dialect/KTDFArch/Analysis/DeviceManager.h"
#include "dataflow-scheduler/Dialect/KTDFArch/Analysis/ResourceKinds.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Diagnostics.h"

namespace mlir::ktdf {

// ---------------------------------------------------------------------------
// Return the SIMD dims of the reduction for its first input: the loop
// dimensions behind the trailing axes of that input that together hold one
// SIMD vector of `simd_elements` elements, if they are reductions. For any
// other input, use the OpOperand overload below. The SIMD dims need not be the
// last axis alone; they can span several, e.g. [..., 64, 2] for a 128-element
// SIMD vector. The input may be a ranked tensor or a memref.
//
// The axes are taken from the last one back until their sizes reach
// `simd_elements` (or the axes run out). Unit axes are passed over, and a
// dynamic axis ends the SIMD dims. Returns an empty vector if the SIMD axes
// are parallel, or if one of them is not indexed by a plain loop
// dimension. The dims are returned innermost first.
//
// Fails on SIMD dims that are not supported: SIMD axes that mix reduction and
// parallel, or, for a memref input, SIMD axes that are not contiguous in memory
// (each stride the product of the sizes inside it).  The reason is appended to
// `emit_error()` if given; without it the failure is silent, e.g. for a pattern
// constraint that just does not match.
// ---------------------------------------------------------------------------
FailureOr<SmallVector<unsigned>> findReductionSimdDims(
    linalg::GenericOp generic_op, int64_t simd_elements,
    function_ref<InFlightDiagnostic()> emit_error = {});

// ---------------------------------------------------------------------------
// As above, for `input`, any DPS input of a reduction linalg.generic: the
// SIMD dims behind its own trailing axes, through its own indexing map. The
// overload above is this for the first input.
// ---------------------------------------------------------------------------
FailureOr<SmallVector<unsigned>> findReductionSimdDims(
    OpOperand& input, int64_t simd_elements,
    function_ref<InFlightDiagnostic()> emit_error = {});

// ---------------------------------------------------------------------------
// Return the default compute unit of `device`, whose vector lanes size a
// SIMD vector. Returns null if there is no device (the analysis has reported
// it) or if the device has no unambiguous default compute unit (an error is
// emitted on the device declaration).
// ---------------------------------------------------------------------------
ktdf_arch::ExecutionUnitOp getDefaultComputeUnit(
    const ktdf_arch::DefaultDevice& device);

// ---------------------------------------------------------------------------
// Return the default compute unit among `kinds`: the single exec_unit marked
// with feature::Compute. Returns null, without a diagnostic, if there is none
// or more than one.
//
// FIXME: Use ResourceKinds::getDefaultCompute once it is safe without a
//        default compute unit. Its cast_if_present on a `const Resource`
//        then returns a reference to a temporary, which ASan reports as a
//        stack-use-after-return.
// ---------------------------------------------------------------------------
ktdf_arch::ExecutionUnitOp findDefaultComputeUnit(
    const ktdf_arch::ResourceKinds& kinds);

// ---------------------------------------------------------------------------
// How one result of a reduction linalg.generic accumulates: the op that
// accumulates it, and the op, if any, the running value passes through on its
// way there.
// ---------------------------------------------------------------------------
struct ReductionCombiner {
  Operation* accumulates = nullptr;  // C: the op whose result is yielded
  unsigned running_operand = 0;  // the operand of C the running value reaches
  Operation* through = nullptr;  // g in C(f(inputs), g(acc)), or null
};

// ---------------------------------------------------------------------------
// Return the combiner of result `result` of `generic`, whose body yields it as
//   C(f(inputs...), g(acc))
// with the two operands of C in either order, where
//   - C is associative and commutative: addf/addi, mulf/muli,
//     maximumf/minimumf, maxnumf/minnumf, max/min si/ui, andi/ori/xori;
//   - f(inputs...) depends on no accumulator. It is any expression of the
//     inputs, or an input itself;
//   - g is absent, or is the math.absf of an absmax: C is a maxnumf or a
//     maximumf whose other operand is a math.absf too.
// or as math.fma(x, y, acc), the body of a contraction: that accumulates x * y
// with an addf, and is returned as `accumulates` with running_operand 2.
//
// Fails on any other body. The reason is appended to `emit_error()` if given;
// without it the failure is silent.
// ---------------------------------------------------------------------------
FailureOr<ReductionCombiner> findReductionCombiner(
    linalg::GenericOp generic, unsigned result,
    function_ref<InFlightDiagnostic()> emit_error = {});

// ---------------------------------------------------------------------------
// Give `merge` the body that merges partial results of `src`. `merge` is a
// linalg.generic with an empty region, whose inputs are one partial result per
// result of `src` and whose inits are one carried result per result of `src`.
// The body takes them in that order,
//   ^bb0(%partial_0, ..., %partial_n, %carried_0, ..., %carried_n)
// and yields, per result, its combiner over the two alone:
//   C(stand(partial), stand(carried)),  stand(v) = g(v) with a g, else v
// or addf(partial, carried) for a math.fma, whose combiner is an addf.
// Nothing of f is rebuilt, since every partial result has had it applied.
// The abs of an absmax is kept: every partial result is non-negative, so abs
// is the identity on it, and the merge keeps the maxnumf(absf, absf) form the
// absmax lowering recognizes.
//
// Every result of `src` must have a combiner (see findReductionCombiner).
// ---------------------------------------------------------------------------
void buildReductionMergeBody(linalg::GenericOp src, linalg::GenericOp merge);

// ---------------------------------------------------------------------------
// Result of StageFactory::buildFifoPrivate.
//
// Wraps the ktdf.private op and records the begin-offset of each group of
// results so callers can retrieve any slot or token by logical index without
// knowing the raw result-number layout.
//
// Yield order inside the ktdf.private body (and thus result order):
//   [in_slots... | partial_slots... | out_slots... | tokens...]
// ---------------------------------------------------------------------------
struct FifoPrivateResult {
  ktdf::PrivateOp priv_op;
  // Begin offset of each group in the PrivateOp result list.
  unsigned in_begin;
  unsigned partial_begin;
  unsigned out_begin;
  unsigned tok_begin;

  Value inSlot(unsigned i) { return priv_op.getResult(in_begin + i); }
  Value partialSlot(unsigned i) { return priv_op.getResult(partial_begin + i); }
  Value outSlot(unsigned i) { return priv_op.getResult(out_begin + i); }
  Value token(unsigned i) { return priv_op.getResult(tok_begin + i); }
};

// ---------------------------------------------------------------------------
// Describes the FIFO slot layout and token count for one chunk pipeline.
//
// Passed to StageFactory::buildFifoPrivate, buildLoadStage, buildComputeStage,
// and buildStoreStage so that explicit per-slot index arguments are no longer
// needed at every call site.
//
// Slot groups (parallel vectors; index i selects one logical slot within that
// group):
//   in_slot_types     — FifoSlotType for each input-chunk FIFO (Load →
//                       Compute): one per DPS input of the reduction, in
//                       input order
//   partial_slot_types— FifoSlotType for each partial-accum FIFO (Load →
//                       Compute, non-first iterations only); may be empty.
//   out_slot_types    — FifoSlotType for each result FIFO (Compute → Store)
//
// Token assignment (fixed convention used by all three stage builders):
//   token 0 … n_tokens-2 : Load → Compute synchronisation tokens
//   token n_tokens-1      : Compute → Store synchronisation token
//
// Currently the convention is n_tokens == 2: token 0 for Load→Compute and
// token 1 for Compute→Store.
// ---------------------------------------------------------------------------
struct ChunkPipelineConfig {
  SmallVector<ktdf::FifoSlotType> in_slot_types;
  SmallVector<ktdf::FifoSlotType> partial_slot_types;
  SmallVector<ktdf::FifoSlotType> out_slot_types;
  unsigned n_tokens = 0;
};

// ---------------------------------------------------------------------------
// One input of a chunk pipeline, as the Load stage transfers it into its
// in-slot: a chunk of `memref`, cut along `input_dims`.
//
// `input_dims` holds the input tensor dim each chunked reduction loop dim
// indexes, in the order of the chunk sizes and loop IVs passed to
// StageFactory::buildLoadStage. Each input has its own, since the inputs of
// one reduction need not be indexed alike (e.g. `k` is the trailing axis of
// A[m, k] and the leading one of B[k, n]).
// ---------------------------------------------------------------------------
struct ChunkLoadInput {
  Value memref;
  MemRefType memref_type;
  SmallVector<unsigned> input_dims;
};

// ---------------------------------------------------------------------------
// StageFactory: builds the Load / Compute / Store stages of one chunk-pipeline
// iteration inside a ktdf.pipeline body.
//
// Usage sequence:
//   1. Construct with the pipeline body builder, location, batch IV, and
//      per-stage applicable-unit attributes.
//   2. Call buildFifoPrivate(cfg) to allocate FIFO slots and tokens described
//      by ChunkPipelineConfig cfg; it returns a FifoPrivateResult with named
//      accessors.
//   3. Call setSlots() with that result so the stage builders can address
//      any slot or token by index.
//   4. Call buildLoadStage(…, cfg), buildComputeStage(…, cfg),
//      buildStoreStage(…, cfg) in order.
//
// The ChunkPipelineConfig carries all slot-type lists and the token count, so
// no per-slot index arguments need to be passed to the stage builders.
//
// The local slot index arithmetic (batch_iv → local slot index) is encapsulated
// in emitLocalSlotIdx() and never needs to be passed as a parameter.
//
// This class can be reused whenever a 3-stage Load / Compute / Store pipeline
// is required.
// ---------------------------------------------------------------------------
class StageFactory {
 public:
  // -------------------------------------------------------------------------
  // Records the pipeline body builder, location, batch induction variable,
  // and per-stage applicable-unit attributes.  Does not emit any IR.
  // -------------------------------------------------------------------------
  StageFactory(OpBuilder& pipe_bldr, Location loc, Value batch_iv,
               ArrayAttr load_units, ArrayAttr compute_units,
               ArrayAttr store_units)
      : pipe_bldr_(pipe_bldr),
        loc_(loc),
        batch_iv_(batch_iv),
        load_units_(load_units),
        compute_units_(compute_units),
        store_units_(store_units) {}

  // -------------------------------------------------------------------------
  // Emit a ktdf.private op that yields FIFO slots and tokens in the order:
  //   [in_slots... | partial_slots... | out_slots... | tokens...]
  //
  // The layout is driven entirely by cfg:
  //   cfg.in_slot_types.size()      in-slots
  //   cfg.partial_slot_types.size() partial-slots (skipped if empty)
  //   cfg.out_slot_types.size()     out-slots
  //   cfg.n_tokens                  ktdf.token values
  //
  // Returns a FifoPrivateResult whose named accessors (inSlot, partialSlot,
  // outSlot, token) index into the corresponding group.  Call setSlots() with
  // the result before invoking any stage builder.
  // -------------------------------------------------------------------------
  FifoPrivateResult buildFifoPrivate(const ChunkPipelineConfig& cfg);

  // Bind the FifoPrivateResult produced by buildFifoPrivate() into the
  // factory.  Must be called before any of the stage builders.
  void setSlots(FifoPrivateResult slots) { slots_ = slots; }

  // -------------------------------------------------------------------------
  // Emit the Load stage inside a chunk pipeline.
  //
  // For each input i: transfers its chunk slice from inputs[i].memref into
  // in-slot i (inputs[i].memref → fifo_in[i]). There is one input per slot in
  // cfg.in_slot_types.
  //
  // For each slot in cfg.partial_slot_types: on non-first iterations
  // (!condition) transfers the running partial accumulator from partial_memref
  // into the corresponding partial-slot (partial_memref → fifo_partial[i]).
  // If cfg.partial_slot_types is empty the scf.if guard is not emitted.
  //
  // Token assignment follows the ChunkPipelineConfig convention:
  //   token 0 : Load → Compute (depends_out).
  //
  // Parameters:
  //   condition          — i1 value; true on the first chunk iteration.
  //   inputs             — each input's source buffer, its type, and the
  //                        input dims that are being chunked, one per chunked
  //                        reduction loop dim.
  //   partial_memref     — local memory buffer reused as the partial
  //                        accumulator.
  //   output_memref_type — type of partial_memref (cached to avoid re-cast).
  //   chunk_sizes        — size of one chunk along each chunked loop dim.
  //   dim_ivs            — loop IVs (or c0) for each chunked loop dim.
  //   cfg                — slot layout and token count for this pipeline.
  //
  // Input memref layout: dim-0 is the batch/local slot index; dims 1..rank-1
  // correspond to input tensor dims 0..rank-2.  For chunked dims the
  // source offset is encoded as iv_j * chunk_size[j] in the AffineMap (to
  // avoid emitting arith.muli, which the backend does not accept as an index).
  // -------------------------------------------------------------------------
  void buildLoadStage(Value condition, ArrayRef<ChunkLoadInput> inputs,
                      Value partial_memref, MemRefType output_memref_type,
                      ArrayRef<int64_t> chunk_sizes, ArrayRef<Value> dim_ivs,
                      const ChunkPipelineConfig& cfg);

  // -------------------------------------------------------------------------
  // Emit the Compute stage inside a chunk pipeline.
  //
  // Reads each input's chunk from its fifo_in[i] unconditionally, then runs a
  // first cloned linalg.generic over them against a fresh tensor.empty to
  // produce an intermediate partial result.
  //
  // When the generic's init states the value its accumulator starts from (a
  // splat arith.constant), that value is applied exactly once:
  // the first chunk starts from a copy of the init and every later one from a
  // tensor.empty, through `scf.if condition`.
  //
  // A runtime branch on condition then selects the final output:
  //   - condition == true  (first iteration):
  //       yield the first generic result directly (no prior partial).
  //   - condition == false (subsequent iterations):
  //       read the running partial from fifo_partial[0], merge it into the
  //       first generic result with a second linalg.generic (input=partial,
  //       output=first generic result) whose body is the reduction's combiner
  //       alone (see buildReductionMergeBody), and yield its result.
  //
  // The conditional result is written to fifo_out[0] (unconditional).
  //
  // Token assignment follows the ChunkPipelineConfig convention:
  //   token 0             : Load → Compute (depends_in).
  //   token n_tokens-1    : Compute → Store (depends_out).
  //
  // Parameters:
  //   condition               — i1 value; true on the first chunk iteration.
  //   chunk_input_types       — tensor type of one chunk of each input, in
  //                             DPS input order.
  //   output_tensor_type      — tensor type for the reduction result.
  //   generic_op              — original linalg.generic to clone. Its result
  //                             must have a combiner (findReductionCombiner).
  //   cfg                     — slot layout and token count for this pipeline.
  // -------------------------------------------------------------------------
  void buildComputeStage(Value condition,
                         ArrayRef<RankedTensorType> chunk_input_types,
                         RankedTensorType output_tensor_type,
                         linalg::GenericOp generic_op,
                         const ChunkPipelineConfig& cfg);

  // -------------------------------------------------------------------------
  // Emit the Store stage inside a chunk pipeline.
  //
  // For each slot in cfg.out_slot_types: unconditionally reads the reduction
  // result from fifo_out[i] and writes it back to partial_memref (the local
  // memory partial-accumulation buffer).
  //
  // Token assignment follows the ChunkPipelineConfig convention:
  //   token n_tokens-1 : Compute → Store (depends_in).
  //
  // Parameters:
  //   partial_memref — local memory destination buffer (the same one the Load
  //                    stage reads the running partial result from).
  //   cfg            — slot layout and token count for this pipeline.
  // -------------------------------------------------------------------------
  void buildStoreStage(Value partial_memref, const ChunkPipelineConfig& cfg);

  // -------------------------------------------------------------------------
  // Pipeline-shape query methods.
  //
  // These static methods assume the Load / Compute / Store three-stage
  // pipeline shape produced by StageCoarsening.
  // -------------------------------------------------------------------------

  /// Find the sibling stage of `compute_stage` inside `pipeline` that is
  /// upstream (the Load stage) — i.e. the sibling whose `depends_out` token
  /// appears in `compute_stage`'s `depends_in`.
  /// Returns a null StageOp if not found.
  static auto findLoadStage(ktdf::PipelineOp pipeline,
                            ktdf::StageOp compute_stage) -> StageOp;

  /// Find the sibling stage of `compute_stage` inside `pipeline` that is
  /// downstream (the Store stage) — i.e. the sibling that consumes a token
  /// from `compute_stage`'s `depends_out`.
  /// Returns a null StageOp if not found.
  static auto findStoreStage(ktdf::PipelineOp pipeline,
                             ktdf::StageOp compute_stage) -> StageOp;

  /// Trace the data path of DPS input `input` of a reduction linalg.generic:
  ///   generic.inputs[input] ← ReadFromFifoOp(fifo_in) ←
  ///   DataTransferOp(src=input_memref, dst=fifo_in) in load_stage
  ///
  /// Returns {load_transfer, read_from_fifo}, or {nullptr, nullptr} on
  /// failure.
  static auto findLoadTransfer(ktdf::StageOp load_stage,
                               linalg::GenericOp generic_op, unsigned input)
      -> std::pair<ktdf::DataTransferOp, ktdf::ReadFromFifoOp>;

  /// Trace the output data path for a reduction linalg.generic:
  ///   generic.result(0) → WriteToFifoOp(fifo_out) →
  ///   DataTransferOp(src=fifo_out, dst=partial_memref) in store_stage
  ///
  /// Returns {store_transfer, write_to_fifo}, or {nullptr, nullptr} on
  /// failure.
  static auto findStoreTransfer(ktdf::StageOp compute_stage,
                                ktdf::StageOp store_stage,
                                linalg::GenericOp generic_op)
      -> std::pair<ktdf::DataTransferOp, ktdf::WriteToFifoOp>;

 private:
  // -------------------------------------------------------------------------
  // Emit (batch_iv_ - 0) / 1 — the normalised affine form expected by the
  // backend for local-slot index arithmetic.
  //
  // c0 must be emitted by the caller inside the stage body (ktdf.pipeline
  // only allows ktdf.stage and ktdf.private as immediate children, so
  // constants cannot be emitted at pipeline scope).
  // -------------------------------------------------------------------------
  Value emitLocalSlotIdx(OpBuilder& b, Value c0);

  OpBuilder& pipe_bldr_;  // Builder positioned at the pipeline body end.
  Location loc_;          // Location for all emitted ops.
  Value batch_iv_;        // Outer batch scf.for induction variable.
  ArrayAttr load_units_;  // applicable_units for the Load stage (may be null).
  ArrayAttr
      compute_units_;  // applicable_units for the Compute stage (may be null).
  ArrayAttr
      store_units_;  // applicable_units for the Store stage (may be null).

  // Slot/token result wrapper bound via setSlots(); all stage builders address
  // slots and tokens through the FifoPrivateResult named accessors.
  FifoPrivateResult slots_;
};

}  // namespace mlir::ktdf

#endif  // DATAFLOW_SCHEDULER_DIALECT_KTDF_TRANSFORMS_REDUCTIONUTILS_H_
