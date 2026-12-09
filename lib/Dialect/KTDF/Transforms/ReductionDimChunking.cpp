//===-- ReductionDimChunking.cpp --------------------------------*- c++ -*-===//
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
// ReductionDimChunking: split reduction dimensions of the inner linalg.generic
// into sequential chunks so that each chunk fits in the hardware FIFO path.
//
// When the chunk count is inferred from the threshold (--num-chunks not given),
// chunking uses a GCD-based outer-to-inner strategy: starting from the
// outermost reduction dimension, each step absorbs gcd(dim_size, remaining)
// into that dimension and passes remaining/gcd inward.  Dimensions with a
// symbolic (dynamic) size are skipped.  The SIMD dims — the reduction dims
// behind the trailing axes of any input that hold one SIMD vector (the default
// compute unit's vector lanes) — are excluded before distribution begins,
// except the outermost SIMD dim of an input when it holds more than one SIMD
// vector: it takes the chunk count last, and only in chunks of whole SIMD
// vectors.  The SIMD dims can span several axes, e.g. [..., 32, 2] for a
// 64-element SIMD vector.  The threshold budgets the bytes of every input of a
// chunk together.
//
// When --num-chunks is given explicitly, multi-dim chunking is applied using
// one value per reduction dimension (in iterator-type order); one nested
// scf.for is emitted per dim; dims with chunk count 1 produce no loop.  The
// counts must not split a SIMD vector of any input: each chunk holds whole SIMD
// vectors.
//
// A reduction may have several inputs.  Each is chunked along the dims its
// chunked loop dims index, through its own indexing map, and gets an in-slot
// of its own.  Every chunked loop dim must index every input; an input that
// would stay whole (a broadcast operand) is rejected.  A contraction, such as
// a MatMul, is chunked like any other reduction, except one with a broadcast
// input, which is left as it is.
//
// The pass operates on the shape produced by StageCoarsening.  It expects a
// top-level ktdf.pipeline with three sibling stages:
//
//   stage-0 (Load)   : global memory → local memory
//   stage-1 (Compute): outer scf.for (batch) whose body is a single inner
//                       ktdf.pipeline with three stages:
//                         stage-a (Load)   : local memory → FIFO
//                         stage-b (Compute): linalg.generic reduce
//                         stage-c (Store)  : FIFO → local memory
//   stage-2 (Store)  : local memory → global memory
//
// The transformation replaces the single inner ktdf.pipeline with nested
// scf.for loops — one per reduction dimension that has more than one chunk.
// Dimensions whose num_chunks==1 produce no loop (the single chunk covers
// the entire dimension).  Each innermost iteration contains one ktdf.pipeline
// with three stages built by ktdf::StageFactory (see ReductionUtils.h).  It is
// marked modulo(size: 1): each chunk reads the partial result the previous one
// stored, so chunk iterations must not overlap.
// The reduction body must accumulate with an associative and commutative
// combiner over the accumulator and an expression of the inputs, such as
// acc + x * x or the max of abs values of an absmax, or be a math.fma(x, y,
// acc), which accumulates with an addf.  Chunks are merged by that combiner
// alone (ktdf::buildReductionMergeBody), since each chunk's result has had the
// rest of the body applied already; any other body is rejected.
// First-vs-rest accumulation behaviour is selected at runtime via
// %condition = AND(iv_j == 0 for all active chunk loop IVs):
//
//   Load stage   : transfers each input's current chunk slice (memref →
//                  fifo_in of that input).
//                  When !condition, also transfers the partial accumulator
//                  (local memory output buffer → fifo_partial) so the
//                  Compute stage can read it back.
//   Compute stage: unconditionally reads every fifo_in and runs a first
//                  linalg.generic into tensor.empty (on the first chunk, into
//                  a copy of the init when that is a splat constant).  Then
//                  branches on condition:
//                    then (first iter): yield first generic result.
//                    else (later iters): read fifo_partial, merge it into
//                      the first result with a second linalg.generic
//                      (input=partial, output=first result) whose body is
//                      the combiner alone, yield its result.
//                  The conditional result is written to fifo_out.
//   Store stage  : unconditionally writes fifo_out back to the local memory
//                  output buffer.
//
// The existing local memory output buffer (discovered via the original Store
// stage's data_transfer destination) is reused as the partial-accumulation
// buffer; no new memref is allocated.
//
//===----------------------------------------------------------------------===//

#include <mlir/Dialect/Linalg/IR/LinalgInterfaces.h>

#include <memory>
#include <optional>

#include "dataflow-scheduler/Dialect/KTDF/Analysis/ReductionChunkAnalysis.h"
#include "dataflow-scheduler/Dialect/KTDF/Transforms/Passes.h"
#include "dataflow-scheduler/Dialect/KTDF/Transforms/ReductionUtils.h"
#include "dataflow-scheduler/Dialect/KTDF/Utils/Utils.h"
#include "dataflow-scheduler/Transforms/Utils/Utils.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/Support/DebugLog.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Pass/Pass.h"

#define PASS_NAME "reduction-dim-chunking"
#define DEBUG_TYPE PASS_NAME

using namespace mlir;
using namespace mlir::ktdf;

namespace mlir::ktdf {
#define GEN_PASS_DEF_REDUCTIONDIMCHUNKINGPASS
#include "dataflow-scheduler/Dialect/KTDF/Transforms/Passes.h.inc"
}  // namespace mlir::ktdf

static llvm::cl::opt<bool> DisableThisPass(
    "disable-" PASS_NAME, llvm::cl::desc("Disable Reduction Dim Chunking pass"),
    llvm::cl::init(false));

namespace {

// ---------------------------------------------------------------------------
// Helper: find the unique linalg.generic with a reduction iterator inside a
// ktdf.stage body.  Returns nullptr if not found.
// ---------------------------------------------------------------------------
static linalg::GenericOp findReductionGenericOp(ktdf::StageOp stage) {
  linalg::GenericOp found;
  stage.getBody()->walk([&](linalg::GenericOp generic) {
    for (auto it : generic.getIteratorTypesArray()) {
      if (it == utils::IteratorType::reduction) {
        found = generic;
        return WalkResult::interrupt();
      }
    }
    return WalkResult::advance();
  });
  return found;
}

// ---------------------------------------------------------------------------
// Helper: whether cutting SIMD reduction dim `dim` of `generic_op` into
// `num_chunks` chunks would split a SIMD vector of one input, so that a chunk
// would not hold whole SIMD vectors.  `simd_dims` is findReductionSimdDims of
// that input, innermost first, and `simd_elements` the size of its SIMD
// vector; callers ask once per input.  Only the outermost of the SIMD dims can
// be chunked, and only into chunks that, with the dims inside it, hold a whole
// number of SIMD vectors: e.g. a 256-wide SIMD dim cut into 4 chunks of 64
// elements, one SIMD vector each, but not [32, 2] SIMD dims cut along the 32.
// A dim that is not a SIMD dim of that input splits none.
// ---------------------------------------------------------------------------
static bool splitsSimdVector(linalg::GenericOp generic_op,
                             ArrayRef<unsigned> simd_dims, unsigned dim,
                             int64_t num_chunks, int64_t simd_elements) {
  if (!llvm::is_contained(simd_dims, dim)) return false;
  if (dim != simd_dims.back()) return true;

  const auto loop_ranges = generic_op.getStaticLoopRanges();
  int64_t chunk_elements = loop_ranges[dim] / num_chunks;
  for (unsigned inner : simd_dims.drop_back())
    chunk_elements *= loop_ranges[inner];
  return chunk_elements % simd_elements != 0;
}

// ---------------------------------------------------------------------------
// Helper: the input dim each of `loop_dims` indexes, per DPS input of
// `generic_op`: result[i][j] is the dim of input i that loop dim loop_dims[j]
// indexes.  Each input is cut along dims of its own, since the inputs of one
// reduction need not be indexed alike (e.g. `k` is the trailing axis of
// A[m, k] and the leading one of B[k, n]).
//
// Fails, with the reason appended to `emit_error()`, when an input is not
// indexed by a projected permutation, or when a loop dim does not index every
// input: an input that would stay whole while the others are chunked (a
// broadcast operand) is not supported.
// ---------------------------------------------------------------------------
static FailureOr<SmallVector<SmallVector<unsigned>>> mapChunkDimsToInputs(
    linalg::GenericOp generic_op, ArrayRef<unsigned> loop_dims,
    function_ref<InFlightDiagnostic()> emit_error) {
  SmallVector<SmallVector<unsigned>> inputs_dims;
  for (OpOperand* input : generic_op.getDpsInputOperands()) {
    const unsigned operand = input->getOperandNumber();
    AffineMap input_map = generic_op.getMatchingIndexingMap(input);
    if (!input_map.isProjectedPermutation()) {
      emit_error() << "input " << operand
                   << " of the reduction is not indexed by a projected "
                      "permutation, so its chunk cannot be sliced";
      return failure();
    }

    SmallVector<unsigned>& input_dims = inputs_dims.emplace_back();
    for (unsigned dim : loop_dims) {
      std::optional<unsigned> input_dim = input_map.getResultPosition(
          getAffineDimExpr(dim, generic_op.getContext()));
      if (!input_dim) {
        emit_error() << "reduction loop dim " << dim << " does not index input "
                     << operand << ", so it cannot be chunked";
        return failure();
      }
      input_dims.push_back(*input_dim);
    }
  }
  return inputs_dims;
}

// ---------------------------------------------------------------------------
// Helper: whether `generic_op` has a broadcast input, one that some reduction
// dim does not index (e.g. `scale` in sum_k(x[b, k, n] * scale[b, n])).
// ---------------------------------------------------------------------------
static bool hasBroadcastInput(linalg::GenericOp generic_op) {
  SmallVector<unsigned> reduction_dims;
  generic_op.getReductionDims(reduction_dims);
  return llvm::any_of(generic_op.getDpsInputOperands(), [&](OpOperand* input) {
    AffineMap input_map = generic_op.getMatchingIndexingMap(input);
    return llvm::any_of(reduction_dims, [&](unsigned dim) {
      return !input_map.isFunctionOfDim(dim);
    });
  });
}

// ---------------------------------------------------------------------------
// Pass implementation
// ---------------------------------------------------------------------------
struct ReductionDimChunkingPass
    : public ktdf::impl::ReductionDimChunkingPassBase<
          ReductionDimChunkingPass> {
  using ReductionDimChunkingPassBase<
      ReductionDimChunkingPass>::ReductionDimChunkingPassBase;

  void runOnOperation() override {
    if (DisableThisPass) return;
    LDBG(1) << "========= " PASS_NAME " =========";

    // The SIMD vector size comes from the default compute unit's vector lanes.
    compute_ = getDefaultComputeUnit(getAnalysis<ktdf_arch::DefaultDevice>());
    if (!compute_) {
      signalPassFailure();
      return;
    }

    ModuleOp module = getOperation();
    if (failed(transformModule(module))) signalPassFailure();
  }

 private:
  // The default compute unit, whose vector lanes give the SIMD vector size.
  ktdf_arch::ExecutionUnitOp compute_;

  // -----------------------------------------------------------------------
  // Walk the module for linalg.generic ops that have at least one reduction
  // iterator.  For each such op, locate the immediately enclosing ktdf.stage
  // (the Compute stage) and collect unique stages into a list.  The list is
  // processed after the walk to avoid mutating IR while walking.
  // -----------------------------------------------------------------------
  LogicalResult transformModule(ModuleOp module) {
    // Use a DenseSet to avoid O(n²) duplicate checks.
    llvm::DenseSet<ktdf::StageOp> seen;
    SmallVector<ktdf::StageOp> compute_stages;
    module.walk([&](linalg::GenericOp generic) {
      // Check if this generic has a reduction iterator.
      bool has_reduction = false;
      for (auto it : generic.getIteratorTypesArray()) {
        if (it == utils::IteratorType::reduction) {
          has_reduction = true;
          break;
        }
      }
      if (!has_reduction) return WalkResult::advance();

      // linalg.generic is always directly nested inside a ktdf.stage
      // (structural invariant enforced by StageCoarsening).
      auto stage = generic->getParentOfType<ktdf::StageOp>();
      assert(stage && "linalg.generic not inside a ktdf.stage");

      if (seen.insert(stage).second) compute_stages.push_back(stage);
      return WalkResult::advance();
    });

    for (auto compute_stage : compute_stages)
      if (failed(transformPipeline(compute_stage))) return failure();

    return success();
  }

  // -----------------------------------------------------------------------
  // Entry point for one Compute stage.  Determines the reduction dims, chunk
  // counts, and per-dim chunk sizes, then delegates to rewriteComputeStage().
  // -----------------------------------------------------------------------
  LogicalResult transformPipeline(ktdf::StageOp compute_stage) {
    // Stages are always direct children of a pipeline.
    auto inner_pipeline = cast<ktdf::PipelineOp>(compute_stage->getParentOp());

    // Verify there is exactly one inner pipeline inside the parent region.
    unsigned inner_pipeline_count = 0;
    inner_pipeline->getParentRegion()->walk<WalkOrder::PreOrder>(
        [&](ktdf::PipelineOp) {
          ++inner_pipeline_count;
          return WalkResult::skip();
        });
    assert(inner_pipeline_count == 1 &&
           "expected exactly 1 inner pipeline in parent region");

    ktdf::StageOp load_stage =
        StageFactory::findLoadStage(inner_pipeline, compute_stage);
    assert(load_stage && "could not find load stage upstream of compute stage");

    ktdf::StageOp store_stage =
        StageFactory::findStoreStage(inner_pipeline, compute_stage);
    assert(store_stage &&
           "could not find store stage downstream of compute stage");

    // Locate the linalg.generic with a reduction iterator.
    linalg::GenericOp generic_op = findReductionGenericOp(compute_stage);
    assert(generic_op && "no reduction linalg.generic in compute stage");

    // A contraction is chunked like any other reduction, except one with a
    // broadcast input, which no chunked dim may leave whole. Such a
    // contraction is left as it is, for the contraction lowering, rather than
    // rejected.
    if (ktdf::isContraction(generic_op) && hasBroadcastInput(generic_op)) {
      LDBG() << "ignoring contraction with a broadcast input";
      return success();
    }

    // ------------------------------------------------------------------
    // Determine reduction dims and per-dim chunk sizes.
    //
    // Threshold path (numChunks empty): GCD-based outer-to-inner chunking
    // across all reduction dims; dynamic dims are skipped; the SIMD
    // reduction dims are excluded, except the outermost SIMD dim of an input
    // when it holds more than one SIMD vector, which can be cut last, into
    // chunks of whole SIMD vectors.
    //
    // Explicit path (numChunks non-empty): one value per reduction dim;
    // nested scf.for loops; dims with count 1 produce no loop; the counts
    // must not split a SIMD vector of any input.
    // ------------------------------------------------------------------
    ReductionChunkResult reduction_chunk;

    // Chunk sizes are chosen in loop space; rewriteComputeStage maps each
    // chunked loop dim to the dim it indexes in each input.
    generic_op.getReductionDims(reduction_chunk.reduction_dims);

    // The SIMD dims of each input: the reduction dims behind its trailing
    // axes that hold one SIMD vector of its element type. They are reduced in
    // place, so never chunked across a SIMD vector. The inputs need not agree,
    // since each has trailing axes of its own under its own map; simd_dims is
    // their union.
    struct InputSimdDims {
      SmallVector<unsigned> dims;  // innermost first
      int64_t elements;            // elements in one SIMD vector
    };
    SmallVector<InputSimdDims> input_simd_dims;
    SmallVector<unsigned> simd_dims;
    for (OpOperand* input : generic_op.getDpsInputOperands()) {
      const int64_t simd_elements = scheduler::getVectorLanes(
          mlir::getElementTypeOrSelf(input->get().getType()), compute_);
      FailureOr<SmallVector<unsigned>> found_simd_dims = findReductionSimdDims(
          *input, simd_elements,
          [&] { return generic_op.emitError(PASS_NAME) << ": "; });
      if (failed(found_simd_dims)) return failure();
      for (unsigned dim : *found_simd_dims)
        if (!llvm::is_contained(simd_dims, dim)) simd_dims.push_back(dim);
      input_simd_dims.push_back({std::move(*found_simd_dims), simd_elements});
    }

    // Whether cutting `dim` into `num_chunks` chunks would split a SIMD vector
    // of any input.
    auto splits_simd_vector = [&](unsigned dim, int64_t num_chunks) {
      return llvm::any_of(input_simd_dims, [&](const InputSimdDims& simd) {
        return splitsSimdVector(generic_op, simd.dims, dim, num_chunks,
                                simd.elements);
      });
    };

    if (numChunks.empty()) {
      // Auto-infer via analysis — GCD-based outer-to-inner chunking.

      // Collect all reduction dims, excluding the SIMD ones of every input.
      // They index the trailing input axes, which under a non-identity map
      // are not necessarily the innermost loop dims.  The exception is a dim
      // that is the outermost SIMD dim of every input it is a SIMD dim of,
      // and that holds more than one SIMD vector: it can be cut into chunks
      // of whole SIMD vectors.  It is offered the chunk count after the other
      // dims, so that it is cut only where they cannot take all of it.  A SIMD
      // dim that holds a single vector (e.g. the 64 of [..., 4, 64], or the 2
      // of [..., 4, 2, 32]) cannot be cut at all, and stays excluded.
      const auto static_ranges = generic_op.getStaticLoopRanges();
      auto can_cut_in_whole_vectors = [&](unsigned dim) {
        const int64_t size = static_ranges[dim];
        if (ShapedType::isDynamic(size)) return false;
        for (int64_t chunks = 2; chunks <= size; ++chunks) {
          if (size % chunks == 0 && !splits_simd_vector(dim, chunks))
            return true;
        }
        return false;
      };
      SmallVector<unsigned> outer_simd_dims;
      llvm::erase_if(reduction_chunk.reduction_dims, [&](unsigned dim) {
        if (!llvm::is_contained(simd_dims, dim)) return false;
        if (llvm::all_of(input_simd_dims,
                         [&](const InputSimdDims& simd) {
                           return !llvm::is_contained(simd.dims, dim) ||
                                  simd.dims.back() == dim;
                         }) &&
            can_cut_in_whole_vectors(dim))
          outer_simd_dims.push_back(dim);
        return true;
      });
      llvm::append_range(reduction_chunk.reduction_dims, outer_simd_dims);
      if (reduction_chunk.reduction_dims.empty()) {
        LDBG(1) << PASS_NAME
            ": could not find a chunkable reduction dimension — skipping";
        return success();
      }

      auto result = analyzeReductionChunks(generic_op, chunkSizeThreshold);
      if (!result) {
        inner_pipeline.emitError(PASS_NAME
                                 ": ReductionChunkAnalysis could not infer "
                                 "chunk count");
        return failure();
      }

      // The analysis sizes every reduction dim; distribute the chunk count
      // over the chunkable ones only, so the excluded dims take none of it.
      const auto loop_ranges = generic_op.getStaticLoopRanges();
      for (unsigned dim : reduction_chunk.reduction_dims)
        reduction_chunk.red_dim_sizes.push_back(loop_ranges[dim]);
      auto chunk_dims =
          computeChunkDims(generic_op, reduction_chunk.reduction_dims,
                           result->num_chunks, splits_simd_vector);
      if (!chunk_dims) {
        inner_pipeline.emitError(
            PASS_NAME
            ": chunk count could not be fully distributed across the "
            "chunkable reduction dimensions");
        return failure();
      }

      reduction_chunk.num_chunks = result->num_chunks;
      reduction_chunk.chunk_sizes = std::move(*chunk_dims);

      // An outermost SIMD dim takes part only where it is cut: one left
      // whole is not a chunked dim, so drop it from the three parallel lists.
      //
      // The loop walks the indices backwards, n-1 down to 0, so that erasing
      // entry j does not shift the entries still to visit, which are all
      // before it.  `j-- > 0` tests j and then decrements it, so the body sees
      // n-1, ..., 0, and an empty list runs no iteration; the index is
      // unsigned, so `j >= 0` would never end.
      for (size_t j = reduction_chunk.reduction_dims.size(); j-- > 0;) {
        if (!llvm::is_contained(outer_simd_dims,
                                reduction_chunk.reduction_dims[j]) ||
            reduction_chunk.chunk_sizes[j] != reduction_chunk.red_dim_sizes[j])
          continue;
        reduction_chunk.reduction_dims.erase(
            reduction_chunk.reduction_dims.begin() + j);
        reduction_chunk.red_dim_sizes.erase(
            reduction_chunk.red_dim_sizes.begin() + j);
        reduction_chunk.chunk_sizes.erase(reduction_chunk.chunk_sizes.begin() +
                                          j);
      }
    } else {
      // User-supplied --num-chunks path: collect reduction dims and validate.
      if (reduction_chunk.reduction_dims.empty()) {
        inner_pipeline.emitError(PASS_NAME
                                 ": could not find reduction dimension");
        return failure();
      }

      if (numChunks.size() != reduction_chunk.reduction_dims.size()) {
        inner_pipeline.emitError(
            llvm::Twine(PASS_NAME ": numChunks has ") +
            llvm::Twine(numChunks.size()) + " entries but there are " +
            llvm::Twine(reduction_chunk.reduction_dims.size()) +
            " reduction dims");
        return failure();
      }

      const auto loop_ranges = generic_op.getStaticLoopRanges();
      for (size_t j = 0; j < reduction_chunk.reduction_dims.size(); ++j) {
        const auto dim = reduction_chunk.reduction_dims[j];
        const auto dim_size = loop_ranges[dim];
        reduction_chunk.red_dim_sizes.push_back(dim_size);
        if (dim_size == ShapedType::kDynamic) {
          LDBG(1) << PASS_NAME
                  << ": dynamic reduction size not yet supported — skipping";
          return success();
        }
        unsigned nchunk = numChunks[j];
        if (nchunk > 1 && splits_simd_vector(dim, nchunk))
          return inner_pipeline.emitError(PASS_NAME)
                 << ": num-chunks gives " << nchunk
                 << " chunks to reduction dim " << dim
                 << ", which would split a SIMD vector";
        if (nchunk == 0 || dim_size % nchunk != 0) {
          LDBG(1) << PASS_NAME ": num_chunks=" << nchunk
                  << " does not evenly divide dim " << dim
                  << " size=" << dim_size << " — skipping";
          return success();
        }
        reduction_chunk.chunk_sizes.push_back(dim_size /
                                              static_cast<int64_t>(nchunk));
      }
    }

    // Collect per-dim chunk counts in reduction-dim order.
    SmallVector<int64_t> per_dim_num_chunks;
    if (numChunks.empty()) {
      // Auto-inferred path: derive per-dim count from dim_size / chunk_size.
      for (size_t j = 0; j < reduction_chunk.reduction_dims.size(); ++j) {
        const int64_t dim_size = reduction_chunk.red_dim_sizes[j];
        // Dynamic dims were skipped by computeChunkDims (chunk_sizes[j] left
        // at kDynamic) — treat as 1 chunk (no loop emitted).
        if (dim_size == ShapedType::kDynamic)
          per_dim_num_chunks.push_back(1);
        else
          per_dim_num_chunks.push_back(dim_size /
                                       reduction_chunk.chunk_sizes[j]);
      }
    } else {
      for (unsigned nc : numChunks)
        per_dim_num_chunks.push_back(static_cast<int64_t>(nc));
    }

    LDBG(1) << PASS_NAME ": num_reduction_dims="
            << reduction_chunk.reduction_dims.size();

    // One chunk on every dimension leaves the reduction as it is: the rewrite
    // below would rebuild the pipeline to emit the same program, differing only
    // in how the indices print. It also keeps the pass off a single-level
    // pipeline, which has no batch loop for rewriteComputeStage to index
    // against.
    if (llvm::all_of(per_dim_num_chunks,
                     [](int64_t chunks) { return chunks == 1; })) {
      LDBG(1) << PASS_NAME ": every reduction dim has one chunk, nothing to do";
      return success();
    }

    // Each input is chunked along the dims its chunked loop dims index, which
    // needs a projected permutation for every input, and every chunked loop
    // dim to index every input.  Checked only once a chunk is needed, so that
    // a reduction that is left as it is (e.g. a small convolution) is not
    // rejected.
    FailureOr<SmallVector<SmallVector<unsigned>>> inputs_dims =
        mapChunkDimsToInputs(generic_op, reduction_chunk.reduction_dims, [&] {
          return inner_pipeline.emitError(PASS_NAME) << ": ";
        });
    if (failed(inputs_dims)) return failure();

    // The rewrite carries one partial result from chunk to chunk.
    if (generic_op.getNumDpsInits() != 1)
      return generic_op.emitError(PASS_NAME)
             << ": a reduction with " << generic_op.getNumDpsInits()
             << " results is not supported; the pass can chunk only a "
                "single result";

    // A chunk's result is merged into the partial result of the chunks before
    // it by the combiner alone, which needs the body to be an associative and
    // commutative combiner over the accumulator and an expression of the
    // inputs.
    if (failed(findReductionCombiner(generic_op, /*result=*/0, [&] {
          return generic_op.emitError(PASS_NAME)
                 << ": the chunks of the reduction cannot be merged: ";
        })))
      return failure();

    // Each chunk is reduced by a copy of the generic that runs over the chunk
    // alone, where a linalg.index on a dim cut into chunks would count from the
    // chunk's start rather than give the element's position in the reduction.
    for (auto [dim, chunks] :
         llvm::zip_equal(reduction_chunk.reduction_dims, per_dim_num_chunks)) {
      if (chunks == 1) continue;
      for (auto index_op : generic_op.getBody()->getOps<linalg::IndexOp>()) {
        if (index_op.getDim() != dim) continue;
        return index_op.emitError(PASS_NAME)
               << ": the body reads linalg.index of reduction dim " << dim
               << ", which is cut into chunks; a chunk would read the position "
                  "within the chunk, not within the reduction";
      }
    }

    return rewriteComputeStage(inner_pipeline, load_stage, compute_stage,
                               store_stage, generic_op,
                               reduction_chunk.reduction_dims, *inputs_dims,
                               reduction_chunk.chunk_sizes, per_dim_num_chunks);
  }

  // -----------------------------------------------------------------------
  // Replace inner_pipeline with nested scf.for loops — one per reduction
  // dimension whose num_chunks > 1. Dimensions with num_chunks == 1 need no
  // loop; their IV is treated as the constant 0 for offset and condition
  // computation.
  //
  // For N dims with num_chunks[j] > 1 the emitted structure is:
  //
  //   scf.for %iv_0 = 0 to num_chunks[0] step 1 {
  //     scf.for %iv_1 = 0 to num_chunks[1] step 1 {
  //       ...
  //         %condition = (iv_0 == 0 && iv_1 == 0 && ...)
  //         ktdf.pipeline {
  //           ktdf.private { ... }   // FIFO slots + tokens
  //           ktdf.stage { ... }     // Load
  //           ktdf.stage { ... }     // Compute
  //           ktdf.stage { ... }     // Store
  //         }
  //     }
  //   }
  //
  // The original inner_pipeline is erased after the replacement is inserted.
  // -----------------------------------------------------------------------
  LogicalResult rewriteComputeStage(
      ktdf::PipelineOp inner_pipeline, ktdf::StageOp load_stage,
      ktdf::StageOp compute_stage, ktdf::StageOp store_stage,
      linalg::GenericOp generic_op, ArrayRef<unsigned> reduction_dims,
      ArrayRef<SmallVector<unsigned>> inputs_dims,
      ArrayRef<int64_t> chunk_sizes, ArrayRef<int64_t> per_dim_num_chunks) {
    MLIRContext* context = inner_pipeline.getContext();
    IRRewriter rewriter(context);
    Location loc = inner_pipeline.getLoc();

    // ------------------------------------------------------------------
    // Step 1: Trace dataflow to discover the source/destination memrefs and
    // the original FIFO slot types.
    //
    // Input path, for each input i:
    //   input_memref_i → DataTransferOp → fifo_in_i → ReadFromFifoOp
    //                  → generic.ins[i]
    //
    // Output path:
    //   generic.result(0) → WriteToFifoOp → fifo_out
    //               → DataTransferOp → partial_memref
    //
    // Each input is cut along the input dims its chunked loop dims index
    // (inputs_dims[i]): loop dims and input dims only coincide under an
    // identity map, and the inputs of one reduction need not be indexed alike.
    // ------------------------------------------------------------------
    SmallVector<ChunkLoadInput> load_inputs;
    SmallVector<RankedTensorType> chunk_input_types;
    SmallVector<ktdf::FifoSlotType> in_fifo_types;
    for (auto [i, input_dims] : llvm::enumerate(inputs_dims)) {
      auto [load_transfer, read_from_fifo] = StageFactory::findLoadTransfer(
          load_stage, generic_op, static_cast<unsigned>(i));
      if (!read_from_fifo)
        return inner_pipeline.emitError(PASS_NAME)
               << ": generic input " << i
               << " is not produced by read_from_fifo";
      if (!load_transfer)
        return inner_pipeline.emitError(PASS_NAME)
               << ": no memref-to-fifo transfer in the load stage feeding the "
                  "fifo_in slot of generic input "
               << i;
      auto in_fifo_type =
          dyn_cast<ktdf::FifoSlotType>(read_from_fifo.getFifoSlot().getType());
      if (!in_fifo_type)
        return inner_pipeline.emitError(PASS_NAME)
               << ": could not derive the FIFO slot type of generic input "
               << i;

      auto input_tensor_type =
          cast<RankedTensorType>(generic_op.getInputs()[i].getType());
      Value input_memref = load_transfer.getSource();
      auto input_memref_type = cast<MemRefType>(input_memref.getType());

      // Per-chunk input tensor type: chunked input dims replaced with
      // chunk_sizes.
      SmallVector<int64_t> chunk_input_shape(input_tensor_type.getShape());
      for (auto [input_dim, chunk_size] :
           llvm::zip_equal(input_dims, chunk_sizes))
        chunk_input_shape[input_dim] = chunk_size;
      auto chunk_input_type = RankedTensorType::get(
          chunk_input_shape, input_tensor_type.getElementType());

      load_inputs.push_back({input_memref, input_memref_type, input_dims});
      chunk_input_types.push_back(chunk_input_type);
      in_fifo_types.push_back(in_fifo_type);
    }

    auto [store_transfer, write_to_fifo] =
        StageFactory::findStoreTransfer(compute_stage, store_stage, generic_op);
    if (!write_to_fifo) {
      inner_pipeline.emitError(
          PASS_NAME ": generic result is not consumed by write_to_fifo");
      return failure();
    }
    if (!store_transfer) {
      inner_pipeline.emitError(PASS_NAME
                               ": no fifo-to-memref transfer consuming "
                               "the generic's fifo_out slot in store stage");
      return failure();
    }
    Value partial_memref = store_transfer.getDestination();
    auto output_memref_type = cast<MemRefType>(partial_memref.getType());

    auto out_fifo_type =
        dyn_cast<ktdf::FifoSlotType>(write_to_fifo.getFifoSlot().getType());
    if (!out_fifo_type) {
      inner_pipeline.emitError(
          PASS_NAME
          ": could not derive the output FIFO slot type from compute stage");
      return failure();
    }

    // Output tensor type (unchanged).
    auto output_tensor_type =
        cast<RankedTensorType>(generic_op.getOutputs().front().getType());

    // The compute stage rebuilds the init on every chunk; it can only do so
    // for an init it can tell the value of.
    if (!ktdf::isSupportedReductionInit(generic_op.getOutputs().front())) {
      return generic_op.emitError(PASS_NAME
                                  ": the reduction's init is neither a "
                                  "tensor.empty nor a splat arith.constant");
    }

    // ------------------------------------------------------------------
    // Step 2: Emit the replacement structure.
    //
    // Insertion point is set just before inner_pipeline so the new loops land
    // in the correct position.  inner_pipeline is erased at the end (Step 3).
    // ------------------------------------------------------------------
    rewriter.setInsertionPoint(inner_pipeline);

    // One in-slot per input, holding one chunk of it, between the endpoints
    // of the input's original FIFO.
    SmallVector<ktdf::FifoSlotType> chunk_in_fifo_types;
    for (auto [in_fifo_type, chunk_input_type] :
         llvm::zip_equal(in_fifo_types, chunk_input_types)) {
      chunk_in_fifo_types.push_back(ktdf::FifoSlotType::get(
          context, in_fifo_type.getSrc(), in_fifo_type.getDest(),
          chunk_input_type.getNumElements(), in_fifo_type.getElementType()));
    }

    // Applicable-units attributes from original stages.
    auto load_units = load_stage.getApplicableUnitsAttr();
    auto compute_units = compute_stage.getApplicableUnitsAttr();
    auto store_units = store_stage.getApplicableUnitsAttr();

    // Batch-loop induction variable. The enclosing loop is a precondition:
    // the indices of the transfers built below are expressed relative to it.
    // A single-level pipeline is well-formed IR, so report the missing loop
    // rather than assert on it.
    auto batch_for =
        dyn_cast<scf::ForOp>(inner_pipeline->getParentRegion()->getParentOp());
    if (!batch_for)
      return inner_pipeline.emitError(PASS_NAME)
             << ": reduction needs chunking, but its pipeline is not nested in "
                "a batch scf.for, so there is no index to chunk against";
    Value batch_iv = batch_for.getInductionVar();

    // The Load stage reads tensor dim d of each input from memref dim d + 1,
    // behind the batch/local slot dim the batch IV indexes.
    for (auto [i, input, chunk_input_type] :
         llvm::enumerate(load_inputs, chunk_input_types)) {
      if (input.memref_type.getRank() != chunk_input_type.getRank() + 1)
        return inner_pipeline.emitError(PASS_NAME)
               << ": the source buffer of generic input " << i
               << " does not hold the input behind a batch dim, so its chunk "
                  "cannot be sliced";
    }

    // Materialise per-dim upper-bound constants before the outermost loop.
    // These are index-typed scf.for bounds and must live at the scf.for
    // scope, not inside any stage body.
    size_t n_dims = reduction_dims.size();
    SmallVector<Value> c_per_dim_num_chunks;
    for (int64_t nc : per_dim_num_chunks) {
      c_per_dim_num_chunks.push_back(
          arith::ConstantIndexOp::create(rewriter, loc, nc));
    }

    // Build loops from outermost (dim 0) to innermost (dim n_dims-1).
    // dim_ivs[j] holds the loop IV when a loop was created for dim j, or
    // c0_loop when num_chunks[j]==1 (no loop for that dim).
    // After this block, inner_builder is positioned at the innermost loop
    // body (or at the original insertion point if no loops were generated).
    SmallVector<Value> dim_ivs(n_dims);
    OpBuilder inner_builder = rewriter;  // copy: same insertion point

    // c0_loop / c1_loop: loop-bound constants emitted at scf.for scope.
    // StageFactory emits its own c0/c1 inside each stage body where they
    // are legal (stage bodies are the only valid ktdf.pipeline children).
    Value c0_loop = arith::ConstantIndexOp::create(rewriter, loc, 0);
    Value c1_loop = arith::ConstantIndexOp::create(rewriter, loc, 1);

    for (size_t j = 0; j < n_dims; ++j) {
      if (per_dim_num_chunks[j] == 1) {
        // No loop for this dim; use constant 0 as the IV.
        dim_ivs[j] = c0_loop;
      } else {
        auto loop = scf::ForOp::create(inner_builder, loc, c0_loop,
                                       c_per_dim_num_chunks[j], c1_loop);
        dim_ivs[j] = loop.getInductionVar();
        // Descend into the loop body for the next (inner) level.
        inner_builder = OpBuilder(loop.getBody(), loop.getBody()->begin());
      }
    }

    // condition = AND of (iv_j == 0) for every dim whose loop was generated.
    // Dims with num_chunks==1 always have iv==c0 and are skipped to avoid
    // dead arith.cmpi constants.
    // Degenerate case (all dims have num_chunks==1): condition stays null;
    // emit arith.constant 1 (i1) rather than a trivially-true cmpi.
    Value condition;
    for (size_t j = 0; j < n_dims; ++j) {
      if (per_dim_num_chunks[j] == 1) continue;
      Value eq = arith::CmpIOp::create(
          inner_builder, loc, arith::CmpIPredicate::eq, dim_ivs[j], c0_loop);
      condition = condition
                      ? arith::AndIOp::create(inner_builder, loc, condition, eq)
                      : eq;
    }
    if (!condition) {
      condition = arith::ConstantIntOp::create(inner_builder, loc, /*value=*/1,
                                               /*width=*/1);
    }

    // One ktdf.pipeline per innermost chunk iteration. Each chunk reads back
    // the partial result the previous chunk stored, a loop-carried dependency,
    // so the pipeline must not overlap chunk iterations: modulo(size: 1) gives
    // it a single resource set, which also keeps double-buffering off it. Any
    // modulo on the original pipeline described its batch iterations and does
    // not carry over.
    auto phase_pipeline = ktdf::PipelineOp::create(inner_builder, loc);
    phase_pipeline.setModuloAttr(inner_builder.getI64IntegerAttr(1));
    OpBuilder pipe_bldr(phase_pipeline.getBody(),
                        phase_pipeline.getBody()->end());

    // partial_fifo_type carries output-tensor-sized elements in the
    // Load → Compute direction (same src/dest endpoints as the first input's
    // fifo_in).
    auto partial_fifo_type = ktdf::FifoSlotType::get(
        context, in_fifo_types.front().getSrc(),
        in_fifo_types.front().getDest(), out_fifo_type.getNumElements(),
        out_fifo_type.getElementType());

    StageFactory factory(pipe_bldr, loc, batch_iv, load_units, compute_units,
                         store_units);

    // Describe the FIFO slot layout and token count for this chunk pipeline:
    //   in-slot i  (chunk_in_fifo_types[i]): chunk of input i, Load → Compute
    //   partial-slot 0 (partial_fifo_type) : partial accum, Load → Compute
    //                                        (non-first iterations only)
    //   out-slot 0 (out_fifo_type)         : reduction result, Compute → Store
    //   token 0                            : Load signals Compute
    //   token 1                            : Compute signals Store
    ChunkPipelineConfig cfg;
    cfg.in_slot_types = chunk_in_fifo_types;
    cfg.partial_slot_types = {partial_fifo_type};
    cfg.out_slot_types = {out_fifo_type};
    cfg.n_tokens = 2;

    factory.setSlots(factory.buildFifoPrivate(cfg));

    factory.buildLoadStage(condition, load_inputs, partial_memref,
                           output_memref_type, chunk_sizes, dim_ivs, cfg);

    factory.buildComputeStage(condition, chunk_input_types, output_tensor_type,
                              generic_op, cfg);

    factory.buildStoreStage(partial_memref, cfg);

    // ------------------------------------------------------------------
    // Step 3: Erase the original inner pipeline now that the replacement
    // has been inserted before it.
    // ------------------------------------------------------------------
    rewriter.eraseOp(inner_pipeline);

    return success();
  }
};

}  // namespace

auto mlir::ktdf::createReductionDimChunkingPass() -> std::unique_ptr<Pass> {
  return std::make_unique<ReductionDimChunkingPass>();
}
