//===-- ReductionChunkAnalysis.h --------------------------------*- c++ -*-===//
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
// ReductionChunkAnalysis: given a linalg.generic with reduction iterators and
// a per-chunk byte budget, determine the minimum number of sequential chunks
// needed so that each chunk fits within the budget.
//
// The analysis inspects the static element type and shape of every input
// tensor.  One chunk of each input is loaded at once, into slots that share
// one local memory budget, so their bytes are summed.  It finds the smallest
// integer N ≥ 1 such that:
//   (total_input_bytes / N) ≤ chunk_size_threshold
// where total_input_bytes is the sum over all inputs.
//
// If no such N exists (e.g. an input has dynamic dimensions, or the
// threshold is smaller than a single-element chunk) the result is
// std::nullopt.
//
// The analysis decides only the total chunk count N; computeChunkDims then
// distributes N over the chunkable reduction dims.
//
// Example usage:
//   std::optional<ReductionChunkResult> result =
//       analyzeReductionChunks(generic_op, /*threshold_bytes=*/1 << 20);
//   if (result) {
//     std::optional<SmallVector<int64_t>> sizes =
//         computeChunkDims(generic_op, chunkable_dims, result->num_chunks);
//   }
//
//===----------------------------------------------------------------------===//

#ifndef DATAFLOW_SCHEDULER_DIALECT_KTDF_ANALYSIS_REDUCTIONCHUNKANALYSIS_H_
#define DATAFLOW_SCHEDULER_DIALECT_KTDF_ANALYSIS_REDUCTIONCHUNKANALYSIS_H_

#include <optional>

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"

namespace mlir::ktdf {

/// Result returned by analyzeReductionChunks().
struct ReductionChunkResult {
  /// Total number of sequential chunks, to be distributed over the reduction
  /// dims (see computeChunkDims).
  unsigned num_chunks;

  /// Chunk size of each chunked reduction dim, parallel to reduction_dims.
  /// analyzeReductionChunks leaves it empty; the caller fills it, e.g. from
  /// computeChunkDims.
  llvm::SmallVector<int64_t> chunk_sizes;

  /// Indices (into the generic's iterator-type list) of the reduction dims.
  llvm::SmallVector<unsigned> reduction_dims;

  /// Sizes of the reduction dimensions (in iterator space).
  llvm::SmallVector<int64_t> red_dim_sizes;
};

/// Analyse a linalg.generic and return chunking parameters so that each chunk
/// fits within `chunk_size_threshold` bytes, counting all of its inputs
/// together.
///
/// Returns std::nullopt when:
///   - the generic has no reduction iterators
///   - an input is not a ranked tensor, or has a dynamic dimension
///   - an input's element type has no fixed bit-width (e.g. index type)
///   - no N ≤ product-of-reduction-dim-sizes brings the bytes per chunk
///     within the threshold
///
/// \param generic_op        The linalg.generic to analyse.
/// \param chunk_size_threshold  Per-chunk budget in bytes (default 1 MiB).
std::optional<ReductionChunkResult> analyzeReductionChunks(
    linalg::GenericOp generic_op, int64_t chunk_size_threshold = 1 << 20);

/// Distribute `chunk_size` across the reduction loop dims `reduction_dims` of
/// `generic_op` using a GCD-based outer-to-inner strategy.
///
/// Starting from `reduction_dims[0]` and working through the list in the
/// caller's order (reduction-dim-chunking gives the non-SIMD dims outermost
/// first, then any SIMD dim it lets be cut), each step computes:
///
///   g                = gcd(dim_size, remaining_chunk_size)
///   new_dim_size     = dim_size / g
///   remaining_chunk_size /= g
///
/// Dimensions whose size is `ShapedType::kDynamic` are skipped without
/// consuming budget.  Iteration stops once `remaining_chunk_size` reaches 1.
///
/// A dim may only be cut into chunk counts that `splits_simd_vector` accepts:
/// where it would cut `g` chunks that split a SIMD vector, the dim takes the
/// largest factor of `g` that does not, down to 1 (no cut).  This lets the
/// outermost SIMD dim of an input be chunked into whole SIMD vectors.
///
/// Returns std::nullopt if `remaining_chunk_size` is still > 1 after all
/// dimensions have been visited (budget could not be fully distributed).
///
/// \param generic_op          The reduction whose loop dims are chunked; each
///                            dim's size is its static loop range.
/// \param reduction_dims      Chunkable reduction loop dims, in the order they
///                            take the budget. Dynamic dimensions are skipped.
/// \param chunk_size          The chunk count to distribute (must be ≥ 1).
/// \param splits_simd_vector  Whether cutting a dim into a number of chunks
///                            would split a SIMD vector. Absent, no cut does.
std::optional<llvm::SmallVector<int64_t>> computeChunkDims(
    linalg::GenericOp generic_op, llvm::ArrayRef<unsigned> reduction_dims,
    int64_t chunk_size,
    llvm::function_ref<bool(unsigned dim, int64_t num_chunks)>
        splits_simd_vector = {});

}  // namespace mlir::ktdf

#endif  // DATAFLOW_SCHEDULER_DIALECT_KTDF_ANALYSIS_REDUCTIONCHUNKANALYSIS_H_
