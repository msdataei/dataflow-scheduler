// RUN: dataflow-scheduler-opt --reduction-dim-chunking="num-chunks=4" %s | FileCheck %s
// RUN: dataflow-scheduler-opt --reduction-dim-chunking="num-chunks=16" %s -verify-diagnostics

// A MatMul, C[m, n] += A[m, k] * B[k, n] with k = 512, chunked along k. Each
// input is cut along the dim k indexes in it: A's trailing axis, in strided
// 32x128 chunks, and B's leading one, in 128x64 blocks of rows. The partial
// results are merged by the combiner alone, an addf.
//
// k is a SIMD dim of A, so it is cut only in whole SIMD vectors: 4 chunks hold
// 128 elements, two 64-element SIMD vectors each, but 16 chunks would hold 32
// and are rejected.

// CHECK-LABEL: func.func @matmul(
// CHECK-SAME:      %[[A:[^:]*]]: memref<2x32x512xf16, "L1">,
// CHECK-SAME:      %[[B:[^:]*]]: memref<2x512x64xf16, "L1">,
// CHECK:         scf.for
// CHECK-NEXT:      %[[FOUR:.*]] = arith.constant 4 : index
// CHECK:           scf.for %[[CHUNK:[^ ]*]] = %{{.*}} to %[[FOUR]] step
// CHECK:             ktdf.data_transfer from %[[A]]{{\[}}%{{.*}}, %{{.*}}, %[[CHUNK]] * 128] size [1, 32, 128] to %{{.*}}#0 size [4096]
// CHECK-NEXT:        ktdf.data_transfer from %[[B]]{{\[}}%{{.*}}, %[[CHUNK]] * 128, %{{.*}}] size [1, 128, 64] to %{{.*}}#1 size [8192]
// CHECK:             %[[X:.*]] = ktdf.read_from_fifo %{{.*}}#0 : <"L1LU" -> "SFU", 4096xf16> -> tensor<32x128xf16>
// CHECK-NEXT:        %[[Y:.*]] = ktdf.read_from_fifo %{{.*}}#1 : <"L1LU" -> "SFU", 8192xf16> -> tensor<128x64xf16>
// CHECK-NEXT:        tensor.empty() : tensor<32x64xf16>
// CHECK-NEXT:        %[[PART:.*]] = linalg.generic {{.*}} ins(%[[X]], %[[Y]] : tensor<32x128xf16>, tensor<128x64xf16>)
// CHECK-NEXT:        ^bb0(%[[AV:[^:]*]]: f16, %[[BV:[^:]*]]: f16, %[[ACC:[^:]*]]: f16):
// CHECK-NEXT:          %[[M:.*]] = arith.mulf %[[AV]], %[[BV]] : f16
// CHECK-NEXT:          %[[S:.*]] = arith.addf %[[M]], %[[ACC]] : f16
// CHECK-NEXT:          linalg.yield %[[S]] : f16
// CHECK:             } else {
// CHECK-NEXT:          %[[PARTIAL:.*]] = ktdf.read_from_fifo
// CHECK-NEXT:          linalg.generic
// CHECK-SAME:              ins(%[[PARTIAL]] : tensor<32x64xf16>) outs(%[[PART]] : tensor<32x64xf16>)
// CHECK-NEXT:          ^bb0(%[[P:[^:]*]]: f16, %[[C:[^:]*]]: f16):
// CHECK-NEXT:            %[[MERGED:.*]] = arith.addf %[[P]], %[[C]] : f16
// CHECK-NEXT:            linalg.yield %[[MERGED]] : f16

#A = affine_map<(d0, d1, d2) -> (d0, d2)>
#B = affine_map<(d0, d1, d2) -> (d2, d1)>
#C = affine_map<(d0, d1, d2) -> (d0, d1)>
module {
  ktdf_arch.device @sample_device import("../../Dialect/KTDFArch/sample_device.mlir")
  func.func @matmul(%a: memref<2x32x512xf16, "L1">, %b: memref<2x512x64xf16, "L1">, %c: memref<2x32x64xf16, "L1">) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    scf.for %i = %c0 to %c2 step %c1 {
      // expected-error @below {{reduction-dim-chunking: num-chunks gives 16 chunks to reduction dim 2, which would split a SIMD vector}}
      ktdf.pipeline {
        %p:5 = ktdf.private -> (!ktdf.fifo.slot<"L1LU" -> "SFU", 16384xf16>, !ktdf.fifo.slot<"L1LU" -> "SFU", 32768xf16>, !ktdf.fifo.slot<"SFU" -> "L1SU", 2048xf16>, !ktdf.token, !ktdf.token) {
          %fa = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"L1LU" -> "SFU", 16384xf16>
          %fb = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"L1LU" -> "SFU", 32768xf16>
          %fc = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"SFU" -> "L1SU", 2048xf16>
          %t0 = ktdf.create_token : !ktdf.token
          %t1 = ktdf.create_token : !ktdf.token
          ktdf.private_yield %fa, %fb, %fc, %t0, %t1 : !ktdf.fifo.slot<"L1LU" -> "SFU", 16384xf16>, !ktdf.fifo.slot<"L1LU" -> "SFU", 32768xf16>, !ktdf.fifo.slot<"SFU" -> "L1SU", 2048xf16>, !ktdf.token, !ktdf.token
        }
        ktdf.stage depends_in(none) depends_out(%p#3) {
          ktdf.data_transfer from %a[%i, 0, 0] size [1, 32, 512] to %p#0 size [16384] : memref<2x32x512xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 16384xf16>
          ktdf.data_transfer from %b[%i, 0, 0] size [1, 512, 64] to %p#1 size [32768] : memref<2x512x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 32768xf16>
        } {applicable_units = ["L1LU"]}
        ktdf.stage depends_in(%p#3) depends_out(%p#4) {
          %x = ktdf.read_from_fifo %p#0 : <"L1LU" -> "SFU", 16384xf16> -> tensor<32x512xf16>
          %y = ktdf.read_from_fifo %p#1 : <"L1LU" -> "SFU", 32768xf16> -> tensor<512x64xf16>
          %e = tensor.empty() : tensor<32x64xf16>
          %r = linalg.generic {indexing_maps = [#A, #B, #C], iterator_types = ["parallel", "parallel", "reduction"]} ins(%x, %y : tensor<32x512xf16>, tensor<512x64xf16>) outs(%e : tensor<32x64xf16>) {
          ^bb0(%av: f16, %bv: f16, %acc: f16):
            %m = arith.mulf %av, %bv : f16
            %s = arith.addf %m, %acc : f16
            linalg.yield %s : f16
          } -> tensor<32x64xf16>
          ktdf.write_to_fifo %r, %p#2 : tensor<32x64xf16>, <"SFU" -> "L1SU", 2048xf16>
        } {applicable_units = ["SFU"]}
        ktdf.stage depends_in(%p#4) depends_out(none) {
          ktdf.data_transfer from %p#2 size [2048] to %c[%i, 0, 0] size [1, 32, 64] : !ktdf.fifo.slot<"SFU" -> "L1SU", 2048xf16>, memref<2x32x64xf16, "L1">
        } {applicable_units = ["L1SU"]}
      }
    }
    return
  }
}
