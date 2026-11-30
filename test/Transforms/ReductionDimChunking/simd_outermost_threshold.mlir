// RUN: dataflow-scheduler-opt --reduction-dim-chunking="chunk-size-threshold=2048" %s | FileCheck %s
// RUN: dataflow-scheduler-opt --reduction-dim-chunking="chunk-size-threshold=512" %s -verify-diagnostics

// A reduction whose only reduction dim d2 is the 512-wide trailing input axis:
// its outermost SIMD dim. The threshold path cuts it, in chunks of whole
// 64-element SIMD vectors:
//   - at 2048 bytes, the 8 KiB input takes 4 chunks of 128 elements along d2,
//     two SIMD vectors each;
//   - at 512 bytes it would take 16 chunks of 32 elements, which split a SIMD
//     vector, and d2 can take no more than 8, so the chunk count cannot be
//     distributed.

// CHECK-LABEL: func.func @row_sum(
// CHECK-SAME:      %[[IN:[^:]*]]: memref<2x1x8x512xf16, "L1">,
// CHECK:         scf.for
// CHECK-NEXT:      %[[FOUR:.*]] = arith.constant 4 : index
// CHECK:           scf.for %[[CHUNK:[^ ]*]] = %{{.*}} to %[[FOUR]] step
// CHECK:             ktdf.data_transfer from %[[IN]]{{\[}}%{{.*}}, %{{.*}}, %{{.*}}, %[[CHUNK]] * 128] size [1, 1, 8, 128] to %{{.*}}#0 size [1024]
// CHECK:             ktdf.read_from_fifo %{{.*}}#0 : <"L1LU" -> "SFU", 1024xf16> -> tensor<1x8x128xf16>

#in  = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#out = affine_map<(d0, d1, d2) -> (d0, d1)>
module {
  ktdf_arch.device @sample_device import("../../Dialect/KTDFArch/sample_device.mlir")
  func.func @row_sum(%src: memref<2x1x8x512xf16, "L1">, %dst: memref<2x1x8xf16, "L1">) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    scf.for %b = %c0 to %c2 step %c1 {
      // expected-error @below {{reduction-dim-chunking: chunk count could not be fully distributed across the chunkable reduction dimensions}}
      ktdf.pipeline {
        %p:4 = ktdf.private -> (!ktdf.fifo.slot<"L1LU" -> "SFU", 4096xf16>, !ktdf.fifo.slot<"SFU" -> "L1SU", 8xf16>, !ktdf.token, !ktdf.token) {
          %i = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"L1LU" -> "SFU", 4096xf16>
          %o = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"SFU" -> "L1SU", 8xf16>
          %t0 = ktdf.create_token : !ktdf.token
          %t1 = ktdf.create_token : !ktdf.token
          ktdf.private_yield %i, %o, %t0, %t1 : !ktdf.fifo.slot<"L1LU" -> "SFU", 4096xf16>, !ktdf.fifo.slot<"SFU" -> "L1SU", 8xf16>, !ktdf.token, !ktdf.token
        }
        ktdf.stage depends_in(none) depends_out(%p#2) {
          ktdf.data_transfer from %src[%b, 0, 0, 0] size [1, 1, 8, 512] to %p#0 size [4096] : memref<2x1x8x512xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 4096xf16>
        } {applicable_units = ["L1LU"]}
        ktdf.stage depends_in(%p#2) depends_out(%p#3) {
          %x = ktdf.read_from_fifo %p#0 : <"L1LU" -> "SFU", 4096xf16> -> tensor<1x8x512xf16>
          %e = tensor.empty() : tensor<1x8xf16>
          %r = linalg.generic {indexing_maps = [#in, #out], iterator_types = ["parallel", "parallel", "reduction"]} ins(%x : tensor<1x8x512xf16>) outs(%e : tensor<1x8xf16>) {
          ^bb0(%a: f16, %acc: f16):
            %s = arith.addf %a, %acc : f16
            linalg.yield %s : f16
          } -> tensor<1x8xf16>
          ktdf.write_to_fifo %r, %p#1 : tensor<1x8xf16>, <"SFU" -> "L1SU", 8xf16>
        } {applicable_units = ["SFU"]}
        ktdf.stage depends_in(%p#3) depends_out(none) {
          ktdf.data_transfer from %p#1 size [8] to %dst[%b, 0, 0] size [1, 1, 8] : !ktdf.fifo.slot<"SFU" -> "L1SU", 8xf16>, memref<2x1x8xf16, "L1">
        } {applicable_units = ["L1SU"]}
      }
    }
    return
  }
}
