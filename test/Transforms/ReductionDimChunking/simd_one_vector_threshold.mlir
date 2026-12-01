// RUN: dataflow-scheduler-opt --reduction-dim-chunking="chunk-size-threshold=4096" --split-input-file %s | FileCheck %s

// A SIMD dim that holds a single SIMD vector cannot be cut into whole SIMD
// vectors, so the threshold path never chunks it. For f16 the default compute
// unit has 64 vector lanes: the vector is the 64 of [..., 64], or the 2x32 of
// [..., 2, 32]. Each input below is 16 KiB, so the threshold of 4 KiB asks for
// 4 chunks.

// Only the vector is reduced, and it cannot be cut, so there is nothing to
// chunk: the reduction is left as it is.
// CHECK-LABEL: func.func @one_vector(
// CHECK-NOT:     modulo
// CHECK:         linalg.generic {{.*}} ins(%{{.*}} : tensor<1x128x64xf16>)

#in  = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#out = affine_map<(d0, d1, d2) -> (d0, d1)>
module {
  ktdf_arch.device @sample_device import("../../Dialect/KTDFArch/sample_device.mlir")
  func.func @one_vector(%src: memref<2x1x128x64xf16, "L1">, %dst: memref<2x1x128xf16, "L1">) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    scf.for %b = %c0 to %c2 step %c1 {
      ktdf.pipeline {
        %p:4 = ktdf.private -> (!ktdf.fifo.slot<"L1LU" -> "SFU", 8192xf16>, !ktdf.fifo.slot<"SFU" -> "L1SU", 128xf16>, !ktdf.token, !ktdf.token) {
          %i = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"L1LU" -> "SFU", 8192xf16>
          %o = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"SFU" -> "L1SU", 128xf16>
          %t0 = ktdf.create_token : !ktdf.token
          %t1 = ktdf.create_token : !ktdf.token
          ktdf.private_yield %i, %o, %t0, %t1 : !ktdf.fifo.slot<"L1LU" -> "SFU", 8192xf16>, !ktdf.fifo.slot<"SFU" -> "L1SU", 128xf16>, !ktdf.token, !ktdf.token
        }
        ktdf.stage depends_in(none) depends_out(%p#2) {
          ktdf.data_transfer from %src[%b, 0, 0, 0] size [1, 1, 128, 64] to %p#0 size [8192] : memref<2x1x128x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 8192xf16>
        } {applicable_units = ["L1LU"]}
        ktdf.stage depends_in(%p#2) depends_out(%p#3) {
          %x = ktdf.read_from_fifo %p#0 : <"L1LU" -> "SFU", 8192xf16> -> tensor<1x128x64xf16>
          %e = tensor.empty() : tensor<1x128xf16>
          %r = linalg.generic {indexing_maps = [#in, #out], iterator_types = ["parallel", "parallel", "reduction"]} ins(%x : tensor<1x128x64xf16>) outs(%e : tensor<1x128xf16>) {
          ^bb0(%a: f16, %acc: f16):
            %s = arith.addf %a, %acc : f16
            linalg.yield %s : f16
          } -> tensor<1x128xf16>
          ktdf.write_to_fifo %r, %p#1 : tensor<1x128xf16>, <"SFU" -> "L1SU", 128xf16>
        } {applicable_units = ["SFU"]}
        ktdf.stage depends_in(%p#3) depends_out(none) {
          ktdf.data_transfer from %p#1 size [128] to %dst[%b, 0, 0] size [1, 1, 128] : !ktdf.fifo.slot<"SFU" -> "L1SU", 128xf16>, memref<2x1x128xf16, "L1">
        } {applicable_units = ["L1SU"]}
      }
    }
    return
  }
}

// -----

// The same with a vector of two axes, 2x32.
// CHECK-LABEL: func.func @one_vector_two_axes(
// CHECK-NOT:     modulo
// CHECK:         linalg.generic {{.*}} ins(%{{.*}} : tensor<1x128x2x32xf16>)

#in  = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#out = affine_map<(d0, d1, d2, d3) -> (d0, d1)>
module {
  ktdf_arch.device @sample_device import("../../Dialect/KTDFArch/sample_device.mlir")
  func.func @one_vector_two_axes(%src: memref<2x1x128x2x32xf16, "L1">, %dst: memref<2x1x128xf16, "L1">) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    scf.for %b = %c0 to %c2 step %c1 {
      ktdf.pipeline {
        %p:4 = ktdf.private -> (!ktdf.fifo.slot<"L1LU" -> "SFU", 8192xf16>, !ktdf.fifo.slot<"SFU" -> "L1SU", 128xf16>, !ktdf.token, !ktdf.token) {
          %i = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"L1LU" -> "SFU", 8192xf16>
          %o = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"SFU" -> "L1SU", 128xf16>
          %t0 = ktdf.create_token : !ktdf.token
          %t1 = ktdf.create_token : !ktdf.token
          ktdf.private_yield %i, %o, %t0, %t1 : !ktdf.fifo.slot<"L1LU" -> "SFU", 8192xf16>, !ktdf.fifo.slot<"SFU" -> "L1SU", 128xf16>, !ktdf.token, !ktdf.token
        }
        ktdf.stage depends_in(none) depends_out(%p#2) {
          ktdf.data_transfer from %src[%b, 0, 0, 0, 0] size [1, 1, 128, 2, 32] to %p#0 size [8192] : memref<2x1x128x2x32xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 8192xf16>
        } {applicable_units = ["L1LU"]}
        ktdf.stage depends_in(%p#2) depends_out(%p#3) {
          %x = ktdf.read_from_fifo %p#0 : <"L1LU" -> "SFU", 8192xf16> -> tensor<1x128x2x32xf16>
          %e = tensor.empty() : tensor<1x128xf16>
          %r = linalg.generic {indexing_maps = [#in, #out], iterator_types = ["parallel", "parallel", "reduction", "reduction"]} ins(%x : tensor<1x128x2x32xf16>) outs(%e : tensor<1x128xf16>) {
          ^bb0(%a: f16, %acc: f16):
            %s = arith.addf %a, %acc : f16
            linalg.yield %s : f16
          } -> tensor<1x128xf16>
          ktdf.write_to_fifo %r, %p#1 : tensor<1x128xf16>, <"SFU" -> "L1SU", 128xf16>
        } {applicable_units = ["SFU"]}
        ktdf.stage depends_in(%p#3) depends_out(none) {
          ktdf.data_transfer from %p#1 size [128] to %dst[%b, 0, 0] size [1, 1, 128] : !ktdf.fifo.slot<"SFU" -> "L1SU", 128xf16>, memref<2x1x128xf16, "L1">
        } {applicable_units = ["L1SU"]}
      }
    }
    return
  }
}

// -----

// An outer reduction dim d2 of 4 next to the vector: d2 takes the 4 chunks and
// the vector stays whole.
// CHECK-LABEL: func.func @outer_dim_and_one_vector(
// CHECK:         scf.for
// CHECK-NEXT:      %[[FOUR:.*]] = arith.constant 4 : index
// CHECK:           scf.for %[[CHUNK:[^ ]*]] = %{{.*}} to %[[FOUR]] step
// CHECK:             ktdf.data_transfer from %{{.*}}{{\[}}%{{.*}}, %{{.*}}, %{{.*}}, %[[CHUNK]], %{{.*}}] size [1, 1, 32, 1, 64] to %{{.*}}#0 size [2048]

#in  = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#out = affine_map<(d0, d1, d2, d3) -> (d0, d1)>
module {
  ktdf_arch.device @sample_device import("../../Dialect/KTDFArch/sample_device.mlir")
  func.func @outer_dim_and_one_vector(%src: memref<2x1x32x4x64xf16, "L1">, %dst: memref<2x1x32xf16, "L1">) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    scf.for %b = %c0 to %c2 step %c1 {
      ktdf.pipeline {
        %p:4 = ktdf.private -> (!ktdf.fifo.slot<"L1LU" -> "SFU", 8192xf16>, !ktdf.fifo.slot<"SFU" -> "L1SU", 32xf16>, !ktdf.token, !ktdf.token) {
          %i = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"L1LU" -> "SFU", 8192xf16>
          %o = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"SFU" -> "L1SU", 32xf16>
          %t0 = ktdf.create_token : !ktdf.token
          %t1 = ktdf.create_token : !ktdf.token
          ktdf.private_yield %i, %o, %t0, %t1 : !ktdf.fifo.slot<"L1LU" -> "SFU", 8192xf16>, !ktdf.fifo.slot<"SFU" -> "L1SU", 32xf16>, !ktdf.token, !ktdf.token
        }
        ktdf.stage depends_in(none) depends_out(%p#2) {
          ktdf.data_transfer from %src[%b, 0, 0, 0, 0] size [1, 1, 32, 4, 64] to %p#0 size [8192] : memref<2x1x32x4x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 8192xf16>
        } {applicable_units = ["L1LU"]}
        ktdf.stage depends_in(%p#2) depends_out(%p#3) {
          %x = ktdf.read_from_fifo %p#0 : <"L1LU" -> "SFU", 8192xf16> -> tensor<1x32x4x64xf16>
          %e = tensor.empty() : tensor<1x32xf16>
          %r = linalg.generic {indexing_maps = [#in, #out], iterator_types = ["parallel", "parallel", "reduction", "reduction"]} ins(%x : tensor<1x32x4x64xf16>) outs(%e : tensor<1x32xf16>) {
          ^bb0(%a: f16, %acc: f16):
            %s = arith.addf %a, %acc : f16
            linalg.yield %s : f16
          } -> tensor<1x32xf16>
          ktdf.write_to_fifo %r, %p#1 : tensor<1x32xf16>, <"SFU" -> "L1SU", 32xf16>
        } {applicable_units = ["SFU"]}
        ktdf.stage depends_in(%p#3) depends_out(none) {
          ktdf.data_transfer from %p#1 size [32] to %dst[%b, 0, 0] size [1, 1, 32] : !ktdf.fifo.slot<"SFU" -> "L1SU", 32xf16>, memref<2x1x32xf16, "L1">
        } {applicable_units = ["L1SU"]}
      }
    }
    return
  }
}

// -----

// The same with a vector of two axes: d2 takes the 4 chunks, and the 2x32
// stays whole.
// CHECK-LABEL: func.func @outer_dim_and_one_vector_two_axes(
// CHECK:         scf.for
// CHECK-NEXT:      %[[FOUR:.*]] = arith.constant 4 : index
// CHECK:           scf.for %[[CHUNK:[^ ]*]] = %{{.*}} to %[[FOUR]] step
// CHECK:             ktdf.data_transfer from %{{.*}}{{\[}}%{{.*}}, %{{.*}}, %{{.*}}, %[[CHUNK]], %{{.*}}, %{{.*}}] size [1, 1, 32, 1, 2, 32] to %{{.*}}#0 size [2048]

#in  = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3, d4)>
#out = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1)>
module {
  ktdf_arch.device @sample_device import("../../Dialect/KTDFArch/sample_device.mlir")
  func.func @outer_dim_and_one_vector_two_axes(%src: memref<2x1x32x4x2x32xf16, "L1">, %dst: memref<2x1x32xf16, "L1">) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    scf.for %b = %c0 to %c2 step %c1 {
      ktdf.pipeline {
        %p:4 = ktdf.private -> (!ktdf.fifo.slot<"L1LU" -> "SFU", 8192xf16>, !ktdf.fifo.slot<"SFU" -> "L1SU", 32xf16>, !ktdf.token, !ktdf.token) {
          %i = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"L1LU" -> "SFU", 8192xf16>
          %o = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"SFU" -> "L1SU", 32xf16>
          %t0 = ktdf.create_token : !ktdf.token
          %t1 = ktdf.create_token : !ktdf.token
          ktdf.private_yield %i, %o, %t0, %t1 : !ktdf.fifo.slot<"L1LU" -> "SFU", 8192xf16>, !ktdf.fifo.slot<"SFU" -> "L1SU", 32xf16>, !ktdf.token, !ktdf.token
        }
        ktdf.stage depends_in(none) depends_out(%p#2) {
          ktdf.data_transfer from %src[%b, 0, 0, 0, 0, 0] size [1, 1, 32, 4, 2, 32] to %p#0 size [8192] : memref<2x1x32x4x2x32xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 8192xf16>
        } {applicable_units = ["L1LU"]}
        ktdf.stage depends_in(%p#2) depends_out(%p#3) {
          %x = ktdf.read_from_fifo %p#0 : <"L1LU" -> "SFU", 8192xf16> -> tensor<1x32x4x2x32xf16>
          %e = tensor.empty() : tensor<1x32xf16>
          %r = linalg.generic {indexing_maps = [#in, #out], iterator_types = ["parallel", "parallel", "reduction", "reduction", "reduction"]} ins(%x : tensor<1x32x4x2x32xf16>) outs(%e : tensor<1x32xf16>) {
          ^bb0(%a: f16, %acc: f16):
            %s = arith.addf %a, %acc : f16
            linalg.yield %s : f16
          } -> tensor<1x32xf16>
          ktdf.write_to_fifo %r, %p#1 : tensor<1x32xf16>, <"SFU" -> "L1SU", 32xf16>
        } {applicable_units = ["SFU"]}
        ktdf.stage depends_in(%p#3) depends_out(none) {
          ktdf.data_transfer from %p#1 size [32] to %dst[%b, 0, 0] size [1, 1, 32] : !ktdf.fifo.slot<"SFU" -> "L1SU", 32xf16>, memref<2x1x32xf16, "L1">
        } {applicable_units = ["L1SU"]}
      }
    }
    return
  }
}
