// RUN: dataflow-scheduler-opt --reduction-loop-exposure %s | FileCheck %s
// RUN: dataflow-scheduler-opt --split-reduction-outer-vs-simd-dims %s | FileCheck %s
// RUN: dataflow-scheduler-opt --map-reduction-partials %s | FileCheck %s

// A MatMul as reduction-dim-chunking leaves it, chunked along k
// (ReductionDimChunking/matmul_num_chunks.mlir with num-chunks=4). Only
// reduction-dim-chunking cuts a contraction: the passes after it leave both
// the chunk generic, a contraction, and the merge generic, which is
// elementwise, as they are.

// CHECK-LABEL: func.func @matmul(
// CHECK:         scf.for
// CHECK:           scf.for
// CHECK:             %[[PART:.*]] = linalg.generic {{.*}} iterator_types = ["parallel", "parallel", "reduction"]} ins(%{{.*}}, %{{.*}} : tensor<32x128xf16>, tensor<128x64xf16>) outs(%{{.*}} : tensor<32x64xf16>)
// CHECK-NEXT:        ^bb0(%[[AV:[^:]*]]: f16, %[[BV:[^:]*]]: f16, %[[ACC:[^:]*]]: f16):
// CHECK-NEXT:          %[[M:.*]] = arith.mulf %[[AV]], %[[BV]] : f16
// CHECK-NEXT:          %[[S:.*]] = arith.addf %[[M]], %[[ACC]] : f16
// CHECK-NEXT:          linalg.yield %[[S]] : f16
// CHECK:             } else {
// CHECK-NEXT:          %[[PARTIAL:.*]] = ktdf.read_from_fifo %{{.*}} -> tensor<32x64xf16>
// CHECK-NEXT:          linalg.generic {{.*}} iterator_types = ["parallel", "parallel"]} ins(%[[PARTIAL]] : tensor<32x64xf16>) outs(%[[PART]] : tensor<32x64xf16>)
// CHECK-NEXT:          ^bb0(%[[P:[^:]*]]: f16, %[[C:[^:]*]]: f16):
// CHECK-NEXT:            %[[MERGED:.*]] = arith.addf %[[P]], %[[C]] : f16
// CHECK-NEXT:            linalg.yield %[[MERGED]] : f16

#map = affine_map<(d0, d1, d2) -> (d0, d2)>
#map1 = affine_map<(d0, d1, d2) -> (d2, d1)>
#map2 = affine_map<(d0, d1, d2) -> (d0, d1)>
#map3 = affine_map<(d0, d1) -> (d0, d1)>
module {
  ktdf_arch.device @sample_device import("../../Dialect/KTDFArch/sample_device.mlir")
  func.func @matmul(%arg0: memref<2x32x512xf16, "L1">, %arg1: memref<2x512x64xf16, "L1">, %arg2: memref<2x32x64xf16, "L1">) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    scf.for %arg3 = %c0 to %c2 step %c1 {
      %c4 = arith.constant 4 : index
      %c0_0 = arith.constant 0 : index
      %c1_1 = arith.constant 1 : index
      scf.for %arg4 = %c0_0 to %c4 step %c1_1 {
        %0 = arith.cmpi eq, %arg4, %c0_0 : index
        ktdf.pipeline modulo(size : 1) {
          %1:6 = ktdf.private -> (!ktdf.fifo.slot<"L1LU" -> "SFU", 4096xf16>, !ktdf.fifo.slot<"L1LU" -> "SFU", 8192xf16>, !ktdf.fifo.slot<"L1LU" -> "SFU", 2048xf16>, !ktdf.fifo.slot<"SFU" -> "L1SU", 2048xf16>, !ktdf.token, !ktdf.token) {
            %2 = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"L1LU" -> "SFU", 4096xf16>
            %3 = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"L1LU" -> "SFU", 8192xf16>
            %4 = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"L1LU" -> "SFU", 2048xf16>
            %5 = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"SFU" -> "L1SU", 2048xf16>
            %6 = ktdf.create_token : !ktdf.token
            %7 = ktdf.create_token : !ktdf.token
            ktdf.private_yield %2, %3, %4, %5, %6, %7 : !ktdf.fifo.slot<"L1LU" -> "SFU", 4096xf16>, !ktdf.fifo.slot<"L1LU" -> "SFU", 8192xf16>, !ktdf.fifo.slot<"L1LU" -> "SFU", 2048xf16>, !ktdf.fifo.slot<"SFU" -> "L1SU", 2048xf16>, !ktdf.token, !ktdf.token
          }
          ktdf.stage depends_in(none) depends_out(%1#4) {
            %c0_2 = arith.constant 0 : index
            %c1_3 = arith.constant 1 : index
            %2 = arith.subi %arg3, %c0_2 : index
            %3 = arith.divsi %2, %c1_3 : index
            ktdf.data_transfer from %arg0[%3, %c0_2, %arg4 * 128] size [1, 32, 128] to %1#0 size [4096] : memref<2x32x512xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 4096xf16>
            ktdf.data_transfer from %arg1[%3, %arg4 * 128, %c0_2] size [1, 128, 64] to %1#1 size [8192] : memref<2x512x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 8192xf16>
            scf.if %0 {
            } else {
              ktdf.data_transfer from %arg2[%3, %c0_2, %c0_2] size [1, 32, 64] to %1#2 size [2048] : memref<2x32x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 2048xf16>
            }
          } {applicable_units = ["L1LU"]}
          ktdf.stage depends_in(%1#4) depends_out(%1#5) {
            %2 = ktdf.read_from_fifo %1#0 : <"L1LU" -> "SFU", 4096xf16> -> tensor<32x128xf16>
            %3 = ktdf.read_from_fifo %1#1 : <"L1LU" -> "SFU", 8192xf16> -> tensor<128x64xf16>
            %4 = tensor.empty() : tensor<32x64xf16>
            %5 = linalg.generic {indexing_maps = [#map, #map1, #map2], iterator_types = ["parallel", "parallel", "reduction"]} ins(%2, %3 : tensor<32x128xf16>, tensor<128x64xf16>) outs(%4 : tensor<32x64xf16>) {
            ^bb0(%in: f16, %in_2: f16, %out: f16):
              %7 = arith.mulf %in, %in_2 : f16
              %8 = arith.addf %7, %out : f16
              linalg.yield %8 : f16
            } -> tensor<32x64xf16>
            %6 = scf.if %0 -> (tensor<32x64xf16>) {
              scf.yield %5 : tensor<32x64xf16>
            } else {
              %7 = ktdf.read_from_fifo %1#2 : <"L1LU" -> "SFU", 2048xf16> -> tensor<32x64xf16>
              %8 = linalg.generic {indexing_maps = [#map3, #map3], iterator_types = ["parallel", "parallel"]} ins(%7 : tensor<32x64xf16>) outs(%5 : tensor<32x64xf16>) {
              ^bb0(%in: f16, %out: f16):
                %9 = arith.addf %in, %out : f16
                linalg.yield %9 : f16
              } -> tensor<32x64xf16>
              scf.yield %8 : tensor<32x64xf16>
            }
            ktdf.write_to_fifo %6, %1#3 : tensor<32x64xf16>, <"SFU" -> "L1SU", 2048xf16>
          } {applicable_units = ["SFU"]}
          ktdf.stage depends_in(%1#5) depends_out(none) {
            %c0_2 = arith.constant 0 : index
            %c1_3 = arith.constant 1 : index
            %2 = arith.subi %arg3, %c0_2 : index
            %3 = arith.divsi %2, %c1_3 : index
            ktdf.data_transfer from %1#3 size [2048] to %arg2[%3, %c0_2, %c0_2] size [1, 32, 64] : !ktdf.fifo.slot<"SFU" -> "L1SU", 2048xf16>, memref<2x32x64xf16, "L1">
          } {applicable_units = ["L1SU"]}
        }
      }
    }
    return
  }
}

