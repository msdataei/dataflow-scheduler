// RUN: dataflow-scheduler-opt -pass-pipeline="builtin.module(strip-mine-phased-parallel,ktdflowering-to-dfir)" -allow-unregistered-dialect -split-input-file %s | FileCheck %s

// A buffer phase over the iterations of a ktdf.parallel. The parallel is
// strip-mined into its instances and an scf.for over the iterations each runs,
// 8 / 2 here, and the phase toggles over those: the loop carries the address
// from offset_0 (128) and yields offset_0 + offset_1 - address.

// CHECK-LABEL: func.func private @parallel_phase
// CHECK-DAG:     %[[SUM:.+]] = arith.constant 98560 : index
// CHECK-DAG:     %[[C4:.+]] = arith.constant 4 : index
// CHECK-DAG:     %[[C128:.+]] = arith.constant 128 : index
// CHECK:         scf.for %{{.+}} = %{{.+}} to %[[C4]] step %{{.+}} iter_args(%[[AT:.+]] = %[[C128]]) -> (index) {
// CHECK-NEXT:      %[[VIEW:.+]] = dataflow.get_logical_memory_view %{{.+}}, %[[AT]]
// CHECK-NEXT:      "test.use"(%[[VIEW]])
// CHECK-NEXT:      %[[NEXT:.+]] = arith.subi %[[SUM]], %[[AT]] : index
// CHECK-NEXT:      scf.yield %[[NEXT]] : index
// CHECK-NOT:     ktdf.

module {
  ktdf_arch.device @sample_device attributes {} import("../../../../Dialect/KTDFArch/sample_device.mlir")
  func.func private @parallel_phase() attributes {grid = [2]} {
    %0 = dataflow.get_unit {core = 0 : i32, name = "C0-L1LU", type = "L1LU"} : index
    %1 = dataflow.get_unit {core = 1 : i32, name = "C1-L1LU", type = "L1LU"} : index
    %c128 = arith.constant 128 : index
    %c98432 = arith.constant 98432 : index
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    dataflow.program_unit iter_arg : %arg0 -> (%0, %1) : {
      %view0 = dataflow.get_logical_memory_view %0, %c128 {layout_map = affine_map<(d0) -> (d0)>} : index, index, memref<64xf16>
      %view1 = dataflow.get_logical_memory_view %0, %c98432 {layout_map = affine_map<(d0) -> (d0)>} : index, index, memref<64xf16>
      ktdf.parallel (%i, %inst) = (%c0) to (%c8) step (%c1) distribute(num_instances = 2) {
        %phase = ktdf.buffer_phase(%i) {num_phases = 2 : i64} : index
        %sel = ktdf.select_memref %phase[%view0, %view1] : memref<64xf16>
        "test.use"(%sel) : (memref<64xf16>) -> ()
        ktdf.parallel_yield
      }
    }
    return
  }
}

// -----

// As many iterations as instances: each instance runs one, so the loops it
// would toggle over fold away and the one iteration reads offset_0 (128).

// CHECK-LABEL: func.func private @one_each
// CHECK:         %[[C128:.+]] = arith.constant 128 : index
// CHECK-NOT:     scf.for
// CHECK:         %[[VIEW:.+]] = dataflow.get_logical_memory_view %{{.+}}, %[[C128]]
// CHECK-NEXT:    "test.use"(%[[VIEW]])
// CHECK-NOT:     arith.subi
// CHECK-NOT:     ktdf.

module {
  ktdf_arch.device @sample_device attributes {} import("../../../../Dialect/KTDFArch/sample_device.mlir")
  func.func private @one_each() attributes {grid = [2]} {
    %0 = dataflow.get_unit {core = 0 : i32, name = "C0-L1LU", type = "L1LU"} : index
    %1 = dataflow.get_unit {core = 1 : i32, name = "C1-L1LU", type = "L1LU"} : index
    %c128 = arith.constant 128 : index
    %c98432 = arith.constant 98432 : index
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    dataflow.program_unit iter_arg : %arg0 -> (%0, %1) : {
      %view0 = dataflow.get_logical_memory_view %0, %c128 {layout_map = affine_map<(d0) -> (d0)>} : index, index, memref<64xf16>
      %view1 = dataflow.get_logical_memory_view %0, %c98432 {layout_map = affine_map<(d0) -> (d0)>} : index, index, memref<64xf16>
      ktdf.parallel (%i, %inst) = (%c0) to (%c2) step (%c1) distribute(num_instances = 2) {
        %phase = ktdf.buffer_phase(%i) {num_phases = 2 : i64} : index
        %sel = ktdf.select_memref %phase[%view0, %view1] : memref<64xf16>
        "test.use"(%sel) : (memref<64xf16>) -> ()
        ktdf.parallel_yield
      }
    }
    return
  }
}
