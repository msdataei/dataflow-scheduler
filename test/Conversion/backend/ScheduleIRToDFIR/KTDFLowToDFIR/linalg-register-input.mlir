// RUN: dataflow-scheduler-opt -pass-pipeline="builtin.module(ktdflowering-to-dfir)" %s | FileCheck %s

// A tensor-semantics generic can read a register only as a tensor taken from it
// with bufferization.to_tensor, since its operands are all tensors or all
// buffers. The lowering reads such an input with agen.vector_load, the whole
// register, as the buffer-semantics path reads its buffers; taken from a
// memref.subview, only the subview's window of it.

// CHECK-DAG: #[[$ROW_SET:.+]] = affine_set<(d0, d1) : (d0 == 0, d1 >= 0, -d1 + 63 >= 0)>
// CHECK-LABEL: func.func @register_input(
// CHECK:         dataflow.program_unit
// CHECK:         dataflow.program_unit
// CHECK:         %[[IN:.*]] = dataflow.receive
// CHECK:         %[[W:.*]] = agen.vector_load %{{.*}}[%{{.*}}] {{.*}} : memref<64xf16, "SFU_REG">, vector<64xf16>
// CHECK-NEXT:    %[[PROD:.*]] = vectorchain.binary %[[IN]], %[[W]] {binary_op = #vectorchain<binary_operator mul>
// CHECK:         dataflow.send %{{.*}}, %[[PROD]] : vector<64xf16>
// CHECK-NOT:     bufferization.to_tensor

// Taken from a subview, the load reads the subview's window of the buffer: from
// its offsets, over its sizes, with the buffer kept as the one loaded from.
// CHECK-LABEL: func.func @register_window(
// CHECK:         dataflow.program_unit
// CHECK:         dataflow.program_unit
// CHECK:         %[[IN:.*]] = dataflow.receive
// CHECK:         %[[W:.*]] = agen.vector_load %{{.*}}[%c2{{.*}}, %{{.*}}] {load_order = #{{.*}}, load_set = #[[$ROW_SET]]} : memref<4x64xf16, "SFU_REG">, vector<64xf16>
// CHECK-NEXT:    vectorchain.binary %[[IN]], %[[W]] {binary_op = #vectorchain<binary_operator mul>
// CHECK-NOT:     memref.subview

#id = affine_map<(d0) -> (d0)>

module {
  ktdf_arch.device @sample_device attributes {} import("../../../../Dialect/KTDFArch/sample_device.mlir")

  func.func @register_input() attributes {grid = [2]} {
    %l1lu0 = dataflow.get_unit {core = 0 : i32, name = "C0-L1LU", type = "L1LU"} : index
    %l1lu1 = dataflow.get_unit {core = 1 : i32, name = "C1-L1LU", type = "L1LU"} : index
    %sfu0  = dataflow.get_unit {core = 0 : i32, name = "C0-SFU",  type = "SFU"}  : index
    %sfu1  = dataflow.get_unit {core = 1 : i32, name = "C1-SFU",  type = "SFU"}  : index
    %tile_id = ktdp.get_compute_tile_id : index
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %map_l1lu = uniform.def_immutable_mapping([%c0 -> %l1lu0], [%c1 -> %l1lu1]) : index
    %u_l1lu   = uniform.query_map(map:%map_l1lu, key:%tile_id) : index
    %map_sfu  = uniform.def_immutable_mapping([%c0 -> %sfu0],  [%c1 -> %sfu1])  : index
    %u_sfu    = uniform.query_map(map:%map_sfu,  key:%tile_id) : index

    %alloc_l1 = memref.alloc() : memref<1x64xf16, "L1">
    %in_fifo  = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
    %out_fifo = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"SFU" -> "L1LU", 64xf16>

    ktdf_lowering.execute_on %u_l1lu {
      ktdf.data_transfer from %alloc_l1[%c0, %c0] size [1, 64] to %in_fifo size [64] : memref<1x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
    }
    ktdf_lowering.execute_on %u_sfu {
      %reg = memref.alloc() : memref<64xf16, "SFU_REG">
      %weights = bufferization.to_tensor %reg restrict : memref<64xf16, "SFU_REG"> to tensor<64xf16>
      %input  = ktdf.read_from_fifo %in_fifo : !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16> -> tensor<64xf16>
      %init   = tensor.empty() : tensor<64xf16>
      %result = linalg.generic {
        indexing_maps = [#id, #id, #id],
        iterator_types = ["parallel"]
      } ins(%input, %weights : tensor<64xf16>, tensor<64xf16>) outs(%init : tensor<64xf16>) {
      ^bb0(%in: f16, %w: f16, %out: f16):
        %prod = arith.mulf %in, %w : f16
        linalg.yield %prod : f16
      } -> tensor<64xf16>
      ktdf.write_to_fifo %result, %out_fifo : tensor<64xf16>, <"SFU" -> "L1LU", 64xf16>
    }
    ktdf_lowering.execute_on %u_l1lu {
      ktdf.data_transfer from %out_fifo size [64] to %alloc_l1[%c0, %c0] size [1, 64] : !ktdf.fifo.slot<"SFU" -> "L1LU", 64xf16>, memref<1x64xf16, "L1">
    }
    return
  }


  func.func @register_window() attributes {grid = [2]} {
    %l1lu0 = dataflow.get_unit {core = 0 : i32, name = "C0-L1LU", type = "L1LU"} : index
    %l1lu1 = dataflow.get_unit {core = 1 : i32, name = "C1-L1LU", type = "L1LU"} : index
    %sfu0  = dataflow.get_unit {core = 0 : i32, name = "C0-SFU",  type = "SFU"}  : index
    %sfu1  = dataflow.get_unit {core = 1 : i32, name = "C1-SFU",  type = "SFU"}  : index
    %tile_id = ktdp.get_compute_tile_id : index
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %map_l1lu = uniform.def_immutable_mapping([%c0 -> %l1lu0], [%c1 -> %l1lu1]) : index
    %u_l1lu   = uniform.query_map(map:%map_l1lu, key:%tile_id) : index
    %map_sfu  = uniform.def_immutable_mapping([%c0 -> %sfu0],  [%c1 -> %sfu1])  : index
    %u_sfu    = uniform.query_map(map:%map_sfu,  key:%tile_id) : index

    %alloc_l1 = memref.alloc() : memref<1x64xf16, "L1">
    %in_fifo  = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
    %out_fifo = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"SFU" -> "L1LU", 64xf16>

    ktdf_lowering.execute_on %u_l1lu {
      ktdf.data_transfer from %alloc_l1[%c0, %c0] size [1, 64] to %in_fifo size [64] : memref<1x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
    }
    ktdf_lowering.execute_on %u_sfu {
      %reg = memref.alloc() : memref<4x64xf16, "SFU_REG">
      %c2 = arith.constant 2 : index
      %row = memref.subview %reg[%c2, 0] [1, 64] [1, 1] : memref<4x64xf16, "SFU_REG"> to memref<64xf16, strided<[1], offset: ?>, "SFU_REG">
      %weights = bufferization.to_tensor %row restrict : memref<64xf16, strided<[1], offset: ?>, "SFU_REG"> to tensor<64xf16>
      %input  = ktdf.read_from_fifo %in_fifo : !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16> -> tensor<64xf16>
      %init   = tensor.empty() : tensor<64xf16>
      %result = linalg.generic {
        indexing_maps = [#id, #id, #id],
        iterator_types = ["parallel"]
      } ins(%input, %weights : tensor<64xf16>, tensor<64xf16>) outs(%init : tensor<64xf16>) {
      ^bb0(%in: f16, %w: f16, %out: f16):
        %prod = arith.mulf %in, %w : f16
        linalg.yield %prod : f16
      } -> tensor<64xf16>
      ktdf.write_to_fifo %result, %out_fifo : tensor<64xf16>, <"SFU" -> "L1LU", 64xf16>
    }
    ktdf_lowering.execute_on %u_l1lu {
      ktdf.data_transfer from %out_fifo size [64] to %alloc_l1[%c0, %c0] size [1, 64] : !ktdf.fifo.slot<"SFU" -> "L1LU", 64xf16>, memref<1x64xf16, "L1">
    }
    return
  }

}
