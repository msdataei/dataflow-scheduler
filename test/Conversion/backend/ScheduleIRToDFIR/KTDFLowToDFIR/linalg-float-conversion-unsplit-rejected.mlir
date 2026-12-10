// RUN: not dataflow-scheduler-opt -pass-pipeline="builtin.module(ktdflowering-to-dfir)" %s 2>&1 | FileCheck %s

// A float conversion that was not split into one linalg.generic per vector.
//
// The elementwise lowering ignores indexing maps, so it would lower this to
// one cast of 64 lanes and claim it holds 64 f32 lanes in order, which is not
// what the compute unit computes: it converts within each slice and gives two
// f32 vectors. So the lowering refuses it rather than giving a wrong answer.

// CHECK: error: float conversion is not in the form ktir-split-float-conversions leaves: one linalg.generic per vector of the wide type

#id = affine_map<(d0) -> (d0)>

module {
  ktdf_arch.device @sample_device attributes {} import("../../../../Dialect/KTDFArch/sample_device.mlir")

  func.func @unsplit_conversion() attributes {grid = [2]} {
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
    %out_fifo = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"SFU" -> "L1LU", 64xf32>
    %dst      = memref.alloc() : memref<1x64xf32, "L1">

    ktdf_lowering.execute_on %u_l1lu {
      ktdf.data_transfer from %alloc_l1[%c0, %c0] size [1, 64] to %in_fifo size [64] : memref<1x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
    }
    ktdf_lowering.execute_on %u_sfu {
      %input  = ktdf.read_from_fifo %in_fifo : !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16> -> tensor<64xf16>
      %init   = tensor.empty() : tensor<64xf32>
      %result = linalg.generic {
        indexing_maps = [#id, #id],
        iterator_types = ["parallel"]
      } ins(%input : tensor<64xf16>) outs(%init : tensor<64xf32>) {
      ^bb0(%in: f16, %out: f32):
        %v = arith.extf %in : f16 to f32
        linalg.yield %v : f32
      } -> tensor<64xf32>
      ktdf.write_to_fifo %result, %out_fifo : tensor<64xf32>, <"SFU" -> "L1LU", 64xf32>
    }
    ktdf_lowering.execute_on %u_l1lu {
      ktdf.data_transfer from %out_fifo size [64] to %dst[%c0, %c0] size [1, 64] : !ktdf.fifo.slot<"SFU" -> "L1LU", 64xf32>, memref<1x64xf32, "L1">
    }
    return
  }
}
