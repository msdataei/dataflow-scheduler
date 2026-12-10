// RUN: dataflow-scheduler-opt -pass-pipeline="builtin.module(ktdflowering-to-dfir)" %s | FileCheck %s

// A float conversion as ktir-split-float-conversions leaves it, lowered to the
// casts, shuffles and pack the compute unit converts with.
//
// The conversion stays within each slice of a vector: with 8 f16 or 4 f32
// lanes per slice, f32 vector h holds f16 lanes 8g + 4h + i of slice g. The
// stick dim is split as [slices, parts, lanes] = [8, 2, 4], and each part is
// one f32 vector with a FIFO of its own.

// Widening: one f16 vector in, one cast and shuffle per f32 vector out. Each
// shuffle reads a cast of its own.
// CHECK-LABEL: func.func @widening
// CHECK:       %[[X:.*]] = dataflow.receive %{{.*}} : vector<64xf16>
// CHECK-NEXT:  %[[W0:.*]] = vectorchain.cast %[[X]] : vector<64xf16>, vector<64xf32>
// CHECK-NEXT:  %[[Y0:.*]] = vectorchain.shuffle input(%[[W0]]) {indices = [0 : i32, 1 : i32, 2 : i32, 3 : i32], repetition = 8 : i32} : vector<64xf32>, vector<32xf32>
// CHECK-NEXT:  %[[W1:.*]] = vectorchain.cast %[[X]] : vector<64xf16>, vector<64xf32>
// CHECK-NEXT:  %[[Y1:.*]] = vectorchain.shuffle input(%[[W1]]) {indices = [4 : i32, 5 : i32, 6 : i32, 7 : i32], repetition = 8 : i32} : vector<64xf32>, vector<32xf32>
// CHECK:       dataflow.send %{{.*}}, %[[Y0]] : vector<32xf32>
// CHECK:       dataflow.send %{{.*}}, %[[Y1]] : vector<32xf32>

// Narrowing: one f32 vector per part in, a cast each, and the pack that
// interleaves them slice by slice into one f16 vector.
// CHECK-LABEL: func.func @narrowing
// CHECK:       %[[P0:.*]] = dataflow.receive %{{.*}} : vector<32xf32>
// CHECK:       %[[P1:.*]] = dataflow.receive %{{.*}} : vector<32xf32>
// CHECK-NEXT:  %[[N0:.*]] = vectorchain.cast %[[P0]] : vector<32xf32>, vector<32xf16>
// CHECK-NEXT:  %[[N1:.*]] = vectorchain.cast %[[P1]] : vector<32xf32>, vector<32xf16>
// CHECK-NEXT:  %[[N:.*]] = vectorchain.pack %[[N0]], %[[N1]] {indices = [0 : i32, 1 : i32, 2 : i32, 3 : i32, 4 : i32, 5 : i32, 6 : i32, 7 : i32], repetition = 8 : index} : vector<32xf16>, vector<32xf16>, vector<64xf16>
// CHECK:       dataflow.send %{{.*}}, %[[N]] : vector<64xf16>

#id4   = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#part0 = affine_map<(d0, d1, d2, d3) -> (d0, d1, 0, d3)>
#part1 = affine_map<(d0, d1, d2, d3) -> (d0, d1, 1, d3)>

module {
  ktdf_arch.device @sample_device attributes {} import("../../../../Dialect/KTDFArch/sample_device.mlir")

  func.func @widening() attributes {grid = [2]} {
    %l1lu0 = dataflow.get_unit {core = 0 : i32, name = "C0-L1LU", type = "L1LU"} : index
    %l1lu1 = dataflow.get_unit {core = 1 : i32, name = "C1-L1LU", type = "L1LU"} : index
    %sfu0  = dataflow.get_unit {core = 0 : i32, name = "C0-SFU",  type = "SFU"}  : index
    %sfu1  = dataflow.get_unit {core = 1 : i32, name = "C1-SFU",  type = "SFU"}  : index
    %l1su0 = dataflow.get_unit {core = 0 : i32, name = "C0-L1SU", type = "L1SU"} : index
    %l1su1 = dataflow.get_unit {core = 1 : i32, name = "C1-L1SU", type = "L1SU"} : index
    %tile_id = ktdp.get_compute_tile_id : index
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c32 = arith.constant 32 : index
    %map_l1lu = uniform.def_immutable_mapping([%c0 -> %l1lu0], [%c1 -> %l1lu1]) : index
    %u_l1lu   = uniform.query_map(map:%map_l1lu, key:%tile_id) : index
    %map_sfu  = uniform.def_immutable_mapping([%c0 -> %sfu0],  [%c1 -> %sfu1])  : index
    %u_sfu    = uniform.query_map(map:%map_sfu,  key:%tile_id) : index
    %map_l1su = uniform.def_immutable_mapping([%c0 -> %l1su0], [%c1 -> %l1su1]) : index
    %u_l1su   = uniform.query_map(map:%map_l1su, key:%tile_id) : index

    %src  = memref.alloc() : memref<1x64xf16, "L1">
    %dst  = memref.alloc() : memref<1x64xf32, "L1">
    %in   = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
    %out0 = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"SFU" -> "L1SU", 32xf32>
    %out1 = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"SFU" -> "L1SU", 32xf32>

    ktdf_lowering.execute_on %u_l1lu {
      ktdf.data_transfer from %src[%c0, %c0] size [1, 64] to %in size [64] : memref<1x64xf16, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
    }
    ktdf_lowering.execute_on %u_sfu {
      %x  = ktdf.read_from_fifo %in : !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16> -> tensor<1x8x2x4xf16>
      %e0 = tensor.empty() : tensor<1x8x1x4xf32>
      %y0 = linalg.generic {indexing_maps = [#part0, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
          ins(%x : tensor<1x8x2x4xf16>) outs(%e0 : tensor<1x8x1x4xf32>) {
      ^bb0(%a: f16, %o: f32):
        %w = arith.extf %a : f16 to f32
        linalg.yield %w : f32
      } -> tensor<1x8x1x4xf32>
      %e1 = tensor.empty() : tensor<1x8x1x4xf32>
      %y1 = linalg.generic {indexing_maps = [#part1, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
          ins(%x : tensor<1x8x2x4xf16>) outs(%e1 : tensor<1x8x1x4xf32>) {
      ^bb0(%a: f16, %o: f32):
        %w = arith.extf %a : f16 to f32
        linalg.yield %w : f32
      } -> tensor<1x8x1x4xf32>
      ktdf.write_to_fifo %y0, %out0 : tensor<1x8x1x4xf32>, <"SFU" -> "L1SU", 32xf32>
      ktdf.write_to_fifo %y1, %out1 : tensor<1x8x1x4xf32>, <"SFU" -> "L1SU", 32xf32>
    }
    ktdf_lowering.execute_on %u_l1su {
      ktdf.data_transfer from %out0 size [32] to %dst[%c0, %c0] size [1, 32] : !ktdf.fifo.slot<"SFU" -> "L1SU", 32xf32>, memref<1x64xf32, "L1">
      ktdf.data_transfer from %out1 size [32] to %dst[%c0, %c32] size [1, 32] : !ktdf.fifo.slot<"SFU" -> "L1SU", 32xf32>, memref<1x64xf32, "L1">
    }
    return
  }

  func.func @narrowing() attributes {grid = [2]} {
    %l1lu0 = dataflow.get_unit {core = 0 : i32, name = "C0-L1LU", type = "L1LU"} : index
    %l1lu1 = dataflow.get_unit {core = 1 : i32, name = "C1-L1LU", type = "L1LU"} : index
    %sfu0  = dataflow.get_unit {core = 0 : i32, name = "C0-SFU",  type = "SFU"}  : index
    %sfu1  = dataflow.get_unit {core = 1 : i32, name = "C1-SFU",  type = "SFU"}  : index
    %l1su0 = dataflow.get_unit {core = 0 : i32, name = "C0-L1SU", type = "L1SU"} : index
    %l1su1 = dataflow.get_unit {core = 1 : i32, name = "C1-L1SU", type = "L1SU"} : index
    %tile_id = ktdp.get_compute_tile_id : index
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c32 = arith.constant 32 : index
    %map_l1lu = uniform.def_immutable_mapping([%c0 -> %l1lu0], [%c1 -> %l1lu1]) : index
    %u_l1lu   = uniform.query_map(map:%map_l1lu, key:%tile_id) : index
    %map_sfu  = uniform.def_immutable_mapping([%c0 -> %sfu0],  [%c1 -> %sfu1])  : index
    %u_sfu    = uniform.query_map(map:%map_sfu,  key:%tile_id) : index
    %map_l1su = uniform.def_immutable_mapping([%c0 -> %l1su0], [%c1 -> %l1su1]) : index
    %u_l1su   = uniform.query_map(map:%map_l1su, key:%tile_id) : index

    %src = memref.alloc() : memref<1x64xf32, "L1">
    %dst = memref.alloc() : memref<1x64xf16, "L1">
    %in0 = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"L1LU" -> "SFU", 32xf32>
    %in1 = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"L1LU" -> "SFU", 32xf32>
    %out = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"SFU" -> "L1SU", 64xf16>

    ktdf_lowering.execute_on %u_l1lu {
      ktdf.data_transfer from %src[%c0, %c0] size [1, 32] to %in0 size [32] : memref<1x64xf32, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 32xf32>
      ktdf.data_transfer from %src[%c0, %c32] size [1, 32] to %in1 size [32] : memref<1x64xf32, "L1">, !ktdf.fifo.slot<"L1LU" -> "SFU", 32xf32>
    }
    ktdf_lowering.execute_on %u_sfu {
      %p0 = ktdf.read_from_fifo %in0 : !ktdf.fifo.slot<"L1LU" -> "SFU", 32xf32> -> tensor<1x8x1x4xf32>
      %p1 = ktdf.read_from_fifo %in1 : !ktdf.fifo.slot<"L1LU" -> "SFU", 32xf32> -> tensor<1x8x1x4xf32>
      %e  = tensor.empty() : tensor<1x8x2x4xf16>
      %n  = linalg.generic {indexing_maps = [#part0, #part0, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
          ins(%p0, %p1 : tensor<1x8x1x4xf32>, tensor<1x8x1x4xf32>) outs(%e : tensor<1x8x2x4xf16>) {
      ^bb0(%a0: f32, %a1: f32, %o: f16):
        %h     = linalg.index 2 : index
        %zero  = arith.constant 0 : index
        %first = arith.cmpi eq, %h, %zero : index
        %s     = arith.select %first, %a0, %a1 : f32
        %t     = arith.truncf %s : f32 to f16
        linalg.yield %t : f16
      } -> tensor<1x8x2x4xf16>
      ktdf.write_to_fifo %n, %out : tensor<1x8x2x4xf16>, <"SFU" -> "L1SU", 64xf16>
    }
    ktdf_lowering.execute_on %u_l1su {
      ktdf.data_transfer from %out size [64] to %dst[%c0, %c0] size [1, 64] : !ktdf.fifo.slot<"SFU" -> "L1SU", 64xf16>, memref<1x64xf16, "L1">
    }
    return
  }
}
