// RUN: dataflow-scheduler-opt --ktir-split-float-conversions --split-input-file %s | FileCheck %s

// A tile of a conversion between f16 and f32 is one f16 vector. With 8 f16 and
// 4 f32 lanes per slice, f32 vector h holds f16 lanes 8g + 4h + i of slice g,
// so the tile is converted as [slices, parts, lanes] = [8, 2, 4], and each part
// is one f32 vector, stored or loaded 32 elements after the one before.

// Widening: one conversion and one store per part.
// CHECK-DAG:   #[[PART0:.+]] = affine_map<(d0, d1, d2) -> (d0, 0, d2)>
// CHECK-DAG:   #[[PART1:.+]] = affine_map<(d0, d1, d2) -> (d0, 1, d2)>
// CHECK-DAG:   #[[ID:.+]] = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
// CHECK-DAG:   #[[NEXT:.+]] = affine_map<(d0) -> (d0 + 32)>
// CHECK-LABEL: func.func @widening
// CHECK:         %[[X:.+]] = ktdp_lowering.load %{{.+}}[%[[R:[a-z0-9_]+]], %[[C:[a-z0-9_]+]]] [1, 64] [1, 1] : memref<4x128xf16> -> tensor<1x64xf16>
// CHECK-NEXT:    %[[X1:.+]] = tensor.collapse_shape %[[X]] {{\[}}[0, 1]] : tensor<1x64xf16> into tensor<64xf16>
// CHECK-NEXT:    %[[X3:.+]] = tensor.expand_shape %[[X1]] {{\[}}[0, 1, 2]] output_shape [8, 2, 4] : tensor<64xf16> into tensor<8x2x4xf16>
// CHECK-NEXT:    %[[E0:.+]] = tensor.empty() : tensor<8x1x4xf32>
// CHECK-NEXT:    %[[Y0:.+]] = linalg.generic {indexing_maps = [#[[PART0]], #[[ID]]], iterator_types = ["parallel", "parallel", "parallel"]} ins(%[[X3]] : tensor<8x2x4xf16>) outs(%[[E0]] : tensor<8x1x4xf32>) attrs = {dataflow_scheduler.vector_lanes = 64 : i64, ktdf_arch.maps_to = "SFU"}
// CHECK:           arith.extf
// CHECK:         %[[E1:.+]] = tensor.empty() : tensor<8x1x4xf32>
// CHECK-NEXT:    %[[Y1:.+]] = linalg.generic {indexing_maps = [#[[PART1]], #[[ID]]], {{.+}}} ins(%[[X3]] : tensor<8x2x4xf16>) outs(%[[E1]] : tensor<8x1x4xf32>)
// CHECK:           arith.extf
// CHECK:         %[[S0:.+]] = tensor.collapse_shape %[[Y0]] {{\[}}[0, 1, 2]] : tensor<8x1x4xf32> into tensor<32xf32>
// CHECK-NEXT:    %[[T0:.+]] = tensor.expand_shape %[[S0]] {{\[}}[0, 1]] output_shape [1, 32] : tensor<32xf32> into tensor<1x32xf32>
// CHECK-NEXT:    ktdp_lowering.store %[[T0]] into %{{.+}}[%[[R]], %[[C]]] [1, 32] [1, 1] : tensor<1x32xf32> into memref<4x128xf32>
// CHECK-NEXT:    %[[S1:.+]] = tensor.collapse_shape %[[Y1]] {{\[}}[0, 1, 2]] : tensor<8x1x4xf32> into tensor<32xf32>
// CHECK-NEXT:    %[[T1:.+]] = tensor.expand_shape %[[S1]] {{\[}}[0, 1]] output_shape [1, 32] : tensor<32xf32> into tensor<1x32xf32>
// CHECK-NEXT:    %[[C1:.+]] = affine.apply #[[NEXT]](%[[C]])
// CHECK-NEXT:    ktdp_lowering.store %[[T1]] into %{{.+}}[%[[R]], %[[C1]]] [1, 32] [1, 1] : tensor<1x32xf32> into memref<4x128xf32>
// CHECK-NOT:     ktdp_lowering.store
// CHECK-NOT:     tensor.empty() : tensor<1x64xf32>

#id2 = affine_map<(d0, d1) -> (d0, d1)>
module {
  ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../../../../Dialect/KTDFArch/sample_device.mlir")
  func.func @widening(%in: memref<4x128xf16>, %out: memref<4x128xf32>) attributes {grid = [1]} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c64 = arith.constant 64 : index
    %c128 = arith.constant 128 : index
    scf.for %r = %c0 to %c4 step %c1 {
      scf.for %c = %c0 to %c128 step %c64 {
        %x = ktdp_lowering.load %in[%r, %c] [1, 64] [1, 1] : memref<4x128xf16> -> tensor<1x64xf16>
        %e = tensor.empty() : tensor<1x64xf32>
        %y = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
            ins(%x : tensor<1x64xf16>) outs(%e : tensor<1x64xf32>) attrs = {dataflow_scheduler.vector_lanes = 64 : i64, ktdf_arch.maps_to = "SFU"} {
        ^bb0(%a: f16, %o: f32):
          %w = arith.extf %a : f16 to f32
          linalg.yield %w : f32
        } -> tensor<1x64xf32>
        ktdp_lowering.store %y into %out[%r, %c] [1, 64] [1, 1] : tensor<1x64xf32> into memref<4x128xf32>
      }
    }
    return
  }
}

// -----


// Narrowing: one load per part, and one conversion of all of them that takes
// element (g, h, i) from part h.
// CHECK-DAG:   #[[PART0:.+]] = affine_map<(d0, d1, d2) -> (d0, 0, d2)>
// CHECK-DAG:   #[[ID:.+]] = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
// CHECK-DAG:   #[[NEXT:.+]] = affine_map<(d0) -> (d0 + 32)>
// CHECK-LABEL: func.func @narrowing
// CHECK:         %[[L0:.+]] = ktdp_lowering.load %{{.+}}[%[[R:[a-z0-9_]+]], %[[C:[a-z0-9_]+]]] [1, 32] [1, 1] : memref<4x128xf32> -> tensor<1x32xf32>
// CHECK-NEXT:    %[[F0:.+]] = tensor.collapse_shape %[[L0]] {{\[}}[0, 1]] : tensor<1x32xf32> into tensor<32xf32>
// CHECK-NEXT:    %[[P0:.+]] = tensor.expand_shape %[[F0]] {{\[}}[0, 1, 2]] output_shape [8, 1, 4] : tensor<32xf32> into tensor<8x1x4xf32>
// CHECK-NEXT:    %[[C1:.+]] = affine.apply #[[NEXT]](%[[C]])
// CHECK-NEXT:    %[[L1:.+]] = ktdp_lowering.load %{{.+}}[%[[R]], %[[C1]]] [1, 32] [1, 1] : memref<4x128xf32> -> tensor<1x32xf32>
// CHECK-NEXT:    %[[F1:.+]] = tensor.collapse_shape %[[L1]] {{\[}}[0, 1]] : tensor<1x32xf32> into tensor<32xf32>
// CHECK-NEXT:    %[[P1:.+]] = tensor.expand_shape %[[F1]] {{\[}}[0, 1, 2]] output_shape [8, 1, 4] : tensor<32xf32> into tensor<8x1x4xf32>
// CHECK-NEXT:    %[[E:.+]] = tensor.empty() : tensor<8x2x4xf16>
// CHECK-NEXT:    %[[N3:.+]] = linalg.generic {indexing_maps = [#[[PART0]], #[[PART0]], #[[ID]]], {{.+}}} ins(%[[P0]], %[[P1]] : tensor<8x1x4xf32>, tensor<8x1x4xf32>) outs(%[[E]] : tensor<8x2x4xf16>)
// CHECK-NEXT:    ^bb0(%[[A0:.+]]: f32, %[[A1:.+]]: f32, %{{.+}}: f16):
// CHECK-NEXT:      %[[H:.+]] = linalg.index 1 : index
// CHECK-NEXT:      %[[ZERO:.+]] = arith.constant 0 : index
// CHECK-NEXT:      %[[FIRST:.+]] = arith.cmpi eq, %[[H]], %[[ZERO]] : index
// CHECK-NEXT:      %[[S:.+]] = arith.select %[[FIRST]], %[[A0]], %[[A1]] : f32
// CHECK-NEXT:      %[[T:.+]] = arith.truncf %[[S]] : f32 to f16
// CHECK-NEXT:      linalg.yield %[[T]] : f16
// CHECK:         %[[N1:.+]] = tensor.collapse_shape %[[N3]] {{\[}}[0, 1, 2]] : tensor<8x2x4xf16> into tensor<64xf16>
// CHECK-NEXT:    %[[N:.+]] = tensor.expand_shape %[[N1]] {{\[}}[0, 1]] output_shape [1, 64] : tensor<64xf16> into tensor<1x64xf16>
// CHECK-NEXT:    ktdp_lowering.store %[[N]] into %{{.+}}[%[[R]], %[[C]]] [1, 64] [1, 1] : tensor<1x64xf16> into memref<4x128xf16>
// CHECK-NOT:     ktdp_lowering.load

#id2 = affine_map<(d0, d1) -> (d0, d1)>
module {
  ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../../../../Dialect/KTDFArch/sample_device.mlir")
  func.func @narrowing(%in: memref<4x128xf32>, %out: memref<4x128xf16>) attributes {grid = [1]} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c64 = arith.constant 64 : index
    %c128 = arith.constant 128 : index
    scf.for %r = %c0 to %c4 step %c1 {
      scf.for %c = %c0 to %c128 step %c64 {
        %x = ktdp_lowering.load %in[%r, %c] [1, 64] [1, 1] : memref<4x128xf32> -> tensor<1x64xf32>
        %e = tensor.empty() : tensor<1x64xf16>
        %y = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
            ins(%x : tensor<1x64xf32>) outs(%e : tensor<1x64xf16>) attrs = {dataflow_scheduler.vector_lanes = 64 : i64, ktdf_arch.maps_to = "SFU"} {
        ^bb0(%a: f32, %o: f16):
          %t = arith.truncf %a : f32 to f16
          linalg.yield %t : f16
        } -> tensor<1x64xf16>
        ktdp_lowering.store %y into %out[%r, %c] [1, 64] [1, 1] : tensor<1x64xf16> into memref<4x128xf16>
      }
    }
    return
  }
}

// -----

// A tile whose unit dims were dropped before the conversion: the split form
// takes the tile from the load and gives each part to the store, through the
// reshapes between them.
// CHECK-LABEL: func.func @unit_dims_dropped
// CHECK:         %[[X:.+]] = ktdp_lowering.load %{{.+}} [1, 64] [1, 1] : memref<1x64xf16> -> tensor<1x64xf16>
// CHECK-NEXT:    %[[X1:.+]] = tensor.collapse_shape %[[X]] {{\[}}[0, 1]] : tensor<1x64xf16> into tensor<64xf16>
// CHECK-NEXT:    tensor.expand_shape %[[X1]] {{\[}}[0, 1, 2]] output_shape [8, 2, 4] : tensor<64xf16> into tensor<8x2x4xf16>
// CHECK-NOT:     tensor.collapse_shape %[[X]]
// CHECK-COUNT-2: ktdp_lowering.store %{{.+}} [1, 32] [1, 1] : tensor<1x32xf32> into memref<1x64xf32>
// CHECK-NOT:     tensor<64xf32>

#id1 = affine_map<(d0) -> (d0)>
module {
  ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../../../../Dialect/KTDFArch/sample_device.mlir")
  func.func @unit_dims_dropped(%in: memref<1x64xf16>, %out: memref<1x64xf32>) attributes {grid = [1]} {
    %c0 = arith.constant 0 : index
    %x = ktdp_lowering.load %in[%c0, %c0] [1, 64] [1, 1] : memref<1x64xf16> -> tensor<1x64xf16>
    %x1 = tensor.collapse_shape %x [[0, 1]] : tensor<1x64xf16> into tensor<64xf16>
    %e = tensor.empty() : tensor<64xf32>
    %y = linalg.generic {indexing_maps = [#id1, #id1], iterator_types = ["parallel"]}
        ins(%x1 : tensor<64xf16>) outs(%e : tensor<64xf32>) attrs = {ktdf_arch.maps_to = "SFU"} {
    ^bb0(%a: f16, %o: f32):
      %w = arith.extf %a : f16 to f32
      linalg.yield %w : f32
    } -> tensor<64xf32>
    %y2 = tensor.expand_shape %y [[0, 1]] output_shape [1, 64] : tensor<64xf32> into tensor<1x64xf32>
    ktdp_lowering.store %y2 into %out[%c0, %c0] [1, 64] [1, 1] : tensor<1x64xf32> into memref<1x64xf32>
    return
  }
}

// -----

// The tile is aligned through a reinterpret cast of the view, at an offset that
// is a multiple of the vector from its origin.
// CHECK-LABEL: func.func @aligned_through_cast
// CHECK-COUNT-2: ktdp_lowering.store %{{.+}} [1, 32] [1, 1] : tensor<1x32xf32> into memref<2x128xf32, strided<[128, 1], offset: ?>>

#id2 = affine_map<(d0, d1) -> (d0, d1)>
module {
  ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../../../../Dialect/KTDFArch/sample_device.mlir")
  func.func @aligned_through_cast(%in: memref<1x64xf16>, %view: memref<8x128xf32>) attributes {grid = [2]} {
    %c0 = arith.constant 0 : index
    %c64 = arith.constant 64 : index
    %c256 = arith.constant 256 : index
    %id = ktdp.get_compute_tile_id : index
    %offset = arith.muli %id, %c256 : index
    %out = memref.reinterpret_cast %view to offset: [%offset], sizes: [2, 128], strides: [128, 1] : memref<8x128xf32> to memref<2x128xf32, strided<[128, 1], offset: ?>>
    %x = ktdp_lowering.load %in[%c0, %c0] [1, 64] [1, 1] : memref<1x64xf16> -> tensor<1x64xf16>
    %e = tensor.empty() : tensor<1x64xf32>
    %y = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
        ins(%x : tensor<1x64xf16>) outs(%e : tensor<1x64xf32>) attrs = {ktdf_arch.maps_to = "SFU"} {
    ^bb0(%a: f16, %o: f32):
      %w = arith.extf %a : f16 to f32
      linalg.yield %w : f32
    } -> tensor<1x64xf32>
    ktdp_lowering.store %y into %out[%c0, %c64] [1, 64] [1, 1] : tensor<1x64xf32> into memref<2x128xf32, strided<[128, 1], offset: ?>>
    return
  }
}
