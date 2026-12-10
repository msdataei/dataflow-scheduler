// RUN: dataflow-scheduler-opt --ktir-legality-check --verify-diagnostics %s | FileCheck %s

// A conversion between f16 and f32 is accepted when it loads from one view and
// stores to another, and the views declare the arrangement the compute unit
// converts in. With 8 f16 and 4 f32 lanes per slice, f32 vector h holds f16
// lanes 8g + 4h + i of slice g. So either the f32 view is in the 16→32
// arrangement and the f16 view is sequential, or the f16 view is in the 32→16
// arrangement and the f32 view is sequential, in either direction. When
// neither view declares an arrangement, the first is assumed, with a warning.

#row64  = affine_set<(d0, d1) : (d0 == 0, d1 >= 0, -d1 + 63 >= 0)>
#row128 = affine_set<(d0, d1) : (d0 == 0, d1 >= 0, -d1 + 127 >= 0)>
#order  = affine_map<(d0, d1) -> (d0, d1)>
#id2    = affine_map<(d0, d1) -> (d0, d1)>

module {
  ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../../../../Dialect/KTDFArch/sample_device.mlir")

  // Widening into an f32 view in the 16→32 arrangement, two f16 vectors wide.
  // CHECK-LABEL: func.func @widen_into_arranged_f32
  // CHECK:         linalg.generic
  // CHECK:           arith.extf
  func.func @widen_into_arranged_f32() attributes {grid = [1]} {
    %c0 = arith.constant 0 : index
    %a = arith.constant 1024 : index
    %b = arith.constant 4096 : index
    %in = ktdp.construct_memory_view %a, sizes: [1, 128], strides: [128, 1] {
      coordinate_set = #row128, memory_space = #ktdp.memory_space<global>
    } : memref<1x128xf16>
    %out = ktdp.construct_memory_view %b, sizes: [1, 128], strides: [128, 1] {
      coordinate_set = #row128, memory_space = #ktdp.memory_space<global>,
      dataflow_scheduler.element_arrangement = [[1, 4], [8, 8], [4, 2], [64, 2]]
    } : memref<1x128xf32>
    %in_tile = ktdp.construct_access_tile %in[%c0, %c0] {
      access_tile_set = #row128, access_tile_order = #order
    } : memref<1x128xf16> -> !ktdp.access_tile<1x128xindex>
    %x = ktdp.load %in_tile : !ktdp.access_tile<1x128xindex> -> tensor<1x128xf16>
    %e = tensor.empty() : tensor<1x128xf32>
    %y = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
        ins(%x : tensor<1x128xf16>) outs(%e : tensor<1x128xf32>) {
    ^bb0(%v: f16, %o: f32):
      %w = arith.extf %v : f16 to f32
      linalg.yield %w : f32
    } -> tensor<1x128xf32>
    %out_tile = ktdp.construct_access_tile %out[%c0, %c0] {
      access_tile_set = #row128, access_tile_order = #order
    } : memref<1x128xf32> -> !ktdp.access_tile<1x128xindex>
    ktdp.store %y, %out_tile : tensor<1x128xf32>, !ktdp.access_tile<1x128xindex>
    return
  }

  // Widening from an f16 view in the 32→16 arrangement, written as an
  // elementwise op on tensors: the arrangements cancel.
  // CHECK-LABEL: func.func @widen_from_arranged_f16
  // CHECK:         arith.extf
  func.func @widen_from_arranged_f16() attributes {grid = [1]} {
    %c0 = arith.constant 0 : index
    %a = arith.constant 1024 : index
    %b = arith.constant 4096 : index
    %in = ktdp.construct_memory_view %a, sizes: [1, 64], strides: [64, 1] {
      coordinate_set = #row64, memory_space = #ktdp.memory_space<global>,
      dataflow_scheduler.element_arrangement = [[1, 4], [32, 2], [4, 8], [64, 1]]
    } : memref<1x64xf16>
    %out = ktdp.construct_memory_view %b, sizes: [1, 64], strides: [64, 1] {
      coordinate_set = #row64, memory_space = #ktdp.memory_space<global>
    } : memref<1x64xf32>
    %in_tile = ktdp.construct_access_tile %in[%c0, %c0] {
      access_tile_set = #row64, access_tile_order = #order
    } : memref<1x64xf16> -> !ktdp.access_tile<1x64xindex>
    %x = ktdp.load %in_tile : !ktdp.access_tile<1x64xindex> -> tensor<1x64xf16>
    %y = arith.extf %x : tensor<1x64xf16> to tensor<1x64xf32>
    %out_tile = ktdp.construct_access_tile %out[%c0, %c0] {
      access_tile_set = #row64, access_tile_order = #order
    } : memref<1x64xf32> -> !ktdp.access_tile<1x64xindex>
    ktdp.store %y, %out_tile : tensor<1x64xf32>, !ktdp.access_tile<1x64xindex>
    return
  }

  // Narrowing into an f16 view in the 32→16 arrangement. The arrangement is
  // compared element by element, so the level of one position may be left out.
  // CHECK-LABEL: func.func @narrow_into_arranged_f16
  // CHECK:         linalg.generic
  // CHECK:           arith.truncf
  func.func @narrow_into_arranged_f16() attributes {grid = [1]} {
    %c0 = arith.constant 0 : index
    %a = arith.constant 1024 : index
    %b = arith.constant 4096 : index
    %in = ktdp.construct_memory_view %a, sizes: [1, 64], strides: [64, 1] {
      coordinate_set = #row64, memory_space = #ktdp.memory_space<global>
    } : memref<1x64xf32>
    %out = ktdp.construct_memory_view %b, sizes: [1, 64], strides: [64, 1] {
      coordinate_set = #row64, memory_space = #ktdp.memory_space<global>,
      dataflow_scheduler.element_arrangement = [[1, 4], [32, 2], [4, 8]]
    } : memref<1x64xf16>
    %in_tile = ktdp.construct_access_tile %in[%c0, %c0] {
      access_tile_set = #row64, access_tile_order = #order
    } : memref<1x64xf32> -> !ktdp.access_tile<1x64xindex>
    %x = ktdp.load %in_tile : !ktdp.access_tile<1x64xindex> -> tensor<1x64xf32>
    %e = tensor.empty() : tensor<1x64xf16>
    %y = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
        ins(%x : tensor<1x64xf32>) outs(%e : tensor<1x64xf16>) {
    ^bb0(%v: f32, %o: f16):
      %t = arith.truncf %v : f32 to f16
      linalg.yield %t : f16
    } -> tensor<1x64xf16>
    %out_tile = ktdp.construct_access_tile %out[%c0, %c0] {
      access_tile_set = #row64, access_tile_order = #order
    } : memref<1x64xf16> -> !ktdp.access_tile<1x64xindex>
    ktdp.store %y, %out_tile : tensor<1x64xf16>, !ktdp.access_tile<1x64xindex>
    return
  }

  // Narrowing from an f32 view in the 16→32 arrangement, as a widening wrote
  // it: the arrangements cancel.
  // CHECK-LABEL: func.func @narrow_from_arranged_f32
  // CHECK:         linalg.generic
  // CHECK:           arith.truncf
  func.func @narrow_from_arranged_f32() attributes {grid = [1]} {
    %c0 = arith.constant 0 : index
    %a = arith.constant 1024 : index
    %b = arith.constant 4096 : index
    %in = ktdp.construct_memory_view %a, sizes: [1, 128], strides: [128, 1] {
      coordinate_set = #row128, memory_space = #ktdp.memory_space<global>,
      dataflow_scheduler.element_arrangement = [[1, 4], [8, 8], [4, 2], [64, 2]]
    } : memref<1x128xf32>
    %out = ktdp.construct_memory_view %b, sizes: [1, 128], strides: [128, 1] {
      coordinate_set = #row128, memory_space = #ktdp.memory_space<global>
    } : memref<1x128xf16>
    %in_tile = ktdp.construct_access_tile %in[%c0, %c0] {
      access_tile_set = #row128, access_tile_order = #order
    } : memref<1x128xf32> -> !ktdp.access_tile<1x128xindex>
    %x = ktdp.load %in_tile : !ktdp.access_tile<1x128xindex> -> tensor<1x128xf32>
    %e = tensor.empty() : tensor<1x128xf16>
    %y = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
        ins(%x : tensor<1x128xf32>) outs(%e : tensor<1x128xf16>) {
    ^bb0(%v: f32, %o: f16):
      %t = arith.truncf %v : f32 to f16
      linalg.yield %t : f16
    } -> tensor<1x128xf16>
    %out_tile = ktdp.construct_access_tile %out[%c0, %c0] {
      access_tile_set = #row128, access_tile_order = #order
    } : memref<1x128xf16> -> !ktdp.access_tile<1x128xindex>
    ktdp.store %y, %out_tile : tensor<1x128xf16>, !ktdp.access_tile<1x128xindex>
    return
  }

  // Widening between views that declare no arrangement: the f32 view is
  // assumed to be in the 16→32 arrangement, with a warning.
  // CHECK-LABEL: func.func @widen_unarranged
  // CHECK:         linalg.generic
  // CHECK:           arith.extf
  func.func @widen_unarranged() attributes {grid = [1]} {
    %c0 = arith.constant 0 : index
    %a = arith.constant 1024 : index
    %b = arith.constant 4096 : index
    // expected-note @+1 {{f16 view}}
    %in = ktdp.construct_memory_view %a, sizes: [1, 128], strides: [128, 1] {
      coordinate_set = #row128, memory_space = #ktdp.memory_space<global>
    } : memref<1x128xf16>
    // expected-note @+1 {{f32 view}}
    %out = ktdp.construct_memory_view %b, sizes: [1, 128], strides: [128, 1] {
      coordinate_set = #row128, memory_space = #ktdp.memory_space<global>
    } : memref<1x128xf32>
    %in_tile = ktdp.construct_access_tile %in[%c0, %c0] {
      access_tile_set = #row128, access_tile_order = #order
    } : memref<1x128xf16> -> !ktdp.access_tile<1x128xindex>
    %x = ktdp.load %in_tile : !ktdp.access_tile<1x128xindex> -> tensor<1x128xf16>
    %e = tensor.empty() : tensor<1x128xf32>
    // expected-warning @+1 {{neither view of this conversion between f16 and f32 declares 'dataflow_scheduler.element_arrangement'; assuming the f16 view is sequential and the f32 view has 'dataflow_scheduler.element_arrangement' = [[1, 4], [8, 8], [4, 2], [64, 2]]}}
    %y = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
        ins(%x : tensor<1x128xf16>) outs(%e : tensor<1x128xf32>) {
    ^bb0(%v: f16, %o: f32):
      %w = arith.extf %v : f16 to f32
      linalg.yield %w : f32
    } -> tensor<1x128xf32>
    %out_tile = ktdp.construct_access_tile %out[%c0, %c0] {
      access_tile_set = #row128, access_tile_order = #order
    } : memref<1x128xf32> -> !ktdp.access_tile<1x128xindex>
    ktdp.store %y, %out_tile : tensor<1x128xf32>, !ktdp.access_tile<1x128xindex>
    return
  }

  // Narrowing between views that declare no arrangement: the same assumption,
  // so a narrowing undoes a widening.
  // CHECK-LABEL: func.func @narrow_unarranged
  // CHECK:         linalg.generic
  // CHECK:           arith.truncf
  func.func @narrow_unarranged() attributes {grid = [1]} {
    %c0 = arith.constant 0 : index
    %a = arith.constant 1024 : index
    %b = arith.constant 4096 : index
    // expected-note @+1 {{f32 view}}
    %in = ktdp.construct_memory_view %a, sizes: [1, 64], strides: [64, 1] {
      coordinate_set = #row64, memory_space = #ktdp.memory_space<global>
    } : memref<1x64xf32>
    // expected-note @+1 {{f16 view}}
    %out = ktdp.construct_memory_view %b, sizes: [1, 64], strides: [64, 1] {
      coordinate_set = #row64, memory_space = #ktdp.memory_space<global>
    } : memref<1x64xf16>
    %in_tile = ktdp.construct_access_tile %in[%c0, %c0] {
      access_tile_set = #row64, access_tile_order = #order
    } : memref<1x64xf32> -> !ktdp.access_tile<1x64xindex>
    %x = ktdp.load %in_tile : !ktdp.access_tile<1x64xindex> -> tensor<1x64xf32>
    %e = tensor.empty() : tensor<1x64xf16>
    // expected-warning @+1 {{neither view of this conversion between f16 and f32 declares 'dataflow_scheduler.element_arrangement'; assuming the f16 view is sequential and the f32 view has 'dataflow_scheduler.element_arrangement' = [[1, 4], [8, 8], [4, 2], [64, 1]]}}
    %y = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
        ins(%x : tensor<1x64xf32>) outs(%e : tensor<1x64xf16>) {
    ^bb0(%v: f32, %o: f16):
      %t = arith.truncf %v : f32 to f16
      linalg.yield %t : f16
    } -> tensor<1x64xf16>
    %out_tile = ktdp.construct_access_tile %out[%c0, %c0] {
      access_tile_set = #row64, access_tile_order = #order
    } : memref<1x64xf16> -> !ktdp.access_tile<1x64xindex>
    ktdp.store %y, %out_tile : tensor<1x64xf16>, !ktdp.access_tile<1x64xindex>
    return
  }
}
