// RUN: dataflow-scheduler-opt --ktir-legality-check --split-input-file --verify-diagnostics %s

// A widening into an f32 view in the 32→16 arrangement, the inverse of the
// one the compute unit converts to.
#row = affine_set<(d0, d1) : (d0 == 0, d1 >= 0, -d1 + 63 >= 0)>
#order = affine_map<(d0, d1) -> (d0, d1)>
#id2 = affine_map<(d0, d1) -> (d0, d1)>
module {
  ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../../../../Dialect/KTDFArch/sample_device.mlir")
  func.func @inverse_arrangement() attributes {grid = [1]} {
    %c0 = arith.constant 0 : index
    %a = arith.constant 1024 : index
    %b = arith.constant 4096 : index
    // expected-note @+1 {{f16 view}}
    %in = ktdp.construct_memory_view %a, sizes: [1, 64], strides: [64, 1] {
      coordinate_set = #row, memory_space = #ktdp.memory_space<global>
    } : memref<1x64xf16>
    // expected-note @+1 {{f32 view}}
    %out = ktdp.construct_memory_view %b, sizes: [1, 64], strides: [64, 1] {
      coordinate_set = #row, memory_space = #ktdp.memory_space<global>,
      dataflow_scheduler.element_arrangement = [[1, 4], [32, 2], [4, 8], [64, 1]]
    } : memref<1x64xf32>
    %in_tile = ktdp.construct_access_tile %in[%c0, %c0] {
      access_tile_set = #row, access_tile_order = #order
    } : memref<1x64xf16> -> !ktdp.access_tile<1x64xindex>
    %x = ktdp.load %in_tile : !ktdp.access_tile<1x64xindex> -> tensor<1x64xf16>
    %e = tensor.empty() : tensor<1x64xf32>
    // expected-error @+1 {{V1 only supports a conversion between f16 and f32 whose f32 view has 'dataflow_scheduler.element_arrangement' = [[1, 4], [8, 8], [4, 2], [64, 1]] and whose f16 view has none, or whose f16 view has 'dataflow_scheduler.element_arrangement' = [[1, 4], [32, 2], [4, 8], [64, 1]] and whose f32 view has none}}
    %y = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
        ins(%x : tensor<1x64xf16>) outs(%e : tensor<1x64xf32>) {
    ^bb0(%v: f16, %o: f32):
      %c = arith.extf %v : f16 to f32
      linalg.yield %c : f32
    } -> tensor<1x64xf32>
    %out_tile = ktdp.construct_access_tile %out[%c0, %c0] {
      access_tile_set = #row, access_tile_order = #order
    } : memref<1x64xf32> -> !ktdp.access_tile<1x64xindex>
    ktdp.store %y, %out_tile : tensor<1x64xf32>, !ktdp.access_tile<1x64xindex>
    return
  }
}

// -----

// A narrowing between views that are both arranged.
#row = affine_set<(d0, d1) : (d0 == 0, d1 >= 0, -d1 + 63 >= 0)>
#order = affine_map<(d0, d1) -> (d0, d1)>
#id2 = affine_map<(d0, d1) -> (d0, d1)>
module {
  ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../../../../Dialect/KTDFArch/sample_device.mlir")
  func.func @both_arranged() attributes {grid = [1]} {
    %c0 = arith.constant 0 : index
    %a = arith.constant 1024 : index
    %b = arith.constant 4096 : index
    // expected-note @+1 {{f32 view}}
    %in = ktdp.construct_memory_view %a, sizes: [1, 64], strides: [64, 1] {
      coordinate_set = #row, memory_space = #ktdp.memory_space<global>,
      dataflow_scheduler.element_arrangement = [[1, 4], [8, 8], [4, 2], [64, 1]]
    } : memref<1x64xf32>
    // expected-note @+1 {{f16 view}}
    %out = ktdp.construct_memory_view %b, sizes: [1, 64], strides: [64, 1] {
      coordinate_set = #row, memory_space = #ktdp.memory_space<global>,
      dataflow_scheduler.element_arrangement = [[1, 4], [32, 2], [4, 8], [64, 1]]
    } : memref<1x64xf16>
    %in_tile = ktdp.construct_access_tile %in[%c0, %c0] {
      access_tile_set = #row, access_tile_order = #order
    } : memref<1x64xf32> -> !ktdp.access_tile<1x64xindex>
    %x = ktdp.load %in_tile : !ktdp.access_tile<1x64xindex> -> tensor<1x64xf32>
    %e = tensor.empty() : tensor<1x64xf16>
    // expected-error @+1 {{V1 only supports a conversion between f16 and f32 whose f32 view has 'dataflow_scheduler.element_arrangement' = [[1, 4], [8, 8], [4, 2], [64, 1]] and whose f16 view has none, or whose f16 view has 'dataflow_scheduler.element_arrangement' = [[1, 4], [32, 2], [4, 8], [64, 1]] and whose f32 view has none}}
    %y = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
        ins(%x : tensor<1x64xf32>) outs(%e : tensor<1x64xf16>) {
    ^bb0(%v: f32, %o: f16):
      %c = arith.truncf %v : f32 to f16
      linalg.yield %c : f16
    } -> tensor<1x64xf16>
    %out_tile = ktdp.construct_access_tile %out[%c0, %c0] {
      access_tile_set = #row, access_tile_order = #order
    } : memref<1x64xf16> -> !ktdp.access_tile<1x64xindex>
    ktdp.store %y, %out_tile : tensor<1x64xf16>, !ktdp.access_tile<1x64xindex>
    return
  }
}

// -----

// An arrangement that puts two elements at one position.
#row = affine_set<(d0, d1) : (d0 == 0, d1 >= 0, -d1 + 63 >= 0)>
#order = affine_map<(d0, d1) -> (d0, d1)>
#id2 = affine_map<(d0, d1) -> (d0, d1)>
module {
  ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../../../../Dialect/KTDFArch/sample_device.mlir")
  func.func @not_one_to_one() attributes {grid = [1]} {
    %c0 = arith.constant 0 : index
    %a = arith.constant 1024 : index
    %b = arith.constant 4096 : index
    %in = ktdp.construct_memory_view %a, sizes: [1, 64], strides: [64, 1] {
      coordinate_set = #row, memory_space = #ktdp.memory_space<global>
    } : memref<1x64xf16>
    // expected-error @+1 {{expected 'dataflow_scheduler.element_arrangement' to be [stride, count] pairs that place each of the 64 elements of the innermost dim once}}
    %out = ktdp.construct_memory_view %b, sizes: [1, 64], strides: [64, 1] {
      coordinate_set = #row, memory_space = #ktdp.memory_space<global>,
      dataflow_scheduler.element_arrangement = [[1, 4], [8, 8], [8, 2]]
    } : memref<1x64xf32>
    %in_tile = ktdp.construct_access_tile %in[%c0, %c0] {
      access_tile_set = #row, access_tile_order = #order
    } : memref<1x64xf16> -> !ktdp.access_tile<1x64xindex>
    %x = ktdp.load %in_tile : !ktdp.access_tile<1x64xindex> -> tensor<1x64xf16>
    %e = tensor.empty() : tensor<1x64xf32>
    %y = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
        ins(%x : tensor<1x64xf16>) outs(%e : tensor<1x64xf32>) {
    ^bb0(%v: f16, %o: f32):
      %c = arith.extf %v : f16 to f32
      linalg.yield %c : f32
    } -> tensor<1x64xf32>
    %out_tile = ktdp.construct_access_tile %out[%c0, %c0] {
      access_tile_set = #row, access_tile_order = #order
    } : memref<1x64xf32> -> !ktdp.access_tile<1x64xindex>
    ktdp.store %y, %out_tile : tensor<1x64xf32>, !ktdp.access_tile<1x64xindex>
    return
  }
}

// -----

// An innermost dim that is not whole f16 vectors.
#row = affine_set<(d0, d1) : (d0 == 0, d1 >= 0, -d1 + 95 >= 0)>
#order = affine_map<(d0, d1) -> (d0, d1)>
#id2 = affine_map<(d0, d1) -> (d0, d1)>
module {
  ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../../../../Dialect/KTDFArch/sample_device.mlir")
  func.func @partial_vector() attributes {grid = [1]} {
    %c0 = arith.constant 0 : index
    %a = arith.constant 1024 : index
    %b = arith.constant 4096 : index
    // expected-error @+1 {{V1 only supports a conversion between f16 and f32 on views whose innermost dim is a multiple of 64 elements, found 96}}
    %in = ktdp.construct_memory_view %a, sizes: [1, 96], strides: [96, 1] {
      coordinate_set = #row, memory_space = #ktdp.memory_space<global>
    } : memref<1x96xf16>
    %out = ktdp.construct_memory_view %b, sizes: [1, 96], strides: [96, 1] {
      coordinate_set = #row, memory_space = #ktdp.memory_space<global>
    } : memref<1x96xf32>
    %in_tile = ktdp.construct_access_tile %in[%c0, %c0] {
      access_tile_set = #row, access_tile_order = #order
    } : memref<1x96xf16> -> !ktdp.access_tile<1x96xindex>
    %x = ktdp.load %in_tile : !ktdp.access_tile<1x96xindex> -> tensor<1x96xf16>
    %e = tensor.empty() : tensor<1x96xf32>
    %y = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
        ins(%x : tensor<1x96xf16>) outs(%e : tensor<1x96xf32>) {
    ^bb0(%v: f16, %o: f32):
      %c = arith.extf %v : f16 to f32
      linalg.yield %c : f32
    } -> tensor<1x96xf32>
    %out_tile = ktdp.construct_access_tile %out[%c0, %c0] {
      access_tile_set = #row, access_tile_order = #order
    } : memref<1x96xf32> -> !ktdp.access_tile<1x96xindex>
    ktdp.store %y, %out_tile : tensor<1x96xf32>, !ktdp.access_tile<1x96xindex>
    return
  }
}

// -----

// Any other op computing on a view in an arrangement.
#row = affine_set<(d0, d1) : (d0 == 0, d1 >= 0, -d1 + 63 >= 0)>
#order = affine_map<(d0, d1) -> (d0, d1)>
#id2 = affine_map<(d0, d1) -> (d0, d1)>
module {
  ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../../../../Dialect/KTDFArch/sample_device.mlir")
  func.func @computed_on_arranged_view() attributes {grid = [1]} {
    %c0 = arith.constant 0 : index
    %a = arith.constant 1024 : index
    %b = arith.constant 4096 : index
    // expected-note @+1 {{view}}
    %in = ktdp.construct_memory_view %a, sizes: [1, 64], strides: [64, 1] {
      coordinate_set = #row, memory_space = #ktdp.memory_space<global>,
      dataflow_scheduler.element_arrangement = [[1, 4], [8, 8], [4, 2], [64, 1]]
    } : memref<1x64xf32>
    %in_tile = ktdp.construct_access_tile %in[%c0, %c0] {
      access_tile_set = #row, access_tile_order = #order
    } : memref<1x64xf32> -> !ktdp.access_tile<1x64xindex>
    %x = ktdp.load %in_tile : !ktdp.access_tile<1x64xindex> -> tensor<1x64xf32>
    %e = tensor.empty() : tensor<1x64xf32>
    // expected-error @+1 {{V1 only supports a conversion between f16 and f32 accessing a view with 'dataflow_scheduler.element_arrangement'}}
    %y = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
        ins(%x, %x : tensor<1x64xf32>, tensor<1x64xf32>) outs(%e : tensor<1x64xf32>) {
    ^bb0(%v: f32, %u: f32, %o: f32):
      %s = arith.addf %v, %u : f32
      linalg.yield %s : f32
    } -> tensor<1x64xf32>
    %out = ktdp.construct_memory_view %b, sizes: [1, 64], strides: [64, 1] {
      coordinate_set = #row, memory_space = #ktdp.memory_space<global>
    } : memref<1x64xf32>
    %out_tile = ktdp.construct_access_tile %out[%c0, %c0] {
      access_tile_set = #row, access_tile_order = #order
    } : memref<1x64xf32> -> !ktdp.access_tile<1x64xindex>
    ktdp.store %y, %out_tile : tensor<1x64xf32>, !ktdp.access_tile<1x64xindex>
    return
  }
}

// -----

// A copy into a view in an arrangement.
#row = affine_set<(d0, d1) : (d0 == 0, d1 >= 0, -d1 + 63 >= 0)>
#order = affine_map<(d0, d1) -> (d0, d1)>
#id2 = affine_map<(d0, d1) -> (d0, d1)>
module {
  ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../../../../Dialect/KTDFArch/sample_device.mlir")
  func.func @copied_into_arranged_view() attributes {grid = [1]} {
    %c0 = arith.constant 0 : index
    %a = arith.constant 1024 : index
    %b = arith.constant 4096 : index
    %in = ktdp.construct_memory_view %a, sizes: [1, 64], strides: [64, 1] {
      coordinate_set = #row, memory_space = #ktdp.memory_space<global>
    } : memref<1x64xf32>
    // expected-note @+1 {{view}}
    %out = ktdp.construct_memory_view %b, sizes: [1, 64], strides: [64, 1] {
      coordinate_set = #row, memory_space = #ktdp.memory_space<global>,
      dataflow_scheduler.element_arrangement = [[1, 4], [8, 8], [4, 2], [64, 1]]
    } : memref<1x64xf32>
    %in_tile = ktdp.construct_access_tile %in[%c0, %c0] {
      access_tile_set = #row, access_tile_order = #order
    } : memref<1x64xf32> -> !ktdp.access_tile<1x64xindex>
    %x = ktdp.load %in_tile : !ktdp.access_tile<1x64xindex> -> tensor<1x64xf32>
    %out_tile = ktdp.construct_access_tile %out[%c0, %c0] {
      access_tile_set = #row, access_tile_order = #order
    } : memref<1x64xf32> -> !ktdp.access_tile<1x64xindex>
    // expected-error @+1 {{V1 only supports a conversion between f16 and f32 accessing a view with 'dataflow_scheduler.element_arrangement'}}
    ktdp.store %x, %out_tile : tensor<1x64xf32>, !ktdp.access_tile<1x64xindex>
    return
  }
}

// -----

// A conversion whose result is computed on rather than stored.
#row = affine_set<(d0, d1) : (d0 == 0, d1 >= 0, -d1 + 63 >= 0)>
#order = affine_map<(d0, d1) -> (d0, d1)>
#id2 = affine_map<(d0, d1) -> (d0, d1)>
module {
  ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../../../../Dialect/KTDFArch/sample_device.mlir")
  func.func @converted_then_computed_on() attributes {grid = [1]} {
    %c0 = arith.constant 0 : index
    %a = arith.constant 1024 : index
    %b = arith.constant 4096 : index
    %in = ktdp.construct_memory_view %a, sizes: [1, 64], strides: [64, 1] {
      coordinate_set = #row, memory_space = #ktdp.memory_space<global>
    } : memref<1x64xf16>
    %out = ktdp.construct_memory_view %b, sizes: [1, 64], strides: [64, 1] {
      coordinate_set = #row, memory_space = #ktdp.memory_space<global>
    } : memref<1x64xf32>
    %in_tile = ktdp.construct_access_tile %in[%c0, %c0] {
      access_tile_set = #row, access_tile_order = #order
    } : memref<1x64xf16> -> !ktdp.access_tile<1x64xindex>
    %x = ktdp.load %in_tile : !ktdp.access_tile<1x64xindex> -> tensor<1x64xf16>
    %e = tensor.empty() : tensor<1x64xf32>
    // expected-error @+1 {{V1 only supports a conversion between f16 and f32 whose result ktdp.store stores to a ktdp.construct_memory_view, and nothing else uses}}
    %y = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
        ins(%x : tensor<1x64xf16>) outs(%e : tensor<1x64xf32>) {
    ^bb0(%v: f16, %o: f32):
      %c = arith.extf %v : f16 to f32
      linalg.yield %c : f32
    } -> tensor<1x64xf32>
    %z = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
        ins(%y, %y : tensor<1x64xf32>, tensor<1x64xf32>) outs(%e : tensor<1x64xf32>) {
    ^bb0(%v: f32, %u: f32, %o: f32):
      %s = arith.addf %v, %u : f32
      linalg.yield %s : f32
    } -> tensor<1x64xf32>
    %out_tile = ktdp.construct_access_tile %out[%c0, %c0] {
      access_tile_set = #row, access_tile_order = #order
    } : memref<1x64xf32> -> !ktdp.access_tile<1x64xindex>
    ktdp.store %z, %out_tile : tensor<1x64xf32>, !ktdp.access_tile<1x64xindex>
    return
  }
}

// -----

// A conversion of a tensor that is not loaded from a view.
#id1 = affine_map<(d0) -> (d0)>
module {
  ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../../../../Dialect/KTDFArch/sample_device.mlir")
  func.func @not_loaded(%x: tensor<64xf16>) -> tensor<64xf32> attributes {grid = [1]} {
    %e = tensor.empty() : tensor<64xf32>
    // expected-error @+1 {{V1 only supports a conversion between f16 and f32 of a tensor ktdp.load loads from a ktdp.construct_memory_view}}
    %y = linalg.generic {indexing_maps = [#id1, #id1], iterator_types = ["parallel"]}
        ins(%x : tensor<64xf16>) outs(%e : tensor<64xf32>) {
    ^bb0(%v: f16, %o: f32):
      %c = arith.extf %v : f16 to f32
      linalg.yield %c : f32
    } -> tensor<64xf32>
    return %y : tensor<64xf32>
  }
}

// -----

// A conversion that shares its linalg.generic with other ops.
#id1 = affine_map<(d0) -> (d0)>
func.func @mixed_body(%x: tensor<64xf16>, %s: tensor<64xf32>) -> tensor<64xf32> {
  %e = tensor.empty() : tensor<64xf32>
  %y = linalg.generic {indexing_maps = [#id1, #id1, #id1], iterator_types = ["parallel"]}
      ins(%x, %s : tensor<64xf16>, tensor<64xf32>) outs(%e : tensor<64xf32>) {
  ^bb0(%v: f16, %u: f32, %o: f32):
    // expected-error @+1 {{V1 only supports a conversion between f16 and f32, as the only op of its linalg.generic}}
    %c = arith.extf %v : f16 to f32
    %m = arith.mulf %c, %u : f32
    linalg.yield %m : f32
  } -> tensor<64xf32>
  return %y : tensor<64xf32>
}

// -----

// A conversion between other element types, on tensors.
func.func @other_types(%x: tensor<64xf32>) -> tensor<64xbf16> {
  // expected-error @+1 {{V1 only supports a conversion between f16 and f32, as the only op of its linalg.generic}}
  %y = arith.truncf %x : tensor<64xf32> to tensor<64xbf16>
  return %y : tensor<64xbf16>
}
