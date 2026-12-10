// RUN: dataflow-scheduler-opt --ktir-split-float-conversions --split-input-file --verify-diagnostics %s

// A tile that starts in the middle of an f16 vector.
#id2 = affine_map<(d0, d1) -> (d0, d1)>
module {
  ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../../../../Dialect/KTDFArch/sample_device.mlir")
  func.func @misaligned_offset(%in: memref<1x128xf16>, %out: memref<1x128xf32>) attributes {grid = [1]} {
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    // expected-error @+1 {{expected the access of a conversion between f16 and f32 to start at a multiple of 64 elements in the innermost dim of its view, in a view whose outer strides are multiples of it}}
    %x = ktdp_lowering.load %in[%c0, %c32] [1, 64] [1, 1] : memref<1x128xf16> -> tensor<1x64xf16>
    %e = tensor.empty() : tensor<1x64xf32>
    %y = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
        ins(%x : tensor<1x64xf16>) outs(%e : tensor<1x64xf32>) attrs = {ktdf_arch.maps_to = "SFU"} {
    ^bb0(%a: f16, %o: f32):
      %w = arith.extf %a : f16 to f32
      linalg.yield %w : f32
    } -> tensor<1x64xf32>
    ktdp_lowering.store %y into %out[%c0, %c0] [1, 64] [1, 1] : tensor<1x64xf32> into memref<1x128xf32>
    return
  }
}

// -----

// A loop that steps by less than an f16 vector.
#id2 = affine_map<(d0, d1) -> (d0, d1)>
module {
  ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../../../../Dialect/KTDFArch/sample_device.mlir")
  func.func @misaligned_loop(%in: memref<1x128xf16>, %out: memref<1x128xf32>) attributes {grid = [1]} {
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %c96 = arith.constant 96 : index
    scf.for %c = %c0 to %c96 step %c32 {
      // expected-error @+1 {{expected the access of a conversion between f16 and f32 to start at a multiple of 64 elements in the innermost dim of its view, in a view whose outer strides are multiples of it}}
      %x = ktdp_lowering.load %in[%c0, %c] [1, 64] [1, 1] : memref<1x128xf16> -> tensor<1x64xf16>
      %e = tensor.empty() : tensor<1x64xf32>
      %y = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
          ins(%x : tensor<1x64xf16>) outs(%e : tensor<1x64xf32>) attrs = {ktdf_arch.maps_to = "SFU"} {
      ^bb0(%a: f16, %o: f32):
        %w = arith.extf %a : f16 to f32
        linalg.yield %w : f32
      } -> tensor<1x64xf32>
      ktdp_lowering.store %y into %out[%c0, %c] [1, 64] [1, 1] : tensor<1x64xf32> into memref<1x128xf32>
    }
    return
  }
}

// -----

// A view whose rows are not whole f16 vectors apart.
#id2 = affine_map<(d0, d1) -> (d0, d1)>
module {
  ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../../../../Dialect/KTDFArch/sample_device.mlir")
  func.func @padded_rows(%in: memref<2x64xf16, strided<[96, 1]>>, %out: memref<2x64xf32>) attributes {grid = [1]} {
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    // expected-error @+1 {{expected the access of a conversion between f16 and f32 to start at a multiple of 64 elements in the innermost dim of its view, in a view whose outer strides are multiples of it}}
    %x = ktdp_lowering.load %in[%c0, %c0] [1, 64] [1, 1] : memref<2x64xf16, strided<[96, 1]>> -> tensor<1x64xf16>
    %e = tensor.empty() : tensor<1x64xf32>
    %y = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
        ins(%x : tensor<1x64xf16>) outs(%e : tensor<1x64xf32>) attrs = {ktdf_arch.maps_to = "SFU"} {
    ^bb0(%a: f16, %o: f32):
      %w = arith.extf %a : f16 to f32
      linalg.yield %w : f32
    } -> tensor<1x64xf32>
    ktdp_lowering.store %y into %out[%c0, %c0] [1, 64] [1, 1] : tensor<1x64xf32> into memref<2x64xf32>
    return
  }
}

// -----

// A tile of more than one f16 vector.
#id2 = affine_map<(d0, d1) -> (d0, d1)>
module {
  ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../../../../Dialect/KTDFArch/sample_device.mlir")
  func.func @two_vectors(%in: memref<1x128xf16>, %out: memref<1x128xf32>) attributes {grid = [1]} {
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    // expected-error @+1 {{expected the access of a conversion between f16 and f32 to be one f16 vector of 64 lanes in the innermost dim}}
    %x = ktdp_lowering.load %in[%c0, %c0] [1, 128] [1, 1] : memref<1x128xf16> -> tensor<1x128xf16>
    %e = tensor.empty() : tensor<1x128xf32>
    %y = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
        ins(%x : tensor<1x128xf16>) outs(%e : tensor<1x128xf32>) attrs = {ktdf_arch.maps_to = "SFU"} {
    ^bb0(%a: f16, %o: f32):
      %w = arith.extf %a : f16 to f32
      linalg.yield %w : f32
    } -> tensor<1x128xf32>
    ktdp_lowering.store %y into %out[%c0, %c0] [1, 128] [1, 1] : tensor<1x128xf32> into memref<1x128xf32>
    return
  }
}

// -----

// A conversion that is not mapped to a compute unit.
#id2 = affine_map<(d0, d1) -> (d0, d1)>
module {
  ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../../../../Dialect/KTDFArch/sample_device.mlir")
  func.func @unmapped(%in: memref<1x64xf16>, %out: memref<1x64xf32>) attributes {grid = [1]} {
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %x = ktdp_lowering.load %in[%c0, %c0] [1, 64] [1, 1] : memref<1x64xf16> -> tensor<1x64xf16>
    %e = tensor.empty() : tensor<1x64xf32>
    // expected-error @+1 {{expected a conversion between f16 and f32 mapped to one compute unit whose SIMD feature declares lanes and lanes_per_slice for both, with the same slices per vector and more than one f32 vector per f16 one}}
    %y = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
        ins(%x : tensor<1x64xf16>) outs(%e : tensor<1x64xf32>) attrs = {} {
    ^bb0(%a: f16, %o: f32):
      %w = arith.extf %a : f16 to f32
      linalg.yield %w : f32
    } -> tensor<1x64xf32>
    ktdp_lowering.store %y into %out[%c0, %c0] [1, 64] [1, 1] : tensor<1x64xf32> into memref<1x64xf32>
    return
  }
}
