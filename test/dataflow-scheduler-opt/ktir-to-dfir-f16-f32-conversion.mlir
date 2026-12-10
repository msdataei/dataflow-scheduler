// RUN: dataflow-scheduler-opt -ktir-to-dfir --split-input-file %s | FileCheck %s

// Conversions between f16 and f32, from KTIR to DFIR. With 8 f16 and 4 f32
// lanes per slice, f32 vector h holds f16 lanes 8g + 4h + i of slice g, so a
// view on the f32 side or the f16 side declares that arrangement, and each f32
// vector is moved on its own.

// Widening into an f32 view in the 16→32 arrangement. The global f16 vector
// comes in whole, the compute unit converts it into two f32 vectors, a cast and
// a shuffle each, and each goes back to global memory on its own, the second
// 32 elements after the first.
// CHECK-LABEL: func.func @widening()
// CHECK:         agen.composite_load_and_store src:%{{.+}}[0, %{{.+}} * 64] dst:%{{.+}}[0, 0]
// CHECK:         agen.vector_load {{.+}} : memref<1x64xf16>, vector<64xf16>
// CHECK:         dataflow.send %{{.+}}, %{{.+}} : vector<64xf16>
// CHECK:         %[[X:.+]] = dataflow.receive %{{.+}} : vector<64xf16>
// CHECK-NEXT:    %[[W0:.+]] = vectorchain.cast %[[X]] : vector<64xf16>, vector<64xf32>
// CHECK-NEXT:    %[[Y0:.+]] = vectorchain.shuffle input(%[[W0]]) {indices = [0 : i32, 1 : i32, 2 : i32, 3 : i32], repetition = 8 : i32} : vector<64xf32>, vector<32xf32>
// CHECK-NEXT:    %[[W1:.+]] = vectorchain.cast %[[X]] : vector<64xf16>, vector<64xf32>
// CHECK-NEXT:    %[[Y1:.+]] = vectorchain.shuffle input(%[[W1]]) {indices = [4 : i32, 5 : i32, 6 : i32, 7 : i32], repetition = 8 : i32} : vector<64xf32>, vector<32xf32>
// CHECK:         dataflow.send %{{.+}}, %[[Y0]] : vector<32xf32>
// CHECK:         dataflow.send %{{.+}}, %[[Y1]] : vector<32xf32>
// CHECK:         agen.vector_store {{.+}} : memref<1x32xf32>, vector<32xf32>
// CHECK:         agen.vector_store {{.+}} : memref<1x32xf32>, vector<32xf32>
// CHECK:         agen.composite_load_and_store src:%{{.+}}[0, 0] dst:%[[OUT:[a-z0-9_]+]][0, %[[I:[a-z0-9_]+]] * 64]
// CHECK:         agen.composite_load_and_store src:%{{.+}}[0, 0] dst:%[[OUT]][0, %[[I]] * 64 + 32]
// CHECK-NOT:     agen.composite_load_and_store

module {
  ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../Dialect/KTDFArch/sample_device.mlir")
  func.func @widening() attributes {grid = [1]} {
    %c0 = arith.constant 0 : index
    %rows = arith.constant 1 : index
    %a = arith.constant 1024 : index
    %b = arith.constant 65536 : index
    %id = ktdp.get_compute_tile_id : index
    %row = arith.muli %id, %rows : index
    %in = ktdp.construct_memory_view %a, sizes: [1, 64], strides: [64, 1] {
      coordinate_set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 0 >= 0, d1 >= 0, -d1 + 63 >= 0)>,
      memory_space = #ktdp.memory_space<global>
    } : memref<1x64xf16>
    %out = ktdp.construct_memory_view %b, sizes: [1, 64], strides: [64, 1] {
      coordinate_set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 0 >= 0, d1 >= 0, -d1 + 63 >= 0)>,
      memory_space = #ktdp.memory_space<global>,
      dataflow_scheduler.element_arrangement = [[1, 4], [8, 8], [4, 2], [64, 1]]
    } : memref<1x64xf32>
    %in_tile = ktdp.construct_access_tile %in[%row, %c0] {
      access_tile_set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 0 >= 0, d1 >= 0, -d1 + 63 >= 0)>,
      access_tile_order = affine_map<(d0, d1) -> (d0, d1)>
    } : memref<1x64xf16> -> !ktdp.access_tile<1x64xindex>
    %x = ktdp.load %in_tile : !ktdp.access_tile<1x64xindex> -> tensor<1x64xf16>
    %e = tensor.empty() : tensor<1x64xf32>
    %y = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]}
        ins(%x : tensor<1x64xf16>) outs(%e : tensor<1x64xf32>) {
    ^bb0(%v: f16, %o: f32):
      %c = arith.extf %v : f16 to f32
      linalg.yield %c : f32
    } -> tensor<1x64xf32>
    %out_tile = ktdp.construct_access_tile %out[%row, %c0] {
      access_tile_set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 0 >= 0, d1 >= 0, -d1 + 63 >= 0)>,
      access_tile_order = affine_map<(d0, d1) -> (d0, d1)>
    } : memref<1x64xf32> -> !ktdp.access_tile<1x64xindex>
    ktdp.store %y, %out_tile : tensor<1x64xf32>, !ktdp.access_tile<1x64xindex>
    return
  }
}

// -----

// Widening from an f16 view in the 32→16 arrangement into a sequential f32
// view: the arrangements cancel, and the program is the same as above.
// CHECK-LABEL: func.func @widening_from_arranged_f16()
// CHECK:         agen.composite_load_and_store src:%{{.+}}[0, %{{.+}} * 64] dst:%{{.+}}[0, 0]
// CHECK:         agen.vector_load {{.+}} : memref<1x64xf16>, vector<64xf16>
// CHECK:         dataflow.send %{{.+}}, %{{.+}} : vector<64xf16>
// CHECK:         %[[X:.+]] = dataflow.receive %{{.+}} : vector<64xf16>
// CHECK-NEXT:    %[[W0:.+]] = vectorchain.cast %[[X]] : vector<64xf16>, vector<64xf32>
// CHECK-NEXT:    %[[Y0:.+]] = vectorchain.shuffle input(%[[W0]]) {indices = [0 : i32, 1 : i32, 2 : i32, 3 : i32], repetition = 8 : i32} : vector<64xf32>, vector<32xf32>
// CHECK-NEXT:    %[[W1:.+]] = vectorchain.cast %[[X]] : vector<64xf16>, vector<64xf32>
// CHECK-NEXT:    %[[Y1:.+]] = vectorchain.shuffle input(%[[W1]]) {indices = [4 : i32, 5 : i32, 6 : i32, 7 : i32], repetition = 8 : i32} : vector<64xf32>, vector<32xf32>
// CHECK:         dataflow.send %{{.+}}, %[[Y0]] : vector<32xf32>
// CHECK:         dataflow.send %{{.+}}, %[[Y1]] : vector<32xf32>
// CHECK:         agen.vector_store {{.+}} : memref<1x32xf32>, vector<32xf32>
// CHECK:         agen.vector_store {{.+}} : memref<1x32xf32>, vector<32xf32>
// CHECK:         agen.composite_load_and_store src:%{{.+}}[0, 0] dst:%[[OUT:[a-z0-9_]+]][0, %[[I:[a-z0-9_]+]] * 64]
// CHECK:         agen.composite_load_and_store src:%{{.+}}[0, 0] dst:%[[OUT]][0, %[[I]] * 64 + 32]
// CHECK-NOT:     agen.composite_load_and_store

module {
  ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../Dialect/KTDFArch/sample_device.mlir")
  func.func @widening_from_arranged_f16() attributes {grid = [1]} {
    %c0 = arith.constant 0 : index
    %rows = arith.constant 1 : index
    %a = arith.constant 1024 : index
    %b = arith.constant 65536 : index
    %id = ktdp.get_compute_tile_id : index
    %row = arith.muli %id, %rows : index
    %in = ktdp.construct_memory_view %a, sizes: [1, 64], strides: [64, 1] {
      coordinate_set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 0 >= 0, d1 >= 0, -d1 + 63 >= 0)>,
      memory_space = #ktdp.memory_space<global>,
      dataflow_scheduler.element_arrangement = [[1, 4], [32, 2], [4, 8], [64, 1]]
    } : memref<1x64xf16>
    %out = ktdp.construct_memory_view %b, sizes: [1, 64], strides: [64, 1] {
      coordinate_set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 0 >= 0, d1 >= 0, -d1 + 63 >= 0)>,
      memory_space = #ktdp.memory_space<global>
    } : memref<1x64xf32>
    %in_tile = ktdp.construct_access_tile %in[%row, %c0] {
      access_tile_set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 0 >= 0, d1 >= 0, -d1 + 63 >= 0)>,
      access_tile_order = affine_map<(d0, d1) -> (d0, d1)>
    } : memref<1x64xf16> -> !ktdp.access_tile<1x64xindex>
    %x = ktdp.load %in_tile : !ktdp.access_tile<1x64xindex> -> tensor<1x64xf16>
    %e = tensor.empty() : tensor<1x64xf32>
    %y = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]}
        ins(%x : tensor<1x64xf16>) outs(%e : tensor<1x64xf32>) {
    ^bb0(%v: f16, %o: f32):
      %c = arith.extf %v : f16 to f32
      linalg.yield %c : f32
    } -> tensor<1x64xf32>
    %out_tile = ktdp.construct_access_tile %out[%row, %c0] {
      access_tile_set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 0 >= 0, d1 >= 0, -d1 + 63 >= 0)>,
      access_tile_order = affine_map<(d0, d1) -> (d0, d1)>
    } : memref<1x64xf32> -> !ktdp.access_tile<1x64xindex>
    ktdp.store %y, %out_tile : tensor<1x64xf32>, !ktdp.access_tile<1x64xindex>
    return
  }
}

// -----

// Narrowing from an f32 view in the 16→32 arrangement: two f32 vectors come in,
// the compute unit converts each and packs them into one f16 vector, slice by
// slice, and it goes back to global memory whole.
// CHECK-LABEL: func.func @narrowing()
// CHECK:         agen.composite_load_and_store src:%[[IN:[a-z0-9_]+]][0, %[[I:[a-z0-9_]+]] * 64] dst:%{{.+}}[0, 0]
// CHECK:         agen.composite_load_and_store src:%[[IN]][0, %[[I]] * 64 + 32] dst:%{{.+}}[0, 0]
// CHECK:         agen.vector_load {{.+}} : memref<1x32xf32>, vector<32xf32>
// CHECK:         agen.vector_load {{.+}} : memref<1x32xf32>, vector<32xf32>
// CHECK:         %[[P0:.+]] = dataflow.receive %{{.+}} : vector<32xf32>
// CHECK:         %[[P1:.+]] = dataflow.receive %{{.+}} : vector<32xf32>
// CHECK-NEXT:    %[[N0:.+]] = vectorchain.cast %[[P0]] : vector<32xf32>, vector<32xf16>
// CHECK-NEXT:    %[[N1:.+]] = vectorchain.cast %[[P1]] : vector<32xf32>, vector<32xf16>
// CHECK-NEXT:    %[[N:.+]] = vectorchain.pack %[[N0]], %[[N1]] {indices = [0 : i32, 1 : i32, 2 : i32, 3 : i32, 4 : i32, 5 : i32, 6 : i32, 7 : i32], repetition = 8 : index} : vector<32xf16>, vector<32xf16>, vector<64xf16>
// CHECK:         dataflow.send %{{.+}}, %[[N]] : vector<64xf16>
// CHECK:         agen.vector_store {{.+}} : memref<1x64xf16>, vector<64xf16>
// CHECK:         agen.composite_load_and_store src:%{{.+}}[0, 0] dst:%{{.+}}[0, %{{.+}} * 64]
// CHECK-NOT:     agen.composite_load_and_store

module {
  ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../Dialect/KTDFArch/sample_device.mlir")
  func.func @narrowing() attributes {grid = [1]} {
    %c0 = arith.constant 0 : index
    %rows = arith.constant 1 : index
    %a = arith.constant 1024 : index
    %b = arith.constant 65536 : index
    %id = ktdp.get_compute_tile_id : index
    %row = arith.muli %id, %rows : index
    %in = ktdp.construct_memory_view %a, sizes: [1, 64], strides: [64, 1] {
      coordinate_set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 0 >= 0, d1 >= 0, -d1 + 63 >= 0)>,
      memory_space = #ktdp.memory_space<global>,
      dataflow_scheduler.element_arrangement = [[1, 4], [8, 8], [4, 2], [64, 1]]
    } : memref<1x64xf32>
    %out = ktdp.construct_memory_view %b, sizes: [1, 64], strides: [64, 1] {
      coordinate_set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 0 >= 0, d1 >= 0, -d1 + 63 >= 0)>,
      memory_space = #ktdp.memory_space<global>
    } : memref<1x64xf16>
    %in_tile = ktdp.construct_access_tile %in[%row, %c0] {
      access_tile_set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 0 >= 0, d1 >= 0, -d1 + 63 >= 0)>,
      access_tile_order = affine_map<(d0, d1) -> (d0, d1)>
    } : memref<1x64xf32> -> !ktdp.access_tile<1x64xindex>
    %x = ktdp.load %in_tile : !ktdp.access_tile<1x64xindex> -> tensor<1x64xf32>
    %e = tensor.empty() : tensor<1x64xf16>
    %y = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]}
        ins(%x : tensor<1x64xf32>) outs(%e : tensor<1x64xf16>) {
    ^bb0(%v: f32, %o: f16):
      %c = arith.truncf %v : f32 to f16
      linalg.yield %c : f16
    } -> tensor<1x64xf16>
    %out_tile = ktdp.construct_access_tile %out[%row, %c0] {
      access_tile_set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 0 >= 0, d1 >= 0, -d1 + 63 >= 0)>,
      access_tile_order = affine_map<(d0, d1) -> (d0, d1)>
    } : memref<1x64xf16> -> !ktdp.access_tile<1x64xindex>
    ktdp.store %y, %out_tile : tensor<1x64xf16>, !ktdp.access_tile<1x64xindex>
    return
  }
}

// -----

// Narrowing from a sequential f32 view into an f16 view in the 32→16
// arrangement: the program is the same as above.
// CHECK-LABEL: func.func @narrowing_into_arranged_f16()
// CHECK:         agen.composite_load_and_store src:%[[IN:[a-z0-9_]+]][0, %[[I:[a-z0-9_]+]] * 64] dst:%{{.+}}[0, 0]
// CHECK:         agen.composite_load_and_store src:%[[IN]][0, %[[I]] * 64 + 32] dst:%{{.+}}[0, 0]
// CHECK:         agen.vector_load {{.+}} : memref<1x32xf32>, vector<32xf32>
// CHECK:         agen.vector_load {{.+}} : memref<1x32xf32>, vector<32xf32>
// CHECK:         %[[P0:.+]] = dataflow.receive %{{.+}} : vector<32xf32>
// CHECK:         %[[P1:.+]] = dataflow.receive %{{.+}} : vector<32xf32>
// CHECK-NEXT:    %[[N0:.+]] = vectorchain.cast %[[P0]] : vector<32xf32>, vector<32xf16>
// CHECK-NEXT:    %[[N1:.+]] = vectorchain.cast %[[P1]] : vector<32xf32>, vector<32xf16>
// CHECK-NEXT:    %[[N:.+]] = vectorchain.pack %[[N0]], %[[N1]] {indices = [0 : i32, 1 : i32, 2 : i32, 3 : i32, 4 : i32, 5 : i32, 6 : i32, 7 : i32], repetition = 8 : index} : vector<32xf16>, vector<32xf16>, vector<64xf16>
// CHECK:         dataflow.send %{{.+}}, %[[N]] : vector<64xf16>
// CHECK:         agen.vector_store {{.+}} : memref<1x64xf16>, vector<64xf16>
// CHECK:         agen.composite_load_and_store src:%{{.+}}[0, 0] dst:%{{.+}}[0, %{{.+}} * 64]
// CHECK-NOT:     agen.composite_load_and_store

module {
  ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../Dialect/KTDFArch/sample_device.mlir")
  func.func @narrowing_into_arranged_f16() attributes {grid = [1]} {
    %c0 = arith.constant 0 : index
    %rows = arith.constant 1 : index
    %a = arith.constant 1024 : index
    %b = arith.constant 65536 : index
    %id = ktdp.get_compute_tile_id : index
    %row = arith.muli %id, %rows : index
    %in = ktdp.construct_memory_view %a, sizes: [1, 64], strides: [64, 1] {
      coordinate_set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 0 >= 0, d1 >= 0, -d1 + 63 >= 0)>,
      memory_space = #ktdp.memory_space<global>
    } : memref<1x64xf32>
    %out = ktdp.construct_memory_view %b, sizes: [1, 64], strides: [64, 1] {
      coordinate_set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 0 >= 0, d1 >= 0, -d1 + 63 >= 0)>,
      memory_space = #ktdp.memory_space<global>,
      dataflow_scheduler.element_arrangement = [[1, 4], [32, 2], [4, 8], [64, 1]]
    } : memref<1x64xf16>
    %in_tile = ktdp.construct_access_tile %in[%row, %c0] {
      access_tile_set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 0 >= 0, d1 >= 0, -d1 + 63 >= 0)>,
      access_tile_order = affine_map<(d0, d1) -> (d0, d1)>
    } : memref<1x64xf32> -> !ktdp.access_tile<1x64xindex>
    %x = ktdp.load %in_tile : !ktdp.access_tile<1x64xindex> -> tensor<1x64xf32>
    %e = tensor.empty() : tensor<1x64xf16>
    %y = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]}
        ins(%x : tensor<1x64xf32>) outs(%e : tensor<1x64xf16>) {
    ^bb0(%v: f32, %o: f16):
      %c = arith.truncf %v : f32 to f16
      linalg.yield %c : f16
    } -> tensor<1x64xf16>
    %out_tile = ktdp.construct_access_tile %out[%row, %c0] {
      access_tile_set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 0 >= 0, d1 >= 0, -d1 + 63 >= 0)>,
      access_tile_order = affine_map<(d0, d1) -> (d0, d1)>
    } : memref<1x64xf16> -> !ktdp.access_tile<1x64xindex>
    ktdp.store %y, %out_tile : tensor<1x64xf16>, !ktdp.access_tile<1x64xindex>
    return
  }
}

// -----

// Widening 96x128 over two instances: each f16 vector of a row becomes two f32
// vectors, 32 elements apart.
// CHECK-LABEL: func.func @widening_96x128()
// CHECK:         vectorchain.shuffle {{.+}} {indices = [0 : i32, 1 : i32, 2 : i32, 3 : i32], repetition = 8 : i32}
// CHECK:         vectorchain.shuffle {{.+}} {indices = [4 : i32, 5 : i32, 6 : i32, 7 : i32], repetition = 8 : i32}
// CHECK:         agen.composite_load_and_store src:%{{.+}} dst:%[[OUT:[a-z0-9_]+]][%[[R:[^,]+]], %[[I:[a-z0-9_]+]] * 64]
// CHECK:         agen.composite_load_and_store src:%{{.+}} dst:%[[OUT]][%[[R]], %[[I]] * 64 + 32]
// CHECK-NOT:     agen.composite_load_and_store

module {
  ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../Dialect/KTDFArch/sample_device.mlir")
  func.func @widening_96x128() attributes {grid = [2]} {
    %c0 = arith.constant 0 : index
    %rows = arith.constant 48 : index
    %a = arith.constant 1024 : index
    %b = arith.constant 65536 : index
    %id = ktdp.get_compute_tile_id : index
    %row = arith.muli %id, %rows : index
    %in = ktdp.construct_memory_view %a, sizes: [96, 128], strides: [128, 1] {
      coordinate_set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 95 >= 0, d1 >= 0, -d1 + 127 >= 0)>,
      memory_space = #ktdp.memory_space<global>
    } : memref<96x128xf16>
    %out = ktdp.construct_memory_view %b, sizes: [96, 128], strides: [128, 1] {
      coordinate_set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 95 >= 0, d1 >= 0, -d1 + 127 >= 0)>,
      memory_space = #ktdp.memory_space<global>,
      dataflow_scheduler.element_arrangement = [[1, 4], [8, 8], [4, 2], [64, 2]]
    } : memref<96x128xf32>
    %in_tile = ktdp.construct_access_tile %in[%row, %c0] {
      access_tile_set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 47 >= 0, d1 >= 0, -d1 + 127 >= 0)>,
      access_tile_order = affine_map<(d0, d1) -> (d0, d1)>
    } : memref<96x128xf16> -> !ktdp.access_tile<48x128xindex>
    %x = ktdp.load %in_tile : !ktdp.access_tile<48x128xindex> -> tensor<48x128xf16>
    %e = tensor.empty() : tensor<48x128xf32>
    %y = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]}
        ins(%x : tensor<48x128xf16>) outs(%e : tensor<48x128xf32>) {
    ^bb0(%v: f16, %o: f32):
      %c = arith.extf %v : f16 to f32
      linalg.yield %c : f32
    } -> tensor<48x128xf32>
    %out_tile = ktdp.construct_access_tile %out[%row, %c0] {
      access_tile_set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 47 >= 0, d1 >= 0, -d1 + 127 >= 0)>,
      access_tile_order = affine_map<(d0, d1) -> (d0, d1)>
    } : memref<96x128xf32> -> !ktdp.access_tile<48x128xindex>
    ktdp.store %y, %out_tile : tensor<48x128xf32>, !ktdp.access_tile<48x128xindex>
    return
  }
}

// -----

// Narrowing 96x128 over two instances: each f16 vector of a row is converted
// from two f32 vectors, 32 elements apart.
// CHECK-LABEL: func.func @narrowing_96x128()
// CHECK:         agen.composite_load_and_store src:%[[IN:[a-z0-9_]+]][%[[R:[^,]+]], %[[I:[a-z0-9_]+]] * 64] dst:
// CHECK:         agen.composite_load_and_store src:%[[IN]][%[[R]], %[[I]] * 64 + 32] dst:
// CHECK:         vectorchain.pack

module {
  ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../Dialect/KTDFArch/sample_device.mlir")
  func.func @narrowing_96x128() attributes {grid = [2]} {
    %c0 = arith.constant 0 : index
    %rows = arith.constant 48 : index
    %a = arith.constant 1024 : index
    %b = arith.constant 65536 : index
    %id = ktdp.get_compute_tile_id : index
    %row = arith.muli %id, %rows : index
    %in = ktdp.construct_memory_view %a, sizes: [96, 128], strides: [128, 1] {
      coordinate_set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 95 >= 0, d1 >= 0, -d1 + 127 >= 0)>,
      memory_space = #ktdp.memory_space<global>,
      dataflow_scheduler.element_arrangement = [[1, 4], [8, 8], [4, 2], [64, 2]]
    } : memref<96x128xf32>
    %out = ktdp.construct_memory_view %b, sizes: [96, 128], strides: [128, 1] {
      coordinate_set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 95 >= 0, d1 >= 0, -d1 + 127 >= 0)>,
      memory_space = #ktdp.memory_space<global>
    } : memref<96x128xf16>
    %in_tile = ktdp.construct_access_tile %in[%row, %c0] {
      access_tile_set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 47 >= 0, d1 >= 0, -d1 + 127 >= 0)>,
      access_tile_order = affine_map<(d0, d1) -> (d0, d1)>
    } : memref<96x128xf32> -> !ktdp.access_tile<48x128xindex>
    %x = ktdp.load %in_tile : !ktdp.access_tile<48x128xindex> -> tensor<48x128xf32>
    %e = tensor.empty() : tensor<48x128xf16>
    %y = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]}
        ins(%x : tensor<48x128xf32>) outs(%e : tensor<48x128xf16>) {
    ^bb0(%v: f32, %o: f16):
      %c = arith.truncf %v : f32 to f16
      linalg.yield %c : f16
    } -> tensor<48x128xf16>
    %out_tile = ktdp.construct_access_tile %out[%row, %c0] {
      access_tile_set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 47 >= 0, d1 >= 0, -d1 + 127 >= 0)>,
      access_tile_order = affine_map<(d0, d1) -> (d0, d1)>
    } : memref<96x128xf16> -> !ktdp.access_tile<48x128xindex>
    ktdp.store %y, %out_tile : tensor<48x128xf16>, !ktdp.access_tile<48x128xindex>
    return
  }
}
