// RUN: dataflow-scheduler-opt -allow-unregistered-dialect %s -double-buffering | FileCheck %s

// A memory is double-buffered when the units that write it and the units that
// read it are different, wherever it sits in the memory hierarchy. STAGE sits
// below L1; STAGESU fills it and STAGELU drains it, so its buffer is
// double-buffered. REG belongs to SFU, which both writes and reads it, so its
// buffer is left alone.

// CHECK-LABEL: func.func @staged(
// CHECK:         %[[B0:.+]] = memref.alloc() : memref<64xf16, "STAGE">
// CHECK-NEXT:    %[[B1:.+]] = memref.alloc() : memref<64xf16, "STAGE">
// CHECK:         scf.for
// CHECK-NEXT:      %[[PHASE:.+]] = ktdf.buffer_phase
// CHECK-NEXT:      %[[SEL:.+]] = ktdf.select_memref %[[PHASE]][%[[B0]], %[[B1]]] : memref<64xf16, "STAGE">
// CHECK-NEXT:      ktdf.pipeline modulo(size : 2) {

// CHECK-LABEL: func.func @own_register(
// CHECK-NOT:     ktdf.buffer_phase
// CHECK:         memref.alloc() : memref<64xf16, "REG">
// CHECK-NOT:     ktdf.buffer_phase
// CHECK:         return

#DDR = {
  kind = "DDR",
  size = 1073741824
}
#L1 = {
  kind = "L1",
  size = 1048576
}
#STAGE = {
  kind = "STAGE",
  size = 4096
}
#REG = {
  kind = "REG",
  size = 2048
}
#MNILU = {
  kind = "MNILU",
  load_store
}
#MNISU = {
  kind = "MNISU",
  load_store
}
#STAGESU = {
  kind = "STAGESU",
  load_store
}
#STAGELU = {
  kind = "STAGELU",
  load_store
}
#SFU = {
  kind = "SFU",
  ktdf_arch.features = {
    ktdf_arch.feature.compute,
    ktdf_arch.feature.simd = { lanes = #ktdf_arch.map<f16 = 64> }
  }
}
#LINK = {
  ktdf_arch.transfer_granularity = array<i64: 64>
}

ktdf_arch.device @staged_device {
  %ddr = memory #DDR
  group { kind = "core" } share(%ddr) {
    %l1 = memory #L1
    %mnilu = exec_unit #MNILU
    %mnisu = exec_unit #MNISU
    datapath #LINK %ddr to %mnilu : memory, exec_unit
    datapath #LINK %mnilu to %l1 : exec_unit, memory
    datapath #LINK %l1 to %mnisu : memory, exec_unit
    datapath #LINK %mnisu to %ddr : exec_unit, memory
    group share(%l1) {
      %stage = memory #STAGE
      %reg = memory #REG
      %stagesu = exec_unit #STAGESU
      %stagelu = exec_unit #STAGELU
      %sfu = exec_unit #SFU
      datapath #LINK %l1 to %stagesu : memory, exec_unit
      datapath #LINK %stagesu to %stage : exec_unit, memory
      datapath #LINK %stage to %stagelu : memory, exec_unit
      datapath #LINK %stagelu to %sfu : exec_unit, exec_unit
      datapath #LINK %sfu to %reg : exec_unit, memory
      datapath #LINK %reg to %sfu : memory, exec_unit
    }
  }
}

func.func @staged(%src: memref<64xf16, "L1">) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  scf.for %i = %c0 to %c8 step %c1 {
    ktdf.pipeline {
      %buf, %t1, %t2 = ktdf.private -> (memref<64xf16, "STAGE">, !ktdf.token, !ktdf.token) {
        %a = memref.alloc() : memref<64xf16, "STAGE">
        %tk1 = ktdf.create_token : !ktdf.token
        %tk2 = ktdf.create_token : !ktdf.token
        ktdf.private_yield %a, %tk1, %tk2 : memref<64xf16, "STAGE">, !ktdf.token, !ktdf.token
      }
      ktdf.stage depends_in(none) depends_out(%t1) {
        ktdf.data_transfer from %src[%c0] size [64] to %buf[%c0] size [64]
          : memref<64xf16, "L1">, memref<64xf16, "STAGE">
      }
      ktdf.stage depends_in(%t1) depends_out(%t2) {
        "test.read"(%buf) : (memref<64xf16, "STAGE">) -> ()
        ktdf.data_transfer from %buf[%c0] size [64] to %src[%c0] size [64]
          : memref<64xf16, "STAGE">, memref<64xf16, "L1">
      }
    }
  }
  return
}

func.func @own_register(%src: memref<64xf16, "L1">) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  scf.for %i = %c0 to %c8 step %c1 {
    ktdf.pipeline {
      %buf, %t1, %t2 = ktdf.private -> (memref<64xf16, "REG">, !ktdf.token, !ktdf.token) {
        %a = memref.alloc() : memref<64xf16, "REG">
        %tk1 = ktdf.create_token : !ktdf.token
        %tk2 = ktdf.create_token : !ktdf.token
        ktdf.private_yield %a, %tk1, %tk2 : memref<64xf16, "REG">, !ktdf.token, !ktdf.token
      }
      ktdf.stage depends_in(none) depends_out(%t1) {
        ktdf.data_transfer from %src[%c0] size [64] to %buf[%c0] size [64]
          : memref<64xf16, "L1">, memref<64xf16, "REG">
      }
      ktdf.stage depends_in(%t1) depends_out(%t2) {
        ktdf.data_transfer from %buf[%c0] size [64] to %src[%c0] size [64]
          : memref<64xf16, "REG">, memref<64xf16, "L1">
      }
    }
  }
  return
}
