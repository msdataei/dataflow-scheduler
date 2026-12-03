// RUN: dataflow-scheduler-opt -split-input-file -verify-diagnostics -strip-mine-phased-parallel %s | FileCheck %s

// A ktdf.parallel of 8 iterations over 2 instances whose index feeds a buffer
// phase becomes a ktdf.parallel over the 2 instances around an scf.for over
// the 4 iterations each runs. The phase takes the scf.for's index, and the
// transfer reads row %j + %p * 4.

// CHECK-LABEL: func.func @phased(
// CHECK-SAME:      %[[SRC:[a-zA-Z0-9_]+]]: memref<8x64xf16, "L1">
// CHECK-DAG:     %[[TWO:.+]] = arith.constant 2 : index
// CHECK-DAG:     %[[FOUR:.+]] = arith.constant 4 : index
// CHECK:         ktdf.parallel (%[[P:.+]], %{{.+}}) = (%{{.+}}) to (%[[TWO]]) step (%{{.+}}) distribute(num_instances = 2) {
// CHECK-NEXT:      scf.for %[[J:.+]] = %{{.+}} to %[[FOUR]] step %{{.+}} {
// CHECK-NEXT:        %[[PHASE:.+]] = ktdf.buffer_phase(%[[J]]) {num_phases = 2 : i64} : index
// CHECK-NEXT:        %[[BUF:.+]] = ktdf.select_memref %[[PHASE]]
// CHECK-NEXT:        ktdf.data_transfer from %[[SRC]][%[[J]] + %[[P]] * 4, 0] size [1, 64] to %[[BUF]][0] size [64]
// CHECK-NEXT:      }
// CHECK-NEXT:      ktdf.parallel_yield

func.func @phased(%src: memref<8x64xf16, "L1">, %a: memref<64xf16, "L1">, %b: memref<64xf16, "L1">) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  ktdf.parallel (%i, %inst) = (%c0) to (%c8) step (%c1) distribute(num_instances = 2) {
    %phase = ktdf.buffer_phase(%i) {num_phases = 2 : i64} : index
    %buf = ktdf.select_memref %phase[%a, %b] : memref<64xf16, "L1">
    ktdf.data_transfer from %src[%i, 0] size [1, 64] to %buf[0] size [64] : memref<8x64xf16, "L1">, memref<64xf16, "L1">
    ktdf.parallel_yield
  }
  return
}

// -----

// As many iterations as instances: each instance runs one.

// CHECK-LABEL: func.func @one_each(
// CHECK:         ktdf.parallel (%[[P:.+]], %{{.+}}) = (%{{.+}}) to (%{{.+}}) step (%{{.+}}) distribute(num_instances = 2) {
// CHECK-NEXT:      scf.for %[[J:.+]] = %{{.+}} to %c1_{{[0-9]+}} step %{{.+}} {
// CHECK-NEXT:        ktdf.buffer_phase(%[[J]])
// CHECK:             ktdf.data_transfer from %{{.+}}[%[[J]] + %[[P]], 0]

func.func @one_each(%src: memref<2x64xf16, "L1">, %a: memref<64xf16, "L1">, %b: memref<64xf16, "L1">) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  ktdf.parallel (%i, %inst) = (%c0) to (%c2) step (%c1) distribute(num_instances = 2) {
    %phase = ktdf.buffer_phase(%i) {num_phases = 2 : i64} : index
    %buf = ktdf.select_memref %phase[%a, %b] : memref<64xf16, "L1">
    ktdf.data_transfer from %src[%i, 0] size [1, 64] to %buf[0] size [64] : memref<2x64xf16, "L1">, memref<64xf16, "L1">
    ktdf.parallel_yield
  }
  return
}

// -----

func.func @other_use(%a: memref<64xf16, "L1">, %b: memref<64xf16, "L1">) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  ktdf.parallel (%i, %inst) = (%c0) to (%c8) step (%c1) distribute(num_instances = 2) {
    %phase = ktdf.buffer_phase(%i) {num_phases = 2 : i64} : index
    %buf = ktdf.select_memref %phase[%a, %b] : memref<64xf16, "L1">
    // expected-error @+1 {{the index of a phased ktdf.parallel feeds an op other than a buffer phase or a transfer}}
    %twice = arith.addi %i, %i : index
    ktdf.parallel_yield
  }
  return
}
