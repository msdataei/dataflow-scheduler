// RUN: dataflow-scheduler-opt --split-reduction-outer-vs-simd-dims %s | FileCheck %s

// A sum of exps, the softmax denominator: the input reaches the accumulation
// through a math.exp. The first generic applies the exp and sums over the outer
// dim. The second only sums the partial sums: an exp rebuilt there would take
// the exp of each partial sum a second time.

// CHECK-LABEL: func.func @sum_exp
// CHECK:       %[[G1:.*]] = linalg.generic
// CHECK-SAME:      outs(%{{.*}} : tensor<2x64xf16>)
// CHECK-NEXT:  ^bb0(%[[A:.*]]: f16, %[[ACC:.*]]: f16):
// CHECK-NEXT:    %[[EXP:.*]] = math.exp %[[A]] : f16
// CHECK-NEXT:    %[[S:.*]] = arith.addf %[[EXP]], %[[ACC]] : f16
// CHECK-NEXT:    linalg.yield %[[S]] : f16

// CHECK:       linalg.generic
// CHECK-SAME:      ins(%[[G1]] : tensor<2x64xf16>)
// CHECK-NEXT:  ^bb0(%[[P:.*]]: f16, %[[R:.*]]: f16):
// CHECK-NEXT:    %[[M:.*]] = arith.addf %[[P]], %[[R]] : f16
// CHECK-NEXT:    linalg.yield %[[M]] : f16

#in  = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#out = affine_map<(d0, d1, d2) -> (d0)>
module {
  ktdf_arch.device @sample_device import("../../Dialect/KTDFArch/sample_device.mlir")
  func.func @sum_exp(%in: tensor<2x256x64xf16>) -> tensor<2xf16> {
    %init = tensor.empty() : tensor<2xf16>
    %res = linalg.generic {indexing_maps = [#in, #out], iterator_types = ["parallel", "reduction", "reduction"]} ins(%in : tensor<2x256x64xf16>) outs(%init : tensor<2xf16>) {
    ^bb0(%a: f16, %acc: f16):
      %ex = math.exp %a : f16
      %s  = arith.addf %ex, %acc : f16
      linalg.yield %s : f16
    } -> tensor<2xf16>
    return %res : tensor<2xf16>
  }
}
