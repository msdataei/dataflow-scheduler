// RUN: dataflow-scheduler-opt --split-reduction-outer-vs-simd-dims --split-input-file %s -verify-diagnostics

// The second generic of the split merges the partial results by the
// reduction's combiner alone. That is only the reduction when the body is an
// associative and commutative combiner over the accumulator and an expression
// of the inputs, where the running value passes through no op except the
// math.absf of an absmax. Any other body is rejected.

// A math.absf on the running side of an addf is not an absmax.

#in  = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#out = affine_map<(d0, d1, d2) -> (d0)>
module {
  ktdf_arch.device @sample_device import("../../Dialect/KTDFArch/sample_device.mlir")
  func.func @abs_under_addf(%in: tensor<2x256x64xf16>) -> tensor<2xf16> {
    %init = tensor.empty() : tensor<2xf16>
    // expected-error @+1 {{split-reduction-outer-vs-simd-dims: result 0 passes the running value through math.absf before accumulating it, which only the math.absf of an absmax may do}}
    %res = linalg.generic {indexing_maps = [#in, #out], iterator_types = ["parallel", "reduction", "reduction"]} ins(%in : tensor<2x256x64xf16>) outs(%init : tensor<2xf16>) {
    ^bb0(%a: f16, %acc: f16):
      %ab = math.absf %acc : f16
      %s  = arith.addf %a, %ab : f16
      linalg.yield %s : f16
    } -> tensor<2xf16>
    return %res : tensor<2xf16>
  }
}

// -----

// A maxnumf whose input side is not a math.absf is not an absmax either.

#in  = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#out = affine_map<(d0, d1, d2) -> (d0)>
module {
  ktdf_arch.device @sample_device import("../../Dialect/KTDFArch/sample_device.mlir")
  func.func @abs_on_running_side_only(%in: tensor<2x256x64xf16>) -> tensor<2xf16> {
    %init = tensor.empty() : tensor<2xf16>
    // expected-error @+1 {{split-reduction-outer-vs-simd-dims: result 0 passes the running value through math.absf before accumulating it, which only the math.absf of an absmax may do}}
    %res = linalg.generic {indexing_maps = [#in, #out], iterator_types = ["parallel", "reduction", "reduction"]} ins(%in : tensor<2x256x64xf16>) outs(%init : tensor<2xf16>) {
    ^bb0(%a: f16, %acc: f16):
      %ab = math.absf %acc : f16
      %m  = arith.maxnumf %a, %ab : f16
      linalg.yield %m : f16
    } -> tensor<2xf16>
    return %res : tensor<2xf16>
  }
}

// -----

// Any other op on the running side is rejected too.

#in  = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#out = affine_map<(d0, d1, d2) -> (d0)>
module {
  ktdf_arch.device @sample_device import("../../Dialect/KTDFArch/sample_device.mlir")
  func.func @negf_on_running_side(%in: tensor<2x256x64xf16>) -> tensor<2xf16> {
    %init = tensor.empty() : tensor<2xf16>
    // expected-error @+1 {{split-reduction-outer-vs-simd-dims: result 0 passes the running value through arith.negf before accumulating it, which only the math.absf of an absmax may do}}
    %res = linalg.generic {indexing_maps = [#in, #out], iterator_types = ["parallel", "reduction", "reduction"]} ins(%in : tensor<2x256x64xf16>) outs(%init : tensor<2xf16>) {
    ^bb0(%a: f16, %acc: f16):
      %n = arith.negf %acc : f16
      %s = arith.addf %a, %n : f16
      linalg.yield %s : f16
    } -> tensor<2xf16>
    return %res : tensor<2xf16>
  }
}

// -----

// x - acc: subf is not associative and commutative.

#in  = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#out = affine_map<(d0, d1, d2) -> (d0)>
module {
  ktdf_arch.device @sample_device import("../../Dialect/KTDFArch/sample_device.mlir")
  func.func @subf(%in: tensor<2x256x64xf16>) -> tensor<2xf16> {
    %init = tensor.empty() : tensor<2xf16>
    // expected-error @+1 {{split-reduction-outer-vs-simd-dims: result 0 is not accumulated by an associative and commutative op}}
    %res = linalg.generic {indexing_maps = [#in, #out], iterator_types = ["parallel", "reduction", "reduction"]} ins(%in : tensor<2x256x64xf16>) outs(%init : tensor<2xf16>) {
    ^bb0(%a: f16, %acc: f16):
      %s = arith.subf %a, %acc : f16
      linalg.yield %s : f16
    } -> tensor<2xf16>
    return %res : tensor<2xf16>
  }
}

// -----

// x * acc + acc: the accumulated value depends on the accumulator, not on the
// inputs alone.

#in  = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#out = affine_map<(d0, d1, d2) -> (d0)>
module {
  ktdf_arch.device @sample_device import("../../Dialect/KTDFArch/sample_device.mlir")
  func.func @input_uses_acc(%in: tensor<2x256x64xf16>) -> tensor<2xf16> {
    %init = tensor.empty() : tensor<2xf16>
    // expected-error @+1 {{split-reduction-outer-vs-simd-dims: result 0 accumulates a value that depends on an accumulator, not on the inputs alone}}
    %res = linalg.generic {indexing_maps = [#in, #out], iterator_types = ["parallel", "reduction", "reduction"]} ins(%in : tensor<2x256x64xf16>) outs(%init : tensor<2xf16>) {
    ^bb0(%a: f16, %acc: f16):
      %ax = arith.mulf %a, %acc : f16
      %s = arith.addf %ax, %acc : f16
      linalg.yield %s : f16
    } -> tensor<2xf16>
    return %res : tensor<2xf16>
  }
}
