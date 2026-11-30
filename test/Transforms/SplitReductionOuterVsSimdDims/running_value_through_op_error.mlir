// RUN: dataflow-scheduler-opt --split-reduction-outer-vs-simd-dims --split-input-file %s -verify-diagnostics

// The running value may reach the accumulation through an op only in an
// absmax, where it is a math.absf under a maxnumf whose other side is a
// math.absf too. For any other op on the running side there is no correct way
// to merge the partial results, so the split is rejected.

// A math.absf on the running side of an addf is not an absmax.

#in  = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#out = affine_map<(d0, d1, d2) -> (d0)>
module {
  ktdf_arch.device @sample_device import("../../Dialect/KTDFArch/sample_device.mlir")
  func.func @abs_under_addf(%in: tensor<2x256x64xf16>) -> tensor<2xf16> {
    %init = tensor.empty() : tensor<2xf16>
    // expected-error @+1 {{result 0 passes the running value through math.absf before accumulating it, which only the math.absf of an absmax may do}}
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
    // expected-error @+1 {{result 0 passes the running value through math.absf before accumulating it, which only the math.absf of an absmax may do}}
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
    // expected-error @+1 {{result 0 passes the running value through arith.negf before accumulating it, which only the math.absf of an absmax may do}}
    %res = linalg.generic {indexing_maps = [#in, #out], iterator_types = ["parallel", "reduction", "reduction"]} ins(%in : tensor<2x256x64xf16>) outs(%init : tensor<2xf16>) {
    ^bb0(%a: f16, %acc: f16):
      %n = arith.negf %acc : f16
      %s = arith.addf %a, %n : f16
      linalg.yield %s : f16
    } -> tensor<2xf16>
    return %res : tensor<2xf16>
  }
}
