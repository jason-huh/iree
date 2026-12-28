// Regression test for https://github.com/iree-org/iree/issues/25566
//
// A dynamic matmul whose LHS is a fill must run on VMVX. The fused fill tile
// previously allocated 2^61 bytes from the unbounded K dimension.

func.func @dynamic_matmul_fill_lhs() {
  %rhs = flow.tensor.dynamic_constant dense<1.0> : tensor<4x4xf32> -> tensor<?x?xf32>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %n = tensor.dim %rhs, %c0 : tensor<?x?xf32>
  %m = tensor.dim %rhs, %c1 : tensor<?x?xf32>
  %e = tensor.empty(%n, %m) : tensor<?x?xf32>
  %e2 = tensor.empty(%n, %m) : tensor<?x?xf32>
  %one = arith.constant 1.0 : f32
  %zero = arith.constant 0.0 : f32
  %lhs = linalg.fill ins(%one : f32) outs(%e : tensor<?x?xf32>) -> tensor<?x?xf32>
  %init = linalg.fill ins(%zero : f32) outs(%e2 : tensor<?x?xf32>) -> tensor<?x?xf32>
  %result = linalg.matmul ins(%lhs, %rhs : tensor<?x?xf32>, tensor<?x?xf32>) outs(%init : tensor<?x?xf32>) -> tensor<?x?xf32>
  %static = tensor.cast %result : tensor<?x?xf32> to tensor<4x4xf32>
  check.expect_eq_const(%static, dense<4.0> : tensor<4x4xf32>) : tensor<4x4xf32>
  return
}
