// RUN: iree-opt --split-input-file --verify-diagnostics --iree-codegen-flatten-memref-subspan %s

// A dynamic stride that is not implied by the memref sizes cannot be recovered
// after flattening. Report an error instead of emitting a packed index.
func.func @store_block_arg_independent_dynamic_stride(%buf: memref<2x4xi32, strided<[?, 1]>>, %v: i32) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  // expected-error @+2 {{failed to linearize index}}
  // expected-error @+1 {{failed to legalize operation 'memref.store'}}
  memref.store %v, %buf[%c1, %c0] : memref<2x4xi32, strided<[?, 1]>>
  return
}

// -----

// Two dynamic dimensions cannot be recovered from the flattened size.
func.func @store_block_arg_two_dynamic_dims(%buf: memref<?x?xi32>, %v: i32, %i: index, %j: index) {
  // expected-error @+2 {{failed to recover dynamic dimension from flattened memref}}
  // expected-error @+1 {{failed to legalize operation 'memref.store'}}
  memref.store %v, %buf[%i, %j] : memref<?x?xi32>
  return
}
