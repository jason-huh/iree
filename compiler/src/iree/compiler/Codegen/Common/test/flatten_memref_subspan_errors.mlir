// RUN: iree-opt --split-input-file --verify-diagnostics --iree-codegen-flatten-memref-subspan %s

// An explicit dynamic stride is a runtime value. It must not be inferred from
// the dimension sizes, even when a trailing dimension is dynamic.
func.func @store_block_arg_independent_dynamic_stride(%buf: memref<2x4xi32, strided<[?, 1]>>, %v: i32) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  // expected-error @+2 {{failed to linearize index}}
  // expected-error @+1 {{failed to legalize operation 'memref.store'}}
  memref.store %v, %buf[%c1, %c0] : memref<2x4xi32, strided<[?, 1]>>
  return
}

// -----

func.func @store_block_arg_dynamic_stride_dynamic_size(%buf: memref<2x?xi32, strided<[?, 1]>>, %v: i32) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  // expected-error @+2 {{failed to linearize index}}
  // expected-error @+1 {{failed to legalize operation 'memref.store'}}
  memref.store %v, %buf[%c1, %c0] : memref<2x?xi32, strided<[?, 1]>>
  return
}

// -----

func.func @store_carried_dynamic_stride(%buf: memref<2x?xi32, strided<[?, 1]>>, %n: index, %v: i32) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%b = %buf) -> (memref<2x?xi32, strided<[?, 1]>>) {
    // expected-error @+2 {{failed to linearize index}}
    // expected-error @+1 {{failed to legalize operation 'memref.store'}}
    memref.store %v, %b[%c1, %c0] : memref<2x?xi32, strided<[?, 1]>>
    scf.yield %b : memref<2x?xi32, strided<[?, 1]>>
  }
  return
}

// -----

func.func @store_rank3_dynamic_outer_stride(%buf: memref<2x3x?xi32, strided<[?, 8, 1]>>, %v: i32) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  // expected-error @+2 {{failed to linearize index}}
  // expected-error @+1 {{failed to legalize operation 'memref.store'}}
  memref.store %v, %buf[%c1, %c1, %c0] : memref<2x3x?xi32, strided<[?, 8, 1]>>
  return
}

// -----

func.func @store_block_arg_dynamic_offset_dynamic_stride(%buf: memref<2x?xi32, strided<[?, 1], offset: ?>>, %v: i32) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  // expected-error @+2 {{failed to linearize index}}
  // expected-error @+1 {{failed to legalize operation 'memref.store'}}
  memref.store %v, %buf[%c1, %c0] : memref<2x?xi32, strided<[?, 1], offset: ?>>
  return
}

// -----

func.func @subview_unrecoverable_offset(%buf: memref<2x4xi32, strided<[?, 1]>>, %v: i32) {
  // expected-error @+2 {{failed to linearize index}}
  // expected-error @+1 {{failed to legalize operation 'memref.subview'}}
  %sv = memref.subview %buf[1, 0][1, 1][1, 1] : memref<2x4xi32, strided<[?, 1]>> to memref<1x1xi32, strided<[?, 1], offset: ?>>
  %c0 = arith.constant 0 : index
  memref.store %v, %sv[%c0, %c0] : memref<1x1xi32, strided<[?, 1], offset: ?>>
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
