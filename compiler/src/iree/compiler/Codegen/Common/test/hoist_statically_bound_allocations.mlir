// RUN: iree-opt --split-input-file --pass-pipeline="builtin.module(func.func(iree-codegen-hoist-statically-bound-allocations{vscale-min=1 vscale-max=16}),util.func(iree-codegen-hoist-statically-bound-allocations{vscale-min=1 vscale-max=16}))" %s | FileCheck %s
// RUN: iree-opt --split-input-file --pass-pipeline="builtin.module(func.func(iree-codegen-hoist-statically-bound-allocations{vscale-max=0}),util.func(iree-codegen-hoist-statically-bound-allocations{vscale-max=0}))" %s | FileCheck %s --check-prefix=CHECK-UNBOUNDED-VSCALE

// Note: Scalable allocations are not hoisted if vscale is unbounded.

func.func @non_entry_bb_allocas() {
  cf.br ^bb1
 ^bb1() :
  %0 = memref.alloca() : memref<16xi32>
  return
}
// CHECK-LABEL: func @non_entry_bb_allocas()
//  CHECK-NEXT:   %[[ALLOCA:.+]] = memref.alloca() : memref<16xi32>
//  CHECK-NEXT:   cf.br ^bb1
//  CHECK-NEXT:   ^bb1:
//  CHECK-NEXT:   return

// -----

func.func @non_entry_bb_scalable_allocas() attributes { vscale_range = #llvm.vscale_range<minRange = 1, maxRange = 16>   } {
  cf.br ^bb1
 ^bb1() :
  %vscale = vector.vscale
  %c4 = arith.constant 4 : index
  %c4_vscale = arith.muli %vscale, %c4 : index
  %0 = memref.alloca(%c4_vscale) : memref<?xi32>
  return
}
// CHECK: #[[$SCALABLE_BOUND_MAP_0:.*]] = affine_map<()[s0] -> (s0 * 4)>
// CHECK-LABEL: func @non_entry_bb_scalable_allocas()
//  CHECK-NEXT:   %[[VSCALE:.+]] = vector.vscale
//  CHECK-NEXT:   %[[C4_VSCALE:.+]] = affine.apply #[[$SCALABLE_BOUND_MAP_0]]()[%[[VSCALE]]]
//  CHECK-NEXT:   %[[ALLOCA:.+]] = memref.alloca(%[[C4_VSCALE]]) : memref<?xi32>
//  CHECK-NEXT:   cf.br ^bb1
//  CHECK-NEXT:   ^bb1:

// CHECK-UNBOUNDED-VSCALE-LABEL: func @non_entry_bb_scalable_allocas()
// CHECK-UNBOUNDED-VSCALE: ^bb1:
// CHECK-UNBOUNDED-VSCALE:   memref.alloca

// -----

#map = affine_map<(d0) -> (d0, 16)>
func.func @nested_op_alloca_store_use(%arg0 : index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c42 = arith.constant 42 : i32
  scf.for %iv = %c0 to %arg0 step %c1 {
    %0 = affine.min #map(%iv)
    %1 = memref.alloca(%0) : memref<?xi32>
    memref.store %c42, %1[%iv] : memref<?xi32>
    scf.yield
  }
  return
}
// CHECK-LABEL: func @nested_op_alloca_store_use(
//  CHECK-NEXT:   %[[ALLOCA:.+]] = memref.alloca() : memref<16xi32>
//       CHECK:   scf.for
//       CHECK:     %[[SIZE:.+]] = affine.min
//       CHECK:     %[[SUBVIEW:.+]] = memref.subview %[[ALLOCA]][0] [%[[SIZE]]] [1]
//       CHECK:     %[[CAST:.+]] = memref.cast %[[SUBVIEW]]
//       CHECK:     memref.store %{{.+}}, %[[CAST]]

// -----

#map = affine_map<(d0) -> (d0, 16)>
func.func @nested_op_alloca_linalg_use(%arg0 : index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c42 = arith.constant 42 : i32
  scf.for %iv = %c0 to %arg0 step %c1 {
    %0 = affine.min #map(%iv)
    %1 = memref.alloca(%0) : memref<?xi32>
    linalg.fill ins(%c42 : i32) outs(%1 : memref<?xi32>)
    scf.yield
  }
  return
}
// CHECK-LABEL: func @nested_op_alloca_linalg_use(
//  CHECK-NEXT:   %[[ALLOCA:.+]] = memref.alloca() : memref<16xi32>
//       CHECK:   scf.for
//       CHECK:     %[[SIZE:.+]] = affine.min
//       CHECK:     %[[SUBVIEW:.+]] = memref.subview %[[ALLOCA]][0] [%[[SIZE]]] [1]
//       CHECK:     %[[CAST:.+]] = memref.cast %[[SUBVIEW]]
//       CHECK:     linalg.fill
//  CHECK-SAME:         outs(%[[CAST]] :

// -----

#map = affine_map<(d0)[s0] -> (d0, s0 * 32)>
func.func @nested_op_scalable_alloca_linalg_use(%arg0 : index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c42 = arith.constant 42 : i32
  %vscale = vector.vscale
  scf.for %iv = %c0 to %arg0 step %c1 {
    %0 = affine.min #map(%iv)[%vscale]
    %1 = memref.alloca(%0) : memref<?xi32>
    linalg.fill ins(%c42 : i32) outs(%1 : memref<?xi32>)
    scf.yield
  }
  return
}
// CHECK: #[[$SCALABLE_BOUND_MAP_1:.*]] = affine_map<()[s0] -> (s0 * 32)>
// CHECK-LABEL: func @nested_op_scalable_alloca_linalg_use(
//  CHECK-NEXT:   %[[VSCALE:.+]] = vector.vscale
//  CHECK-NEXT:   %[[C32_VSCALE:.+]] = affine.apply #[[$SCALABLE_BOUND_MAP_1]]()[%[[VSCALE]]]
//  CHECK-NEXT:   %[[ALLOCA:.+]] = memref.alloca(%[[C32_VSCALE]]) : memref<?xi32>
//       CHECK:   scf.for
//       CHECK:     %[[SIZE:.+]] = affine.min
//       CHECK:     %[[SUBVIEW:.+]] = memref.subview %[[ALLOCA]][0] [%[[SIZE]]] [1]
//       CHECK:     %[[CAST:.+]] = memref.cast %[[SUBVIEW]]
//       CHECK:     linalg.fill
//  CHECK-SAME:         outs(%[[CAST]] :

// CHECK-UNBOUNDED-VSCALE-LABEL: func @nested_op_scalable_alloca_linalg_use(
//       CHECK-UNBOUNDED-VSCALE: scf.for
//       CHECK-UNBOUNDED-VSCALE:   memref.alloca

// -----

#map = affine_map<(d0) -> (d0, 16)>
func.func @nested_op_alloca_subview_use(%arg0 : index, %o0 : index, %o1 : index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %iv = %c0 to %arg0 step %c1 {
    %0 = affine.min #map(%iv)
    %1 = memref.alloca(%0, %0) : memref<?x?xi32>
    %2 = memref.subview %1[%o0, %o1][%c1, %0][1, 1] : memref<?x?xi32> to memref<?x?xi32, strided<[?, 1], offset: ?>>
    scf.yield
  }
  return
}
// CHECK-LABEL: func @nested_op_alloca_subview_use(
//  CHECK-NEXT:   %[[ALLOCA:.+]] = memref.alloca() : memref<16x16xi32>
//       CHECK:   scf.for
//       CHECK:     %[[SIZE:.+]] = affine.min
//       CHECK:     %[[SUBVIEW1:.+]] = memref.subview %[[ALLOCA]][0, 0] [%[[SIZE]], %[[SIZE]]] [1, 1]
//       CHECK:     %[[CAST:.+]] = memref.cast %[[SUBVIEW1]]
//       CHECK:     memref.subview %[[CAST]]

// -----

func.func @non_entry_bb_allocas_func_return_static() -> memref<16xi32> {
  cf.br ^bb1
 ^bb1() :
  %0 = memref.alloca() : memref<16xi32>
  return %0 : memref<16xi32>
}
// CHECK-LABEL: func @non_entry_bb_allocas_func_return_static()
//  CHECK-NEXT:   %[[ALLOCA:.+]] = memref.alloca() : memref<16xi32>
//  CHECK-NEXT:   cf.br ^bb1
//  CHECK-NEXT:   ^bb1:
//  CHECK-NEXT:   return %[[ALLOCA]]

// -----

func.func @non_entry_bb_allocas_func_return_dynamic() -> memref<?xi32> {
  %c16 = arith.constant 16 : index
  cf.br ^bb1
 ^bb1() :
  %0 = memref.alloca(%c16) : memref<?xi32>
  return %0 : memref<?xi32>
}
// CHECK-LABEL: func @non_entry_bb_allocas_func_return_dynamic()
//       CHECK:   cf.br ^bb1
//  CHECK-NEXT:   ^bb1:
//  CHECK-NEXT:   %[[ALLOCA:.+]] = memref.alloca
//  CHECK-NEXT:   return %[[ALLOCA]]

// -----

#map = affine_map<(d0) -> (d0, 16)>
func.func @nested_op_alloca_yields(%arg0 : index, %arg1 : memref<?xi32>) -> memref<?xi32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c42 = arith.constant 42 : i32
  %3 = scf.for %iv = %c0 to %arg0 step %c1 iter_args(%arg2 = %arg1) -> memref<?xi32> {
    %0 = affine.min #map(%iv)
    %1 = memref.alloca(%0) : memref<?xi32>
    memref.store %c42, %1[%iv] : memref<?xi32>
    scf.yield %1 : memref<?xi32>
  }
  return %3 : memref<?xi32>
}
// CHECK-LABEL: func @nested_op_alloca_yields(
//       CHECK:   scf.for
//       CHECK:     %[[ALLOCA:.+]] = memref.alloca
//       CHECK:     scf.yield %[[ALLOCA]]

// -----

#map = affine_map<(d0) -> (d0, 16)>
func.func @nested_op_alloc_linalg_use(%arg0 : index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c42 = arith.constant 42 : i32
  scf.for %iv = %c0 to %arg0 step %c1 {
    %0 = affine.min #map(%iv)
    %1 = memref.alloc(%0) : memref<?xi32>
    linalg.fill ins(%c42 : i32) outs(%1 : memref<?xi32>)
    memref.dealloc %1 : memref<?xi32>
    scf.yield
  }
  return
}
// CHECK-LABEL: func @nested_op_alloc_linalg_use(
//  CHECK-NEXT:   %[[ALLOC:.+]] = memref.alloc() : memref<16xi32>
//       CHECK:   scf.for
//       CHECK:     %[[SIZE:.+]] = affine.min
//       CHECK:     %[[SUBVIEW:.+]] = memref.subview %[[ALLOC]][0] [%[[SIZE]]] [1]
//       CHECK:     %[[CAST:.+]] = memref.cast %[[SUBVIEW]]
//       CHECK:     linalg.fill
//  CHECK-SAME:         outs(%[[CAST]] :
//       CHECK:   memref.dealloc %[[ALLOC:.+]] : memref<16xi32>

// -----

#map = affine_map<(d0)[s0] -> (d0, s0 * 32)>
func.func @nested_op_scalable_alloc_linalg_use(%arg0 : index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c42 = arith.constant 42 : i32
  %vscale = vector.vscale
  scf.for %iv = %c0 to %arg0 step %c1 {
    %0 = affine.min #map(%iv)[%vscale]
    %1 = memref.alloc(%0) : memref<?xi32>
    linalg.fill ins(%c42 : i32) outs(%1 : memref<?xi32>)
    memref.dealloc %1 : memref<?xi32>
    scf.yield
  }
  return
}
// CHECK: #[[$SCALABLE_BOUND_MAP_2:.*]] = affine_map<()[s0] -> (s0 * 32)>
// CHECK-LABEL: func @nested_op_scalable_alloc_linalg_use(
//  CHECK-NEXT:   %[[VSCALE:.+]] = vector.vscale
//  CHECK-NEXT:   %[[C32_VSCALE:.+]] = affine.apply #[[$SCALABLE_BOUND_MAP_2]]()[%[[VSCALE]]]
//  CHECK-NEXT:   %[[ALLOC:.+]] = memref.alloc(%[[C32_VSCALE]]) : memref<?xi32>
//       CHECK:   scf.for
//  CHECK-SAME:           {
//       CHECK:     %[[SIZE:.+]] = affine.min
//       CHECK:     %[[SUBVIEW:.+]] = memref.subview %[[ALLOC]][0] [%[[SIZE]]] [1]
//       CHECK:     %[[CAST:.+]] = memref.cast %[[SUBVIEW]]
//       CHECK:     linalg.fill
//  CHECK-SAME:         outs(%[[CAST]] :
//       CHECK:   }
//       CHECK:   memref.dealloc %[[ALLOC:.+]] : memref<?xi32>

// CHECK-UNBOUNDED-VSCALE-LABEL: func @nested_op_scalable_alloc_linalg_use(
//       CHECK-UNBOUNDED-VSCALE: scf.for
//       CHECK-UNBOUNDED-VSCALE:   memref.alloc

// -----

// Hoisting a heap allocation out of a non-entry block must keep the buffer
// live until the function returns. Deallocating at the entry block terminator
// would free it before the store in ^bb1.
func.func @non_entry_bb_alloc_dealloc_at_return(%cond: i1) {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  %alloc = memref.alloc() : memref<8xi8>
  %c0 = arith.constant 0 : index
  %c42 = arith.constant 42 : i8
  memref.store %c42, %alloc[%c0] : memref<8xi8>
  memref.dealloc %alloc : memref<8xi8>
  cf.br ^bb2
^bb2:
  return
}
// CHECK-LABEL: func @non_entry_bb_alloc_dealloc_at_return
//  CHECK-NEXT:   %[[ALLOC:.+]] = memref.alloc() : memref<8xi8>
//  CHECK-NEXT:   cf.cond_br %{{.+}}, ^[[BB1:.+]], ^[[BB2:.+]]
//  CHECK-NEXT: ^[[BB1]]:
//       CHECK:   memref.store %{{.+}}, %[[ALLOC]]
//       CHECK:   cf.br ^[[BB2]]
//  CHECK-NEXT: ^[[BB2]]:
//  CHECK-NEXT:   memref.dealloc %[[ALLOC]] : memref<8xi8>
//  CHECK-NEXT:   return

// -----

#map = affine_map<(d0) -> (d0, 16)>
func.func @non_entry_bb_dynamic_alloc_dealloc_at_return(%cond: i1, %n: index) {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  %size = affine.min #map(%n)
  %alloc = memref.alloc(%size) : memref<?xi32>
  %c0 = arith.constant 0 : index
  %c42 = arith.constant 42 : i32
  memref.store %c42, %alloc[%c0] : memref<?xi32>
  memref.dealloc %alloc : memref<?xi32>
  cf.br ^bb2
^bb2:
  return
}
// CHECK-LABEL: func @non_entry_bb_dynamic_alloc_dealloc_at_return
//  CHECK-NEXT:   %[[ALLOC:.+]] = memref.alloc() : memref<16xi32>
//  CHECK-NEXT:   cf.cond_br %{{.+}}, ^[[BB1:.+]], ^[[BB2:.+]]
//  CHECK-NEXT: ^[[BB1]]:
//       CHECK:   memref.store
//       CHECK:   cf.br ^[[BB2]]
//  CHECK-NEXT: ^[[BB2]]:
//  CHECK-NEXT:   memref.dealloc %[[ALLOC]] : memref<16xi32>
//  CHECK-NEXT:   return

// -----

// Each return path must free the hoisted allocation.
func.func @non_entry_bb_alloc_dealloc_at_each_return(%cond: i1) {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  %alloc = memref.alloc() : memref<8xi8>
  %c0 = arith.constant 0 : index
  %c42 = arith.constant 42 : i8
  memref.store %c42, %alloc[%c0] : memref<8xi8>
  memref.dealloc %alloc : memref<8xi8>
  return
^bb2:
  return
}
// CHECK-LABEL: func @non_entry_bb_alloc_dealloc_at_each_return
//  CHECK-NEXT:   %[[ALLOC:.+]] = memref.alloc() : memref<8xi8>
//  CHECK-NEXT:   cf.cond_br %{{.+}}, ^[[BB1:.+]], ^[[BB2:.+]]
//  CHECK-NEXT: ^[[BB1]]:
//       CHECK:   memref.store %{{.+}}, %[[ALLOC]]
//       CHECK:   memref.dealloc %[[ALLOC]] : memref<8xi8>
//  CHECK-NEXT:   return
//  CHECK-NEXT: ^[[BB2]]:
//  CHECK-NEXT:   memref.dealloc %[[ALLOC]] : memref<8xi8>
//  CHECK-NEXT:   return

// -----

// A returned allocation must stay live after the function exits.
func.func @non_entry_bb_returned_alloc(%cond: i1) -> memref<8xi8> {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  %alloc = memref.alloc() : memref<8xi8>
  cf.br ^bb3(%alloc : memref<8xi8>)
^bb2:
  %alloc2 = memref.alloc() : memref<8xi8>
  cf.br ^bb3(%alloc2 : memref<8xi8>)
^bb3(%r: memref<8xi8>):
  return %r : memref<8xi8>
}
// CHECK-LABEL: func @non_entry_bb_returned_alloc
//   CHECK-NOT:   memref.dealloc
//       CHECK:   return %{{.+}} : memref<8xi8>

// -----

util.func public @non_entry_bb_returned_alloc_util(%cond: i1) -> memref<8xi8> {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  %alloc = memref.alloc() : memref<8xi8>
  cf.br ^bb3(%alloc : memref<8xi8>)
^bb2:
  %alloc2 = memref.alloc() : memref<8xi8>
  cf.br ^bb3(%alloc2 : memref<8xi8>)
^bb3(%r: memref<8xi8>):
  util.return %r : memref<8xi8>
}
// CHECK-LABEL: util.func public @non_entry_bb_returned_alloc_util
//   CHECK-NOT:   memref.dealloc
//       CHECK:   util.return %{{.+}} : memref<8xi8>

// -----

// Hoisting an allocation out of a CF loop must free it at the loop exit.
func.func @cf_loop_alloc_dealloc_at_return(%n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c42 = arith.constant 42 : i32
  cf.br ^header(%c0 : index)
^header(%iv: index):
  %cond = arith.cmpi slt, %iv, %n : index
  cf.cond_br %cond, ^body, ^exit
^body:
  %alloc = memref.alloc() : memref<4xi32>
  memref.store %c42, %alloc[%c0] : memref<4xi32>
  memref.dealloc %alloc : memref<4xi32>
  %next = arith.addi %iv, %c1 : index
  cf.br ^header(%next : index)
^exit:
  return
}
// CHECK-LABEL: func @cf_loop_alloc_dealloc_at_return
//  CHECK-NEXT:   %[[ALLOC:.+]] = memref.alloc() : memref<4xi32>
//       CHECK:   memref.store %{{.+}}, %[[ALLOC]]
//       CHECK:   memref.dealloc %[[ALLOC]] : memref<4xi32>
//  CHECK-NEXT:   return

// -----

// Nested branches with several returns must free the hoisted allocation on
// every exit path.
func.func @nested_branch_alloc_dealloc_at_each_return(%c0: i1, %c1: i1) -> i32 {
  %z = arith.constant 0 : i32
  %cidx = arith.constant 0 : index
  %c42 = arith.constant 42 : i32
  cf.cond_br %c0, ^outer_t, ^outer_f
^outer_t:
  cf.cond_br %c1, ^inner_t, ^inner_f
^inner_t:
  %alloc = memref.alloc() : memref<4xi32>
  memref.store %c42, %alloc[%cidx] : memref<4xi32>
  %v = memref.load %alloc[%cidx] : memref<4xi32>
  memref.dealloc %alloc : memref<4xi32>
  return %v : i32
^inner_f:
  return %z : i32
^outer_f:
  return %z : i32
}
// CHECK-LABEL: func @nested_branch_alloc_dealloc_at_each_return
//  CHECK-NEXT:   %[[ALLOC:.+]] = memref.alloc() : memref<4xi32>
//       CHECK:   cf.cond_br %{{.+}}, ^[[OUTER_T:.+]], ^[[OUTER_F:.+]]
//       CHECK: ^[[OUTER_T]]:
//       CHECK:   cf.cond_br %{{.+}}, ^[[INNER_T:.+]], ^[[INNER_F:.+]]
//       CHECK: ^[[INNER_T]]:
//       CHECK:   memref.dealloc %[[ALLOC]] : memref<4xi32>
//  CHECK-NEXT:   return
//       CHECK: ^[[INNER_F]]:
//  CHECK-NEXT:   memref.dealloc %[[ALLOC]] : memref<4xi32>
//  CHECK-NEXT:   return
//       CHECK: ^[[OUTER_F]]:
//  CHECK-NEXT:   memref.dealloc %[[ALLOC]] : memref<4xi32>
//  CHECK-NEXT:   return

