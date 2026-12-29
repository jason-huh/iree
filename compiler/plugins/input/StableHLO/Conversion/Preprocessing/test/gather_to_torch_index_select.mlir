// RUN: iree-opt --pass-pipeline="builtin.module(func.func(iree-stablehlo-preprocessing-gather-to-torch-index-select))" %s \
// RUN:   | FileCheck %s

// CHECK-LABEL: @gather_to_index_select
func.func @gather_to_index_select(%arg0 : tensor<5x4xf32>, %arg1 : tensor<1x3x1xi32>) -> tensor<1x3x4xf32> {
  // CHECK: [[DIM:%.+]] = stablehlo.get_dimension_size %arg0, dim = 0
  // CHECK: [[MAX:%.+]] = stablehlo.subtract [[DIM]],
  // CHECK: [[MAX0:%.+]] = stablehlo.maximum [[MAX]],
  // CHECK: [[MINB:%.+]] = stablehlo.broadcast_in_dim
  // CHECK: [[MAXB:%.+]] = stablehlo.broadcast_in_dim [[MAX0]]
  // CHECK: [[CLAMP:%.+]] = stablehlo.clamp [[MINB]], %arg1, [[MAXB]]
  // CHECK: [[TIS:%.+]] = "stablehlo.torch_index_select"(%arg0, [[CLAMP]])
  // CHECK-SAME:   batch_dims = 0 : i64,
  // CHECK-SAME:   dim = 0 : i64
  // CHECK-SAME: : (tensor<5x4xf32>, tensor<1x3x1xi32>) -> tensor<1x3x1x4xf32>
  // CHECK: [[RES:%.+]] = stablehlo.reshape [[TIS]]
  %0 = "stablehlo.gather"(%arg0, %arg1) {
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      index_vector_dim = 2,
      offset_dims = [2],
      start_index_map = [0],
    >,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1, 4>
  } : (tensor<5x4xf32>, tensor<1x3x1xi32>) -> tensor<1x3x4xf32>

  // CHECK: return [[RES]]
  func.return %0 : tensor<1x3x4xf32>
}

// CHECK-LABEL: @gather_no_lowering_subslice
func.func @gather_no_lowering_subslice(%arg0 : tensor<5x4xf32>, %arg1 : tensor<1x3x1xi32>) -> tensor<1x3x3xf32> {
  // CHECK: "stablehlo.gather"
  %0 = "stablehlo.gather"(%arg0, %arg1) {
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      index_vector_dim = 2,
      offset_dims = [2],
      start_index_map = [0],
    >,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1, 3>
  } : (tensor<5x4xf32>, tensor<1x3x1xi32>) -> tensor<1x3x3xf32>
  func.return %0 : tensor<1x3x3xf32>
}

// CHECK-LABEL: @gather_no_lowering_multidim
func.func @gather_no_lowering_multidim(%arg0 : tensor<5x4xf32>, %arg1 : tensor<1x3x2xi32>) -> tensor<1x3x4xf32> {
  // CHECK: "stablehlo.gather"
  %0 = "stablehlo.gather"(%arg0, %arg1) {
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      index_vector_dim = 2,
      offset_dims = [2],
      start_index_map = [0, 1],
    >,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1, 4>
  } : (tensor<5x4xf32>, tensor<1x3x2xi32>) -> tensor<1x3x4xf32>
  func.return %0 : tensor<1x3x4xf32>
}

// CHECK-LABEL: @gather_to_index_select_scalar
func.func @gather_to_index_select_scalar(%arg0 : tensor<5x4xf32>, %arg1 : tensor<i64>) -> tensor<4xf32> {
  // CHECK: [[DIM:%.+]] = stablehlo.get_dimension_size %arg0, dim = 0
  // CHECK: [[DIM64:%.+]] = stablehlo.convert [[DIM]]
  // CHECK: [[MAX:%.+]] = stablehlo.subtract [[DIM64]],
  // CHECK: [[MAX0:%.+]] = stablehlo.maximum [[MAX]],
  // CHECK: [[CLAMP:%.+]] = stablehlo.clamp %{{.+}}, %arg1, [[MAX0]]
  // CHECK: [[TIS:%.+]] = "stablehlo.torch_index_select"(%arg0, [[CLAMP]])
  %0 = "stablehlo.gather"(%arg0, %arg1) {
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      index_vector_dim = 0,
      offset_dims = [0],
      start_index_map = [0],
    >,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1, 4>
  } : (tensor<5x4xf32>, tensor<i64>) -> tensor<4xf32>
  // CHECK: return
  func.return %0 : tensor<4xf32>
}

// CHECK-LABEL: @gather_to_index_select_i64
func.func @gather_to_index_select_i64(%arg0 : tensor<5x4xf32>, %arg1 : tensor<3x1xi64>) -> tensor<3x4xf32> {
  // CHECK: [[DIM:%.+]] = stablehlo.get_dimension_size %arg0, dim = 0
  // CHECK: [[DIM64:%.+]] = stablehlo.convert [[DIM]]
  // CHECK: [[MAX:%.+]] = stablehlo.subtract [[DIM64]],
  // CHECK: [[MAX0:%.+]] = stablehlo.maximum [[MAX]],
  // CHECK: [[MINB:%.+]] = stablehlo.broadcast_in_dim
  // CHECK: [[MAXB:%.+]] = stablehlo.broadcast_in_dim [[MAX0]]
  // CHECK: [[CLAMP:%.+]] = stablehlo.clamp [[MINB]], %arg1, [[MAXB]]
  // CHECK: [[TIS:%.+]] = "stablehlo.torch_index_select"(%arg0, [[CLAMP]])
  %0 = "stablehlo.gather"(%arg0, %arg1) {
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      index_vector_dim = 1,
      offset_dims = [1],
      start_index_map = [0],
    >,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1, 4>
  } : (tensor<5x4xf32>, tensor<3x1xi64>) -> tensor<3x4xf32>
  func.return %0 : tensor<3x4xf32>
}

// CHECK-LABEL: @gather_to_index_select_dynamic
func.func @gather_to_index_select_dynamic(%arg0 : tensor<?xf32>, %arg1 : tensor<4x1xi32>) -> tensor<4xf32> {
  // CHECK: [[DIM:%.+]] = stablehlo.get_dimension_size %arg0, dim = 0
  // CHECK: [[MAX:%.+]] = stablehlo.subtract [[DIM]],
  // CHECK: [[MAX0:%.+]] = stablehlo.maximum [[MAX]],
  // CHECK: [[MINB:%.+]] = stablehlo.broadcast_in_dim
  // CHECK: [[MAXB:%.+]] = stablehlo.broadcast_in_dim [[MAX0]]
  // CHECK: [[CLAMP:%.+]] = stablehlo.clamp [[MINB]], %arg1, [[MAXB]]
  // CHECK: [[TIS:%.+]] = "stablehlo.torch_index_select"(%arg0, [[CLAMP]])
  %0 = "stablehlo.gather"(%arg0, %arg1) {
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      index_vector_dim = 1,
      offset_dims = [],
      start_index_map = [0],
    >,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  } : (tensor<?xf32>, tensor<4x1xi32>) -> tensor<4xf32>
  func.return %0 : tensor<4xf32>
}

// CHECK-LABEL: @gather_to_index_select_i16
func.func @gather_to_index_select_i16(%arg0 : tensor<5xf32>, %arg1 : tensor<3x1xi16>) -> tensor<3xf32> {
  // CHECK: [[DIM:%.+]] = stablehlo.get_dimension_size %arg0, dim = 0
  // CHECK: [[MAX:%.+]] = stablehlo.subtract [[DIM]],
  // CHECK: [[MAX0:%.+]] = stablehlo.maximum [[MAX]],
  // CHECK: [[IDX32:%.+]] = stablehlo.convert %arg1
  // CHECK: [[CLAMP:%.+]] = stablehlo.clamp %{{.+}}, [[IDX32]],
  // CHECK: [[IDX16:%.+]] = stablehlo.convert [[CLAMP]]
  // CHECK: [[TIS:%.+]] = "stablehlo.torch_index_select"(%arg0, [[IDX16]])
  %0 = "stablehlo.gather"(%arg0, %arg1) {
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      index_vector_dim = 1,
      offset_dims = [],
      start_index_map = [0],
    >,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  } : (tensor<5xf32>, tensor<3x1xi16>) -> tensor<3xf32>
  func.return %0 : tensor<3xf32>
}
