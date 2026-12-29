// Copyright 2019 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Implements logic for lowering StableHLO gather to torch_index_select.

#include "compiler/plugins/input/StableHLO/Conversion/Preprocessing/Passes.h"
#include "compiler/plugins/input/StableHLO/Conversion/Preprocessing/Rewriters.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::iree_compiler::stablehlo {

#define GEN_PASS_DEF_GATHERTOTORCHINDEXSELECT
#include "compiler/plugins/input/StableHLO/Conversion/Preprocessing/Passes.h.inc"

namespace {
struct GatherIsTorchIndexSelectPattern final
    : OpRewritePattern<mlir::stablehlo::GatherOp> {
  using Base::Base;

  LogicalResult matchAndRewrite(mlir::stablehlo::GatherOp gather,
                                PatternRewriter &rewriter) const override {
    TypedValue<RankedTensorType> startIndices = gather.getStartIndices();
    auto startIndicesTy = cast<ShapedType>(startIndices.getType());
    if (!startIndicesTy.hasRank()) {
      return rewriter.notifyMatchFailure(gather, "unranked start_indices");
    }

    TypedValue<RankedTensorType> operand = gather.getOperand();
    auto operandTy = cast<ShapedType>(operand.getType());
    if (!operandTy.hasRank()) {
      return rewriter.notifyMatchFailure(gather, "unranked operand");
    }

    int64_t indexVectorDim = std::max<int64_t>(0, startIndicesTy.getRank() - 1);

    // We can use torch_index_select if the last dimension represents the
    // gather indices.
    auto dimensionNumbers = gather.getDimensionNumbers();
    if (dimensionNumbers.getIndexVectorDim() != indexVectorDim) {
      return rewriter.notifyMatchFailure(
          gather, "index_vector_dim not last dimension of start_indices");
    }

    // Index select only works across a single dimension.
    if (!startIndicesTy.getShape().empty() &&
        startIndicesTy.getShape().back() != 1) {
      return rewriter.notifyMatchFailure(
          gather, "start_indices index vector dimension not 1");
    }

    // Only support the default case for start_index_map.
    if (dimensionNumbers.getStartIndexMap().size() != 1 ||
        dimensionNumbers.getStartIndexMap()[0] != 0) {
      return rewriter.notifyMatchFailure(gather, "start_index_map != [0]");
    }

    auto resultTy = dyn_cast<RankedTensorType>(gather.getResult().getType());
    if (!resultTy) {
      return rewriter.notifyMatchFailure(gather, "unranked result");
    }

    // Offset dimensions should be the defaults.
    if (static_cast<int64_t>(dimensionNumbers.getOffsetDims().size()) !=
        resultTy.getRank() - indexVectorDim) {
      return rewriter.notifyMatchFailure(
          gather, "offset_dims.size not operand rank minus index_vector_dim");
    }

    for (auto [idx, dim] : llvm::enumerate(dimensionNumbers.getOffsetDims())) {
      if (static_cast<int64_t>(idx + indexVectorDim) != dim) {
        return rewriter.notifyMatchFailure(
            gather, "offset_dims != [index_vector_dim, result.rank)");
      }
    }

    for (auto [idx, value] : llvm::enumerate(gather.getSliceSizes())) {
      // First shape value must be 1.
      if (idx == 0) {
        if (value != 1) {
          return rewriter.notifyMatchFailure(gather, "slice_size[0] != 1");
        }
        continue;
      }

      // The gather needs to index the entire slice for each other dimension.
      if (value != operandTy.getDimSize(idx)) {
        return rewriter.notifyMatchFailure(
            gather, "slice_size doesn't match operand dimension");
      }
    }

    auto indexSelectShape = llvm::to_vector(startIndicesTy.getShape());

    for (auto dim : operandTy.getShape().drop_front()) {
      indexSelectShape.push_back(dim);
    }

    if (dimensionNumbers.getCollapsedSliceDims().size() != 1 ||
        dimensionNumbers.getCollapsedSliceDims()[0] != 0) {
      return rewriter.notifyMatchFailure(gather, "collapsed_slice_dims != [0]");
    }

    // StableHLO gather clamps each start index into
    // [0, operand_dim - slice_size]. torch_index_select does not clamp, so
    // apply the gather bounds before rewriting. This pattern only matches
    // slice_sizes[0] == 1, so the upper bound is max(operand.dim[0] - 1, 0).
    // The dim-0 guard keeps an empty operand from producing an upper bound of
    // -1. Clamp in a type wide enough for the i32 dimension size and the
    // original index type, then convert the clamped indices back.
    Location loc = gather.getLoc();
    Type indexElemTy = startIndicesTy.getElementType();
    auto indexIntTy = dyn_cast<IntegerType>(indexElemTy);
    if (!indexIntTy) {
      return rewriter.notifyMatchFailure(gather, "non-integer start_indices");
    }
    unsigned clampWidth = std::max(32u, indexIntTy.getWidth());
    // Unsigned 32-bit indices can exceed the signed i32 range of
    // get_dimension_size, so clamp those in i64.
    if (indexIntTy.isUnsigned() && indexIntTy.getWidth() >= 32) {
      clampWidth = std::max(clampWidth, 64u);
    }
    Type clampElemTy = rewriter.getIntegerType(clampWidth);
    auto scalarClampTy = RankedTensorType::get({}, clampElemTy);
    auto makeClampConst = [&](int64_t value) -> Value {
      return mlir::stablehlo::ConstantOp::create(
          rewriter, loc,
          DenseElementsAttr::get(scalarClampTy,
                                 rewriter.getIntegerAttr(clampElemTy, value)));
    };
    auto convertTo = [&](Value value, Type elemTy) -> Value {
      Type valueElemTy = cast<ShapedType>(value.getType()).getElementType();
      if (valueElemTy == elemTy) {
        return value;
      }
      auto resultTy = cast<ShapedType>(value.getType()).clone(elemTy);
      return mlir::stablehlo::ConvertOp::create(rewriter, loc, resultTy, value);
    };

    Value dimSize = mlir::stablehlo::GetDimensionSizeOp::create(
        rewriter, loc, operand, rewriter.getI64IntegerAttr(0));
    dimSize = convertTo(dimSize, clampElemTy);
    Value maxIndex = mlir::stablehlo::SubtractOp::create(rewriter, loc, dimSize,
                                                         makeClampConst(1));
    maxIndex = mlir::stablehlo::MaxOp::create(rewriter, loc, maxIndex,
                                              makeClampConst(0));
    Value clampIndices = convertTo(startIndices, clampElemTy);
    auto clampIndicesTy = cast<ShapedType>(clampIndices.getType());
    Value minBound = makeClampConst(0);
    Value maxBound = maxIndex;
    if (clampIndicesTy.getRank() > 0) {
      auto broadcastDims = rewriter.getDenseI64ArrayAttr({});
      minBound = mlir::stablehlo::BroadcastInDimOp::create(
          rewriter, loc, clampIndicesTy, minBound, broadcastDims);
      maxBound = mlir::stablehlo::BroadcastInDimOp::create(
          rewriter, loc, clampIndicesTy, maxBound, broadcastDims);
    }
    Value clampedIndices = mlir::stablehlo::ClampOp::create(
        rewriter, loc, clampIndicesTy, minBound, clampIndices, maxBound);
    clampedIndices = convertTo(clampedIndices, indexElemTy);

    auto torchIndexSelect = mlir::stablehlo::TorchIndexSelectOp::create(
        rewriter, loc,
        RankedTensorType::get(indexSelectShape, operandTy.getElementType()),
        operand, clampedIndices, rewriter.getI64IntegerAttr(0),
        rewriter.getI64IntegerAttr(0));

    rewriter.replaceOpWithNewOp<mlir::stablehlo::ReshapeOp>(
        gather, gather.getType(), torchIndexSelect);

    return success();
  }
};

struct GatherToTorchIndexSelect final
    : impl::GatherToTorchIndexSelectBase<GatherToTorchIndexSelect> {
  void runOnOperation() override {
    MLIRContext *ctx = &getContext();
    RewritePatternSet patterns(ctx);
    populatePreprocessingGatherToTorchIndexSelectPatterns(ctx, &patterns);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns)))) {
      return signalPassFailure();
    }
  }
};

} // namespace

void populatePreprocessingGatherToTorchIndexSelectPatterns(
    mlir::MLIRContext *context, RewritePatternSet *patterns) {
  patterns->add<GatherIsTorchIndexSelectPattern>(context);
}

} // namespace mlir::iree_compiler::stablehlo
