#include "dxbc_io_helper.hpp"
#include "../airconv_error.hpp"
#include "../dxbc_converter.hpp"
#include "air_vertex_puller.hpp"

#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Constants.h"

namespace dxmt::dxbc {

IOHelper::IOHelper(
    llvm::air::AIRBuilder &air, llvm::Function *function, air::AirType &types, io_binding_map &io_legacy
) :
    air(air),
    ir(air.builder),
    function(function),
    types(types),
    io(io_legacy) {}

llvm::Value *
IOHelper::GetFloat4Splat(float value) {
  return llvm::ConstantVector::get(
      {llvm::ConstantFP::get(air.getContext(), llvm::APFloat{value}),
       llvm::ConstantFP::get(air.getContext(), llvm::APFloat{value}),
       llvm::ConstantFP::get(air.getContext(), llvm::APFloat{value}),
       llvm::ConstantFP::get(air.getContext(), llvm::APFloat{value})}
  );
};

llvm::Value *
IOHelper::ExtendToVec4(llvm::Value *value) {
  auto ty = value->getType();
  if (ty->isVectorTy()) {
    auto vecTy = llvm::cast<llvm::FixedVectorType>(ty);
    if (vecTy->getNumElements() == 4)
      return value;
    if (vecTy->getNumElements() == 3)
      return ir.CreateShuffleVector(value, {0, 1, 2, 2});
    if (vecTy->getNumElements() == 2)
      return ir.CreateShuffleVector(value, {0, 1, 1, 1});
    if (vecTy->getNumElements() == 1)
      return ir.CreateShuffleVector(value, {0, 0, 0, 0});
    return ir.CreateShuffleVector(value, {0, 1, 2, 3});
  } else {
    return ir.CreateVectorSplat(4, value);
  }
}

llvm::Value *
IOHelper::ToDesiredTypeFromIntVec4(llvm::Value *vec4, llvm::Type *desired, uint32_t mask, uint32_t start_component) {
  llvm::Type *scalar = desired->getScalarType();
  llvm::Value *value = vec4;
  if (scalar->isFloatTy()) {
    value = ir.CreateBitCast(value, types._float4);
  } else if (scalar->isHalfTy()) {
    value = ir.CreateBitCast(ir.CreateTrunc(value, types._short4), types._half4);
  } else if (scalar->isIntegerTy(16)) {
    value = ir.CreateTrunc(value, types._short4);
  } else if (!scalar->isIntegerTy(32)) {
    assert(0 && "unhandled desired element type");
  }

  if (auto *vector = llvm::dyn_cast<llvm::FixedVectorType>(desired)) {
    unsigned num_elements = vector->getNumElements();
    llvm::SmallVector<int, 4> indices;
    for (unsigned i = 0; i < num_elements; i++) {
      unsigned comp = start_component + i;
      indices.push_back((comp < 4 && (mask & (1u << comp))) ? (int)comp : llvm::UndefMaskElem);
    }
    return ir.CreateShuffleVector(value, indices);
  }

  assert(mask);
  uint64_t comp = (start_component < 4 && (mask & (1u << start_component)))
                      ? (uint64_t)start_component
                      : (mask ? (uint64_t)__builtin_ctz(mask) : 0);
  return ir.CreateExtractElement(value, comp);
};

llvm::Value *
IOHelper::LoadFromArrayAt(llvm::Value *array, llvm::Value *index) {
  auto array_ty = llvm::cast<llvm::ArrayType>( // force line break
      llvm::cast<llvm::PointerType>(array->getType())->getNonOpaquePointerElementType()
  );
  auto ptr = ir.CreateGEP(array_ty, array, {air.getInt(0), index}, "", llvm::isa<llvm::ConstantInt>(index));
  return ir.CreateLoad(array_ty->getElementType(), ptr);
};

llvm::Value *
IOHelper::LoadFromVec4ArrayMasked(llvm::Value *array, llvm::Value *index, uint32_t mask) {
  if (mask == 0b1111) {
    return LoadFromArrayAt(array, index);
  }
  auto array_type = llvm::cast<llvm::PointerType>(array->getType())->getNonOpaquePointerElementType();
  auto vec4_type = llvm::cast<llvm::ArrayType>(array_type)->getArrayElementType();
  auto ele_type = llvm::cast<llvm::VectorType>(vec4_type)->getElementType();
  llvm::Value *value = llvm::ConstantAggregateZero::get(vec4_type);
  for (unsigned i = 0; i < 4; i++) {
    if ((mask & (1 << i)) == 0)
      continue;
    auto component_ptr = ir.CreateGEP(array_type, array, {air.getInt(0), index, air.getInt(i)});
    value = ir.CreateInsertElement(value, ir.CreateLoad(ele_type, component_ptr), uint64_t(i));
  }
  return value;
};

llvm::Error
IOHelper::StoreAtVec4ArrayMasked(
    llvm::Value *array, llvm::Value *index, llvm::Value *maybe_vec4, uint32_t mask, uint32_t start_component
) {
  if (mask == 0b1111 && start_component == 0) {
    auto vec4 = ExtendToVec4(maybe_vec4);
    auto ptr = ir.CreateInBoundsGEP(
        llvm::cast<llvm::PointerType>(array->getType())->getNonOpaquePointerElementType(), array, {air.getInt(0), index}
    );
    ir.CreateStore(vec4, ptr);
    return llvm::Error::success();
  }
  auto *array_elem_ty = llvm::cast<llvm::PointerType>(array->getType())->getNonOpaquePointerElementType();
  if (auto *vec_ty = llvm::dyn_cast<llvm::FixedVectorType>(maybe_vec4->getType())) {
    unsigned vec_len = vec_ty->getNumElements();
    for (unsigned i = 0; i < 4; i++) {
      if ((mask & (1u << i)) == 0)
        continue;
      if (i < start_component || (i - start_component) >= vec_len)
        continue;
      auto component_ptr = ir.CreateGEP(array_elem_ty, array, {air.getInt(0), index, air.getInt(i)});
      ir.CreateStore(ir.CreateExtractElement(maybe_vec4, i - start_component), component_ptr);
    }
  } else {
    for (unsigned i = 0; i < 4; i++) {
      if ((mask & (1u << i)) == 0)
        continue;
      auto component_ptr = ir.CreateGEP(array_elem_ty, array, {air.getInt(0), index, air.getInt(i)});
      ir.CreateStore(maybe_vec4, component_ptr);
    }
  }
  return llvm::Error::success();
};

llvm::Error
IOHelper::InitializeInput(
    uint32_t with_fnarg_at, uint32_t to_reg, uint32_t mask, bool fix_w_component, uint32_t start_component
) {
  llvm::Value *arg = function->getArg(with_fnarg_at);

  auto ToInt32 = [this](llvm::Value *Value) -> llvm::Expected<llvm::Value *> {
    if (Value->getType()->getScalarType() == types._int)
      return Value;
    if (auto Vector = dyn_cast<llvm::FixedVectorType>(Value->getType())) {
      if (Vector->getScalarSizeInBits() == 32) {
        return ir.CreateBitCast(Value, air.getIntTy(Vector->getNumElements()));
      } else if (Vector->getScalarSizeInBits() == 16) {
        return ir.CreateZExt(
            ir.CreateBitCast(Value, llvm::FixedVectorType::get(ir.getInt16Ty(), Vector->getNumElements())),
            air.getIntTy(Vector->getNumElements())
        );
      }
    } else if (Value->getType()->getScalarType() == Value->getType()) {
      if (Value->getType()->getScalarSizeInBits() == 32) {
        return ir.CreateBitCast(Value, air.getIntTy());
      } else if (Value->getType()->getScalarSizeInBits() == 16) {
        return ir.CreateZExt(ir.CreateBitCast(Value, ir.getInt16Ty()), air.getIntTy());
      }
    }
    return llvm::make_error<UnsupportedFeature>("unhandled input type");
  };

  if (arg->getType()->getScalarType()->isIntegerTy()) {
    if (arg->getType()->getScalarType() == types._bool) {
      // front_facing
      return StoreAtVec4ArrayMasked(
          io.input.ptr_int4, air.getInt(to_reg), ir.CreateSExt(arg, types._int), mask, start_component
      );
    } else {
      auto Int32Value = ToInt32(arg);
      if (auto err = Int32Value.takeError())
        return err;
      return StoreAtVec4ArrayMasked(io.input.ptr_int4, air.getInt(to_reg), *Int32Value, mask, start_component);
    }
  } else if (arg->getType()->getScalarType()->isFloatTy()) {
    if (fix_w_component && isa<llvm::FixedVectorType>(arg->getType()) &&
        cast<llvm::FixedVectorType>(arg->getType())->getNumElements() == 4) {
      auto w_component = ir.CreateExtractElement(arg, 3);
      auto rcp_w = ir.CreateFDiv(air.getFloat(1.0f), w_component);
      if (auto *rcp_inst = llvm::dyn_cast<llvm::Instruction>(rcp_w)) {
        llvm::FastMathFlags fmf;
        fmf.setAllowReciprocal();
        fmf.setNoSignedZeros();
        fmf.setApproxFunc();
        rcp_inst->copyFastMathFlags(fmf);
      }
      arg = ir.CreateInsertElement(arg, rcp_w, 3);
    }
    return StoreAtVec4ArrayMasked(io.input.ptr_float4, air.getInt(to_reg), arg, mask, start_component);
  } else if (arg->getType()->getScalarType()->isHalfTy()) {
      auto Int32Value = ToInt32(arg);
      if (auto err = Int32Value.takeError())
        return err;
    return StoreAtVec4ArrayMasked(io.input.ptr_int4, air.getInt(to_reg), *Int32Value, mask, start_component);
  } else {
    return llvm::make_error<UnsupportedFeature>("TODO: unhandled input type? might be interpolant...");
  }
  // unreachable
  return llvm::Error::success();
};

llvm::Error
IOHelper::InitializeInterpolatedInput(
    uint32_t with_fnarg_at, uint32_t to_reg, uint32_t mask, air::Interpolation interpolation, uint32_t sampleidx_at,
    uint32_t start_component
) {
  llvm::Value *interpolant = function->getArg(with_fnarg_at);
  llvm::Value *interpolated_val = nullptr;
  switch (interpolation) {
  case air::Interpolation::center_perspective:
    interpolated_val = air.CreateInterpolateAtCenter(interpolant, true);
    break;
  case air::Interpolation::center_no_perspective:
    interpolated_val = air.CreateInterpolateAtCenter(interpolant, false);
    break;
  case air::Interpolation::centroid_perspective:
    interpolated_val = air.CreateInterpolateAtCentroid(interpolant, true);
    break;
  case air::Interpolation::centroid_no_perspective:
    interpolated_val = air.CreateInterpolateAtCentroid(interpolant, false);
    break;
  case air::Interpolation::sample_perspective:
    assert(~sampleidx_at);
    interpolated_val = air.CreateInterpolateAtSample(interpolant, function->getArg(sampleidx_at), true);
    break;
  case air::Interpolation::sample_no_perspective:
    assert(~sampleidx_at);
    interpolated_val = air.CreateInterpolateAtSample(interpolant, function->getArg(sampleidx_at), false);
    break;
  case air::Interpolation::flat:
    return llvm::make_error<UnsupportedFeature>("unexpected interpolant mode: flat");
  }
  return StoreAtVec4ArrayMasked(io.input.ptr_float4, air.getInt(to_reg), interpolated_val, mask, start_component);
}

llvm::Error
IOHelper::PullVertexInput(
    uint32_t vbuf_table_arg_index, uint32_t to_reg_unused, uint32_t mask, SM50_IA_INPUT_ELEMENT element_info,
    uint32_t slot_mask
) {
  pending_vertex_pulls.push_back({vbuf_table_arg_index, mask, element_info, slot_mask});
  return llvm::Error::success();
}

llvm::Error
IOHelper::FlushVertexPulls() {
  if (pending_vertex_pulls.empty())
    return llvm::Error::success();

  auto &builder = ir;
  auto pulls = std::move(pending_vertex_pulls);
  pending_vertex_pulls.clear();

  // Group vertex attribute pulls by (vbuf_table_arg_index, VB slot) so each VB slot
  // emits a single descriptor load and a single uniform `if (base != null)` branch.
  struct SlotKey {
    uint32_t table_arg;
    uint32_t slot;
    uint32_t slot_mask;
  };
  llvm::SmallVector<SlotKey, 8> slot_order;
  llvm::SmallVector<llvm::SmallVector<size_t, 8>, 8> slot_groups;

  for (size_t i = 0; i < pulls.size(); i++) {
    const auto &p = pulls[i];
    size_t group_idx = slot_order.size();
    for (size_t g = 0; g < slot_order.size(); g++) {
      if (slot_order[g].table_arg == p.vbuf_table_arg_index && slot_order[g].slot == p.element_info.slot) {
        group_idx = g;
        break;
      }
    }
    if (group_idx == slot_order.size()) {
      slot_order.push_back({p.vbuf_table_arg_index, p.element_info.slot, p.slot_mask});
      slot_groups.emplace_back();
    }
    slot_groups[group_idx].push_back(i);
  }

  air::VertexPuller puller(air, *function->getParent());

  for (size_t g = 0; g < slot_order.size(); g++) {
    const auto &key = slot_order[g];
    const auto &indices = slot_groups[g];

    if (!io.vertex_buffer_table) {
      io.vertex_buffer_table = builder.CreateBitCast(
          function->getArg(key.table_arg),
          types._dxmt_vertex_buffer_entry->getPointerTo((uint32_t)air::AddressSpace::constant)
      );
    }

    unsigned int shift = 32u - key.slot;
    unsigned int vertex_buffer_entry_index = key.slot ? __builtin_popcount((key.slot_mask << shift) >> shift) : 0;
    auto vertex_buffer_entry = builder.CreateLoad(
        types._dxmt_vertex_buffer_entry,
        builder.CreateConstGEP1_32(types._dxmt_vertex_buffer_entry, io.vertex_buffer_table, vertex_buffer_entry_index)
    );
    auto base_addr = builder.CreateExtractValue(vertex_buffer_entry, {0});
    auto stride = builder.CreateExtractValue(vertex_buffer_entry, {1});

    auto *entry_bb = builder.GetInsertBlock();
    auto *pull_bb = llvm::BasicBlock::Create(
        builder.getContext(), "vertex_pull_slot" + std::to_string(key.slot) + "_start", entry_bb->getParent()
    );
    auto *done_bb = llvm::BasicBlock::Create(
        builder.getContext(), "vertex_pull_slot" + std::to_string(key.slot) + "_done", entry_bb->getParent()
    );

    builder.CreateCondBr(builder.CreateIsNull(base_addr), done_bb, pull_bb);
    builder.SetInsertPoint(pull_bb);

    // Cache `stride * index` per (step_function, step_rate) within this VB slot.
    struct StepOffset {
      uint32_t step_function;
      uint32_t step_rate;
      llvm::Value *base_offset;
    };
    llvm::SmallVector<StepOffset, 2> step_offsets;
    auto get_base_offset = [&](const SM50_IA_INPUT_ELEMENT &elem) -> llvm::Value * {
      uint32_t sf = elem.step_function;
      uint32_t sr = sf ? elem.step_rate : 0u;
      for (const auto &so : step_offsets) {
        if (so.step_function == sf && so.step_rate == sr)
          return so.base_offset;
      }
      llvm::Value *index;
      if (sf) {
        if (sr) {
          index = builder.CreateAdd(
              io.base_instance_id, builder.CreateUDiv(io.instance_id, builder.getInt32(sr))
          );
        } else {
          // 0 takes special meaning: instance data should never be stepped at all
          index = io.base_instance_id;
        }
      } else {
        index = io.vertex_id_with_base;
      }
      llvm::Value *base_off = builder.CreateMul(stride, index);
      step_offsets.push_back({sf, sr, base_off});
      return base_off;
    };

    llvm::SmallVector<llvm::Value *, 8> pulled_values;
    pulled_values.reserve(indices.size());
    for (size_t idx : indices) {
      const auto &elem = pulls[idx].element_info;
      auto *base_off = get_base_offset(elem);
      auto *byte_offset =
          elem.aligned_byte_offset ? builder.CreateAdd(base_off, builder.getInt32(elem.aligned_byte_offset)) : base_off;
      pulled_values.push_back(puller.PullVec4Checked((air::MTLVertexFormat)elem.format, base_addr, byte_offset));
    }

    auto *pull_end_bb = builder.GetInsertBlock();
    builder.CreateBr(done_bb);
    builder.SetInsertPoint(done_bb);

    llvm::SmallVector<llvm::PHINode *, 8> phis;
    phis.reserve(indices.size());
    for (size_t j = 0; j < indices.size(); j++) {
      auto *val = pulled_values[j];
      auto *phi = builder.CreatePHI(val->getType(), 2);
      phi->addIncoming(llvm::ConstantAggregateZero::get(val->getType()), entry_bb);
      phi->addIncoming(val, pull_end_bb);
      phis.push_back(phi);
    }

    for (size_t j = 0; j < indices.size(); j++) {
      const auto &p = pulls[indices[j]];
      auto *phi = phis[j];
      if (phi->getType() == types._float4) {
        if (auto err = StoreAtVec4ArrayMasked(io.input.ptr_float4, builder.getInt32(p.element_info.reg), phi, p.mask))
          return err;
      } else if (phi->getType() == types._int4) {
        if (auto err = StoreAtVec4ArrayMasked(io.input.ptr_int4, builder.getInt32(p.element_info.reg), phi, p.mask))
          return err;
      } else {
        return llvm::make_error<UnsupportedFeature>("unexpected value type from vertex puller");
      }
    }
  }

  return llvm::Error::success();
}

llvm::Error
IOHelper::InitializeVertexIDInput(uint32_t to_reg, uint32_t mask) {
  return StoreAtVec4ArrayMasked(io.input.ptr_int4, air.getInt(to_reg), io.vertex_id, mask);
}

llvm::Error
IOHelper::InitializeInstanceIDInput(uint32_t to_reg, uint32_t mask) {
  return StoreAtVec4ArrayMasked(io.input.ptr_int4, air.getInt(to_reg), io.instance_id, mask);
}

llvm::Error
IOHelper::InitializeInputAttribute(shader::common::InputAttribute value, uint32_t from_fnarg_at) {
  auto arg = function->getArg(from_fnarg_at);
  switch (value) {
  case shader::common::InputAttribute::ThreadId:
    io.thread_id_arg = arg;
    break;
  case shader::common::InputAttribute::ThreadGroupId:
    io.thread_group_id_arg = arg;
    break;
  case shader::common::InputAttribute::ThreadIdInGroup:
    io.thread_id_in_group_arg = arg;
    break;
  case shader::common::InputAttribute::ThreadIdInGroupFlatten:
    io.thread_id_in_group_flat_arg = arg;
    break;
  case shader::common::InputAttribute::CoverageMask:
    io.coverage_mask_arg = arg;
    break;
  case shader::common::InputAttribute::SampleIndex:
    io.sample_index_arg = arg;
    break;
  default:
    return llvm::make_error<UnsupportedFeature>("unhandled input system value");
  }
  return llvm::Error::success();
}

llvm::Error
IOHelper::CreateDepthOutputRegister() {
  if (io.depth_output_reg != nullptr)
    return llvm::make_error<UnsupportedFeature>("oDepth is defined twice");
  io.depth_output_reg = ir.CreateAlloca(types._float);
  return llvm::Error::success();
}

llvm::Error
IOHelper::CreateStencilRefOutputRegister() {
  if (io.stencil_ref_reg != nullptr)
    return llvm::make_error<UnsupportedFeature>("oStencil is defined twice");
  io.stencil_ref_reg = ir.CreateAlloca(types._int);
  return llvm::Error::success();
}

llvm::Error
IOHelper::CreateCoverageMaskOutputRegister() {
  if (io.coverage_mask_reg != nullptr)
    return llvm::make_error<UnsupportedFeature>("oMask is defined twice");
  io.coverage_mask_reg = ir.CreateAlloca(types._int);
  return llvm::Error::success();
}

llvm::Value *
IOHelper::PopulateOutput(
    uint32_t from_reg, uint32_t mask, llvm::Value *StructRet, uint32_t to_element, uint32_t start_component
) {
  auto desired_type = function->getReturnType()->getStructElementType(to_element);
  auto value = ToDesiredTypeFromIntVec4(
      LoadFromArrayAt(io.output.ptr_int4, air.getInt(from_reg)), desired_type, mask, start_component
  );
  return ir.CreateInsertValue(StructRet, value, {to_element});
}

llvm::Value *
IOHelper::PopulateOutputFixUnorm(uint32_t from_reg, uint32_t mask, llvm::Value *StructRet, uint32_t to_element) {
  auto fvec4 = LoadFromArrayAt(io.output.ptr_float4, air.getInt(from_reg));
  auto fixed = ir.CreateFSub(fvec4, GetFloat4Splat(1.0f / 127500.0f) /* magic delta ?! */);
  return ir.CreateInsertValue(StructRet, fixed, {to_element});
}

llvm::Value *
IOHelper::PopulateOutputSanitizePosition(
    uint32_t from_reg, uint32_t mask, llvm::Value *StructRet, uint32_t to_element
) {
  auto fvec4 = LoadFromArrayAt(io.output.ptr_float4, air.getInt(from_reg));
  auto fixed = air.SanitizePosition(fvec4);
  return ir.CreateInsertValue(StructRet, fixed, {to_element});
}

llvm::Value *
IOHelper::PopulateOutputDepth(llvm::Value *StructRet, uint32_t to_element) {
  auto value = ir.CreateLoad(types._float, ir.CreateConstInBoundsGEP1_32(types._float, io.depth_output_reg, 0));
  return ir.CreateInsertValue(StructRet, value, {to_element});
}

llvm::Value *
IOHelper::PopulateOutputStencilRef(llvm::Value *StructRet, uint32_t to_element) {
  auto value = ir.CreateLoad(types._int, ir.CreateConstInBoundsGEP1_32(types._int, io.stencil_ref_reg, 0));
  return ir.CreateInsertValue(StructRet, value, {to_element});
}

llvm::Value *
IOHelper::PopulateOutputCoverageMask(llvm::Value *StructRet, uint32_t to_element, uint32_t sample_mask) {
  llvm::Value *value = ir.CreateLoad(types._int, ir.CreateConstInBoundsGEP1_32(types._int, io.coverage_mask_reg, 0));
  if (sample_mask != 0xffffffff)
    value = ir.CreateAnd(value, sample_mask);
  return ir.CreateInsertValue(StructRet, value, {to_element});
}

llvm::Value *
IOHelper::PopulateDefaultCoverageMask(llvm::Value *StructRet, uint32_t to_element, uint32_t sample_mask) {
  if (io.coverage_mask_reg)
    return StructRet;
  return ir.CreateInsertValue(StructRet, air.getInt(sample_mask), {to_element});
}

llvm::Value *
IOHelper::PopulateOutputStreamOutput(
    llvm::Value *StructRet, const SM50_SHADER_EMULATE_VERTEX_STREAM_OUTPUT_DATA *vertex_so,
    uint32_t base_vertex_arg_index, uint32_t vertex_id_arg_index, uint32_t stream_output_table_arg_index,
    uint32_t draw_arguments_arg_index
) {
  auto base_vertex = function->getArg(base_vertex_arg_index);
  auto vertex_id = function->getArg(vertex_id_arg_index);
  auto so_entries_type = types._dxmt_stream_output_buffer_entry;
  auto so_entries = ir.CreateBitCast(
      function->getArg(stream_output_table_arg_index),
      so_entries_type->getPointerTo((uint32_t)air::AddressSpace::constant)
  );
  llvm::Value *adjusted_vertex_id = nullptr;
  if (draw_arguments_arg_index != ~0u) {
    auto draw_args = ir.CreateLoad(
        types._dxmt_draw_indexed_arguments, function->getArg(draw_arguments_arg_index)
    );
    auto index_count = ir.CreateExtractValue(draw_args, 0);
    adjusted_vertex_id = ir.CreateAdd(ir.CreateMul(io.instance_id, index_count), vertex_id);
  } else {
    adjusted_vertex_id = ir.CreateSub(vertex_id, base_vertex);
  }
  auto output_regs = ir.CreateBitOrPointerCast(io.output.ptr_int4, llvm::PointerType::get(types._int, 0));
  for (unsigned slot = 0; slot < 4; slot++) {
    if (vertex_so->strides[slot] == 0)
      continue;
    bool has_elem = false;
    for (unsigned i = 0; i < vertex_so->num_elements; i++) {
      if (vertex_so->elements[i].reg_id != 0xffffffff && vertex_so->elements[i].output_slot == slot) {
        has_elem = true;
        break;
      }
    }
    if (!has_elem)
      continue;
    auto slot_entry =
        ir.CreateLoad(so_entries_type, ir.CreateConstInBoundsGEP1_32(so_entries_type, so_entries, slot));
    auto slot_ptr = ir.CreateExtractValue(slot_entry, {0});
    auto *null_ptr = llvm::ConstantPointerNull::get(llvm::cast<llvm::PointerType>(slot_ptr->getType()));
    auto *is_bound = ir.CreateICmpNE(slot_ptr, null_ptr);
    auto *write_bb = llvm::BasicBlock::Create(air.getContext(), "so_write_" + std::to_string(slot), function);
    auto *done_bb = llvm::BasicBlock::Create(air.getContext(), "so_done_" + std::to_string(slot), function);
    ir.CreateCondBr(is_bound, write_bb, done_bb);
    ir.SetInsertPoint(write_bb);
    for (unsigned i = 0; i < vertex_so->num_elements; i++) {
      auto &element = vertex_so->elements[i];
      if (element.reg_id == 0xffffffff || element.output_slot != slot)
        continue;
      auto ptr = ir.CreateConstGEP1_32(types._int, output_regs, (unsigned)(element.reg_id * 4 + element.component));
      auto target_offset = ir.CreateAdd(
          ir.CreateMul(adjusted_vertex_id, air.getInt(vertex_so->strides[slot])),
          air.getInt(element.offset)
      );
      auto target_ptr = ir.CreateGEP(types._int, slot_ptr, {ir.CreateLShr(target_offset, 2)});
      ir.CreateStore(ir.CreateLoad(types._int, ptr), target_ptr, true);
    }
    ir.CreateBr(done_bb);
    ir.SetInsertPoint(done_bb);
  }
  return StructRet;
}

void
IOHelper::PopulateMeshOutputRenderTargetArrayIndex(uint32_t from_reg, uint32_t mask, llvm::Value *primitive_id) {
  auto result = ToDesiredTypeFromIntVec4(LoadFromArrayAt(io.output.ptr_int4, air.getInt(from_reg)), types._int, mask);
  air.CreateSetMeshRenderTargetArrayIndex(primitive_id, result);
}

void
IOHelper::PopulateMeshOutputViewportArrayIndex(uint32_t from_reg, uint32_t mask, llvm::Value *primitive_id) {
  auto result = ToDesiredTypeFromIntVec4(LoadFromArrayAt(io.output.ptr_int4, air.getInt(from_reg)), types._int, mask);
  air.CreateSetMeshViewportArrayIndex(primitive_id, result);
}

void
IOHelper::PopulateMeshOutputPrimitiveID(uint32_t from_reg, uint32_t mask, llvm::Value *primitive_id) {
  auto result = ToDesiredTypeFromIntVec4(LoadFromArrayAt(io.output.ptr_int4, air.getInt(from_reg)), types._int, mask);
  air.CreateSetMeshPrimitiveID(primitive_id, result);
}

llvm::Value *
IOHelper::LoadMeshPrimitiveOutputValue(uint32_t from_reg, uint32_t mask) {
  return ToDesiredTypeFromIntVec4(LoadFromArrayAt(io.output.ptr_int4, air.getInt(from_reg)), types._int, mask);
}

void
IOHelper::PopulateMeshOutputPosition(uint32_t from_reg, uint32_t mask, llvm::Value *vertex_id) {
  auto result = LoadFromArrayAt(io.output.ptr_float4, air.getInt(from_reg));
  air.CreateSetMeshPosition(vertex_id, result);
}

void
IOHelper::PopulateMeshOutputVertexData(
    uint32_t from_reg, uint32_t mask, uint32_t idx, llvm::Value *vertex_id, air::MSLScalerOrVectorType desired_type,
    std::optional<air::MSLScalerOrVectorType> narrow_type, uint32_t narrow_start_component
) {
  const bool allow_narrow =
      function->getParent()->getModuleFlag("agx.allow_mismatched_component_counts") != nullptr;
  auto out_type = (allow_narrow && narrow_type.has_value()) ? narrow_type.value() : desired_type;
  uint32_t start_comp = (allow_narrow && narrow_type.has_value()) ? narrow_start_component : 0u;
  auto result = ToDesiredTypeFromIntVec4(
      LoadFromVec4ArrayMasked(io.output.ptr_int4, air.getInt(from_reg), mask),
      air::get_llvm_type(out_type, air.getContext()), mask, start_comp
  );
  air.CreateSetMeshVertexData(vertex_id, idx, result);
}

llvm::Error
Prologues::Run(IOHelper &IO) {
  for (auto &fn : functions) {
    if (auto err = fn(IO))
      return err;
  }
  return IO.FlushVertexPulls();
}

llvm::Expected<llvm::Value *>
Epilogues::Run(llvm::Type *TyRet, IOHelper &IO) {
  llvm::Value *ret = TyRet->isVoidTy() ? nullptr : llvm::ConstantAggregateZero::get(TyRet);
  for (auto &fn : functions) {
    auto next = fn(ret, IO);
    if (auto err = next.takeError())
      return err;
    ret = next.get();
  }
  return ret;
}

} // namespace dxmt::dxbc
