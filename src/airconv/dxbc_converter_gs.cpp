#include "air_signature.hpp"
#include "airconv_error.hpp"
#include "dxbc_converter.hpp"
#include "dxil_converter.hpp"
#include "nt/air_builder.hpp"
#include "llvm/IR/Constants.h"
#include "llvm/Support/Alignment.h"
#include "llvm/Support/AtomicOrdering.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/raw_ostream.h"
#include <cstdint>
#include <string>
#include <utility>

namespace dxmt::dxbc {

using namespace microsoft;

static void
compute_gs_output_metrics(
    const SM50ShaderInternal *pGeometryStage, uint32_t &max_v, uint32_t &max_p, uint32_t &v_bytes, uint32_t &p_bytes,
    uint8_t &out_topo
) {
  max_v = pGeometryStage->gs_max_vertex_output;
  max_p = 0;
  out_topo = 0;
  switch (pGeometryStage->gs_output_topology) {
  case microsoft::D3D10_SB_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP:
    max_p = max_v >= 3 ? (max_v - 2) : 0;
    out_topo = 3;
    break;
  case microsoft::D3D10_SB_PRIMITIVE_TOPOLOGY_LINESTRIP:
    max_p = max_v >= 2 ? (max_v - 1) : 0;
    out_topo = 2;
    break;
  case microsoft::D3D10_SB_PRIMITIVE_TOPOLOGY_POINTLIST:
    max_p = max_v;
    out_topo = 1;
    break;
  default:
    break;
  }
  v_bytes = (pGeometryStage->num_mesh_vertex_data + 1u) * 16u +
            (uint32_t)pGeometryStage->clip_distance_scalars.size() * 4u + (out_topo == 1 ? 4u : 0u);
  v_bytes = (v_bytes + 15u) & ~15u;
  if (v_bytes < 16u)
    v_bytes = 16u;
  // Exact per-primitive output cost: 4B index/header + 4B per primitive output attribute
  // (RenderTargetArrayIndex / ViewportArrayIndex / PrimitiveID).
  p_bytes = 4u + (uint32_t)pGeometryStage->mesh_primitive_outputs.size() * 4u;
}

static SM50_GS_WARP_CONFIG
compute_gs_warp_config_from_shaders(
    const SM50ShaderInternal *pVertexStage, const SM50ShaderInternal *pGeometryStage, bool is_strip,
    bool rasterization_disabled, uint32_t max_object_threads
) {
  uint32_t max_v = 0, max_p = 0, v_bytes = 16, p_bytes = 4;
  uint8_t out_topo = 0;
  compute_gs_output_metrics(pGeometryStage, max_v, max_p, v_bytes, p_bytes, out_topo);
  uint32_t vs_regs = pVertexStage ? pVertexStage->max_output_register : 1u;
  uint32_t inst_count = std::max(1u, pGeometryStage->gs_instance_count);
  return SM50ComputeGSWarpConfig(
      (uint32_t)pGeometryStage->gs_input_primitive, is_strip, vs_regs, max_v, max_p, v_bytes, p_bytes, inst_count,
      rasterization_disabled, max_object_threads
  );
}

uint32_t
compute_gs_mesh_tg_size(const SM50ShaderInternal *pGeometryStage, bool is_strip, bool rasterization_disabled) {
  auto cfg = compute_gs_warp_config_from_shaders(nullptr, pGeometryStage, is_strip, rasterization_disabled, 0u);
  return cfg.mesh_tg_size ? cfg.mesh_tg_size : 1u;
}

void
fill_gs_reflection(const SM50ShaderInternal *pGeometryStage, MTL_GEOMETRY_SHADER_REFLECTION &refl) {
  uint32_t max_v = 0, max_p = 0, v_bytes = 16, p_bytes = 4;
  uint8_t out_topo = 0;
  compute_gs_output_metrics(pGeometryStage, max_v, max_p, v_bytes, p_bytes, out_topo);
  refl.Primitive = pGeometryStage->gs_input_primitive;
  refl.MaxVertexOutput = (uint16_t)std::min(max_v, 65535u);
  refl.MaxPrimitiveOutput = (uint16_t)std::min(max_p, 65535u);
  refl.VertexOutputBytes = (uint16_t)std::min(v_bytes, 65535u);
  refl.PrimitiveOutputBytes = (uint16_t)std::min(p_bytes, 65535u);
  refl.InstanceCount = (uint8_t)std::min(std::max(1u, pGeometryStage->gs_instance_count), 255u);
  refl.OutputTopology = out_topo;
  refl.Reserved = 0;
  refl.MeshThreadsList = (uint8_t)compute_gs_mesh_tg_size(pGeometryStage, false, false);
  refl.MeshThreadsStrip = (uint8_t)compute_gs_mesh_tg_size(pGeometryStage, true, false);
  refl.MeshThreadsNoRastList = (uint8_t)compute_gs_mesh_tg_size(pGeometryStage, false, true);
  refl.MeshThreadsNoRastStrip = (uint8_t)compute_gs_mesh_tg_size(pGeometryStage, true, true);
}

llvm::Error
convert_dxbc_geometry_shader(
    SM50ShaderInternal *pShaderInternal, const char *name, SM50ShaderInternal *pVertexStage, llvm::LLVMContext &context,
    llvm::Module &module, SM50_SHADER_COMPILATION_ARGUMENT_DATA *pArgs
) {
  auto func_signature = pShaderInternal->func_signature; // copy
  auto shader_info = &(pShaderInternal->shader_info);

  bool is_strip = false;
  bool rasterization_disabled = false;
  uint32_t mesh_tg_size = 1;
  uint32_t max_object_threads = 0;

  uint32_t max_output_register = pShaderInternal->max_output_register;
  SM50_SHADER_PSO_GEOMETRY_SHADER_DATA *pso_data = nullptr;
  if (args_get_data<SM50_SHADER_PSO_GEOMETRY_SHADER, SM50_SHADER_PSO_GEOMETRY_SHADER_DATA>(pArgs, &pso_data)) {
    is_strip = pso_data->strip_topology;
    rasterization_disabled = pso_data->rasterization_disabled;
    if (pso_data->mesh_tg_size > 1)
      mesh_tg_size = pso_data->mesh_tg_size;
    max_object_threads = pso_data->max_object_threads;
  }
  const bool multi_thread = (mesh_tg_size > 1);
  const auto warp_cfg = compute_gs_warp_config_from_shaders(
      pVertexStage, pShaderInternal, is_strip, rasterization_disabled, max_object_threads
  );
  SM50_SHADER_EMULATE_VERTEX_STREAM_OUTPUT_DATA *gs_so = nullptr;
  args_get_data<SM50_SHADER_EMULATE_VERTEX_STREAM_OUTPUT, SM50_SHADER_EMULATE_VERTEX_STREAM_OUTPUT_DATA>(
      pArgs, &gs_so
  );
  SM50_SHADER_METAL_VERSION metal_version = SM50_SHADER_METAL_310;
  SM50_SHADER_FLAG shader_flags = {};
  SM50_SHADER_COMMON_DATA *sm50_common = nullptr;
  if (args_get_data<SM50_SHADER_COMMON, SM50_SHADER_COMMON_DATA>(pArgs, &sm50_common)) {
    metal_version = sm50_common->metal_version;
    shader_flags = sm50_common->flags;
  }
  SM50_SHADER_ROOT_SIGNATURE_DATA *rootsig = nullptr;
  args_get_data<SM50_SHADER_ROOT_SIGNATURE, SM50_SHADER_ROOT_SIGNATURE_DATA>(pArgs, &rootsig);

  Prologues prologue;
  Epilogues epilogue;

  io_binding_map resource_map;
  air::AirType types(context);

  {
    SignatureContext sig_ctx(prologue, epilogue, func_signature, resource_map);
    for (auto &p : pShaderInternal->signature_handlers) {
      p(sig_ctx);
    }
  }
  auto& gs_output_handlers = pShaderInternal->mesh_output_handlers;

  auto binding_map = rootsig ? setup_binding_rootsig(
                                   shader_info, func_signature, module, D3D10_SB_GEOMETRY_SHADER, rootsig->bytecode,
                                   rootsig->bytecode_length
                               )
                             : setup_binding_table2(shader_info, func_signature, module);

  const bool no_rast_so = (gs_so != nullptr && rasterization_disabled);
  if (no_rast_so) {
    func_signature.ClearMeshOutputs();
  }

  auto gs_output_topology = pShaderInternal->gs_output_topology;
  int32_t max_vertex_out = pShaderInternal->gs_max_vertex_output;
  air::MeshOutputTopology topology = air::MeshOutputTopology::Point;
  switch (gs_output_topology) {
  case microsoft::D3D10_SB_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP:
    topology = air::MeshOutputTopology::Triangle;
    break;
  case microsoft::D3D10_SB_PRIMITIVE_TOPOLOGY_LINESTRIP:
    topology = air::MeshOutputTopology::Line;
    break;
  case microsoft::D3D10_SB_PRIMITIVE_TOPOLOGY_POINTLIST:
    if (!no_rast_so)
      func_signature.DefineMeshVertexOutput(air::OutputPointSize{});
    break;
  default:
    return llvm::make_error<UnsupportedFeature>("unsupported geometry shader output topology");
  }

  uint32_t max_p_per_invoc = (uint32_t)max_vertex_out;
  if (topology == air::MeshOutputTopology::Triangle)
    max_p_per_invoc = max_vertex_out >= 3 ? (uint32_t)(max_vertex_out - 2) : 0u;
  else if (topology == air::MeshOutputTopology::Line)
    max_p_per_invoc = max_vertex_out >= 2 ? (uint32_t)(max_vertex_out - 1) : 0u;

  uint32_t payload_idx = func_signature.DefineInput(air::InputPayload{.size = warp_cfg.payload_bytes});
  uint32_t mesh_idx = ~0u;
  if (no_rast_so) {
    mesh_idx = func_signature.DefineInput(air::InputMesh{1u, 1u, topology});
  } else if (multi_thread) {
    mesh_idx = func_signature.DefineInput(
        air::InputMesh{mesh_tg_size * (uint32_t)max_vertex_out, mesh_tg_size * max_p_per_invoc, topology}
    );
  } else {
    // it's intended to declare a bit more max primitive count
    mesh_idx = func_signature.DefineInput(air::InputMesh{(uint32_t)max_vertex_out, (uint32_t)max_vertex_out, topology});
  }
  func_signature.UseMaxWorkgroupSize(mesh_tg_size);
  uint32_t tg_in_grid_idx = func_signature.DefineInput(air::InputThreadgroupPositionInGrid{});
  uint32_t tid_in_tg_idx = ~0u;
  if (multi_thread) {
    tid_in_tg_idx = func_signature.DefineInput(air::InputThreadPositionInThreadgroup{});
  }
  uint32_t so_table = ~0u;
  if (gs_so) {
    so_table = func_signature.DefineInput(air::ArgumentBindingBuffer{
      .buffer_size = {},
      .location_index = SM50_BINDING_INDEX_STREAM_OUTPUT0,
      .array_size = 0,
      .memory_access = air::MemoryAccess::read,
      .address_space = air::AddressSpace::constant,
      .type = air::MSLUint{},
      .arg_name = "stream_outputs",
      .raster_order_group = {}
    });
  }

  if (!no_rast_so && pShaderInternal->clip_distance_scalars.size() > 0) {
    func_signature.DefineMeshVertexOutput(
        air::OutputClipDistance{.count = pShaderInternal->clip_distance_scalars.size()}
    );
  }

  auto [function, function_metadata] = func_signature.CreateFunction(name, context, module, 0, false);

  auto entry_bb = llvm::BasicBlock::Create(context, "entry", function);
  auto active_ = llvm::BasicBlock::Create(context, "active", function);
  auto epilogue_bb = llvm::BasicBlock::Create(context, "epilogue", function);
  llvm::IRBuilder<> builder(entry_bb);
  llvm::raw_null_ostream nulldbg{};
  llvm::air::AIRBuilder air(
      {
          .sampleNaNToZero = bool(shader_flags & SM50_SHADER_FLAG_SAMPLE_NAN_TO_ZERO),
          .defuseFma = bool(shader_flags & SM50_SHADER_FLAG_DEFUSE_FMA),
      },
      builder, nulldbg
  );
  setup_metal_version(module, metal_version);

  const uint32_t warp_primitive_count = warp_cfg.warp_primitive_count;
  const uint32_t vertex_per_primitive = warp_cfg.vertex_per_primitive;
  auto tg_position_in_grid = function->getArg(tg_in_grid_idx);
  auto const zero_const = builder.getInt32(0);
  auto const one_const = builder.getInt32(1);
  auto const two_const = builder.getInt32(2);

  llvm::Value *tid_in_tg = zero_const;
  llvm::Value *linear_invoc_id = nullptr;
  llvm::Value *primitive_id_in_warp = nullptr;
  const uint32_t inst_count = std::max(1u, pShaderInternal->gs_instance_count);
  const uint32_t total_invocations = warp_primitive_count * inst_count;
  if (multi_thread) {
    tid_in_tg = builder.CreateExtractElement(function->getArg(tid_in_tg_idx), (uint32_t)0);
    auto tg_x = builder.CreateExtractElement(tg_position_in_grid, (uint32_t)0);
    linear_invoc_id = builder.CreateAdd(builder.CreateMul(tg_x, builder.getInt32(mesh_tg_size)), tid_in_tg);
    if (inst_count == 1) {
      primitive_id_in_warp = linear_invoc_id;
      resource_map.gs_instance_id = zero_const;
    } else {
      primitive_id_in_warp = builder.CreateUDiv(linear_invoc_id, builder.getInt32(inst_count));
      resource_map.gs_instance_id = builder.CreateURem(linear_invoc_id, builder.getInt32(inst_count));
    }
  } else {
    primitive_id_in_warp = builder.CreateExtractElement(tg_position_in_grid, (uint32_t)0);
    resource_map.gs_instance_id = builder.CreateExtractElement(tg_position_in_grid, (uint32_t)1);
  }

  auto next_write_vertex = builder.CreateAlloca(types._int, nullptr, "next_write_vertex");
  builder.CreateStore(zero_const, next_write_vertex);
  auto vertex_offset = builder.CreateAlloca(types._int, nullptr, "vertex_offset");
  builder.CreateStore(zero_const, vertex_offset);
  auto primitive_count = builder.CreateAlloca(types._int, nullptr, "primitive_count");
  builder.CreateStore(zero_const, primitive_count);

  llvm::Value *mt_vertex_base = nullptr;
  const bool mt_desc_use_u8 = (max_vertex_out <= 128);
  llvm::Type *mt_desc_elem_ty = mt_desc_use_u8 ? (llvm::Type *)builder.getInt8Ty() : (llvm::Type *)builder.getInt16Ty();
  llvm::ArrayType *mt_prim_desc_arr_ty = nullptr;
  llvm::AllocaInst *mt_prim_desc_arr = nullptr;
  struct MTPrimOutputState {
    SM50ShaderInternal::MeshPrimitiveOutput info;
    llvm::Type *elem_ty = nullptr;
    llvm::ArrayType *arr_ty = nullptr;
    llvm::AllocaInst *prev0 = nullptr;
    llvm::AllocaInst *prev1 = nullptr;
    llvm::AllocaInst *arr = nullptr;
  };
  std::vector<MTPrimOutputState> mt_prim_outputs;
  if (multi_thread && !(gs_so && rasterization_disabled)) {
    mt_vertex_base = builder.CreateMul(tid_in_tg, builder.getInt32((uint32_t)max_vertex_out));
    mt_prim_desc_arr_ty = llvm::ArrayType::get(mt_desc_elem_ty, std::max(1u, max_p_per_invoc));
    if (topology != air::MeshOutputTopology::Point) {
      mt_prim_desc_arr = builder.CreateAlloca(mt_prim_desc_arr_ty, nullptr, "gs_mt_prim_desc");
    }
    for (const auto &po : pShaderInternal->mesh_primitive_outputs) {
      MTPrimOutputState st;
      st.info = po;
      // RenderTargetArrayIndex / ViewportArrayIndex fit in u16 (D3D11 max 2048 / 16); keep PrimitiveID u32.
      st.elem_ty = (po.kind == SM50ShaderInternal::MeshPrimitiveOutput::PrimitiveID)
                       ? (llvm::Type *)types._int
                       : (llvm::Type *)builder.getInt16Ty();
      st.arr_ty = llvm::ArrayType::get(st.elem_ty, std::max(1u, max_p_per_invoc));
      if (topology == air::MeshOutputTopology::Triangle || topology == air::MeshOutputTopology::Line) {
        st.prev0 = builder.CreateAlloca(types._int, nullptr, "gs_mt_po_prev0");
        builder.CreateStore(zero_const, st.prev0);
      }
      if (topology == air::MeshOutputTopology::Triangle) {
        st.prev1 = builder.CreateAlloca(types._int, nullptr, "gs_mt_po_prev1");
        builder.CreateStore(zero_const, st.prev1);
      }
      st.arr = builder.CreateAlloca(st.arr_ty, nullptr, "gs_mt_po_arr");
      mt_prim_outputs.push_back(st);
    }
  }

  auto *so_vertex_ty = llvm::ArrayType::get(types._int4, std::max(1u, max_output_register));
  llvm::AllocaInst *so_emit_count = nullptr;
  llvm::AllocaInst *so_prev0 = nullptr;
  llvm::AllocaInst *so_prev1 = nullptr;
  if (gs_so) {
    so_emit_count = builder.CreateAlloca(types._int, nullptr, "so_emit_count");
    builder.CreateStore(zero_const, so_emit_count);
    if (topology == air::MeshOutputTopology::Line || topology == air::MeshOutputTopology::Triangle) {
      so_prev0 = builder.CreateAlloca(so_vertex_ty, nullptr, "so_prev0");
    }
    if (topology == air::MeshOutputTopology::Triangle) {
      so_prev1 = builder.CreateAlloca(so_vertex_ty, nullptr, "so_prev1");
    }
  }
  llvm::Value *invocation_id = nullptr;

  auto copy_regs = [&](llvm::Value *dst_ptr, llvm::Value *src_ptr) {
    for (unsigned r = 0; r < max_output_register; r++) {
      auto *s = builder.CreateConstGEP2_32(so_vertex_ty, src_ptr, 0, r);
      auto *d = builder.CreateConstGEP2_32(so_vertex_ty, dst_ptr, 0, r);
      builder.CreateStore(builder.CreateLoad(types._int4, s), d);
    }
  };

  auto emit_so_vertex = [&](llvm::Value *so_vertex_idx, llvm::Value *src_ptr_int4) {
    auto so_entries_type = types._dxmt_stream_output_buffer_entry;
    auto so_entries = builder.CreateBitCast(
        function->getArg(so_table), so_entries_type->getPointerTo((uint32_t)air::AddressSpace::constant));
    auto output_regs = builder.CreateBitOrPointerCast(
        src_ptr_int4, llvm::PointerType::get(types._int, 0));
    for (unsigned slot = 0; slot < 4; slot++) {
      if (gs_so->strides[slot] == 0)
        continue;
      bool has_elem = false;
      for (unsigned i = 0; i < gs_so->num_elements; i++) {
        if (gs_so->elements[i].reg_id != 0xffffffff && gs_so->elements[i].output_slot == slot) {
          has_elem = true;
          break;
        }
      }
      if (!has_elem)
        continue;
      auto slot_entry = builder.CreateLoad(
          so_entries_type, builder.CreateConstInBoundsGEP1_32(so_entries_type, so_entries, slot));
      auto slot_ptr = builder.CreateExtractValue(slot_entry, {0});
      auto *null_ptr = llvm::ConstantPointerNull::get(llvm::cast<llvm::PointerType>(slot_ptr->getType()));
      auto *is_bound = builder.CreateICmpNE(slot_ptr, null_ptr);
      auto *write_bb = llvm::BasicBlock::Create(context, "gs_so_write_" + std::to_string(slot), function);
      auto *done_bb = llvm::BasicBlock::Create(context, "gs_so_done_" + std::to_string(slot), function);
      builder.CreateCondBr(is_bound, write_bb, done_bb);
      builder.SetInsertPoint(write_bb);
      for (unsigned i = 0; i < gs_so->num_elements; i++) {
        auto &element = gs_so->elements[i];
        if (element.reg_id == 0xffffffff || element.output_slot != slot)
          continue;
        if (element.reg_id >= max_output_register)
          continue;
        auto *ptr = builder.CreateConstGEP1_32(
            types._int, output_regs, (unsigned)(element.reg_id * 4 + element.component));
        auto *target_offset = builder.CreateAdd(
            builder.CreateMul(so_vertex_idx, builder.getInt32(gs_so->strides[slot])),
            builder.getInt32(element.offset));
        auto *target_ptr = builder.CreateGEP(
            types._int, slot_ptr, {builder.CreateLShr(target_offset, 2)});
        builder.CreateStore(builder.CreateLoad(types._int, ptr), target_ptr, true);
      }
      builder.CreateBr(done_bb);
      builder.SetInsertPoint(done_bb);
    }
  };

  auto mesh_ptr = function->getArg(mesh_idx);

  resource_map.mesh = mesh_ptr;

  auto emit_clip_distances = [&](llvm::Value *vertex) {
    for (auto x : llvm::enumerate(pShaderInternal->clip_distance_scalars)) {
      if (x.value().reg >= max_output_register)
        continue;
      auto src_ptr = builder.CreateGEP(
          llvm::ArrayType::get(types._float4, max_output_register), resource_map.output.ptr_float4,
          {builder.getInt32(0), builder.getInt32(x.value().reg), builder.getInt32(x.value().component)}
      );
      air.CreateSetMeshClipDistance(vertex, builder.getInt32(x.index()), builder.CreateLoad(types._float, src_ptr));
    }
  };

  auto &gs_vertex_output_handlers = pShaderInternal->mesh_vertex_output_handlers;
  IOHelper io(air, function, types, resource_map);

  if (topology == air::MeshOutputTopology::Triangle) {
    resource_map.call_emit = [&]() {
      auto current_write_vertex = builder.CreateLoad(types._int, next_write_vertex);
      auto current_vertex_offset = builder.CreateLoad(types._int, vertex_offset);
      auto current_vertex_with_offset = builder.CreateAdd(current_vertex_offset, current_write_vertex);

      if (gs_so) {
        auto *so_tri_bb = llvm::BasicBlock::Create(context, "gs_so_tri", function);
        auto *so_tri_done_bb = llvm::BasicBlock::Create(context, "gs_so_tri_done", function);
        auto *has_tri = builder.CreateICmpUGE(current_write_vertex, two_const);
        builder.CreateCondBr(has_tri, so_tri_bb, so_tri_done_bb);
        builder.SetInsertPoint(so_tri_bb);
        auto *cur_emit_cnt = builder.CreateLoad(types._int, so_emit_count);
        uint32_t max_so_verts = max_vertex_out > 2 ? (uint32_t)(3 * (max_vertex_out - 2)) : 0u;
        auto *base_idx = builder.CreateAdd(
            builder.CreateMul(invocation_id, builder.getInt32(max_so_verts)),
            cur_emit_cnt);
        auto *odd_vtx = builder.CreateICmpNE(builder.CreateAnd(current_write_vertex, one_const), zero_const);
        auto *even_bb = llvm::BasicBlock::Create(context, "gs_so_tri_even", function);
        auto *odd_bb = llvm::BasicBlock::Create(context, "gs_so_tri_odd", function);
        auto *tri_merge_bb = llvm::BasicBlock::Create(context, "gs_so_tri_merge", function);
        builder.CreateCondBr(odd_vtx, odd_bb, even_bb);
        builder.SetInsertPoint(even_bb);
        emit_so_vertex(base_idx, so_prev0);
        emit_so_vertex(builder.CreateAdd(base_idx, one_const), so_prev1);
        emit_so_vertex(builder.CreateAdd(base_idx, two_const), resource_map.output.ptr_int4);
        builder.CreateBr(tri_merge_bb);
        builder.SetInsertPoint(odd_bb);
        emit_so_vertex(base_idx, so_prev0);
        emit_so_vertex(builder.CreateAdd(base_idx, one_const), resource_map.output.ptr_int4);
        emit_so_vertex(builder.CreateAdd(base_idx, two_const), so_prev1);
        builder.CreateBr(tri_merge_bb);
        builder.SetInsertPoint(tri_merge_bb);
        builder.CreateStore(builder.CreateAdd(cur_emit_cnt, builder.getInt32(3)), so_emit_count);
        builder.CreateBr(so_tri_done_bb);
        builder.SetInsertPoint(so_tri_done_bb);
        copy_regs(so_prev0, so_prev1);
        copy_regs(so_prev1, resource_map.output.ptr_int4);
      }

      if (!(gs_so && rasterization_disabled)) {
        if (multi_thread) {
          auto *vtx_bb = llvm::BasicBlock::Create(context, "gs_mt_vtx", function);
          auto *vtx_done_bb = llvm::BasicBlock::Create(context, "gs_mt_vtx_done", function);
          builder.CreateCondBr(
              builder.CreateICmpULT(current_vertex_with_offset, builder.getInt32((uint32_t)max_vertex_out)),
              vtx_bb, vtx_done_bb
          );
          builder.SetInsertPoint(vtx_bb);
          auto *mesh_vtx = builder.CreateAdd(mt_vertex_base, current_vertex_with_offset);
          MeshOutputContext gs_out_ctx{mesh_vtx, zero_const};
          for (auto &h : gs_vertex_output_handlers) {
            h(gs_out_ctx, io);
          }
          emit_clip_distances(mesh_vtx);
          builder.CreateBr(vtx_done_bb);
          builder.SetInsertPoint(vtx_done_bb);

          auto *prim_bb = llvm::BasicBlock::Create(context, "gs_mt_tri_prim", function);
          auto *prim_done_bb = llvm::BasicBlock::Create(context, "gs_mt_tri_prim_done", function);
          auto *cur_prim_cnt = builder.CreateLoad(types._int, primitive_count);
          auto *emit_prim = builder.CreateAnd(
              builder.CreateAnd(
                  builder.CreateICmpUGE(current_write_vertex, two_const),
                  builder.CreateICmpULT(current_vertex_with_offset, builder.getInt32((uint32_t)max_vertex_out))
              ),
              builder.CreateICmpULT(cur_prim_cnt, builder.getInt32(max_p_per_invoc))
          );
          builder.CreateCondBr(emit_prim, prim_bb, prim_done_bb);
          builder.SetInsertPoint(prim_bb);
          auto *v_start = builder.CreateSub(current_vertex_with_offset, two_const);
          auto *odd_flag = builder.CreateShl(
              builder.CreateAnd(current_write_vertex, one_const), builder.getInt32(mt_desc_use_u8 ? 7 : 8)
          );
          auto *desc_val = builder.CreateTrunc(builder.CreateOr(v_start, odd_flag), mt_desc_elem_ty);
          builder.CreateStore(
              desc_val, builder.CreateGEP(mt_prim_desc_arr_ty, mt_prim_desc_arr, {zero_const, cur_prim_cnt})
          );
          for (auto &st : mt_prim_outputs) {
            llvm::Value *po_val = builder.CreateLoad(types._int, st.prev0);
            if (st.elem_ty != types._int)
              po_val = builder.CreateTrunc(po_val, st.elem_ty);
            builder.CreateStore(
                po_val, builder.CreateGEP(st.arr_ty, st.arr, {zero_const, cur_prim_cnt})
            );
          }
          builder.CreateStore(builder.CreateAdd(cur_prim_cnt, one_const), primitive_count);
          builder.CreateBr(prim_done_bb);
          builder.SetInsertPoint(prim_done_bb);

          for (auto &st : mt_prim_outputs) {
            builder.CreateStore(builder.CreateLoad(types._int, st.prev1), st.prev0);
            builder.CreateStore(io.LoadMeshPrimitiveOutputValue(st.info.reg, st.info.mask), st.prev1);
          }
        } else {
          auto current_primitive_count = builder.CreateLoad(types._int, primitive_count);
          auto current_primitive_idx = builder.CreateAdd(current_primitive_count, current_write_vertex);
          auto even_winding = builder.CreateZExt(
              builder.CreateICmpEQ(zero_const, builder.CreateAnd(current_write_vertex, one_const)), types._int
          );

          MeshOutputContext gs_out_ctx{current_vertex_with_offset, current_primitive_idx};
          for (auto &h : gs_output_handlers) {
            h(gs_out_ctx, io);
          }
          emit_clip_distances(current_vertex_with_offset);

          auto triple_primitive_idx = builder.CreateMul(current_primitive_idx, builder.getInt32(3));
          air.CreateSetMeshIndex(
              builder.CreateAdd(triple_primitive_idx, zero_const), current_vertex_with_offset
          );
          air.CreateSetMeshIndex(
              builder.CreateAdd(triple_primitive_idx, one_const),
              builder.CreateSub(builder.CreateAdd(current_vertex_with_offset, two_const), even_winding)
          );
          air.CreateSetMeshIndex(
              builder.CreateAdd(triple_primitive_idx, two_const),
              builder.CreateAdd(builder.CreateAdd(current_vertex_with_offset, one_const), even_winding)
          );
        }
      }

      builder.CreateStore(builder.CreateAdd(one_const, current_write_vertex), next_write_vertex);
    };
    resource_map.call_cut = [&]() {
      auto current_write_vertex = builder.CreateLoad(types._int, next_write_vertex);
      builder.CreateStore(zero_const, next_write_vertex);

      auto has_valid_primitive = builder.CreateICmpUGT(current_write_vertex, builder.getInt32(2));
      auto add_vertex_count = builder.CreateSelect(has_valid_primitive, current_write_vertex, zero_const);
      builder.CreateStore(
          builder.CreateAdd(builder.CreateLoad(types._int, vertex_offset), add_vertex_count), vertex_offset
      );
      if (!multi_thread) {
        auto add_primitive_count = builder.CreateSelect(
            has_valid_primitive, builder.CreateSub(current_write_vertex, builder.getInt32(2)), zero_const
        );
        builder.CreateStore(
            builder.CreateAdd(builder.CreateLoad(types._int, primitive_count), add_primitive_count), primitive_count
        );
      }
    };
  } else if (topology == air::MeshOutputTopology::Line) {
    resource_map.call_emit = [&]() {
      auto current_write_vertex = builder.CreateLoad(types._int, next_write_vertex);
      builder.CreateStore(builder.CreateAdd(one_const, current_write_vertex), next_write_vertex);

      auto current_vertex_offset = builder.CreateLoad(types._int, vertex_offset);
      auto current_vertex_with_offset = builder.CreateAdd(current_vertex_offset, current_write_vertex);

      if (gs_so) {
        auto *so_line_bb = llvm::BasicBlock::Create(context, "gs_so_line", function);
        auto *so_line_done_bb = llvm::BasicBlock::Create(context, "gs_so_line_done", function);
        auto *has_line = builder.CreateICmpUGE(current_write_vertex, one_const);
        builder.CreateCondBr(has_line, so_line_bb, so_line_done_bb);
        builder.SetInsertPoint(so_line_bb);
        auto *cur_emit_cnt = builder.CreateLoad(types._int, so_emit_count);
        uint32_t max_so_verts = max_vertex_out > 1 ? (uint32_t)(2 * (max_vertex_out - 1)) : 0u;
        auto *base_idx = builder.CreateAdd(
            builder.CreateMul(invocation_id, builder.getInt32(max_so_verts)),
            cur_emit_cnt);
        emit_so_vertex(base_idx, so_prev0);
        emit_so_vertex(builder.CreateAdd(base_idx, one_const), resource_map.output.ptr_int4);
        builder.CreateStore(builder.CreateAdd(cur_emit_cnt, two_const), so_emit_count);
        builder.CreateBr(so_line_done_bb);
        builder.SetInsertPoint(so_line_done_bb);
        copy_regs(so_prev0, resource_map.output.ptr_int4);
      }

      if (!(gs_so && rasterization_disabled)) {
        if (multi_thread) {
          auto *vtx_bb = llvm::BasicBlock::Create(context, "gs_mt_lvtx", function);
          auto *vtx_done_bb = llvm::BasicBlock::Create(context, "gs_mt_lvtx_done", function);
          builder.CreateCondBr(
              builder.CreateICmpULT(current_vertex_with_offset, builder.getInt32((uint32_t)max_vertex_out)),
              vtx_bb, vtx_done_bb
          );
          builder.SetInsertPoint(vtx_bb);
          auto *mesh_vtx = builder.CreateAdd(mt_vertex_base, current_vertex_with_offset);
          MeshOutputContext gs_out_ctx{mesh_vtx, zero_const};
          for (auto &h : gs_vertex_output_handlers) {
            h(gs_out_ctx, io);
          }
          emit_clip_distances(mesh_vtx);
          builder.CreateBr(vtx_done_bb);
          builder.SetInsertPoint(vtx_done_bb);

          auto *prim_bb = llvm::BasicBlock::Create(context, "gs_mt_line_prim", function);
          auto *prim_done_bb = llvm::BasicBlock::Create(context, "gs_mt_line_prim_done", function);
          auto *cur_prim_cnt = builder.CreateLoad(types._int, primitive_count);
          auto *emit_prim = builder.CreateAnd(
              builder.CreateAnd(
                  builder.CreateICmpUGE(current_write_vertex, one_const),
                  builder.CreateICmpULT(current_vertex_with_offset, builder.getInt32((uint32_t)max_vertex_out))
              ),
              builder.CreateICmpULT(cur_prim_cnt, builder.getInt32(max_p_per_invoc))
          );
          builder.CreateCondBr(emit_prim, prim_bb, prim_done_bb);
          builder.SetInsertPoint(prim_bb);
          auto *v_start = builder.CreateSub(current_vertex_with_offset, one_const);
          builder.CreateStore(
              builder.CreateTrunc(v_start, mt_desc_elem_ty),
              builder.CreateGEP(mt_prim_desc_arr_ty, mt_prim_desc_arr, {zero_const, cur_prim_cnt})
          );
          for (auto &st : mt_prim_outputs) {
            llvm::Value *po_val = builder.CreateLoad(types._int, st.prev0);
            if (st.elem_ty != types._int)
              po_val = builder.CreateTrunc(po_val, st.elem_ty);
            builder.CreateStore(
                po_val, builder.CreateGEP(st.arr_ty, st.arr, {zero_const, cur_prim_cnt})
            );
          }
          builder.CreateStore(builder.CreateAdd(cur_prim_cnt, one_const), primitive_count);
          builder.CreateBr(prim_done_bb);
          builder.SetInsertPoint(prim_done_bb);

          for (auto &st : mt_prim_outputs) {
            builder.CreateStore(io.LoadMeshPrimitiveOutputValue(st.info.reg, st.info.mask), st.prev0);
          }
        } else {
          auto current_primitive_count = builder.CreateLoad(types._int, primitive_count);
          auto current_primitive_idx = builder.CreateAdd(current_primitive_count, current_write_vertex);

          MeshOutputContext gs_out_ctx{current_vertex_with_offset, current_primitive_idx};
          for (auto &h : gs_output_handlers) {
            h(gs_out_ctx, io);
          }
          emit_clip_distances(current_vertex_with_offset);

          auto double_primitive_idx = builder.CreateMul(current_primitive_idx, builder.getInt32(2));
          air.CreateSetMeshIndex(
              builder.CreateAdd(double_primitive_idx, zero_const), current_vertex_with_offset
          );
          air.CreateSetMeshIndex(
              builder.CreateAdd(double_primitive_idx, one_const),
              builder.CreateAdd(current_vertex_with_offset, one_const)
          );
        }
      }
    };
    resource_map.call_cut = [&]() {
      auto current_write_vertex = builder.CreateLoad(types._int, next_write_vertex);
      builder.CreateStore(zero_const, next_write_vertex);

      auto has_valid_primitive = builder.CreateICmpUGT(current_write_vertex, builder.getInt32(1));
      auto add_vertex_count = builder.CreateSelect(has_valid_primitive, current_write_vertex, zero_const);
      builder.CreateStore(
          builder.CreateAdd(builder.CreateLoad(types._int, vertex_offset), add_vertex_count), vertex_offset
      );
      if (!multi_thread) {
        auto add_primitive_count = builder.CreateSelect(
            has_valid_primitive, builder.CreateSub(current_write_vertex, builder.getInt32(1)), zero_const
        );
        builder.CreateStore(
            builder.CreateAdd(builder.CreateLoad(types._int, primitive_count), add_primitive_count), primitive_count
        );
      }
    };
  } else {
    resource_map.call_emit = [&]() {
      // only one accumulator to maintain, simple one ~
      auto current_write_vertex = builder.CreateLoad(types._int, next_write_vertex);
      builder.CreateStore(builder.CreateAdd(one_const, current_write_vertex), next_write_vertex);

      if (gs_so) {
        auto *so_idx = builder.CreateAdd(
            builder.CreateMul(invocation_id, builder.getInt32((uint32_t)max_vertex_out)),
            current_write_vertex);
        emit_so_vertex(so_idx, resource_map.output.ptr_int4);
      }

      if (!(gs_so && rasterization_disabled)) {
        if (multi_thread) {
          auto *pt_bb = llvm::BasicBlock::Create(context, "gs_mt_pt", function);
          auto *pt_done_bb = llvm::BasicBlock::Create(context, "gs_mt_pt_done", function);
          builder.CreateCondBr(
              builder.CreateICmpULT(current_write_vertex, builder.getInt32((uint32_t)max_vertex_out)),
              pt_bb, pt_done_bb
          );
          builder.SetInsertPoint(pt_bb);
          auto *mesh_vtx = builder.CreateAdd(mt_vertex_base, current_write_vertex);
          MeshOutputContext gs_out_ctx{mesh_vtx, zero_const};
          for (auto &h : gs_vertex_output_handlers) {
            h(gs_out_ctx, io);
          }
          emit_clip_distances(mesh_vtx);
          air.CreateSetMeshPointSize(mesh_vtx, air.getFloat(1.0));
          for (auto &st : mt_prim_outputs) {
            llvm::Value *po_val = io.LoadMeshPrimitiveOutputValue(st.info.reg, st.info.mask);
            if (st.elem_ty != types._int)
              po_val = builder.CreateTrunc(po_val, st.elem_ty);
            builder.CreateStore(
                po_val, builder.CreateGEP(st.arr_ty, st.arr, {zero_const, current_write_vertex})
            );
          }
          builder.CreateStore(builder.CreateAdd(current_write_vertex, one_const), primitive_count);
          builder.CreateBr(pt_done_bb);
          builder.SetInsertPoint(pt_done_bb);
        } else {
          MeshOutputContext gs_out_ctx{current_write_vertex, current_write_vertex};
          for (auto &h : gs_output_handlers) {
            h(gs_out_ctx, io);
          }
          emit_clip_distances(current_write_vertex);
          air.CreateSetMeshPointSize(current_write_vertex, air.getFloat(1.0));
          air.CreateSetMeshIndex(current_write_vertex, current_write_vertex);
        }
      }
    };
    resource_map.call_cut = []() {
      // there is nothing to cut!
    };
  }

  auto payload = function->getArg(payload_idx);
  auto warp_id =
      builder.CreateLoad(types._int, builder.CreateConstInBoundsGEP1_32(types._int, payload, 1));

  resource_map.patch_id = builder.CreateAdd(builder.CreateMul(warp_id, builder.getInt32(warp_primitive_count)), primitive_id_in_warp);
  invocation_id = resource_map.patch_id;
  if (pShaderInternal->gs_instance_count > 1) {
    invocation_id = builder.CreateAdd(
        builder.CreateMul(resource_map.patch_id, builder.getInt32(pShaderInternal->gs_instance_count)),
        resource_map.gs_instance_id
    );
  }

  const uint32_t vs_regs = std::max(1u, pVertexStage->max_output_register);
  auto input_per_vertex_type = llvm::ArrayType::get(types._int4, vs_regs);
  auto input_per_vertex_type_float = llvm::ArrayType::get(types._float4, vs_regs);
  auto input_ptr_int4_type = llvm::ArrayType::get(input_per_vertex_type, vertex_per_primitive);
  auto input_ptr_float4_type = llvm::ArrayType::get(input_per_vertex_type_float, vertex_per_primitive);

  const bool direct_object_data_input =
      !is_strip || pShaderInternal->gs_input_primitive == D3D10_SB_PRIMITIVE_POINT ||
      pShaderInternal->gs_input_primitive == D3D10_SB_PRIMITIVE_LINE ||
      pShaderInternal->gs_input_primitive == D3D10_SB_PRIMITIVE_LINE_ADJ;

  if (!direct_object_data_input) {
    resource_map.input.ptr_int4 = builder.CreateAlloca(input_ptr_int4_type);
    resource_map.input.ptr_float4 = builder.CreateBitCast(
        resource_map.input.ptr_int4, input_ptr_float4_type->getPointerTo()
    );
  }
  resource_map.input_element_count = pVertexStage->max_output_register;

  resource_map.output.ptr_int4 = builder.CreateAlloca(llvm::ArrayType::get(types._int4, max_output_register));
  resource_map.output.ptr_float4 = builder.CreateBitCast(
      resource_map.output.ptr_int4, llvm::ArrayType::get(types._float4, max_output_register)->getPointerTo()
  );
  resource_map.output_element_count = max_output_register;

  setup_temp_register(shader_info, resource_map, types, module, builder);
  setup_immediate_constant_buffer(shader_info, resource_map, types, module, builder);

  auto load_prim_mask_valid = [&](llvm::Value *prim_idx) -> llvm::Value * {
    if (warp_cfg.num_mask_words <= 1u) {
      auto *mask_word = builder.CreateLoad(types._int, builder.CreateConstInBoundsGEP1_32(types._int, payload, 2));
      return builder.CreateICmpNE(builder.CreateAnd(mask_word, builder.CreateShl(one_const, prim_idx)), zero_const);
    }
    auto *word_idx = builder.CreateLShr(prim_idx, builder.getInt32(5));
    auto *bit_idx = builder.CreateAnd(prim_idx, builder.getInt32(31));
    auto *mask_ptr = builder.CreateGEP(types._int, payload, {builder.CreateAdd(word_idx, two_const)});
    auto *mask_word = builder.CreateLoad(types._int, mask_ptr);
    return builder.CreateICmpNE(builder.CreateAnd(mask_word, builder.CreateShl(one_const, bit_idx)), zero_const);
  };

  if (multi_thread) {
    auto *in_bounds = builder.CreateICmpULT(linear_invoc_id, builder.getInt32(total_invocations));
    auto *safe_prim_id = builder.CreateSelect(in_bounds, primitive_id_in_warp, zero_const);
    auto *mask_valid = load_prim_mask_valid(safe_prim_id);
    builder.CreateCondBr(builder.CreateAnd(in_bounds, mask_valid), active_, epilogue_bb);
  } else {
    builder.CreateCondBr(load_prim_mask_valid(primitive_id_in_warp), active_, epilogue_bb);
  }
  builder.SetInsertPoint(active_);

  const uint32_t header_int_offset = warp_cfg.header_bytes / 4u;
  auto payload_vertices_i32 = builder.CreateConstInBoundsGEP1_32(types._int, payload, header_int_offset);

  if (direct_object_data_input) {
    // Lazy object_data loads: point GS input directly into addrspace(6) payload so unused
    // vertex attributes or early-culled primitives incur zero register/memory copies.
    pvalue leading_vertex_index = (is_strip && pShaderInternal->gs_input_primitive != D3D10_SB_PRIMITIVE_POINT)
                                      ? primitive_id_in_warp
                                      : builder.CreateMul(builder.getInt32(vertex_per_primitive), primitive_id_in_warp);
    auto *vertices_per_vtx_ptr = builder.CreateBitCast(
        payload_vertices_i32, input_per_vertex_type->getPointerTo((uint32_t)air::AddressSpace::object_data)
    );
    auto *base_vtx_ptr = builder.CreateGEP(input_per_vertex_type, vertices_per_vtx_ptr, {leading_vertex_index});
    resource_map.input.ptr_int4 = builder.CreateBitCast(
        base_vtx_ptr, input_ptr_int4_type->getPointerTo((uint32_t)air::AddressSpace::object_data)
    );
    resource_map.input.ptr_float4 = builder.CreateBitCast(
        base_vtx_ptr, input_ptr_float4_type->getPointerTo((uint32_t)air::AddressSpace::object_data)
    );
  } else {
    auto vertices_ptr = builder.CreateBitCast(
        payload_vertices_i32, types._int4->getPointerTo((uint32_t)air::AddressSpace::object_data)
    );

    auto load_vertex = [&](pvalue vertex_index, uint32_t vid) {
      for (unsigned reg = 0; reg < pVertexStage->max_output_register; reg++) {
        builder.CreateStore(
            builder.CreateLoad(
                types._int4, builder.CreateGEP(
                                 types._int4, vertices_ptr,
                                 {builder.CreateAdd(
                                     builder.CreateMul(vertex_index, builder.getInt32(vs_regs)),
                                     builder.getInt32(reg)
                                 )}
                             )
            ),
            builder.CreateGEP(
                input_ptr_int4_type, resource_map.input.ptr_int4,
                {zero_const, builder.getInt32(vid), builder.getInt32(reg)}
            )
        );
      }
    };

    auto leading_vertex_index = primitive_id_in_warp;
    switch (pShaderInternal->gs_input_primitive) {
    case microsoft::D3D10_SB_PRIMITIVE_TRIANGLE: {
      /*
      primitive 0: {0, 1, 2}
      primitive 1: {1, 3, 2}
      ...
      primitive n: {n, n + 1 + (n & 1), n + 2 - (n & 1)}

      I know primitive restart can be broken! just assume the 1st triangle of the thunk is at correct winding
      */
      auto odd_bit = builder.CreateAnd(leading_vertex_index, builder.getInt32(1));
      load_vertex(leading_vertex_index, 0);
      load_vertex(builder.CreateAdd(builder.CreateAdd(leading_vertex_index, builder.getInt32(1)), odd_bit), 1);
      load_vertex(builder.CreateSub(builder.CreateAdd(leading_vertex_index, builder.getInt32(2)), odd_bit), 2);
      break;
    }
    case microsoft::D3D10_SB_PRIMITIVE_TRIANGLE_ADJ: {
      /*
      assume 16 vertices for 6 primitives:
      primitive 0: {0, (-2), 2, 6, 4, 3}
      primitive 1: {2, 5, 6, 8, 4, 0}
      primitive 2: {4, 2, 6,10, 8, 7}
      primitive 3: {6, 9,10,12, 8, 4}
      primitive 4: {8, 6, 10,14,12,11}
      primitive 5: {10,13,14,(16),12,8}
      ...
      primitive n (inter): {2n, -, 2(n + 1 + (n & 1)), -, 2(n + 2 - (n & 1)), -}
      primitive n (outer1): {-, is_even(n) ? 2n - 2 :2n + 3 : , -, -, -, -} mod 17 (-2 mapped to 15)
      primitive n (outer2): {-, -, -, 6 + 2n, -, -} mod 15 (16 mapped to 1)
      primitive n (outer3): {-, -, -, -, -, is_even(n) ? 2n + 3: 2n - 2}
      */
      auto double_ = [&](pvalue val) { return builder.CreateMul(two_const, val);};
      auto odd_bit = builder.CreateAnd(leading_vertex_index, one_const);
      auto _2n = double_(leading_vertex_index);
      load_vertex(_2n, 0);
      load_vertex(double_(builder.CreateAdd(builder.CreateAdd(leading_vertex_index, one_const), odd_bit)), 2);
      load_vertex(double_(builder.CreateSub(builder.CreateAdd(leading_vertex_index, two_const), odd_bit)), 4);
      auto _2np3 = builder.CreateAdd(_2n, builder.getInt32(3));
      auto _2nm2 = builder.CreateSub(_2n, two_const);
      auto is_odd = builder.CreateICmpEQ(odd_bit, one_const);
      load_vertex(builder.CreateURem(builder.CreateSelect(is_odd, _2np3, _2nm2), builder.getInt32(33)), 1);
      load_vertex(builder.CreateURem(builder.CreateAdd(_2n, builder.getInt32(6)), builder.getInt32(31)), 3);
      load_vertex(builder.CreateSelect(is_odd, _2nm2, _2np3), 5);
      break;
    }
    default:
      return llvm::make_error<UnsupportedFeature>(
          "unhandled geometry shader input primitive strip: " +
          std::to_string((uint32_t)pShaderInternal->gs_input_primitive)
      );
    }
  }

  struct context ctx{
      .builder = builder,
      .air = air,
      .binding = *binding_map,
      .llvm = context,
      .module = module,
      .function = function,
      .resource = resource_map,
      .types = types,
      .pso_sample_mask = 0xffffffff,
      .shader_type = pShaderInternal->shader_type,
      .metal_version = metal_version,
  };

  if (auto err = prologue.Run(io)) {
    return err;
  }

  llvm::Expected<llvm::BasicBlock *> real_entry =
      pShaderInternal->dxil ? dxil::convert_basicblocks(pShaderInternal->dxil_entry,  ctx, epilogue_bb)
                            : convert_basicblocks(pShaderInternal->entry(), ctx, epilogue_bb);
  if (auto err = real_entry.takeError()) {
    return err;
  }
  builder.CreateBr(real_entry.get());
  builder.SetInsertPoint(epilogue_bb);

  auto epilogue_result = epilogue.Run(function->getReturnType(), io);
  if (auto err = epilogue_result.takeError()) {
    return err;
  }
  if (multi_thread) {
    if (gs_so && rasterization_disabled) {
      air.CreateBarrier(llvm::air::MemFlags::Threadgroup);
      auto *set_cnt_bb = llvm::BasicBlock::Create(context, "gs_mt_set_cnt", function);
      auto *ret_bb = llvm::BasicBlock::Create(context, "gs_mt_ret", function);
      builder.CreateCondBr(builder.CreateICmpEQ(tid_in_tg, zero_const), set_cnt_bb, ret_bb);
      builder.SetInsertPoint(set_cnt_bb);
      air.CreateSetMeshPrimitiveCount(zero_const);
      builder.CreateBr(ret_bb);
      builder.SetInsertPoint(ret_bb);
    } else {
      auto *my_prims = builder.CreateLoad(types._int, primitive_count);
      const uint32_t num_sg = (mesh_tg_size + 31u) / 32u;
      llvm::Value *prim_base = nullptr;
      llvm::Value *total_prims = nullptr;
      if (num_sg == 1u) {
        // Single SIMD-group: O(1) prefix sum with zero threadgroup memory.
        prim_base = air.CreateSIMDOp(llvm::air::AIRBuilder::simd_sum, my_prims, false, true, false);
        total_prims = air.CreateSIMDOp(llvm::air::AIRBuilder::simd_sum, my_prims, false, false, false);
      } else {
        // Multi-SIMD-group (e.g. K = 64 -> 2 SIMD groups): per-SG sum in tiny TG array
        // preserves exact D3D11 primitive ordering across all lanes.
        auto *sg_totals_ty = llvm::ArrayType::get(types._int, num_sg);
        auto *sg_totals = new llvm::GlobalVariable(
            module, sg_totals_ty, false, llvm::GlobalValue::InternalLinkage,
            llvm::UndefValue::get(sg_totals_ty), "gs_mt_sg_totals", nullptr,
            llvm::GlobalValue::NotThreadLocal, (uint32_t)air::AddressSpace::threadgroup
        );
        sg_totals->setAlignment(llvm::Align(4));
        auto *local_prefix = air.CreateSIMDOp(llvm::air::AIRBuilder::simd_sum, my_prims, false, true, false);
        auto *sg_sum = air.CreateSIMDOp(llvm::air::AIRBuilder::simd_sum, my_prims, false, false, false);
        auto *sg_id = builder.CreateLShr(tid_in_tg, builder.getInt32(5));
        auto *lane_id = builder.CreateAnd(tid_in_tg, builder.getInt32(31));
        auto *store_sg_bb = llvm::BasicBlock::Create(context, "gs_mt_sg_store", function);
        auto *after_sg_bb = llvm::BasicBlock::Create(context, "gs_mt_sg_after", function);
        builder.CreateCondBr(builder.CreateICmpEQ(lane_id, zero_const), store_sg_bb, after_sg_bb);
        builder.SetInsertPoint(store_sg_bb);
        builder.CreateStore(sg_sum, builder.CreateGEP(sg_totals_ty, sg_totals, {zero_const, sg_id}));
        builder.CreateBr(after_sg_bb);
        builder.SetInsertPoint(after_sg_bb);
        air.CreateBarrier(llvm::air::MemFlags::Threadgroup);
        pvalue sg_base = zero_const;
        pvalue all_sum = zero_const;
        for (uint32_t s = 0; s < num_sg; s++) {
          auto *val_s = builder.CreateLoad(
              types._int, builder.CreateConstInBoundsGEP2_32(sg_totals_ty, sg_totals, 0, s)
          );
          if (s + 1u < num_sg) {
            auto *before_me = builder.CreateICmpULT(builder.getInt32(s), sg_id);
            sg_base = builder.CreateAdd(sg_base, builder.CreateSelect(before_me, val_s, zero_const));
          }
          all_sum = builder.CreateAdd(all_sum, val_s);
        }
        prim_base = builder.CreateAdd(sg_base, local_prefix);
        total_prims = all_sum;
      }

      auto emit_one_primitive = [&](llvm::Value *local_p_idx, llvm::Value *global_p) {
        if (topology == air::MeshOutputTopology::Triangle) {
          auto *raw_desc = builder.CreateLoad(
              mt_desc_elem_ty, builder.CreateGEP(mt_prim_desc_arr_ty, mt_prim_desc_arr, {zero_const, local_p_idx})
          );
          auto *desc_val = builder.CreateZExt(raw_desc, types._int);
          auto *v_local = builder.CreateAnd(desc_val, builder.getInt32(mt_desc_use_u8 ? 0x7f : 0xff));
          auto *odd_bit = builder.CreateAnd(
              builder.CreateLShr(desc_val, builder.getInt32(mt_desc_use_u8 ? 7 : 8)), one_const
          );
          auto *v0 = builder.CreateAdd(mt_vertex_base, v_local);
          auto *v1 = builder.CreateAdd(builder.CreateAdd(v0, one_const), odd_bit);
          auto *v2 = builder.CreateSub(builder.CreateAdd(v0, two_const), odd_bit);
          auto *triple_p = builder.CreateMul(global_p, builder.getInt32(3));
          air.CreateSetMeshIndex(triple_p, v0);
          air.CreateSetMeshIndex(builder.CreateAdd(triple_p, one_const), v1);
          air.CreateSetMeshIndex(builder.CreateAdd(triple_p, two_const), v2);
        } else if (topology == air::MeshOutputTopology::Line) {
          auto *raw_desc = builder.CreateLoad(
              mt_desc_elem_ty, builder.CreateGEP(mt_prim_desc_arr_ty, mt_prim_desc_arr, {zero_const, local_p_idx})
          );
          auto *v_local = builder.CreateZExt(raw_desc, types._int);
          auto *v0 = builder.CreateAdd(mt_vertex_base, v_local);
          auto *double_p = builder.CreateMul(global_p, two_const);
          air.CreateSetMeshIndex(double_p, v0);
          air.CreateSetMeshIndex(builder.CreateAdd(double_p, one_const), builder.CreateAdd(v0, one_const));
        } else {
          air.CreateSetMeshIndex(global_p, builder.CreateAdd(mt_vertex_base, local_p_idx));
        }
        for (auto &st : mt_prim_outputs) {
          auto *raw_po = builder.CreateLoad(
              st.elem_ty, builder.CreateGEP(st.arr_ty, st.arr, {zero_const, local_p_idx})
          );
          llvm::Value *po_val = (st.elem_ty != types._int) ? builder.CreateZExt(raw_po, types._int) : (llvm::Value *)raw_po;
          switch (st.info.kind) {
          case SM50ShaderInternal::MeshPrimitiveOutput::RenderTargetArrayIndex:
            air.CreateSetMeshRenderTargetArrayIndex(global_p, po_val);
            break;
          case SM50ShaderInternal::MeshPrimitiveOutput::ViewportArrayIndex:
            air.CreateSetMeshViewportArrayIndex(global_p, po_val);
            break;
          case SM50ShaderInternal::MeshPrimitiveOutput::PrimitiveID:
            air.CreateSetMeshPrimitiveID(global_p, po_val);
            break;
          }
        }
      };

      auto *loop_exit = llvm::BasicBlock::Create(context, "gs_mt_emit_exit", function);
      if (max_p_per_invoc == 1u) {
        // Fast path for 1-primitive GS (e.g. instanced CSM / 1-tri expansion): constant index 0
        // lets SROA completely eliminate private alloca arrays and loop overhead.
        auto *emit_single_bb = llvm::BasicBlock::Create(context, "gs_mt_emit_one", function);
        builder.CreateCondBr(builder.CreateICmpNE(my_prims, zero_const), emit_single_bb, loop_exit);
        builder.SetInsertPoint(emit_single_bb);
        emit_one_primitive(zero_const, prim_base);
        builder.CreateBr(loop_exit);
      } else {
        auto *loop_hdr = llvm::BasicBlock::Create(context, "gs_mt_emit_hdr", function);
        auto *loop_body = llvm::BasicBlock::Create(context, "gs_mt_emit_body", function);
        auto *pre_bb = builder.GetInsertBlock();
        builder.CreateBr(loop_hdr);

        builder.SetInsertPoint(loop_hdr);
        auto *phi_i = builder.CreatePHI(types._int, 2, "mt_p_idx");
        phi_i->addIncoming(zero_const, pre_bb);
        builder.CreateCondBr(builder.CreateICmpULT(phi_i, my_prims), loop_body, loop_exit);

        builder.SetInsertPoint(loop_body);
        auto *global_p = builder.CreateAdd(prim_base, phi_i);
        emit_one_primitive(phi_i, global_p);
        auto *next_i = builder.CreateAdd(phi_i, one_const);
        phi_i->addIncoming(next_i, loop_body);
        builder.CreateBr(loop_hdr);
      }

      builder.SetInsertPoint(loop_exit);
      if (num_sg == 1u) {
        air.CreateBarrier(llvm::air::MemFlags::None, true);
      } else {
        air.CreateBarrier(llvm::air::MemFlags::Threadgroup);
      }
      auto *set_cnt_bb = llvm::BasicBlock::Create(context, "gs_mt_set_cnt", function);
      auto *ret_bb = llvm::BasicBlock::Create(context, "gs_mt_ret", function);
      builder.CreateCondBr(builder.CreateICmpEQ(tid_in_tg, zero_const), set_cnt_bb, ret_bb);
      builder.SetInsertPoint(set_cnt_bb);
      air.CreateSetMeshPrimitiveCount(total_prims);
      builder.CreateBr(ret_bb);
      builder.SetInsertPoint(ret_bb);
    }
  } else {
    resource_map.call_cut();
    if (gs_so && rasterization_disabled)
      air.CreateSetMeshPrimitiveCount(zero_const);
    else if (topology == air::MeshOutputTopology::Point)
      air.CreateSetMeshPrimitiveCount(builder.CreateLoad(types._int, next_write_vertex));
    else
      air.CreateSetMeshPrimitiveCount(builder.CreateLoad(types._int, primitive_count));
  }

  builder.CreateRetVoid();
  module.getOrInsertNamedMetadata("air.mesh")->addOperand(function_metadata);

  return llvm::Error::success();
}

llvm::Error
convert_dxbc_vertex_for_geometry_shader(
    const SM50ShaderInternal *pShaderInternal, const char *name, const SM50ShaderInternal *pGeometryStage,
    llvm::LLVMContext &context, llvm::Module &module, SM50_SHADER_COMPILATION_ARGUMENT_DATA *pArgs
) {
  auto func_signature = pShaderInternal->func_signature; // copy
  auto shader_info = &(pShaderInternal->shader_info);

  bool is_strip = false;
  bool rasterization_disabled = false;
  uint32_t mesh_tg_size = 1;
  uint32_t max_object_threads = 0;

  uint32_t max_input_register = pShaderInternal->max_input_register;
  uint32_t max_output_register = pShaderInternal->max_output_register;
  SM50_SHADER_IA_INPUT_LAYOUT_DATA *ia_layout = nullptr;
  SM50_SHADER_PSO_GEOMETRY_SHADER_DATA *pso_data = nullptr;
  args_get_data<SM50_SHADER_IA_INPUT_LAYOUT, SM50_SHADER_IA_INPUT_LAYOUT_DATA>(pArgs, &ia_layout);
  if (args_get_data<SM50_SHADER_PSO_GEOMETRY_SHADER, SM50_SHADER_PSO_GEOMETRY_SHADER_DATA>(pArgs, &pso_data)) {
    is_strip = pso_data->strip_topology;
    rasterization_disabled = pso_data->rasterization_disabled;
    if (pso_data->mesh_tg_size > 1)
      mesh_tg_size = pso_data->mesh_tg_size;
    max_object_threads = pso_data->max_object_threads;
  }
  const auto warp_cfg = compute_gs_warp_config_from_shaders(
      pShaderInternal, pGeometryStage, is_strip, rasterization_disabled, max_object_threads
  );
  const uint32_t inst_count = std::max(1u, pGeometryStage->gs_instance_count);
  const uint32_t max_mesh_tg_count = std::max(
      1u, (mesh_tg_size > 1u)
              ? ((warp_cfg.warp_primitive_count * inst_count + mesh_tg_size - 1u) / mesh_tg_size)
              : (warp_cfg.warp_primitive_count * inst_count)
  );
  SM50_SHADER_METAL_VERSION metal_version = SM50_SHADER_METAL_310;
  SM50_SHADER_FLAG shader_flags = {};
  SM50_SHADER_COMMON_DATA *sm50_common = nullptr;
  if (args_get_data<SM50_SHADER_COMMON, SM50_SHADER_COMMON_DATA>(pArgs, &sm50_common)) {
    metal_version = sm50_common->metal_version;
    shader_flags = sm50_common->flags;
  }
  SM50_SHADER_ROOT_SIGNATURE_DATA *rootsig = nullptr;
  args_get_data<SM50_SHADER_ROOT_SIGNATURE, SM50_SHADER_ROOT_SIGNATURE_DATA>(pArgs, &rootsig);

  bool is_triadj_strip = is_strip && pGeometryStage->gs_input_primitive == D3D10_SB_PRIMITIVE_TRIANGLE_ADJ;
  bool is_indexed_draw = ia_layout && ia_layout->index_buffer_format > 0;
  bool is_dyanmic_ib = is_indexed_draw && ia_layout->index_buffer_format == SM50_INDEX_BUFFER_FORMAT_DYNAMIC;

  Prologues prologue;
  Epilogues epilogue;

  io_binding_map resource_map;
  air::AirType types(context);

  {
    SignatureContext sig_ctx(prologue, epilogue, func_signature, resource_map);
    sig_ctx.ia_layout = ia_layout;
    sig_ctx.skip_vertex_output = true;
    for (auto &p : pShaderInternal->signature_handlers) {
      p(sig_ctx);
    }
  }

  auto binding_map = rootsig ? setup_binding_rootsig(
                                   shader_info, func_signature, module, D3D10_SB_VERTEX_SHADER, rootsig->bytecode,
                                   rootsig->bytecode_length
                               )
                             : setup_binding_table2(shader_info, func_signature, module);

  uint32_t payload_idx = func_signature.DefineInput(air::InputPayload{.size = warp_cfg.payload_bytes});
  // (vertex_per_warp, 1, 1)
  uint32_t thread_id_idx = func_signature.DefineInput(air::InputThreadPositionInThreadgroup{});
  // (warp_count, instance_count, 1)
  // warp_count = ceil(index_count / vertex_increment)
  uint32_t tg_id_idx = func_signature.DefineInput(air::InputThreadgroupPositionInGrid{});
  func_signature.DefineInput(air::InputMeshGridProperties{});
  func_signature.UseMaxWorkgroupSize(warp_cfg.vertex_per_warp);
  func_signature.UseMaxMeshWorkgroupSize(max_mesh_tg_count);
  uint32_t draw_argument_idx = func_signature.DefineInput(air::ArgumentBindingBuffer{
      .buffer_size = {},
      .location_index = SM50_BINDING_INDEX_DRAW_ARGUMENTS,
      .array_size = 0,
      .memory_access = air::MemoryAccess::read,
      .address_space = air::AddressSpace::constant,
      .type = is_indexed_draw //
          ? is_dyanmic_ib
              ? air::MSLWhateverStruct{"draw_indexed_dynamic_arguments", types._dxmt_draw_dyn_ib_arguments}
              : air::MSLWhateverStruct{"draw_indexed_arguments", types._dxmt_draw_indexed_arguments}
          : air::MSLWhateverStruct{"draw_arguments", types._dxmt_draw_arguments},
      .arg_name = "draw_arguments",
      .raster_order_group = {}
  });

  uint32_t index_buffer_idx = ~0u;
  if (is_indexed_draw && !is_dyanmic_ib) {
    index_buffer_idx = func_signature.DefineInput(air::ArgumentBindingBuffer{
        .buffer_size = {},
        .location_index = SM50_BINDING_INDEX_INDEX_BUFFER,
        .array_size = 0,
        .memory_access = air::MemoryAccess::read,
        .address_space = air::AddressSpace::device,
        .type = ia_layout->index_buffer_format == 1 ? air::MSLRepresentableType(air::MSLUshort{})
                                                    : air::MSLRepresentableType(air::MSLUint{}),
        .raster_order_group = {}
    });
  }

  auto [function, function_metadata] = func_signature.CreateFunction(name, context, module, 0, true);

  auto entry_bb = llvm::BasicBlock::Create(context, "entry", function);
  auto epilogue_bb = llvm::BasicBlock::Create(context, "epilogue", function);
  llvm::IRBuilder<> builder(entry_bb);
  llvm::raw_null_ostream nulldbg{};
  llvm::air::AIRBuilder air(
      {
          .sampleNaNToZero = bool(shader_flags & SM50_SHADER_FLAG_SAMPLE_NAN_TO_ZERO),
          .defuseFma = bool(shader_flags & SM50_SHADER_FLAG_DEFUSE_FMA),
      },
      builder, nulldbg
  );

  setup_metal_version(module, metal_version);

  auto index_check = llvm::BasicBlock::Create(context, "index_check", function);
  auto active = llvm::BasicBlock::Create(context, "active", function);
  auto will_dispatch = llvm::BasicBlock::Create(context, "will_dispatch", function);
  auto dispatch = llvm::BasicBlock::Create(context, "dispatch", function);
  auto return_ = llvm::BasicBlock::Create(context, "return", function);

  auto payload = function->getArg(payload_idx);
  auto thread_position_in_group = function->getArg(thread_id_idx);
  auto warp_vertex_id = builder.CreateExtractElement(thread_position_in_group, (uint32_t)0);

  auto threadgroup_position_in_grid = function->getArg(tg_id_idx);
  auto warp_id = builder.CreateExtractElement(threadgroup_position_in_grid, (uint32_t)0);
  auto instance_id = builder.CreateExtractElement(threadgroup_position_in_grid, (uint32_t)1);

  auto draw_arguments = builder.CreateLoad(
    is_indexed_draw ? is_dyanmic_ib ? types._dxmt_draw_dyn_ib_arguments : types._dxmt_draw_indexed_arguments
                    : types._dxmt_draw_arguments,
    function->getArg(draw_argument_idx)
  );

  auto vertex_count = builder.CreateExtractValue(draw_arguments, 0);

  resource_map.input.ptr_int4 = builder.CreateAlloca(llvm::ArrayType::get(types._int4, max_input_register));
  resource_map.input.ptr_float4 = builder.CreateBitCast(
      resource_map.input.ptr_int4, llvm::ArrayType::get(types._float4, max_input_register)->getPointerTo()
  );
  resource_map.input_element_count = max_input_register;

  const uint32_t vertex_per_warp = warp_cfg.vertex_per_warp;
  const uint32_t vertex_increment = warp_cfg.vertex_increment;
  const uint32_t warp_primitive_count = warp_cfg.warp_primitive_count;
  const uint32_t vertex_per_primitive = warp_cfg.vertex_per_primitive;
  const uint32_t header_int_offset = warp_cfg.header_bytes / 4u;
  const uint32_t vs_regs = std::max(1u, max_output_register);

  auto payload_output_ptr = builder.CreateConstInBoundsGEP1_32(
      types._int, payload, header_int_offset
  );

  resource_map.output.ptr_int4 = builder.CreateBitCast(
      payload_output_ptr,
      llvm::ArrayType::get(types._int4, vs_regs)->getPointerTo((uint32_t)air::AddressSpace::object_data)
  );
  resource_map.output.ptr_int4 = builder.CreateGEP(
      resource_map.output.ptr_int4->getType()->getNonOpaquePointerElementType(), resource_map.output.ptr_int4,
      {warp_vertex_id}
  );
  resource_map.output.ptr_float4 = builder.CreateBitCast(
      payload_output_ptr,
      llvm::ArrayType::get(types._float4, vs_regs)->getPointerTo((uint32_t)air::AddressSpace::object_data)
  );
  resource_map.output.ptr_float4 = builder.CreateGEP(
      resource_map.output.ptr_float4->getType()->getNonOpaquePointerElementType(), resource_map.output.ptr_float4,
      {warp_vertex_id}
  );

  resource_map.output_element_count = max_output_register;

  setup_temp_register(shader_info, resource_map, types, module, builder);
  setup_immediate_constant_buffer(shader_info, resource_map, types, module, builder);

  struct context ctx{
      .builder = builder,
      .air = air,
      .binding = *binding_map,
      .llvm = context,
      .module = module,
      .function = function,
      .resource = resource_map,
      .types = types,
      .pso_sample_mask = 0xffffffff,
      .shader_type = pShaderInternal->shader_type,
      .metal_version = metal_version,
  };

  auto global_index_id =
      builder.CreateAdd(builder.CreateMul(warp_id, builder.getInt32(vertex_increment)), warp_vertex_id);

  if (is_triadj_strip) {
    // 2nd and 32th vertex are not read but 33th and -2th (or 1st) are.
    auto const one_const = builder.getInt32(1);
    auto signed_max = [&](pvalue a, pvalue b) {
      return builder.CreateSelect(builder.CreateICmpSLT(a, b), b, a);
    };
    auto signed_min = [&](pvalue a, pvalue b) {
      return builder.CreateSelect(builder.CreateICmpSLT(a, b), a, b);
    };

    auto is_second_thread = builder.CreateICmpEQ(warp_vertex_id, one_const);
    global_index_id = builder.CreateSelect(
      is_second_thread,
      builder.CreateAdd(global_index_id, builder.getInt32(31)), global_index_id
    );
    auto is_last_thread = builder.CreateICmpEQ(warp_vertex_id, builder.getInt32(31));
    global_index_id = builder.CreateSelect(
      is_last_thread,
      signed_max(one_const, builder.CreateSub(global_index_id, builder.getInt32(33))),
      signed_min(global_index_id, builder.CreateSub(vertex_count, one_const)) // may degenerate
    );
  }

  auto *entry_exit_bb = builder.GetInsertBlock();
  builder.CreateCondBr(
      builder.CreateICmp(llvm::CmpInst::ICMP_ULT, global_index_id, vertex_count), index_check, will_dispatch
  );
  builder.SetInsertPoint(index_check);

  llvm::BasicBlock *index_reject_bb = nullptr;
  if (is_dyanmic_ib) {
    auto start_index = builder.CreateExtractValue(draw_arguments, 2);
    auto index_format = builder.CreateExtractValue(draw_arguments, 5);
    auto index_buffer = builder.CreateExtractValue(draw_arguments, 6);

    auto no_index = llvm::BasicBlock::Create(context, "no_index", function);
    auto r16_index = llvm::BasicBlock::Create(context, "r16_index", function);
    auto r32_index = llvm::BasicBlock::Create(context, "r32_index", function);
    auto finalize_index = llvm::BasicBlock::Create(context, "finalize_index", function);

    auto switch_ = builder.CreateSwitch(index_format, no_index, 2);
    switch_->addCase(air.getInt(42), r32_index);
    switch_->addCase(air.getInt(57), r16_index);

    builder.SetInsertPoint(finalize_index);
    auto vertex_id = builder.CreatePHI(air.getIntTy(), 3);
    resource_map.vertex_id = vertex_id;
    index_reject_bb = finalize_index;
    builder.CreateCondBr(
        builder.CreateICmp(llvm::CmpInst::ICMP_NE, builder.getInt32(-1), vertex_id), active, will_dispatch
    );
    {
      builder.SetInsertPoint(no_index);
      builder.CreateBr(finalize_index);
      vertex_id->addIncoming(global_index_id, no_index);
    }
    {
      builder.SetInsertPoint(r32_index);
      auto loaded_r32 = builder.CreateLoad(
          builder.getInt32Ty(),
          builder.CreateGEP(
              builder.getInt32Ty(),
              builder.CreatePointerCast(
                  index_buffer, builder.getInt32Ty()->getPointerTo((unsigned)air::AddressSpace::device)
              ),
              {builder.CreateAdd(start_index, global_index_id)}
          )
      );
      vertex_id->addIncoming(loaded_r32, r32_index);
      builder.CreateBr(finalize_index);
    }
    {
      builder.SetInsertPoint(r16_index);
      auto loaded_r16 = builder.CreateLoad(
          builder.getInt16Ty(),
          builder.CreateGEP(
              builder.getInt16Ty(),
              builder.CreatePointerCast(
                  index_buffer, builder.getInt16Ty()->getPointerTo((unsigned)air::AddressSpace::device)
              ),
              {builder.CreateAdd(start_index, global_index_id)}
          )
      );
      vertex_id->addIncoming(
          builder.CreateSub(
              builder.CreateZExt(builder.CreateAdd(loaded_r16, builder.getInt16(1)), types._int), air.getInt(1)
          ),
          r16_index
      );
      builder.CreateBr(finalize_index);
    }

  } else if (index_buffer_idx != ~0u) {
    auto start_index = builder.CreateExtractValue(draw_arguments, 2);
    auto index_buffer = function->getArg(index_buffer_idx);
    auto index_buffer_element_type = index_buffer->getType()->getNonOpaquePointerElementType();
    auto vertex_id = builder.CreateLoad(
        index_buffer_element_type,
        builder.CreateGEP(index_buffer_element_type, index_buffer, {builder.CreateAdd(start_index, global_index_id)})
    );
    // so 0xFFFF is mapped to 0xFFFFFFFF, other values are zero-extended
    resource_map.vertex_id = builder.CreateSub(
      builder.CreateZExt(
        builder.CreateAdd(
          vertex_id, llvm::ConstantInt::get(index_buffer_element_type, 1)
        ),
        types._int
      ),
      llvm::ConstantInt::get(types._int, 1)
    );

    index_reject_bb = builder.GetInsertBlock();
    builder.CreateCondBr(
        builder.CreateICmp(llvm::CmpInst::ICMP_NE, builder.getInt32(-1), resource_map.vertex_id), active, will_dispatch
    );
  } else {
    resource_map.vertex_id = global_index_id;
    builder.CreateBr(active);
  }

  builder.SetInsertPoint(active);

  resource_map.base_vertex_id = builder.CreateExtractValue(draw_arguments, is_indexed_draw ? 3 : 2);
  resource_map.instance_id = instance_id;
  resource_map.vertex_id_with_base = builder.CreateAdd(resource_map.vertex_id, resource_map.base_vertex_id);
  resource_map.base_instance_id = builder.CreateExtractValue(draw_arguments, is_indexed_draw ? 4 : 3);
  resource_map.instance_id_with_base = builder.CreateAdd(resource_map.instance_id, resource_map.base_instance_id);

  IOHelper io(air, function, types, resource_map);

  if (auto err = prologue.Run(io)) {
    return err;
  }

  llvm::Expected<llvm::BasicBlock *> real_entry =
      pShaderInternal->dxil ? dxil::convert_basicblocks(pShaderInternal->dxil_entry, ctx, epilogue_bb)
                            : convert_basicblocks(pShaderInternal->entry(), ctx, epilogue_bb);
  if (auto err = real_entry.takeError()) {
    return err;
  }
  builder.CreateBr(real_entry.get());

  builder.SetInsertPoint(epilogue_bb);
  auto epilogue_result = epilogue.Run(function->getReturnType(), io);
  if (auto err = epilogue_result.takeError()) {
    return err;
  }

  auto *epilogue_exit_bb = builder.GetInsertBlock();
  builder.CreateBr(will_dispatch);

  builder.SetInsertPoint(will_dispatch);

  auto const zero_const = builder.getInt32(0);
  auto const one_const = builder.getInt32(1);
  auto const two_const = builder.getInt32(2);

  auto emit_mesh_grid_dispatch = [&](llvm::Value *highest_prim_p1) {
    if (mesh_tg_size > 1u) {
      auto *active_invoc = (inst_count > 1u)
                               ? builder.CreateMul(highest_prim_p1, builder.getInt32(inst_count))
                               : highest_prim_p1;
      auto *dispatch_x = builder.CreateUDiv(
          builder.CreateAdd(active_invoc, builder.getInt32(mesh_tg_size - 1u)), builder.getInt32(mesh_tg_size)
      );
      auto *grid = builder.CreateInsertElement(air.getInt3(0, 1, 1), dispatch_x, (uint64_t)0);
      air.CreateSetMeshProperties(grid);
    } else {
      auto *grid = builder.CreateInsertElement(air.getInt3(0, inst_count, 1), highest_prim_p1, (uint64_t)0);
      air.CreateSetMeshProperties(grid);
    }
  };

  if (!is_indexed_draw && !is_triadj_strip) {
    // Non-indexed draws have no primitive restart, so primitive validity is closed-form:
    // zero atomics, zero threadgroup memory, and zero barriers.
    builder.CreateCondBr(builder.CreateICmpEQ(warp_vertex_id, zero_const), dispatch, return_);
    builder.SetInsertPoint(dispatch);

    auto *base_idx = builder.CreateMul(warp_id, builder.getInt32(vertex_increment));
    auto *has_rem = builder.CreateICmpUGT(vertex_count, base_idx);
    auto *diff = builder.CreateSelect(has_rem, builder.CreateSub(vertex_count, base_idx), zero_const);
    auto *rem_verts = builder.CreateSelect(
        builder.CreateICmpULT(diff, builder.getInt32(vertex_per_warp)), diff, builder.getInt32(vertex_per_warp)
    );
    pvalue raw_p = nullptr;
    if (is_strip && pGeometryStage->gs_input_primitive != D3D10_SB_PRIMITIVE_POINT) {
      auto *overlap = builder.getInt32(vertex_per_primitive - 1u);
      auto *enough = builder.CreateICmpUGE(rem_verts, builder.getInt32(vertex_per_primitive));
      raw_p = builder.CreateSelect(enough, builder.CreateSub(rem_verts, overlap), zero_const);
    } else if (vertex_per_primitive == 1u) {
      raw_p = rem_verts;
    } else {
      raw_p = builder.CreateUDiv(rem_verts, builder.getInt32(vertex_per_primitive));
    }
    auto *valid_prim_count = builder.CreateSelect(
        builder.CreateICmpULT(raw_p, builder.getInt32(warp_primitive_count)), raw_p,
        builder.getInt32(warp_primitive_count)
    );

    builder.CreateStore(instance_id, builder.CreateConstInBoundsGEP1_32(types._int, payload, 0));
    builder.CreateStore(warp_id, builder.CreateConstInBoundsGEP1_32(types._int, payload, 1));
    for (uint32_t w = 0; w < warp_cfg.num_mask_words; w++) {
      auto *base_w = builder.getInt32(w * 32u);
      auto *has_w = builder.CreateICmpUGT(valid_prim_count, base_w);
      auto *rem_w = builder.CreateSelect(has_w, builder.CreateSub(valid_prim_count, base_w), zero_const);
      auto *full_w = builder.CreateICmpUGE(rem_w, builder.getInt32(32));
      auto *shift_amt = builder.CreateSelect(full_w, zero_const, rem_w);
      auto *part_mask = builder.CreateSub(builder.CreateShl(one_const, shift_amt), one_const);
      auto *mask_w = builder.CreateSelect(full_w, builder.getInt32(0xffffffffu), part_mask);
      builder.CreateStore(mask_w, builder.CreateConstInBoundsGEP1_32(types._int, payload, 2u + w));
    }
    emit_mesh_grid_dispatch(valid_prim_count);
    builder.CreateBr(return_);
  } else {
    // Indexed draws (or triadj_strip): zero-atomic simd_ballot per SIMD group + parallel
    // per-thread primitive validity check + simd_ballot into payload valid_primitive_mask[].
    auto *is_valid_phi = builder.CreatePHI(builder.getInt1Ty(), index_reject_bb ? 3 : 2, "vtx_valid");
    is_valid_phi->addIncoming(builder.getInt1(false), entry_exit_bb);
    if (index_reject_bb)
      is_valid_phi->addIncoming(builder.getInt1(false), index_reject_bb);
    is_valid_phi->addIncoming(builder.getInt1(true), epilogue_exit_bb);

    auto *vtx_ballot32 = builder.CreateTrunc(air.CreateSIMDBallot(is_valid_phi), types._int);
    const uint32_t num_sg = (vertex_per_warp + 31u) / 32u;
    auto *sg_id = builder.CreateLShr(warp_vertex_id, builder.getInt32(5));
    auto *lane_id = builder.CreateAnd(warp_vertex_id, builder.getInt32(31));

    pvalue prim_ballot32 = nullptr;
    if (pGeometryStage->gs_input_primitive == D3D10_SB_PRIMITIVE_POINT) {
      prim_ballot32 = vtx_ballot32;
    } else if (num_sg == 1u) {
      auto *in_prim_range = builder.CreateICmpULT(warp_vertex_id, builder.getInt32(warp_primitive_count));
      auto *safe_p = builder.CreateSelect(in_prim_range, warp_vertex_id, zero_const);
      pvalue prim_valid = nullptr;
      if (is_triadj_strip) {
        auto *odd_p = builder.CreateAnd(safe_p, one_const);
        auto *_2n = builder.CreateShl(safe_p, one_const);
        auto *is_odd_p = builder.CreateICmpNE(odd_p, zero_const);
        auto *_2np3 = builder.CreateAdd(_2n, builder.getInt32(3));
        auto *_2nm2 = builder.CreateSub(_2n, two_const);
        auto *b0 = _2n;
        auto *b1 = builder.CreateShl(builder.CreateAdd(builder.CreateAdd(safe_p, one_const), odd_p), one_const);
        auto *b2 = builder.CreateShl(builder.CreateSub(builder.CreateAdd(safe_p, two_const), odd_p), one_const);
        auto *b3 = builder.CreateURem(builder.CreateSelect(is_odd_p, _2np3, _2nm2), builder.getInt32(33));
        auto *b4 = builder.CreateURem(builder.CreateAdd(_2n, builder.getInt32(6)), builder.getInt32(31));
        auto *b5 = builder.CreateSelect(is_odd_p, _2nm2, _2np3);
        pvalue req_mask = builder.CreateShl(one_const, b0);
        req_mask = builder.CreateOr(req_mask, builder.CreateShl(one_const, b1));
        req_mask = builder.CreateOr(req_mask, builder.CreateShl(one_const, b2));
        req_mask = builder.CreateOr(req_mask, builder.CreateShl(one_const, b3));
        req_mask = builder.CreateOr(req_mask, builder.CreateShl(one_const, b4));
        req_mask = builder.CreateOr(req_mask, builder.CreateShl(one_const, b5));
        prim_valid = builder.CreateAnd(
            in_prim_range, builder.CreateICmpEQ(builder.CreateAnd(vtx_ballot32, req_mask), req_mask)
        );
      } else {
        pvalue v0 = (is_strip && pGeometryStage->gs_input_primitive != D3D10_SB_PRIMITIVE_POINT)
                        ? safe_p
                        : builder.CreateMul(safe_p, builder.getInt32(vertex_per_primitive));
        uint32_t need_mask_u32 =
            (vertex_per_primitive >= 32u) ? 0xffffffffu : ((1u << vertex_per_primitive) - 1u);
        auto *need_mask = builder.getInt32(need_mask_u32);
        auto *shifted = builder.CreateLShr(vtx_ballot32, v0);
        prim_valid = builder.CreateAnd(
            in_prim_range, builder.CreateICmpEQ(builder.CreateAnd(shifted, need_mask), need_mask)
        );
      }
      prim_ballot32 = builder.CreateTrunc(air.CreateSIMDBallot(prim_valid), types._int);
    } else {
      // Multi-SIMD Object TG (up to 512 vertices / 16 SIMD groups):
      // Each SIMD group stores its 32-bit vertex ballot once (zero atomics), then threads
      // check primitive validity in parallel and ballot into per-word primitive masks.
      auto *vtx_words_ty = llvm::ArrayType::get(types._int, num_sg + 1u);
      auto *vtx_words = new llvm::GlobalVariable(
          module, vtx_words_ty, false, llvm::GlobalValue::InternalLinkage,
          llvm::UndefValue::get(vtx_words_ty), "gs_obj_vtx_words", nullptr,
          llvm::GlobalValue::NotThreadLocal, (uint32_t)air::AddressSpace::threadgroup
      );
      vtx_words->setAlignment(llvm::Align(4));
      auto *store_vtx_bb = llvm::BasicBlock::Create(context, "gs_obj_vtx_store", function);
      auto *after_vtx_bb = llvm::BasicBlock::Create(context, "gs_obj_vtx_after", function);
      builder.CreateCondBr(builder.CreateICmpEQ(lane_id, zero_const), store_vtx_bb, after_vtx_bb);
      builder.SetInsertPoint(store_vtx_bb);
      builder.CreateStore(vtx_ballot32, builder.CreateGEP(vtx_words_ty, vtx_words, {zero_const, sg_id}));
      auto *zero_sent_bb = llvm::BasicBlock::Create(context, "gs_obj_sent_zero", function);
      builder.CreateCondBr(builder.CreateICmpEQ(warp_vertex_id, zero_const), zero_sent_bb, after_vtx_bb);
      builder.SetInsertPoint(zero_sent_bb);
      builder.CreateStore(zero_const, builder.CreateConstInBoundsGEP2_32(vtx_words_ty, vtx_words, 0, num_sg));
      builder.CreateBr(after_vtx_bb);

      builder.SetInsertPoint(after_vtx_bb);
      air.CreateBarrier(llvm::air::MemFlags::Threadgroup);

      auto *in_prim_range = builder.CreateICmpULT(warp_vertex_id, builder.getInt32(warp_primitive_count));
      auto *safe_p = builder.CreateSelect(in_prim_range, warp_vertex_id, zero_const);
      pvalue v0 = (is_strip && pGeometryStage->gs_input_primitive != D3D10_SB_PRIMITIVE_POINT)
                      ? safe_p
                      : builder.CreateMul(safe_p, builder.getInt32(vertex_per_primitive));
      auto *w_idx = builder.CreateLShr(v0, builder.getInt32(5));
      auto *bit_off = builder.CreateAnd(v0, builder.getInt32(31));
      auto *lo32 = builder.CreateLoad(types._int, builder.CreateGEP(vtx_words_ty, vtx_words, {zero_const, w_idx}));
      auto *hi32 = builder.CreateLoad(
          types._int, builder.CreateGEP(vtx_words_ty, vtx_words, {zero_const, builder.CreateAdd(w_idx, one_const)})
      );
      auto *lo64 = builder.CreateZExt(lo32, builder.getInt64Ty());
      auto *hi64 = builder.CreateShl(builder.CreateZExt(hi32, builder.getInt64Ty()), builder.getInt64(32));
      auto *bits64 = builder.CreateOr(lo64, hi64);
      auto *shifted64 = builder.CreateLShr(bits64, builder.CreateZExt(bit_off, builder.getInt64Ty()));
      uint64_t need_mask_u64 =
          (vertex_per_primitive >= 32u) ? 0xffffffffULL : ((1ULL << vertex_per_primitive) - 1ULL);
      auto *need_mask64 = builder.getInt64(need_mask_u64);
      auto *prim_valid = builder.CreateAnd(
          in_prim_range, builder.CreateICmpEQ(builder.CreateAnd(shifted64, need_mask64), need_mask64)
      );
      prim_ballot32 = builder.CreateTrunc(air.CreateSIMDBallot(prim_valid), types._int);
    }

    if (warp_cfg.num_mask_words <= 1u) {
      builder.CreateCondBr(builder.CreateICmpEQ(warp_vertex_id, zero_const), dispatch, return_);
      builder.SetInsertPoint(dispatch);
      builder.CreateStore(instance_id, builder.CreateConstInBoundsGEP1_32(types._int, payload, 0));
      builder.CreateStore(warp_id, builder.CreateConstInBoundsGEP1_32(types._int, payload, 1));
      builder.CreateStore(prim_ballot32, builder.CreateConstInBoundsGEP1_32(types._int, payload, 2));
      auto *word_hi = builder.CreateSub(builder.getInt32(32), air.CreateCountZero(prim_ballot32, false));
      auto *highest_prim_p1 = builder.CreateSelect(
          builder.CreateICmpNE(prim_ballot32, zero_const), word_hi, zero_const
      );
      emit_mesh_grid_dispatch(highest_prim_p1);
      builder.CreateBr(return_);
    } else {
      auto *prim_words_ty = llvm::ArrayType::get(types._int, warp_cfg.num_mask_words);
      auto *prim_words = new llvm::GlobalVariable(
          module, prim_words_ty, false, llvm::GlobalValue::InternalLinkage,
          llvm::UndefValue::get(prim_words_ty), "gs_obj_prim_words", nullptr,
          llvm::GlobalValue::NotThreadLocal, (uint32_t)air::AddressSpace::threadgroup
      );
      prim_words->setAlignment(llvm::Align(4));
      auto *should_store = builder.CreateAnd(
          builder.CreateICmpEQ(lane_id, zero_const),
          builder.CreateICmpULT(sg_id, builder.getInt32(warp_cfg.num_mask_words))
      );
      auto *store_prim_bb = llvm::BasicBlock::Create(context, "gs_obj_prim_store", function);
      auto *after_prim_bb = llvm::BasicBlock::Create(context, "gs_obj_prim_after", function);
      builder.CreateCondBr(should_store, store_prim_bb, after_prim_bb);
      builder.SetInsertPoint(store_prim_bb);
      builder.CreateStore(prim_ballot32, builder.CreateGEP(prim_words_ty, prim_words, {zero_const, sg_id}));
      builder.CreateStore(
          prim_ballot32, builder.CreateGEP(types._int, payload, {builder.CreateAdd(sg_id, two_const)})
      );
      builder.CreateBr(after_prim_bb);

      builder.SetInsertPoint(after_prim_bb);
      air.CreateBarrier(llvm::air::MemFlags::Threadgroup);
      builder.CreateCondBr(builder.CreateICmpEQ(warp_vertex_id, zero_const), dispatch, return_);
      builder.SetInsertPoint(dispatch);

      builder.CreateStore(instance_id, builder.CreateConstInBoundsGEP1_32(types._int, payload, 0));
      builder.CreateStore(warp_id, builder.CreateConstInBoundsGEP1_32(types._int, payload, 1));
      pvalue highest_prim_p1 = zero_const;
      for (uint32_t w = 0; w < warp_cfg.num_mask_words; w++) {
        auto *mask_w = builder.CreateLoad(
            types._int, builder.CreateConstInBoundsGEP2_32(prim_words_ty, prim_words, 0, w)
        );
        auto *word_hi = builder.CreateSub(builder.getInt32(32), air.CreateCountZero(mask_w, false));
        auto *cand = builder.CreateAdd(builder.getInt32(w * 32u), word_hi);
        highest_prim_p1 = builder.CreateSelect(
            builder.CreateICmpNE(mask_w, zero_const), cand, highest_prim_p1
        );
      }
      emit_mesh_grid_dispatch(highest_prim_p1);
      builder.CreateBr(return_);
    }
  }

  builder.SetInsertPoint(return_);

  builder.CreateRetVoid();

  module.getOrInsertNamedMetadata("air.object")->addOperand(function_metadata);
  return llvm::Error::success();
};

} // namespace dxmt::dxbc
