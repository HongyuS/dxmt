#include "air_signature.hpp"
#include "airconv_error.hpp"
#include "dxbc_converter.hpp"
#include "dxil_converter.hpp"
#include "nt/air_builder.hpp"
#include "nt/dxbc_converter_base.hpp"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Value.h"
#include "llvm/Support/AtomicOrdering.h"
#include <algorithm>

namespace dxmt::dxbc {

namespace {

enum class TsTopoKind : uint32_t {
  TriangleCW = 0,
  TriangleCCW = 1,
  Line = 2,
  Point = 3,
};

TessellatorPartitioning
get_partitioning(SM50ShaderInternal *pHullStage) {
  switch (pHullStage->tessellation_partition) {
  case microsoft::D3D11_SB_TESSELLATOR_PARTITIONING_POW2:
    return TessellatorPartitioning::pow2;
  case microsoft::D3D11_SB_TESSELLATOR_PARTITIONING_FRACTIONAL_ODD:
    return TessellatorPartitioning::fractional_odd;
  case microsoft::D3D11_SB_TESSELLATOR_PARTITIONING_FRACTIONAL_EVEN:
    return TessellatorPartitioning::fractional_even;
  default:
    return TessellatorPartitioning::integer;
  }
}

TsTopoKind
get_topo_kind(SM50ShaderInternal *pHullStage) {
  switch (pHullStage->tessellator_output_primitive) {
  case microsoft::D3D11_SB_TESSELLATOR_OUTPUT_LINE:
    return TsTopoKind::Line;
  case microsoft::D3D11_SB_TESSELLATOR_OUTPUT_TRIANGLE_CW:
    return TsTopoKind::TriangleCW;
  case microsoft::D3D11_SB_TESSELLATOR_OUTPUT_TRIANGLE_CCW:
    return TsTopoKind::TriangleCCW;
  default:
    return TsTopoKind::Point;
  }
}

const char *
get_partition_suffix(TessellatorPartitioning p) {
  switch (p) {
  case TessellatorPartitioning::integer:
    return "integer";
  case TessellatorPartitioning::pow2:
    return "pow2";
  case TessellatorPartitioning::fractional_odd:
    return "odd";
  case TessellatorPartitioning::fractional_even:
    return "even";
  }
  return "integer";
}

uint32_t
get_desc_u32s(uint32_t domain, TessellatorPartitioning part) {
  if (part == TessellatorPartitioning::integer || part == TessellatorPartitioning::pow2)
    return 2u;
  switch (domain) {
  case microsoft::D3D11_SB_TESSELLATOR_DOMAIN_QUAD:
    return 7u;
  case microsoft::D3D11_SB_TESSELLATOR_DOMAIN_ISOLINE:
    return 3u;
  default:
    return 5u;
  }
}

uint32_t
get_integer_factor(float factor, SM50ShaderInternal *pHullStage) {
  uint32_t integer_factor = 0;
  switch (pHullStage->tessellation_partition) {
  case microsoft::D3D11_SB_TESSELLATOR_PARTITIONING_UNDEFINED:
    return 1;
  case microsoft::D3D11_SB_TESSELLATOR_PARTITIONING_INTEGER: {
    factor = std::clamp<float>(factor, 1.0f, 64.0f);
    integer_factor = (uint32_t)std::ceil(factor);
    break;
  }
  case microsoft::D3D11_SB_TESSELLATOR_PARTITIONING_POW2: {
    uint32_t c = (uint32_t)std::ceil(std::clamp<float>(factor, 1.0f, 64.0f));
    integer_factor = c <= 1u ? 1u : (1u << (32 - __builtin_clz(c - 1u)));
    break;
  }
  case microsoft::D3D11_SB_TESSELLATOR_PARTITIONING_FRACTIONAL_ODD: {
    factor = std::clamp<float>(factor, 1.0f, 63.0f);
    integer_factor = (uint32_t)std::ceil(factor);
    integer_factor = (integer_factor & 1u) ? integer_factor : integer_factor + 1u;
    break;
  }
  case microsoft::D3D11_SB_TESSELLATOR_PARTITIONING_FRACTIONAL_EVEN: {
    factor = std::clamp<float>(factor, 2.0f, 64.0f);
    integer_factor = (uint32_t)std::ceil(factor);
    integer_factor = (integer_factor & 1u) ? integer_factor + 1u : integer_factor;
    break;
  }
  }
  return std::clamp(integer_factor, 1u, 64u);
}

std::pair<float, uint32_t>
get_final_maxtessfactor(SM50ShaderInternal *pHullStage, SM50_SHADER_COMPILATION_ARGUMENT_DATA *pArgs) {
  float maxtessfactor = pHullStage->max_tesselation_factor;
  uint32_t maxtessfactor_int = get_integer_factor(maxtessfactor, pHullStage);
  SM50_SHADER_PSO_TESSELLATOR_DATA *pso_tess = nullptr;
  if (args_get_data<SM50_SHADER_PSO_TESSELLATOR, SM50_SHADER_PSO_TESSELLATOR_DATA>(pArgs, &pso_tess) &&
      pso_tess->max_potential_tess_factor > 0 && maxtessfactor_int > pso_tess->max_potential_tess_factor) {
    maxtessfactor = (float)pso_tess->max_potential_tess_factor;
    do {
      maxtessfactor_int = get_integer_factor(maxtessfactor, pHullStage);
      if (maxtessfactor_int <= pso_tess->max_potential_tess_factor)
        return {maxtessfactor, maxtessfactor_int};
      maxtessfactor = maxtessfactor - 1.0f;
    } while (maxtessfactor > 1.0f);
    auto minimal_factor = get_integer_factor(1.0f, pHullStage);
    return {(float)minimal_factor, minimal_factor};
  }
  return {maxtessfactor, maxtessfactor_int};
}

struct TsResolvedConfig {
  float final_max_tess_factor;
  uint32_t max_tess_factor_int;
  uint32_t threads_per_patch;
  uint32_t patch_per_group;
  uint32_t mesh_tg_size;
  uint32_t max_verts;
  uint32_t mesh_stride;
  uint32_t pc_reg_count;
  uint32_t desc_u32s;
  uint32_t max_slots_per_patch;
  uint32_t max_mesh_grid;
  TessellatorPartitioning partition;
  TsTopoKind topo;
};

TsResolvedConfig
resolve_ts_config(
    SM50ShaderInternal *pHullStage, SM50ShaderInternal *pDomainStage, SM50_SHADER_COMPILATION_ARGUMENT_DATA *pArgs,
    bool has_prim_out
) {
  TsResolvedConfig cfg{};
  auto [max_f, max_f_int] = get_final_maxtessfactor(pHullStage, pArgs);
  cfg.final_max_tess_factor = max_f;
  cfg.max_tess_factor_int = max_f_int;
  cfg.partition = get_partitioning(pHullStage);
  cfg.topo = get_topo_kind(pHullStage);
  cfg.desc_u32s = get_desc_u32s(pHullStage->tessellation_domain, cfg.partition);
  cfg.threads_per_patch = std::max(1u, pHullStage->hull_maximum_threads_per_patch);
  cfg.max_slots_per_patch = compute_ts_max_slots_per_patch(
      pHullStage->tessellation_domain, pHullStage->tessellator_output_primitive, max_f_int
  );

  SM50_SHADER_PSO_TESSELLATOR_DATA *pso_tess = nullptr;
  args_get_data<SM50_SHADER_PSO_TESSELLATOR, SM50_SHADER_PSO_TESSELLATOR_DATA>(pArgs, &pso_tess);

  (void)pDomainStage;
  (void)has_prim_out;
  if (pso_tess && pso_tess->mesh_tg_size >= 3u) {
    cfg.mesh_tg_size = pso_tess->mesh_tg_size;
  } else {
    // D3D12 / legacy callers dispatch {32, 1, 1} mesh TGs; Object and Mesh MUST match!
    cfg.mesh_tg_size = 32u;
  }

  cfg.max_verts = cfg.mesh_tg_size;

  if (cfg.topo == TsTopoKind::Point) {
    cfg.mesh_stride = cfg.max_verts;
  } else if (cfg.topo == TsTopoKind::Line) {
    cfg.mesh_stride = std::max(1u, cfg.max_verts - 1u);
  } else {
    cfg.mesh_stride = std::max(1u, cfg.max_verts - 2u);
  }

  if (pso_tess && pso_tess->ds_pc_reg_count_plus_one > 0u) {
    cfg.pc_reg_count = std::min(pso_tess->ds_pc_reg_count_plus_one - 1u, pHullStage->max_patch_constant_output_register);
  } else {
    cfg.pc_reg_count = pHullStage->max_patch_constant_output_register;
  }

  if (pso_tess && pso_tess->patch_per_group >= 1u) {
    cfg.threads_per_patch = std::max(1u, pHullStage->hull_maximum_threads_per_patch);
    cfg.patch_per_group = std::min(pso_tess->patch_per_group, 64u);
  } else {
    // D3D12 / legacy fallback: match ref_hs.ThreadsPerPatch and PatchPerGroup = 32 / ThreadsPerPatch
    auto [d3d12_tpp, d3d12_ppg] = compute_d3d12_ts_patch_group(pHullStage);
    cfg.threads_per_patch = d3d12_tpp;
    cfg.patch_per_group = d3d12_ppg;
  }

  uint32_t total_max_slots = cfg.patch_per_group * cfg.max_slots_per_patch;
  uint32_t raw_grid;
  if (cfg.topo == TsTopoKind::Point) {
    raw_grid = (total_max_slots + cfg.mesh_stride - 1u) / cfg.mesh_stride;
  } else if (cfg.topo == TsTopoKind::Line) {
    raw_grid = (total_max_slots <= 2u) ? 1u : ((total_max_slots - 2u) / cfg.mesh_stride + 1u);
  } else {
    raw_grid = (total_max_slots <= 3u) ? 1u : ((total_max_slots - 3u) / cfg.mesh_stride + 1u);
  }
  cfg.max_mesh_grid = std::clamp(raw_grid, 1u, 1024u);

  return cfg;
}

struct TsPayloadLayout {
  llvm::StructType *struct_type = nullptr;
  llvm::ArrayType *hs_cp_point_type = nullptr;
  llvm::ArrayType *hs_cp_patch_type_float = nullptr;
  llvm::ArrayType *pc_patch_type = nullptr;
  llvm::ArrayType *pc_patch_type_float = nullptr;
  uint32_t struct_size = 0;
  int hdr_idx = 0;
  int cp_idx = -1;
  int pc_idx = -1;
  int prefix_idx = -1;
  int desc_idx = -1;
};

TsPayloadLayout
build_ts_payload_layout(
    llvm::LLVMContext &context, llvm::Module &module, air::AirType &types, SM50ShaderInternal *pHullStage,
    const TsResolvedConfig &cfg
) {
  TsPayloadLayout layout{};
  std::vector<llvm::Type *> fields;

  // Field 0: header [4 x i32] (16 B, 16-byte aligned)
  layout.hdr_idx = (int)fields.size();
  fields.push_back(llvm::ArrayType::get(types._int, 4));

  // Optional CP field: [P x [out_cp x [max_hs_out_reg x <4 x i32>]]]
  if (pHullStage->output_control_point_count > 0 && pHullStage->max_output_register > 0) {
    layout.hs_cp_point_type = llvm::ArrayType::get(types._int4, pHullStage->max_output_register);
    auto cp_patch_type = llvm::ArrayType::get(layout.hs_cp_point_type, pHullStage->output_control_point_count);
    auto cp_group_type = llvm::ArrayType::get(cp_patch_type, cfg.patch_per_group);
    auto cp_point_float = llvm::ArrayType::get(types._float4, pHullStage->max_output_register);
    layout.hs_cp_patch_type_float = llvm::ArrayType::get(cp_point_float, pHullStage->output_control_point_count);
    layout.cp_idx = (int)fields.size();
    fields.push_back(cp_group_type);
  }

  // Optional PC field: [P x [pc_reg_count x <4 x i32>]]
  if (cfg.pc_reg_count > 0) {
    layout.pc_patch_type = llvm::ArrayType::get(types._int4, cfg.pc_reg_count);
    layout.pc_patch_type_float = llvm::ArrayType::get(types._float4, cfg.pc_reg_count);
    auto pc_group_type = llvm::ArrayType::get(layout.pc_patch_type, cfg.patch_per_group);
    layout.pc_idx = (int)fields.size();
    fields.push_back(pc_group_type);
  }

  // Prefix sum table: [P x i32]
  layout.prefix_idx = (int)fields.size();
  fields.push_back(llvm::ArrayType::get(types._int, cfg.patch_per_group));

  // Compact patch tessellation descriptors: [P * desc_u32s x i32]
  layout.desc_idx = (int)fields.size();
  fields.push_back(llvm::ArrayType::get(types._int, cfg.patch_per_group * cfg.desc_u32s));

  layout.struct_type = llvm::StructType::create(context, fields, "ts_payload", true);
  uint32_t raw_size = (uint32_t)module.getDataLayout().getTypeAllocSize(layout.struct_type);
  layout.struct_size = (raw_size + 15u) & ~15u;
  return layout;
}

llvm::StructType *
get_decode_result_struct_type(llvm::LLVMContext &context, llvm::air::AIRBuilder &air) {
  auto *ty = llvm::StructType::getTypeByName(context, "struct.ts_decode_result");
  if (!ty) {
    ty = llvm::StructType::create(
        context, {air.getFloatTy(), air.getFloatTy(), air.getFloatTy(), air.getIntTy(), air.getIntTy()},
        "struct.ts_decode_result"
    );
  }
  return ty;
}

llvm::Value *
emit_eval_patch_call(
    llvm::IRBuilder<> &builder, llvm::air::AIRBuilder &air, llvm::Module &module, SM50ShaderInternal *pHullStage,
    const TsResolvedConfig &cfg, llvm::Value *orig_p, llvm::Value *max_f, const std::array<llvm::Value *, 6> &tf,
    llvm::Value *tg_desc_ptr
) {
  using namespace llvm;
  auto &ctx = air.getContext();
  auto attrs = AttributeList::get(
      ctx, {{~0U, Attribute::get(ctx, Attribute::AttrKind::NoUnwind)},
            {~0U, Attribute::get(ctx, Attribute::AttrKind::WillReturn)}}
  );

  std::string fn_name = "dxmt.ts.eval.";
  SmallVector<Value *, 10> ops;
  SmallVector<Type *, 10> tys;
  const char *part_str = get_partition_suffix(cfg.partition);
  const char *prim_str = (cfg.topo == TsTopoKind::Point) ? ".point" : ".tri";

  ops.push_back(orig_p);
  ops.push_back(max_f);
  switch (pHullStage->tessellation_domain) {
  case microsoft::D3D11_SB_TESSELLATOR_DOMAIN_ISOLINE:
    fn_name += "iso.";
    fn_name += part_str;
    ops.push_back(tf[0]); // detail
    ops.push_back(tf[1]); // density
    break;
  case microsoft::D3D11_SB_TESSELLATOR_DOMAIN_QUAD:
    fn_name += "quad.";
    fn_name += part_str;
    fn_name += prim_str;
    ops.push_back(tf[4]); // in0
    ops.push_back(tf[5]); // in1
    ops.push_back(tf[0]); // out0
    ops.push_back(tf[1]); // out1
    ops.push_back(tf[2]); // out2
    ops.push_back(tf[3]); // out3
    break;
  default:
    fn_name += "tri.";
    fn_name += part_str;
    fn_name += prim_str;
    ops.push_back(tf[3]); // in0
    ops.push_back(tf[0]); // out0
    ops.push_back(tf[1]); // out1
    ops.push_back(tf[2]); // out2
    break;
  }
  ops.push_back(tg_desc_ptr);

  for (auto *v : ops)
    tys.push_back(v->getType());

  auto fn = module.getOrInsertFunction(fn_name, FunctionType::get(air.getIntTy(), tys, false), attrs);
  return builder.CreateCall(fn, ops);
}

llvm::Value *
emit_prefix_sum_compact_call(
    llvm::IRBuilder<> &builder, llvm::air::AIRBuilder &air, llvm::Module &module, llvm::Value *flat_tid,
    const TsResolvedConfig &cfg, llvm::Value *batched_patch_start, llvm::Value *tg_slots_ptr,
    llvm::Value *tg_desc_ptr, llvm::Value *tg_sg_scratch_ptr, llvm::Value *payload_hdr_ptr,
    llvm::Value *payload_prefix_ptr, llvm::Value *payload_desc_ptr
) {
  using namespace llvm;
  auto &ctx = air.getContext();
  auto attrs = AttributeList::get(
      ctx, {{~0U, Attribute::get(ctx, Attribute::AttrKind::NoUnwind)},
            {~0U, Attribute::get(ctx, Attribute::AttrKind::Convergent)}}
  );

  SmallVector<Value *, 12> ops = {
      flat_tid,
      air.getInt(cfg.patch_per_group),
      air.getInt(cfg.desc_u32s),
      air.getInt(cfg.mesh_stride),
      air.getInt((uint32_t)cfg.topo),
      batched_patch_start,
      tg_slots_ptr,
      tg_desc_ptr,
      tg_sg_scratch_ptr,
      payload_hdr_ptr,
      payload_prefix_ptr,
      payload_desc_ptr,
  };
  SmallVector<Type *, 12> tys;
  for (auto *v : ops)
    tys.push_back(v->getType());

  auto fn = module.getOrInsertFunction(
      "dxmt.ts.prefix_sum_compact", FunctionType::get(air.getIntTy(), tys, false), attrs
  );
  return builder.CreateCall(fn, ops);
}

llvm::Value *
emit_decode_slot_call(
    llvm::IRBuilder<> &builder, llvm::air::AIRBuilder &air, llvm::Module &module, SM50ShaderInternal *pHullStage,
    const TsResolvedConfig &cfg, llvm::Value *global_slot, llvm::Value *tid, llvm::Value *payload_hdr_ptr,
    llvm::Value *payload_prefix_ptr, llvm::Value *payload_desc_ptr
) {
  using namespace llvm;
  auto &ctx = air.getContext();
  auto attrs = AttributeList::get(
      ctx, {{~0U, Attribute::get(ctx, Attribute::AttrKind::NoUnwind)},
            {~0U, Attribute::get(ctx, Attribute::AttrKind::WillReturn)},
            {~0U, Attribute::get(ctx, Attribute::AttrKind::ReadOnly)}}
  );

  std::string fn_name = "dxmt.ts.decode.";
  switch (pHullStage->tessellation_domain) {
  case microsoft::D3D11_SB_TESSELLATOR_DOMAIN_ISOLINE:
    fn_name += "iso.";
    break;
  case microsoft::D3D11_SB_TESSELLATOR_DOMAIN_QUAD:
    fn_name += "quad.";
    break;
  default:
    fn_name += "tri.";
    break;
  }
  fn_name += get_partition_suffix(cfg.partition);
  switch (cfg.topo) {
  case TsTopoKind::TriangleCW:
    fn_name += ".cw";
    break;
  case TsTopoKind::TriangleCCW:
    fn_name += ".ccw";
    break;
  case TsTopoKind::Line:
    fn_name += ".line";
    break;
  case TsTopoKind::Point:
    fn_name += ".point";
    break;
  }

  SmallVector<Value *, 6> ops = {
      global_slot, tid, air.getInt(cfg.mesh_stride), payload_hdr_ptr, payload_prefix_ptr, payload_desc_ptr,
  };
  SmallVector<Type *, 6> tys;
  for (auto *v : ops)
    tys.push_back(v->getType());

  auto *ret_ty = get_decode_result_struct_type(ctx, air);
  auto fn = module.getOrInsertFunction(fn_name, FunctionType::get(ret_ty, tys, false), attrs);
  return builder.CreateCall(fn, ops);
}

llvm::Value *
emit_prims_call(
    llvm::IRBuilder<> &builder, llvm::air::AIRBuilder &air, llvm::Module &module, const TsResolvedConfig &cfg,
    llvm::Value *flags, llvm::Value *tid, llvm::Value *tg_x, llvm::Value *sg_sums_ptr, llvm::Value *payload_hdr_ptr
) {
  using namespace llvm;
  auto &ctx = air.getContext();
  if (cfg.topo == TsTopoKind::Point) {
    auto attrs = AttributeList::get(
        ctx, {{~0U, Attribute::get(ctx, Attribute::AttrKind::NoUnwind)},
              {~0U, Attribute::get(ctx, Attribute::AttrKind::WillReturn)}}
    );
    SmallVector<Value *, 6> ops = {flags, tid, air.getInt(cfg.mesh_tg_size), tg_x, payload_hdr_ptr, air.getMeshHandle()};
    SmallVector<Type *, 6> tys;
    for (auto *v : ops)
      tys.push_back(v->getType());
    auto fn = module.getOrInsertFunction(
        "dxmt.ts.emit_prims.point", FunctionType::get(air.getIntTy(), tys, false), attrs
    );
    return builder.CreateCall(fn, ops);
  }

  auto attrs = AttributeList::get(
      ctx, {{~0U, Attribute::get(ctx, Attribute::AttrKind::NoUnwind)},
            {~0U, Attribute::get(ctx, Attribute::AttrKind::Convergent)}}
  );
  const char *fn_name = (cfg.topo == TsTopoKind::Line) ? "dxmt.ts.emit_prims.line" : "dxmt.ts.emit_prims.tri";
  SmallVector<Value *, 5> ops = {flags, tid, air.getInt(cfg.mesh_tg_size), sg_sums_ptr, air.getMeshHandle()};
  SmallVector<Type *, 5> tys;
  for (auto *v : ops)
    tys.push_back(v->getType());
  auto fn = module.getOrInsertFunction(fn_name, FunctionType::get(air.getIntTy(), tys, false), attrs);
  return builder.CreateCall(fn, ops);
}

} // namespace

uint32_t
compute_ts_mesh_tg_size(
    uint32_t ds_max_output_register, uint32_t clip_distance_scalars, bool has_prim_out, bool is_point
) {
  uint32_t v_bytes = std::max(1u, ds_max_output_register) * 16u + clip_distance_scalars * 4u + (is_point ? 4u : 0u);
  uint32_t p_bytes = has_prim_out ? 8u : 0u;
  uint32_t vp_bytes = v_bytes + p_bytes + 4u; // +4B index overhead per vert/prim
  // Match Apple 6 KB target mesh output per TG (16,256 B hard cap); allow <32 threads for 30..32-reg DS
  uint32_t hard_cap = 16256u / vp_bytes;
  if (hard_cap < 32u) {
    return std::max(3u, hard_cap);
  }
  uint32_t target = std::max(32u, 6144u / vp_bytes);
  uint32_t n = std::min({hard_cap, target, 256u}) & ~31u;
  return std::max(32u, n);
}

std::pair<uint32_t, uint32_t>
compute_d3d12_ts_patch_group(SM50ShaderInternal *pHullStage) {
  uint32_t raw_tpp = std::max(1u, pHullStage->hull_maximum_threads_per_patch);
  uint32_t pow2_tpp = (raw_tpp <= 1u) ? 1u : (1u << (32 - __builtin_clz(raw_tpp - 1u)));
  if (pow2_tpp > 32u) {
    return {32u, 1u};
  }
  uint32_t patch_per_group = 32u / pow2_tpp;
  uint32_t max_f_int = get_integer_factor(pHullStage->max_tesselation_factor, pHullStage);
  uint32_t max_slots = compute_ts_max_slots_per_patch(
      pHullStage->tessellation_domain, pHullStage->tessellator_output_primitive, max_f_int
  );
  TsTopoKind topo = get_topo_kind(pHullStage);
  uint32_t mesh_stride = (topo == TsTopoKind::Point) ? 32u : (topo == TsTopoKind::Line ? 31u : 30u);
  uint32_t max_by_grid = std::max(1u, (1024u * mesh_stride) / std::max(1u, max_slots));
  while (patch_per_group > 1u &&
         (estimate_payload_size(pHullStage, pHullStage->max_tesselation_factor, patch_per_group) > 16256u ||
          patch_per_group > max_by_grid)) {
    patch_per_group >>= 1;
  }
  return {32u / patch_per_group, patch_per_group};
}

uint32_t
compute_ts_max_slots_per_patch(uint32_t domain, uint32_t output_primitive, uint32_t max_tess_factor_int) {
  uint32_t f = std::clamp(max_tess_factor_int, 1u, 64u);
  uint32_t f2 = (f + 1u) & ~1u;
  bool is_point = (output_primitive == microsoft::D3D11_SB_TESSELLATOR_OUTPUT_POINT);

  switch (domain) {
  case microsoft::D3D11_SB_TESSELLATOR_DOMAIN_ISOLINE:
    return f * (f + 1u);
  case microsoft::D3D11_SB_TESSELLATOR_DOMAIN_QUAD:
    if (is_point)
      return (f + 1u) * (f + 1u);
    return 4u * f2 * (f2 / 2u + 1u) + 8u;
  default: // TRI
    if (is_point)
      return 3u * f * (f / 2u) + 3u * f + 3u;
    return 3u * f2 * (f2 / 2u + 1u) + 6u;
  }
}

size_t
estimate_payload_size(SM50ShaderInternal *pHullStage, float factor, uint32_t patch_per_group) {
  (void)factor;
  auto cp_size_per_patch =
      sizeof(uint32_t) * 4u * pHullStage->max_output_register * pHullStage->output_control_point_count;
  auto pc_size_per_patch = sizeof(uint32_t) * 4u * pHullStage->max_patch_constant_output_register;
  auto desc_u32s = get_desc_u32s(pHullStage->tessellation_domain, get_partitioning(pHullStage));
  size_t per_patch = cp_size_per_patch + pc_size_per_patch + sizeof(uint32_t) + desc_u32s * sizeof(uint32_t);
  size_t raw = 16u + per_patch * patch_per_group;
  return (raw + 15u) & ~size_t(15u);
}

size_t
estimate_mesh_size(SM50ShaderInternal *pDomainStage, uint32_t max_potential_factor_int) {
  (void)max_potential_factor_int;
  uint32_t tg = compute_ts_mesh_tg_size(
      pDomainStage->max_output_register, (uint32_t)pDomainStage->clip_distance_scalars.size(), false, false
  );
  size_t size_per_vertex = std::max(1u, pDomainStage->max_output_register) * 16u;
  return (size_t)tg * size_per_vertex;
}

llvm::Error
convert_dxbc_vertex_hull_shader(
    SM50ShaderInternal *pVertexStage, SM50ShaderInternal *pHullStage, const char *name, llvm::LLVMContext &context,
    llvm::Module &module, SM50_SHADER_COMPILATION_ARGUMENT_DATA *pArgs
) {
  using namespace microsoft;

  auto func_signature = pHullStage->func_signature;
  auto &vertex_shader_info = pVertexStage->shader_info;
  auto &hull_shader_info = pHullStage->shader_info;

  uint32_t max_vs_input_register = pVertexStage->max_input_register;
  uint32_t max_vs_output_register = pVertexStage->max_output_register;
  for (auto &out : pVertexStage->output_signature) {
    max_vs_output_register = std::max(max_vs_output_register, out.reg() + 1);
  }
  uint32_t max_hs_output_register = pHullStage->max_output_register;
  uint32_t max_patch_constant_output_register = pHullStage->max_patch_constant_output_register;

  auto cfg = resolve_ts_config(pHullStage, nullptr, pArgs, false);

  SM50_SHADER_METAL_VERSION metal_version = SM50_SHADER_METAL_310;
  SM50_SHADER_FLAG shader_flags = {};
  SM50_SHADER_COMMON_DATA *sm50_common = nullptr;
  if (args_get_data<SM50_SHADER_COMMON, SM50_SHADER_COMMON_DATA>(pArgs, &sm50_common)) {
    metal_version = sm50_common->metal_version;
    shader_flags = sm50_common->flags;
  }
  SM50_SHADER_IA_INPUT_LAYOUT_DATA *ia_layout = nullptr;
  args_get_data<SM50_SHADER_IA_INPUT_LAYOUT, SM50_SHADER_IA_INPUT_LAYOUT_DATA>(pArgs, &ia_layout);
  SM50_SHADER_ROOT_SIGNATURE_DATA *rootsig = nullptr;
  args_get_data<SM50_SHADER_ROOT_SIGNATURE, SM50_SHADER_ROOT_SIGNATURE_DATA>(pArgs, &rootsig);
  SM50_SHADER_ROOT_SIGNATURE_DATA *rootsig_vs = nullptr;
  args_get_data<SM50_SHADER_ROOT_SIGNATURE2, SM50_SHADER_ROOT_SIGNATURE_DATA>(pArgs, &rootsig_vs);

  bool is_indexed_draw = ia_layout && ia_layout->index_buffer_format > 0;
  bool is_dynamic_ib = is_indexed_draw && ia_layout->index_buffer_format == SM50_INDEX_BUFFER_FORMAT_DYNAMIC;

  Prologues prologue_vs;
  Prologues prologue_hs;
  Epilogues epilogue_vs;
  Epilogues epilogue_hs;

  io_binding_map resource_map_vs;
  io_binding_map resource_map_hs;
  air::AirType types(context);

  {
    SignatureContext sig_ctx_vs(prologue_vs, epilogue_vs, func_signature, resource_map_vs);
    sig_ctx_vs.ia_layout = ia_layout;
    sig_ctx_vs.skip_vertex_output = true;
    for (auto &p : pVertexStage->signature_handlers) {
      p(sig_ctx_vs);
    }
    SignatureContext sig_ctx_hs(prologue_hs, epilogue_hs, func_signature, resource_map_hs);
    for (auto &p : pHullStage->signature_handlers) {
      p(sig_ctx_hs);
    }
  }

  auto binding_map = rootsig_vs ? setup_binding_rootsig(
                                      &vertex_shader_info, func_signature, module, D3D10_SB_VERTEX_SHADER,
                                      rootsig_vs->bytecode, rootsig_vs->bytecode_length
                                  )
                                : setup_binding_table2(
                                      &vertex_shader_info, func_signature, module, SM50_BINDING_INDEX_CONSTANT_BUFFER2,
                                      SM50_BINDING_INDEX_ARGUMENT_TABLE2
                                  );
  auto binding_map_hs = rootsig ? setup_binding_rootsig(
                                      &hull_shader_info, func_signature, module, D3D11_SB_HULL_SHADER,
                                      rootsig->bytecode, rootsig->bytecode_length
                                  )
                                : setup_binding_table2(&hull_shader_info, func_signature, module);

  uint32_t threads_per_patch = cfg.threads_per_patch;
  uint32_t patch_per_group = cfg.patch_per_group;
  uint32_t obj_tg_size = threads_per_patch * patch_per_group;
  bool patch_fits_single_simd = (threads_per_patch <= 32u) && ((32u % threads_per_patch) == 0u);

  auto layout = build_ts_payload_layout(context, module, types, pHullStage, cfg);

  func_signature.UseMaxWorkgroupSize(obj_tg_size);
  func_signature.UseMaxMeshWorkgroupSize(cfg.max_mesh_grid);

  uint32_t payload_idx = func_signature.DefineInput(air::InputPayload{.size = layout.struct_size});
  uint32_t thread_id_idx = func_signature.DefineInput(air::InputThreadPositionInThreadgroup{});
  uint32_t tg_id_idx = func_signature.DefineInput(air::InputThreadgroupPositionInGrid{});
  func_signature.DefineInput(air::InputMeshGridProperties{});
  uint32_t draw_argument_idx = func_signature.DefineInput(air::ArgumentBindingBuffer{
      .buffer_size = {},
      .location_index = SM50_BINDING_INDEX_DRAW_ARGUMENTS,
      .array_size = 0,
      .memory_access = air::MemoryAccess::read,
      .address_space = air::AddressSpace::constant,
      .type = is_indexed_draw
          ? is_dynamic_ib
              ? air::MSLWhateverStruct{"draw_indexed_dynamic_arguments", types._dxmt_draw_dyn_ib_arguments}
              : air::MSLWhateverStruct{"draw_indexed_arguments", types._dxmt_draw_indexed_arguments}
          : air::MSLWhateverStruct{"draw_arguments", types._dxmt_draw_arguments},
      .arg_name = "draw_arguments",
      .raster_order_group = {}
  });

  uint32_t index_buffer_idx = ~0u;
  if (is_indexed_draw && !is_dynamic_ib) {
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

  auto entry_bb_global = llvm::BasicBlock::Create(context, "entry", function);
  auto vertex_stage_end = llvm::BasicBlock::Create(context, "vertex_end", function);
  llvm::IRBuilder<> builder(entry_bb_global);
  llvm::raw_null_ostream nulldbg{};
  llvm::air::AIRBuilder air(
      {
          .sampleNaNToZero = bool(shader_flags & SM50_SHADER_FLAG_SAMPLE_NAN_TO_ZERO),
          .defuseFma = bool(shader_flags & SM50_SHADER_FLAG_DEFUSE_FMA),
      },
      builder, nulldbg
  );

  llvm::Value *instance_id = nullptr;
  llvm::Value *batched_patch_start = nullptr;
  llvm::Value *patch_id = nullptr;
  llvm::Value *patch_count = nullptr;
  llvm::Value *patch_valid = nullptr;

  setup_temp_register(&vertex_shader_info, resource_map_vs, types, module, builder);
  setup_temp_register(&hull_shader_info, resource_map_hs, types, module, builder);
  setup_immediate_constant_buffer(&vertex_shader_info, resource_map_vs, types, module, builder);
  setup_immediate_constant_buffer(&hull_shader_info, resource_map_hs, types, module, builder);

  auto output_reg_per_point_type = llvm::ArrayType::get(types._int4, max_vs_output_register);
  auto output_reg_per_patch_type =
      llvm::ArrayType::get(output_reg_per_point_type, pHullStage->input_control_point_count);
  auto output_reg_per_group_type = llvm::ArrayType::get(output_reg_per_patch_type, patch_per_group);
  auto output_reg_per_point_type_float = llvm::ArrayType::get(types._float4, max_vs_output_register);
  auto output_reg_per_patch_type_float =
      llvm::ArrayType::get(output_reg_per_point_type_float, pHullStage->input_control_point_count);

  llvm::GlobalVariable *vertex_out = new llvm::GlobalVariable(
      module, output_reg_per_group_type, false, llvm::GlobalValue::InternalLinkage,
      llvm::UndefValue::get(output_reg_per_group_type), "vertex_out_hull_in", nullptr,
      llvm::GlobalValue::NotThreadLocal, (uint32_t)air::AddressSpace::threadgroup
  );
  vertex_out->setAlignment(llvm::Align(4));

  auto hs_output_per_point_type = llvm::ArrayType::get(types._int4, max_hs_output_register);
  auto hs_output_per_patch_type =
      llvm::ArrayType::get(hs_output_per_point_type, pHullStage->output_control_point_count);
  auto hs_output_per_group_type = llvm::ArrayType::get(hs_output_per_patch_type, patch_per_group);
  auto hs_output_per_point_type_float = llvm::ArrayType::get(types._float4, max_hs_output_register);
  auto hs_output_per_patch_type_float =
      llvm::ArrayType::get(hs_output_per_point_type_float, pHullStage->output_control_point_count);

  auto hs_pcout_per_patch_type = llvm::ArrayType::get(types._int4, max_patch_constant_output_register);
  auto hs_pcout_per_group_type = llvm::ArrayType::get(hs_pcout_per_patch_type, patch_per_group);
  auto hs_pcout_per_patch_type_float = llvm::ArrayType::get(types._float4, max_patch_constant_output_register);

  // Threadgroup scratch for slot counts, compact descriptors, and 2-SIMD prefix sums
  auto tg_slots_ty = llvm::ArrayType::get(types._int, patch_per_group);
  auto *tg_slots = new llvm::GlobalVariable(
      module, tg_slots_ty, false, llvm::GlobalValue::InternalLinkage, llvm::UndefValue::get(tg_slots_ty),
      "ts_tg_slots", nullptr, llvm::GlobalValue::NotThreadLocal, (uint32_t)air::AddressSpace::threadgroup
  );
  tg_slots->setAlignment(llvm::Align(4));

  auto tg_desc_ty = llvm::ArrayType::get(types._int, patch_per_group * cfg.desc_u32s);
  auto *tg_desc = new llvm::GlobalVariable(
      module, tg_desc_ty, false, llvm::GlobalValue::InternalLinkage, llvm::UndefValue::get(tg_desc_ty), "ts_tg_desc",
      nullptr, llvm::GlobalValue::NotThreadLocal, (uint32_t)air::AddressSpace::threadgroup
  );
  tg_desc->setAlignment(llvm::Align(4));

  auto tg_sg_scratch_ty = llvm::ArrayType::get(types._int, 4);
  auto *tg_sg_scratch = new llvm::GlobalVariable(
      module, tg_sg_scratch_ty, false, llvm::GlobalValue::InternalLinkage, llvm::UndefValue::get(tg_sg_scratch_ty),
      "ts_tg_sg_scratch", nullptr, llvm::GlobalValue::NotThreadLocal, (uint32_t)air::AddressSpace::threadgroup
  );
  tg_sg_scratch->setAlignment(llvm::Align(4));

  auto thread_position_in_group = function->getArg(thread_id_idx);
  auto control_point_id_in_patch = builder.CreateExtractElement(thread_position_in_group, (uint32_t)0);
  auto patch_offset_in_group = builder.CreateExtractElement(thread_position_in_group, 1);
  auto flat_tid = builder.CreateAdd(
      builder.CreateMul(patch_offset_in_group, builder.getInt32(threads_per_patch)), control_point_id_in_patch
  );

  {
    /* Vertex Shader Zone */
    auto &resource_map = resource_map_vs;
    auto &prologue = prologue_vs;
    auto &epilogue = epilogue_vs;

    auto epilogue_bb = llvm::BasicBlock::Create(context, "epilogue_vertex", function);
    setup_metal_version(module, metal_version);

    auto index_check = llvm::BasicBlock::Create(context, "index_check", function);
    auto active = llvm::BasicBlock::Create(context, "active_vertex", function);

    auto threadgroup_position_in_grid = function->getArg(tg_id_idx);
    batched_patch_start = builder.CreateMul(
        builder.CreateExtractElement(threadgroup_position_in_grid, (uint32_t)0), builder.getInt32(patch_per_group)
    );
    patch_id = builder.CreateAdd(batched_patch_start, patch_offset_in_group);
    instance_id = builder.CreateExtractElement(threadgroup_position_in_grid, (uint32_t)1);
    auto control_point_index = builder.CreateAdd(
        builder.CreateMul(patch_id, builder.getInt32(pHullStage->input_control_point_count)), control_point_id_in_patch
    );

    auto draw_arguments = builder.CreateLoad(
        is_indexed_draw ? is_dynamic_ib ? types._dxmt_draw_dyn_ib_arguments : types._dxmt_draw_indexed_arguments
                        : types._dxmt_draw_arguments,
        function->getArg(draw_argument_idx)
    );

    patch_count = builder.CreateUDiv(
        builder.CreateExtractValue(draw_arguments, 0), builder.getInt32(pHullStage->input_control_point_count)
    );
    patch_valid = builder.CreateICmp(llvm::CmpInst::ICMP_ULT, patch_id, patch_count);

    resource_map.input.ptr_int4 = builder.CreateAlloca(llvm::ArrayType::get(types._int4, max_vs_input_register));
    resource_map.input.ptr_float4 = builder.CreateBitCast(
        resource_map.input.ptr_int4, llvm::ArrayType::get(types._float4, max_vs_input_register)->getPointerTo()
    );
    resource_map.input_element_count = max_vs_input_register;

    resource_map.output.ptr_int4 = builder.CreateGEP(
        output_reg_per_group_type, vertex_out, {builder.getInt32(0), patch_offset_in_group, control_point_id_in_patch}
    );
    resource_map.output.ptr_float4 = builder.CreateBitCast(
        resource_map.output.ptr_int4, output_reg_per_point_type_float->getPointerTo(vertex_out->getAddressSpace())
    );
    resource_map.output_element_count = max_vs_output_register;

    struct context ctx {
        .builder = builder,
        .air = air,
        .binding = *binding_map,
        .llvm = context,
        .module = module,
        .function = function,
        .resource = resource_map,
        .types = types,
        .pso_sample_mask = 0xffffffff,
        .shader_type = pVertexStage->shader_type,
        .metal_version = metal_version,
    };

    builder.CreateCondBr(
        builder.CreateLogicalAnd(
            builder.CreateICmp(
                llvm::CmpInst::ICMP_ULT, control_point_id_in_patch,
                builder.getInt32(pHullStage->input_control_point_count)
            ),
            patch_valid
        ),
        index_check, vertex_stage_end
    );
    builder.SetInsertPoint(index_check);

    if (is_dynamic_ib) {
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
      builder.CreateBr(active);
      {
        builder.SetInsertPoint(no_index);
        builder.CreateBr(finalize_index);
        vertex_id->addIncoming(control_point_index, no_index);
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
                {builder.CreateAdd(start_index, control_point_index)}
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
                {builder.CreateAdd(start_index, control_point_index)}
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
          builder.CreateGEP(
              index_buffer_element_type, index_buffer, {builder.CreateAdd(start_index, control_point_index)}
          )
      );
      resource_map.vertex_id = builder.CreateZExt(vertex_id, types._int);
      builder.CreateBr(active);
    } else {
      resource_map.vertex_id = control_point_index;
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
        pVertexStage->dxil ? dxil::convert_basicblocks(pVertexStage->dxil_entry, ctx, epilogue_bb)
                           : convert_basicblocks(pVertexStage->entry(), ctx, epilogue_bb);
    if (auto err = real_entry.takeError()) {
      return err;
    }
    builder.CreateBr(real_entry.get());

    builder.SetInsertPoint(epilogue_bb);
    auto epilogue_result = epilogue.Run(function->getReturnType(), io);
    if (auto err = epilogue_result.takeError()) {
      return err;
    }

    builder.CreateBr(vertex_stage_end);
    builder.SetInsertPoint(vertex_stage_end);

    // Simdgroup barrier when every patch sits strictly inside 1 32-lane SIMDgroup
    air.CreateBarrier(llvm::air::MemFlags::Threadgroup, patch_fits_single_simd);
  }

  {
    /* Hull Shader Zone */
    auto &resource_map = resource_map_hs;
    auto &prologue = prologue_hs;
    auto &epilogue = epilogue_hs;

    auto epilogue_bb = llvm::BasicBlock::Create(context, "epilogue_hull", function);
    auto payload = builder.CreateBitCast(function->getArg(payload_idx), layout.struct_type->getPointerTo(6));

    assert(pHullStage->input_control_point_count != ~0u);

    resource_map.input.ptr_int4 =
        builder.CreateGEP(output_reg_per_group_type, vertex_out, {builder.getInt32(0), patch_offset_in_group});
    resource_map.input.ptr_float4 = builder.CreateBitCast(
        resource_map.input.ptr_int4, output_reg_per_patch_type_float->getPointerTo(vertex_out->getAddressSpace())
    );
    resource_map.input_element_count = max_vs_output_register;
    resource_map.instance_id = instance_id;
    resource_map.patch_id = patch_id;

    resource_map.thread_id_in_patch = builder.CreateSelect(
        patch_valid, control_point_id_in_patch, builder.getInt32(0x7fffffff)
    );

    bool needs_cp_copy = false;
    if (hull_shader_info.no_control_point_phase_passthrough) {
      assert(pHullStage->output_control_point_count != ~0u);
      if (hull_shader_info.output_control_point_read) {
        llvm::GlobalVariable *control_point_phase_out = new llvm::GlobalVariable(
            module, hs_output_per_group_type, false, llvm::GlobalValue::InternalLinkage,
            llvm::UndefValue::get(hs_output_per_group_type), "hull_control_point_phase_out", nullptr,
            llvm::GlobalValue::NotThreadLocal, (uint32_t)air::AddressSpace::threadgroup
        );
        control_point_phase_out->setAlignment(llvm::Align(4));
        resource_map.output.ptr_int4 = builder.CreateGEP(
            hs_output_per_group_type, control_point_phase_out, {builder.getInt32(0), patch_offset_in_group}
        );
        if (layout.cp_idx >= 0) {
          resource_map.hull_cp_passthrough_dst = builder.CreateGEP(
              layout.struct_type, payload,
              {builder.getInt32(0), builder.getInt32(layout.cp_idx), patch_offset_in_group,
               resource_map.thread_id_in_patch}
          );
          resource_map.hull_cp_passthrough_src = builder.CreateGEP(
              hs_output_per_group_type, control_point_phase_out,
              {builder.getInt32(0), patch_offset_in_group, resource_map.thread_id_in_patch}
          );
          resource_map.hull_cp_passthrough_type = hs_output_per_point_type;
          needs_cp_copy = true;
        }
      } else if (layout.cp_idx >= 0) {
        resource_map.output.ptr_int4 = builder.CreateGEP(
            layout.struct_type, payload,
            {builder.getInt32(0), builder.getInt32(layout.cp_idx), patch_offset_in_group}
        );
      }
      if (resource_map.output.ptr_int4) {
        resource_map.output.ptr_float4 = builder.CreateBitCast(
            resource_map.output.ptr_int4,
            hs_output_per_patch_type_float->getPointerTo(
                cast<llvm::PointerType>(resource_map.output.ptr_int4->getType())->getPointerAddressSpace()
            )
        );
      }
      resource_map.output_element_count = max_hs_output_register;
    } else {
      if (max_vs_output_register < max_hs_output_register) {
        return llvm::make_error<UnsupportedFeature>(
            "Hull shader has control point phase pass-through, but vertex shader "
            "output signature doesn't match hull shader input signature."
        );
      }
      resource_map.output.ptr_float4 = resource_map.input.ptr_float4;
      resource_map.output.ptr_int4 = resource_map.input.ptr_int4;
      resource_map.output_element_count = resource_map.input_element_count;

      if (layout.cp_idx >= 0) {
        resource_map.hull_cp_passthrough_dst = builder.CreateGEP(
            layout.struct_type, payload,
            {builder.getInt32(0), builder.getInt32(layout.cp_idx), patch_offset_in_group,
             resource_map.thread_id_in_patch}
        );
        resource_map.hull_cp_passthrough_src = builder.CreateGEP(
            output_reg_per_group_type, vertex_out,
            {builder.getInt32(0), patch_offset_in_group, resource_map.thread_id_in_patch}
        );
        resource_map.hull_cp_passthrough_type = hs_output_per_point_type;
        needs_cp_copy = true;
      }
    }

    if (max_patch_constant_output_register) {
      llvm::GlobalVariable *patch_constant_out = new llvm::GlobalVariable(
          module, hs_pcout_per_group_type, false, llvm::GlobalValue::InternalLinkage,
          llvm::UndefValue::get(hs_pcout_per_group_type), "hull_patch_constant_out", nullptr,
          llvm::GlobalValue::NotThreadLocal, (uint32_t)air::AddressSpace::threadgroup
      );
      patch_constant_out->setAlignment(llvm::Align(4));
      resource_map.patch_constant_output.ptr_int4 =
          builder.CreateGEP(hs_pcout_per_group_type, patch_constant_out, {builder.getInt32(0), patch_offset_in_group});
      resource_map.patch_constant_output.ptr_float4 = builder.CreateBitCast(
          resource_map.patch_constant_output.ptr_int4,
          hs_pcout_per_patch_type_float->getPointerTo((uint32_t)air::AddressSpace::threadgroup)
      );
    }

    struct context ctx {
        .builder = builder,
        .air = air,
        .binding = *binding_map_hs,
        .llvm = context,
        .module = module,
        .function = function,
        .resource = resource_map,
        .types = types,
        .pso_sample_mask = 0xffffffff,
        .shader_type = pHullStage->shader_type,
        .metal_version = metal_version,
    };

    IOHelper io(air, function, types, resource_map);
    if (auto err = prologue.Run(io)) {
      return err;
    }
    llvm::Expected<llvm::BasicBlock *> real_entry =
        pHullStage->dxil ? dxil::convert_basicblocks(pHullStage->dxil_entry, ctx, epilogue_bb)
                         : convert_basicblocks(pHullStage->entry(), ctx, epilogue_bb);
    if (auto err = real_entry.takeError()) {
      return err;
    }
    builder.CreateBr(real_entry.get());

    builder.SetInsertPoint(epilogue_bb);

    // Phase 3A: Lane 0 of each patch evaluates tess factors & O(1) slot count (0 if culled!)
    auto eval_patch_bb = llvm::BasicBlock::Create(context, "eval_patch", function);
    auto eval_valid_bb = llvm::BasicBlock::Create(context, "eval_valid_patch", function);
    auto eval_invalid_bb = llvm::BasicBlock::Create(context, "eval_invalid_patch", function);
    auto after_eval_bb = llvm::BasicBlock::Create(context, "after_eval", function);

    builder.CreateCondBr(
        builder.CreateICmp(llvm::CmpInst::ICMP_EQ, control_point_id_in_patch, builder.getInt32(0)), eval_patch_bb,
        after_eval_bb
    );

    builder.SetInsertPoint(eval_patch_bb);
    builder.CreateCondBr(patch_valid, eval_valid_bb, eval_invalid_bb);

    builder.SetInsertPoint(eval_invalid_bb);
    builder.CreateStore(
        builder.getInt32(0), builder.CreateGEP(tg_slots_ty, tg_slots, {builder.getInt32(0), patch_offset_in_group})
    );
    builder.CreateBr(after_eval_bb);

    builder.SetInsertPoint(eval_valid_bb);
    auto epilogue_result = epilogue.Run(function->getReturnType(), io);
    if (auto err = epilogue_result.takeError()) {
      return err;
    }

    std::array<llvm::Value *, 6> raw_tess_factors;
    raw_tess_factors.fill(air.getFloat(0.0f));
    for (unsigned i = 0; i < pHullStage->patch_constant_scalars.size(); i++) {
      auto pc_scalar = pHullStage->patch_constant_scalars[i];
      if (pc_scalar.tess_factor_index >= 0 && pc_scalar.tess_factor_index < 6) {
        auto src_ptr = builder.CreateGEP(
            hs_pcout_per_patch_type, resource_map.patch_constant_output.ptr_int4,
            {builder.getInt32(0), builder.getInt32(pc_scalar.reg), builder.getInt32(pc_scalar.component)}
        );
        raw_tess_factors[pc_scalar.tess_factor_index] =
            builder.CreateBitCast(builder.CreateLoad(types._int, src_ptr), types._float);
      }
    }

    auto tg_desc_patch_ptr = builder.CreateGEP(
        tg_desc_ty, tg_desc,
        {builder.getInt32(0), builder.CreateMul(patch_offset_in_group, builder.getInt32(cfg.desc_u32s))}
    );
    auto slots = emit_eval_patch_call(
        builder, air, module, pHullStage, cfg, patch_offset_in_group, air.getFloat(cfg.final_max_tess_factor),
        raw_tess_factors, tg_desc_patch_ptr
    );
    builder.CreateStore(
        slots, builder.CreateGEP(tg_slots_ty, tg_slots, {builder.getInt32(0), patch_offset_in_group})
    );

    if (layout.pc_idx >= 0) {
      // Skip ALL PC payload writes for culled patches (slots == 0)!
      auto write_pc_bb = llvm::BasicBlock::Create(context, "write_pc", function);
      builder.CreateCondBr(builder.CreateICmpNE(slots, builder.getInt32(0)), write_pc_bb, after_eval_bb);

      builder.SetInsertPoint(write_pc_bb);
      auto max_tess_val = air.getFloat(cfg.final_max_tess_factor);
      // Copy only registers [0 .. cfg.pc_reg_count - 1] needed by DS directly into object_data!
      for (uint32_t r = 0; r < cfg.pc_reg_count; r++) {
        auto src_ptr = builder.CreateGEP(
            hs_pcout_per_patch_type, resource_map.patch_constant_output.ptr_int4,
            {builder.getInt32(0), builder.getInt32(r)}
        );
        auto dst_ptr = builder.CreateGEP(
            layout.struct_type, payload,
            {builder.getInt32(0), builder.getInt32(layout.pc_idx), patch_offset_in_group, builder.getInt32(r)}
        );
        builder.CreateStore(builder.CreateLoad(types._int4, src_ptr), dst_ptr);
      }
      // Clamp any SV_TessFactor components that DS reads
      for (auto &pc_scalar : pHullStage->patch_constant_scalars) {
        if (pc_scalar.tess_factor_index >= 0 && pc_scalar.tess_factor_index < 6 && pc_scalar.reg < cfg.pc_reg_count) {
          auto clamped = air.CreateFPBinOp(
              llvm::air::AIRBuilder::fmin, raw_tess_factors[pc_scalar.tess_factor_index], max_tess_val
          );
          auto dst_comp_ptr = builder.CreateGEP(
              layout.struct_type, payload,
              {builder.getInt32(0), builder.getInt32(layout.pc_idx), patch_offset_in_group,
               builder.getInt32(pc_scalar.reg), builder.getInt32(pc_scalar.component)}
          );
          builder.CreateStore(builder.CreateBitCast(clamped, types._int), dst_comp_ptr);
        }
      }
      builder.CreateBr(after_eval_bb);
    } else {
      builder.CreateBr(after_eval_bb);
    }

    builder.SetInsertPoint(after_eval_bb);
    // Synchronize tg_slots & tg_desc across all patches in the Object TG
    air.CreateBarrier(llvm::air::MemFlags::Threadgroup);

    // Phase 3B: Copy active CPs from TGSM -> payload (SKIPPING culled patches!)
    if (needs_cp_copy) {
      auto copy_cp_bb = llvm::BasicBlock::Create(context, "copy_active_cp", function);
      auto copy_cp_end = llvm::BasicBlock::Create(context, "copy_active_cp_end", function);
      auto patch_slots_val = builder.CreateLoad(
          types._int, builder.CreateGEP(tg_slots_ty, tg_slots, {builder.getInt32(0), patch_offset_in_group})
      );
      auto should_copy = builder.CreateLogicalAnd(
          builder.CreateICmp(
              llvm::CmpInst::ICMP_ULT, resource_map.thread_id_in_patch,
              builder.getInt32(pHullStage->output_control_point_count)
          ),
          builder.CreateICmpNE(patch_slots_val, builder.getInt32(0))
      );
      builder.CreateCondBr(should_copy, copy_cp_bb, copy_cp_end);

      builder.SetInsertPoint(copy_cp_bb);
      auto src = resource_map.hull_cp_passthrough_src;
      if (src->getType()->getNonOpaquePointerElementType() != resource_map.hull_cp_passthrough_type) {
        src = builder.CreateBitCast(
            src, resource_map.hull_cp_passthrough_type->getPointerTo(src->getType()->getPointerAddressSpace())
        );
      }
      builder.CreateStore(
          builder.CreateLoad(resource_map.hull_cp_passthrough_type, src), resource_map.hull_cp_passthrough_dst
      );
      builder.CreateBr(copy_cp_end);
      builder.SetInsertPoint(copy_cp_end);
    }

    // Phase 3C: Zero-atomic parallel SIMD/TG prefix sum + active compaction + mesh grid dispatch
    auto tg_slots_base = builder.CreateGEP(tg_slots_ty, tg_slots, {builder.getInt32(0), builder.getInt32(0)});
    auto tg_desc_base = builder.CreateGEP(tg_desc_ty, tg_desc, {builder.getInt32(0), builder.getInt32(0)});
    auto tg_sg_base = builder.CreateGEP(tg_sg_scratch_ty, tg_sg_scratch, {builder.getInt32(0), builder.getInt32(0)});
    auto payload_hdr_base = builder.CreateGEP(
        layout.struct_type, payload, {builder.getInt32(0), builder.getInt32(layout.hdr_idx), builder.getInt32(0)}
    );
    auto payload_prefix_base = builder.CreateGEP(
        layout.struct_type, payload, {builder.getInt32(0), builder.getInt32(layout.prefix_idx), builder.getInt32(0)}
    );
    auto payload_desc_base = builder.CreateGEP(
        layout.struct_type, payload, {builder.getInt32(0), builder.getInt32(layout.desc_idx), builder.getInt32(0)}
    );

    auto grid_x = emit_prefix_sum_compact_call(
        builder, air, module, flat_tid, cfg, batched_patch_start, tg_slots_base, tg_desc_base, tg_sg_base,
        payload_hdr_base, payload_prefix_base, payload_desc_base
    );

    auto dispatch_mesh_bb = llvm::BasicBlock::Create(context, "dispatch_mesh", function);
    auto real_return_bb = llvm::BasicBlock::Create(context, "real_return", function);
    builder.CreateCondBr(builder.CreateICmpEQ(flat_tid, builder.getInt32(0)), dispatch_mesh_bb, real_return_bb);

    builder.SetInsertPoint(dispatch_mesh_bb);
    llvm::Value *mesh_grid = air.getInt3(0, 1, 1);
    mesh_grid = builder.CreateInsertElement(mesh_grid, grid_x, (uint64_t)0);
    air.CreateSetMeshProperties(mesh_grid);
    builder.CreateBr(real_return_bb);

    builder.SetInsertPoint(real_return_bb);
  }

  air.CreateBarrier(llvm::air::MemFlags::Threadgroup);
  builder.CreateRetVoid();

  module.getOrInsertNamedMetadata("air.object")->addOperand(function_metadata);
  return llvm::Error::success();
}

llvm::Error
convert_dxbc_tesselator_domain_shader(
    SM50ShaderInternal *pShaderInternal, const char *name, SM50ShaderInternal *pHullStage, llvm::LLVMContext &context,
    llvm::Module &module, SM50_SHADER_COMPILATION_ARGUMENT_DATA *pArgs
) {
  using namespace microsoft;

  auto func_signature = pShaderInternal->func_signature;
  auto shader_info = &(pShaderInternal->shader_info);

  uint32_t max_input_register = pShaderInternal->max_input_register;
  uint32_t max_output_register = pShaderInternal->max_output_register;
  SM50_SHADER_GS_PASS_THROUGH_DATA *gs_passthrough = nullptr;
  bool rasterization_disabled =
      (args_get_data<SM50_SHADER_GS_PASS_THROUGH, SM50_SHADER_GS_PASS_THROUGH_DATA>(pArgs, &gs_passthrough) &&
       gs_passthrough->RasterizationDisabled);
  bool has_rta = gs_passthrough && gs_passthrough->Data.RenderTargetArrayIndexReg != 255;
  bool has_va = gs_passthrough && gs_passthrough->Data.ViewportArrayIndexReg != 255;

  SM50_SHADER_METAL_VERSION metal_version = SM50_SHADER_METAL_310;
  SM50_SHADER_FLAG shader_flags = {};
  SM50_SHADER_COMMON_DATA *sm50_common = nullptr;
  if (args_get_data<SM50_SHADER_COMMON, SM50_SHADER_COMMON_DATA>(pArgs, &sm50_common)) {
    metal_version = sm50_common->metal_version;
    shader_flags = sm50_common->flags;
  }
  SM50_SHADER_ROOT_SIGNATURE_DATA *rootsig = nullptr;
  args_get_data<SM50_SHADER_ROOT_SIGNATURE, SM50_SHADER_ROOT_SIGNATURE_DATA>(pArgs, &rootsig);

  auto cfg = resolve_ts_config(pHullStage, pShaderInternal, pArgs, has_rta || has_va);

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

  auto &ds_output_handlers = pShaderInternal->mesh_output_handlers;

  auto binding_map = rootsig ? setup_binding_rootsig(
                                   shader_info, func_signature, module, D3D11_SB_DOMAIN_SHADER, rootsig->bytecode,
                                   rootsig->bytecode_length
                               )
                             : setup_binding_table2(shader_info, func_signature, module);

  uint32_t rta_idx_out = ~0u;
  if (has_rta) {
    rta_idx_out = func_signature.DefineMeshPrimitiveOutput(air::OutputRenderTargetArrayIndex{});
  }
  uint32_t va_idx_out = ~0u;
  if (has_va) {
    va_idx_out = func_signature.DefineMeshPrimitiveOutput(air::OutputViewportArrayIndex{});
  }

  uint32_t thread_id_idx = func_signature.DefineInput(air::InputThreadPositionInThreadgroup{});
  uint32_t tg_id_idx = func_signature.DefineInput(air::InputThreadgroupPositionInGrid{});

  auto layout = build_ts_payload_layout(context, module, types, pHullStage, cfg);
  uint32_t payload_idx = func_signature.DefineInput(air::InputPayload{.size = layout.struct_size});

  bool point_rasterization = false;
  switch (cfg.topo) {
  case TsTopoKind::Point:
    func_signature.DefineInput(air::InputMesh{cfg.max_verts, cfg.max_verts, air::MeshOutputTopology::Point});
    point_rasterization = true;
    break;
  case TsTopoKind::Line:
    func_signature.DefineInput(air::InputMesh{cfg.max_verts, cfg.mesh_stride, air::MeshOutputTopology::Line});
    break;
  default:
    func_signature.DefineInput(air::InputMesh{cfg.max_verts, cfg.mesh_stride, air::MeshOutputTopology::Triangle});
    break;
  }

  if (point_rasterization) {
    func_signature.DefineMeshVertexOutput(air::OutputPointSize{});
  }
  if (pShaderInternal->clip_distance_scalars.size() > 0) {
    func_signature.DefineMeshVertexOutput(
        air::OutputClipDistance{.count = pShaderInternal->clip_distance_scalars.size()}
    );
  }

  func_signature.UseMaxWorkgroupSize(cfg.mesh_tg_size);

  auto [function, function_metadata] = func_signature.CreateFunction(name, context, module, 0, rasterization_disabled);

  auto entry_bb = llvm::BasicBlock::Create(context, "entry", function);
  auto active_vert_bb = llvm::BasicBlock::Create(context, "active_vert", function);
  auto vertex_emit_bb = llvm::BasicBlock::Create(context, "vertex_emit", function);
  auto real_return_bb = llvm::BasicBlock::Create(context, "real_return", function);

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
  setup_temp_register(shader_info, resource_map, types, module, builder);
  setup_immediate_constant_buffer(shader_info, resource_map, types, module, builder);

  // Allocas MUST live in entry_bb so SROA/Mem2Reg promotes them completely to registers
  resource_map.output.ptr_int4 = builder.CreateAlloca(llvm::ArrayType::get(types._int4, max_output_register));
  resource_map.output.ptr_float4 = builder.CreateBitCast(
      resource_map.output.ptr_int4,
      llvm::ArrayType::get(types._float4, max_output_register)->getPointerTo()
  );
  resource_map.output_element_count = max_output_register;

  // Fallback PC alloca ONLY if DS declares more PC input regs than HS actually wrote
  bool direct_pc_in_payload = (max_input_register == 0) || (layout.pc_idx >= 0 && max_input_register <= cfg.pc_reg_count);
  llvm::Value *fallback_pc_alloca = nullptr;
  if (!direct_pc_in_payload) {
    fallback_pc_alloca = builder.CreateAlloca(llvm::ArrayType::get(types._int4, max_input_register));
  }

  // Threadgroup scratch for multi-SIMD primitive compaction (8 uints = 32 bytes max)
  auto sg_sums_ty = llvm::ArrayType::get(types._int, 8);
  llvm::Value *sg_sums_ptr = nullptr;
  if (cfg.topo != TsTopoKind::Point) {
    auto *sg_sums = new llvm::GlobalVariable(
        module, sg_sums_ty, false, llvm::GlobalValue::InternalLinkage, llvm::UndefValue::get(sg_sums_ty),
        "ts_mesh_sg_sums", nullptr, llvm::GlobalValue::NotThreadLocal, (uint32_t)air::AddressSpace::threadgroup
    );
    sg_sums->setAlignment(llvm::Align(4));
    sg_sums_ptr = builder.CreateGEP(sg_sums_ty, sg_sums, {builder.getInt32(0), builder.getInt32(0)});
  }

  auto tg_x = builder.CreateExtractElement(function->getArg(tg_id_idx), 0ull);
  auto tid = builder.CreateExtractElement(function->getArg(thread_id_idx), 0ull);

  auto payload = builder.CreateBitCast(function->getArg(payload_idx), layout.struct_type->getPointerTo(6));
  auto payload_hdr_ptr = builder.CreateGEP(
      layout.struct_type, payload, {builder.getInt32(0), builder.getInt32(layout.hdr_idx), builder.getInt32(0)}
  );
  auto payload_prefix_ptr = builder.CreateGEP(
      layout.struct_type, payload, {builder.getInt32(0), builder.getInt32(layout.prefix_idx), builder.getInt32(0)}
  );
  auto payload_desc_ptr = builder.CreateGEP(
      layout.struct_type, payload, {builder.getInt32(0), builder.getInt32(layout.desc_idx), builder.getInt32(0)}
  );

  // 1 vertex per thread, ZERO vertex loop!
  auto global_slot = builder.CreateAdd(builder.CreateMul(tg_x, air.getInt(cfg.mesh_stride)), tid);
  auto decoded = emit_decode_slot_call(
      builder, air, module, pHullStage, cfg, global_slot, tid, payload_hdr_ptr, payload_prefix_ptr, payload_desc_ptr
  );

  auto u_val = builder.CreateExtractValue(decoded, 0u);
  auto v_val = builder.CreateExtractValue(decoded, 1u);
  auto w_val = builder.CreateExtractValue(decoded, 2u);
  auto orig_patch_id = builder.CreateExtractValue(decoded, 3u);
  auto flags = builder.CreateExtractValue(decoded, 4u);

  auto active_cond = builder.CreateICmpNE(builder.CreateAnd(flags, air.getInt(1u)), air.getInt(0u));
  auto emit_prim_cond = builder.CreateICmpNE(builder.CreateAnd(flags, air.getInt(2u)), air.getInt(0u));

  // If max_verts < mesh_tg_size (extreme >30-reg DS), mask active/emit to tid < max_verts
  if (cfg.max_verts < cfg.mesh_tg_size) {
    auto in_vert_range = builder.CreateICmpULT(tid, air.getInt(cfg.max_verts));
    active_cond = builder.CreateAnd(active_cond, in_vert_range);
    flags = builder.CreateSelect(in_vert_range, flags, air.getInt(0u));
    emit_prim_cond = builder.CreateICmpNE(builder.CreateAnd(flags, air.getInt(2u)), air.getInt(0u));
  }

  // Convergent primitive index compaction & mesh.set_index / set_primitive_count
  auto prim_idx = emit_prims_call(builder, air, module, cfg, flags, tid, tg_x, sg_sums_ptr, payload_hdr_ptr);

  builder.CreateCondBr(active_cond, active_vert_bb, real_return_bb);

  builder.SetInsertPoint(active_vert_bb);

  auto batched_patch_start = builder.CreateLoad(types._int, payload_hdr_ptr);
  resource_map.patch_id = builder.CreateAdd(batched_patch_start, orig_patch_id);

  if (layout.cp_idx >= 0) {
    resource_map.input.ptr_int4 = builder.CreateGEP(
        layout.struct_type, payload, {builder.getInt32(0), builder.getInt32(layout.cp_idx), orig_patch_id}
    );
    resource_map.input.ptr_float4 =
        builder.CreateBitCast(resource_map.input.ptr_int4, layout.hs_cp_patch_type_float->getPointerTo(6));
    resource_map.input_element_count = pHullStage->max_output_register;
  }

  // Direct object_data PC read (ZERO private alloca copy!)
  if (max_input_register > 0) {
    if (direct_pc_in_payload) {
      resource_map.patch_constant_output.ptr_int4 = builder.CreateGEP(
          layout.struct_type, payload, {builder.getInt32(0), builder.getInt32(layout.pc_idx), orig_patch_id}
      );
      resource_map.patch_constant_output.ptr_float4 =
          builder.CreateBitCast(resource_map.patch_constant_output.ptr_int4, layout.pc_patch_type_float->getPointerTo(6));
    } else {
      auto pc_arr_ty = llvm::ArrayType::get(types._int4, max_input_register);
      resource_map.patch_constant_output.ptr_int4 = fallback_pc_alloca;
      resource_map.patch_constant_output.ptr_float4 = builder.CreateBitCast(
          fallback_pc_alloca, llvm::ArrayType::get(types._float4, max_input_register)->getPointerTo()
      );
      auto zero_vec = llvm::Constant::getNullValue(types._int4);
      for (uint32_t r = 0; r < max_input_register; r++) {
        auto dst = builder.CreateGEP(pc_arr_ty, fallback_pc_alloca, {builder.getInt32(0), builder.getInt32(r)});
        if (layout.pc_idx >= 0 && r < cfg.pc_reg_count) {
          auto src = builder.CreateGEP(
              layout.struct_type, payload,
              {builder.getInt32(0), builder.getInt32(layout.pc_idx), orig_patch_id, builder.getInt32(r)}
          );
          builder.CreateStore(builder.CreateLoad(types._int4, src), dst);
        } else {
          builder.CreateStore(zero_vec, dst);
        }
      }
    }
  }

  {
    llvm::Value *domain_bary = llvm::UndefValue::get(air.getFloatTy(3));
    domain_bary = builder.CreateInsertElement(domain_bary, u_val, 0ull);
    domain_bary = builder.CreateInsertElement(domain_bary, v_val, 1ull);
    domain_bary = builder.CreateInsertElement(domain_bary, w_val, 2ull);
    resource_map.domain = domain_bary;
  }

  struct context ctx {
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

  llvm::Expected<llvm::BasicBlock *> real_entry =
      pShaderInternal->dxil ? dxil::convert_basicblocks(pShaderInternal->dxil_entry, ctx, vertex_emit_bb)
                            : convert_basicblocks(pShaderInternal->entry(), ctx, vertex_emit_bb);
  if (auto err = real_entry.takeError()) {
    return err;
  }
  builder.CreateBr(real_entry.get());

  builder.SetInsertPoint(vertex_emit_bb);

  auto vertex_id = tid;
  uint32_t max_prim_idx = (cfg.topo == TsTopoKind::Point) ? (cfg.max_verts - 1u) : (cfg.mesh_stride - 1u);
  auto safe_prim_id = air.CreateIntBinOp(llvm::air::AIRBuilder::min, prim_idx, air.getInt(max_prim_idx));
  MeshOutputContext ds_out_ctx{vertex_id, safe_prim_id};
  IOHelper io(air, function, types, resource_map);
  for (auto &h : ds_output_handlers) {
    h(ds_out_ctx, io);
  }

  for (auto x : llvm::enumerate(pShaderInternal->clip_distance_scalars)) {
    if (x.value().reg >= max_output_register)
      continue;
    auto src_ptr = builder.CreateGEP(
        llvm::ArrayType::get(types._float4, max_output_register), resource_map.output.ptr_float4,
        {builder.getInt32(0), builder.getInt32(x.value().reg), builder.getInt32(x.value().component)}
    );
    air.CreateSetMeshClipDistance(vertex_id, builder.getInt32(x.index()), builder.CreateLoad(types._float, src_ptr));
  }

  if (point_rasterization) {
    air.CreateSetMeshPointSize(vertex_id, air.getFloat(1.0f));
  }

  if (rta_idx_out != ~0u || va_idx_out != ~0u) {
    auto emit_gs_prim_bb = llvm::BasicBlock::Create(context, "emit_gs_prim", function);
    builder.CreateCondBr(emit_prim_cond, emit_gs_prim_bb, real_return_bb);
    builder.SetInsertPoint(emit_gs_prim_bb);
    if (rta_idx_out != ~0u) {
      auto src_ptr = builder.CreateGEP(
          resource_map.output.ptr_int4->getType()->getNonOpaquePointerElementType(), resource_map.output.ptr_int4,
          {builder.getInt32(0), builder.getInt32(gs_passthrough->Data.RenderTargetArrayIndexReg),
           builder.getInt32(gs_passthrough->Data.RenderTargetArrayIndexComponent)}
      );
      air.CreateSetMeshRenderTargetArrayIndex(prim_idx, builder.CreateLoad(types._int, src_ptr));
    }
    if (va_idx_out != ~0u) {
      auto src_ptr = builder.CreateGEP(
          resource_map.output.ptr_int4->getType()->getNonOpaquePointerElementType(), resource_map.output.ptr_int4,
          {builder.getInt32(0), builder.getInt32(gs_passthrough->Data.ViewportArrayIndexReg),
           builder.getInt32(gs_passthrough->Data.ViewportArrayIndexComponent)}
      );
      air.CreateSetMeshViewportArrayIndex(prim_idx, builder.CreateLoad(types._int, src_ptr));
    }
    builder.CreateBr(real_return_bb);
  } else {
    builder.CreateBr(real_return_bb);
  }

  builder.SetInsertPoint(real_return_bb);
  builder.CreateRetVoid();

  module.getOrInsertNamedMetadata("air.mesh")->addOperand(function_metadata);
  return llvm::Error::success();
}

} // namespace dxmt::dxbc
