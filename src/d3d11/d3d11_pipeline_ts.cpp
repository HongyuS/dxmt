/*
 * Copyright 2026 Feifan He for CodeWeavers
 *
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * This library is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with this library; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin St, Fifth Floor, Boston, MA 02110-1301, USA
 */

#include "Metal.hpp"
#include "airconv_public.h"
#include "config/config.hpp"
#include "d3d11_device.hpp"
#include "d3d11_pipeline.hpp"
#include "d3d11_shader.hpp"
#include "dxmt_profile.hpp"
#include "log/log.hpp"
#include "thread.hpp"
#include "util_likely.hpp"

namespace dxmt {

static dxmt::mutex ts_global_mutex;

class MTLCompiledTessellationPipelineImpl: public MTLCompiledTessellationMeshPipeline {
public:
  MTLCompiledTessellationPipelineImpl(MTLD3D11Device *pDevice,
                                  const MTL_GRAPHICS_PIPELINE_DESC *pDesc)
      : num_rtvs(pDesc->NumColorAttachments),
        depth_stencil_format(pDesc->DepthStencilFormat), device_(pDevice),
        pBlendState(pDesc->BlendState),
        RasterizationEnabled(pDesc->RasterizationEnabled),
        SampleCount(pDesc->SampleCount) {
    if (pDesc->RasterizationEnabled && !pDesc->PixelShader)
      num_rtvs = 0;
    uint32_t unorm_output_reg_mask = 0;
    uint32_t uint_output_reg_mask = 0;
    uint32_t sint_output_reg_mask = 0;
    for (unsigned i = 0; i < num_rtvs; i++) {
      rtv_formats[i] = pDesc->ColorAttachmentFormats[i];
      unorm_output_reg_mask |= (uint32_t(IsUnorm8RenderTargetFormat(
                                    pDesc->ColorAttachmentFormats[i]))
                                << i);
      uint_output_reg_mask |=
          (uint32_t(IsUintColorFormat(pDesc->ColorAttachmentFormats[i])) << i);
      sint_output_reg_mask |=
          (uint32_t(IsSintColorFormat(pDesc->ColorAttachmentFormats[i])) << i);
    }

    hull_reflection = pDesc->HullShader->reflection();
    auto &domain_reflection = pDesc->DomainShader->reflection();
    auto &vertex_reflection = pDesc->VertexShader->reflection();
    uint32_t max_potential_factor = domain_reflection.PostTessellator.MaxPotentialTessFactor;
    if (max_potential_factor == 0)
      max_potential_factor = 64u;

    auto expected_tess_factor = hull_reflection.Tessellator.MaxFactor;
    if (uint32_t tess_factor_config = Config::getInstance().getOption<int32_t>("d3d11.maxTessFactor", 0u);
        tess_factor_config >= 4 && tess_factor_config <= 64) {
      expected_tess_factor = tess_factor_config;
      max_potential_factor = std::min(tess_factor_config, max_potential_factor);
    }
    if ((float)max_potential_factor < expected_tess_factor) {
      WARN(
          "maxtessfactor(", expected_tess_factor, ") is too large for a mesh pipeline. Clamping to ",
          max_potential_factor
      );
    }

    uint32_t part = hull_reflection.Tessellator.Partition;
    auto round_tess_factor = [part](float f) -> uint32_t {
      uint32_t int_f = 1u;
      switch (part) {
      case 1u: { // INTEGER
        int_f = (uint32_t)std::ceil(std::clamp(f, 1.0f, 64.0f));
        break;
      }
      case 2u: { // POW2
        uint32_t c = (uint32_t)std::ceil(std::clamp(f, 1.0f, 64.0f));
        int_f = (c <= 1u) ? 1u : (1u << (32 - __builtin_clz(c - 1u)));
        break;
      }
      case 3u: { // FRACTIONAL_ODD
        uint32_t c = (uint32_t)std::ceil(std::clamp(f, 1.0f, 63.0f));
        int_f = (c & 1u) ? c : (c + 1u);
        break;
      }
      case 4u: { // FRACTIONAL_EVEN
        uint32_t c = (uint32_t)std::ceil(std::clamp(f, 2.0f, 64.0f));
        int_f = (c & 1u) ? (c + 1u) : c;
        break;
      }
      default:
        int_f = (uint32_t)std::ceil(std::clamp(f, 1.0f, 64.0f));
        break;
      }
      return std::clamp(int_f, 1u, 64u);
    };
    uint32_t effective_factor = round_tess_factor(expected_tess_factor);
    if (max_potential_factor > 0 && effective_factor > max_potential_factor) {
      float f = (float)max_potential_factor;
      while (f > 1.0f) {
        uint32_t candidate = round_tess_factor(f);
        if (candidate <= max_potential_factor) {
          effective_factor = candidate;
          break;
        }
        f -= 1.0f;
      }
      if (effective_factor > max_potential_factor)
        effective_factor = round_tess_factor(1.0f);
    }
    bool is_point = (hull_reflection.Tessellator.OutputPrimitive == MTL_TESSELLATOR_OUTPUT_POINT);
    bool is_line = (hull_reflection.Tessellator.OutputPrimitive == MTL_TESSELLATOR_OUTPUT_LINE);
    bool has_prim_out =
        ((pDesc->GSPassthrough & 0xFFu) != 0xFFu) || (((pDesc->GSPassthrough >> 16) & 0xFFu) != 0xFFu);

    // Occupancy-tuned Mesh TG size (Apple 6 KB output target, 16,256 B hard cap; <32 allowed for 30..32-reg DS)
    uint32_t v_bytes = std::max(1u, domain_reflection.NumOutputElement) * 16u +
                       domain_reflection.PostTessellator.NumClipDistanceScalars * 4u + (is_point ? 4u : 0u);
    uint32_t vp_bytes = v_bytes + (has_prim_out ? 8u : 0u) + 4u;
    uint32_t hard_cap = 16256u / vp_bytes;
    if (hard_cap < 32u) {
      mesh_tg_size_ = std::max(3u, hard_cap);
    } else {
      uint32_t target = std::max(32u, 6144u / vp_bytes);
      mesh_tg_size_ = std::max(32u, std::min({hard_cap, target, 256u}) & ~31u);
    }
    uint32_t mesh_stride = is_point ? mesh_tg_size_ : (is_line ? (mesh_tg_size_ - 1u) : (mesh_tg_size_ - 2u));

    // Dynamic wide Object TG: pack patches up to 1024-mesh-grid, 16,256 B payload, 16 KB TGSM, and HW thread cap
    threads_per_patch_ = std::max(
        1u, hull_reflection.Tessellator.RawThreadsPerPatch ? hull_reflection.Tessellator.RawThreadsPerPatch
                                                           : hull_reflection.ThreadsPerPatch
    );
    uint32_t hs_pc_regs = hull_reflection.Tessellator.MaxPatchConstantOutputReg & 0x7Fu;
    bool has_cp_tgsm = (hull_reflection.Tessellator.MaxPatchConstantOutputReg & 0x80u) != 0u;
    uint32_t ds_pc_reg_count = std::min(domain_reflection.PostTessellator.MaxPatchConstantInputReg, hs_pc_regs);
    uint32_t in_cp = hull_reflection.Tessellator.InputControlPointCount;
    uint32_t out_cp = hull_reflection.Tessellator.OutputControlPointCount;
    uint32_t hs_regs = hull_reflection.NumOutputElement;
    uint32_t vs_regs = vertex_reflection.NumOutputElement;
    uint32_t domain = hull_reflection.Tessellator.Domain;

    uint32_t desc_u32s = (part == 1u || part == 2u) ? 2u : (domain == 3u ? 7u : (domain == 1u ? 3u : 5u));
    uint32_t f2 = (effective_factor + 1u) & ~1u;
    uint32_t max_slots_per_patch = 0;
    if (domain == 1u) {
      max_slots_per_patch = effective_factor * (effective_factor + 1u);
    } else if (domain == 3u) {
      max_slots_per_patch = is_point ? ((effective_factor + 1u) * (effective_factor + 1u))
                                     : (4u * f2 * (f2 / 2u + 1u) + 8u);
    } else {
      max_slots_per_patch = is_point ? (3u * effective_factor * (effective_factor / 2u) + 3u * effective_factor + 3u)
                                     : (3u * f2 * (f2 / 2u + 1u) + 6u);
    }

    uint32_t max_patches_by_grid = std::max(1u, (1024u * mesh_stride) / std::max(1u, max_slots_per_patch));
    uint32_t per_patch_payload = out_cp * hs_regs * 16u + ds_pc_reg_count * 16u + 4u + desc_u32s * 4u;
    uint32_t max_patches_by_payload = (16256u - 16u) / std::max(1u, per_patch_payload);
    uint32_t per_patch_tgsm =
        in_cp * vs_regs * 16u + (has_cp_tgsm ? out_cp * hs_regs * 16u : 0u) + hs_pc_regs * 16u + (1u + desc_u32s) * 4u;
    uint32_t max_patches_by_tgsm = std::max(1u, (16384u - 128u) / std::max(1u, per_patch_tgsm));
    uint32_t max_obj_threads = device_->GetMTLDevice().supportsFamily(WMTGPUFamilyApple9) ? 512u : 256u;
    uint32_t max_patches_by_threads = std::max(1u, max_obj_threads / threads_per_patch_);

    patch_per_group_ = std::max(
        1u, std::min({max_patches_by_grid, max_patches_by_payload, max_patches_by_tgsm, max_patches_by_threads, 64u})
    );
    uint32_t total_max_slots = patch_per_group_ * max_slots_per_patch;
    uint32_t raw_grid = is_point ? ((total_max_slots + mesh_stride - 1u) / mesh_stride)
                      : is_line  ? ((total_max_slots <= 2u) ? 1u : ((total_max_slots - 2u) / mesh_stride + 1u))
                                 : ((total_max_slots <= 3u) ? 1u : ((total_max_slots - 3u) / mesh_stride + 1u));
    max_mesh_grid_ = std::clamp(raw_grid, 1u, 1024u);

    VertexHullShader =
        pDesc->HullShader->get_shader(ShaderVariantTessellationVertexHull{
            pDesc->InputLayout,
            pDesc->VertexShader, pDesc->IndexBufferFormat,
            max_potential_factor, mesh_tg_size_, patch_per_group_, ds_pc_reg_count});
    DomainShader =
        pDesc->DomainShader->get_shader(ShaderVariantTessellationDomain{
            pDesc->HullShader, pDesc->GSPassthrough,
            max_potential_factor, !pDesc->RasterizationEnabled, mesh_tg_size_, patch_per_group_, ds_pc_reg_count});
    if (pDesc->PixelShader) {
      PixelShader = pDesc->PixelShader->get_shader(ShaderVariantPixel{
          pDesc->SampleMask, pDesc->BlendState->IsDualSourceBlending(),
          depth_stencil_format == WMTPixelFormatInvalid,
          unorm_output_reg_mask, uint_output_reg_mask,
          sint_output_reg_mask});
      ps_valid_render_targets = pDesc->PixelShader->reflection().PSValidRenderTargets;
      ps_uint_output_registers = pDesc->PixelShader->reflection().PSUintOutputRegisterMask;
      ps_sint_output_registers = pDesc->PixelShader->reflection().PSSintOutputRegisterMask;
    } else {
      PixelShader = nullptr;
      ps_valid_render_targets = 0;
      ps_uint_output_registers = 0;
      ps_sint_output_registers = 0;
    }
  }

  void GetPipeline(MTL_COMPILED_TESSELLATION_MESH_PIPELINE *pPipeline) final {
    if (unlikely(!ready_.load(std::memory_order_acquire))) {
      if (profileEnabled()) {
        const uint64_t t0 = profileNowNs();
        ready_.wait(false, std::memory_order_acquire);
        profileRecordPsoWait(profileNowNs() - t0);
      } else {
        ready_.wait(false, std::memory_order_acquire);
      }
    }
    *pPipeline = {state_rasterization_, hull_reflection.NumOutputElement,
                  threads_per_patch_, patch_per_group_, mesh_tg_size_};
  }

  ThreadpoolWork *RunThreadpoolWork() {

    WMT::Reference<WMT::Error> err;
    MTL_COMPILED_SHADER vhs, ds, ps;

    if (!VertexHullShader->GetShader(&vhs)) {
      return VertexHullShader;
    }
    if (!vhs.Function) {
      ERR("Failed to create tess-mesh PSO: Invalid vertex-hull shader.");
      return this;
    }
    if (!DomainShader->GetShader(&ds)) {
      return DomainShader;
    }
    if (!ds.Function) {
      ERR("Failed to create tess-mesh PSO: Invalid domain shader.");
      return this;
    }
    if (PixelShader) {
      if (!PixelShader->GetShader(&ps)) {
        return PixelShader;
      }
      if (!ps.Function) {
        ERR("Failed to create mesh PSO: Invalid pixel shader.");
        return this;
      }
    }

    const uint64_t t0 = profileEnabled() ? profileNowNs() : 0;

    WMTMeshRenderPipelineInfo info;
    WMT::InitializeMeshRenderPipelineInfo(info);

    info.object_function = vhs.Function;
    info.mesh_function = ds.Function;
    info.payload_memory_length = 0;

    // HACK for AMDGPU: always reserve all payload capability
    if (!device_->GetMTLDevice().supportsFamily(WMTGPUFamilyApple7))
      info.payload_memory_length = 16384;

    // Mark only DXMT's bump-allocated write-once argument slots immutable (0,1,2,6,7);
    // keep slots 3 (IB), 4 (draw/indirect args), and 5 (SO) Mutable.
    info.immutable_object_buffers =
        (1u << SM50_BINDING_INDEX_CONSTANT_BUFFER) |
        (1u << SM50_BINDING_INDEX_ARGUMENT_TABLE) |
        (1u << SM50_BINDING_INDEX_VERTEX_BUFFER) |
        (1u << SM50_BINDING_INDEX_CONSTANT_BUFFER2) |
        (1u << SM50_BINDING_INDEX_ARGUMENT_TABLE2);
    info.immutable_mesh_buffers =
        (1u << SM50_BINDING_INDEX_CONSTANT_BUFFER) |
        (1u << SM50_BINDING_INDEX_ARGUMENT_TABLE);
    info.immutable_fragment_buffers =
        (1u << SM50_BINDING_INDEX_CONSTANT_BUFFER) |
        (1u << SM50_BINDING_INDEX_ARGUMENT_TABLE);

    if (PixelShader) {
      info.fragment_function = ps.Function;
    }
    info.rasterization_enabled = RasterizationEnabled;

    for (unsigned i = 0; i < num_rtvs; i++) {
      if (rtv_formats[i] == WMTPixelFormatInvalid)
        continue;
      info.colors[i].pixel_format = rtv_formats[i];
    }

    if (depth_stencil_format != WMTPixelFormatInvalid) {
      info.depth_pixel_format = depth_stencil_format;
    }
    if (DepthStencilPlanarFlags(depth_stencil_format) & 2) {
      info.stencil_pixel_format = depth_stencil_format;
    }

    if (pBlendState) {
      pBlendState->SetupMetalPipelineDescriptor(
          (WMTRenderPipelineBlendInfo *)&info, num_rtvs, ps_valid_render_targets);
    }

    info.raster_sample_count = SampleCount;
    uint32_t obj_tg_size = threads_per_patch_ * patch_per_group_;
    info.mesh_tgsize_is_multiple_of_sgwidth = ((mesh_tg_size_ % 32u) == 0u);
    info.object_tgsize_is_multiple_of_sgwidth = ((obj_tg_size % 32u) == 0u);
    info.max_total_threads_per_object_threadgroup = obj_tg_size;
    info.max_total_threads_per_mesh_threadgroup = mesh_tg_size_;
    info.max_total_threadgroups_per_mesh_grid = max_mesh_grid_;

    {
      ProfileLockGuard<dxmt::mutex> lock(ts_global_mutex);
      state_rasterization_ =
          device_->GetMTLDevice().newRenderPipelineState(info, err);
    }
    if (state_rasterization_ == nullptr) {
      ERR("Failed to create tessellation raster PSO: ",
          err.description().getUTF8String());
      /* Same undefined-behavior escape hatch as the ordinary graphics
       * PSO path: drop color writes a component-type mismatch can
       * reach and retry; if the failure isn't attributable to a
       * mismatch, fall back to dropping every integer-attachment
       * write. */
      bool retried = false;
      if (DropIntegerColorWrites(info, num_rtvs, ps_uint_output_registers, ps_sint_output_registers, false)) {
        retried = true;
        ProfileLockGuard<dxmt::mutex> lock(ts_global_mutex);
        state_rasterization_ =
            device_->GetMTLDevice().newRenderPipelineState(info, err);
        if (state_rasterization_ != nullptr)
          WARN("Created tessellation raster PSO with mismatched integer "
               "color attachment write(s) dropped");
      }
      if (state_rasterization_ == nullptr &&
          DropIntegerColorWrites(info, num_rtvs, 0, 0, true)) {
        retried = true;
        ProfileLockGuard<dxmt::mutex> lock(ts_global_mutex);
        state_rasterization_ =
            device_->GetMTLDevice().newRenderPipelineState(info, err);
        if (state_rasterization_ != nullptr)
          WARN("Created tessellation raster PSO with writes to integer "
               "color attachment(s) dropped");
      }
      if (state_rasterization_ == nullptr && retried)
        ERR("Tessellation PSO retry without integer color writes also "
            "failed: ", err.description().getUTF8String());
    }

    if (profileEnabled()) {
      profileRecordPsoCompile(profileNowNs() - t0);
      profileMaybeDump();
    }

    return this;
  }

  bool GetIsDone() { return ready_; }

  void SetIsDone(bool state) {
    ready_.store(state);
    ready_.notify_all();
  }

private:
  UINT num_rtvs;
  UINT ps_valid_render_targets;
  UINT ps_uint_output_registers;
  UINT ps_sint_output_registers;
  WMTPixelFormat rtv_formats[8];
  WMTPixelFormat depth_stencil_format;
  MTLD3D11Device *device_;
  std::atomic_bool ready_;
  IMTLD3D11BlendState *pBlendState;
  WMT::Reference<WMT::RenderPipelineState> state_rasterization_;
  bool RasterizationEnabled;
  UINT SampleCount;
  uint32_t threads_per_patch_ = 1;
  uint32_t patch_per_group_ = 1;
  uint32_t mesh_tg_size_ = 32;
  uint32_t max_mesh_grid_ = 1024;

  MTL_SHADER_REFLECTION hull_reflection;

  CompiledShader *VertexHullShader;
  CompiledShader *PixelShader;
  CompiledShader *DomainShader;
};

std::unique_ptr<MTLCompiledTessellationMeshPipeline>
CreateTessellationMeshPipeline(MTLD3D11Device *pDevice,
                               MTL_GRAPHICS_PIPELINE_DESC *pDesc) {
  return std::make_unique<MTLCompiledTessellationPipelineImpl>(pDevice, pDesc);
}

} // namespace dxmt