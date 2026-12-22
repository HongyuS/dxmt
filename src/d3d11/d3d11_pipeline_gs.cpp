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
#include "d3d11_device.hpp"
#include "d3d11_pipeline.hpp"
#include "dxmt_profile.hpp"
#include "log/log.hpp"
#include "util_likely.hpp"
#include <algorithm>

namespace dxmt {

class MTLCompiledGeometryPipelineImpl
    : public MTLCompiledGeometryPipeline {
public:
  MTLCompiledGeometryPipelineImpl(MTLD3D11Device *pDevice,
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
    const auto &vs_refl = pDesc->VertexShader->reflection();
    const auto &gs_refl = pDesc->GeometryShader->reflection().GeometryShader;
    const bool no_rast_so = (pDesc->SOLayout != nullptr && !pDesc->RasterizationEnabled);
    const uint32_t max_object_threads =
        device_->GetMTLDevice().supportsFamily(WMTGPUFamilyApple9) ? 512u : 256u;
    const auto warp_cfg = SM50ComputeGSWarpConfig(
        gs_refl.Primitive, pDesc->GSStripTopology, vs_refl.NumOutputElement,
        gs_refl.MaxVertexOutput, gs_refl.MaxPrimitiveOutput,
        gs_refl.VertexOutputBytes, gs_refl.PrimitiveOutputBytes,
        gs_refl.InstanceCount, no_rast_so, max_object_threads
    );
    mesh_tg_size_ = warp_cfg.mesh_tg_size ? warp_cfg.mesh_tg_size : 1u;
    object_tg_size_ = warp_cfg.vertex_per_warp;
    payload_memory_length_ = warp_cfg.payload_bytes ? warp_cfg.payload_bytes : 16256u;
    const uint32_t inst_count = std::max(1u, (uint32_t)gs_refl.InstanceCount);
    const uint32_t total_invoc = warp_cfg.warp_primitive_count * inst_count;
    max_mesh_grid_ = total_invoc ? std::clamp((total_invoc + mesh_tg_size_ - 1u) / mesh_tg_size_, 1u, 1024u) : 1024u;

    VertexShader =
        pDesc->VertexShader->get_shader(ShaderVariantGeometryVertex{
            pDesc->InputLayout, pDesc->GeometryShader,
            pDesc->IndexBufferFormat, pDesc->GSStripTopology, mesh_tg_size_, max_object_threads});
    GeometryShader = pDesc->GeometryShader->get_shader(
      ShaderVariantGeometry{pDesc->VertexShader, pDesc->GSStripTopology,
                            (uint64_t)pDesc->SOLayout, !pDesc->RasterizationEnabled, mesh_tg_size_, max_object_threads});
   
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

  void GetPipeline(MTL_COMPILED_GRAPHICS_PIPELINE *pPipeline) final {
    if (unlikely(!ready_.load(std::memory_order_acquire))) {
      if (profileEnabled()) {
        const uint64_t t0 = profileNowNs();
        ready_.wait(false, std::memory_order_acquire);
        profileRecordPsoWait(profileNowNs() - t0);
      } else {
        ready_.wait(false, std::memory_order_acquire);
      }
    }
    *pPipeline = {state_mesh_, mesh_tg_size_};
  }

  ThreadpoolWork *RunThreadpoolWork() {

    WMT::Reference<WMT::Error> err;
    MTL_COMPILED_SHADER vs, gs, ps;

    if (!VertexShader->GetShader(&vs)) {
      return VertexShader;
    }
    if (!vs.Function) {
      ERR("Failed to create mesh PSO: Invalid vertex shader.");
      return this;
    }
    if (!GeometryShader->GetShader(&gs)) {
      return GeometryShader;
    }
    if (!gs.Function) {
      ERR("Failed to create mesh PSO: Invalid geometry shader.");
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

    info.object_function = vs.Function;
    info.mesh_function = gs.Function;
    info.payload_memory_length = (uint16_t)payload_memory_length_;

    constexpr uint32_t kImmutableGSBuffers =
        (1u << SM50_BINDING_INDEX_CONSTANT_BUFFER) |
        (1u << SM50_BINDING_INDEX_ARGUMENT_TABLE) |
        (1u << SM50_BINDING_INDEX_VERTEX_BUFFER) |
        (1u << SM50_BINDING_INDEX_CONSTANT_BUFFER2) |
        (1u << SM50_BINDING_INDEX_ARGUMENT_TABLE2);
    info.immutable_object_buffers = kImmutableGSBuffers;
    info.immutable_mesh_buffers = kImmutableGSBuffers;
    info.immutable_fragment_buffers = kImmutableGSBuffers;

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
      pBlendState->SetupMetalPipelineDescriptor((WMTRenderPipelineBlendInfo *)&info, num_rtvs, ps_valid_render_targets);
    }

    info.raster_sample_count = SampleCount;
    if (mesh_tg_size_ > 0 && (mesh_tg_size_ % 32u) == 0)
      info.mesh_tgsize_is_multiple_of_sgwidth = true;
    if (object_tg_size_ > 0 && (object_tg_size_ % 32u) == 0)
      info.object_tgsize_is_multiple_of_sgwidth = true;
    info.max_total_threads_per_object_threadgroup = object_tg_size_;
    info.max_total_threads_per_mesh_threadgroup = mesh_tg_size_;
    info.max_total_threadgroups_per_mesh_grid = max_mesh_grid_;

    state_mesh_ = device_->GetMTLDevice().newRenderPipelineState(info, err);

    if (state_mesh_ == nullptr) {
      ERR("Failed to create mesh PSO: ", err.description().getUTF8String());
      /* Same undefined-behavior escape hatch as the ordinary graphics
       * PSO path: drop color writes a component-type mismatch can
       * reach and retry; if the failure isn't attributable to a
       * mismatch, fall back to dropping every integer-attachment
       * write. */
      bool retried = false;
      if (DropIntegerColorWrites(info, num_rtvs, ps_uint_output_registers, ps_sint_output_registers, false)) {
        retried = true;
        state_mesh_ = device_->GetMTLDevice().newRenderPipelineState(info, err);
        if (state_mesh_ != nullptr)
          WARN("Created mesh PSO with mismatched integer color attachment write(s) dropped");
      }
      if (state_mesh_ == nullptr && DropIntegerColorWrites(info, num_rtvs, 0, 0, true)) {
        retried = true;
        state_mesh_ = device_->GetMTLDevice().newRenderPipelineState(info, err);
        if (state_mesh_ != nullptr)
          WARN("Created mesh PSO with writes to integer color attachment(s) dropped");
      }
      if (state_mesh_ == nullptr && retried)
        ERR("Mesh PSO retry without integer color writes also failed: ",
            err.description().getUTF8String());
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
  WMT::Reference<WMT::RenderPipelineState> state_mesh_;
  bool RasterizationEnabled;
  UINT SampleCount;
  uint32_t mesh_tg_size_ = 1;
  uint32_t object_tg_size_ = 32;
  uint32_t payload_memory_length_ = 16256;
  uint32_t max_mesh_grid_ = 1024;

  CompiledShader *VertexShader;
  CompiledShader *PixelShader;
  CompiledShader *GeometryShader;
};

std::unique_ptr<MTLCompiledGeometryPipeline>
CreateGeometryPipeline(MTLD3D11Device *pDevice,
                       MTL_GRAPHICS_PIPELINE_DESC *pDesc) {
  return std::make_unique<MTLCompiledGeometryPipelineImpl>(pDevice, pDesc);
}

} // namespace dxmt