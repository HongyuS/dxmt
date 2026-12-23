/*
 * This file is included by d3d11_context_{imm|def}.cpp
 * and should be not used as a compilation unit
 * since it is for internal use only (and I don't want to deal with several thousands line of code)
 *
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
#include "d3d11_annotation.hpp"
#include "d3d11_context.hpp"
#include "d3d11_device_child.hpp"
#include "d3d11_enumerable.hpp"
#include "d3d11_interfaces.hpp"
#include "d3d11_private.h"
#include "d3d11_context_state.hpp"
#include "d3d11_device.hpp"
#include "d3d11_pipeline.hpp"
#include "d3d11_query.hpp"
#include "dxmt_bc_emulation.hpp"
#include "dxmt_buffer.hpp"
#include "dxmt_context.hpp"
#include "dxmt_format.hpp"
#include "dxmt_ring_bump_allocator.hpp"
#include "dxmt_staging.hpp"
#include "d3d11_resource.hpp"
#include "dxmt_texture.hpp"
#include "util_flags.hpp"
#include "util_math.hpp"
#include "util_win32_compat.h"
#include <cmath>
#include <cstring>
#include <memory>
#include <vector>

namespace dxmt {

/* A draw about to execute has no pipeline (its Metal compile failed): the
 * geometry silently does not render, which reads as invisible objects or
 * black UI in the field -- make that state visible in the log without
 * spamming once per draw. */

template<typename Object> Rc<Object> forward_rc(Rc<Object>& obj);

inline bool
to_metal_primitive_type(D3D11_PRIMITIVE_TOPOLOGY topo, WMTPrimitiveType& primitive, uint32_t& control_point_num) {
  control_point_num = 0;
  switch (topo) {
  case D3D_PRIMITIVE_TOPOLOGY_POINTLIST:
    primitive = WMTPrimitiveTypePoint;
    break;
  case D3D_PRIMITIVE_TOPOLOGY_LINELIST:
    primitive = WMTPrimitiveTypeLine;
    break;
  case D3D_PRIMITIVE_TOPOLOGY_LINESTRIP:
    primitive = WMTPrimitiveTypeLineStrip;
    break;
  case D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST:
    primitive = WMTPrimitiveTypeTriangle;
    break;
  case D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP:
    primitive = WMTPrimitiveTypeTriangleStrip;
    break;
  case D3D_PRIMITIVE_TOPOLOGY_LINELIST_ADJ:
  case D3D_PRIMITIVE_TOPOLOGY_LINESTRIP_ADJ:
  case D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST_ADJ:
  case D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP_ADJ:
    // geometry
    primitive = WMTPrimitiveTypePoint;
    break;
  case D3D_PRIMITIVE_TOPOLOGY_1_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_2_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_3_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_4_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_5_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_6_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_7_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_8_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_9_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_10_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_11_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_12_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_13_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_14_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_15_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_16_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_17_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_18_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_19_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_20_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_21_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_22_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_23_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_24_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_25_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_26_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_27_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_28_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_29_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_30_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_31_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_32_CONTROL_POINT_PATCHLIST:
    primitive = WMTPrimitiveTypePoint;
    control_point_num = topo - 32;
    break;
  default:
    return false;
  }
  return true;
}

inline WMTPrimitiveTopologyClass
to_metal_primitive_topology(D3D11_PRIMITIVE_TOPOLOGY topo) {
  switch (topo) {
  case D3D_PRIMITIVE_TOPOLOGY_POINTLIST:
    return WMTPrimitiveTopologyClassPoint;
  case D3D_PRIMITIVE_TOPOLOGY_LINELIST:
  case D3D_PRIMITIVE_TOPOLOGY_LINESTRIP:
    return WMTPrimitiveTopologyClassLine;
  case D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST:
  case D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP:
    return WMTPrimitiveTopologyClassTriangle;
  case D3D_PRIMITIVE_TOPOLOGY_LINELIST_ADJ:
  case D3D_PRIMITIVE_TOPOLOGY_LINESTRIP_ADJ:
  case D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST_ADJ:
  case D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP_ADJ:
    break;
  case D3D_PRIMITIVE_TOPOLOGY_1_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_2_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_3_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_4_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_5_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_6_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_7_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_8_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_9_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_10_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_11_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_12_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_13_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_14_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_15_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_16_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_17_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_18_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_19_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_20_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_21_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_22_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_23_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_24_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_25_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_26_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_27_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_28_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_29_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_30_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_31_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_32_CONTROL_POINT_PATCHLIST:
    break;
  case D3D_PRIMITIVE_TOPOLOGY_UNDEFINED:
    D3D11_ASSERT(0 && "Invalid topology");
  }
  return WMTPrimitiveTopologyClassUnspecified;
}

inline bool is_strip_topology(D3D11_PRIMITIVE_TOPOLOGY topo) {
  switch (topo) {
  case D3D_PRIMITIVE_TOPOLOGY_LINESTRIP:
  case D3D_PRIMITIVE_TOPOLOGY_LINESTRIP_ADJ:
  case D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP:
  case D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP_ADJ:
    return true;
  default:
    break;
  }
  return false;
}

inline std::pair<uint32_t, uint32_t>
get_gs_vertex_count(D3D11_PRIMITIVE_TOPOLOGY primitive) {
  switch (primitive) {
  case D3D_PRIMITIVE_TOPOLOGY_POINTLIST:
    return {32, 32};
  case D3D_PRIMITIVE_TOPOLOGY_LINELIST:
    return {32, 32};
  case D3D_PRIMITIVE_TOPOLOGY_LINESTRIP:
    return {32, 31};
  case D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST:
    return {30, 30};
  case D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP:
    return {32, 30};
  case D3D_PRIMITIVE_TOPOLOGY_LINELIST_ADJ:
    return {32, 32};
  case D3D_PRIMITIVE_TOPOLOGY_LINESTRIP_ADJ:
    return {32, 29};
  case D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST_ADJ:
    return {30, 30};
  case D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP_ADJ:
    return {32, 28};
  case D3D_PRIMITIVE_TOPOLOGY_1_CONTROL_POINT_PATCHLIST:
  return {32, 32};
  case D3D_PRIMITIVE_TOPOLOGY_2_CONTROL_POINT_PATCHLIST:
  return {32, 32};
  case D3D_PRIMITIVE_TOPOLOGY_3_CONTROL_POINT_PATCHLIST:
  return {30, 30};
  case D3D_PRIMITIVE_TOPOLOGY_4_CONTROL_POINT_PATCHLIST:
  return {32, 32};
  case D3D_PRIMITIVE_TOPOLOGY_5_CONTROL_POINT_PATCHLIST:
  return {30, 30};
  case D3D_PRIMITIVE_TOPOLOGY_6_CONTROL_POINT_PATCHLIST:
  return {30, 30};
  case D3D_PRIMITIVE_TOPOLOGY_7_CONTROL_POINT_PATCHLIST:
  return {28, 28};
  case D3D_PRIMITIVE_TOPOLOGY_8_CONTROL_POINT_PATCHLIST:
  return {32, 32};
  case D3D_PRIMITIVE_TOPOLOGY_9_CONTROL_POINT_PATCHLIST:
  return {27, 27};
  case D3D_PRIMITIVE_TOPOLOGY_10_CONTROL_POINT_PATCHLIST:
  return {30, 30};
  case D3D_PRIMITIVE_TOPOLOGY_11_CONTROL_POINT_PATCHLIST:
  return {22, 22};
  case D3D_PRIMITIVE_TOPOLOGY_12_CONTROL_POINT_PATCHLIST:
  return {24, 24};
  case D3D_PRIMITIVE_TOPOLOGY_13_CONTROL_POINT_PATCHLIST:
  return {26, 26};
  case D3D_PRIMITIVE_TOPOLOGY_14_CONTROL_POINT_PATCHLIST:
  return {28, 28};
  case D3D_PRIMITIVE_TOPOLOGY_15_CONTROL_POINT_PATCHLIST:
  return {30, 30};
  case D3D_PRIMITIVE_TOPOLOGY_16_CONTROL_POINT_PATCHLIST:
  return {32, 32};
  case D3D_PRIMITIVE_TOPOLOGY_17_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_18_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_19_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_20_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_21_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_22_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_23_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_24_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_25_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_26_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_27_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_28_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_29_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_30_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_31_CONTROL_POINT_PATCHLIST:
  case D3D_PRIMITIVE_TOPOLOGY_32_CONTROL_POINT_PATCHLIST:
    return {
      uint32_t(primitive) - uint32_t(D3D_PRIMITIVE_TOPOLOGY_1_CONTROL_POINT_PATCHLIST) + 1, 
      uint32_t(primitive) - uint32_t(D3D_PRIMITIVE_TOPOLOGY_1_CONTROL_POINT_PATCHLIST) + 1
    };
  default:
    break;
  }
  DXMT_UNREACHABLE
}

struct Subresource {
  DXGI_FORMAT Format;
  uint32_t MipLevel;
  uint32_t ArraySlice;
  uint32_t Width;
  uint32_t Height;
  uint32_t Depth;
};

class BlitObject {
public:
  ID3D11Resource *pResource;
  MTL_DXGI_FORMAT_DESC FormatDescription;
  D3D11_RESOURCE_DIMENSION Dimension;
  union {
    D3D11_TEXTURE1D_DESC Texture1DDesc;
    D3D11_TEXTURE2D_DESC1 Texture2DDesc;
    D3D11_TEXTURE3D_DESC1 Texture3DDesc;
    D3D11_BUFFER_DESC BufferDesc;
  };

  BlitObject(MTLD3D11Device *pDevice, ID3D11Resource *pResource) : pResource(pResource) {
    pResource->GetType(&Dimension);
    switch (Dimension) {
    case D3D11_RESOURCE_DIMENSION_UNKNOWN:
      break;
    case D3D11_RESOURCE_DIMENSION_BUFFER:
      static_cast<ID3D11Buffer *>(pResource)->GetDesc(&BufferDesc);
      break;
    case D3D11_RESOURCE_DIMENSION_TEXTURE1D:
      static_cast<ID3D11Texture1D *>(pResource)->GetDesc(&Texture1DDesc);
      MTLQueryDXGIFormat(pDevice->GetMTLDevice(), Texture1DDesc.Format, FormatDescription);
      break;
    case D3D11_RESOURCE_DIMENSION_TEXTURE2D:
      static_cast<ID3D11Texture2D1 *>(pResource)->GetDesc1(&Texture2DDesc);
      MTLQueryDXGIFormat(pDevice->GetMTLDevice(), Texture2DDesc.Format, FormatDescription);
      break;
    case D3D11_RESOURCE_DIMENSION_TEXTURE3D:
      static_cast<ID3D11Texture3D1 *>(pResource)->GetDesc1(&Texture3DDesc);
      MTLQueryDXGIFormat(pDevice->GetMTLDevice(), Texture3DDesc.Format, FormatDescription);
      break;
    }
  };
};

class TextureCopyCommand {
public:
  ID3D11Resource *pSrc;
  ID3D11Resource *pDst;
  uint32_t SrcSubresource;
  uint32_t DstSubresource;

  Subresource Src;
  Subresource Dst;
  WMTOrigin SrcOrigin;
  WMTSize SrcSize;
  WMTOrigin DstOrigin;

  MTL_DXGI_FORMAT_DESC SrcFormat;
  MTL_DXGI_FORMAT_DESC DstFormat;

  bool DimensionIncompatible;
  bool Invalid = true;

  TextureCopyCommand(
      BlitObject &Dst_, UINT DstSubresource, UINT DstX, UINT DstY, UINT DstZ, BlitObject &Src_, UINT SrcSubresource,
      const D3D11_BOX *pSrcBox
  ) :
      pSrc(Src_.pResource),
      pDst(Dst_.pResource),
      SrcSubresource(SrcSubresource),
      DstSubresource(DstSubresource),
      SrcFormat(Src_.FormatDescription),
      DstFormat(Dst_.FormatDescription),
      DimensionIncompatible(Dst_.Dimension != Src_.Dimension) {

    if (SrcFormat.PixelFormat == WMTPixelFormatInvalid)
      return;
    if (DstFormat.PixelFormat == WMTPixelFormatInvalid)
      return;

    switch (Dst_.Dimension) {
    default: {
      return;
    }
    case D3D11_RESOURCE_DIMENSION_TEXTURE1D: {
      D3D11_TEXTURE1D_DESC &dst_desc = Dst_.Texture1DDesc;
      if (DstSubresource >= dst_desc.MipLevels * dst_desc.ArraySize) return;

      Dst.Format = dst_desc.Format;
      Dst.MipLevel = DstSubresource % dst_desc.MipLevels;
      Dst.ArraySlice = DstSubresource / dst_desc.MipLevels;
      Dst.Width = std::max(1u, dst_desc.Width >> Dst.MipLevel);
      Dst.Height = 1;
      Dst.Depth = 1;
      break;
    }
    case D3D11_RESOURCE_DIMENSION_TEXTURE2D: {
      D3D11_TEXTURE2D_DESC1 &dst_desc = Dst_.Texture2DDesc;
      if (DstSubresource >= dst_desc.MipLevels * dst_desc.ArraySize) return;

      Dst.Format = dst_desc.Format;
      Dst.MipLevel = DstSubresource % dst_desc.MipLevels;
      Dst.ArraySlice = DstSubresource / dst_desc.MipLevels;
      Dst.Width = std::max(1u, dst_desc.Width >> Dst.MipLevel);
      Dst.Height = std::max(1u, dst_desc.Height >> Dst.MipLevel);
      Dst.Depth = 1;
      break;
    }
    case D3D11_RESOURCE_DIMENSION_TEXTURE3D: {
      D3D11_TEXTURE3D_DESC1 &dst_desc = Dst_.Texture3DDesc;
      if (DstSubresource >= dst_desc.MipLevels) return;

      Dst.Format = dst_desc.Format;
      Dst.MipLevel = DstSubresource;
      Dst.ArraySlice = 0;
      Dst.Width = std::max(1u, dst_desc.Width >> Dst.MipLevel);
      Dst.Height = std::max(1u, dst_desc.Height >> Dst.MipLevel);
      Dst.Depth = std::max(1u, dst_desc.Depth >> Dst.MipLevel);
      break;
    }
    }

    switch (Src_.Dimension) {
    default: {
      return;
    }
    case D3D11_RESOURCE_DIMENSION_TEXTURE1D: {
      D3D11_TEXTURE1D_DESC &src_desc = Src_.Texture1DDesc;
      if (SrcSubresource >= src_desc.MipLevels * src_desc.ArraySize) return;

      Src.Format = src_desc.Format;
      Src.MipLevel = SrcSubresource % src_desc.MipLevels;
      Src.ArraySlice = SrcSubresource / src_desc.MipLevels;
      Src.Width = std::max(1u, src_desc.Width >> Src.MipLevel);
      Src.Height = 1;
      Src.Depth = 1;

      break;
    }
    case D3D11_RESOURCE_DIMENSION_TEXTURE2D: {
      D3D11_TEXTURE2D_DESC1 &src_desc = Src_.Texture2DDesc;
      if (SrcSubresource >= src_desc.MipLevels * src_desc.ArraySize) return;

      Src.Format = src_desc.Format;
      Src.MipLevel = SrcSubresource % src_desc.MipLevels;
      Src.ArraySlice = SrcSubresource / src_desc.MipLevels;
      Src.Width = std::max(1u, src_desc.Width >> Src.MipLevel);
      Src.Height = std::max(1u, src_desc.Height >> Src.MipLevel);
      Src.Depth = 1;

      break;
    }
    case D3D11_RESOURCE_DIMENSION_TEXTURE3D: {
      D3D11_TEXTURE3D_DESC1 &src_desc = Src_.Texture3DDesc;
      if (SrcSubresource >= src_desc.MipLevels) return;

      Src.Format = src_desc.Format;
      Src.MipLevel = SrcSubresource;
      Src.ArraySlice = 0;
      Src.Width = std::max(1u, src_desc.Width >> Src.MipLevel);
      Src.Height = std::max(1u, src_desc.Height >> Src.MipLevel);
      Src.Depth = std::max(1u, src_desc.Depth >> Src.MipLevel);
      break;
    }
    }

    D3D11_BOX SrcBox;

    if (pSrcBox) {
      if (pSrcBox->left >= pSrcBox->right)
        return;
      if (pSrcBox->top >= pSrcBox->bottom)
        return;
      if (pSrcBox->front >= pSrcBox->back)
        return;
      SrcBox = *pSrcBox;
    } else {
      SrcBox = {0, 0, 0, Src.Width, Src.Height, Src.Depth};
    }

    // Discard, if source box does't overlap with source size at all
    if (SrcBox.left >= Src.Width)
      return;
    if (SrcBox.top >= Src.Height)
      return;
    if (SrcBox.front >= Src.Depth)
      return;

    // Discard, if dest origin is not even within dest
    if (DstX >= Dst.Width)
      return;
    if (DstY >= Dst.Height)
      return;
    if (DstZ >= Dst.Depth)
      return;

    // Clip source box, if it's larger than source size
    // It is useful for copying between BC textures
    // since Metal takes virtual size
    // while D3D11 requires block size aligned (typically 4x)
    SrcBox.right = std::min(SrcBox.right, Src.Width);
    SrcBox.bottom = std::min(SrcBox.bottom, Src.Height);
    SrcBox.back = std::min(SrcBox.back, Src.Depth);

    if ((DstFormat.Flag & MTL_DXGI_FORMAT_BC) == (SrcFormat.Flag & MTL_DXGI_FORMAT_BC)) {
      // Discard, if the copy overflow
      if ((DstX + SrcBox.right - SrcBox.left) > Dst.Width)
        return;
      if ((DstY + SrcBox.bottom - SrcBox.top) > Dst.Height)
        return;
      if ((DstZ + SrcBox.back - SrcBox.front) > Dst.Depth)
        return;
    }

    DstOrigin = {DstX, DstY, DstZ};
    SrcOrigin = {SrcBox.left, SrcBox.top, SrcBox.front};
    SrcSize = {SrcBox.right - SrcBox.left, SrcBox.bottom - SrcBox.top, SrcBox.back - SrcBox.front};

    Invalid = false;
  }
};

class TextureUpdateCommand {
public:
  ID3D11Resource *pDst;
  UINT DstSubresource;
  Subresource Dst;
  WMTOrigin DstOrigin;
  WMTSize DstSize;
  uint32_t EffectiveBytesPerRow;
  uint32_t EffectiveRows;

  MTL_DXGI_FORMAT_DESC DstFormat;

  bool Invalid = true;

  TextureUpdateCommand(BlitObject &Dst_, UINT DstSubresource, const D3D11_BOX *pDstBox) :
      pDst(Dst_.pResource),
      DstSubresource(DstSubresource),
      DstFormat(Dst_.FormatDescription) {

    if (DstFormat.PixelFormat == WMTPixelFormatInvalid || DstFormat.BytesPerTexel == 0)
      return;

    switch (Dst_.Dimension) {
    default: {
      return;
    }
    case D3D11_RESOURCE_DIMENSION_TEXTURE1D: {
      D3D11_TEXTURE1D_DESC &dst_desc = Dst_.Texture1DDesc;

      if (DstSubresource >= dst_desc.MipLevels * dst_desc.ArraySize)
        return;

      Dst.Format = dst_desc.Format;
      Dst.MipLevel = DstSubresource % dst_desc.MipLevels;
      Dst.ArraySlice = DstSubresource / dst_desc.MipLevels;
      Dst.Width = std::max(1u, dst_desc.Width >> Dst.MipLevel);
      Dst.Height = 1;
      Dst.Depth = 1;
      break;
    }
    case D3D11_RESOURCE_DIMENSION_TEXTURE2D: {
      D3D11_TEXTURE2D_DESC1 dst_desc = Dst_.Texture2DDesc;

      if (DstSubresource >= dst_desc.MipLevels * dst_desc.ArraySize)
        return;

      Dst.Format = dst_desc.Format;
      Dst.MipLevel = DstSubresource % dst_desc.MipLevels;
      Dst.ArraySlice = DstSubresource / dst_desc.MipLevels;
      Dst.Width = std::max(1u, dst_desc.Width >> Dst.MipLevel);
      Dst.Height = std::max(1u, dst_desc.Height >> Dst.MipLevel);
      Dst.Depth = 1;
      break;
    }
    case D3D11_RESOURCE_DIMENSION_TEXTURE3D: {
      D3D11_TEXTURE3D_DESC1 dst_desc = Dst_.Texture3DDesc;

      if (DstSubresource >= dst_desc.MipLevels)
        return;

      Dst.Format = dst_desc.Format;
      Dst.MipLevel = DstSubresource;
      Dst.ArraySlice = 0;
      Dst.Width = std::max(1u, dst_desc.Width >> Dst.MipLevel);
      Dst.Height = std::max(1u, dst_desc.Height >> Dst.MipLevel);
      Dst.Depth = std::max(1u, dst_desc.Depth >> Dst.MipLevel);
      break;
    }
    }

    D3D11_BOX DstBox;

    if (pDstBox) {
      if (pDstBox->left >= pDstBox->right)
        return;
      if (pDstBox->top >= pDstBox->bottom)
        return;
      if (pDstBox->front >= pDstBox->back)
        return;
      DstBox = *pDstBox;
    } else {
      DstBox = {0, 0, 0, Dst.Width, Dst.Height, Dst.Depth};
    }

    // Discard, if box does't overlap with the texture at all
    if (DstBox.left >= Dst.Width)
      return;
    if (DstBox.top >= Dst.Height)
      return;
    if (DstBox.front >= Dst.Depth)
      return;

    // It is useful for copying between BC textures
    // since Metal takes virtual size
    // while D3D11 requires block size aligned (typically 4x)
    DstBox.right = std::min(DstBox.right, Dst.Width);
    DstBox.bottom = std::min(DstBox.bottom, Dst.Height);
    DstBox.back = std::min(DstBox.back, Dst.Depth);

    DstOrigin = {DstBox.left, DstBox.top, DstBox.front};
    DstSize = {DstBox.right - DstBox.left, DstBox.bottom - DstBox.top, DstBox.back - DstBox.front};

    if (DstFormat.Flag & MTL_DXGI_FORMAT_BC) {
      EffectiveBytesPerRow = (align(DstSize.width, 4u) >> 2) * DstFormat.BytesPerTexel;
      EffectiveRows = align(DstSize.height, 4u) >> 2;
    } else {
      EffectiveBytesPerRow = DstSize.width * DstFormat.BytesPerTexel;
      EffectiveRows = DstSize.height;
    }

    Invalid = false;
  }
};

struct DXMT_DRAW_ARGUMENTS {
  uint32_t VertexCount;
  uint32_t InstanceCount;
  uint32_t StartVertex;
  uint32_t StartInstance;
};

struct DXMT_DRAW_INDEXED_ARGUMENTS {
  uint32_t IndexCount;
  uint32_t InstanceCount;
  uint32_t StartIndex;
  int32_t BaseVertex;
  uint32_t StartInstance;
};

struct DXMT_DISPATCH_ARGUMENTS {
  uint32_t X;
  uint32_t Y;
  uint32_t Z;
};

template <typename ContextInternalState>
class MTLD3D11ContextExt;

enum class DrawCallStatus { Invalid, Ordinary, Tessellation, Geometry };

template <typename ContextInternalState> class MTLD3D11DeviceContextImplBase : public MTLD3D11DeviceContextBase {
  template<typename ContextInternalState_>
  friend class MTLD3D11ContextExt;

  using mutex_t = ContextInternalState::device_mutex_t;
public:
  HRESULT
  STDMETHODCALLTYPE
  QueryInterface(REFIID riid, void **ppvObject) override {
    if (ppvObject == nullptr)
      return E_POINTER;

    *ppvObject = nullptr;

    if (riid == __uuidof(IUnknown) || riid == __uuidof(ID3D11DeviceChild) || riid == __uuidof(ID3D11DeviceContext) ||
        riid == __uuidof(ID3D11DeviceContext1) || riid == __uuidof(ID3D11DeviceContext2) ||
        riid == __uuidof(ID3D11DeviceContext3) || riid == __uuidof(ID3D11DeviceContext4) ||
        riid == __uuidof(IMTLD3D11DeviceContext)) {
      *ppvObject = ref(this);
      return S_OK;
    }

    if (riid == __uuidof(IMTLD3D11ContextExt) || riid == __uuidof(IMTLD3D11ContextExt1)) {
      *ppvObject = ref(&ext_);
      return S_OK;
    }

    if (riid == __uuidof(ID3DUserDefinedAnnotation)) {
      *ppvObject = ref(&annotation_);
      return S_OK;
    }

    if (logQueryInterfaceError(__uuidof(ID3D11DeviceContext4), riid)) {
      WARN("D3D11DeviceContext: Unknown interface query ", str::format(riid));
    }
    return E_NOINTERFACE;
  }

  void
  STDMETHODCALLTYPE
  SetResourceMinLOD(ID3D11Resource *pResource, FLOAT MinLOD) override {
    if (auto expected = com_cast<IMTLMinLODClampable>(pResource)) {
      expected->SetMinLOD(MinLOD);
    }
  }

  FLOAT
  STDMETHODCALLTYPE
  GetResourceMinLOD(ID3D11Resource *pResource) override {
    if (auto expected = com_cast<IMTLMinLODClampable>(pResource)) {
      return expected->GetMinLOD();
    }
    return 0.0f;
  }

#pragma region Resource Manipulation

  void
  STDMETHODCALLTYPE
  ClearRenderTargetView(ID3D11RenderTargetView *pRenderTargetView, const FLOAT ColorRGBA[4]) override {
    std::lock_guard<mutex_t> lock(mutex);

    ClearRenderTargetView(static_cast<D3D11RenderTargetView *>(pRenderTargetView), ColorRGBA);
  }

  void
  STDMETHODCALLTYPE
  ClearUnorderedAccessViewUint(ID3D11UnorderedAccessView *pUnorderedAccessView, const UINT Values[4]) override {
    std::lock_guard<mutex_t> lock(mutex);

    ClearUnorderedAccessViewUint(static_cast<D3D11UnorderedAccessView *>(pUnorderedAccessView), Values);
  }

  void
  STDMETHODCALLTYPE
  ClearUnorderedAccessViewUint(D3D11UnorderedAccessView *pUAV, const UINT Values[4]) {
    InvalidateCurrentPass(true);
    SwitchToComputeEncoder();
    D3D11_UNORDERED_ACCESS_VIEW_DESC desc;
    pUAV->GetDesc(&desc);
    if (desc.ViewDimension == D3D11_UAV_DIMENSION_BUFFER)
      EmitOP([=, buffer = pUAV->buffer(), viewId = pUAV->viewId(), slice = pUAV->bufferSlice(),
            value = std::array<uint32_t, 4>({Values[0], Values[1], Values[2], Values[3]}),
            is_raw = desc.Buffer.Flags & D3D11_BUFFER_UAV_FLAG_RAW,
            format = desc.Format](ArgumentEncodingContext &enc) mutable {
        if (is_raw || format == DXGI_FORMAT_UNKNOWN) {
          if ((slice.byteLength >> 2) == 0)
            return;
          auto [buffer_alloc, offset] = enc.access(buffer, slice.byteOffset, slice.byteLength, ResourceAccess::Write);
          enc.emulated_cmd.ClearBufferUint(buffer_alloc->buffer(), slice.byteOffset + offset, slice.byteLength >> 2, value);
        } else {
          if (slice.elementCount == 0)
            return;
          auto view_format = buffer->pixelFormat(viewId);
          auto uint_format = MTLGetUnsignedIntegerFormat(view_format);
          if (view_format == WMTPixelFormatRG11B10Float) {
            uint_format = WMTPixelFormatR32Uint;
            value[0] = ((value[0] & 0x7FFu) << 0) | ((value[1] & 0x7FFu) << 11) | ((value[2] & 0x3FFu) << 22);
          } else if (view_format == WMTPixelFormatBGRA8Unorm || view_format == WMTPixelFormatBGRA8Unorm_sRGB ||
                     view_format == WMTPixelFormatBGRX8Unorm || view_format == WMTPixelFormatBGRX8Unorm_sRGB) {
            std::swap(value[0], value[2]);
          } else if (view_format == WMTPixelFormatA8Unorm) {
            value[0] = value[3];
          }
          if (uint_format == WMTPixelFormatInvalid) {
            WARN("ClearUnorderedAccessViewUint: unhandled buffer format ", view_format);
            return;
          }
          auto viewChecked = buffer->checkViewUseFormat(viewId, uint_format);
          auto [view, element_offset] = enc.access(buffer, viewChecked, ResourceAccess::Write);
          enc.emulated_cmd.ClearTextureBufferUint(view.texture, slice.firstElement + element_offset, slice.elementCount, value);
        }
      });
    else
      EmitOP([=, texture = pUAV->texture(), viewId = pUAV->viewId(),
            value = std::array<uint32_t, 4>({Values[0], Values[1], Values[2], Values[3]}),
            dimension = desc.ViewDimension](ArgumentEncodingContext &enc) mutable {
        auto view_format = texture->pixelFormat(viewId);
        auto uint_format = MTLGetUnsignedIntegerFormat((WMTPixelFormat)view_format);
        /* RG11B10Float / BGRA8 / A8 special cases */
        if (view_format == WMTPixelFormatRG11B10Float) {
          uint_format = WMTPixelFormatR32Uint;
          value[0] = ((value[0] & 0x7FFu) << 0) | ((value[1] & 0x7FFu) << 11) | ((value[2] & 0x3FFu) << 22);
        } else if (view_format == WMTPixelFormatBGRA8Unorm || view_format == WMTPixelFormatBGRA8Unorm_sRGB ||
                   view_format == WMTPixelFormatBGRX8Unorm || view_format == WMTPixelFormatBGRX8Unorm_sRGB) {
          std::swap(value[0], value[2]);
        } else if (view_format == WMTPixelFormatA8Unorm) {
          value[0] = value[3];
        }

        if (uint_format == WMTPixelFormatInvalid) {
          WARN("ClearUnorderedAccessViewUint: unhandled format ", view_format);
          return;
        }
        auto viewChecked = texture->checkViewUseFormat(viewId, uint_format);
        WMT::Texture texture_handle = enc.access(texture, viewChecked, ResourceAccess::Write).texture;
        switch (dimension) {
        default:
          break;
        case D3D11_UAV_DIMENSION_TEXTURE1D:
        case D3D11_UAV_DIMENSION_TEXTURE2D:
          enc.emulated_cmd.ClearTexture2DUint(texture_handle, value);
          break;
        case D3D11_UAV_DIMENSION_TEXTURE1DARRAY:
        case D3D11_UAV_DIMENSION_TEXTURE2DARRAY:
          enc.emulated_cmd.ClearTexture2DArrayUint(texture_handle, value);
          break;
        case D3D11_UAV_DIMENSION_TEXTURE3D:
          enc.emulated_cmd.ClearTexture3DUint(texture_handle, value);
          break;
        }
      });
    InvalidateCurrentPass();
  }

  void
  STDMETHODCALLTYPE
  ClearUnorderedAccessViewFloat(ID3D11UnorderedAccessView *pUnorderedAccessView, const FLOAT Values[4]) override {
    std::lock_guard<mutex_t> lock(mutex);

    ClearUnorderedAccessViewFloat(static_cast<D3D11UnorderedAccessView *>(pUnorderedAccessView), Values);
  }

  void
  STDMETHODCALLTYPE
  ClearUnorderedAccessViewFloat(D3D11UnorderedAccessView *pUAV, const FLOAT Values[4])  {
    InvalidateCurrentPass(true);
    SwitchToComputeEncoder();
    D3D11_UNORDERED_ACCESS_VIEW_DESC desc;
    pUAV->GetDesc(&desc);
    if (desc.ViewDimension == D3D11_UAV_DIMENSION_BUFFER)
      EmitOP([=, buffer = pUAV->buffer(), viewId = pUAV->viewId(), slice = pUAV->bufferSlice(),
            value = std::array<float, 4>({Values[0], Values[1], Values[2], Values[3]}),
            is_raw = desc.Buffer.Flags & D3D11_BUFFER_UAV_FLAG_RAW,
            format = desc.Format](ArgumentEncodingContext &enc) {
        if (is_raw || format == DXGI_FORMAT_UNKNOWN) {
          if ((slice.byteLength >> 2) == 0)
            return;
          auto [buffer_alloc, offset] = enc.access(buffer, slice.byteOffset, slice.byteLength, ResourceAccess::Write);
          enc.emulated_cmd.ClearBufferFloat(buffer_alloc->buffer(), slice.byteOffset + offset, slice.byteLength >> 2, value);
        } else {
          if (slice.elementCount == 0)
            return;
          // D3D11 spec: ClearUnorderedAccessViewFloat only applies to FLOAT/UNORM/SNORM UAVs;
          // integer UAVs are invalid and must not be bound to texture_buffer<float>.
          if (IsIntegerColorFormat(buffer->pixelFormat(viewId)))
            return;
          auto [view, element_offset] = enc.access(buffer, viewId, ResourceAccess::Write);
          enc.emulated_cmd.ClearTextureBufferFloat(view.texture, slice.firstElement + element_offset, slice.elementCount, value);
        }
      });
    else
      EmitOP([=, texture = pUAV->texture(), viewId = pUAV->viewId(), dimension = desc.ViewDimension,
            value = std::array<float, 4>({Values[0], Values[1], Values[2], Values[3]})](ArgumentEncodingContext &enc) {
        if (IsIntegerColorFormat(texture->pixelFormat(viewId)))
          return;
        WMT::Texture texture_handle = enc.access(texture, viewId, ResourceAccess::Write).texture;
        switch (dimension) {
        default:
          break;
        case D3D11_UAV_DIMENSION_TEXTURE1D:
        case D3D11_UAV_DIMENSION_TEXTURE2D:
          enc.emulated_cmd.ClearTexture2DFloat(texture_handle, value);
          break;
        case D3D11_UAV_DIMENSION_TEXTURE1DARRAY:
        case D3D11_UAV_DIMENSION_TEXTURE2DARRAY:
          enc.emulated_cmd.ClearTexture2DArrayFloat(texture_handle, value);
          break;
        case D3D11_UAV_DIMENSION_TEXTURE3D:
          enc.emulated_cmd.ClearTexture3DFloat(texture_handle, value);
          break;
        }
      });
    InvalidateCurrentPass();
  }

  void
  STDMETHODCALLTYPE
  ClearDepthStencilView(ID3D11DepthStencilView *pDepthStencilView, UINT ClearFlags, FLOAT Depth, UINT8 Stencil)
      override {
    std::lock_guard<mutex_t> lock(mutex);

    ClearDepthStencilView(static_cast<D3D11DepthStencilView*>(pDepthStencilView), ClearFlags, Depth, Stencil);
  }

  void
  STDMETHODCALLTYPE
  ClearView(ID3D11View *pView, const FLOAT Color[4], const D3D11_RECT *pRect, UINT NumRects) override {
    std::lock_guard<mutex_t> lock(mutex);

    if (NumRects && !pRect)
      return;
    if (!pView)
      return;

    auto color = std::array<float, 4>({Color[0], Color[1], Color[2], Color[3]});

    while (auto expected = com_cast<ID3D11RenderTargetView>(pView)) {
      auto rtv = static_cast<D3D11RenderTargetView *>(expected.ptr());
      // d3d11 spec: ClearView doesn’t support 3D textures.
      if (rtv->texture()->textureType(rtv->viewId()) == WMTTextureType3D)
        return;
      // check if rtv is fully cleared (which can be potentially optimized as a LoadActionClear)
      while (NumRects <= 1) {
        if (pRect) {
          if (pRect[0].top != 0 || pRect[0].left != 0)
            break;
          if (pRect[0].bottom < 0 || pRect[0].right < 0)
            break;
          if (uint32_t(pRect[0].right) != rtv->description().Width)
            break;
          if (uint32_t(pRect[0].bottom) != rtv->description().Height)
            break;
        }
        return ClearRenderTargetView(rtv, Color);
      }
      InvalidateCurrentPass(true);
      EmitST([texture = rtv->texture(), view = rtv->viewId(), plane = rtv->description().DepthPlane](ArgumentEncodingContext &enc) {
        enc.clear_rt_cmd.begin(texture, view, plane);
      });
      for (unsigned i = 0; i < NumRects; i++) {
        auto rect = pRect[i];
        uint32_t rect_offset_x = std::max(rect.left, (LONG)0);
        uint32_t rect_offset_y = std::max(rect.top, (LONG)0);
        int32_t rect_width = rect.right - rect_offset_x;
        int32_t rect_height = rect.bottom - rect_offset_y;
        if (rect_height <= 0 || rect_width <= 0)
          continue;
        EmitOP([=, array_length = rtv->description().RenderTargetArrayLength](ArgumentEncodingContext &enc) {
          enc.clear_rt_cmd.clear(rect_offset_x, rect_offset_y, rect_width, rect_height, array_length, color);
        });
      }
      EmitST([](ArgumentEncodingContext &enc) { 
        enc.clear_rt_cmd.end();
      });
      return;
    }

    while (auto expected = com_cast<ID3D11DepthStencilView>(pView)) {
      auto dsv = static_cast<D3D11DepthStencilView *>(expected.ptr());
      // d3d11 spec: ClearView doesn’t support 3D textures.
      if (dsv->texture()->textureType(dsv->viewId()) == WMTTextureType3D)
        return;
      // check if rtv is fully cleared (which can be potentially optimized as a LoadActionClear)
      while (NumRects <= 1) {
        if (pRect) {
          if (pRect[0].top != 0 || pRect[0].left != 0)
            break;
          if (pRect[0].bottom < 0 || pRect[0].right < 0)
            break;
          if (uint32_t(pRect[0].right) != dsv->description().Width)
            break;
          if (uint32_t(pRect[0].bottom) != dsv->description().Height)
            break;
        }
        return ClearDepthStencilView(dsv, D3D11_CLEAR_DEPTH, color[0], 0);
      }
      InvalidateCurrentPass(true);
      EmitST([texture = dsv->texture(), view = dsv->viewId()](ArgumentEncodingContext &enc) {
        enc.clear_rt_cmd.begin(texture, view, 0, D3D11_CLEAR_DEPTH);
      });
      for (unsigned i = 0; i < NumRects; i++) {
        auto rect = pRect[i];
        uint32_t rect_offset_x = std::max(rect.left, (LONG)0);
        uint32_t rect_offset_y = std::max(rect.top, (LONG)0);
        int32_t rect_width = rect.right - rect_offset_x;
        int32_t rect_height = rect.bottom - rect_offset_y;
        if (rect_height <= 0 || rect_width <= 0)
          continue;
        EmitOP([=, depth = color[0]](ArgumentEncodingContext &enc) {
          enc.clear_rt_cmd.clear(rect_offset_x, rect_offset_y, rect_width, rect_height, depth, 0);
        });
      }
      EmitST([](ArgumentEncodingContext &enc) { 
        enc.clear_rt_cmd.end();
      });
      return;
    }

    if (auto expected = com_cast<ID3D11UnorderedAccessView>(pView)) {
      InvalidateCurrentPass(true);
      auto uav = static_cast<D3D11UnorderedAccessView *>(expected.ptr());
      D3D11_UNORDERED_ACCESS_VIEW_DESC1 desc;
      uav->GetDesc1(&desc);
      if (desc.ViewDimension != D3D11_UAV_DIMENSION_BUFFER) {
        EmitST([=, texture = uav->texture(),
                view = uav->viewId()](ArgumentEncodingContext &enc) {
          enc.clear_uav_cmd.begin(color, texture.ptr(), view);
        });
      } else if (desc.Buffer.Flags & D3D11_BUFFER_UAV_FLAG_RAW) {
        EmitST([=, buffer = uav->buffer(),
                view = uav->viewId()](ArgumentEncodingContext &enc) {
          enc.clear_uav_cmd.begin(color, buffer.ptr(), view);
        });
      } else {
        EmitST([=, buffer = uav->buffer()](ArgumentEncodingContext &enc) {
          enc.clear_uav_cmd.begin(color, buffer.ptr());
        });
      }
      for (unsigned i = 0; i < NumRects; i++) {
        auto rect = pRect[i];
        uint32_t rect_offset_x = std::max(rect.left, (LONG)0);
        uint32_t rect_offset_y = std::max(rect.top, (LONG)0);
        int32_t rect_width = rect.right - rect_offset_x;
        int32_t rect_height = rect.bottom - rect_offset_y;
        if (rect_height <= 0 || rect_width <= 0)
          continue;
        EmitOP([=](ArgumentEncodingContext &enc) {
          enc.clear_uav_cmd.clear(rect_offset_x, rect_offset_y, rect_width, rect_height);
        });
      }
      EmitST([](ArgumentEncodingContext &enc) { enc.clear_uav_cmd.end(); });
      return;
    }
  }

  void
  STDMETHODCALLTYPE
  GenerateMips(ID3D11ShaderResourceView *pShaderResourceView) override {
    std::lock_guard<mutex_t> lock(mutex);

    if (auto srv = static_cast<D3D11ShaderResourceView *>(pShaderResourceView)) {
      if (!srv->resource_ || !(srv->resource_->miscFlags() & D3D11_RESOURCE_MISC_GENERATE_MIPS)) {
        return;
      }
      D3D11_SHADER_RESOURCE_VIEW_DESC desc;
      pShaderResourceView->GetDesc(&desc);
      if (desc.ViewDimension == D3D11_SRV_DIMENSION_BUFFER ||
          desc.ViewDimension == D3D11_SRV_DIMENSION_BUFFEREX ||
          desc.ViewDimension == D3D11_SRV_DIMENSION_TEXTURE2DMS ||
          desc.ViewDimension == D3D11_SRV_DIMENSION_TEXTURE2DMSARRAY) {
        return;
      }
      auto tex = srv->texture();
      if (!tex) {
        return;
      }
      auto viewId = srv->viewId();
      auto fmt = tex->pixelFormat(viewId);
      auto target_fmt = (fmt == WMTPixelFormatA8Unorm) ? WMTPixelFormatR8Unorm : fmt;
      auto cap = device->GetMTLPixelFormatCapability(target_fmt);
      // Metal generateMipmapsForTexture requires a color-renderable, filterable
      // format; D3D10/11 silently ignores GenerateMips on integer or unsupported views.
      if (!any_bit_set(cap & FormatCapability::Filter) || !any_bit_set(cap & FormatCapability::Color)) {
        return;
      }
      SwitchToBlitEncoder(CommandBufferState::BlitEncoderActive);
      EmitOP([tex = std::move(tex), viewId, fmt](ArgumentEncodingContext &enc) {
        // workaround: mipmap generation of a8unorm is borked, so use a r8unorm view
        auto fixedViewId = viewId;
        if (fmt == WMTPixelFormatA8Unorm && (tex->usage() & WMTTextureUsagePixelFormatView)) {
          fixedViewId = tex->checkViewUseFormat(viewId, WMTPixelFormatR8Unorm);
        }
        WMT::Texture texture = enc.access(tex, fixedViewId, ResourceAccess::ReadWrite).texture;
        if (texture.mipmapLevelCount() > 1) {
          auto &cmd = enc.encodeBlitCommand<wmtcmd_blit_generate_mipmaps>();
          cmd.type = WMTBlitCommandGenerateMipmaps;
          cmd.texture = texture;
        }
      });
    }
  }

  void
  STDMETHODCALLTYPE
  ResolveSubresource(
      ID3D11Resource *pDstResource, UINT DstSubresource, ID3D11Resource *pSrcResource, UINT SrcSubresource,
      DXGI_FORMAT Format
  ) override {
    std::lock_guard<mutex_t> lock(mutex);

    if (!pDstResource || !pSrcResource)
      return;
    if (pDstResource == pSrcResource && DstSubresource == SrcSubresource)
      return;

    BlitObject Dst(device, pDstResource);
    if (Dst.Dimension != D3D11_RESOURCE_DIMENSION_TEXTURE2D)
      return;
    if (Dst.Texture2DDesc.SampleDesc.Count != 1)
      return;
    if (DstSubresource >= Dst.Texture2DDesc.MipLevels * Dst.Texture2DDesc.ArraySize)
      return;

    BlitObject Src(device, pSrcResource);
    if (Src.Dimension != D3D11_RESOURCE_DIMENSION_TEXTURE2D)
      return;
    if (SrcSubresource >= Src.Texture2DDesc.MipLevels * Src.Texture2DDesc.ArraySize)
      return;

    if (Src.Texture2DDesc.SampleDesc.Count == 1)
      return CopyTexture(TextureCopyCommand(Dst, DstSubresource, 0, 0, 0, Src, SrcSubresource, nullptr));


    MTL_DXGI_FORMAT_DESC format_desc;
    if (FAILED(MTLQueryDXGIFormat(device->GetMTLDevice(), Format, format_desc))) {
      ERR("ResolveSubresource: invalid format ", Format);
      return;
    }
    InvalidateCurrentPass(true);
    EmitOP([src = static_cast<D3D11ResourceCommon *>(pSrcResource)->texture(),
            dst = static_cast<D3D11ResourceCommon *>(pDstResource)->texture(),
            dst_level = DstSubresource % Dst.Texture2DDesc.MipLevels,
            dst_slice = DstSubresource / Dst.Texture2DDesc.MipLevels, SrcSubresource,
            format = ORIGINAL_FORMAT(format_desc.PixelFormat)](ArgumentEncodingContext &enc) mutable {
      TextureViewDescriptor src_desc;
      src_desc.format = format;
      src_desc.type = src->textureType();
      src_desc.arraySize = 1;
      src_desc.firstArraySlice = SrcSubresource; // src must be a MS(Array) texture which has exactly 1 mipmap level
      src_desc.miplevelCount = 1;
      src_desc.firstMiplevel = 0;

      TextureViewDescriptor dst_desc;
      dst_desc.format = format;
      dst_desc.type = WMTTextureType2D;
      dst_desc.arraySize = 1;
      dst_desc.firstArraySlice = dst_slice;
      dst_desc.miplevelCount = 1;
      dst_desc.firstMiplevel = dst_level;

      auto src_view = src->createView(src_desc);
      auto dst_view = dst->createView(dst_desc);

      enc.resolveTexture(forward_rc(src), src_view, forward_rc(dst), dst_view);
    });
  }

  void
  STDMETHODCALLTYPE
  CopyResource(ID3D11Resource *pDstResource, ID3D11Resource *pSrcResource) override {
    std::lock_guard<mutex_t> lock(mutex);

    if (!pDstResource || !pSrcResource || (pDstResource == pSrcResource))
      return;

    BlitObject Dst(device, pDstResource);
    BlitObject Src(device, pSrcResource);

    switch (Dst.Dimension) {
    case D3D11_RESOURCE_DIMENSION_UNKNOWN:
      break;
    case D3D11_RESOURCE_DIMENSION_BUFFER: {
      if (Src.Dimension != D3D11_RESOURCE_DIMENSION_BUFFER)
        return;
      CopyBuffer((ID3D11Buffer *)pDstResource, 0, 0, 0, 0, (ID3D11Buffer *)pSrcResource, 0, nullptr);
      break;
    }
    case D3D11_RESOURCE_DIMENSION_TEXTURE1D: {
      D3D11_TEXTURE1D_DESC desc;
      ((ID3D11Texture1D *)pSrcResource)->GetDesc(&desc);
      for (auto sub : EnumerateSubresources(desc)) {
        CopyTexture(TextureCopyCommand(Dst, sub.SubresourceId, 0, 0, 0, Src, sub.SubresourceId, nullptr));
      }
      break;
    }
    case D3D11_RESOURCE_DIMENSION_TEXTURE2D: {
      D3D11_TEXTURE2D_DESC1 desc;
      ((ID3D11Texture2D1 *)pSrcResource)->GetDesc1(&desc);
      for (auto sub : EnumerateSubresources(desc)) {
        CopyTexture(TextureCopyCommand(Dst, sub.SubresourceId, 0, 0, 0, Src, sub.SubresourceId, nullptr));
      }
      break;
    }
    case D3D11_RESOURCE_DIMENSION_TEXTURE3D: {
      D3D11_TEXTURE3D_DESC1 desc;
      ((ID3D11Texture3D1 *)pSrcResource)->GetDesc1(&desc);
      for (auto sub : EnumerateSubresources(desc)) {
        CopyTexture(TextureCopyCommand(Dst, sub.SubresourceId, 0, 0, 0, Src, sub.SubresourceId, nullptr));
      }
      break;
    }
    }
  }

  void
  STDMETHODCALLTYPE
  CopySubresourceRegion(
      ID3D11Resource *pDstResource, UINT DstSubresource, UINT DstX, UINT DstY, UINT DstZ, ID3D11Resource *pSrcResource,
      UINT SrcSubresource, const D3D11_BOX *pSrcBox
  ) override {
    CopySubresourceRegion1(pDstResource, DstSubresource, DstX, DstY, DstZ, pSrcResource, SrcSubresource, pSrcBox, 0);
  }

  void
  STDMETHODCALLTYPE
  CopySubresourceRegion1(
      ID3D11Resource *pDstResource, UINT DstSubresource, UINT DstX, UINT DstY, UINT DstZ, ID3D11Resource *pSrcResource,
      UINT SrcSubresource, const D3D11_BOX *pSrcBox, UINT CopyFlags
  ) override {
    std::lock_guard<mutex_t> lock(mutex);

    if (!pDstResource)
      return;
    if (!pSrcResource)
      return;

    BlitObject Dst(device, pDstResource);
    BlitObject Src(device, pSrcResource);

    switch (Dst.Dimension) {
    case D3D11_RESOURCE_DIMENSION_UNKNOWN:
      break;
    case D3D11_RESOURCE_DIMENSION_BUFFER: {
      if (Src.Dimension != D3D11_RESOURCE_DIMENSION_BUFFER)
        return;
      CopyBuffer(
          (ID3D11Buffer *)pDstResource, DstSubresource, DstX, DstY, DstZ, (ID3D11Buffer *)pSrcResource, SrcSubresource,
          pSrcBox
      );
      break;
    }
    default:
      if (Src.Dimension == D3D11_RESOURCE_DIMENSION_BUFFER)
        return;
      CopyTexture(TextureCopyCommand(Dst, DstSubresource, DstX, DstY, DstZ, Src, SrcSubresource, pSrcBox));
      break;
    }
  }

  void
  STDMETHODCALLTYPE
  CopyStructureCount(ID3D11Buffer *pDstBuffer, UINT DstAlignedByteOffset, ID3D11UnorderedAccessView *pSrcView)
      override {
    std::lock_guard<mutex_t> lock(mutex);

    if (!pDstBuffer || !pSrcView)
      return;

    if (auto uav = static_cast<D3D11UnorderedAccessView *>(pSrcView)) {
      if (!uav->hasCounter())
        return;
      if (auto staging_dst = GetStagingResource(pDstBuffer, 0)) {
        SwitchToBlitEncoder(CommandBufferState::ReadbackBlitEncoderActive);
        UseCopyDestination(staging_dst);
        EmitOP([=, dst_ = std::move(staging_dst), counter = uav->counter(),
                uav_buffer = uav->buffer()](ArgumentEncodingContext &enc) {
          auto [dst_buffer, dst_offset] = enc.access(dst_->buffer(), DstAlignedByteOffset, 4, ResourceAccess::Write);
          auto [counter_buffer, counter_offset] = enc.access(counter, uav_buffer);
          auto &cmd = enc.encodeBlitCommand<wmtcmd_blit_copy_from_buffer_to_buffer>();
          cmd.type = WMTBlitCommandCopyFromBufferToBuffer;
          cmd.copy_length = 4;
          cmd.src = counter_buffer->buffer();
          cmd.src_offset = counter_offset;
          cmd.dst = dst_buffer->buffer();
          cmd.dst_offset = DstAlignedByteOffset + dst_offset;
        });
      } else if (auto dst_bind = GetResourceCommon(pDstBuffer)) {
        D3D11_BUFFER_DESC dst_desc;
        pDstBuffer->GetDesc(&dst_desc);
        if ((cmdbuf_state == CommandBufferState::ComputeEncoderActive ||
             cmdbuf_state == CommandBufferState::ComputePipelineReady) &&
            !uav_overlap_active_ &&
            dst_desc.Usage != D3D11_USAGE_IMMUTABLE &&
            (DstAlignedByteOffset & 3u) == 0 &&
            (uint64_t)DstAlignedByteOffset + 4u <= dst_desc.ByteWidth) {
          DirtyComputeBufferBindings(dst_bind->buffer().ptr(), dst_desc.BindFlags);
          DirtyComputeBufferBindings(uav->buffer_, D3D11_BIND_UNORDERED_ACCESS);
          EmitOP([DstAlignedByteOffset, dst = dst_bind->buffer(), counter = uav->counter(),
                  uav_buffer = uav->buffer()](ArgumentEncodingContext &enc) {
            auto [dst_buffer, dst_offset] = enc.access(dst, DstAlignedByteOffset, 4, ResourceAccess::Write);
            auto [counter_buffer, counter_offset] = enc.access(counter, uav_buffer);
            const bool overlap_override = unlikely(enc.intrapassBarrierControl() != 0);
            if (overlap_override)
              enc.emitComputeMemoryBarrier();
            else
              enc.resolveComputePassBarrier();
            enc.emulated_cmd.CopyBufferUint(
                dst_buffer->buffer(), DstAlignedByteOffset + dst_offset,
                counter_buffer->buffer(), counter_offset, 1
            );
            if (overlap_override)
              enc.emitComputeMemoryBarrier();
          });
          InvalidateComputePipeline();
        } else {
          SwitchToBlitEncoder(CommandBufferState::BlitEncoderActive);
          EmitOP([=, dst = dst_bind->buffer(), counter = uav->counter(),
                  uav_buffer = uav->buffer()](ArgumentEncodingContext &enc) {
            auto [dst_buffer, dst_offset] = enc.access(dst, DstAlignedByteOffset, 4, ResourceAccess::Write);
            auto [counter_buffer, counter_offset] = enc.access(counter, uav_buffer);
            auto &cmd = enc.encodeBlitCommand<wmtcmd_blit_copy_from_buffer_to_buffer>();
            cmd.type = WMTBlitCommandCopyFromBufferToBuffer;
            cmd.copy_length = 4;
            cmd.src = counter_buffer->buffer();
            cmd.src_offset = counter_offset;
            cmd.dst = dst_buffer->buffer();
            cmd.dst_offset = DstAlignedByteOffset + dst_offset;
          });
        }
      }
    }
  }

  void
  STDMETHODCALLTYPE
  UpdateSubresource(
      ID3D11Resource *pDstResource, UINT DstSubresource, const D3D11_BOX *pDstBox, const void *pSrcData,
      UINT SrcRowPitch, UINT SrcDepthPitch
  ) override {
    UpdateSubresource1(pDstResource, DstSubresource, pDstBox, pSrcData, SrcRowPitch, SrcDepthPitch, 0);
  }

  void
  STDMETHODCALLTYPE
  UpdateSubresource1(
      ID3D11Resource *pDstResource, UINT DstSubresource, const D3D11_BOX *pDstBox, const void *pSrcData,
      UINT SrcRowPitch, UINT SrcDepthPitch, UINT CopyFlags
  ) override {
    std::lock_guard<mutex_t> lock(mutex);

    if (!pDstResource)
      return;

    if (DstSubresource == 0) {
      auto *res = static_cast<D3D11ResourceCommon *>(pDstResource);
      if (auto *dynamic = res->dynamicBufferPtr()) {
        uint32_t buffer_len = static_cast<uint32_t>(res->buffer()->length());
        uint32_t copy_offset = 0;
        uint32_t copy_len = buffer_len;
        if (pDstBox) {
          if (pDstBox->right <= pDstBox->left)
            return;
          copy_offset = pDstBox->left;
          copy_len = pDstBox->right - copy_offset;
        }
        if ((CopyFlags & D3D11_COPY_DISCARD) || (copy_len == buffer_len && copy_offset == 0)) {
          DirtyDynamicBufferBindings(dynamic->buffer, res->bindFlags());
          auto [allocation, sub] = MapDynamicBufferDiscard(dynamic);
          allocation->updateContents(copy_offset, pSrcData, copy_len, sub);
          return;
        }
        if (CopyFlags & D3D11_COPY_NO_OVERWRITE) {
          auto [allocation, sub] = MapDynamicBufferNoOverwrite(dynamic);
          if (likely(allocation != nullptr))
            allocation->updateContents(copy_offset, pSrcData, copy_len, sub);
          return;
        }
      }
    }

    BlitObject Dst(device, pDstResource);

    if (Dst.Dimension == D3D11_RESOURCE_DIMENSION_BUFFER) {
      D3D11_BUFFER_DESC desc;
      ((ID3D11Buffer *)pDstResource)->GetDesc(&desc);
      uint32_t copy_offset = 0;
      uint32_t copy_len = desc.ByteWidth;
      if (pDstBox) {
        if (pDstBox->right <= pDstBox->left) {
          return;
        }
        copy_offset = pDstBox->left;
        copy_len = pDstBox->right - copy_offset;
      }
      auto *res = static_cast<D3D11ResourceCommon *>(pDstResource);
      if (auto *dynamic = res->dynamicBufferPtr()) {
        uint32_t buffer_len = static_cast<uint32_t>(res->buffer()->length());
        if ((CopyFlags & D3D11_COPY_DISCARD) || (copy_len == buffer_len && copy_offset == 0)) {
          DirtyDynamicBufferBindings(dynamic->buffer, res->bindFlags());
          auto [allocation, sub] = MapDynamicBufferDiscard(dynamic);
          allocation->updateContents(copy_offset, pSrcData, copy_len, sub);
          return;
        }
        if (CopyFlags & D3D11_COPY_NO_OVERWRITE) {
          auto [allocation, sub] = MapDynamicBufferNoOverwrite(dynamic);
          if (likely(allocation != nullptr))
            allocation->updateContents(copy_offset, pSrcData, copy_len, sub);
          return;
        }
      }
      if (auto staging = GetStagingResource(pDstResource, DstSubresource); unlikely(staging)) {
        /* MSDN excludes only IMMUTABLE and DYNAMIC destinations, so a STAGING
         * one is legal; order the write with the rest of the GPU timeline by
         * blitting it into the staging buffer, like a copy into staging */
        auto [upload, upload_offset, mapped] = AllocateStagingBuffer(copy_len, 16);
        if (mapped)
          memcpy(mapped, pSrcData, copy_len);
        else
          upload.updateContents(upload_offset, pSrcData, copy_len);
        SwitchToBlitEncoder(CommandBufferState::UpdateBlitEncoderActive);
        UseCopyDestination(staging);
        EmitOP([upload, upload_offset, dst_ = std::move(staging), copy_offset,
                copy_len](ArgumentEncodingContext &enc) {
          auto [dst, dst_offset] = enc.access(dst_->buffer(), copy_offset, copy_len, ResourceAccess::Write);
          auto &cmd = enc.encodeBlitCommand<wmtcmd_blit_copy_from_buffer_to_buffer>();
          cmd.type = WMTBlitCommandCopyFromBufferToBuffer;
          cmd.copy_length = copy_len;
          cmd.src = upload;
          cmd.src_offset = upload_offset;
          cmd.dst = dst->buffer();
          cmd.dst_offset = copy_offset + dst_offset;
        });
        promote_flush = true;
      } else if (auto bindable = GetResourceCommon(pDstResource)) {
        auto [staging_buffer, offset, mapped] = AllocateStagingBuffer(copy_len, 16);
        if (mapped)
          memcpy(mapped, pSrcData, copy_len);
        else
          staging_buffer.updateContents(offset, pSrcData, copy_len);
        SwitchToBlitEncoder(CommandBufferState::UpdateBlitEncoderActive);
        EmitOP([staging_buffer, offset, dst = bindable->buffer(), copy_offset, copy_len](ArgumentEncodingContext &enc) {
          auto [dst_buffer, dst_offset] = enc.access(dst, copy_offset, copy_len, ResourceAccess::Write);
          auto &cmd = enc.encodeBlitCommand<wmtcmd_blit_copy_from_buffer_to_buffer>();
          cmd.type = WMTBlitCommandCopyFromBufferToBuffer;
          cmd.copy_length = copy_len;
          cmd.src = staging_buffer;
          cmd.src_offset = offset;
          cmd.dst = dst_buffer->buffer();
          cmd.dst_offset = copy_offset + dst_offset;
        });
      } else {
        UNREACHABLE
      }
      return;
    }

    UpdateTexture(TextureUpdateCommand(Dst, DstSubresource, pDstBox), pSrcData, SrcRowPitch, SrcDepthPitch, CopyFlags);
  }

  void
  STDMETHODCALLTYPE
  DiscardResource(ID3D11Resource *pResource) override {
    /*
    All the Discard* API is not implemented and that's probably fine (as it's
    more like a hint of optimization, and Metal manages resources on its own)
    FIXME: for render targets we can use this information: LoadActionDontCare
    FIXME: A Map with D3D11_MAP_WRITE type could become D3D11_MAP_WRITE_DISCARD?
    */
    ERR_ONCE("Not implemented");
  }

  void
  STDMETHODCALLTYPE
  DiscardView(ID3D11View *pResourceView) override {
    DiscardView1(pResourceView, 0, 0);
  }

  void
  STDMETHODCALLTYPE
  DiscardView1(ID3D11View *pResourceView, const D3D11_RECT *pRects, UINT NumRects) override {
    ERR_ONCE("Not implemented");
  }
#pragma endregion

#pragma region DrawCall

  WMTPrimitiveType
  EffectiveOrdinaryDrawPrimitive(WMTPrimitiveType Primitive) {
    if (auto *so_layout = state_.ShaderStages[PipelineStage::Geometry].SOLayout) {
      bool ds_enabled =
          (state_.OutputMerger.DepthStencilState ? state_.OutputMerger.DepthStencilState : default_depth_stencil_state)
              ->IsEnabled();
      bool rast_enabled = (GetManagedShader<PipelineStage::Pixel>() || ds_enabled) &&
                          (so_layout->RasterizedStream() != D3D11_SO_NO_RASTERIZED_STREAM);
      if (!rast_enabled)
        return WMTPrimitiveTypePoint;
    }
    return Primitive;
  }

  void
  STDMETHODCALLTYPE
  Draw(UINT VertexCount, UINT StartVertexLocation) override {
    if (unlikely(!VertexCount))
      return;
    std::lock_guard<mutex_t> lock(mutex);

    WMTPrimitiveType Primitive;
    uint32_t ControlPointCount;
    if(!to_metal_primitive_type(state_.InputAssembler.Topology, Primitive, ControlPointCount))
      return;
    DrawCallStatus status = PreDraw<false>();
    if (status == DrawCallStatus::Invalid)
      return;
    if (status == DrawCallStatus::Geometry) {
      return GeometryDraw(VertexCount, 1, StartVertexLocation, 0);
    }
    if (status == DrawCallStatus::Tessellation) {
      return TessellationDraw(ControlPointCount, VertexCount, 1, StartVertexLocation, 0);
    }
    WMTPrimitiveType DrawPrim = EffectiveOrdinaryDrawPrimitive(Primitive);
    EmitOP([DrawPrim, StartVertexLocation, VertexCount](ArgumentEncodingContext& enc) {
      enc.bumpVisibilityResultOffset();
      enc.resolveRenderPassBarrier();
      auto &cmd = enc.encodeRenderCommand<wmtcmd_render_draw>();
      cmd.type = WMTRenderCommandDraw;
      cmd.primitive_type = DrawPrim;
      cmd.vertex_start = StartVertexLocation;
      cmd.vertex_count = VertexCount;
      cmd.base_instance = 0;
      cmd.instance_count = 1;
    });
  }

  void
  STDMETHODCALLTYPE
  DrawIndexed(UINT IndexCount, UINT StartIndexLocation, INT BaseVertexLocation) override {
    if (unlikely(!IndexCount))
      return;
    std::lock_guard<mutex_t> lock(mutex);

    WMTPrimitiveType Primitive;
    uint32_t ControlPointCount;
    if(!to_metal_primitive_type(state_.InputAssembler.Topology, Primitive, ControlPointCount))
      return;
    DrawCallStatus status = PreDraw<true>();
    if (status == DrawCallStatus::Invalid)
      return;
    if (status == DrawCallStatus::Geometry) {
      return GeometryDrawIndexed(IndexCount, StartIndexLocation, BaseVertexLocation, 1, 0);
    }
    if (status == DrawCallStatus::Tessellation) {
      return TessellationDrawIndexed(ControlPointCount, IndexCount, StartIndexLocation, BaseVertexLocation, 1, 0);
    };
    if (unlikely(state_.ShaderStages[PipelineStage::Geometry].SOLayout != nullptr)) {
      WMTPrimitiveType DrawPrim = EffectiveOrdinaryDrawPrimitive(Primitive);
      auto IndexBufferOffset = state_.InputAssembler.IndexBufferOffset;
      auto draw_arguments_offset = PreAllocateArgumentBuffer(sizeof(DXMT_DRAW_INDEXED_ARGUMENTS), 32);
      EmitOP([DrawPrim, IndexBufferOffset, IndexCount, StartIndexLocation, BaseVertexLocation,
              draw_arguments_offset](ArgumentEncodingContext &enc) {
        DXMT_DRAW_INDEXED_ARGUMENTS *draw_argument =
            enc.getMappedArgumentBuffer<DXMT_DRAW_INDEXED_ARGUMENTS>(draw_arguments_offset);
        draw_argument->IndexCount = IndexCount;
        draw_argument->InstanceCount = 1;
        draw_argument->StartIndex = StartIndexLocation;
        draw_argument->BaseVertex = BaseVertexLocation;
        draw_argument->StartInstance = 0;

        enc.bumpVisibilityResultOffset();
        auto [index_buffer, index_sub_offset] = enc.currentIndexBuffer();
        enc.resolveRenderPassBarrier();
        enc.currentRenderEncoder()->use_emulated_so = 1;
        auto &ib_cmd = enc.encodeRenderCommand<wmtcmd_render_setbuffer>();
        ib_cmd.type = WMTRenderCommandSetVertexBuffer;
        ib_cmd.buffer = index_buffer;
        ib_cmd.offset = IndexBufferOffset + index_sub_offset;
        ib_cmd.index = SM50_BINDING_INDEX_INDEX_BUFFER;
        auto &da_cmd = enc.encodeRenderCommand<wmtcmd_render_setbufferoffset>();
        da_cmd.type = WMTRenderCommandSetVertexBufferOffset;
        da_cmd.offset = enc.getFinalArgumentBufferOffset(draw_arguments_offset);
        da_cmd.index = SM50_BINDING_INDEX_DRAW_ARGUMENTS;
        auto &cmd = enc.encodeRenderCommand<wmtcmd_render_draw>();
        cmd.type = WMTRenderCommandDraw;
        cmd.primitive_type = DrawPrim;
        cmd.vertex_start = 0;
        cmd.vertex_count = IndexCount;
        cmd.base_instance = 0;
        cmd.instance_count = 1;
      });
      return;
    }
    auto IndexType =
        state_.InputAssembler.IndexBufferFormat == DXGI_FORMAT_R32_UINT ? WMTIndexTypeUInt32 : WMTIndexTypeUInt16;
    auto IndexBufferOffset =
        state_.InputAssembler.IndexBufferOffset +
        StartIndexLocation * (state_.InputAssembler.IndexBufferFormat == DXGI_FORMAT_R32_UINT ? 4 : 2);
    EmitOP([IndexType, IndexBufferOffset, Primitive, IndexCount, BaseVertexLocation](ArgumentEncodingContext &enc) {
      enc.bumpVisibilityResultOffset();
      auto [index_buffer, index_sub_offset] = enc.currentIndexBuffer();
      enc.resolveRenderPassBarrier();
      auto &cmd = enc.encodeRenderCommand<wmtcmd_render_draw_indexed>();
      cmd.type = WMTRenderCommandDrawIndexed;
      cmd.primitive_type = Primitive;
      cmd.index_count = IndexCount;
      cmd.index_type = IndexType;
      cmd.index_buffer = index_buffer;
      cmd.index_buffer_offset = IndexBufferOffset + index_sub_offset;
      cmd.base_vertex = BaseVertexLocation;
      cmd.base_instance = 0;
      cmd.instance_count = 1;
    });
  }

  void
  STDMETHODCALLTYPE
  DrawInstanced(UINT VertexCountPerInstance, UINT InstanceCount, UINT StartVertexLocation, UINT StartInstanceLocation)
      override {
    if (unlikely(!VertexCountPerInstance || !InstanceCount))
      return;
    std::lock_guard<mutex_t> lock(mutex);

    WMTPrimitiveType Primitive;
    uint32_t ControlPointCount;
    if (!to_metal_primitive_type(state_.InputAssembler.Topology, Primitive, ControlPointCount))
      return;
    DrawCallStatus status = PreDraw<false>();
    if (status == DrawCallStatus::Invalid)
      return;
    if (status == DrawCallStatus::Geometry) {
      return GeometryDraw(VertexCountPerInstance, InstanceCount, StartVertexLocation, StartInstanceLocation);
    }
    if (status == DrawCallStatus::Tessellation) {
      return TessellationDraw(
          ControlPointCount, VertexCountPerInstance, InstanceCount, StartVertexLocation, StartInstanceLocation
      );
    }
    WMTPrimitiveType DrawPrim = EffectiveOrdinaryDrawPrimitive(Primitive);
    EmitOP([DrawPrim, StartVertexLocation, VertexCountPerInstance, InstanceCount,
          StartInstanceLocation](ArgumentEncodingContext &enc) {
      enc.bumpVisibilityResultOffset();
      enc.resolveRenderPassBarrier();
      auto &cmd = enc.encodeRenderCommand<wmtcmd_render_draw>();
      cmd.type = WMTRenderCommandDraw;
      cmd.primitive_type = DrawPrim;
      cmd.vertex_start = StartVertexLocation;
      cmd.vertex_count = VertexCountPerInstance;
      cmd.instance_count = InstanceCount;
      cmd.base_instance = StartInstanceLocation;
    });
  }

  void
  STDMETHODCALLTYPE
  DrawIndexedInstanced(
      UINT IndexCountPerInstance, UINT InstanceCount, UINT StartIndexLocation, INT BaseVertexLocation,
      UINT StartInstanceLocation
  ) override {
    if (unlikely(!IndexCountPerInstance || !InstanceCount))
      return;
    std::lock_guard<mutex_t> lock(mutex);

    WMTPrimitiveType Primitive;
    uint32_t ControlPointCount;
    if(!to_metal_primitive_type(state_.InputAssembler.Topology, Primitive, ControlPointCount))
      return;
    DrawCallStatus status = PreDraw<true>();
    if (status == DrawCallStatus::Invalid)
      return;
    if (status == DrawCallStatus::Geometry) {
      return GeometryDrawIndexed(
          IndexCountPerInstance, StartIndexLocation, BaseVertexLocation, InstanceCount, StartInstanceLocation
      );
    }
    if (status == DrawCallStatus::Tessellation) {
      return TessellationDrawIndexed(
          ControlPointCount, IndexCountPerInstance, StartIndexLocation, BaseVertexLocation, InstanceCount,
          StartInstanceLocation
      );
    }
    if (unlikely(state_.ShaderStages[PipelineStage::Geometry].SOLayout != nullptr)) {
      WMTPrimitiveType DrawPrim = EffectiveOrdinaryDrawPrimitive(Primitive);
      auto IndexBufferOffset = state_.InputAssembler.IndexBufferOffset;
      auto draw_arguments_offset = PreAllocateArgumentBuffer(sizeof(DXMT_DRAW_INDEXED_ARGUMENTS), 32);
      EmitOP([DrawPrim, IndexBufferOffset, IndexCountPerInstance, InstanceCount, StartIndexLocation,
              BaseVertexLocation, StartInstanceLocation, draw_arguments_offset](ArgumentEncodingContext &enc) {
        DXMT_DRAW_INDEXED_ARGUMENTS *draw_argument =
            enc.getMappedArgumentBuffer<DXMT_DRAW_INDEXED_ARGUMENTS>(draw_arguments_offset);
        draw_argument->IndexCount = IndexCountPerInstance;
        draw_argument->InstanceCount = InstanceCount;
        draw_argument->StartIndex = StartIndexLocation;
        draw_argument->BaseVertex = BaseVertexLocation;
        draw_argument->StartInstance = StartInstanceLocation;

        enc.bumpVisibilityResultOffset();
        auto [index_buffer, index_sub_offset] = enc.currentIndexBuffer();
        enc.resolveRenderPassBarrier();
        enc.currentRenderEncoder()->use_emulated_so = 1;
        auto &ib_cmd = enc.encodeRenderCommand<wmtcmd_render_setbuffer>();
        ib_cmd.type = WMTRenderCommandSetVertexBuffer;
        ib_cmd.buffer = index_buffer;
        ib_cmd.offset = IndexBufferOffset + index_sub_offset;
        ib_cmd.index = SM50_BINDING_INDEX_INDEX_BUFFER;
        auto &da_cmd = enc.encodeRenderCommand<wmtcmd_render_setbufferoffset>();
        da_cmd.type = WMTRenderCommandSetVertexBufferOffset;
        da_cmd.offset = enc.getFinalArgumentBufferOffset(draw_arguments_offset);
        da_cmd.index = SM50_BINDING_INDEX_DRAW_ARGUMENTS;
        auto &cmd = enc.encodeRenderCommand<wmtcmd_render_draw>();
        cmd.type = WMTRenderCommandDraw;
        cmd.primitive_type = DrawPrim;
        cmd.vertex_start = 0;
        cmd.vertex_count = IndexCountPerInstance;
        cmd.base_instance = StartInstanceLocation;
        cmd.instance_count = InstanceCount;
      });
      return;
    }
    auto IndexType =
        state_.InputAssembler.IndexBufferFormat == DXGI_FORMAT_R32_UINT ? WMTIndexTypeUInt32 : WMTIndexTypeUInt16;
    auto IndexBufferOffset =
        state_.InputAssembler.IndexBufferOffset +
        StartIndexLocation * (state_.InputAssembler.IndexBufferFormat == DXGI_FORMAT_R32_UINT ? 4 : 2);
    EmitOP([IndexType, IndexBufferOffset, Primitive, InstanceCount, BaseVertexLocation, StartInstanceLocation,
          IndexCountPerInstance](ArgumentEncodingContext &enc) {
      enc.bumpVisibilityResultOffset();
      auto [index_buffer, index_sub_offset] = enc.currentIndexBuffer();
      enc.resolveRenderPassBarrier();
      auto &cmd = enc.encodeRenderCommand<wmtcmd_render_draw_indexed>();
      cmd.type = WMTRenderCommandDrawIndexed;
      cmd.primitive_type = Primitive;
      cmd.index_count = IndexCountPerInstance;
      cmd.index_type = IndexType;
      cmd.index_buffer = index_buffer;
      cmd.index_buffer_offset = IndexBufferOffset + index_sub_offset;
      cmd.base_vertex = BaseVertexLocation;
      cmd.base_instance = StartInstanceLocation;
      cmd.instance_count = InstanceCount;
    });
  }

  void
  TessellationDraw(
      UINT NumControlPoint, UINT VertexCountPerInstance, UINT InstanceCount, UINT StartVertexLocation,
      UINT StartInstanceLocation
  ) {
    auto draw_arguments_offset = PreAllocateArgumentBuffer(sizeof(DXMT_DRAW_ARGUMENTS), 32);
    auto max_object_threadgroups = max_object_threadgroups_;
    EmitOP([=](ArgumentEncodingContext &enc) {
      DXMT_DRAW_ARGUMENTS *draw_argument = enc.getMappedArgumentBuffer<DXMT_DRAW_ARGUMENTS>(draw_arguments_offset);
      draw_argument->StartVertex = StartVertexLocation;
      draw_argument->VertexCount = VertexCountPerInstance;
      draw_argument->InstanceCount = InstanceCount;
      draw_argument->StartInstance = StartInstanceLocation;

      auto PatchCountPerInstance = VertexCountPerInstance / NumControlPoint;
      if (PatchCountPerInstance == 0 || InstanceCount == 0)
        return;
      auto ThreadsPerPatch = enc.tess_threads_per_patch & 0xFFFFu;
      auto PatchPerGroup = (enc.tess_threads_per_patch >> 16) ? (enc.tess_threads_per_patch >> 16) : (32u / ThreadsPerPatch);
      auto PatchPerObjectInstance = (PatchCountPerInstance - 1) / PatchPerGroup + 1;

      if (PatchPerObjectInstance * InstanceCount > max_object_threadgroups) {
        WARN(
            "Omitted mesh draw (TS) because of too many object threadgroups (", PatchPerObjectInstance, "x",
            InstanceCount, ")"
        );
        return;
      }

      enc.bumpVisibilityResultOffset();
      enc.resolveRenderPassBarrier();
      auto &cmd = enc.encodeRenderCommand<wmtcmd_render_dxmt_tessellation_mesh_draw>();
      cmd.type = WMTRenderCommandDXMTTessellationMeshDraw;
      cmd.draw_arguments_offset = enc.getFinalArgumentBufferOffset(draw_arguments_offset);
      cmd.instance_count = InstanceCount;
      cmd.threads_per_patch = ThreadsPerPatch;
      cmd.patch_per_group = PatchPerGroup;
      cmd.patch_per_mesh_instance = PatchPerObjectInstance;
      cmd.mesh_tg_size = enc.tess_mesh_tg_size;
    });
  }

  void
  TessellationDrawIndexed(
      UINT NumControlPoint, UINT IndexCountPerInstance, UINT StartIndexLocation, INT BaseVertexLocation,
      UINT InstanceCount, UINT BaseInstance
  ) {
    auto IndexBufferOffset = state_.InputAssembler.IndexBufferOffset;
    auto draw_arguments_offset = PreAllocateArgumentBuffer(sizeof(DXMT_DRAW_INDEXED_ARGUMENTS), 32);
    auto max_object_threadgroups = max_object_threadgroups_;
    EmitOP([=](ArgumentEncodingContext &enc) {
      DXMT_DRAW_INDEXED_ARGUMENTS *draw_argument = enc.getMappedArgumentBuffer<DXMT_DRAW_INDEXED_ARGUMENTS>(draw_arguments_offset);
      draw_argument->BaseVertex = BaseVertexLocation;
      draw_argument->IndexCount = IndexCountPerInstance;
      draw_argument->StartIndex = StartIndexLocation;
      draw_argument->InstanceCount = InstanceCount;
      draw_argument->StartInstance = BaseInstance;

      auto PatchCountPerInstance = IndexCountPerInstance / NumControlPoint;
      if (PatchCountPerInstance == 0 || InstanceCount == 0)
        return;
      auto ThreadsPerPatch = enc.tess_threads_per_patch & 0xFFFFu;
      auto PatchPerGroup = (enc.tess_threads_per_patch >> 16) ? (enc.tess_threads_per_patch >> 16) : (32u / ThreadsPerPatch);
      auto PatchPerObjectInstance = (PatchCountPerInstance - 1) / PatchPerGroup + 1;

      if (PatchPerObjectInstance * InstanceCount > max_object_threadgroups) {
        WARN(
            "Omitted mesh draw (TS) because of too many object threadgroups (", PatchPerObjectInstance, "x",
            InstanceCount, ")"
        );
        return;
      }

      auto [index_buffer, index_sub_offset] = enc.currentIndexBuffer();
      enc.bumpVisibilityResultOffset();
      enc.resolveRenderPassBarrier();
      auto &cmd = enc.encodeRenderCommand<wmtcmd_render_dxmt_tessellation_mesh_draw_indexed>();
      cmd.type = WMTRenderCommandDXMTTessellationMeshDrawIndexed;
      cmd.draw_arguments_offset = enc.getFinalArgumentBufferOffset(draw_arguments_offset);
      cmd.instance_count = InstanceCount;
      cmd.threads_per_patch = ThreadsPerPatch;
      cmd.patch_per_group = PatchPerGroup;
      cmd.patch_per_mesh_instance = PatchPerObjectInstance;
      cmd.mesh_tg_size = enc.tess_mesh_tg_size;
      cmd.index_buffer = index_buffer;
      cmd.index_buffer_offset = IndexBufferOffset + index_sub_offset;
    });
  }

  std::pair<uint32_t, uint32_t>
  GetCurrentGSVertexCount(D3D11_PRIMITIVE_TOPOLOGY topo) {
    auto VS = GetManagedShader<PipelineStage::Vertex>();
    auto GS = GetManagedShader<PipelineStage::Geometry>();
    if (!VS || !GS)
      return get_gs_vertex_count(topo);
    const auto &gs_refl = GS->reflection().GeometryShader;
    auto cfg = SM50ComputeGSWarpConfig(
        gs_refl.Primitive, is_strip_topology(topo), VS->reflection().NumOutputElement,
        gs_refl.MaxVertexOutput, gs_refl.MaxPrimitiveOutput,
        gs_refl.VertexOutputBytes, gs_refl.PrimitiveOutputBytes,
        gs_refl.InstanceCount, false, gs_max_object_threads_
    );
    if (cfg.vertex_per_warp == 0 || cfg.vertex_increment == 0)
      return get_gs_vertex_count(topo);
    return {cfg.vertex_per_warp, cfg.vertex_increment};
  }

  void
  GeometryDraw(
      UINT VertexCountPerInstance, UINT InstanceCount, UINT StartVertexLocation,
      UINT StartInstanceLocation
  ) {
    auto draw_arguments_offset = PreAllocateArgumentBuffer(sizeof(DXMT_DRAW_ARGUMENTS), 32);
    auto max_object_threadgroups = max_object_threadgroups_;
    auto [vertex_per_warp, vertex_increment_per_wrap] = GetCurrentGSVertexCount(state_.InputAssembler.Topology);
    EmitOP([=](ArgumentEncodingContext &enc) {
      DXMT_DRAW_ARGUMENTS *draw_argument = enc.getMappedArgumentBuffer<DXMT_DRAW_ARGUMENTS>(draw_arguments_offset);
      draw_argument->StartVertex = StartVertexLocation;
      draw_argument->VertexCount = VertexCountPerInstance;
      draw_argument->InstanceCount = InstanceCount;
      draw_argument->StartInstance = StartInstanceLocation;

      auto warp_count = (VertexCountPerInstance - 1) / vertex_increment_per_wrap + 1;

      if (warp_count * InstanceCount > max_object_threadgroups) {
        WARN("Omitted mesh draw (GS) because of too many object threadgroups(", warp_count, "x", InstanceCount, ")");
        return;
      }

      enc.bumpVisibilityResultOffset();
      enc.resolveRenderPassBarrier();
      auto &cmd = enc.encodeRenderCommand<wmtcmd_render_dxmt_geometry_draw>();
      cmd.type = WMTRenderCommandDXMTGeometryDraw;
      cmd.draw_arguments_offset = enc.getFinalArgumentBufferOffset(draw_arguments_offset);
      cmd.instance_count = InstanceCount;
      cmd.warp_count = warp_count;
      cmd.vertex_per_warp = vertex_per_warp;
      cmd.mesh_tg_size = enc.gs_mesh_tg_size;
    });
  }

  void
  GeometryDrawIndexed(
      UINT IndexCountPerInstance, UINT StartIndexLocation, INT BaseVertexLocation,
      UINT InstanceCount, UINT BaseInstance
  ) {
    auto IndexBufferOffset = state_.InputAssembler.IndexBufferOffset;
    auto draw_arguments_offset = PreAllocateArgumentBuffer(sizeof(DXMT_DRAW_INDEXED_ARGUMENTS), 32);
    auto max_object_threadgroups = max_object_threadgroups_;
    auto [vertex_per_warp, vertex_increment_per_wrap] = GetCurrentGSVertexCount(state_.InputAssembler.Topology);
    EmitOP([=](ArgumentEncodingContext &enc) {
      DXMT_DRAW_INDEXED_ARGUMENTS *draw_argument = enc.getMappedArgumentBuffer<DXMT_DRAW_INDEXED_ARGUMENTS>(draw_arguments_offset);
      draw_argument->BaseVertex = BaseVertexLocation;
      draw_argument->IndexCount = IndexCountPerInstance;
      draw_argument->StartIndex = StartIndexLocation;
      draw_argument->InstanceCount = InstanceCount;
      draw_argument->StartInstance = BaseInstance;

      auto [index_buffer, index_sub_offset] = enc.currentIndexBuffer();
      auto warp_count = (IndexCountPerInstance - 1) / vertex_increment_per_wrap + 1;

      if (warp_count * InstanceCount > max_object_threadgroups) {
        WARN("Omitted mesh draw (GS) because of too many object threadgroups(", warp_count, "x", InstanceCount, ")");
        return;
      }

      enc.bumpVisibilityResultOffset();
      enc.resolveRenderPassBarrier();
      auto &cmd = enc.encodeRenderCommand<wmtcmd_render_dxmt_geometry_draw_indexed>();
      cmd.type = WMTRenderCommandDXMTGeometryDrawIndexed;
      cmd.draw_arguments_offset = enc.getFinalArgumentBufferOffset(draw_arguments_offset);
      cmd.instance_count = InstanceCount;
      cmd.warp_count = warp_count;
      cmd.vertex_per_warp = vertex_per_warp;
      cmd.mesh_tg_size = enc.gs_mesh_tg_size;
      cmd.index_buffer = index_buffer;
      cmd.index_buffer_offset = IndexBufferOffset + index_sub_offset;
    });
  }

  void
  STDMETHODCALLTYPE
  DrawIndexedInstancedIndirect(ID3D11Buffer *pBufferForArgs, UINT AlignedByteOffsetForArgs) override {
    std::lock_guard<mutex_t> lock(mutex);

    WMTPrimitiveType Primitive;
    uint32_t ControlPointCount;
    if(!to_metal_primitive_type(state_.InputAssembler.Topology, Primitive, ControlPointCount))
      return;
    DrawCallStatus status = PreDraw<true>();
    if (status == DrawCallStatus::Invalid)
      return;
    if (status == DrawCallStatus::Geometry) {
      return GeometryDrawIndexedIndirect(pBufferForArgs, AlignedByteOffsetForArgs);
    }
    if (status == DrawCallStatus::Tessellation) {
      return TessellationDrawIndexedIndirect(ControlPointCount ,pBufferForArgs, AlignedByteOffsetForArgs);
    }
    auto IndexType =
        state_.InputAssembler.IndexBufferFormat == DXGI_FORMAT_R32_UINT ? WMTIndexTypeUInt32 : WMTIndexTypeUInt16;
    auto IndexBufferOffset = state_.InputAssembler.IndexBufferOffset;
    WMTPrimitiveType DrawPrim = EffectiveOrdinaryDrawPrimitive(Primitive);
    if (auto bindable = GetResourceCommon(pBufferForArgs)) {
      EmitOP([IndexType, IndexBufferOffset, DrawPrim, ArgBuffer = bindable->buffer(),
              AlignedByteOffsetForArgs](ArgumentEncodingContext &enc) {
        auto [buffer, buffer_offset] = enc.access<PipelineStage::Vertex>(
            ArgBuffer, AlignedByteOffsetForArgs, sizeof(DXMT_DRAW_INDEXED_ARGUMENTS), ResourceAccess::Read
        );
        enc.bumpVisibilityResultOffset();
        auto [index_buffer, index_sub_offset] = enc.currentIndexBuffer();
        enc.resolveRenderPassBarrier();
        auto &cmd = enc.encodeRenderCommand<wmtcmd_render_draw_indexed_indirect>();
        cmd.type = WMTRenderCommandDrawIndexedIndirect;
        cmd.primitive_type = DrawPrim;
        cmd.index_type = IndexType;
        cmd.indirect_args_buffer = buffer->buffer();
        cmd.indirect_args_offset = AlignedByteOffsetForArgs + buffer_offset;
        cmd.index_buffer = index_buffer;
        cmd.index_buffer_offset = IndexBufferOffset + index_sub_offset;
      });
    }
  }

  void
  STDMETHODCALLTYPE
  DrawInstancedIndirect(ID3D11Buffer *pBufferForArgs, UINT AlignedByteOffsetForArgs) override {
    std::lock_guard<mutex_t> lock(mutex);

    WMTPrimitiveType Primitive;
    uint32_t ControlPointCount;
    if(!to_metal_primitive_type(state_.InputAssembler.Topology, Primitive, ControlPointCount))
      return;
    DrawCallStatus status = PreDraw<false>();
    if (status == DrawCallStatus::Invalid)
      return;
    if (status == DrawCallStatus::Geometry) {
      return GeometryDrawIndirect(pBufferForArgs, AlignedByteOffsetForArgs);
    }
    if (status == DrawCallStatus::Tessellation) {
      return TessellationDrawIndirect(ControlPointCount, pBufferForArgs, AlignedByteOffsetForArgs);
    }
    WMTPrimitiveType DrawPrim = EffectiveOrdinaryDrawPrimitive(Primitive);
    if (auto bindable = GetResourceCommon(pBufferForArgs)) {
      EmitOP([DrawPrim, ArgBuffer = bindable->buffer(), AlignedByteOffsetForArgs](ArgumentEncodingContext &enc) {
        auto [buffer, buffer_offset] = enc.access<PipelineStage::Vertex>(
            ArgBuffer, AlignedByteOffsetForArgs, sizeof(DXMT_DRAW_ARGUMENTS), ResourceAccess::Read
        );
        enc.bumpVisibilityResultOffset();
        enc.resolveRenderPassBarrier();
        auto &cmd = enc.encodeRenderCommand<wmtcmd_render_draw_indirect>();
        cmd.type = WMTRenderCommandDrawIndirect;
        cmd.primitive_type = DrawPrim;
        cmd.indirect_args_buffer = buffer->buffer();
        cmd.indirect_args_offset = AlignedByteOffsetForArgs + buffer_offset;
      });
    }
  }

  void
  GeometryDrawIndirect(
    ID3D11Buffer *pBufferForArgs, UINT AlignedByteOffsetForArgs
  ) {
    auto max_object_threadgroups = max_object_threadgroups_;
    auto [vertex_per_warp, vertex_increment_per_wrap] = GetCurrentGSVertexCount(state_.InputAssembler.Topology);
    if (auto bindable = GetResourceCommon(pBufferForArgs)) {
      EmitOP([=, ArgBuffer = bindable->buffer()](ArgumentEncodingContext &enc) {
        auto [buffer, buffer_offset] = enc.access<PipelineStage::Vertex>(
            ArgBuffer, AlignedByteOffsetForArgs, sizeof(DXMT_DRAW_ARGUMENTS), ResourceAccess::Read
        );
        auto dispatch_arg = enc.allocateTempBuffer1(sizeof(DXMT_DISPATCH_ARGUMENTS), 4);
  
        enc.bumpVisibilityResultOffset();
        enc.encodeGSDispatchArgumentsMarshal(
          buffer->buffer(), buffer->gpuAddress() + buffer_offset, AlignedByteOffsetForArgs, vertex_increment_per_wrap,
          dispatch_arg.gpu_buffer, dispatch_arg.gpu_address, dispatch_arg.offset, max_object_threadgroups
        );
        enc.resolveRenderPassBarrier();
        auto &cmd = enc.encodeRenderCommand<wmtcmd_render_dxmt_geometry_draw_indirect>();
        cmd.type = WMTRenderCommandDXMTGeometryDrawIndirect;
        cmd.dispatch_args_buffer = dispatch_arg.gpu_buffer;
        cmd.dispatch_args_offset = dispatch_arg.offset;
        cmd.vertex_per_warp = vertex_per_warp;
        cmd.mesh_tg_size = enc.gs_mesh_tg_size;
        cmd.indirect_args_buffer = buffer->buffer();
        cmd.indirect_args_offset = buffer_offset + AlignedByteOffsetForArgs;
        cmd.imm_draw_arguments = enc.getFinalArgumentBuffer();
      });
    }
  }

  void
  GeometryDrawIndexedIndirect(
    ID3D11Buffer *pBufferForArgs, UINT AlignedByteOffsetForArgs
  ) {
    auto IndexBufferOffset = state_.InputAssembler.IndexBufferOffset;
    auto max_object_threadgroups = max_object_threadgroups_;
    auto [vertex_per_warp, vertex_increment_per_wrap] = GetCurrentGSVertexCount(state_.InputAssembler.Topology);

    if (auto bindable = GetResourceCommon(pBufferForArgs)) {
      EmitOP([=, ArgBuffer = bindable->buffer()](ArgumentEncodingContext &enc) {
        auto [buffer, buffer_offset] = enc.access<PipelineStage::Vertex>(
            ArgBuffer, AlignedByteOffsetForArgs, sizeof(DXMT_DRAW_INDEXED_ARGUMENTS), ResourceAccess::Read
        );
        auto dispatch_arg = enc.allocateTempBuffer1(sizeof(DXMT_DISPATCH_ARGUMENTS), 4);

        auto [index_buffer, index_sub_offset] = enc.currentIndexBuffer();
  
        enc.bumpVisibilityResultOffset();
        enc.encodeGSDispatchArgumentsMarshal(
          buffer->buffer(), buffer->gpuAddress() + buffer_offset, AlignedByteOffsetForArgs, vertex_increment_per_wrap,
          dispatch_arg.gpu_buffer, dispatch_arg.gpu_address, dispatch_arg.offset, max_object_threadgroups
        );
        enc.resolveRenderPassBarrier();
        auto &cmd = enc.encodeRenderCommand<wmtcmd_render_dxmt_geometry_draw_indexed_indirect>();
        cmd.type = WMTRenderCommandDXMTGeometryDrawIndexedIndirect;
        cmd.dispatch_args_buffer = dispatch_arg.gpu_buffer;
        cmd.dispatch_args_offset = dispatch_arg.offset;
        cmd.vertex_per_warp = vertex_per_warp;
        cmd.mesh_tg_size = enc.gs_mesh_tg_size;
        cmd.indirect_args_buffer = buffer->buffer();
        cmd.indirect_args_offset = AlignedByteOffsetForArgs + buffer_offset;
        cmd.index_buffer = index_buffer;
        cmd.index_buffer_offset = IndexBufferOffset + index_sub_offset;
        cmd.imm_draw_arguments = enc.getFinalArgumentBuffer();
      });
    }
  }

  void
  TessellationDrawIndirect(
    UINT NumControlPoint, ID3D11Buffer *pBufferForArgs, UINT AlignedByteOffsetForArgs
  ) {
    auto max_object_threadgroups = max_object_threadgroups_;
    if (auto bindable = GetResourceCommon(pBufferForArgs)) {
      EmitOP([=, ArgBuffer = bindable->buffer()](ArgumentEncodingContext &enc) {
        auto [buffer, buffer_offset] = enc.access<PipelineStage::Vertex>(
            ArgBuffer, AlignedByteOffsetForArgs, sizeof(DXMT_DRAW_ARGUMENTS), ResourceAccess::Read
        );
        auto dispatch_arg = enc.allocateTempBuffer1(sizeof(DXMT_DISPATCH_ARGUMENTS), 4);

        auto ThreadsPerPatch = enc.tess_threads_per_patch & 0xFFFFu;
        auto PatchPerGroup = (enc.tess_threads_per_patch >> 16) ? (enc.tess_threads_per_patch >> 16) : (32u / ThreadsPerPatch);
  
        enc.bumpVisibilityResultOffset();
        enc.encodeTSDispatchArgumentsMarshal(
            buffer->buffer(), buffer->gpuAddress() + buffer_offset,
            AlignedByteOffsetForArgs, NumControlPoint, PatchPerGroup,
            dispatch_arg.gpu_buffer, dispatch_arg.gpu_address,
            dispatch_arg.offset, max_object_threadgroups);
        enc.resolveRenderPassBarrier();
        auto &cmd = enc.encodeRenderCommand<wmtcmd_render_dxmt_tessellation_mesh_draw_indirect>();
        cmd.type = WMTRenderCommandDXMTTessellationMeshDrawIndirect;
        cmd.dispatch_args_buffer = dispatch_arg.gpu_buffer;
        cmd.dispatch_args_offset = dispatch_arg.offset;
        cmd.patch_per_group = PatchPerGroup;
        cmd.threads_per_patch = ThreadsPerPatch;
        cmd.mesh_tg_size = enc.tess_mesh_tg_size;
        cmd.indirect_args_buffer = buffer->buffer();
        cmd.indirect_args_offset = buffer_offset + AlignedByteOffsetForArgs;
        cmd.imm_draw_arguments = enc.getFinalArgumentBuffer();
      });
    }
  }

  void
  TessellationDrawIndexedIndirect(
    UINT NumControlPoint, ID3D11Buffer *pBufferForArgs, UINT AlignedByteOffsetForArgs
  ) {
    auto IndexBufferOffset = state_.InputAssembler.IndexBufferOffset;
    auto max_object_threadgroups = max_object_threadgroups_;

    if (auto bindable = GetResourceCommon(pBufferForArgs)) {
      EmitOP([=, ArgBuffer = bindable->buffer()](ArgumentEncodingContext &enc) {
        auto [buffer, buffer_offset] = enc.access<PipelineStage::Vertex>(
            ArgBuffer, AlignedByteOffsetForArgs, sizeof(DXMT_DRAW_INDEXED_ARGUMENTS), ResourceAccess::Read
        );
        auto dispatch_arg = enc.allocateTempBuffer1(sizeof(DXMT_DISPATCH_ARGUMENTS), 4);

        auto ThreadsPerPatch = enc.tess_threads_per_patch & 0xFFFFu;
        auto PatchPerGroup = (enc.tess_threads_per_patch >> 16) ? (enc.tess_threads_per_patch >> 16) : (32u / ThreadsPerPatch);
        auto [index_buffer, index_sub_offset] = enc.currentIndexBuffer();
  
        enc.bumpVisibilityResultOffset();
        enc.encodeTSDispatchArgumentsMarshal(
            buffer->buffer(), buffer->gpuAddress() + buffer_offset,
            AlignedByteOffsetForArgs, NumControlPoint, PatchPerGroup,
            dispatch_arg.gpu_buffer, dispatch_arg.gpu_address,
            dispatch_arg.offset, max_object_threadgroups);
        enc.resolveRenderPassBarrier();
        auto &cmd = enc.encodeRenderCommand<wmtcmd_render_dxmt_tessellation_mesh_draw_indexed_indirect>();
        cmd.type = WMTRenderCommandDXMTTessellationMeshDrawIndexedIndirect;
        cmd.dispatch_args_buffer = dispatch_arg.gpu_buffer;
        cmd.dispatch_args_offset = dispatch_arg.offset;
        cmd.patch_per_group = PatchPerGroup;
        cmd.threads_per_patch = ThreadsPerPatch;
        cmd.mesh_tg_size = enc.tess_mesh_tg_size;
        cmd.indirect_args_buffer = buffer->buffer();
        cmd.indirect_args_offset = AlignedByteOffsetForArgs + buffer_offset;
        cmd.index_buffer = index_buffer;
        cmd.index_buffer_offset = IndexBufferOffset + index_sub_offset;
        cmd.imm_draw_arguments = enc.getFinalArgumentBuffer();
      });
    }
  }

  void
  STDMETHODCALLTYPE
  DrawAuto() override {
    std::lock_guard<mutex_t> lock(mutex);

    static bool logged = false;
    if (!logged) {
      logged = true;
      WARN("DrawAuto called (unimplemented)");
    }
    EmitST([](ArgumentEncodingContext &enc) { enc.setCompatibilityFlag(FeatureCompatibility::UnsupportedDrawAuto); });
  }

  void
  STDMETHODCALLTYPE
  Dispatch(UINT ThreadGroupCountX, UINT ThreadGroupCountY, UINT ThreadGroupCountZ) override {
    if (unlikely(!ThreadGroupCountX || !ThreadGroupCountY || !ThreadGroupCountZ))
      return;
    std::lock_guard<mutex_t> lock(mutex);

    if (!PreDispatch())
      return;
    EmitOP([ThreadGroupCountX, ThreadGroupCountY, ThreadGroupCountZ](ArgumentEncodingContext &enc) {
      enc.resolveComputePassBarrier();
      auto &cmd = enc.encodeComputeCommand<wmtcmd_compute_dispatch>();
      cmd.type = WMTComputeCommandDispatch;
      cmd.size = {ThreadGroupCountX, ThreadGroupCountY, ThreadGroupCountZ};
    });
  }

  void
  STDMETHODCALLTYPE
  DispatchIndirect(ID3D11Buffer *pBufferForArgs, UINT AlignedByteOffsetForArgs) override {
    std::lock_guard<mutex_t> lock(mutex);

    if (!PreDispatch())
      return;
    if (auto bindable = GetResourceCommon(pBufferForArgs)) {
      EmitOP([AlignedByteOffsetForArgs, ArgBuffer = bindable->buffer()](ArgumentEncodingContext &enc) {
        auto [buffer, buffer_offset] = enc.access(ArgBuffer, AlignedByteOffsetForArgs, 12, ResourceAccess::Read);
        enc.resolveComputePassBarrier();
        auto &cmd = enc.encodeComputeCommand<wmtcmd_compute_dispatch_indirect>();
        cmd.type = WMTComputeCommandDispatchIndirect;
        cmd.indirect_args_buffer = buffer->buffer();;
        cmd.indirect_args_offset = AlignedByteOffsetForArgs + buffer_offset;
      });
    }
  }
#pragma endregion

#pragma region State API

  void
  STDMETHODCALLTYPE
  GetPredication(ID3D11Predicate **ppPredicate, BOOL *pPredicateValue) override {
    std::lock_guard<mutex_t> lock(mutex);


    if (ppPredicate) {
      *ppPredicate = state_.predicate.ref();
    }
    if (pPredicateValue) {
      *pPredicateValue = state_.predicate_value;
    }

  }

  void
  STDMETHODCALLTYPE
  SetPredication(ID3D11Predicate *pPredicate, BOOL PredicateValue) override {
    std::lock_guard<mutex_t> lock(mutex);


    state_.predicate = pPredicate;
    state_.predicate_value = PredicateValue;

    if (pPredicate)
      EmitST([](ArgumentEncodingContext &enc) { enc.setCompatibilityFlag(FeatureCompatibility::UnsupportedPredication); });
  }

  //-----------------------------------------------------------------------------
  // State Machine
  //-----------------------------------------------------------------------------

  void
  STDMETHODCALLTYPE
  ClearState() override {
    std::lock_guard<mutex_t> lock(mutex);

    ResetEncodingContextState();
    ResetD3D11ContextState();
  }

#pragma region InputAssembler

  void
  STDMETHODCALLTYPE
  IASetInputLayout(ID3D11InputLayout *pInputLayout) override {
    std::lock_guard<mutex_t> lock(mutex);

    auto *expected = static_cast<IMTLD3D11InputLayout *>(pInputLayout);
    if (state_.InputAssembler.InputLayout.ptr() == expected)
      return;
    uint32_t old_mask = state_.InputAssembler.CachedInputSlotMask;
    ManagedInputLayout managed = expected ? expected->GetManagedInputLayout() : nullptr;
    uint32_t new_mask = managed ? managed->input_slot_mask() : 0u;
    state_.InputAssembler.InputLayout = expected;
    state_.InputAssembler.CachedManagedIL = managed;
    state_.InputAssembler.CachedInputSlotMask = new_mask;
    if (old_mask != new_mask)
      state_.InputAssembler.VertexBuffers.set_dirty();
    InvalidateRenderPipeline();
  }
  void
  STDMETHODCALLTYPE
  IAGetInputLayout(ID3D11InputLayout **ppInputLayout) override {
    std::lock_guard<mutex_t> lock(mutex);

    if (ppInputLayout) {
      if (state_.InputAssembler.InputLayout) {
        state_.InputAssembler.InputLayout->QueryInterface(IID_PPV_ARGS(ppInputLayout));
      } else {
        *ppInputLayout = nullptr;
      }
    }
  }

  void
  STDMETHODCALLTYPE
  IASetVertexBuffers(
      UINT StartSlot, UINT NumBuffers, ID3D11Buffer *const *ppVertexBuffers, const UINT *pStrides, const UINT *pOffsets
  ) override {
    SetVertexBuffers(StartSlot, NumBuffers, ppVertexBuffers, pStrides, pOffsets);
  }

  void
  STDMETHODCALLTYPE
  IAGetVertexBuffers(UINT StartSlot, UINT NumBuffers, ID3D11Buffer **ppVertexBuffers, UINT *pStrides, UINT *pOffsets)
      override {
    GetVertexBuffers(StartSlot, NumBuffers, ppVertexBuffers, pStrides, pOffsets);
  }

  void
  STDMETHODCALLTYPE
  IASetIndexBuffer(ID3D11Buffer *pIndexBuffer, DXGI_FORMAT Format, UINT Offset) override {
    std::lock_guard<mutex_t> lock(mutex);

    auto pBuffer = GetResourceCommon(pIndexBuffer);
    D3D11ResourceCommon *new_ib =
        (pBuffer && (pBuffer->bindFlags() & D3D11_BIND_INDEX_BUFFER) && ValidateIAHazard(pBuffer)) ? pBuffer : nullptr;
    if (state_.InputAssembler.IndexBuffer.ptr() != new_ib) {
      if constexpr (ContextInternalState::is_immediate) {
        if (state_.InputAssembler.IndexBuffer)
          RetainBufferInChunk(state_.InputAssembler.IndexBuffer->buffer().ptr());
        Buffer *new_buf = new_ib ? new_ib->buffer().ptr() : nullptr;
        RetainBufferInChunk(new_buf);
        state_.InputAssembler.IndexBuffer = new_ib;
        EmitST([new_buf](ArgumentEncodingContext &enc) { enc.bindIndexBuffer(new_buf); });
      } else {
        state_.InputAssembler.IndexBuffer = new_ib;
        if (new_ib) {
          EmitST([buffer = state_.InputAssembler.IndexBuffer->buffer()](ArgumentEncodingContext &enc) mutable {
            enc.bindIndexBuffer(buffer.ptr());
          });
        } else {
          EmitST([](ArgumentEncodingContext &enc) { enc.bindIndexBuffer(nullptr); });
        }
      }
    }
    if (state_.InputAssembler.IndexBufferFormat != Format) {
      state_.InputAssembler.IndexBufferFormat = Format;
      if (cmdbuf_state == CommandBufferState::GeometryRenderPipelineReady ||
          cmdbuf_state == CommandBufferState::TessellationRenderPipelineReady ||
          (cmdbuf_state == CommandBufferState::RenderPipelineReady &&
           state_.ShaderStages[PipelineStage::Geometry].SOLayout)) {
        InvalidateRenderPipeline();
      }
    }
    state_.InputAssembler.IndexBufferOffset = Offset;
  }
  void
  STDMETHODCALLTYPE
  IAGetIndexBuffer(ID3D11Buffer **pIndexBuffer, DXGI_FORMAT *Format, UINT *Offset) override {
    std::lock_guard<mutex_t> lock(mutex);

    if (pIndexBuffer) {
      if (state_.InputAssembler.IndexBuffer) {
        state_.InputAssembler.IndexBuffer->QueryInterface(IID_PPV_ARGS(pIndexBuffer));
      } else {
        *pIndexBuffer = nullptr;
      }
    }
    if (Format != NULL)
      *Format = state_.InputAssembler.IndexBufferFormat;
    if (Offset != NULL)
      *Offset = state_.InputAssembler.IndexBufferOffset;
  }
  void
  STDMETHODCALLTYPE
  IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY Topology) override {
    std::lock_guard<mutex_t> lock(mutex);

    if (state_.InputAssembler.Topology != Topology) {
      state_.InputAssembler.Topology = Topology;
      InvalidateRenderPipeline();
    }
  }
  void
  STDMETHODCALLTYPE
  IAGetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY *pTopology) override {
    std::lock_guard<mutex_t> lock(mutex);

    if (pTopology) {
      *pTopology = state_.InputAssembler.Topology;
    }
  }
#pragma endregion

#pragma region VertexShader

  void
  STDMETHODCALLTYPE
  VSSetShader(ID3D11VertexShader *pVertexShader, ID3D11ClassInstance *const *ppClassInstances, UINT NumClassInstances)
      override {
    SetShader<PipelineStage::Vertex, ID3D11VertexShader>(pVertexShader, ppClassInstances, NumClassInstances);
  }

  void
  STDMETHODCALLTYPE
  VSGetShader(ID3D11VertexShader **ppVertexShader, ID3D11ClassInstance **ppClassInstances, UINT *pNumClassInstances)
      override {
    GetShader<PipelineStage::Vertex, ID3D11VertexShader>(ppVertexShader, ppClassInstances, pNumClassInstances);
  }

  void
  STDMETHODCALLTYPE
  VSSetShaderResources(UINT StartSlot, UINT NumViews, ID3D11ShaderResourceView *const *ppShaderResourceViews) override {
    SetShaderResource<PipelineStage::Vertex>(StartSlot, NumViews, ppShaderResourceViews);
  }

  void
  STDMETHODCALLTYPE
  VSGetShaderResources(UINT StartSlot, UINT NumViews, ID3D11ShaderResourceView **ppShaderResourceViews) override {
    GetShaderResource<PipelineStage::Vertex>(StartSlot, NumViews, ppShaderResourceViews);
  }

  void
  STDMETHODCALLTYPE
  VSSetSamplers(UINT StartSlot, UINT NumSamplers, ID3D11SamplerState *const *ppSamplers) override {
    SetSamplers<PipelineStage::Vertex>(StartSlot, NumSamplers, ppSamplers);
  }

  void
  STDMETHODCALLTYPE
  VSGetSamplers(UINT StartSlot, UINT NumSamplers, ID3D11SamplerState **ppSamplers) override {
    GetSamplers<PipelineStage::Vertex>(StartSlot, NumSamplers, ppSamplers);
  }

  void
  STDMETHODCALLTYPE
  VSSetConstantBuffers(UINT StartSlot, UINT NumBuffers, ID3D11Buffer *const *ppConstantBuffers) override {
    VSSetConstantBuffers1(StartSlot, NumBuffers, ppConstantBuffers, NULL, NULL);
  }

  void
  STDMETHODCALLTYPE
  VSGetConstantBuffers(UINT StartSlot, UINT NumBuffers, ID3D11Buffer **ppConstantBuffers) override {
    VSGetConstantBuffers1(StartSlot, NumBuffers, ppConstantBuffers, NULL, NULL);
  }

  void
  STDMETHODCALLTYPE
  VSSetConstantBuffers1(
      UINT StartSlot, UINT NumBuffers, ID3D11Buffer *const *ppConstantBuffers, const UINT *pFirstConstant,
      const UINT *pNumConstants
  ) override {
    SetConstantBuffer<PipelineStage::Vertex>(StartSlot, NumBuffers, ppConstantBuffers, pFirstConstant, pNumConstants);
  }

  void
  STDMETHODCALLTYPE
  VSGetConstantBuffers1(
      UINT StartSlot, UINT NumBuffers, ID3D11Buffer **ppConstantBuffers, UINT *pFirstConstant, UINT *pNumConstants
  ) override {
    GetConstantBuffer<PipelineStage::Vertex>(StartSlot, NumBuffers, ppConstantBuffers, pFirstConstant, pNumConstants);
  }

#pragma endregion

#pragma region PixelShader

  void
  STDMETHODCALLTYPE
  PSSetShader(ID3D11PixelShader *pPixelShader, ID3D11ClassInstance *const *ppClassInstances, UINT NumClassInstances)
      override {
    SetShader<PipelineStage::Pixel, ID3D11PixelShader>(pPixelShader, ppClassInstances, NumClassInstances);
  }

  void
  STDMETHODCALLTYPE
  PSGetShader(ID3D11PixelShader **ppPixelShader, ID3D11ClassInstance **ppClassInstances, UINT *pNumClassInstances)
      override {
    GetShader<PipelineStage::Pixel, ID3D11PixelShader>(ppPixelShader, ppClassInstances, pNumClassInstances);
  }

  void
  STDMETHODCALLTYPE
  PSSetShaderResources(UINT StartSlot, UINT NumViews, ID3D11ShaderResourceView *const *ppShaderResourceViews) override {
    SetShaderResource<PipelineStage::Pixel>(StartSlot, NumViews, ppShaderResourceViews);
  }

  void
  STDMETHODCALLTYPE
  PSGetShaderResources(UINT StartSlot, UINT NumViews, ID3D11ShaderResourceView **ppShaderResourceViews) override {
    GetShaderResource<PipelineStage::Pixel>(StartSlot, NumViews, ppShaderResourceViews);
  }

  void
  STDMETHODCALLTYPE
  PSSetSamplers(UINT StartSlot, UINT NumSamplers, ID3D11SamplerState *const *ppSamplers) override {
    SetSamplers<PipelineStage::Pixel>(StartSlot, NumSamplers, ppSamplers);
  }

  void
  STDMETHODCALLTYPE
  PSGetSamplers(UINT StartSlot, UINT NumSamplers, ID3D11SamplerState **ppSamplers) override {

    GetSamplers<PipelineStage::Pixel>(StartSlot, NumSamplers, ppSamplers);
  }

  void
  STDMETHODCALLTYPE
  PSSetConstantBuffers(UINT StartSlot, UINT NumBuffers, ID3D11Buffer *const *ppConstantBuffers) override {
    PSSetConstantBuffers1(StartSlot, NumBuffers, ppConstantBuffers, 0, 0);
  }

  void
  STDMETHODCALLTYPE
  PSGetConstantBuffers(UINT StartSlot, UINT NumBuffers, ID3D11Buffer **ppConstantBuffers) override {
    PSGetConstantBuffers1(StartSlot, NumBuffers, ppConstantBuffers, 0, 0);
  }

  void
  STDMETHODCALLTYPE
  PSSetConstantBuffers1(
      UINT StartSlot, UINT NumBuffers, ID3D11Buffer *const *ppConstantBuffers, const UINT *pFirstConstant,
      const UINT *pNumConstants
  ) override {
    SetConstantBuffer<PipelineStage::Pixel>(StartSlot, NumBuffers, ppConstantBuffers, pFirstConstant, pNumConstants);
  }

  void
  STDMETHODCALLTYPE
  PSGetConstantBuffers1(
      UINT StartSlot, UINT NumBuffers, ID3D11Buffer **ppConstantBuffers, UINT *pFirstConstant, UINT *pNumConstants
  ) override {
    GetConstantBuffer<PipelineStage::Pixel>(StartSlot, NumBuffers, ppConstantBuffers, pFirstConstant, pNumConstants);
  }

#pragma endregion

#pragma region GeometryShader

  void
  STDMETHODCALLTYPE
  GSSetShader(ID3D11GeometryShader *pShader, ID3D11ClassInstance *const *ppClassInstances, UINT NumClassInstances)
      override {
    SetShader<PipelineStage::Geometry>(pShader, ppClassInstances, NumClassInstances);
  }

  void
  STDMETHODCALLTYPE
  GSGetShader(ID3D11GeometryShader **ppGeometryShader, ID3D11ClassInstance **ppClassInstances, UINT *pNumClassInstances)
      override {
    GetShader<PipelineStage::Geometry>(ppGeometryShader, ppClassInstances, pNumClassInstances);
  }

  void
  STDMETHODCALLTYPE
  GSSetConstantBuffers(UINT StartSlot, UINT NumBuffers, ID3D11Buffer *const *ppConstantBuffers) override {
    GSSetConstantBuffers1(StartSlot, NumBuffers, ppConstantBuffers, NULL, NULL);
  }

  void
  STDMETHODCALLTYPE
  GSSetConstantBuffers1(
      UINT StartSlot, UINT NumBuffers, ID3D11Buffer *const *ppConstantBuffers, const UINT *pFirstConstant,
      const UINT *pNumConstants
  ) override {
    SetConstantBuffer<PipelineStage::Geometry>(StartSlot, NumBuffers, ppConstantBuffers, pFirstConstant, pNumConstants);
  }

  void
  STDMETHODCALLTYPE
  GSGetConstantBuffers(UINT StartSlot, UINT NumBuffers, ID3D11Buffer **ppConstantBuffers) override {
    GSGetConstantBuffers1(StartSlot, NumBuffers, ppConstantBuffers, NULL, NULL);
  }

  void
  STDMETHODCALLTYPE
  GSGetConstantBuffers1(
      UINT StartSlot, UINT NumBuffers, ID3D11Buffer **ppConstantBuffers, UINT *pFirstConstant, UINT *pNumConstants
  ) override {
    GetConstantBuffer<PipelineStage::Geometry>(StartSlot, NumBuffers, ppConstantBuffers, pFirstConstant, pNumConstants);
  }

  void
  STDMETHODCALLTYPE
  GSSetShaderResources(UINT StartSlot, UINT NumViews, ID3D11ShaderResourceView *const *ppShaderResourceViews) override {
    SetShaderResource<PipelineStage::Geometry>(StartSlot, NumViews, ppShaderResourceViews);
  }

  void
  STDMETHODCALLTYPE
  GSGetShaderResources(UINT StartSlot, UINT NumViews, ID3D11ShaderResourceView **ppShaderResourceViews) override {
    GetShaderResource<PipelineStage::Geometry>(StartSlot, NumViews, ppShaderResourceViews);
  }

  void
  STDMETHODCALLTYPE
  GSSetSamplers(UINT StartSlot, UINT NumSamplers, ID3D11SamplerState *const *ppSamplers) override {
    SetSamplers<PipelineStage::Geometry>(StartSlot, NumSamplers, ppSamplers);
  }

  void
  STDMETHODCALLTYPE
  GSGetSamplers(UINT StartSlot, UINT NumSamplers, ID3D11SamplerState **ppSamplers) override {
    GetSamplers<PipelineStage::Geometry>(StartSlot, NumSamplers, ppSamplers);
  }

  bool
  ValidateMultiSOTargets(UINT NumBuffers, ID3D11Buffer *const *ppSOTargets) {
    for (unsigned i = 0; i < NumBuffers; i++) {
      if (auto buffer = ppSOTargets[i]) {
        for (unsigned j = 0; j < i; j++) {
          if (buffer == ppSOTargets[j])
            return false;
        }
      }
    }
    return true;
  }

  template <typename TView>
  void
  SOResolveSRVHazard(TView *pOutputView) {
    // well, they do the same thing
    OMResolveSRVHazard<TView>(pOutputView);
  }

  void
  STDMETHODCALLTYPE
  SOSetTargets(UINT NumBuffers, ID3D11Buffer *const *ppSOTargets, const UINT *pOffsets) override {
    std::lock_guard<mutex_t> lock(mutex);

    if (!ValidateMultiSOTargets(NumBuffers, ppSOTargets))
      return;

    auto sanitize_so_offset = [](UINT raw, uint64_t buf_len) -> UINT {
      if (raw == 0xFFFFFFFFu) {
        static bool warned = false;
        if (!warned) {
          warned = true;
          WARN("SOSetTargets: append offset -1 clamped to 0");
        }
        return 0;
      }
      return (raw < buf_len) ? raw : 0;
    };

    for (unsigned slot = 0; slot < D3D11_SO_BUFFER_SLOT_COUNT; slot++) {
      auto pBuffer = slot < NumBuffers ? GetResourceCommon(ppSOTargets[slot]) : nullptr;
      if (pBuffer && (pBuffer->bindFlags() & D3D11_BIND_STREAM_OUTPUT)) {
        bool replaced = false;
        auto &entry = state_.StreamOutput.Targets.bind(slot, {pBuffer}, replaced);
        auto offset = sanitize_so_offset(pOffsets ? pOffsets[slot] : 0, pBuffer->buffer()->length());
        if (!replaced) {
          if (offset != entry.Offset) {
            state_.StreamOutput.Targets.set_dirty(slot);
            entry.Offset = offset;
            EmitST([=, buffer = pBuffer->buffer()](ArgumentEncodingContext &enc) mutable {
              enc.bindStreamOutputBufferOffset(slot, offset);
            });
          }
          continue;
        }
        entry.Buffer = pBuffer;
        entry.Offset = offset;
        SOResolveSRVHazard(pBuffer);
        ResolveIAHazard(pBuffer);
        /**
         * We should also unbind output of hazard, but
         * - `ValidateMultiSOTargets` checks all SO hazard-free
         * - UAV resource cannot be SO at the same time
         * - DSV can't even be a buffer
         * - RTV is questionable: we don't support buffer-backed RTV at the moment
         */
        EmitST([=, buffer = pBuffer->buffer()](ArgumentEncodingContext &enc) mutable {
          enc.bindStreamOutputBuffer(slot, entry.Offset, forward_rc(buffer), {});
        });
      } else {
        state_.StreamOutput.Targets.unbind(slot);
        EmitST([=](ArgumentEncodingContext &enc) mutable {
          enc.bindStreamOutputBuffer(slot, 0, {}, {});
        });
      }
    }
  }

  void
  STDMETHODCALLTYPE
  SOGetTargets(UINT NumBuffers, ID3D11Buffer **ppSOTargets) override {
    std::lock_guard<mutex_t> lock(mutex);

    if (!ppSOTargets)
      return;
    for (unsigned i = 0; i < std::min<uint32_t>(D3D11_SO_BUFFER_SLOT_COUNT, NumBuffers); i++) {
      if (state_.StreamOutput.Targets.test_bound(i)) {
        state_.StreamOutput.Targets[i].Buffer->QueryInterface(IID_PPV_ARGS(&ppSOTargets[i]));
      } else {
        ppSOTargets[i] = nullptr;
      }
    }
  }

  void SOGetTargetsWithOffsets(UINT NumBuffers, REFIID riid, void **ppSOTargets,
                               UINT *pOffsets) override {
    std::lock_guard<mutex_t> lock(mutex);

    for (unsigned i = 0; i < std::min<uint32_t>(D3D11_SO_BUFFER_SLOT_COUNT, NumBuffers); i++) {
      if (state_.StreamOutput.Targets.test_bound(i)) {
        if (ppSOTargets)
          state_.StreamOutput.Targets[i].Buffer->QueryInterface(riid, &ppSOTargets[i]);
        if (pOffsets)
          pOffsets[i] = state_.StreamOutput.Targets[i].Offset;
      } else {
        if (ppSOTargets)
          ppSOTargets[i] = nullptr;
        if (pOffsets)
          pOffsets[i] = 0;
      }
    }
  }

#pragma endregion

#pragma region HullShader

  void
  STDMETHODCALLTYPE
  HSGetShaderResources(UINT StartSlot, UINT NumViews, ID3D11ShaderResourceView **ppShaderResourceViews) override {
    GetShaderResource<PipelineStage::Hull>(StartSlot, NumViews, ppShaderResourceViews);
  }

  void
  STDMETHODCALLTYPE
  HSGetShader(ID3D11HullShader **ppHullShader, ID3D11ClassInstance **ppClassInstances, UINT *pNumClassInstances)
      override {
    GetShader<PipelineStage::Hull>(ppHullShader, ppClassInstances, pNumClassInstances);
  }

  void
  STDMETHODCALLTYPE
  HSGetSamplers(UINT StartSlot, UINT NumSamplers, ID3D11SamplerState **ppSamplers) override {
    GetSamplers<PipelineStage::Hull>(StartSlot, NumSamplers, ppSamplers);
  }

  void
  STDMETHODCALLTYPE
  HSGetConstantBuffers(UINT StartSlot, UINT NumBuffers, ID3D11Buffer **ppConstantBuffers) override {
    HSGetConstantBuffers1(StartSlot, NumBuffers, ppConstantBuffers, NULL, NULL);
  }

  void
  STDMETHODCALLTYPE
  HSSetShaderResources(UINT StartSlot, UINT NumViews, ID3D11ShaderResourceView *const *ppShaderResourceViews) override {
    SetShaderResource<PipelineStage::Hull>(StartSlot, NumViews, ppShaderResourceViews);
  }

  void
  STDMETHODCALLTYPE
  HSSetShader(ID3D11HullShader *pHullShader, ID3D11ClassInstance *const *ppClassInstances, UINT NumClassInstances)
      override {
    SetShader<PipelineStage::Hull>(pHullShader, ppClassInstances, NumClassInstances);
  }

  void
  STDMETHODCALLTYPE
  HSSetSamplers(UINT StartSlot, UINT NumSamplers, ID3D11SamplerState *const *ppSamplers) override {
    SetSamplers<PipelineStage::Hull>(StartSlot, NumSamplers, ppSamplers);
  }

  void
  STDMETHODCALLTYPE
  HSSetConstantBuffers(UINT StartSlot, UINT NumBuffers, ID3D11Buffer *const *ppConstantBuffers) override {
    HSSetConstantBuffers1(StartSlot, NumBuffers, ppConstantBuffers, NULL, NULL);
  }

  void
  STDMETHODCALLTYPE
  HSSetConstantBuffers1(
      UINT StartSlot, UINT NumBuffers, ID3D11Buffer *const *ppConstantBuffers, const UINT *pFirstConstant,
      const UINT *pNumConstants
  ) override {
    SetConstantBuffer<PipelineStage::Hull>(StartSlot, NumBuffers, ppConstantBuffers, pFirstConstant, pNumConstants);
  }

  void
  STDMETHODCALLTYPE
  HSGetConstantBuffers1(
      UINT StartSlot, UINT NumBuffers, ID3D11Buffer **ppConstantBuffers, UINT *pFirstConstant, UINT *pNumConstants
  ) override {
    GetConstantBuffer<PipelineStage::Hull>(StartSlot, NumBuffers, ppConstantBuffers, pFirstConstant, pNumConstants);
  }

#pragma endregion

#pragma region DomainShader

  void
  STDMETHODCALLTYPE
  DSSetShaderResources(UINT StartSlot, UINT NumViews, ID3D11ShaderResourceView *const *ppShaderResourceViews) override {
    SetShaderResource<PipelineStage::Domain>(StartSlot, NumViews, ppShaderResourceViews);
  }

  void
  STDMETHODCALLTYPE
  DSGetShaderResources(UINT StartSlot, UINT NumViews, ID3D11ShaderResourceView **ppShaderResourceViews) override {
    GetShaderResource<PipelineStage::Domain>(StartSlot, NumViews, ppShaderResourceViews);
  }

  void
  STDMETHODCALLTYPE
  DSSetShader(ID3D11DomainShader *pDomainShader, ID3D11ClassInstance *const *ppClassInstances, UINT NumClassInstances)
      override {
    SetShader<PipelineStage::Domain, ID3D11DomainShader>(pDomainShader, ppClassInstances, NumClassInstances);
  }

  void
  STDMETHODCALLTYPE
  DSGetShader(ID3D11DomainShader **ppDomainShader, ID3D11ClassInstance **ppClassInstances, UINT *pNumClassInstances)
      override {
    GetShader<PipelineStage::Domain, ID3D11DomainShader>(ppDomainShader, ppClassInstances, pNumClassInstances);
  }

  void
  STDMETHODCALLTYPE
  DSGetSamplers(UINT StartSlot, UINT NumSamplers, ID3D11SamplerState **ppSamplers) override {
    GetSamplers<PipelineStage::Domain>(StartSlot, NumSamplers, ppSamplers);
  }

  void
  STDMETHODCALLTYPE
  DSSetSamplers(UINT StartSlot, UINT NumSamplers, ID3D11SamplerState *const *ppSamplers) override {
    SetSamplers<PipelineStage::Domain>(StartSlot, NumSamplers, ppSamplers);
  }

  void
  STDMETHODCALLTYPE
  DSSetConstantBuffers(UINT StartSlot, UINT NumBuffers, ID3D11Buffer *const *ppConstantBuffers) override {
    return DSSetConstantBuffers1(StartSlot, NumBuffers, ppConstantBuffers, NULL, NULL);
  }

  void
  STDMETHODCALLTYPE
  DSSetConstantBuffers1(
      UINT StartSlot, UINT NumBuffers, ID3D11Buffer *const *ppConstantBuffers, const UINT *pFirstConstant,
      const UINT *pNumConstants
  ) override {
    SetConstantBuffer<PipelineStage::Domain>(StartSlot, NumBuffers, ppConstantBuffers, pFirstConstant, pNumConstants);
  }

  void
  STDMETHODCALLTYPE
  DSGetConstantBuffers(UINT StartSlot, UINT NumBuffers, ID3D11Buffer **ppConstantBuffers) override {
    UINT *pFirstConstant = 0, *pNumConstants = 0;
    return DSGetConstantBuffers1(StartSlot, NumBuffers, ppConstantBuffers, pFirstConstant, pNumConstants);
  }

  void
  STDMETHODCALLTYPE
  DSGetConstantBuffers1(
      UINT StartSlot, UINT NumBuffers, ID3D11Buffer **ppConstantBuffers, UINT *pFirstConstant, UINT *pNumConstants
  ) override {
    GetConstantBuffer<PipelineStage::Domain>(StartSlot, NumBuffers, ppConstantBuffers, pFirstConstant, pNumConstants);
  }

#pragma endregion

#pragma region ComputeShader

  void
  STDMETHODCALLTYPE
  CSGetShaderResources(UINT StartSlot, UINT NumViews, ID3D11ShaderResourceView **ppShaderResourceViews) override {
    GetShaderResource<PipelineStage::Compute>(StartSlot, NumViews, ppShaderResourceViews);
  }

  void
  STDMETHODCALLTYPE
  CSSetShaderResources(UINT StartSlot, UINT NumViews, ID3D11ShaderResourceView *const *ppShaderResourceViews) override {
    SetShaderResource<PipelineStage::Compute>(StartSlot, NumViews, ppShaderResourceViews);
  }

  void
  STDMETHODCALLTYPE
  CSSetUnorderedAccessViews(
      UINT StartSlot, UINT NumUAVs, ID3D11UnorderedAccessView *const *ppUnorderedAccessViews,
      const UINT *pUAVInitialCounts
  ) override {
    std::lock_guard<mutex_t> lock(mutex);

    if (StartSlot + NumUAVs > D3D11_1_UAV_SLOT_COUNT)
      return;
    if (!ValidateMultiOutput(0, nullptr, NumUAVs, ppUnorderedAccessViews))
      return;

    auto &UAVs = state_.ComputeStageUAV.UAVs;

    for (const auto &[Slot, Bound] : UAVs) {
      if (Slot >= StartSlot && Slot < (StartSlot + NumUAVs))
        continue;
      for (uint32_t i = 0; i < NumUAVs; i++) {
        auto pUAV = static_cast<D3D11UnorderedAccessView *>(ppUnorderedAccessViews[i]);
        if (CheckOverlap(Bound.View.ptr(), pUAV) && UAVs.unbind(Slot)) {
          EmitST([=](ArgumentEncodingContext &enc) {
            enc.bindOutputBuffer<PipelineStage::Compute>(Slot, {}, 0, {}, {});
          });
        }
      }
    }

    for (unsigned Slot = StartSlot; Slot < StartSlot + NumUAVs; Slot++) {
      auto pUAV = static_cast<D3D11UnorderedAccessView *>(ppUnorderedAccessViews[Slot - StartSlot]);
      auto InitialCount = pUAVInitialCounts ? pUAVInitialCounts[Slot - StartSlot] : ~0u;
      if (pUAV) {
        bool replaced = false;
        auto &entry = UAVs.bind(Slot, {pUAV}, replaced);
        if (InitialCount != ~0u) {
          UpdateUAVCounter(pUAV, InitialCount);
          if (pUAV->hasCounter())
            UAVs.set_dirty(Slot);
        }
        if (!replaced)
          continue;
        entry.View = pUAV;
        if (auto buffer = pUAV->buffer()) {
          EmitST([=, buffer = std::move(buffer), viewId = pUAV->viewId(), counter = pUAV->counter(),
                  slice = pUAV->bufferSlice()](ArgumentEncodingContext &enc) mutable {
            enc.bindOutputBuffer<PipelineStage::Compute>(Slot, forward_rc(buffer), viewId, forward_rc(counter), slice);
          });
        } else {
          EmitST([=, texture = pUAV->texture(), viewId = pUAV->viewId()](ArgumentEncodingContext &enc) mutable {
            enc.bindOutputTexture<PipelineStage::Compute>(Slot, forward_rc(texture), viewId);
          });
        }
        ResolveSRVHazard<PipelineStage::Compute>(pUAV);
      } else {
        if (UAVs.unbind(Slot)) {
          EmitST([=](ArgumentEncodingContext &enc) {
            enc.bindOutputBuffer<PipelineStage::Compute>(Slot, {}, 0, {}, {});
          });
        }
      }
    }
  }

  void
  STDMETHODCALLTYPE
  CSGetUnorderedAccessViews(UINT StartSlot, UINT NumUAVs, ID3D11UnorderedAccessView **ppUnorderedAccessViews) override {
    std::lock_guard<mutex_t> lock(mutex);

    for (auto i = 0u; i < NumUAVs; i++) {
      if (state_.ComputeStageUAV.UAVs.test_bound(StartSlot + i)) {
        state_.ComputeStageUAV.UAVs[StartSlot + i].View->QueryInterface(
            IID_PPV_ARGS(&ppUnorderedAccessViews[i])
        );
      } else {
        ppUnorderedAccessViews[i] = nullptr;
      }
    }
  }

  void
  STDMETHODCALLTYPE
  CSSetShader(ID3D11ComputeShader *pComputeShader, ID3D11ClassInstance *const *ppClassInstances, UINT NumClassInstances)
      override {
    SetShader<PipelineStage::Compute>(pComputeShader, ppClassInstances, NumClassInstances);
  }

  void
  STDMETHODCALLTYPE
  CSGetShader(ID3D11ComputeShader **ppComputeShader, ID3D11ClassInstance **ppClassInstances, UINT *pNumClassInstances)
      override {
    GetShader<PipelineStage::Compute>(ppComputeShader, ppClassInstances, pNumClassInstances);
  }

  void
  STDMETHODCALLTYPE
  CSSetSamplers(UINT StartSlot, UINT NumSamplers, ID3D11SamplerState *const *ppSamplers) override {
    SetSamplers<PipelineStage::Compute>(StartSlot, NumSamplers, ppSamplers);
  }

  void
  STDMETHODCALLTYPE
  CSGetSamplers(UINT StartSlot, UINT NumSamplers, ID3D11SamplerState **ppSamplers) override {
    GetSamplers<PipelineStage::Compute>(StartSlot, NumSamplers, ppSamplers);
  }

  void
  STDMETHODCALLTYPE
  CSSetConstantBuffers(UINT StartSlot, UINT NumBuffers, ID3D11Buffer *const *ppConstantBuffers) override {
    CSSetConstantBuffers1(StartSlot, NumBuffers, ppConstantBuffers, NULL, NULL);
  }

  void
  STDMETHODCALLTYPE
  CSGetConstantBuffers(UINT StartSlot, UINT NumBuffers, ID3D11Buffer **ppConstantBuffers) override {
    CSGetConstantBuffers1(StartSlot, NumBuffers, ppConstantBuffers, NULL, NULL);
  }

  void
  STDMETHODCALLTYPE
  CSSetConstantBuffers1(
      UINT StartSlot, UINT NumBuffers, ID3D11Buffer *const *ppConstantBuffers, const UINT *pFirstConstant,
      const UINT *pNumConstants
  ) override {
    SetConstantBuffer<PipelineStage::Compute>(StartSlot, NumBuffers, ppConstantBuffers, pFirstConstant, pNumConstants);
  }

  void
  STDMETHODCALLTYPE
  CSGetConstantBuffers1(
      UINT StartSlot, UINT NumBuffers, ID3D11Buffer **ppConstantBuffers, UINT *pFirstConstant, UINT *pNumConstants
  ) override {
    GetConstantBuffer<PipelineStage::Compute>(StartSlot, NumBuffers, ppConstantBuffers, pFirstConstant, pNumConstants);
  }

#pragma endregion

#pragma region OutputMerger

  void
  STDMETHODCALLTYPE
  OMSetRenderTargets(
      UINT NumViews, ID3D11RenderTargetView *const *ppRenderTargetViews, ID3D11DepthStencilView *pDepthStencilView
  ) override {
    OMSetRenderTargetsAndUnorderedAccessViews(
        NumViews, ppRenderTargetViews, pDepthStencilView, NumViews, 0, NULL, NULL
    );
  }

  void
  STDMETHODCALLTYPE
  OMGetRenderTargets(
      UINT NumViews, ID3D11RenderTargetView **ppRenderTargetViews, ID3D11DepthStencilView **ppDepthStencilView
  ) override {
    OMGetRenderTargetsAndUnorderedAccessViews(NumViews, ppRenderTargetViews, ppDepthStencilView, 0, 0, NULL);
  }

  bool
  ValidateSetRenderTargets(
      UINT NumRTVs, ID3D11RenderTargetView *const *ppRenderTargetViews, ID3D11DepthStencilView *pDepthStencilView
  ) {
    const MTL_RENDER_PASS_ATTACHMENT_DESC *ref = nullptr;

    auto dsv = static_cast<D3D11DepthStencilView *>(pDepthStencilView);
    UINT render_target_array_length = 0, sample_count = 1, width = 0, height = 0;

    if (dsv) {
      ref = &dsv->description();
      render_target_array_length = ref->RenderTargetArrayLength;
      sample_count = ref->SampleCount;
      width = ref->Width;
      height = ref->Height;
    }

    for (unsigned i = 0; i < NumRTVs; i++) {
      auto rtv = static_cast<D3D11RenderTargetView *>(ppRenderTargetViews[i]);
      if (rtv) {
        // TODO: render target type should be checked as well
        if (ref) {
          auto &props = rtv->description();
          if (props.SampleCount != sample_count)
            return false;
          if (props.RenderTargetArrayLength != render_target_array_length) {
            // array length can be different only if either is 0 or 1
            if (std::max(props.RenderTargetArrayLength, render_target_array_length) != 1)
              return false;
          }
          // TODO: check all RTVs have the same size
          if (width < props.Width || height < props.Height)
            return false;
          // render_target_array_length will be 1 only if all render targets are array
          render_target_array_length = std::min(render_target_array_length, props.RenderTargetArrayLength);
          width = std::min(width, props.Width);
          height = std::min(height, props.Height);
        } else {
          ref = &rtv->description();
          render_target_array_length = ref->RenderTargetArrayLength;
          sample_count = ref->SampleCount;
          width = ref->Width;
          height = ref->Height;
        }
      }
    }

    state_.OutputMerger.SampleCount = sample_count;
    state_.OutputMerger.ArrayLength = render_target_array_length;
    state_.OutputMerger.RenderTargetWidth = width;
    state_.OutputMerger.RenderTargetHeight = height;

    return true;
  };

  bool
  ValidateMultiOutput(
      UINT NumRTVs, ID3D11RenderTargetView *const *ppRTVs, UINT NumUAVs, ID3D11UnorderedAccessView *const *ppUAVs
  ) {
    if (NumRTVs == D3D11_KEEP_RENDER_TARGETS_AND_DEPTH_STENCIL)
      NumRTVs = 0;
    if (NumUAVs == D3D11_KEEP_UNORDERED_ACCESS_VIEWS)
      NumUAVs = 0;

    for (unsigned i = 0; i < NumRTVs; i++) {
      if (auto pRTV = static_cast<D3D11RenderTargetView *>(ppRTVs[i])) {
        for (unsigned j = 0; j < i; j++) {
          if (CheckOverlap(pRTV, static_cast<D3D11RenderTargetView *>(ppRTVs[j])))
            return false;
        }
        if (pRTV->bindFlags() & D3D11_BIND_UNORDERED_ACCESS) {
          for (uint32_t j = 0; j < NumUAVs; j++) {
            if (CheckOverlap(pRTV, static_cast<D3D11UnorderedAccessView *>(ppUAVs[j])))
              return false;
          }
        }
      }
    }

    for (unsigned i = 0; i < NumUAVs; i++) {
      if (auto pUAV = static_cast<D3D11UnorderedAccessView *>(ppUAVs[i])) {
        for (uint32_t j = 0; j < i; j++) {
          if (CheckOverlap(pUAV, static_cast<D3D11UnorderedAccessView *>(ppUAVs[j])))
            return false;
        }
      }
    }

    return true;
  }

  /**
  Resolve hazards when OM UAV is updated while RTV is kept
  Unbound RTV if a subresource conflict
  No DSV check as DSV^UAV = 1
  */
  bool
  OMResolveRTVHazard(D3D11UnorderedAccessView *pUAV) {
    if (!pUAV || (pUAV->bindFlags() & D3D11_BIND_RENDER_TARGET) == 0)
      return false;

    bool hazard = false;

    for (unsigned slot = 0; slot < state_.OutputMerger.NumRTVs; slot++) {
      if (CheckOverlap(state_.OutputMerger.RTVs[slot].ptr(), pUAV)) {
        state_.OutputMerger.RTVs[slot] = nullptr;
        hazard = true;
      }
    }

    return hazard;
  }

  template <PipelineStage Stage, typename TViewOrBuffer>
  bool
  ResolveSRVHazard(TViewOrBuffer *pViewOrBuffer) {
    if (!pViewOrBuffer || (pViewOrBuffer->bindFlags() & D3D11_BIND_SHADER_RESOURCE) == 0)
      return false;

    bool hazard = false;

    auto &SRVs = state_.ShaderStages[Stage].SRVs;

    for (auto it = SRVs.hazard_begin(); it != SRVs.hazard_end(); it++) {
      const auto & [Slot, Bound] = *it;
      if (CheckOverlap(Bound.SRV.ptr(), pViewOrBuffer)) {
        if (SRVs.test_bound(Slot)) {
          if constexpr (ContextInternalState::is_immediate) {
            if (auto *old_srv = Bound.SRV.ptr()) {
              RetainBufferInChunk(old_srv->buffer_);
              RetainTextureInChunk(old_srv->texture_);
            }
          }
          SRVs.unbind(Slot);
          EmitST([=](ArgumentEncodingContext& enc) {
            enc.bindBuffer<Stage>(Slot, nullptr, 0, {});
          });
        }
        hazard = true;
      }
    }

    return hazard;
  }

  template <typename TViewOrBuffer>
  bool
  ResolveIAHazard(TViewOrBuffer *pViewOrBuffer) {
    if (!pViewOrBuffer)
      return false;

    bool hazard = false;

    if (pViewOrBuffer->bindFlags() & D3D11_BIND_INDEX_BUFFER) {
      if (CheckOverlap(state_.InputAssembler.IndexBuffer.ptr(), pViewOrBuffer)) {
        if constexpr (ContextInternalState::is_immediate) {
          if (state_.InputAssembler.IndexBuffer)
            RetainBufferInChunk(state_.InputAssembler.IndexBuffer->buffer().ptr());
        }
        state_.InputAssembler.IndexBuffer = nullptr;
        state_.InputAssembler.IndexBufferFormat = DXGI_FORMAT_UNKNOWN;
        state_.InputAssembler.IndexBufferOffset = 0;
        EmitST([](ArgumentEncodingContext &enc) { enc.bindIndexBuffer(nullptr); });
        hazard = true;
      }
    }

    if (pViewOrBuffer->bindFlags() & D3D11_BIND_VERTEX_BUFFER) {
      for (auto it = state_.InputAssembler.VertexBuffers.hazard_begin();
           it != state_.InputAssembler.VertexBuffers.hazard_end(); it++) {
        const auto &[Slot, Bound] = *it;
        if (CheckOverlap(Bound.Buffer.ptr(), pViewOrBuffer)) {
          if (state_.InputAssembler.VertexBuffers.test_bound(Slot)) {
            if constexpr (ContextInternalState::is_immediate) {
              RetainBufferInChunk(Bound.BufferPtr);
            }
            state_.InputAssembler.VertexBuffers.unbind(Slot);
            EmitST([=](ArgumentEncodingContext &enc) { enc.bindVertexBuffer(Slot, 0, 0, nullptr); });
          }
          hazard = true;
        }
      }
    }

    return hazard;
  }

  template <typename TView>
  void
  OMResolveSRVHazard(TView *pOutputView) {
    // FIXME: should compute stage be resolved?
    ResolveSRVHazard<PipelineStage::Vertex>(pOutputView);
    ResolveSRVHazard<PipelineStage::Domain>(pOutputView);
    ResolveSRVHazard<PipelineStage::Hull>(pOutputView);
    ResolveSRVHazard<PipelineStage::Geometry>(pOutputView);
    ResolveSRVHazard<PipelineStage::Pixel>(pOutputView);
  }

  void
  STDMETHODCALLTYPE
  OMSetRenderTargetsAndUnorderedAccessViews(
      UINT NumRTVs, ID3D11RenderTargetView *const *ppRenderTargetViews, ID3D11DepthStencilView *pDepthStencilView,
      UINT UAVStartSlot, UINT NumUAVs, ID3D11UnorderedAccessView *const *ppUnorderedAccessViews,
      const UINT *pUAVInitialCounts
  ) override {
    std::lock_guard<mutex_t> lock(mutex);

    if (!ValidateMultiOutput(NumRTVs, ppRenderTargetViews, NumUAVs, ppUnorderedAccessViews))
      return;

    bool should_invalidate_pass = false;

    if (NumRTVs != D3D11_KEEP_RENDER_TARGETS_AND_DEPTH_STENCIL) {
      if (!ValidateSetRenderTargets(NumRTVs, ppRenderTargetViews, pDepthStencilView)) {
        WARN("OMSetRenderTargets: invalid render targets");
        return;
      }
      auto &BoundRTVs = state_.OutputMerger.RTVs;
      constexpr unsigned RTVSlotCount = D3D11_SIMULTANEOUS_RENDER_TARGET_COUNT;
      for (unsigned rtv_index = 0; rtv_index < RTVSlotCount; rtv_index++) {
        if (rtv_index < NumRTVs && ppRenderTargetViews[rtv_index]) {
          auto rtv = static_cast<D3D11RenderTargetView *>(ppRenderTargetViews[rtv_index]);
          if (BoundRTVs[rtv_index].ptr() == rtv)
            continue;
          BoundRTVs[rtv_index] = rtv;
          should_invalidate_pass = true;
          OMResolveSRVHazard(rtv);
        } else {
          if (BoundRTVs[rtv_index]) {
            should_invalidate_pass = true;
          }
          BoundRTVs[rtv_index] = nullptr;
        }
      }
      state_.OutputMerger.NumRTVs = NumRTVs;

      if (auto dsv = static_cast<D3D11DepthStencilView *>(pDepthStencilView)) {
        if (state_.OutputMerger.DSV.ptr() != dsv) {
          state_.OutputMerger.DSV = dsv;
          should_invalidate_pass = true;
          OMResolveSRVHazard(dsv);
        }
      } else {
        if (state_.OutputMerger.DSV) {
          should_invalidate_pass = true;
        }
        state_.OutputMerger.DSV = nullptr;
      }
    }

    if (NumUAVs != D3D11_KEEP_UNORDERED_ACCESS_VIEWS) {
      bool had_uav = state_.OutputMerger.UAVs.any_bound();
      auto MinUAV = NumUAVs ? UAVStartSlot : D3D11_1_UAV_SLOT_COUNT;
      auto MaxUAV = NumUAVs ? UAVStartSlot + NumUAVs : 0u;
      auto OldMinUAV = std::exchange(state_.OutputMerger.MinUAVBinding, MinUAV);
      auto OldMaxUAV = std::exchange(state_.OutputMerger.MaxUAVBinding, MaxUAV);
      auto &UAVs = state_.OutputMerger.UAVs;
      for (unsigned Slot = std::min(MinUAV, OldMinUAV); Slot < std::max(MaxUAV, OldMaxUAV); Slot++) {
        D3D11UnorderedAccessView *pUAV = nullptr;
        UINT InitialCount = ~0u;
        if (Slot >= UAVStartSlot && Slot < UAVStartSlot + NumUAVs) {
          pUAV = static_cast<D3D11UnorderedAccessView *>(ppUnorderedAccessViews[Slot - UAVStartSlot]);
          InitialCount = pUAVInitialCounts ? pUAVInitialCounts[Slot - UAVStartSlot] : ~0u;
        }
        if (pUAV) {
          bool replaced = false;
          auto &entry = UAVs.bind(Slot, {pUAV}, replaced);
          if (InitialCount != ~0u) {
            UpdateUAVCounter(pUAV, InitialCount);
            if (pUAV->hasCounter())
              UAVs.set_dirty(Slot);
          }
          if (!replaced)
            continue;
          entry.View = pUAV;
          if (auto buffer = pUAV->buffer()) {
            EmitST([=, buffer = std::move(buffer), viewId = pUAV->viewId(), counter = pUAV->counter(),
                    slice = pUAV->bufferSlice()](ArgumentEncodingContext &enc) mutable {
              enc.bindOutputBuffer<PipelineStage::Pixel>(Slot, forward_rc(buffer), viewId, forward_rc(counter), slice);
            });
          } else {
            EmitST([=, texture = pUAV->texture(), viewId = pUAV->viewId()](ArgumentEncodingContext &enc) mutable {
              enc.bindOutputTexture<PipelineStage::Pixel>(Slot, forward_rc(texture), viewId);
            });
          }

          OMResolveSRVHazard(pUAV);
          ResolveIAHazard(pUAV);
        } else {
          if (UAVs.unbind(Slot)) {
            EmitST([=](ArgumentEncodingContext &enc) {
              enc.bindOutputBuffer<PipelineStage::Pixel>(Slot, {}, 0, {}, {});
            });
          }
        }

        // No check on SO as SO^UAV = 1

        if (NumRTVs != D3D11_KEEP_RENDER_TARGETS_AND_DEPTH_STENCIL)
          should_invalidate_pass |= OMResolveRTVHazard(pUAV);
      }
      if (state_.OutputMerger.RenderTargetWidth == 0 && had_uav != state_.OutputMerger.UAVs.any_bound()) {
        should_invalidate_pass = true;
      }
    }

    if (should_invalidate_pass) {
      InvalidateCurrentPass();
    }
  }

  void
  STDMETHODCALLTYPE
  OMGetRenderTargetsAndUnorderedAccessViews(
      UINT NumRTVs, ID3D11RenderTargetView **ppRenderTargetViews, ID3D11DepthStencilView **ppDepthStencilView,
      UINT UAVStartSlot, UINT NumUAVs, ID3D11UnorderedAccessView **ppUnorderedAccessViews
  ) override {
    std::lock_guard<mutex_t> lock(mutex);

    if (ppRenderTargetViews) {
      for (unsigned i = 0; i < NumRTVs; i++) {
        if (i < state_.OutputMerger.NumRTVs && state_.OutputMerger.RTVs[i]) {
          state_.OutputMerger.RTVs[i]->QueryInterface(IID_PPV_ARGS(&ppRenderTargetViews[i]));
        } else {
          ppRenderTargetViews[i] = nullptr;
        }
      }
    }
    if (ppDepthStencilView) {
      if (state_.OutputMerger.DSV) {
        state_.OutputMerger.DSV->QueryInterface(IID_PPV_ARGS(ppDepthStencilView));
      } else {
        *ppDepthStencilView = nullptr;
      }
    }
    if (ppUnorderedAccessViews) {
      for (unsigned i = 0; i < NumUAVs; i++) {
        if (state_.OutputMerger.UAVs.test_bound(i + UAVStartSlot)) {
          state_.OutputMerger.UAVs[i + UAVStartSlot].View->QueryInterface(IID_PPV_ARGS(&ppUnorderedAccessViews[i]));
        } else {
          ppUnorderedAccessViews[i] = nullptr;
        }
      }
    }
  }

  void
  STDMETHODCALLTYPE
  OMSetBlendState(ID3D11BlendState *pBlendState, const FLOAT BlendFactor[4], UINT SampleMask) override {
    std::lock_guard<mutex_t> lock(mutex);

    bool should_invalidate_pipeline = false;
    auto *expected = static_cast<IMTLD3D11BlendState *>(pBlendState);
    if (expected != state_.OutputMerger.BlendState) {
      state_.OutputMerger.BlendState = expected;
      should_invalidate_pipeline = true;
    }
    float new_factor[4];
    if (BlendFactor) {
      memcpy(new_factor, BlendFactor, sizeof(float[4]));
    } else {
      new_factor[0] = 1.0f;
      new_factor[1] = 1.0f;
      new_factor[2] = 1.0f;
      new_factor[3] = 1.0f;
    }
    if (memcmp(state_.OutputMerger.BlendFactor, new_factor, sizeof(float[4])) != 0) {
      memcpy(state_.OutputMerger.BlendFactor, new_factor, sizeof(float[4]));
      dirty_state.set(DirtyState::BlendFactorAndStencilRef);
    }
    if (state_.OutputMerger.SampleMask != SampleMask) {
      state_.OutputMerger.SampleMask = SampleMask;
      should_invalidate_pipeline = true;
    }
    if (should_invalidate_pipeline) {
      InvalidateRenderPipeline();
    }
  }
  void
  STDMETHODCALLTYPE
  OMGetBlendState(ID3D11BlendState **ppBlendState, FLOAT BlendFactor[4], UINT *pSampleMask) override {
    std::lock_guard<mutex_t> lock(mutex);

    if (ppBlendState) {
      if (state_.OutputMerger.BlendState) {
        state_.OutputMerger.BlendState->QueryInterface(IID_PPV_ARGS(ppBlendState));
      } else {
        *ppBlendState = nullptr;
      }
    }
    if (BlendFactor) {
      memcpy(BlendFactor, state_.OutputMerger.BlendFactor, sizeof(float[4]));
    }
    if (pSampleMask) {
      *pSampleMask = state_.OutputMerger.SampleMask;
    }
  }

  void
  STDMETHODCALLTYPE
  OMSetDepthStencilState(ID3D11DepthStencilState *pDepthStencilState, UINT StencilRef) override {
    std::lock_guard<mutex_t> lock(mutex);

    auto *new_dss = static_cast<IMTLD3D11DepthStencilState *>(pDepthStencilState);
    if (state_.OutputMerger.DepthStencilState != new_dss) {
      auto old_eff =
          state_.OutputMerger.DepthStencilState ? state_.OutputMerger.DepthStencilState : default_depth_stencil_state;
      auto new_eff = new_dss ? new_dss : default_depth_stencil_state;
      bool rast_toggle = !state_.ShaderStages[PipelineStage::Pixel].Shader && old_eff->IsEnabled() != new_eff->IsEnabled();
      state_.OutputMerger.DepthStencilState = new_dss;
      state_.OutputMerger.StencilRef = StencilRef;
      dirty_state.set(DirtyState::DepthStencilState);
      if (rast_toggle) {
        InvalidateRenderPipeline();
      }
    } else if (state_.OutputMerger.StencilRef != StencilRef) {
      state_.OutputMerger.StencilRef = StencilRef;
      dirty_state.set(DirtyState::StencilRef);
    }
  }

  void
  STDMETHODCALLTYPE
  OMGetDepthStencilState(ID3D11DepthStencilState **ppDepthStencilState, UINT *pStencilRef) override {
    std::lock_guard<mutex_t> lock(mutex);

    if (ppDepthStencilState) {
      if (state_.OutputMerger.DepthStencilState) {
        state_.OutputMerger.DepthStencilState->QueryInterface(IID_PPV_ARGS(ppDepthStencilState));
      } else {
        *ppDepthStencilState = nullptr;
      }
    }
    if (pStencilRef) {
      *pStencilRef = state_.OutputMerger.StencilRef;
    }
  }

#pragma endregion

#pragma region Rasterizer

  void
  STDMETHODCALLTYPE
  RSSetState(ID3D11RasterizerState *pRasterizerState) override {
    std::lock_guard<mutex_t> lock(mutex);

    auto *expected = static_cast<IMTLD3D11RasterizerState *>(pRasterizerState);
    if (state_.Rasterizer.RasterizerState == expected)
      return;
    auto current_rs =
        state_.Rasterizer.RasterizerState ? state_.Rasterizer.RasterizerState : default_rasterizer_state;
    auto new_rs = expected ? expected : default_rasterizer_state;
    if (current_rs->IsScissorEnabled() != new_rs->IsScissorEnabled()) {
      dirty_state.set(DirtyState::Scissors);
    }
    state_.Rasterizer.RasterizerState = expected;
    dirty_state.set(DirtyState::RasterizerState);
  }

  void
  STDMETHODCALLTYPE
  RSGetState(ID3D11RasterizerState **ppRasterizerState) override {
    std::lock_guard<mutex_t> lock(mutex);

    if (ppRasterizerState) {
      if (state_.Rasterizer.RasterizerState) {
        state_.Rasterizer.RasterizerState->QueryInterface(IID_PPV_ARGS(ppRasterizerState));
      } else {
        *ppRasterizerState = NULL;
      }
    }
  }

  void
  STDMETHODCALLTYPE
  RSSetViewports(UINT NumViewports, const D3D11_VIEWPORT *pViewports) override {
    std::lock_guard<mutex_t> lock(mutex);

    if (NumViewports > 16 || (NumViewports > 0 && !pViewports))
      return;
    if (state_.Rasterizer.NumViewports == NumViewports &&
        (NumViewports == 0 ||
         memcmp(state_.Rasterizer.viewports, pViewports, NumViewports * sizeof(D3D11_VIEWPORT)) == 0)) {
      return;
    }
    bool num_viewports_changed = state_.Rasterizer.NumViewports != NumViewports;
    bool uav_only_viewport_changed =
        state_.OutputMerger.RenderTargetWidth == 0 && state_.OutputMerger.UAVs.any_bound() &&
        (NumViewports == 0 || state_.Rasterizer.NumViewports == 0 ||
         state_.Rasterizer.viewports[0].Width != pViewports[0].Width ||
         state_.Rasterizer.viewports[0].Height != pViewports[0].Height);
    state_.Rasterizer.NumViewports = NumViewports;
    for (auto i = 0u; i < NumViewports; i++) {
      state_.Rasterizer.viewports[i] = pViewports[i];
    }
    if (uav_only_viewport_changed) {
      InvalidateCurrentPass();
    }
    dirty_state.set(DirtyState::Viewport);
    IMTLD3D11RasterizerState *current_rs =
        state_.Rasterizer.RasterizerState ? state_.Rasterizer.RasterizerState : default_rasterizer_state;
    if (!current_rs->IsScissorEnabled() || num_viewports_changed) {
      dirty_state.set(DirtyState::Scissors);
    }
  }

  void
  STDMETHODCALLTYPE
  RSGetViewports(UINT *pNumViewports, D3D11_VIEWPORT *pViewports) override {
    std::lock_guard<mutex_t> lock(mutex);

    uint32_t num_viewports_available = state_.Rasterizer.NumViewports;
    uint32_t num_viewports_requested = *pNumViewports;

    if (pViewports) {
      for (unsigned i = 0; i < num_viewports_requested; i++) {
        if (i < num_viewports_available)
          pViewports[i] = state_.Rasterizer.viewports[i];
        else
          pViewports[i] = {0, 0, 0, 0, 0, 0};
      };
      *pNumViewports = std::min(num_viewports_available, num_viewports_requested);
    } else {
      *pNumViewports = num_viewports_available;
    }
  }

  void
  STDMETHODCALLTYPE
  RSSetScissorRects(UINT NumRects, const D3D11_RECT *pRects) override {
    std::lock_guard<mutex_t> lock(mutex);

    if (NumRects > 16 || (NumRects > 0 && !pRects))
      return;
    if (state_.Rasterizer.NumScissorRects == NumRects &&
        (NumRects == 0 ||
         memcmp(state_.Rasterizer.scissor_rects, pRects, NumRects * sizeof(D3D11_RECT)) == 0)) {
      return;
    }
    state_.Rasterizer.NumScissorRects = NumRects;
    for (unsigned i = 0; i < NumRects; i++) {
      state_.Rasterizer.scissor_rects[i] = pRects[i];
    }
    IMTLD3D11RasterizerState *current_rs =
        state_.Rasterizer.RasterizerState ? state_.Rasterizer.RasterizerState : default_rasterizer_state;
    if (current_rs->IsScissorEnabled()) {
      dirty_state.set(DirtyState::Scissors);
      // otherwise no need to update scissor because it's either already dirty
      // or duplicates viewports
    }
  }

  void
  STDMETHODCALLTYPE
  RSGetScissorRects(UINT *pNumRects, D3D11_RECT *pRects) override {
    std::lock_guard<mutex_t> lock(mutex);

    uint32_t num_rects_available = state_.Rasterizer.NumScissorRects;
    uint32_t num_rects_requested = *pNumRects;

    if (pRects) {
      for (unsigned i = 0; i < num_rects_requested; i++) {
        if (i < num_rects_available)
          pRects[i] = state_.Rasterizer.scissor_rects[i];
        else
          pRects[i] = {0, 0, 0, 0};
      };
      *pNumRects = std::min(num_rects_available, num_rects_requested);
    } else {
      *pNumRects = num_rects_available;
    }
  }
#pragma endregion

#pragma region D3D11DeviceContext2

  HRESULT STDMETHODCALLTYPE UpdateTileMappings(
      ID3D11Resource *resource, UINT region_count, const D3D11_TILED_RESOURCE_COORDINATE *region_start_coordinates,
      const D3D11_TILE_REGION_SIZE *region_sizes, ID3D11Buffer *pool, UINT range_count, const UINT *range_flags,
      const UINT *pool_start_offsets, const UINT *range_tile_counts, UINT flags
  ) override {
    UNIMPLEMENTED("tiled resource: update mapping");
  };

  HRESULT STDMETHODCALLTYPE CopyTileMappings(
      ID3D11Resource *dst_resource, const D3D11_TILED_RESOURCE_COORDINATE *dst_start_coordinate,
      ID3D11Resource *src_resource, const D3D11_TILED_RESOURCE_COORDINATE *src_start_coordinate,
      const D3D11_TILE_REGION_SIZE *region_size, UINT flags
  ) override {
    UNIMPLEMENTED("tiled resource: copy mapping");
  };

  void STDMETHODCALLTYPE CopyTiles(
      ID3D11Resource *resource, const D3D11_TILED_RESOURCE_COORDINATE *start_coordinate,
      const D3D11_TILE_REGION_SIZE *size, ID3D11Buffer *buffer, UINT64 start_offset, UINT flags
  ) override {
    UNIMPLEMENTED("tiled resource: copy tiles");
  };

  void STDMETHODCALLTYPE UpdateTiles(
      ID3D11Resource *dst_resource, const D3D11_TILED_RESOURCE_COORDINATE *dst_start_coordinate,
      const D3D11_TILE_REGION_SIZE *dst_region_size, const void *src_data, UINT flags
  ) override {
    UNIMPLEMENTED("tiled resource: update tiles");
  };

  HRESULT STDMETHODCALLTYPE ResizeTilePool(ID3D11Buffer *pool, UINT64 size) override {
    UNIMPLEMENTED("tiled resource: resize");
  };

  void STDMETHODCALLTYPE
  TiledResourceBarrier(ID3D11DeviceChild *before_barrier, ID3D11DeviceChild *after_barrier) override {
    UNIMPLEMENTED("tiled resource: barrier");
  };

  WINBOOL STDMETHODCALLTYPE
  IsAnnotationEnabled() override {
    return annotation_.GetStatus();
  };

  void STDMETHODCALLTYPE SetMarkerInt(const WCHAR *label, int data) override {
    // no-op
  };

  void STDMETHODCALLTYPE BeginEventInt(const WCHAR *label, int data) override {
    // no-op
  };

  void STDMETHODCALLTYPE EndEvent() override {
    // no-op
  };

#pragma endregion

#pragma region 11.3

  void STDMETHODCALLTYPE
  SetHardwareProtectionState(WINBOOL enable) override {
    WARN("SetHardwareProtectionState: stub");
  }

  void STDMETHODCALLTYPE
  GetHardwareProtectionState(WINBOOL *enable) override {
    *enable = false;
    WARN("GetHardwareProtectionState: stub");
  }

#pragma endregion

#pragma region Internal

  template <CommandWithContext<ArgumentEncodingContext> cmd> void EmitST(cmd &&fn);
  template <CommandWithContext<ArgumentEncodingContext> cmd> void EmitOP(cmd &&fn);

  template <typename T> moveonly_list<T> AllocateCommandData(size_t n = 1);
  template <typename T> moveonly_list<T> AllocateCommandDataUninitialized(size_t n = 1);

  std::tuple<WMT::Buffer, uint64_t, void *> AllocateStagingBuffer(size_t size, size_t alignment);
  void UseCopyDestination(Rc<StagingResource> &);
  void UseCopySource(Rc<StagingResource> &);

  std::pair<BufferAllocation *, uint32_t>
  GetDynamicBufferAllocation(Rc<DynamicBuffer> &dynamic);

  std::pair<BufferAllocation *, uint32_t>
  MapDynamicBufferDiscard(DynamicBuffer *dynamic);

  std::pair<BufferAllocation *, uint32_t>
  MapDynamicBufferNoOverwrite(DynamicBuffer *dynamic);

  void
  DirtyDynamicBufferBindings(Buffer *buf, UINT bind_flag) {
    if (bind_flag & D3D11_BIND_CONSTANT_BUFFER) {
      for (auto &stage : state_.ShaderStages) {
        uint64_t mask = stage.ConstantBuffers.bound_mask_qword(0);
        while (mask) {
          unsigned slot = bit::tzcnt(mask);
          mask &= mask - 1;
          if (stage.ConstantBuffers.at(slot).BufferPtr == buf)
            stage.ConstantBuffers.set_dirty(slot);
        }
      }
    }
    if (bind_flag & D3D11_BIND_VERTEX_BUFFER) {
      uint64_t mask = state_.InputAssembler.VertexBuffers.bound_mask_qword(0);
      while (mask) {
        unsigned slot = bit::tzcnt(mask);
        mask &= mask - 1;
        if (state_.InputAssembler.VertexBuffers.at(slot).BufferPtr == buf)
          state_.InputAssembler.VertexBuffers.set_dirty(slot);
      }
    }
    if (bind_flag & D3D11_BIND_SHADER_RESOURCE) {
      for (auto &stage : state_.ShaderStages) {
        for (size_t q = 0; q < 2; q++) {
          uint64_t mask = stage.SRVs.bound_mask_qword(q);
          while (mask) {
            unsigned slot = static_cast<unsigned>(q * 64 + bit::tzcnt(mask));
            mask &= mask - 1;
            if (stage.SRVs.at(slot).SRV->buffer_ == buf)
              stage.SRVs.set_dirty(slot);
          }
        }
      }
    }
  }

  static constexpr uint32_t kMaxComputeCopyBufferSize = 65536u;

  void
  DirtyComputeBufferBindings(Buffer *buf, UINT bind_flag) {
    auto &cs_stage = state_.ShaderStages[PipelineStage::Compute];
    if (bind_flag & D3D11_BIND_CONSTANT_BUFFER) {
      uint64_t mask = cs_stage.ConstantBuffers.bound_mask_qword(0);
      while (mask) {
        unsigned slot = bit::tzcnt(mask);
        mask &= mask - 1;
        if (cs_stage.ConstantBuffers.at(slot).BufferPtr == buf)
          cs_stage.ConstantBuffers.set_dirty(slot);
      }
    }
    if (bind_flag & D3D11_BIND_SHADER_RESOURCE) {
      for (size_t q = 0; q < 2; q++) {
        uint64_t mask = cs_stage.SRVs.bound_mask_qword(q);
        while (mask) {
          unsigned slot = static_cast<unsigned>(q * 64 + bit::tzcnt(mask));
          mask &= mask - 1;
          if (auto *srv = cs_stage.SRVs.at(slot).SRV.ptr(); srv && srv->buffer_ == buf)
            cs_stage.SRVs.set_dirty(slot);
        }
      }
    }
    if (bind_flag & D3D11_BIND_UNORDERED_ACCESS) {
      uint64_t mask = state_.ComputeStageUAV.UAVs.bound_mask_qword(0);
      while (mask) {
        unsigned slot = bit::tzcnt(mask);
        mask &= mask - 1;
        if (auto *uav = state_.ComputeStageUAV.UAVs.at(slot).View.ptr(); uav && uav->buffer_ == buf)
          state_.ComputeStageUAV.UAVs.set_dirty(slot);
      }
    }
  }

  bool
  CanCopyBufferInComputeEncoder(
      const D3D11_BUFFER_DESC &dst_desc, const D3D11_BUFFER_DESC &src_desc,
      const Buffer *dst_buf, const Buffer *src_buf,
      uint32_t dst_x, uint32_t src_x, uint32_t size
  ) const {
    if (cmdbuf_state != CommandBufferState::ComputeEncoderActive &&
        cmdbuf_state != CommandBufferState::ComputePipelineReady)
      return false;
    if (uav_overlap_active_)
      return false;
    if (dst_desc.Usage == D3D11_USAGE_IMMUTABLE)
      return false;
    if (size == 0 || size > kMaxComputeCopyBufferSize)
      return false;
    if (((src_x | dst_x | size) & 3u) != 0)
      return false;
    if ((uint64_t)src_x + size > src_desc.ByteWidth ||
        (uint64_t)dst_x + size > dst_desc.ByteWidth)
      return false;
    if (src_buf == dst_buf) {
      if ((uint64_t)src_x < (uint64_t)dst_x + size &&
          (uint64_t)dst_x < (uint64_t)src_x + size)
        return false;
    }
    return true;
  }

  uint64_t *allocated_encoder_argbuf_size_ = nullptr;

  uint64_t PreAllocateArgumentBuffer(size_t size, size_t alignment) {
    assert(allocated_encoder_argbuf_size_ && "otherwise invalid call");
    std::size_t adjustment = align_forward_adjustment((void *)*allocated_encoder_argbuf_size_, alignment);
    auto aligned = *allocated_encoder_argbuf_size_ + adjustment;
    *allocated_encoder_argbuf_size_ = aligned + size;
    return aligned;
  }

  template <PipelineStage stage, PipelineKind kind>
  void
  UploadShaderStageResourceBinding() {
    auto &ShaderStage = state_.ShaderStages[stage];
    const MTL_SHADER_REFLECTION *reflection = ShaderStage.CachedReflection;
    if (!reflection) {
      return;
    }

    if (reflection->NumConstantBuffers) {
      if (ShaderStage.ConstantBuffers.any_dirty_masked(reflection->ConstantBufferSlotMask)) {
        auto ConstantBufferCount = reflection->NumConstantBuffers;
        auto offset = PreAllocateArgumentBuffer(ConstantBufferCount << 3, 32);
        EmitST([=, cb = ShaderStage.CachedCBInfo](ArgumentEncodingContext &enc) {
          enc.encodeConstantBuffers<stage, kind>(reflection, cb, offset);
        });
        ShaderStage.ConstantBuffers.clear_dirty();
      }
    }

    if (reflection->NumArguments) {
      auto &UAVBindingSet = stage == PipelineStage::Compute ? state_.ComputeStageUAV.UAVs : state_.OutputMerger.UAVs;
      bool dirty_sampler =
          reflection->SamplerSlotMask != 0 && ShaderStage.Samplers.any_dirty_masked(reflection->SamplerSlotMask);
      bool dirty_srv = (reflection->SRVSlotMaskLo | reflection->SRVSlotMaskHi) != 0 &&
                       ShaderStage.SRVs.any_dirty_masked(reflection->SRVSlotMaskHi, reflection->SRVSlotMaskLo);
      bool dirty_uav = reflection->UAVSlotMask != 0 && UAVBindingSet.any_dirty_masked(reflection->UAVSlotMask);
      if (dirty_sampler || dirty_srv || dirty_uav) {
        auto ArgumentTableQwords = reflection->ArgumentTableQwords;
        auto offset = PreAllocateArgumentBuffer(ArgumentTableQwords << 3, 32);
        EmitST([=, arg = ShaderStage.CachedArgInfo](ArgumentEncodingContext &enc) {
          enc.encodeShaderResources<stage, kind>(reflection, arg, offset);
        });
        ShaderStage.Samplers.clear_dirty();
        ShaderStage.SRVs.clear_dirty();
        if (stage == PipelineStage::Pixel || stage == PipelineStage::Compute) {
          UAVBindingSet.clear_dirty();
        }
      } else if (reflection->UAVSlotMask != 0 && UAVBindingSet.any_bound_masked(reflection->UAVSlotMask)) {
        EmitST([=, arg = ShaderStage.CachedArgInfo](ArgumentEncodingContext &enc) {
          enc.trackUAVBarriers<stage>(reflection, arg);
        });
      }
    }
  }

  void
  UpdateVertexBuffer() {
    uint32_t slot_mask = state_.InputAssembler.CachedInputSlotMask;
    if (slot_mask == 0) // null or effectively empty input layout
      return;

    auto &VertexBuffers = state_.InputAssembler.VertexBuffers;
    if (!VertexBuffers.any_dirty_masked((uint64_t)slot_mask))
      return;

    uint32_t num_slots = __builtin_popcount(slot_mask);
    auto offset = PreAllocateArgumentBuffer(16 * num_slots, 32);

    if (cmdbuf_state == CommandBufferState::TessellationRenderPipelineReady) {
      EmitST([=](ArgumentEncodingContext &enc) { enc.encodeVertexBuffers<PipelineKind::Tessellation>(slot_mask, offset); });
    }
    if (cmdbuf_state == CommandBufferState::GeometryRenderPipelineReady) {
      EmitST([=](ArgumentEncodingContext &enc) { enc.encodeVertexBuffers<PipelineKind::Geometry>(slot_mask, offset); });
    }
    if (cmdbuf_state == CommandBufferState::RenderPipelineReady) {
      EmitST([=](ArgumentEncodingContext &enc) { enc.encodeVertexBuffers<PipelineKind::Ordinary>(slot_mask, offset); });
    }

    VertexBuffers.clear_dirty_mask(slot_mask);
  }

  /**
  Valid transition:
  * -> Idle
  Idle -> RenderEncoderActive
  Idle -> ComputeEncoderActive
  Idle -> (Upload|Readback)BlitEncoderActive
  RenderEncoderActive <-> RenderPipelineReady
  ComputeEncoderActive <-> ComputePipelineReady
  */
  enum class CommandBufferState {
    Idle,
    RenderEncoderActive,
    RenderPipelineReady,
    TessellationRenderPipelineReady,
    GeometryRenderPipelineReady,
    ComputeEncoderActive,
    ComputePipelineReady,
    BlitEncoderActive,
    UpdateBlitEncoderActive,
    ReadbackBlitEncoderActive
  };

#pragma region ShaderCommon

  template <PipelineStage stage, typename IShader>
  void
  SetShader(IShader *pShader, ID3D11ClassInstance *const *ppClassInstances, UINT NumClassInstances) {
    std::lock_guard<mutex_t> lock(mutex);

    auto &ShaderStage = state_.ShaderStages[stage];

    if (ShaderStage.RawShader == pShader && likely(NumClassInstances == 0)) {
      return;
    }

    if (pShader) {
      if constexpr (stage == PipelineStage::Geometry) {
        if (auto expected = com_cast<IMTLD3D11Shader>(pShader)) {
          if (ShaderStage.Shader.ptr() == expected.ptr()) {
            ShaderStage.RawShader = pShader;
            return;
          }
          ShaderStage.RawShader = pShader;
          ShaderStage.Shader = std::move(expected);
          ShaderStage.SOLayout =
              com_cast<IMTLD3D11StreamOutputLayout>(ShaderStage.Shader.ptr()).ptr();
        } else {
          D3D11_ASSERT(0 && "unexpected shader object");
        }
      } else {
        auto *expected = static_cast<IMTLD3D11Shader *>(static_cast<TShaderCommon<IShader> *>(pShader));
        ShaderStage.RawShader = pShader;
        ShaderStage.Shader = expected;
      }
      ManagedShader ms = ShaderStage.Shader ? ShaderStage.Shader->GetManagedShader() : nullptr;
      ShaderStage.CachedManagedShader = ms;
      if (ms) {
        ShaderStage.CachedReflection = &ms->reflection();
        ShaderStage.CachedCBInfo = ms->constant_buffers_info();
        ShaderStage.CachedArgInfo = ms->arguments_info();
      } else {
        ShaderStage.CachedReflection = nullptr;
        ShaderStage.CachedCBInfo = nullptr;
        ShaderStage.CachedArgInfo = nullptr;
      }
      ShaderStage.ConstantBuffers.set_dirty();
      ShaderStage.SRVs.set_dirty();
      ShaderStage.Samplers.set_dirty();
      if constexpr (stage == PipelineStage::Geometry) {
        if (state_.StreamOutput.Targets.any_bound())
          state_.StreamOutput.Targets.set_dirty();
      }
      if constexpr (stage == PipelineStage::Compute) {
        state_.ComputeStageUAV.UAVs.set_dirty();
      } else {
        state_.OutputMerger.UAVs.set_dirty();
      }
    } else {
      ShaderStage.RawShader = nullptr;
      ShaderStage.Shader = nullptr;
      ShaderStage.SOLayout = nullptr;
      ShaderStage.CachedManagedShader = nullptr;
      ShaderStage.CachedReflection = nullptr;
      ShaderStage.CachedCBInfo = nullptr;
      ShaderStage.CachedArgInfo = nullptr;
    }

    if (unlikely(NumClassInstances))
      ERR("Class instances not supported");

    if constexpr (stage == PipelineStage::Compute) {
      InvalidateComputePipeline();
    } else {
      InvalidateRenderPipeline();
    }
  }

  template <PipelineStage Type, typename IShader>
  void
  GetShader(IShader **ppShader, ID3D11ClassInstance **ppClassInstances, UINT *pNumClassInstances) {
    std::lock_guard<mutex_t> lock(mutex);

    auto &ShaderStage = state_.ShaderStages[Type];

    if (ppShader) {
      if (ShaderStage.Shader) {
        ShaderStage.Shader->QueryInterface(IID_PPV_ARGS(ppShader));
      } else {
        *ppShader = NULL;
      }
    }
    if (ppClassInstances) {
      *ppClassInstances = NULL;
    }
    if (pNumClassInstances) {
      *pNumClassInstances = 0;
    }
  }

  template <PipelineStage Stage>
  void
  SetConstantBuffer(
      UINT StartSlot, UINT NumBuffers, ID3D11Buffer *const *ppConstantBuffers, const UINT *pFirstConstant,
      const UINT *pNumConstants
  ) {
    std::lock_guard<mutex_t> lock(mutex);

    auto &ShaderStage = state_.ShaderStages[Stage];

    for (unsigned slot = StartSlot; slot < StartSlot + NumBuffers; slot++) {
      auto pConstantBuffer = ppConstantBuffers[slot - StartSlot];
      if (pConstantBuffer) {
        bool replaced = false;
        auto &entry = ShaderStage.ConstantBuffers.bind_raw(slot, pConstantBuffer, replaced);
        if (!replaced) {
          if (pFirstConstant &&
              pFirstConstant[slot - StartSlot] != entry.FirstConstant) {
            ShaderStage.ConstantBuffers.set_dirty(slot);
            entry.FirstConstant = pFirstConstant[slot - StartSlot];
            EmitST([=, offset = entry.FirstConstant
                                << 4](ArgumentEncodingContext &enc) mutable {
              enc.bindConstantBufferOffset<Stage>(slot, offset);
            });
          }
          if (pNumConstants && pNumConstants[slot - StartSlot] != entry.NumConstants) {
            ShaderStage.ConstantBuffers.set_dirty(slot);
            entry.NumConstants = pNumConstants[slot - StartSlot];
          }
          continue;
        }
        auto *res = GetResourceCommon(pConstantBuffer);
        Buffer *new_buf = res->buffer().ptr();
        if constexpr (ContextInternalState::is_immediate) {
          RetainBufferInChunk(entry.BufferPtr);
          RetainBufferInChunk(new_buf);
        }
        entry.Buffer = res;
        entry.BufferPtr = new_buf;
        entry.FirstConstant = pFirstConstant ? pFirstConstant[slot - StartSlot] : 0;
        if (pNumConstants) {
          entry.NumConstants = pNumConstants[slot - StartSlot];
        } else {
          entry.NumConstants = new_buf ? static_cast<UINT>(new_buf->length() >> 4) : 0;
        }
        if constexpr (ContextInternalState::is_immediate) {
          EmitST([slot, new_buf, offset = entry.FirstConstant << 4](ArgumentEncodingContext &enc) {
            enc.bindConstantBuffer<Stage>(slot, offset, new_buf);
          });
        } else {
          EmitST([=, buffer = res->buffer(), offset = entry.FirstConstant << 4](ArgumentEncodingContext &enc
               ) mutable { enc.bindConstantBuffer<Stage>(slot, offset, buffer.ptr()); });
        }
      } else {
        // BIND NULL
        if (ShaderStage.ConstantBuffers.test_bound(slot)) {
          if constexpr (ContextInternalState::is_immediate) {
            RetainBufferInChunk(ShaderStage.ConstantBuffers.at(slot).BufferPtr);
          }
          ShaderStage.ConstantBuffers.unbind(slot);
          EmitST([=](ArgumentEncodingContext &enc) { enc.bindConstantBuffer<Stage>(slot, 0, nullptr); });
        }
      }
    }
  }

  template <PipelineStage Stage>
  void
  GetConstantBuffer(
      UINT StartSlot, UINT NumBuffers, ID3D11Buffer **ppConstantBuffers, UINT *pFirstConstant, UINT *pNumConstants
  ) {
    std::lock_guard<mutex_t> lock(mutex);

    auto &ShaderStage = state_.ShaderStages[Stage];

    for (auto i = 0u; i < NumBuffers; i++) {
      if (ShaderStage.ConstantBuffers.test_bound(StartSlot + i)) {
        auto &cb = ShaderStage.ConstantBuffers.at(StartSlot + i);
        if (ppConstantBuffers) {
          cb.Buffer->QueryInterface(IID_PPV_ARGS(&ppConstantBuffers[i]));
        }
        if (pFirstConstant) {
          pFirstConstant[i] = cb.FirstConstant;
        }
        if (pNumConstants) {
          pNumConstants[i] = cb.NumConstants;
        }
      } else {
        if (ppConstantBuffers) {
          ppConstantBuffers[i] = nullptr;
        }
      }
    }
  }

  template <PipelineStage Stage>
  bool
  ValidateSRVHazard(D3D11ShaderResourceView *pView) {
    if (pView->hazardsFree())
      return true;

    /**
    At the moment, Graphics and Compute handles hazard tracking separately
    This might be not enough per D3D11 spec
    */

    if constexpr (Stage == PipelineStage::Compute) {
      for (const auto &[Slot, Bound] : state_.ComputeStageUAV.UAVs) {
        if (CheckOverlap(Bound.View.ptr(), pView))
          return false;
      }
      return true;
    } else {
      // RTV
      for (unsigned Slot = 0; Slot < state_.OutputMerger.NumRTVs; Slot++) {
        if (state_.OutputMerger.RTVs[Slot] && CheckOverlap(state_.OutputMerger.RTVs[Slot].ptr(), pView))
          return false;
      }

      // DSV
      if (state_.OutputMerger.DSV && CheckOverlap(state_.OutputMerger.DSV.ptr(), pView))
        return false;

      if (pView->bindFlags() & D3D11_BIND_UNORDERED_ACCESS) {
        // UAV
        for (unsigned Slot = state_.OutputMerger.NumRTVs; Slot < D3D11_SIMULTANEOUS_RENDER_TARGET_COUNT; Slot++) {
          if (state_.OutputMerger.UAVs.test_bound(Slot) &&
              CheckOverlap(state_.OutputMerger.UAVs[Slot].View.ptr(), pView)) {
            return false;
          }
        }
      } else if (pView->bindFlags() & D3D11_BIND_STREAM_OUTPUT) {
        // SO
        for (unsigned Slot = 0; Slot < 4; Slot++) {
          if (state_.StreamOutput.Targets.test_bound(Slot) &&
              CheckOverlap(state_.StreamOutput.Targets[Slot].Buffer.ptr(), pView))
            return false;
        }
      }

      return true;
    }
  }

  template <PipelineStage Stage>
  void
  SetShaderResource(UINT StartSlot, UINT NumViews, ID3D11ShaderResourceView *const *ppShaderResourceViews) {
    std::lock_guard<mutex_t> lock(mutex);

    auto &ShaderStage = state_.ShaderStages[Stage];
    if (NumViews > 1) {
      if constexpr (ContextInternalState::is_immediate) {
        struct TexSRVBatch {
          Texture *texture[4];
          uint64_t viewId[4];
          uint16_t slot[4];
          uint8_t count;
        };
        TexSRVBatch batch;
        batch.count = 0;
        auto flush_tex_batch = [&]() {
          if (batch.count == 0)
            return;
          if (batch.count == 1) {
            EmitST([slot = batch.slot[0], tex = batch.texture[0], viewId = batch.viewId[0]](
                       ArgumentEncodingContext &enc) {
              enc.bindTexture<Stage>(slot, tex, viewId);
            });
          } else {
            EmitST([batch](ArgumentEncodingContext &enc) {
              for (unsigned i = 0; i < batch.count; i++) {
                enc.bindTexture<Stage>(batch.slot[i], batch.texture[i], batch.viewId[i]);
              }
            });
          }
          batch.count = 0;
        };

        for (unsigned slot = StartSlot; slot < StartSlot + NumViews; slot++) {
          auto pView = static_cast<D3D11ShaderResourceView *>(ppShaderResourceViews[slot - StartSlot]);
          if (pView && ValidateSRVHazard<Stage>(pView)) {
            bool replaced = false;
            auto &entry = ShaderStage.SRVs.bind_raw(slot, pView, replaced, !pView->hazardsFree());
            if (!replaced)
              continue;
            if (auto *old_srv = entry.SRV.ptr()) {
              RetainBufferInChunk(old_srv->buffer_);
              RetainTextureInChunk(old_srv->texture_);
            }
            entry.SRV = pView;
            if (unlikely(pView->buffer_ != nullptr)) {
              flush_tex_batch();
              Buffer *buf = pView->buffer_;
              RetainBufferInChunk(buf);
              EmitST([slot, buf, viewId = pView->viewId(),
                    slice = pView->bufferSlice()](ArgumentEncodingContext &enc) {
                enc.bindBuffer<Stage>(slot, buf, viewId, slice);
              });
            } else {
              Texture *tex = pView->texture_;
              RetainTextureInChunk(tex);
              batch.texture[batch.count] = tex;
              batch.viewId[batch.count] = pView->viewId();
              batch.slot[batch.count] = static_cast<uint16_t>(slot);
              if (++batch.count == 4)
                flush_tex_batch();
            }
          } else {
            // BIND NULL
            if (ShaderStage.SRVs.test_bound(slot)) {
              if (auto *old_srv = ShaderStage.SRVs.at(slot).SRV.ptr()) {
                RetainBufferInChunk(old_srv->buffer_);
                RetainTextureInChunk(old_srv->texture_);
              }
              ShaderStage.SRVs.unbind(slot);
              flush_tex_batch();
              EmitST([slot](ArgumentEncodingContext &enc) {
                enc.bindBuffer<Stage>(slot, nullptr, 0, {});
              });
            }
          }
        }
        flush_tex_batch();
        return;
      }

      struct TextureSRVBind {
        Rc<Texture> texture;
        uint64_t viewId;
        uint16_t slot;
      };
      struct RawTextureSRVBind {
        Texture *texture;
        uint64_t viewId;
        uint16_t slot;
      };
      RawTextureSRVBind tex_batch[8];
      unsigned tex_count = 0;
      auto flush_tex_batch = [&]() {
        if (tex_count == 0)
          return;
        if (tex_count == 1) {
          EmitST([slot = tex_batch[0].slot, texture = Rc<Texture>(tex_batch[0].texture),
                  viewId = tex_batch[0].viewId](ArgumentEncodingContext &enc) mutable {
            enc.bindTexture<Stage>(slot, texture.ptr(), viewId);
          });
        } else {
          auto items = AllocateCommandDataUninitialized<TextureSRVBind>(tex_count);
          for (unsigned i = 0; i < tex_count; i++) {
            new (&items[i]) TextureSRVBind{tex_batch[i].texture, tex_batch[i].viewId, tex_batch[i].slot};
          }
          EmitST([items = std::move(items)](ArgumentEncodingContext &enc) mutable {
            for (auto &item : items.span()) {
              enc.bindTexture<Stage>(item.slot, item.texture.ptr(), item.viewId);
            }
          });
        }
        tex_count = 0;
      };

      for (unsigned slot = StartSlot; slot < StartSlot + NumViews; slot++) {
        auto pView = static_cast<D3D11ShaderResourceView *>(ppShaderResourceViews[slot - StartSlot]);
        if (pView && ValidateSRVHazard<Stage>(pView)) {
          bool replaced = false;
          auto &entry = ShaderStage.SRVs.bind_raw(slot, pView, replaced, !pView->hazardsFree());
          if (!replaced)
            continue;
          entry.SRV = pView;
          if (unlikely(pView->buffer_ != nullptr)) {
            flush_tex_batch();
            EmitST([=, buffer = Rc<Buffer>(pView->buffer_), viewId = pView->viewId(),
                  slice = pView->bufferSlice()](ArgumentEncodingContext &enc) mutable {
              enc.bindBuffer<Stage>(slot, buffer.ptr(), viewId, slice);
            });
          } else {
            tex_batch[tex_count].texture = pView->texture_;
            tex_batch[tex_count].viewId = pView->viewId();
            tex_batch[tex_count].slot = static_cast<uint16_t>(slot);
            if (++tex_count == 8)
              flush_tex_batch();
          }
        } else {
          // BIND NULL
          if (ShaderStage.SRVs.unbind(slot)) {
            flush_tex_batch();
            EmitST([=](ArgumentEncodingContext& enc) {
              enc.bindBuffer<Stage>(slot, nullptr, 0, {});
            });
          }
        }
      }
      flush_tex_batch();
      return;
    }

    for (unsigned slot = StartSlot; slot < StartSlot + NumViews; slot++) {
      auto pView = static_cast<D3D11ShaderResourceView *>(ppShaderResourceViews[slot - StartSlot]);
      if (pView && ValidateSRVHazard<Stage>(pView)) {
        bool replaced = false;
        auto &entry = ShaderStage.SRVs.bind_raw(slot, pView, replaced, !pView->hazardsFree());
        if (!replaced)
          continue;
        if constexpr (ContextInternalState::is_immediate) {
          if (auto *old_srv = entry.SRV.ptr()) {
            RetainBufferInChunk(old_srv->buffer_);
            RetainTextureInChunk(old_srv->texture_);
          }
          entry.SRV = pView;
          if (unlikely(pView->buffer_ != nullptr)) {
            Buffer *buf = pView->buffer_;
            RetainBufferInChunk(buf);
            EmitST([slot, buf, viewId = pView->viewId(),
                  slice = pView->bufferSlice()](ArgumentEncodingContext &enc) {
              enc.bindBuffer<Stage>(slot, buf, viewId, slice);
            });
          } else {
            Texture *tex = pView->texture_;
            RetainTextureInChunk(tex);
            EmitST([slot, tex, viewId = pView->viewId()](ArgumentEncodingContext &enc) {
              enc.bindTexture<Stage>(slot, tex, viewId);
            });
          }
        } else {
          entry.SRV = pView;
          if (unlikely(pView->buffer_ != nullptr)) {
            EmitST([=, buffer = Rc<Buffer>(pView->buffer_), viewId = pView->viewId(),
                  slice = pView->bufferSlice()](ArgumentEncodingContext &enc) mutable {
              enc.bindBuffer<Stage>(slot, buffer.ptr(), viewId, slice);
            });
          } else {
            EmitST([=, texture = Rc<Texture>(pView->texture_), viewId = pView->viewId()](ArgumentEncodingContext &enc) mutable {
              enc.bindTexture<Stage>(slot, texture.ptr(), viewId);
            });
          }
        }
      } else {
        // BIND NULL
        if (ShaderStage.SRVs.test_bound(slot)) {
          if constexpr (ContextInternalState::is_immediate) {
            if (auto *old_srv = ShaderStage.SRVs.at(slot).SRV.ptr()) {
              RetainBufferInChunk(old_srv->buffer_);
              RetainTextureInChunk(old_srv->texture_);
            }
          }
          ShaderStage.SRVs.unbind(slot);
          EmitST([=](ArgumentEncodingContext& enc) {
            enc.bindBuffer<Stage>(slot, nullptr, 0, {});
          });
        }
      }
    }
  }

  template <PipelineStage Stage>
  void
  GetShaderResource(UINT StartSlot, UINT NumViews, ID3D11ShaderResourceView **ppShaderResourceViews) {
    std::lock_guard<mutex_t> lock(mutex);

    auto &ShaderStage = state_.ShaderStages[Stage];

    if (!ppShaderResourceViews)
      return;
    for (auto i = 0u; i < NumViews; i++) {
      if (ShaderStage.SRVs.test_bound(StartSlot + i)) {
        ShaderStage.SRVs[StartSlot + i].SRV->QueryInterface(IID_PPV_ARGS(&ppShaderResourceViews[i]));
      } else {
        ppShaderResourceViews[i] = nullptr;
      }
    }
  }

  template <PipelineStage Stage>
  void
  SetSamplers(UINT StartSlot, UINT NumSamplers, ID3D11SamplerState *const *ppSamplers) {
    std::lock_guard<mutex_t> lock(mutex);

    auto &ShaderStage = state_.ShaderStages[Stage];
    for (unsigned Slot = StartSlot; Slot < StartSlot + NumSamplers; Slot++) {
      auto pSampler = static_cast<D3D11SamplerState *>(ppSamplers[Slot - StartSlot]);
      if (pSampler) {
        bool replaced = false;
        auto &entry = ShaderStage.Samplers.bind_raw(Slot, pSampler, replaced);
        if (!replaced)
          continue;
        if constexpr (ContextInternalState::is_immediate) {
          if (entry.Sampler)
            RetainSamplerInChunk(entry.Sampler->samplerRef().ptr());
          Sampler *new_samp = pSampler->samplerRef().ptr();
          RetainSamplerInChunk(new_samp);
          entry.Sampler = pSampler;
          EmitST([Slot, new_samp](ArgumentEncodingContext &enc) {
            enc.bindSampler<Stage>(Slot, new_samp);
          });
        } else {
          entry.Sampler = pSampler;
          EmitST([=, sampler = pSampler->samplerRef()](ArgumentEncodingContext &enc) mutable {
            enc.bindSampler<Stage>(Slot, sampler.ptr());
          });
        }
      } else {
        // BIND NULL
        if (ShaderStage.Samplers.test_bound(Slot)) {
          if constexpr (ContextInternalState::is_immediate) {
            if (auto *old_samp = ShaderStage.Samplers.at(Slot).Sampler)
              RetainSamplerInChunk(old_samp->samplerRef().ptr());
          }
          ShaderStage.Samplers.unbind(Slot);
          EmitST([=](ArgumentEncodingContext& enc) {
            enc.bindSampler<Stage>(Slot, nullptr);
          });
        }
      }
    }
  }

  template <PipelineStage Stage>
  void
  GetSamplers(UINT StartSlot, UINT NumSamplers, ID3D11SamplerState **ppSamplers) {
    std::lock_guard<mutex_t> lock(mutex);

    auto &ShaderStage = state_.ShaderStages[Stage];
    if (ppSamplers) {
      for (unsigned Slot = StartSlot; Slot < StartSlot + NumSamplers; Slot++) {
        if (ShaderStage.Samplers.test_bound(Slot)) {
          ShaderStage.Samplers[Slot].Sampler->QueryInterface(IID_PPV_ARGS(&ppSamplers[Slot - StartSlot]));
        } else {
          ppSamplers[Slot - StartSlot] = nullptr;
        }
      }
    }
  }

  void
  UpdateUAVCounter(D3D11UnorderedAccessView *uav, uint32_t value) {
    if (!uav->hasCounter())
      return;
    EmitST([counter = uav->counter(), value](ArgumentEncodingContext &enc) {
      if (!counter.ptr())
        return;
      enc.queue().counter_pool.updateCounter(counter, value);
    });
  }

#pragma endregion

#pragma region InputAssembler

  bool
  ValidateIAHazard(D3D11ResourceCommon *pBuffer) {
    if (pBuffer->hazardsFree())
      return true;

    /**
    At the moment, Graphics and Compute handles hazard tracking separately
    This might be not enough per D3D11 spec

    RTV and DSV unchecked because they can't be buffer
    */

    if (pBuffer->bindFlags() & D3D11_BIND_UNORDERED_ACCESS) {
      // UAV
      for (unsigned Slot = state_.OutputMerger.MinUAVBinding; Slot < state_.OutputMerger.MaxUAVBinding; Slot++) {
        if (state_.OutputMerger.UAVs.test_bound(Slot) &&
            CheckOverlap(state_.OutputMerger.UAVs[Slot].View.ptr(), pBuffer)) {
          return false;
        }
      }
    } else if (pBuffer->bindFlags() & D3D11_BIND_STREAM_OUTPUT) {
      // SO
      for (unsigned Slot = 0; Slot < 4; Slot++) {
        if (state_.StreamOutput.Targets.test_bound(Slot) &&
            CheckOverlap(state_.StreamOutput.Targets[Slot].Buffer.ptr(), pBuffer))
          return false;
      }
    }

    return true;
  }

  void
  SetVertexBuffers(
      UINT StartSlot, UINT NumBuffers, ID3D11Buffer *const *ppVertexBuffers, const UINT *pStrides, const UINT *pOffsets
  ) {
    std::lock_guard<mutex_t> lock(mutex);

    auto &VertexBuffers = state_.InputAssembler.VertexBuffers;
    for (unsigned slot = StartSlot; slot < StartSlot + NumBuffers; slot++) {
      auto pVertexBuffer = GetResourceCommon(ppVertexBuffers[slot - StartSlot]);
      if (pVertexBuffer && (pVertexBuffer->bindFlags() & D3D11_BIND_VERTEX_BUFFER) && ValidateIAHazard(pVertexBuffer)) {
        bool replaced = false;
        auto &entry = VertexBuffers.bind_raw(slot, pVertexBuffer, replaced, !pVertexBuffer->hazardsFree());
        if (!replaced) {
          bool changed = false;
          if (pStrides && pStrides[slot - StartSlot] != entry.Stride) {
            VertexBuffers.set_dirty(slot);
            entry.Stride = pStrides[slot - StartSlot];
            changed = true;
          }
          if (pOffsets && pOffsets[slot - StartSlot] != entry.Offset) {
            VertexBuffers.set_dirty(slot);
            entry.Offset = pOffsets[slot - StartSlot];
            changed = true;
          }
          if (changed) {
            EmitST([=, offset = entry.Offset,
                  stride = entry.Stride](ArgumentEncodingContext &enc) mutable {
              enc.bindVertexBufferOffset(slot, offset, stride);
            });
          }
          continue;
        }
        if (pStrides) {
          entry.Stride = pStrides[slot - StartSlot];
        } else {
          ERR("SetVertexBuffers: stride is null");
          entry.Stride = 0;
        }
        if (pOffsets) {
          entry.Offset = pOffsets[slot - StartSlot];
        } else {
          ERR("SetVertexBuffers: offset is null");
          entry.Offset = 0;
        }
        Buffer *new_buf = pVertexBuffer->buffer().ptr();
        if constexpr (ContextInternalState::is_immediate) {
          RetainBufferInChunk(entry.BufferPtr);
          RetainBufferInChunk(new_buf);
        }
        entry.Buffer = pVertexBuffer;
        entry.BufferPtr = new_buf;
        if constexpr (ContextInternalState::is_immediate) {
          EmitST([slot, new_buf, offset = entry.Offset, stride = entry.Stride](ArgumentEncodingContext &enc) {
            enc.bindVertexBuffer(slot, offset, stride, new_buf);
          });
        } else {
          EmitST([=, buffer = pVertexBuffer->buffer(), offset = entry.Offset,
                  stride = entry.Stride](ArgumentEncodingContext &enc) mutable {
            enc.bindVertexBuffer(slot, offset, stride, buffer.ptr());
          });
        }
      } else {
        if (VertexBuffers.test_bound(slot)) {
          if constexpr (ContextInternalState::is_immediate) {
            RetainBufferInChunk(VertexBuffers.at(slot).BufferPtr);
          }
          VertexBuffers.unbind(slot);
          EmitST([=](ArgumentEncodingContext& enc) {
            enc.bindVertexBuffer(slot, 0, 0, nullptr);
          });
        }
      }
    }
  }

  void
  GetVertexBuffers(UINT StartSlot, UINT NumBuffers, ID3D11Buffer **ppVertexBuffers, UINT *pStrides, UINT *pOffsets) {
    std::lock_guard<mutex_t> lock(mutex);

    auto &VertexBuffers = state_.InputAssembler.VertexBuffers;
    for (unsigned i = 0; i < NumBuffers; i++) {
      if (!VertexBuffers.test_bound(i + StartSlot)) {
        if (ppVertexBuffers != NULL)
          ppVertexBuffers[i] = nullptr;
        if (pStrides != NULL)
          pStrides[i] = 0;
        if (pOffsets != NULL)
          pOffsets[i] = 0;
        continue;
      }
      auto &VertexBuffer = state_.InputAssembler.VertexBuffers[i + StartSlot];
      if (ppVertexBuffers != NULL) {
        VertexBuffer.Buffer->QueryInterface(IID_PPV_ARGS(&ppVertexBuffers[i]));
      }
      if (pStrides != NULL)
        pStrides[i] = VertexBuffer.Stride;
      if (pOffsets != NULL)
        pOffsets[i] = VertexBuffer.Offset;
    }
  }
#pragma endregion

#pragma region CopyResource

  void
  CopyBuffer(
      ID3D11Buffer *pDstResource, uint32_t DstSubresource, uint32_t DstX, uint32_t DstY, uint32_t DstZ,
      ID3D11Buffer *pSrcResource, uint32_t SrcSubresource, const D3D11_BOX *pSrcBox
  ) {
    D3D11_BUFFER_DESC dst_desc;
    D3D11_BUFFER_DESC src_desc;
    pDstResource->GetDesc(&dst_desc);
    pSrcResource->GetDesc(&src_desc);
    D3D11_ASSERT(SrcSubresource == 0);
    D3D11_ASSERT(DstSubresource == 0);
    D3D11_BOX SrcBox;
    if (pSrcBox) {
      SrcBox = *pSrcBox;
    } else {
      SrcBox.left = 0;
      SrcBox.right = src_desc.ByteWidth;
    }
    if (SrcBox.right <= SrcBox.left)
      return;
    if (auto staging_dst = GetStagingResource(pDstResource, DstSubresource)) {
      if (auto staging_src = GetStagingResource(pSrcResource, SrcSubresource)) {
        SwitchToBlitEncoder(CommandBufferState::BlitEncoderActive);
        UseCopyDestination(staging_dst);
        UseCopySource(staging_src);
        EmitOP([dst_ = std::move(staging_dst), src_ = std::move(staging_src), DstX,
                SrcX = SrcBox.left, Size = SrcBox.right - SrcBox.left](ArgumentEncodingContext& enc) {
          auto [src, src_offset] = enc.access(src_->buffer(), SrcX, Size, ResourceAccess::Read);
          auto [dst, dst_offset] = enc.access(dst_->buffer(), DstX, Size, ResourceAccess::Write);
          auto &cmd = enc.encodeBlitCommand<wmtcmd_blit_copy_from_buffer_to_buffer>();
          cmd.type = WMTBlitCommandCopyFromBufferToBuffer;
          cmd.copy_length = Size;
          cmd.src = src->buffer();
          cmd.src_offset = SrcX + src_offset;
          cmd.dst = dst->buffer();
          cmd.dst_offset = DstX + dst_offset;
        });
        promote_flush = true;
      } else if (auto src = GetResourceCommon(pSrcResource)) {
        // copy from device to staging
        SwitchToBlitEncoder(CommandBufferState::ReadbackBlitEncoderActive);
        UseCopyDestination(staging_dst);
        EmitOP([src_ = src->buffer(), dst_ = std::move(staging_dst), DstX, SrcBox](ArgumentEncodingContext &enc) {
          auto [src, src_offset] = enc.access(src_, SrcBox.left, SrcBox.right - SrcBox.left, ResourceAccess::Read);
          auto [dst, dst_offset] = enc.access(dst_->buffer(), DstX, SrcBox.right - SrcBox.left, ResourceAccess::Write);
          auto &cmd = enc.encodeBlitCommand<wmtcmd_blit_copy_from_buffer_to_buffer>();
          cmd.type = WMTBlitCommandCopyFromBufferToBuffer;
          cmd.copy_length = SrcBox.right - SrcBox.left;
          cmd.src = src->buffer();;
          cmd.src_offset = SrcBox.left + src_offset;
          cmd.dst = dst->buffer();
          cmd.dst_offset = DstX + dst_offset;
        });
        promote_flush = true;
      } else {
        UNREACHABLE
      }
    } else if (auto dst = GetResourceCommon(pDstResource)) {
      if (auto staging_src = GetStagingResource(pSrcResource, SrcSubresource)) {
        SwitchToBlitEncoder(CommandBufferState::UpdateBlitEncoderActive);
        UseCopySource(staging_src);
        EmitOP([dst_ = dst->buffer(), src_ = std::move(staging_src), DstX, SrcBox](ArgumentEncodingContext &enc) {
          auto [src, src_offset] = enc.access(src_->buffer(), SrcBox.left, SrcBox.right - SrcBox.left, ResourceAccess::Read);
          auto [dst, dst_offset] = enc.access(dst_, DstX, SrcBox.right - SrcBox.left, ResourceAccess::Write);
          auto &cmd = enc.encodeBlitCommand<wmtcmd_blit_copy_from_buffer_to_buffer>();
          cmd.type = WMTBlitCommandCopyFromBufferToBuffer;
          cmd.copy_length = SrcBox.right - SrcBox.left;
          cmd.src = src->buffer();
          cmd.src_offset = SrcBox.left + src_offset;
          cmd.dst = dst->buffer();;
          cmd.dst_offset = DstX + dst_offset;
        });
      } else if (auto src = GetResourceCommon(pSrcResource)) {
        // on-device copy
        const uint32_t size = SrcBox.right - SrcBox.left;
        if (CanCopyBufferInComputeEncoder(
                dst_desc, src_desc, dst->buffer().ptr(), src->buffer().ptr(), DstX, SrcBox.left, size
            )) {
          const bool same_buffer = (dst->buffer().ptr() == src->buffer().ptr());
          DirtyComputeBufferBindings(dst->buffer().ptr(), dst_desc.BindFlags);
          EmitOP([dst_ = dst->buffer(), src_ = src->buffer(), DstX, SrcX = SrcBox.left, size,
                  same_buffer](ArgumentEncodingContext &enc) {
            BufferAllocation *src_alloc;
            BufferAllocation *dst_alloc;
            uint64_t src_offset;
            uint64_t dst_offset;
            if (same_buffer) {
              std::tie(dst_alloc, dst_offset) = enc.access(dst_, 0, 0, ResourceAccess::ReadWrite);
              src_alloc = dst_alloc;
              src_offset = dst_offset;
            } else {
              std::tie(src_alloc, src_offset) = enc.access(src_, SrcX, size, ResourceAccess::Read);
              std::tie(dst_alloc, dst_offset) = enc.access(dst_, DstX, size, ResourceAccess::Write);
            }
            const bool overlap_override = unlikely(enc.intrapassBarrierControl() != 0);
            if (overlap_override)
              enc.emitComputeMemoryBarrier();
            else
              enc.resolveComputePassBarrier();
            enc.emulated_cmd.CopyBufferUint(
                dst_alloc->buffer(), DstX + dst_offset,
                src_alloc->buffer(), SrcX + src_offset,
                size >> 2
            );
            if (overlap_override)
              enc.emitComputeMemoryBarrier();
          });
          InvalidateComputePipeline();
        } else {
          SwitchToBlitEncoder(CommandBufferState::BlitEncoderActive);
          EmitOP([dst_ = dst->buffer(), src_ = src->buffer(), DstX,
                                 SrcBox](ArgumentEncodingContext& enc) {
            auto [src, src_offset] = enc.access(src_, SrcBox.left, SrcBox.right - SrcBox.left, ResourceAccess::Read);
            auto [dst, dst_offset] = enc.access(dst_, DstX, SrcBox.right - SrcBox.left, ResourceAccess::Write);
            auto &cmd = enc.encodeBlitCommand<wmtcmd_blit_copy_from_buffer_to_buffer>();
            cmd.type = WMTBlitCommandCopyFromBufferToBuffer;
            cmd.copy_length = SrcBox.right - SrcBox.left;
            cmd.src = src->buffer();;
            cmd.src_offset = SrcBox.left + src_offset;
            cmd.dst = dst->buffer();;
            cmd.dst_offset = DstX + dst_offset;
          });
        }
      } else {
        UNREACHABLE
      }
    } else {
      UNREACHABLE
    }
  }

  void
  CopyTexture(TextureCopyCommand &&cmd) {
    if (cmd.Invalid)
      return;
    if ((cmd.SrcFormat.Flag & MTL_DXGI_FORMAT_BC) != (cmd.DstFormat.Flag & MTL_DXGI_FORMAT_BC)) {
      /* Reinterpreting copies between BC blocks and same-footprint uint
       * texels rely on the raw block bytes.  Under BC emulation those exist
       * only on the staging side (staging keeps the D3D block layout); the
       * helpers below handle each combination and reject the ones whose
       * blocks live in a decompressed stand-in texture. */
      if (cmd.SrcFormat.Flag & MTL_DXGI_FORMAT_BC) {
        return CopyTextureFromCompressed(std::move(cmd));
      } else {
        return CopyTextureToCompressed(std::move(cmd));
      }
    }
    return CopyTextureBitcast(std::move(cmd));
  }

  /*
   * Decompress BC blocks held in a CPU-visible staging resource into (a
   * region of) the uncompressed stand-in texture of an emulated-BC resource.
   * `block_x`/`block_y` locate the first block in the staging layout,
   * `block_bytes` is the byte size of one block there (the staging format's
   * BytesPerTexel), and `size` is the destination region in texels.
   *
   * The read of the staging memory and the upload-buffer fill happen at
   * ENCODE time, not record time: a deferred context's list must sample the
   * staging contents as of ExecuteCommandList (the app may fill the staging
   * resource on the immediate context after recording the copy), and encode
   * replay resolves the buffer to the allocation current at this point of
   * the command stream on both context kinds.
   */
  void
  EmitDecompressedUpload(
      Rc<StagingResource> &&staging_src, Rc<Texture> &&dst, TextureCopyCommand &&cmd, WMTPixelFormat bc_format,
      uint32_t block_x, uint32_t block_y, uint32_t block_bytes, WMTSize size
  ) {
    SwitchToBlitEncoder(CommandBufferState::UpdateBlitEncoderActive);
    UseCopySource(staging_src);
    EmitOP([staging = std::move(staging_src), dst_ = std::move(dst), cmd = std::move(cmd), bc_format, block_x,
            block_y, block_bytes, size](ArgumentEncodingContext &enc) {
      uint32_t texel_size = BCEmulatedTexelSize(bc_format);
      uint32_t bytes_per_row = size.width * texel_size;
      uint32_t bytes_per_image = bytes_per_row * size.height;
      auto [src, src_sub_offset] = enc.access(staging->buffer(), 0, staging->length, ResourceAccess::Read);
      auto [upload, upload_offset, upload_mapped] = enc.queue().AllocateStagingBuffer((uint64_t)bytes_per_image * size.depth, 16);
      const uint8_t *src_cpu = reinterpret_cast<const uint8_t *>(src->mappedMemory(0)) + src_sub_offset;
      auto scratch = std::unique_ptr<uint8_t[]>(new uint8_t[bytes_per_image]);
      for (uint32_t z = 0; z < size.depth; z++) {
        const uint8_t *slice = src_cpu + (cmd.SrcOrigin.z + z) * staging->bytesPerImage +
                               block_y * staging->bytesPerRow + block_x * block_bytes;
        DecompressBC(
            bc_format, slice, staging->bytesPerRow, staging->bytesPerRow - block_x * (size_t)block_bytes,
            scratch.get(), bytes_per_row, size.width, size.height
        );
        if (upload_mapped)
          memcpy((char *)upload_mapped + z * (uint64_t)bytes_per_image, scratch.get(), bytes_per_image);
        else
          upload.updateContents(upload_offset + z * (uint64_t)bytes_per_image, scratch.get(), bytes_per_image);
      }
      auto dst_tex = enc.access(dst_, cmd.Dst.MipLevel, cmd.Dst.ArraySlice, ResourceAccess::Write);
      auto &cmd_cptex = enc.encodeBlitCommand<wmtcmd_blit_copy_from_buffer_to_texture>();
      cmd_cptex.type = WMTBlitCommandCopyFromBufferToTexture;
      cmd_cptex.src = upload;
      cmd_cptex.src_offset = upload_offset;
      cmd_cptex.bytes_per_row = bytes_per_row;
      cmd_cptex.bytes_per_image = bytes_per_image;
      cmd_cptex.size = size;
      cmd_cptex.dst = dst_tex;
      cmd_cptex.slice = cmd.Dst.ArraySlice;
      cmd_cptex.level = cmd.Dst.MipLevel;
      cmd_cptex.origin = cmd.DstOrigin;
    });
  }

  void
  CopyTextureBitcast(TextureCopyCommand &&cmd) {
    if (auto staging_dst = GetStagingResource(cmd.pDst, cmd.DstSubresource)) {
      if (auto staging_src = GetStagingResource(cmd.pSrc, cmd.SrcSubresource)) {
        SwitchToBlitEncoder(CommandBufferState::BlitEncoderActive);
        UseCopyDestination(staging_dst);
        UseCopySource(staging_src);
        EmitOP([dst_ = std::move(staging_dst), src_ = std::move(staging_src),
                cmd = std::move(cmd)](ArgumentEncodingContext &enc) {
          auto [src, src_sub_offset] = enc.access(src_->buffer(), 0, src_->length, ResourceAccess::Read);
          auto [dst, dst_sub_offset] = enc.access(dst_->buffer(), 0, dst_->length, ResourceAccess::Write);
          if (cmd.SrcFormat.Flag & MTL_DXGI_FORMAT_BC) {
            /* both sides hold the D3D block layout (also under emulation);
             * copy rows of blocks */
            uint32_t src_block_x = cmd.SrcOrigin.x >> 2, src_block_y = cmd.SrcOrigin.y >> 2;
            uint32_t dst_block_x = cmd.DstOrigin.x >> 2, dst_block_y = cmd.DstOrigin.y >> 2;
            uint32_t block_w = (cmd.SrcSize.width + 3) >> 2, block_h = (cmd.SrcSize.height + 3) >> 2;
            for (unsigned offset_z = 0; offset_z < cmd.SrcSize.depth; offset_z++) {
              for (unsigned block_row = 0; block_row < block_h; block_row++) {
                auto src_offset = (cmd.SrcOrigin.z + offset_z) * src_->bytesPerImage +
                                  (src_block_y + block_row) * src_->bytesPerRow +
                                  src_block_x * cmd.SrcFormat.BytesPerTexel;
                auto dst_offset = (cmd.DstOrigin.z + offset_z) * dst_->bytesPerImage +
                                  (dst_block_y + block_row) * dst_->bytesPerRow +
                                  dst_block_x * cmd.DstFormat.BytesPerTexel;
                auto &cmdcp = enc.encodeBlitCommand<wmtcmd_blit_copy_from_buffer_to_buffer>();
                cmdcp.type = WMTBlitCommandCopyFromBufferToBuffer;
                cmdcp.copy_length = block_w * cmd.DstFormat.BytesPerTexel;
                cmdcp.src = src->buffer();
                cmdcp.src_offset = src_sub_offset + src_offset;
                cmdcp.dst = dst->buffer();
                cmdcp.dst_offset = dst_sub_offset + dst_offset;
              }
            }
            return;
          }
          for (unsigned offset_z = 0; offset_z < cmd.SrcSize.depth; offset_z++) {
            for (unsigned offset_y = 0; offset_y < cmd.SrcSize.height; offset_y++) {
              auto src_offset = (cmd.SrcOrigin.z + offset_z) * src_->bytesPerImage +
                                (cmd.SrcOrigin.y + offset_y) * src_->bytesPerRow +
                                cmd.SrcOrigin.x * cmd.SrcFormat.BytesPerTexel;
              auto dst_offset = (cmd.DstOrigin.z + offset_z) * dst_->bytesPerImage +
                                (cmd.DstOrigin.y + offset_y) * dst_->bytesPerRow +
                                cmd.DstOrigin.x * cmd.DstFormat.BytesPerTexel;
              auto &cmdcp = enc.encodeBlitCommand<wmtcmd_blit_copy_from_buffer_to_buffer>();
              cmdcp.type = WMTBlitCommandCopyFromBufferToBuffer;
              cmdcp.copy_length = cmd.SrcSize.width * cmd.DstFormat.BytesPerTexel;
              cmdcp.src = src->buffer();
              cmdcp.src_offset = src_sub_offset + src_offset;
              cmdcp.dst = dst->buffer();
              cmdcp.dst_offset = dst_sub_offset + dst_offset;
            }
          }
        });
        promote_flush = true;
      } else if (auto src = GetTexture(cmd.pSrc)) {
        if (cmd.DstFormat.Flag & MTL_DXGI_FORMAT_EMULATED_LINEAR_DEPTH_STENCIL) {
          InvalidateCurrentPass(true);
          UseCopyDestination(staging_dst);
          EmitOP([src_ = std::move(src), dst_ = std::move(staging_dst),
                  cmd = std::move(cmd)](ArgumentEncodingContext &enc) {
            enc.blit_depth_stencil_cmd.copyFromTexture(
                src_, cmd.Src.MipLevel, cmd.Src.ArraySlice, dst_->buffer(), 0, dst_->length, dst_->bytesPerRow,
                dst_->bytesPerImage, cmd.DstFormat.Flag & MTL_DXGI_FORMAT_EMULATED_D24
            );
          });
          promote_flush = true;
          return;
        }
        if (cmd.SrcFormat.Flag & MTL_DXGI_FORMAT_EMULATED_BC) {
          /* would need re-compression: the staging side is BC blocks, the
           * texture is the uncompressed stand-in */
          ERR("CopyTexture: BC readback (default->staging) is not supported under BC emulation (dxgi=",
              cmd.Src.Format, ")");
          return;
        }
        SwitchToBlitEncoder(CommandBufferState::ReadbackBlitEncoderActive);
        UseCopyDestination(staging_dst);
        EmitOP([src_ = std::move(src), dst_ = std::move(staging_dst),
              cmd = std::move(cmd)](ArgumentEncodingContext &enc) {
          auto src = enc.access(src_, cmd.Src.MipLevel, cmd.Src.ArraySlice, ResourceAccess::Read);
          auto [dst, dst_offset] = enc.access(dst_->buffer(), 0, dst_->length, ResourceAccess::Write);
          auto offset = cmd.DstOrigin.z * dst_->bytesPerImage + cmd.DstOrigin.y * dst_->bytesPerRow +
                        cmd.DstOrigin.x * cmd.DstFormat.BytesPerTexel;
          auto &cmd_cpbuf = enc.encodeBlitCommand<wmtcmd_blit_copy_from_texture_to_buffer>();
          cmd_cpbuf.type = WMTBlitCommandCopyFromTextureToBuffer;
          cmd_cpbuf.src = src;
          cmd_cpbuf.slice = cmd.Src.ArraySlice;
          cmd_cpbuf.level = cmd.Src.MipLevel;
          cmd_cpbuf.origin = cmd.SrcOrigin;
          cmd_cpbuf.size = cmd.SrcSize;
          cmd_cpbuf.dst = dst->buffer();
          cmd_cpbuf.offset = offset + dst_offset;
          cmd_cpbuf.bytes_per_row = dst_->bytesPerRow;
          cmd_cpbuf.bytes_per_image = dst_->bytesPerImage;
        });
        promote_flush = true;
      } else {
        UNREACHABLE
      }
    } else if (auto dst = GetTexture(cmd.pDst)) {
      if (auto staging_src = GetStagingResource(cmd.pSrc, cmd.SrcSubresource)) {
        if (cmd.SrcFormat.Flag & MTL_DXGI_FORMAT_EMULATED_LINEAR_DEPTH_STENCIL) {
          InvalidateCurrentPass(true);
          UseCopySource(staging_src);
          EmitOP([dst_ = std::move(dst), src_ = std::move(staging_src),
                  cmd = std::move(cmd)](ArgumentEncodingContext &enc) {
            enc.blit_depth_stencil_cmd.copyFromBuffer(
                src_->buffer(), 0, src_->length, src_->bytesPerRow, src_->bytesPerImage, dst_, cmd.Dst.MipLevel,
                cmd.Dst.ArraySlice, cmd.SrcFormat.Flag & MTL_DXGI_FORMAT_EMULATED_D24
            );
          });
          return;
        }
        if (cmd.SrcFormat.Flag & MTL_DXGI_FORMAT_EMULATED_BC) {
          /* the staging side holds BC blocks; decompress into an upload
           * buffer (at encode time -- see EmitDecompressedUpload) */
          auto bc_format = cmd.SrcFormat.EmulatedBC;
          uint32_t block_x = cmd.SrcOrigin.x >> 2, block_y = cmd.SrcOrigin.y >> 2;
          uint32_t block_bytes = cmd.SrcFormat.BytesPerTexel;
          auto size = cmd.SrcSize;
          EmitDecompressedUpload(
              std::move(staging_src), std::move(dst), std::move(cmd), bc_format, block_x, block_y, block_bytes,
              size
          );
          return;
        }
        // copy from staging to default
        SwitchToBlitEncoder(CommandBufferState::UpdateBlitEncoderActive);
        UseCopySource(staging_src);
        EmitOP([dst_ = std::move(dst), src_ =std::move(staging_src),
              cmd = std::move(cmd)](ArgumentEncodingContext &enc) {
          auto [src, src_offset] = enc.access(src_->buffer(), 0, src_->length, ResourceAccess::Read);
          auto dst = enc.access(dst_, cmd.Dst.MipLevel, cmd.Dst.ArraySlice, ResourceAccess::Write);
          uint32_t offset;
          if (cmd.SrcFormat.Flag & MTL_DXGI_FORMAT_BC) {
            offset = cmd.SrcOrigin.z * src_->bytesPerImage + (cmd.SrcOrigin.y >> 2) * src_->bytesPerRow +
                     (cmd.SrcOrigin.x >> 2) * cmd.SrcFormat.BytesPerTexel;
          } else {
            offset = cmd.SrcOrigin.z * src_->bytesPerImage + cmd.SrcOrigin.y * src_->bytesPerRow +
                     cmd.SrcOrigin.x * cmd.SrcFormat.BytesPerTexel;
          }
          auto &cmd_cptex = enc.encodeBlitCommand<wmtcmd_blit_copy_from_buffer_to_texture>();
          cmd_cptex.type = WMTBlitCommandCopyFromBufferToTexture;
          cmd_cptex.src = src->buffer();
          cmd_cptex.src_offset = offset + src_offset;
          cmd_cptex.bytes_per_row =  src_->bytesPerRow;
          cmd_cptex.bytes_per_image = src_->bytesPerImage;
          cmd_cptex.size = cmd.SrcSize;
          cmd_cptex.dst = dst;
          cmd_cptex.slice = cmd.Dst.ArraySlice;
          cmd_cptex.level = cmd.Dst.MipLevel;
          cmd_cptex.origin = cmd.DstOrigin;
        });
      } else if (auto src = GetTexture(cmd.pSrc)) {
        // on-device copy
        SwitchToBlitEncoder(CommandBufferState::BlitEncoderActive);
        EmitOP([dst_ = std::move(dst), src_ = std::move(src), cmd = std::move(cmd)](ArgumentEncodingContext &enc) {
          auto src_format = src_->pixelFormat();
          auto dst_format = dst_->pixelFormat();
          auto src = enc.access(src_, cmd.Src.MipLevel, cmd.Src.ArraySlice, ResourceAccess::Read);
          auto dst = enc.access(dst_, cmd.Dst.MipLevel, cmd.Dst.ArraySlice, ResourceAccess::Write);
          if (dst_format != src_format || cmd.DimensionIncompatible) {

            if ((cmd.SrcFormat.Flag & MTL_DXGI_FORMAT_EMULATED_BC) &&
                Forget_sRGB(dst_format) != Forget_sRGB(src_format)) {
              /* the textures hold texels, not block bytes: reinterpreting
               * between different BC families cannot work under emulation */
              ERR("CopyTexture: cross-format BC copy is not supported under BC emulation (src_dxgi=",
                  cmd.Src.Format, " dst_dxgi=", cmd.Dst.Format, ")");
              return;
            }

            // bitcast, using a temporary buffer
            size_t bytes_per_row, bytes_per_image, bytes_total;
            if (cmd.SrcFormat.Flag & MTL_DXGI_FORMAT_EMULATED_BC) {
              bytes_per_row = cmd.SrcSize.width * BCEmulatedTexelSize(cmd.SrcFormat.EmulatedBC);
              bytes_per_image = bytes_per_row * cmd.SrcSize.height;
            } else if (cmd.SrcFormat.Flag & MTL_DXGI_FORMAT_BC) {
              bytes_per_row = (align(cmd.SrcSize.width, 4u) >> 2) * cmd.SrcFormat.BytesPerTexel;
              bytes_per_image = bytes_per_row * (align(cmd.SrcSize.height, 4u) >> 2);
            } else {
              bytes_per_row = cmd.SrcSize.width * cmd.SrcFormat.BytesPerTexel;
              bytes_per_image = bytes_per_row * cmd.SrcSize.height;
            }
            bytes_total = bytes_per_image * cmd.SrcSize.depth;

            auto [buffer, offset] = enc.allocateTempBuffer(bytes_total, 256);
            auto &cmd_cpbuf = enc.encodeBlitCommand<wmtcmd_blit_copy_from_texture_to_buffer>();
            cmd_cpbuf.type = WMTBlitCommandCopyFromTextureToBuffer;
            cmd_cpbuf.src = src;
            cmd_cpbuf.slice = cmd.Src.ArraySlice;
            cmd_cpbuf.level = cmd.Src.MipLevel;
            cmd_cpbuf.origin = cmd.SrcOrigin;
            cmd_cpbuf.size = cmd.SrcSize;
            cmd_cpbuf.dst = buffer;
            cmd_cpbuf.offset = offset;
            cmd_cpbuf.bytes_per_row = bytes_per_row;
            cmd_cpbuf.bytes_per_image = bytes_per_image;
  
            auto &cmd_cptex = enc.encodeBlitCommand<wmtcmd_blit_copy_from_buffer_to_texture>();
            cmd_cptex.type = WMTBlitCommandCopyFromBufferToTexture;
            cmd_cptex.src = buffer;
            cmd_cptex.src_offset = offset;
            cmd_cptex.bytes_per_row = bytes_per_row;
            cmd_cptex.bytes_per_image = bytes_per_image;
            cmd_cptex.size = cmd.SrcSize;
            cmd_cptex.dst = dst;
            cmd_cptex.slice = cmd.Dst.ArraySlice;
            cmd_cptex.level = cmd.Dst.MipLevel;
            cmd_cptex.origin = cmd.DstOrigin;
            return;
          }
          auto &cmd_cptex = enc.encodeBlitCommand<wmtcmd_blit_copy_from_texture_to_texture>();
          cmd_cptex.type = WMTBlitCommandCopyFromTextureToTexture;
          cmd_cptex.src = src;
          cmd_cptex.src_slice = cmd.Src.ArraySlice;
          cmd_cptex.src_level = cmd.Src.MipLevel;
          cmd_cptex.src_origin = cmd.SrcOrigin;
          cmd_cptex.src_size = cmd.SrcSize;
          cmd_cptex.dst = dst;
          cmd_cptex.dst_slice = cmd.Dst.ArraySlice;
          cmd_cptex.dst_level = cmd.Dst.MipLevel;
          cmd_cptex.dst_origin = cmd.DstOrigin;
        });
      } else {
        UNREACHABLE
      }
    } else {
      UNREACHABLE
    }
  }

  void
  CopyTextureFromCompressed(TextureCopyCommand &&cmd) {
    /* src is block-compressed, dst the same-footprint uint format: the copy
     * reinterprets raw block bytes as uint texels, one dst texel per block
     * (legal per CopySubresourceRegion's bit-layout-compatibility rule).
     * Under BC emulation the block bytes exist only where the D3D block
     * layout is kept: in staging resources.  A default BC texture is the
     * decompressed stand-in, so it cannot serve as the block source. */
    if (auto staging_dst = GetStagingResource(cmd.pDst, cmd.DstSubresource)) {
      if (GetStagingResource(cmd.pSrc, cmd.SrcSubresource)) {
        UNIMPLEMENTED("copy texture: from compressed staging to staging");
      } else if (auto src = GetTexture(cmd.pSrc)) {
        if (cmd.SrcFormat.Flag & MTL_DXGI_FORMAT_EMULATED_BC) {
          /* the texture holds decompressed texels; recovering blocks would
           * need re-compression */
          ERR("CopyTexture: BC->uint readback is not supported under BC emulation (src_dxgi=", cmd.Src.Format,
              " dst_dxgi=", cmd.Dst.Format, ")");
          return;
        }
        /* readback: rows of blocks land as rows of uint texels */
        SwitchToBlitEncoder(CommandBufferState::ReadbackBlitEncoderActive);
        UseCopyDestination(staging_dst);
        EmitOP([src_ = std::move(src), dst_ = std::move(staging_dst),
                cmd = std::move(cmd)](ArgumentEncodingContext &enc) {
          auto src = enc.access(src_, cmd.Src.MipLevel, cmd.Src.ArraySlice, ResourceAccess::Read);
          auto [dst, dst_sub_offset] = enc.access(dst_->buffer(), 0, dst_->length, ResourceAccess::Write);
          auto offset = cmd.DstOrigin.z * dst_->bytesPerImage + cmd.DstOrigin.y * dst_->bytesPerRow +
                        cmd.DstOrigin.x * cmd.DstFormat.BytesPerTexel;
          auto &cmd_cpbuf = enc.encodeBlitCommand<wmtcmd_blit_copy_from_texture_to_buffer>();
          cmd_cpbuf.type = WMTBlitCommandCopyFromTextureToBuffer;
          cmd_cpbuf.src = src;
          cmd_cpbuf.slice = cmd.Src.ArraySlice;
          cmd_cpbuf.level = cmd.Src.MipLevel;
          cmd_cpbuf.origin = cmd.SrcOrigin;
          cmd_cpbuf.size = cmd.SrcSize;
          cmd_cpbuf.dst = dst->buffer();
          cmd_cpbuf.offset = offset + dst_sub_offset;
          cmd_cpbuf.bytes_per_row = dst_->bytesPerRow;
          cmd_cpbuf.bytes_per_image = dst_->bytesPerImage;
        });
        promote_flush = true;
      } else {
        UNREACHABLE
      }
    } else if (auto dst = GetTexture(cmd.pDst)) {
      if (auto staging_src = GetStagingResource(cmd.pSrc, cmd.SrcSubresource)) {
        /* staging blocks -> uint texture: a plain upload of the raw block
         * bytes; sound under emulation too, since staging keeps the block
         * layout and the uint destination is a real texture */
        SwitchToBlitEncoder(CommandBufferState::UpdateBlitEncoderActive);
        UseCopySource(staging_src);
        EmitOP([dst_ = std::move(dst), src_ = std::move(staging_src),
                cmd = std::move(cmd)](ArgumentEncodingContext &enc) {
          auto [src, src_sub_offset] = enc.access(src_->buffer(), 0, src_->length, ResourceAccess::Read);
          auto dst = enc.access(dst_, cmd.Dst.MipLevel, cmd.Dst.ArraySlice, ResourceAccess::Write);
          auto block_w = (align(cmd.SrcSize.width, 4u) >> 2);
          auto block_h = (align(cmd.SrcSize.height, 4u) >> 2);
          auto offset = cmd.SrcOrigin.z * src_->bytesPerImage + (cmd.SrcOrigin.y >> 2) * src_->bytesPerRow +
                        (cmd.SrcOrigin.x >> 2) * cmd.SrcFormat.BytesPerTexel;
          auto &cmd_cptex = enc.encodeBlitCommand<wmtcmd_blit_copy_from_buffer_to_texture>();
          cmd_cptex.type = WMTBlitCommandCopyFromBufferToTexture;
          cmd_cptex.src = src->buffer();
          cmd_cptex.src_offset = offset + src_sub_offset;
          cmd_cptex.bytes_per_row = src_->bytesPerRow;
          cmd_cptex.bytes_per_image = src_->bytesPerImage;
          cmd_cptex.size = {block_w, block_h, cmd.SrcSize.depth};
          cmd_cptex.dst = dst;
          cmd_cptex.slice = cmd.Dst.ArraySlice;
          cmd_cptex.level = cmd.Dst.MipLevel;
          cmd_cptex.origin = cmd.DstOrigin;
        });
      } else if (auto src = GetTexture(cmd.pSrc)) {
        if (cmd.SrcFormat.Flag & MTL_DXGI_FORMAT_EMULATED_BC) {
          ERR("CopyTexture: BC->uint reinterpret copy is not supported under BC emulation (src_dxgi=",
              cmd.Src.Format, " dst_dxgi=", cmd.Dst.Format, ")");
          return;
        }
        // on-device copy
        SwitchToBlitEncoder(CommandBufferState::BlitEncoderActive);
        EmitOP([dst_ = std::move(dst), src_ = std::move(src), cmd = std::move(cmd)](ArgumentEncodingContext &enc) {
          auto src = enc.access(src_, cmd.Src.MipLevel, cmd.Src.ArraySlice, ResourceAccess::Read);
          auto dst = enc.access(dst_, cmd.Dst.MipLevel, cmd.Dst.ArraySlice, ResourceAccess::Write);
          auto block_w = (align(cmd.SrcSize.width, 4u) >> 2);
          auto block_h = (align(cmd.SrcSize.height, 4u) >> 2);
          auto bytes_per_row = block_w * cmd.SrcFormat.BytesPerTexel;
          auto bytes_per_image = bytes_per_row * block_h;
          auto [buffer, offset] = enc.allocateTempBuffer(bytes_per_image * cmd.SrcSize.depth, 256);
          auto &cmd_cpbuf = enc.encodeBlitCommand<wmtcmd_blit_copy_from_texture_to_buffer>();
          cmd_cpbuf.type = WMTBlitCommandCopyFromTextureToBuffer;
          cmd_cpbuf.src = src;
          cmd_cpbuf.slice = cmd.Src.ArraySlice;
          cmd_cpbuf.level = cmd.Src.MipLevel;
          cmd_cpbuf.origin = cmd.SrcOrigin;
          cmd_cpbuf.size = cmd.SrcSize;
          cmd_cpbuf.dst = buffer;
          cmd_cpbuf.offset = offset;
          cmd_cpbuf.bytes_per_row = bytes_per_row;
          cmd_cpbuf.bytes_per_image = bytes_per_image;

          auto &cmd_cptex = enc.encodeBlitCommand<wmtcmd_blit_copy_from_buffer_to_texture>();
          cmd_cptex.type = WMTBlitCommandCopyFromBufferToTexture;
          cmd_cptex.src = buffer;
          cmd_cptex.src_offset = offset;
          cmd_cptex.bytes_per_row = bytes_per_row;
          cmd_cptex.bytes_per_image = bytes_per_image;
          cmd_cptex.size = {block_w, block_h, cmd.SrcSize.depth};
          cmd_cptex.dst = dst;
          cmd_cptex.slice = cmd.Dst.ArraySlice;
          cmd_cptex.level = cmd.Dst.MipLevel;
          cmd_cptex.origin = cmd.DstOrigin;
        });
      } else {
        UNREACHABLE
      }
    } else {
      UNREACHABLE
    }
  }

  void
  CopyTextureToCompressed(TextureCopyCommand &&cmd) {
    /* src is the same-footprint uint format, dst is block-compressed: the
     * uint texels ARE raw BC blocks.  Under emulation the block bytes can be
     * written wherever the D3D block layout is kept (staging) or wherever
     * they can be decompressed to (the stand-in texture); only a GPU-resident
     * uint source feeding a stand-in texture is out of reach. */
    if (auto staging_dst = GetStagingResource(cmd.pDst, cmd.DstSubresource)) {
      if (GetStagingResource(cmd.pSrc, cmd.SrcSubresource)) {
        UNIMPLEMENTED("copy texture: staging to compressed staging");
      } else if (auto src = GetTexture(cmd.pSrc)) {
        /* readback of uint texels into rows of blocks; sound under emulation
         * too, since the uint source is a real texture and staging keeps the
         * block layout */
        SwitchToBlitEncoder(CommandBufferState::ReadbackBlitEncoderActive);
        UseCopyDestination(staging_dst);
        EmitOP([src_ = std::move(src), dst_ = std::move(staging_dst),
                cmd = std::move(cmd)](ArgumentEncodingContext &enc) {
          auto src = enc.access(src_, cmd.Src.MipLevel, cmd.Src.ArraySlice, ResourceAccess::Read);
          auto [dst, dst_sub_offset] = enc.access(dst_->buffer(), 0, dst_->length, ResourceAccess::Write);
          auto offset = cmd.DstOrigin.z * dst_->bytesPerImage + (cmd.DstOrigin.y >> 2) * dst_->bytesPerRow +
                        (cmd.DstOrigin.x >> 2) * cmd.DstFormat.BytesPerTexel;
          auto &cmd_cpbuf = enc.encodeBlitCommand<wmtcmd_blit_copy_from_texture_to_buffer>();
          cmd_cpbuf.type = WMTBlitCommandCopyFromTextureToBuffer;
          cmd_cpbuf.src = src;
          cmd_cpbuf.slice = cmd.Src.ArraySlice;
          cmd_cpbuf.level = cmd.Src.MipLevel;
          cmd_cpbuf.origin = cmd.SrcOrigin;
          cmd_cpbuf.size = cmd.SrcSize;
          cmd_cpbuf.dst = dst->buffer();
          cmd_cpbuf.offset = offset + dst_sub_offset;
          cmd_cpbuf.bytes_per_row = dst_->bytesPerRow;
          cmd_cpbuf.bytes_per_image = dst_->bytesPerImage;
        });
        promote_flush = true;
      } else {
        UNREACHABLE
      }
    } else if (auto dst = GetTexture(cmd.pDst)) {
      if (auto staging_src = GetStagingResource(cmd.pSrc, cmd.SrcSubresource)) {
        /* uint staging rows are rows of blocks */
        auto clamped_dst_width =
            std::min(cmd.SrcSize.width << 2, std::max(cmd.Dst.Width, 1u) - cmd.DstOrigin.x);
        auto clamped_dst_height =
            std::min(cmd.SrcSize.height << 2, std::max(cmd.Dst.Height, 1u) - cmd.DstOrigin.y);
        if (cmd.DstFormat.Flag & MTL_DXGI_FORMAT_EMULATED_BC) {
          /* decompress the blocks straight out of the staging buffer into
           * the stand-in texture (at encode time) */
          auto bc_format = cmd.DstFormat.EmulatedBC;
          uint32_t block_x = cmd.SrcOrigin.x, block_y = cmd.SrcOrigin.y;
          uint32_t block_bytes = cmd.SrcFormat.BytesPerTexel;
          WMTSize size = {clamped_dst_width, clamped_dst_height, cmd.SrcSize.depth};
          EmitDecompressedUpload(
              std::move(staging_src), std::move(dst), std::move(cmd), bc_format, block_x, block_y, block_bytes,
              size
          );
          return;
        }
        SwitchToBlitEncoder(CommandBufferState::UpdateBlitEncoderActive);
        UseCopySource(staging_src);
        EmitOP([dst_ = std::move(dst), src_ = std::move(staging_src), cmd = std::move(cmd), clamped_dst_width,
                clamped_dst_height](ArgumentEncodingContext &enc) {
          auto [src, src_sub_offset] = enc.access(src_->buffer(), 0, src_->length, ResourceAccess::Read);
          auto dst = enc.access(dst_, cmd.Dst.MipLevel, cmd.Dst.ArraySlice, ResourceAccess::Write);
          auto offset = cmd.SrcOrigin.z * src_->bytesPerImage + cmd.SrcOrigin.y * src_->bytesPerRow +
                        cmd.SrcOrigin.x * cmd.SrcFormat.BytesPerTexel;
          auto &cmd_cptex = enc.encodeBlitCommand<wmtcmd_blit_copy_from_buffer_to_texture>();
          cmd_cptex.type = WMTBlitCommandCopyFromBufferToTexture;
          cmd_cptex.src = src->buffer();
          cmd_cptex.src_offset = offset + src_sub_offset;
          cmd_cptex.bytes_per_row = src_->bytesPerRow;
          cmd_cptex.bytes_per_image = src_->bytesPerImage;
          cmd_cptex.size = {clamped_dst_width, clamped_dst_height, cmd.SrcSize.depth};
          cmd_cptex.dst = dst;
          cmd_cptex.slice = cmd.Dst.ArraySlice;
          cmd_cptex.level = cmd.Dst.MipLevel;
          cmd_cptex.origin = cmd.DstOrigin;
        });
      } else if (auto src = GetTexture(cmd.pSrc)) {
        if (cmd.DstFormat.Flag & MTL_DXGI_FORMAT_EMULATED_BC) {
          /* GPU-resident uint texels feeding a stand-in texture would need a
           * GPU-side decode */
          ERR("CopyTexture: uint->BC reinterpret copy from a non-staging source is not supported under BC "
              "emulation (src_dxgi=", cmd.Src.Format, " dst_dxgi=", cmd.Dst.Format, ")");
          return;
        }
        // on-device copy
        SwitchToBlitEncoder(CommandBufferState::BlitEncoderActive);
        EmitOP([dst_ = std::move(dst), src_ = std::move(src), cmd = std::move(cmd)](ArgumentEncodingContext &enc) {
          auto src = enc.access(src_, cmd.Src.MipLevel, cmd.Src.ArraySlice, ResourceAccess::Read);
          auto dst = enc.access(dst_, cmd.Dst.MipLevel, cmd.Dst.ArraySlice, ResourceAccess::Write);
          auto bytes_per_row = cmd.SrcSize.width * cmd.SrcFormat.BytesPerTexel;
          auto bytes_per_image = cmd.SrcSize.height * bytes_per_row;
          auto [buffer, offset] = enc.allocateTempBuffer(bytes_per_image * cmd.SrcSize.depth, 256);
          auto clamped_src_width = std::min(
              cmd.SrcSize.width << 2, std::max<uint32_t>(dst.width() >> cmd.Dst.MipLevel, 1u) - cmd.DstOrigin.x
          );
          auto clamped_src_height = std::min(
              cmd.SrcSize.height << 2, std::max<uint32_t>(dst.height() >> cmd.Dst.MipLevel, 1u) - cmd.DstOrigin.y
          );
          auto &cmd_cpbuf = enc.encodeBlitCommand<wmtcmd_blit_copy_from_texture_to_buffer>();
          cmd_cpbuf.type = WMTBlitCommandCopyFromTextureToBuffer;
          cmd_cpbuf.src = src;
          cmd_cpbuf.slice = cmd.Src.ArraySlice;
          cmd_cpbuf.level = cmd.Src.MipLevel;
          cmd_cpbuf.origin = cmd.SrcOrigin;
          cmd_cpbuf.size = cmd.SrcSize;
          cmd_cpbuf.dst = buffer;
          cmd_cpbuf.offset = offset;
          cmd_cpbuf.bytes_per_row = bytes_per_row;
          cmd_cpbuf.bytes_per_image = bytes_per_image;

          auto &cmd_cptex = enc.encodeBlitCommand<wmtcmd_blit_copy_from_buffer_to_texture>();
          cmd_cptex.type = WMTBlitCommandCopyFromBufferToTexture;
          cmd_cptex.src = buffer;
          cmd_cptex.src_offset = offset;
          cmd_cptex.bytes_per_row = bytes_per_row;
          cmd_cptex.bytes_per_image = bytes_per_image;
          cmd_cptex.size = {clamped_src_width, clamped_src_height, cmd.SrcSize.depth};
          cmd_cptex.dst = dst;
          cmd_cptex.slice = cmd.Dst.ArraySlice;
          cmd_cptex.level = cmd.Dst.MipLevel;
          cmd_cptex.origin = cmd.DstOrigin;
        });
      } else {
        UNREACHABLE
      }
    } else {
      UNREACHABLE
    }
  }

  void
  UpdateTexture(
      TextureUpdateCommand &&cmd, const void *pSrcData, UINT SrcRowPitch, UINT SrcDepthPitch, UINT CopyFlags,
      bool SrcIsWriteCombined = false
  ) {
    if (cmd.Invalid)
      return;

    std::lock_guard<mutex_t> lock(mutex);

    if (auto dst = GetTexture(cmd.pDst)) {
      if (cmd.DstFormat.Flag & MTL_DXGI_FORMAT_EMULATED_RGB32) {
        uint32_t bytes_per_row = cmd.DstSize.width * 16;
        uint32_t bytes_per_image = bytes_per_row * cmd.DstSize.height;
        bool is_float = (cmd.DstFormat.PixelFormat == WMTPixelFormatRGBA32Float);
        size_t src_row_pitch = (cmd.DstSize.height <= 1 && SrcRowPitch == 0) ? (size_t)cmd.DstSize.width * 12 : SrcRowPitch;
        size_t src_depth_pitch = (cmd.DstSize.depth <= 1 && SrcDepthPitch == 0) ? src_row_pitch * cmd.DstSize.height : SrcDepthPitch;
        auto [staging_buffer, offset, mapped] = AllocateStagingBuffer(bytes_per_image * cmd.DstSize.depth, 16);
        auto scratch = std::unique_ptr<uint8_t[]>(new uint8_t[bytes_per_image]);
        for (unsigned depthSlice = 0; depthSlice < cmd.DstSize.depth; depthSlice++) {
          ExpandRGB32ToRGBA32(
              scratch.get(), ((const uint8_t *)pSrcData) + depthSlice * src_depth_pitch,
              cmd.DstSize.width, cmd.DstSize.height, src_row_pitch, is_float
          );
          if (mapped)
            memcpy((char *)mapped + depthSlice * bytes_per_image, scratch.get(), bytes_per_image);
          else
            staging_buffer.updateContents(offset + depthSlice * bytes_per_image, scratch.get(), bytes_per_image);
        }
        SwitchToBlitEncoder(CommandBufferState::UpdateBlitEncoderActive);
        EmitOP([staging_buffer, offset, dst = std::move(dst), cmd = std::move(cmd), bytes_per_row,
                bytes_per_image](ArgumentEncodingContext &enc) {
          auto texture = enc.access(dst, cmd.Dst.MipLevel, cmd.Dst.ArraySlice, ResourceAccess::Write);
          auto &cmd_cptex = enc.encodeBlitCommand<wmtcmd_blit_copy_from_buffer_to_texture>();
          cmd_cptex.type = WMTBlitCommandCopyFromBufferToTexture;
          cmd_cptex.src = staging_buffer;
          cmd_cptex.src_offset = offset;
          cmd_cptex.bytes_per_row = bytes_per_row;
          cmd_cptex.bytes_per_image = bytes_per_image;
          cmd_cptex.size = cmd.DstSize;
          cmd_cptex.dst = texture;
          cmd_cptex.slice = cmd.Dst.ArraySlice;
          cmd_cptex.level = cmd.Dst.MipLevel;
          cmd_cptex.origin = cmd.DstOrigin;
        });
        return;
      }
      if (cmd.DstFormat.Flag & MTL_DXGI_FORMAT_EMULATED_BC) {
        /* pSrcData is BC blocks (SrcRowPitch = bytes per block row); the
         * Metal texture is uncompressed, so decompress on the way in */
        uint32_t texel_size = BCEmulatedTexelSize(cmd.DstFormat.EmulatedBC);
        uint32_t bytes_per_row = cmd.DstSize.width * texel_size;
        uint32_t bytes_per_image = bytes_per_row * cmd.DstSize.height;
        uint32_t src_block_rows = (cmd.DstSize.height + 3) / 4;
        /* an app-provided pitch (UpdateSubresource) can be smaller than a
         * tight block row; never read past it */
        size_t src_bytes_per_row = ((cmd.DstSize.width + 3) / 4) * (size_t)BCBlockSize(cmd.DstFormat.EmulatedBC);
        size_t src_bytes_per_row_valid = std::min<size_t>(SrcRowPitch, src_bytes_per_row);
        auto [staging_buffer, offset, mapped] = AllocateStagingBuffer(bytes_per_image * cmd.DstSize.depth, 16);
        /* bcdec fetches 8/16 bytes at a time; on write-combined sources
         * (the dynamic ring) each fetch is an uncached transaction, so pull
         * the compressed bytes into cacheable memory with one streaming
         * copy first */
        std::unique_ptr<uint8_t[]> wc_copy;
        if (SrcIsWriteCombined) {
          size_t src_total =
              (size_t)SrcDepthPitch * (cmd.DstSize.depth - 1) + (size_t)SrcRowPitch * src_block_rows;
          wc_copy.reset(new uint8_t[src_total]);
          std::memcpy(wc_copy.get(), pSrcData, src_total);
          pSrcData = wc_copy.get();
        }
        auto scratch = std::unique_ptr<uint8_t[]>(new uint8_t[bytes_per_image]);
        for (unsigned depthSlice = 0; depthSlice < cmd.DstSize.depth; depthSlice++) {
          DecompressBC(
              cmd.DstFormat.EmulatedBC, ((const char *)pSrcData) + depthSlice * SrcDepthPitch, SrcRowPitch,
              src_bytes_per_row_valid, scratch.get(), bytes_per_row, cmd.DstSize.width, cmd.DstSize.height
          );
          if (mapped)
            memcpy((char *)mapped + depthSlice * bytes_per_image, scratch.get(), bytes_per_image);
          else
            staging_buffer.updateContents(offset + depthSlice * bytes_per_image, scratch.get(), bytes_per_image);
        }
        SwitchToBlitEncoder(CommandBufferState::UpdateBlitEncoderActive);
        EmitOP([staging_buffer, offset, dst = std::move(dst), cmd = std::move(cmd), bytes_per_row,
                bytes_per_image](ArgumentEncodingContext &enc) {
          auto texture = enc.access(dst, cmd.Dst.MipLevel, cmd.Dst.ArraySlice, ResourceAccess::Write);
          auto &cmd_cptex = enc.encodeBlitCommand<wmtcmd_blit_copy_from_buffer_to_texture>();
          cmd_cptex.type = WMTBlitCommandCopyFromBufferToTexture;
          cmd_cptex.src = staging_buffer;
          cmd_cptex.src_offset = offset;
          cmd_cptex.bytes_per_row = bytes_per_row;
          cmd_cptex.bytes_per_image = bytes_per_image;
          cmd_cptex.size = cmd.DstSize;
          cmd_cptex.dst = texture;
          cmd_cptex.slice = cmd.Dst.ArraySlice;
          cmd_cptex.level = cmd.Dst.MipLevel;
          cmd_cptex.origin = cmd.DstOrigin;
        });
        return;
      }
      if (cmd.DstFormat.Flag & MTL_DXGI_FORMAT_EMULATED_LINEAR_DEPTH_STENCIL) {
        const bool is_d24s8 = (cmd.DstFormat.Flag & MTL_DXGI_FORMAT_EMULATED_D24) != 0;
        const uint32_t width = cmd.DstSize.width;
        const uint32_t height = cmd.DstSize.height;
        const uint32_t depth_bytes_per_row = width * 4;
        const uint32_t stencil_bytes_per_row = align(width, 4u);
        const uint32_t depth_bytes_per_image = depth_bytes_per_row * height;
        const uint32_t stencil_bytes_per_image = stencil_bytes_per_row * height;
        const size_t src_texel_size = is_d24s8 ? 4u : 8u;
        const size_t src_row_pitch = (height <= 1 && SrcRowPitch == 0) ? (size_t)width * src_texel_size : (size_t)SrcRowPitch;

        auto [depth_buf, depth_offset, depth_mapped] = AllocateStagingBuffer(depth_bytes_per_image, 16);
        auto [stencil_buf, stencil_offset, stencil_mapped] = AllocateStagingBuffer(stencil_bytes_per_image, 16);

        std::unique_ptr<uint8_t[]> wc_copy;
        if (SrcIsWriteCombined) {
          size_t src_total = src_row_pitch * height;
          wc_copy.reset(new uint8_t[src_total]);
          std::memcpy(wc_copy.get(), pSrcData, src_total);
          pSrcData = wc_copy.get();
        }

        auto depth_scratch = std::unique_ptr<uint8_t[]>(new uint8_t[depth_bytes_per_image]);
        auto stencil_scratch = std::unique_ptr<uint8_t[]>(new uint8_t[stencil_bytes_per_image]());
        for (uint32_t row = 0; row < height; row++) {
          const uint8_t *src_row = ((const uint8_t *)pSrcData) + row * src_row_pitch;
          uint8_t *depth_dst = depth_scratch.get() + row * depth_bytes_per_row;
          uint8_t *stencil_dst = stencil_scratch.get() + row * stencil_bytes_per_row;
          if (is_d24s8) {
            for (uint32_t x = 0; x < width; x++) {
              uint32_t packed;
              std::memcpy(&packed, src_row + x * 4, 4);
              float depth_val = (float)(packed & 0xFFFFFFu) / (float)0xFFFFFFu;
              std::memcpy(depth_dst + x * 4, &depth_val, 4);
              stencil_dst[x] = (uint8_t)(packed >> 24);
            }
          } else {
            for (uint32_t x = 0; x < width; x++) {
              std::memcpy(depth_dst + x * 4, src_row + x * 8, 4);
              stencil_dst[x] = src_row[x * 8 + 4];
            }
          }
        }
        if (depth_mapped)
          std::memcpy(depth_mapped, depth_scratch.get(), depth_bytes_per_image);
        else
          depth_buf.updateContents(depth_offset, depth_scratch.get(), depth_bytes_per_image);
        if (stencil_mapped)
          std::memcpy(stencil_mapped, stencil_scratch.get(), stencil_bytes_per_image);
        else
          stencil_buf.updateContents(stencil_offset, stencil_scratch.get(), stencil_bytes_per_image);

        SwitchToBlitEncoder(CommandBufferState::UpdateBlitEncoderActive);
        EmitOP([depth_buf, depth_offset, stencil_buf, stencil_offset, dst = std::move(dst), cmd = std::move(cmd),
                depth_bytes_per_row, stencil_bytes_per_row, width, height](ArgumentEncodingContext &enc) {
          auto texture = enc.access(dst, cmd.Dst.MipLevel, cmd.Dst.ArraySlice, ResourceAccess::Write);
          auto &depth_copy = enc.encodeBlitCommand<wmtcmd_blit_copy_from_buffer_to_texture_withblitoption>();
          depth_copy.type = WMTBlitCommandCopyFromBufferToTextureWithBlitOption;
          depth_copy.src = depth_buf;
          depth_copy.src_offset = depth_offset;
          depth_copy.bytes_per_row = depth_bytes_per_row;
          depth_copy.bytes_per_image = 0;
          depth_copy.size = {width, height, 1};
          depth_copy.dst = texture;
          depth_copy.slice = cmd.Dst.ArraySlice;
          depth_copy.level = cmd.Dst.MipLevel;
          depth_copy.origin = cmd.DstOrigin;
          depth_copy.options = WMTBlitOptionDepthFromDepthStencil;

          auto &stencil_copy = enc.encodeBlitCommand<wmtcmd_blit_copy_from_buffer_to_texture_withblitoption>();
          stencil_copy.type = WMTBlitCommandCopyFromBufferToTextureWithBlitOption;
          stencil_copy.src = stencil_buf;
          stencil_copy.src_offset = stencil_offset;
          stencil_copy.bytes_per_row = stencil_bytes_per_row;
          stencil_copy.bytes_per_image = 0;
          stencil_copy.size = {width, height, 1};
          stencil_copy.dst = texture;
          stencil_copy.slice = cmd.Dst.ArraySlice;
          stencil_copy.level = cmd.Dst.MipLevel;
          stencil_copy.origin = cmd.DstOrigin;
          stencil_copy.options = WMTBlitOptionStencilFromDepthStencil;
        });
        return;
      }
      auto bytes_per_depth_slice = cmd.EffectiveRows * cmd.EffectiveBytesPerRow;
      auto [staging_buffer, offset, mapped] = AllocateStagingBuffer(bytes_per_depth_slice * cmd.DstSize.depth, 16);
      if (mapped) {
        if (cmd.EffectiveBytesPerRow == SrcRowPitch) {
          for (unsigned depthSlice = 0; depthSlice < cmd.DstSize.depth; depthSlice++) {
            const char *src = ((const char *)pSrcData) + depthSlice * SrcDepthPitch;
            memcpy((char *)mapped + depthSlice * bytes_per_depth_slice, src, bytes_per_depth_slice);
          }
        } else {
          for (unsigned depthSlice = 0; depthSlice < cmd.DstSize.depth; depthSlice++) {
            for (unsigned row = 0; row < cmd.EffectiveRows; row++) {
              const char *src = ((const char *)pSrcData) + row * SrcRowPitch + depthSlice * SrcDepthPitch;
              memcpy((char *)mapped + row * cmd.EffectiveBytesPerRow + depthSlice * bytes_per_depth_slice, src, cmd.EffectiveBytesPerRow);
            }
          }
        }
      } else if (cmd.EffectiveBytesPerRow == SrcRowPitch) {
        for (unsigned depthSlice = 0; depthSlice < cmd.DstSize.depth; depthSlice++) {
          auto dst_offset = offset + depthSlice * bytes_per_depth_slice;
          const char *src = ((const char *)pSrcData) + depthSlice * SrcDepthPitch;
          staging_buffer.updateContents(dst_offset, src, bytes_per_depth_slice);
        }
      } else {
        for (unsigned depthSlice = 0; depthSlice < cmd.DstSize.depth; depthSlice++) {
          for (unsigned row = 0; row < cmd.EffectiveRows; row++) {
            auto dst_offset = offset + row * cmd.EffectiveBytesPerRow + depthSlice * bytes_per_depth_slice;
            const char *src = ((const char *)pSrcData) + row * SrcRowPitch + depthSlice * SrcDepthPitch;
            staging_buffer.updateContents(dst_offset, src,  cmd.EffectiveBytesPerRow);
          }
        }
      }
      SwitchToBlitEncoder(CommandBufferState::UpdateBlitEncoderActive);
      EmitOP([staging_buffer, offset, dst = std::move(dst), cmd = std::move(cmd),
            bytes_per_depth_slice](ArgumentEncodingContext &enc) {
        auto texture = enc.access(dst, cmd.Dst.MipLevel, cmd.Dst.ArraySlice, ResourceAccess::Write);
        auto &cmd_cptex = enc.encodeBlitCommand<wmtcmd_blit_copy_from_buffer_to_texture>();
        cmd_cptex.type = WMTBlitCommandCopyFromBufferToTexture;
        cmd_cptex.src = staging_buffer;
        cmd_cptex.src_offset = offset;
        cmd_cptex.bytes_per_row = cmd.EffectiveBytesPerRow;
        cmd_cptex.bytes_per_image = bytes_per_depth_slice;
        cmd_cptex.size = cmd.DstSize;
        cmd_cptex.dst = texture;
        cmd_cptex.slice = cmd.Dst.ArraySlice;
        cmd_cptex.level = cmd.Dst.MipLevel;
        cmd_cptex.origin = cmd.DstOrigin;
      });
    } else if (auto staging_dst = GetStagingResource(cmd.pDst, cmd.DstSubresource)) {
      /* A STAGING texture is a buffer in D3D's own layout (block rows for BC,
       * also under BC emulation): pack the rows, then blit each one to its
       * place, ordered like any other copy into staging */
      const uint32_t row_bytes = cmd.EffectiveBytesPerRow, rows = cmd.EffectiveRows, depth = cmd.DstSize.depth;
      const bool bc = cmd.DstFormat.Flag & MTL_DXGI_FORMAT_BC;
      const uint32_t dst_x = (bc ? cmd.DstOrigin.x >> 2 : cmd.DstOrigin.x) * cmd.DstFormat.BytesPerTexel;
      const uint32_t dst_y = bc ? cmd.DstOrigin.y >> 2 : cmd.DstOrigin.y;
      auto [upload, upload_offset, upload_mapped] = AllocateStagingBuffer(row_bytes * rows * depth, 16);
      if (upload_mapped) {
        for (uint32_t z = 0; z < depth; z++)
          for (uint32_t row = 0; row < rows; row++)
            memcpy(
                (char *)upload_mapped + (z * rows + row) * row_bytes,
                (const char *)pSrcData + z * SrcDepthPitch + row * SrcRowPitch, row_bytes
            );
      } else {
        for (uint32_t z = 0; z < depth; z++)
          for (uint32_t row = 0; row < rows; row++)
            upload.updateContents(
                upload_offset + (z * rows + row) * row_bytes,
                (const char *)pSrcData + z * SrcDepthPitch + row * SrcRowPitch, row_bytes
            );
      }
      SwitchToBlitEncoder(CommandBufferState::UpdateBlitEncoderActive);
      UseCopyDestination(staging_dst);
      EmitOP([upload, upload_offset, dst_ = std::move(staging_dst), row_bytes, rows, depth, dst_x, dst_y,
              dst_z = cmd.DstOrigin.z](ArgumentEncodingContext &enc) {
        auto [dst, dst_sub_offset] = enc.access(dst_->buffer(), 0, dst_->length, ResourceAccess::Write);
        for (uint32_t z = 0; z < depth; z++) {
          for (uint32_t row = 0; row < rows; row++) {
            auto &cp = enc.encodeBlitCommand<wmtcmd_blit_copy_from_buffer_to_buffer>();
            cp.type = WMTBlitCommandCopyFromBufferToBuffer;
            cp.copy_length = row_bytes;
            cp.src = upload;
            cp.src_offset = upload_offset + (z * rows + row) * row_bytes;
            cp.dst = dst->buffer();
            cp.dst_offset = dst_sub_offset + (dst_z + z) * dst_->bytesPerImage + (dst_y + row) * dst_->bytesPerRow + dst_x;
          }
        }
      });
      promote_flush = true;
    } else {
      UNREACHABLE
    }
  }

  void
  UpdateTexture(
      TextureUpdateCommand &&cmd, Rc<Buffer> &&src, UINT SrcRowPitch, UINT SrcDepthPitch
  ) {
    if (cmd.Invalid)
      return;

    std::lock_guard<mutex_t> lock(mutex);

    if (auto dst = GetTexture(cmd.pDst)) {
      if (cmd.DstFormat.Flag & MTL_DXGI_FORMAT_EMULATED_LINEAR_DEPTH_STENCIL) {
        InvalidateCurrentPass(true);
        EmitOP([=, src = std::move(src), dst = std::move(dst), cmd = std::move(cmd)](ArgumentEncodingContext &enc) {
          enc.blit_depth_stencil_cmd.copyFromBuffer(
              src, 0, src->length(), SrcRowPitch, SrcDepthPitch, dst, cmd.Dst.MipLevel, cmd.Dst.ArraySlice,
              cmd.DstFormat.Flag & MTL_DXGI_FORMAT_EMULATED_D24
          );
        });
        return;
      }

      SwitchToBlitEncoder(CommandBufferState::UpdateBlitEncoderActive);
      EmitOP([=, src = std::move(src), dst = std::move(dst), cmd = std::move(cmd)](ArgumentEncodingContext &enc) {
        auto [src_buffer, src_offset] = enc.access(src, 0, src->length(), ResourceAccess::Read);
        auto texture = enc.access(dst, cmd.Dst.MipLevel, cmd.Dst.ArraySlice, ResourceAccess::Write);
        auto &cmd_cptex = enc.encodeBlitCommand<wmtcmd_blit_copy_from_buffer_to_texture>();
        cmd_cptex.type = WMTBlitCommandCopyFromBufferToTexture;
        cmd_cptex.src = src_buffer->buffer();
        cmd_cptex.src_offset = src_offset;
        cmd_cptex.bytes_per_row = SrcRowPitch;
        cmd_cptex.bytes_per_image = SrcDepthPitch;
        cmd_cptex.size = cmd.DstSize;
        cmd_cptex.dst = texture;
        cmd_cptex.slice = cmd.Dst.ArraySlice;
        cmd_cptex.level = cmd.Dst.MipLevel;
        cmd_cptex.origin = cmd.DstOrigin;
      });
    }
  }

#pragma endregion

#pragma region CommandEncoder Maintain State

  bool promote_flush = false;

  /**
  Render pass can be invalidated by reasons:
  - render target changes (including depth stencil)
  All pass can be invalidated by reasons:
  - a encoder type switch
  - flush/present
  Return value indicates if a commit happens
  */
  bool
  InvalidateCurrentPass(bool defer_commit = false) {
    switch (cmdbuf_state) {
    case CommandBufferState::Idle:
      break;
    case CommandBufferState::RenderEncoderActive:
    case CommandBufferState::RenderPipelineReady:
    case CommandBufferState::TessellationRenderPipelineReady:
    case CommandBufferState::GeometryRenderPipelineReady: {
      // EmitCommand([](CommandChunk::context &ctx) {
      //   ctx.render_encoder->endEncoding();
      //   ctx.render_encoder = nullptr;
      //   ctx.dsv_planar_flags = 0;
      // });
      // vro_state.endEncoder();
      EmitST([](ArgumentEncodingContext& enc) {
        enc.endPass();
      });
      allocated_encoder_argbuf_size_ = nullptr;
      break;
    }
    case CommandBufferState::ComputeEncoderActive:
    case CommandBufferState::ComputePipelineReady:
      EmitST([](ArgumentEncodingContext& enc) {
        enc.endPass();
      });
      allocated_encoder_argbuf_size_ = nullptr;
      break;
    case CommandBufferState::UpdateBlitEncoderActive:
    case CommandBufferState::ReadbackBlitEncoderActive:
    case CommandBufferState::BlitEncoderActive:
      EmitST([](ArgumentEncodingContext& enc) {
        enc.endPass();
      });
      break;
    }

    cmdbuf_state = CommandBufferState::Idle;
    if (promote_flush && !defer_commit) {
      Commit();
      return true;
    }

    return false;
  }

  /**
  Render pipeline can be invalidate by reasons:
  - shader program changes
  - input layout changes (if using metal vertex descriptor)
  - blend state changes
  - tessellation state changes (not implemented yet)
  - (when layered rendering) input primitive topology changes
  -
  */
  void
  InvalidateRenderPipeline() {
    if (cmdbuf_state != CommandBufferState::RenderPipelineReady &&
        cmdbuf_state != CommandBufferState::TessellationRenderPipelineReady&&
        cmdbuf_state != CommandBufferState::GeometryRenderPipelineReady)
      return;
    previous_render_pipeline_state = cmdbuf_state;
    cmdbuf_state = CommandBufferState::RenderEncoderActive;
  }

  /**
  Compute pipeline can be invalidate by reasons:
  - shader program changes
  TODO: maybe we don't need this, since compute shader can be pre-compiled
  */
  void
  InvalidateComputePipeline() {
    if (cmdbuf_state != CommandBufferState::ComputePipelineReady)
      return;
    cmdbuf_state = CommandBufferState::ComputeEncoderActive;
  }

  void
  ClearRenderTargetView(D3D11RenderTargetView *pRenderTargetView, const FLOAT ColorRGBA[4]) {
    InvalidateCurrentPass();
    auto clear_color = WMTClearColor{ColorRGBA[0], ColorRGBA[1], ColorRGBA[2], ColorRGBA[3]};
    auto &props = pRenderTargetView->description();

    EmitOP([texture = pRenderTargetView->texture(), view = pRenderTargetView->viewId(),
          clear_color = std::move(clear_color), array_length = props.RenderTargetArrayLength](ArgumentEncodingContext &enc) mutable {
      enc.clearColor(forward_rc(texture), view, array_length, clear_color);
    });
  }

  void
  ClearDepthStencilView(D3D11DepthStencilView *pDepthStencilView, UINT ClearFlags, FLOAT Depth, UINT8 Stencil) {
    if (ClearFlags == 0)
      return;
    InvalidateCurrentPass();
    auto &props = pDepthStencilView->description();

    EmitOP([texture = pDepthStencilView->texture(), view = pDepthStencilView->viewId(),
          renamable = pDepthStencilView->renamable(), array_length = props.RenderTargetArrayLength,
          ClearFlags = ClearFlags & 0b11, Depth, Stencil](ArgumentEncodingContext &enc) mutable {
      if (renamable.ptr() && ClearFlags == DepthStencilPlanarFlags(texture->pixelFormat()) &&
          texture->current()->last_srv_read_seq_id > enc.queue().CoherentSeqId()) {
        texture->rename(renamable->getNext(enc.currentSeqId()));
      }
      enc.clearDepthStencil(forward_rc(texture), view, array_length, ClearFlags, Depth, Stencil);
    });
  }

  /**
  Switch to render encoder and set all states (expect for pipeline state)
  */
  bool
  SwitchToRenderEncoder() {
    if (cmdbuf_state == CommandBufferState::RenderPipelineReady)
      return true;
    if (cmdbuf_state == CommandBufferState::TessellationRenderPipelineReady)
      return true;
    if (cmdbuf_state == CommandBufferState::GeometryRenderPipelineReady)
      return true;
    if (cmdbuf_state == CommandBufferState::RenderEncoderActive)
      return true;
    InvalidateCurrentPass();

    // set dirty state
    state_.ShaderStages[PipelineStage::Vertex].ConstantBuffers.set_dirty();
    state_.ShaderStages[PipelineStage::Vertex].Samplers.set_dirty();
    state_.ShaderStages[PipelineStage::Vertex].SRVs.set_dirty();
    state_.ShaderStages[PipelineStage::Pixel].ConstantBuffers.set_dirty();
    state_.ShaderStages[PipelineStage::Pixel].Samplers.set_dirty();
    state_.ShaderStages[PipelineStage::Pixel].SRVs.set_dirty();
    state_.ShaderStages[PipelineStage::Hull].ConstantBuffers.set_dirty();
    state_.ShaderStages[PipelineStage::Hull].Samplers.set_dirty();
    state_.ShaderStages[PipelineStage::Hull].SRVs.set_dirty();
    state_.ShaderStages[PipelineStage::Domain].ConstantBuffers.set_dirty();
    state_.ShaderStages[PipelineStage::Domain].Samplers.set_dirty();
    state_.ShaderStages[PipelineStage::Domain].SRVs.set_dirty();
    state_.ShaderStages[PipelineStage::Geometry].ConstantBuffers.set_dirty();
    state_.ShaderStages[PipelineStage::Geometry].Samplers.set_dirty();
    state_.ShaderStages[PipelineStage::Geometry].SRVs.set_dirty();
    state_.InputAssembler.VertexBuffers.set_dirty();
    {
      if (state_.StreamOutput.Targets.any_bound())
        state_.StreamOutput.Targets.set_dirty();
    }
    state_.OutputMerger.UAVs.set_dirty();
    dirty_state.set(
        DirtyState::BlendFactorAndStencilRef, DirtyState::RasterizerState, DirtyState::DepthStencilState,
        DirtyState::Viewport, DirtyState::Scissors
    );

    // should assume: render target is properly set
    {
      /* Setup RenderCommandEncoder */
      struct RENDER_TARGET_STATE {
        Rc<Texture> Texture;
        uint64_t viewId;
        UINT RenderTargetIndex;
        UINT DepthPlane;
        WMTPixelFormat PixelFormat = WMTPixelFormatInvalid;
      };

      uint32_t effective_render_target = 0;
      // FIXME: is this value always valid?
      uint32_t render_target_array = state_.OutputMerger.ArrayLength;
      auto rtvs = AllocateCommandData<RENDER_TARGET_STATE>(state_.OutputMerger.NumRTVs);
      for (unsigned i = 0; i < state_.OutputMerger.NumRTVs; i++) {
        auto &rtv = state_.OutputMerger.RTVs[i];
        if (rtv) {
          auto props = rtv->description();
          rtvs[i] = {rtv->texture(), rtv->viewId(), i, props.DepthPlane, rtv->pixelFormat()};
          D3D11_ASSERT(rtv->pixelFormat() != WMTPixelFormatInvalid);
          effective_render_target++;
        } else {
          rtvs[i].RenderTargetIndex = i;
        }
      }
      struct DEPTH_STENCIL_STATE {
        Rc<Texture> Texture{};
        uint64_t viewId{};
        WMTPixelFormat PixelFormat = WMTPixelFormatInvalid;
        unsigned ReadOnlyFlags{};
      };
      // auto &dsv = state_.OutputMerger.DSV;
      DEPTH_STENCIL_STATE dsv_info;
      uint32_t render_target_width = state_.OutputMerger.RenderTargetWidth;
      uint32_t render_target_height = state_.OutputMerger.RenderTargetHeight;
      bool uav_only = false;
      uint32_t sample_count = state_.OutputMerger.SampleCount;
      if (state_.OutputMerger.DSV) {
        dsv_info.Texture = state_.OutputMerger.DSV->texture();
        dsv_info.viewId = state_.OutputMerger.DSV->viewId();
        dsv_info.PixelFormat = state_.OutputMerger.DSV->pixelFormat();
        dsv_info.ReadOnlyFlags =  state_.OutputMerger.DSV->readonlyFlags();
      } else if (effective_render_target == 0) {
        if (state_.OutputMerger.UAVs.any_bound()) {
          if (state_.Rasterizer.NumViewports == 0) {
            ERR("uav only rendering is enabled but no viewport is bound");
            return false;
          }
          IMTLD3D11RasterizerState *state =
              state_.Rasterizer.RasterizerState ? state_.Rasterizer.RasterizerState : default_rasterizer_state;
          auto &viewport = state_.Rasterizer.viewports[0];
          if (!std::isfinite(viewport.Width) || !std::isfinite(viewport.Height) ||
              viewport.Width < 1.0f || viewport.Height < 1.0f) {
            ERR("uav only rendering is enabled but viewport is empty");
            return false;
          }
          render_target_width =
              std::min<uint32_t>(static_cast<uint32_t>(std::min(viewport.Width, 16384.0f)), 16384u);
          render_target_height =
              std::min<uint32_t>(static_cast<uint32_t>(std::min(viewport.Height, 16384.0f)), 16384u);
          sample_count = state->UAVOnlySampleCount();
          uav_only = true;
        } else if (state_.StreamOutput.Targets.any_bound()) {
          render_target_width = 1;
          render_target_height = 1;
          sample_count = 1;
          uav_only = true;
        } else {
          DEBUG("No rendering attachment or uav is bounded");
          return false;
        }
      }

      uint64_t *encoder_argbuf_size = AllocateCommandData<uint64_t>(1).data();
      *encoder_argbuf_size = 0;
      allocated_encoder_argbuf_size_ = encoder_argbuf_size;

      EmitST([rtvs = std::move(rtvs), dsv = std::move(dsv_info), effective_render_target, uav_only,
            render_target_height, render_target_width, sample_count,
            render_target_array, encoder_argbuf_size](ArgumentEncodingContext &ctx) {
        auto pool = WMT::MakeAutoreleasePool();
        uint32_t dsv_planar_flags = DepthStencilPlanarFlags(dsv.PixelFormat);
        auto& info = *ctx.startRenderPass(dsv_planar_flags, dsv.ReadOnlyFlags, rtvs.size(), *encoder_argbuf_size);

        for (auto &rtv : rtvs.span()) {
          if (rtv.PixelFormat == WMTPixelFormatInvalid) {
            continue;
          }
          auto &color = info.colors[rtv.RenderTargetIndex];
          color.attachment = ctx.access<PipelineStage::Pixel>(
              rtv.Texture, rtv.viewId, ResourceAccess::ReadWrite | ResourceAccess::Attachment
          );
          color.depth_plane = rtv.DepthPlane;
          color.load_action = WMTLoadActionLoad;
          color.store_action = WMTStoreActionStore;
          info.tile_barrier_pso_key.color_formats[rtv.RenderTargetIndex] = rtv.PixelFormat;
        };

        if (dsv.Texture.ptr()) {
          auto access_flag = ResourceAccess::Read | ResourceAccess::Attachment;
          // TODO: ...should know more about store behavior (e.g. DiscardView)
          if (dsv_planar_flags & 1) {
            auto &depth = info.depth;
            depth.attachment = ctx.access<PipelineStage::Pixel>(dsv.Texture, dsv.viewId, access_flag);
            depth.load_action = WMTLoadActionLoad;
            depth.store_action = WMTStoreActionStore;
          }

          if (dsv_planar_flags & 2) {
            auto &stencil = info.stencil;
            stencil.attachment = ctx.access<PipelineStage::Pixel>(dsv.Texture, dsv.viewId, access_flag);
            stencil.load_action = WMTLoadActionLoad;
            stencil.store_action = WMTStoreActionStore;
          }
        }
        if (effective_render_target == 0) {
          if (uav_only) {
            info.default_raster_sample_count = sample_count;
          }
        }

        info.render_target_height = render_target_height;
        info.render_target_width = render_target_width;
        info.render_target_array_length = render_target_array;
        info.tile_barrier_pso_key.raster_sample_count = sample_count;
      });
    }

    cmdbuf_state = CommandBufferState::RenderEncoderActive;
    previous_render_pipeline_state = cmdbuf_state;
    return true;
  }

  /**
  Switch to blit encoder
  */
  void
  SwitchToBlitEncoder(CommandBufferState BlitKind) {
    if (cmdbuf_state == BlitKind)
      return;

    /**
    Don't flush if it's a readback/upload blit pass
     */
    InvalidateCurrentPass(BlitKind != CommandBufferState::BlitEncoderActive);

    EmitST([](ArgumentEncodingContext &enc) { enc.startBlitPass(); });

    cmdbuf_state = BlitKind;
  }

  /**
  Switch to compute encoder and set all states (expect for pipeline state)
  */
  void
  SwitchToComputeEncoder() {
    if (cmdbuf_state == CommandBufferState::ComputePipelineReady)
      return;
    if (cmdbuf_state == CommandBufferState::ComputeEncoderActive)
      return;
    InvalidateCurrentPass();

    // set dirty state
    state_.ShaderStages[PipelineStage::Compute].ConstantBuffers.set_dirty();
    state_.ShaderStages[PipelineStage::Compute].Samplers.set_dirty();
    state_.ShaderStages[PipelineStage::Compute].SRVs.set_dirty();
    state_.ComputeStageUAV.UAVs.set_dirty();

    uint64_t *encoder_argbuf_size = AllocateCommandData<uint64_t>(1).data();
    *encoder_argbuf_size = 0;
    allocated_encoder_argbuf_size_ = encoder_argbuf_size;

    EmitST([encoder_argbuf_size](
               ArgumentEncodingContext &enc) {
      enc.startComputePass(*encoder_argbuf_size);
    });

    cmdbuf_state = CommandBufferState::ComputeEncoderActive;
  }

  template <PipelineStage Type>
  ManagedShader
  GetManagedShader() {
    return state_.ShaderStages[Type].CachedManagedShader;
  };

  template <bool IndexedDraw>
  void
  InitializeGraphicsPipelineDesc(MTL_GRAPHICS_PIPELINE_DESC &Desc) {
    // TODO: reduce branching
    auto PS = GetManagedShader<PipelineStage::Pixel>();
    auto GS = GetManagedShader<PipelineStage::Geometry>();
    Desc.VertexShader = GetManagedShader<PipelineStage::Vertex>();
    Desc.PixelShader = PS;
    // FIXME: ensure valid state: hull and domain shader none or both are bound
    Desc.HullShader = GetManagedShader<PipelineStage::Hull>();
    Desc.DomainShader = GetManagedShader<PipelineStage::Domain>();
    Desc.GeometryShader = GetManagedShader<PipelineStage::Geometry>();
    Desc.InputLayout = state_.InputAssembler.CachedManagedIL;
    auto *so_layout = state_.ShaderStages[PipelineStage::Geometry].SOLayout;
    if (unlikely(so_layout != nullptr)) {
      Desc.SOLayout = so_layout->GetManagedSOLayout();
    } else {
      Desc.SOLayout = nullptr;
    }
    Desc.NumColorAttachments = state_.OutputMerger.NumRTVs;
    for (unsigned i = 0; i < ARRAYSIZE(state_.OutputMerger.RTVs); i++) {
      auto &rtv = state_.OutputMerger.RTVs[i];
      if (rtv && i < Desc.NumColorAttachments) {
        Desc.ColorAttachmentFormats[i] = state_.OutputMerger.RTVs[i]->pixelFormat();
      } else {
        Desc.ColorAttachmentFormats[i] = WMTPixelFormatInvalid;
      }
    }
    Desc.BlendState = state_.OutputMerger.BlendState ? state_.OutputMerger.BlendState : default_blend_state;
    Desc.DepthStencilFormat =
        state_.OutputMerger.DSV ? state_.OutputMerger.DSV->pixelFormat() : WMTPixelFormatInvalid;
    Desc.TopologyClass = to_metal_primitive_topology(state_.InputAssembler.Topology);
    bool ds_enabled =
        (state_.OutputMerger.DepthStencilState ? state_.OutputMerger.DepthStencilState : default_depth_stencil_state)
            ->IsEnabled();
    // FIXME: corner case: DSV is not bound or missing planar
    Desc.RasterizationEnabled =
        (PS || ds_enabled) && (!Desc.SOLayout || Desc.SOLayout->RasterizedStream() != D3D11_SO_NO_RASTERIZED_STREAM);
    if (!Desc.RasterizationEnabled)
      Desc.PixelShader = nullptr; // Even rasterization is disabled, Metal still checks if VS-PS signatures match.
    Desc.SampleMask = state_.OutputMerger.SampleMask;
    Desc.GSPassthrough = GS ? GS->reflection().GeometryShader.GSPassThrough : ~0u;
    if (Desc.GeometryShader != nullptr && Desc.SOLayout != nullptr) {
      Desc.GSPassthrough = ~0u;
    }
    if (unlikely(Desc.GSPassthrough == ~0u && Desc.GeometryShader != nullptr)) {
      Desc.GSStripTopology = is_strip_topology(state_.InputAssembler.Topology);
    } else {
      Desc.GSStripTopology = false;
    }
    if constexpr (IndexedDraw) {
      Desc.IndexBufferFormat = state_.InputAssembler.IndexBufferFormat == DXGI_FORMAT_R32_UINT
                                   ? SM50_INDEX_BUFFER_FORMAT_UINT32
                                   : SM50_INDEX_BUFFER_FORMAT_UINT16;
    } else {
      Desc.IndexBufferFormat = SM50_INDEX_BUFFER_FORMAT_NONE;
    }
    Desc.SampleCount = state_.OutputMerger.SampleCount ? state_.OutputMerger.SampleCount : 1;
  }

  template <bool IndexedDraw>
  DrawCallStatus
  FinalizeTessellationRenderPipeline() {
    SM50_INDEX_BUFFER_FORMAT expected_ib_fmt = IndexedDraw
        ? (state_.InputAssembler.IndexBufferFormat == DXGI_FORMAT_R32_UINT
               ? SM50_INDEX_BUFFER_FORMAT_UINT32
               : SM50_INDEX_BUFFER_FORMAT_UINT16)
        : SM50_INDEX_BUFFER_FORMAT_NONE;
    if (cmdbuf_state == CommandBufferState::TessellationRenderPipelineReady &&
        active_pipeline_index_format_ == expected_ib_fmt)
      return DrawCallStatus::Tessellation;
    auto HS = GetManagedShader<PipelineStage::Hull>();
    if (!HS) {
      return DrawCallStatus::Invalid;
    }
    if (!state_.ShaderStages[PipelineStage::Domain].Shader) {
      return DrawCallStatus::Invalid;
    }
    auto GS = GetManagedShader<PipelineStage::Geometry>();
    if (GS && GS->reflection().GeometryShader.GSPassThrough == ~0u) {
      EmitST([](ArgumentEncodingContext &enc) {
        enc.setCompatibilityFlag(FeatureCompatibility::UnsupportedGeometryTessellationDraw);
      });
      return DrawCallStatus::Invalid;
    }

    if (!SwitchToRenderEncoder()) {
      return DrawCallStatus::Invalid;
    }

    MTLCompiledTessellationMeshPipeline *pipeline = nullptr;

    MTL_GRAPHICS_PIPELINE_DESC pipelineDesc;
    InitializeGraphicsPipelineDesc<IndexedDraw>(pipelineDesc);

    if (FAILED(device->CreateTessellationMeshPipeline(&pipelineDesc, &pipeline)) || !pipeline) {
      return DrawCallStatus::Invalid;
    }

    EmitST([pso = std::move(pipeline)](ArgumentEncodingContext &enc) {
      auto render_encoder = enc.currentRenderEncoder();
      render_encoder->use_tessellation = 1;
      MTL_COMPILED_TESSELLATION_MESH_PIPELINE GraphicsPipeline{};
      pso->GetPipeline(&GraphicsPipeline); // may block
      enc.tess_num_output_control_point_element = GraphicsPipeline.NumControlPointOutputElement;
      enc.tess_threads_per_patch =
          (GraphicsPipeline.PatchPerGroup << 16) | (GraphicsPipeline.ThreadsPerPatch & 0xFFFFu);
      enc.tess_mesh_tg_size = GraphicsPipeline.MeshThreadgroupSize ? GraphicsPipeline.MeshThreadgroupSize : 32;
      if (!GraphicsPipeline.PipelineState) {
        render_encoder->pipeline_invalid = true;
        return;
      }
      auto &cmd = enc.encodeRenderCommand<wmtcmd_render_setpso>();
      cmd.type = WMTRenderCommandSetPSO;
      cmd.pso = GraphicsPipeline.PipelineState;
      render_encoder->pipeline_invalid = false;
      render_encoder->last_pso = GraphicsPipeline.PipelineState;
    });

    cmdbuf_state = CommandBufferState::TessellationRenderPipelineReady;
    active_pipeline_index_format_ = pipelineDesc.IndexBufferFormat;

    if (previous_render_pipeline_state != CommandBufferState::TessellationRenderPipelineReady) {
      state_.InputAssembler.VertexBuffers.set_dirty();
      state_.ShaderStages[PipelineStage::Vertex].ConstantBuffers.set_dirty();
      state_.ShaderStages[PipelineStage::Vertex].SRVs.set_dirty();
      state_.ShaderStages[PipelineStage::Vertex].Samplers.set_dirty();
      state_.ShaderStages[PipelineStage::Hull].ConstantBuffers.set_dirty();
      state_.ShaderStages[PipelineStage::Hull].SRVs.set_dirty();
      state_.ShaderStages[PipelineStage::Hull].Samplers.set_dirty();
      state_.ShaderStages[PipelineStage::Domain].ConstantBuffers.set_dirty();
      state_.ShaderStages[PipelineStage::Domain].SRVs.set_dirty();
      state_.ShaderStages[PipelineStage::Domain].Samplers.set_dirty();
      previous_render_pipeline_state = CommandBufferState::TessellationRenderPipelineReady;
    }

    return DrawCallStatus::Tessellation;
  }

  template <bool IndexedDraw>
  DrawCallStatus
  FinalizeGeometryRenderPipeline() {
    SM50_INDEX_BUFFER_FORMAT expected_ib_fmt = IndexedDraw
        ? (state_.InputAssembler.IndexBufferFormat == DXGI_FORMAT_R32_UINT
               ? SM50_INDEX_BUFFER_FORMAT_UINT32
               : SM50_INDEX_BUFFER_FORMAT_UINT16)
        : SM50_INDEX_BUFFER_FORMAT_NONE;
    if (cmdbuf_state == CommandBufferState::GeometryRenderPipelineReady &&
        active_pipeline_index_format_ == expected_ib_fmt)
      return DrawCallStatus::Geometry;
    if (!SwitchToRenderEncoder()) {
      return DrawCallStatus::Invalid;
    }

    MTLCompiledGeometryPipeline *pipeline = nullptr;

    MTL_GRAPHICS_PIPELINE_DESC pipelineDesc;
    InitializeGraphicsPipelineDesc<IndexedDraw>(pipelineDesc);
    if (FAILED(device->CreateGeometryPipeline(&pipelineDesc, &pipeline)) || !pipeline) {
      return DrawCallStatus::Invalid;
    }
    EmitST([pso = std::move(pipeline)](ArgumentEncodingContext& enc) {
      auto render_encoder = enc.currentRenderEncoder();
      render_encoder->use_geometry = 1;
      MTL_COMPILED_GRAPHICS_PIPELINE GraphicsPipeline{};
      pso->GetPipeline(&GraphicsPipeline); // may block
      enc.gs_mesh_tg_size = GraphicsPipeline.MeshThreadgroupSize ? GraphicsPipeline.MeshThreadgroupSize : 1;
      if (!GraphicsPipeline.PipelineState) {
        render_encoder->pipeline_invalid = true;
        return;
      }
      auto &cmd = enc.encodeRenderCommand<wmtcmd_render_setpso>();
      cmd.type = WMTRenderCommandSetPSO;
      cmd.pso = GraphicsPipeline.PipelineState;
      render_encoder->pipeline_invalid = false;
      render_encoder->last_pso = GraphicsPipeline.PipelineState;
    });

    cmdbuf_state = CommandBufferState::GeometryRenderPipelineReady;
    active_pipeline_index_format_ = pipelineDesc.IndexBufferFormat;

    if (previous_render_pipeline_state != CommandBufferState::GeometryRenderPipelineReady) {
      state_.InputAssembler.VertexBuffers.set_dirty();
      state_.ShaderStages[PipelineStage::Vertex].ConstantBuffers.set_dirty();
      state_.ShaderStages[PipelineStage::Vertex].SRVs.set_dirty();
      state_.ShaderStages[PipelineStage::Vertex].Samplers.set_dirty();
      state_.ShaderStages[PipelineStage::Geometry].ConstantBuffers.set_dirty();
      state_.ShaderStages[PipelineStage::Geometry].SRVs.set_dirty();
      state_.ShaderStages[PipelineStage::Geometry].Samplers.set_dirty();
      if (state_.StreamOutput.Targets.any_bound())
        state_.StreamOutput.Targets.set_dirty();
      previous_render_pipeline_state = CommandBufferState::GeometryRenderPipelineReady;
    }

    return DrawCallStatus::Geometry;
  }

  /**
  Assume we have all things needed to build PSO
  If the current encoder is not a render encoder, switch to it.
  */
  static constexpr size_t kGraphicsPSOCacheSets = 64;
  static constexpr size_t kComputePSOCacheSize = 32;

  struct GraphicsPSOCacheEntry {
    MTL_GRAPHICS_PIPELINE_DESC desc{};
    MTLCompiledGraphicsPipeline *pipeline = nullptr;
  };
  struct GraphicsPSOCacheSet {
    GraphicsPSOCacheEntry ways[2];
    uint8_t next_victim = 0;
  };
  struct ComputePSOCacheEntry {
    ManagedShader shader = nullptr;
    MTLCompiledComputePipeline *pipeline = nullptr;
  };

  std::array<GraphicsPSOCacheSet, kGraphicsPSOCacheSets> graphics_pso_cache_{};
  std::array<ComputePSOCacheEntry, kComputePSOCacheSize> compute_pso_cache_{};

  static inline size_t
  hashGraphicsPipelineDescFast(const MTL_GRAPHICS_PIPELINE_DESC &v) noexcept {
    uint64_t h = reinterpret_cast<uintptr_t>(v.VertexShader);
    h = (h * 0x9e3779b97f4a7c15ull) ^ reinterpret_cast<uintptr_t>(v.PixelShader);
    h = (h * 0x9e3779b97f4a7c15ull) ^ reinterpret_cast<uintptr_t>(v.InputLayout);
    h = (h * 0x9e3779b97f4a7c15ull) ^ reinterpret_cast<uintptr_t>(v.BlendState);
    h = (h * 0x9e3779b97f4a7c15ull) ^
        ((uint64_t)v.DepthStencilFormat | ((uint64_t)v.NumColorAttachments << 16) |
         ((uint64_t)v.TopologyClass << 24) | ((uint64_t)v.RasterizationEnabled << 28) |
         ((uint64_t)v.SampleCount << 32) | ((uint64_t)v.IndexBufferFormat << 40));
    h ^= reinterpret_cast<uintptr_t>(v.SOLayout) ^ (uint64_t)v.GSPassthrough ^ (uint64_t)v.SampleMask;
    for (unsigned i = 0; i < v.NumColorAttachments; i++)
      h = (h * 0x9e3779b97f4a7c15ull) ^ (uint64_t)v.ColorAttachmentFormats[i];
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdull;
    h ^= h >> 33;
    return static_cast<size_t>(h);
  }

  static inline bool
  equalsGraphicsPipelineDescExact(const MTL_GRAPHICS_PIPELINE_DESC &x, const MTL_GRAPHICS_PIPELINE_DESC &y) noexcept {
    if (x.VertexShader != y.VertexShader ||
        x.PixelShader != y.PixelShader ||
        x.InputLayout != y.InputLayout ||
        x.BlendState != y.BlendState ||
        x.NumColorAttachments != y.NumColorAttachments ||
        x.DepthStencilFormat != y.DepthStencilFormat ||
        x.TopologyClass != y.TopologyClass ||
        x.RasterizationEnabled != y.RasterizationEnabled ||
        x.SampleCount != y.SampleCount ||
        x.SampleMask != y.SampleMask ||
        x.SOLayout != y.SOLayout ||
        x.IndexBufferFormat != y.IndexBufferFormat ||
        x.GSPassthrough != y.GSPassthrough ||
        x.GeometryShader != y.GeometryShader ||
        x.HullShader != y.HullShader ||
        x.DomainShader != y.DomainShader ||
        x.GSStripTopology != y.GSStripTopology)
      return false;
    for (unsigned i = 0; i < x.NumColorAttachments; i++) {
      if (x.ColorAttachmentFormats[i] != y.ColorAttachmentFormats[i])
        return false;
    }
    return true;
  }

  MTLCompiledGraphicsPipeline *
  LookupGraphicsPipeline(MTL_GRAPHICS_PIPELINE_DESC &pipelineDesc) {
    size_t set_idx = hashGraphicsPipelineDescFast(pipelineDesc) & (kGraphicsPSOCacheSets - 1);
    auto &set = graphics_pso_cache_[set_idx];
    if (likely(set.ways[0].pipeline != nullptr && equalsGraphicsPipelineDescExact(set.ways[0].desc, pipelineDesc))) {
      set.next_victim = 1;
      if (unlikely(profileEnabled()))
        g_dxmt_profile.pso_hits.fetch_add(1, std::memory_order_relaxed);
      return set.ways[0].pipeline;
    }
    if (likely(set.ways[1].pipeline != nullptr && equalsGraphicsPipelineDescExact(set.ways[1].desc, pipelineDesc))) {
      set.next_victim = 0;
      if (unlikely(profileEnabled()))
        g_dxmt_profile.pso_hits.fetch_add(1, std::memory_order_relaxed);
      return set.ways[1].pipeline;
    }
    MTLCompiledGraphicsPipeline *pipeline = nullptr;
    if (FAILED(device->CreateGraphicsPipeline(&pipelineDesc, &pipeline)) || !pipeline)
      return nullptr;
    unsigned victim = set.next_victim & 1u;
    set.ways[victim].desc = pipelineDesc;
    set.ways[victim].pipeline = pipeline;
    set.next_victim = victim ^ 1u;
    return pipeline;
  }

  MTLCompiledComputePipeline *
  LookupComputePipeline(ManagedShader cs) {
    size_t slot = (reinterpret_cast<uintptr_t>(cs) >> 4) & (kComputePSOCacheSize - 1);
    auto &entry = compute_pso_cache_[slot];
    if (likely(entry.pipeline != nullptr && entry.shader == cs)) {
      if (unlikely(profileEnabled()))
        g_dxmt_profile.pso_hits.fetch_add(1, std::memory_order_relaxed);
      return entry.pipeline;
    }
    MTLCompiledComputePipeline *pipeline = nullptr;
    MTL_COMPUTE_PIPELINE_DESC desc{cs};
    if (FAILED(device->CreateComputePipeline(&desc, &pipeline)) || !pipeline)
      return nullptr;
    entry.shader = cs;
    entry.pipeline = pipeline;
    return pipeline;
  }

  template <bool IndexedDraw>
  DrawCallStatus
  FinalizeCurrentRenderPipeline() {
    if (state_.ShaderStages[PipelineStage::Hull].Shader) {
      return FinalizeTessellationRenderPipeline<IndexedDraw>();
    }
    SM50_INDEX_BUFFER_FORMAT expected_ib_fmt = IndexedDraw
        ? (state_.InputAssembler.IndexBufferFormat == DXGI_FORMAT_R32_UINT
               ? SM50_INDEX_BUFFER_FORMAT_UINT32
               : SM50_INDEX_BUFFER_FORMAT_UINT16)
        : SM50_INDEX_BUFFER_FORMAT_NONE;
    if (cmdbuf_state == CommandBufferState::RenderPipelineReady &&
        (!state_.ShaderStages[PipelineStage::Geometry].SOLayout ||
         active_pipeline_index_format_ == expected_ib_fmt))
      return DrawCallStatus::Ordinary;
    auto GS = GetManagedShader<PipelineStage::Geometry>();
    if (GS) {
      if (GS->reflection().GeometryShader.GSPassThrough == ~0u ||
          state_.ShaderStages[PipelineStage::Geometry].SOLayout) {
        return FinalizeGeometryRenderPipeline<IndexedDraw>();
      }
    }

    if (!SwitchToRenderEncoder()) {
      return DrawCallStatus::Invalid;
    }

    MTL_GRAPHICS_PIPELINE_DESC pipelineDesc;
    InitializeGraphicsPipelineDesc<IndexedDraw>(pipelineDesc);

    MTLCompiledGraphicsPipeline *pipeline = LookupGraphicsPipeline(pipelineDesc);
    if (unlikely(!pipeline)) {
      return DrawCallStatus::Invalid;
    }
    EmitST([pso = std::move(pipeline)](ArgumentEncodingContext& enc) {
      MTL_COMPILED_GRAPHICS_PIPELINE GraphicsPipeline{};
      pso->GetPipeline(&GraphicsPipeline); // may block
      if (!GraphicsPipeline.PipelineState) {
        enc.currentRenderEncoder()->pipeline_invalid = true;
        return;
      }
      auto &cmd = enc.encodeRenderCommand<wmtcmd_render_setpso>();
      cmd.type = WMTRenderCommandSetPSO;
      cmd.pso = GraphicsPipeline.PipelineState;
      enc.currentRenderEncoder()->pipeline_invalid = false;
      enc.currentRenderEncoder()->last_pso = GraphicsPipeline.PipelineState;
    });

    cmdbuf_state = CommandBufferState::RenderPipelineReady;
    active_pipeline_index_format_ = pipelineDesc.IndexBufferFormat;

    if (previous_render_pipeline_state != CommandBufferState::RenderPipelineReady) {
      state_.InputAssembler.VertexBuffers.set_dirty();
      state_.ShaderStages[PipelineStage::Vertex].ConstantBuffers.set_dirty();
      state_.ShaderStages[PipelineStage::Vertex].SRVs.set_dirty();
      state_.ShaderStages[PipelineStage::Vertex].Samplers.set_dirty();
      if (state_.StreamOutput.Targets.any_bound())
        state_.StreamOutput.Targets.set_dirty();
      previous_render_pipeline_state = CommandBufferState::RenderPipelineReady;
    }

    return DrawCallStatus::Ordinary;
  }

  template <bool IndexedDraw>
  DrawCallStatus
  PreDraw() {
    DrawCallStatus status;
    if constexpr (IndexedDraw) {
      if (!state_.InputAssembler.IndexBuffer)
        return DrawCallStatus::Invalid;
    }
    if (status = FinalizeCurrentRenderPipeline<IndexedDraw>(); status == DrawCallStatus::Invalid) {
      return status;
    }
    UpdateVertexBuffer();
    UpdateSOTargets();
    if (unlikely(!dirty_state.isClear())) {
      if (dirty_state.any(DirtyState::DepthStencilState)) {
        IMTLD3D11DepthStencilState *state =
            state_.OutputMerger.DepthStencilState ? state_.OutputMerger.DepthStencilState : default_depth_stencil_state;
        EmitST([state, stencil_ref = state_.OutputMerger.StencilRef](ArgumentEncodingContext& enc) {
          auto encoder = enc.currentRenderEncoder();
          auto &cmd = enc.encodeRenderCommand<wmtcmd_render_setdsso>();
          cmd.type = WMTRenderCommandSetDSSO;
          cmd.dsso = state->GetDepthStencilState(encoder->dsv_planar_flags);
          cmd.stencil_ref = stencil_ref;
        });
      } else if (dirty_state.any(DirtyState::StencilRef) && !dirty_state.any(DirtyState::BlendFactorAndStencilRef)) {
        EmitST([stencil_ref = state_.OutputMerger.StencilRef](ArgumentEncodingContext &enc) {
          auto &cmd = enc.encodeRenderCommand<wmtcmd_render_setstencilref>();
          cmd.type = WMTRenderCommandSetStencilRef;
          cmd.stencil_ref = stencil_ref;
        });
      }
      if (dirty_state.any(DirtyState::RasterizerState)) {
        IMTLD3D11RasterizerState *state =
            state_.Rasterizer.RasterizerState ? state_.Rasterizer.RasterizerState : default_rasterizer_state;
        EmitST([state](ArgumentEncodingContext& enc) {
          auto &cmd = enc.encodeRenderCommand<wmtcmd_render_setrasterizerstate>();
          cmd.type = WMTRenderCommandSetRasterizerState;
          state->SetupRasterizerState(cmd);
        });
      }
      if (dirty_state.any(DirtyState::BlendFactorAndStencilRef)) {
        EmitST([r = state_.OutputMerger.BlendFactor[0], g = state_.OutputMerger.BlendFactor[1],
              b = state_.OutputMerger.BlendFactor[2], a = state_.OutputMerger.BlendFactor[3],
              stencil_ref = state_.OutputMerger.StencilRef](ArgumentEncodingContext &enc) {
          auto &cmd = enc.encodeRenderCommand<wmtcmd_render_setblendcolor>();
          cmd.type = WMTRenderCommandSetBlendFactorAndStencilRef;
          cmd.red = r;
          cmd.green = g;
          cmd.blue = b;
          cmd.alpha = a;
          cmd.stencil_ref = stencil_ref;
        });
      }
      if (dirty_state.any(DirtyState::Viewport)) {
        uint32_t num_viewports = state_.Rasterizer.NumViewports;
        if (num_viewports > 0) {
          auto viewports = AllocateCommandDataUninitialized<WMTViewport>(num_viewports);
          for (unsigned i = 0; i < num_viewports; i++) {
            auto &d3dViewport = state_.Rasterizer.viewports[i];
            viewports[i] = {d3dViewport.TopLeftX, d3dViewport.TopLeftY, d3dViewport.Width,
                            d3dViewport.Height,   d3dViewport.MinDepth, d3dViewport.MaxDepth};
          }
          EmitST([viewports = std::move(viewports)](ArgumentEncodingContext &enc) {
            auto &cmd = enc.encodeRenderCommand<wmtcmd_render_setviewports>();
            cmd.type = WMTRenderCommandSetViewports;
            cmd.viewports.set(viewports.data());
            cmd.viewport_count = viewports.size();
          });
        }
      }
      if (dirty_state.any(DirtyState::Scissors)) {
        IMTLD3D11RasterizerState *current_rs =
            state_.Rasterizer.RasterizerState ? state_.Rasterizer.RasterizerState : default_rasterizer_state;
        bool allow_scissor = current_rs->IsScissorEnabled();
        uint32_t num_viewports = state_.Rasterizer.NumViewports;
        if (num_viewports > 0) {
          uint32_t num_rects = allow_scissor ? std::min<uint32_t>(num_viewports, state_.Rasterizer.NumScissorRects) : 0;
          auto d3d_rects = num_rects ? AllocateCommandDataUninitialized<D3D11_RECT>(num_rects)
                                     : moveonly_list<D3D11_RECT>(nullptr, 0);
          for (unsigned i = 0; i < num_rects; i++) {
            d3d_rects[i] = state_.Rasterizer.scissor_rects[i];
          }
          EmitST([d3d_rects = std::move(d3d_rects), num_viewports, allow_scissor](ArgumentEncodingContext &enc) {
            auto encoder = enc.currentRenderEncoder();
            uint32_t rt_w = encoder->render_target_width;
            uint32_t rt_h = encoder->render_target_height;
            auto *scissors = static_cast<WMTScissorRect *>(
                enc.allocate_cpu_heap(sizeof(WMTScissorRect) * num_viewports, alignof(WMTScissorRect))
            );
            auto rects = d3d_rects.span();
            for (unsigned i = 0; i < num_viewports; i++) {
              if (allow_scissor) {
                if (i < rects.size()) {
                  auto &d3d_rect = rects[i];
                  int64_t left = std::clamp<int64_t>(d3d_rect.left, 0, rt_w);
                  int64_t top = std::clamp<int64_t>(d3d_rect.top, 0, rt_h);
                  int64_t right = std::clamp<int64_t>(d3d_rect.right, left, rt_w);
                  int64_t bottom = std::clamp<int64_t>(d3d_rect.bottom, top, rt_h);
                  if (right > left && bottom > top) {
                    scissors[i] = {uint32_t(left), uint32_t(top), uint32_t(right - left), uint32_t(bottom - top)};
                  } else {
                    scissors[i] = {0, 0, 0, 0};
                  }
                } else {
                  scissors[i] = {0, 0, 0, 0};
                }
              } else {
                scissors[i] = {0, 0, rt_w, rt_h};
              }
            }
            auto &cmd = enc.encodeRenderCommand<wmtcmd_render_setscissorrects>();
            cmd.type = WMTRenderCommandSetScissorRects;
            cmd.scissor_rects.set(scissors);
            cmd.rect_count = num_viewports;
          });
        }
      }
      dirty_state.clrAll();
    }
    if (cmdbuf_state == CommandBufferState::TessellationRenderPipelineReady) {
      UploadShaderStageResourceBinding<PipelineStage::Vertex, PipelineKind::Tessellation>();
      UploadShaderStageResourceBinding<PipelineStage::Pixel, PipelineKind::Tessellation>();
      UploadShaderStageResourceBinding<PipelineStage::Hull, PipelineKind::Tessellation>();
      UploadShaderStageResourceBinding<PipelineStage::Domain, PipelineKind::Tessellation>();
    } else if (cmdbuf_state == CommandBufferState::GeometryRenderPipelineReady) {
      UploadShaderStageResourceBinding<PipelineStage::Vertex, PipelineKind::Geometry>();
      UploadShaderStageResourceBinding<PipelineStage::Pixel, PipelineKind::Geometry>();
      UploadShaderStageResourceBinding<PipelineStage::Geometry, PipelineKind::Geometry>();
    } else {
      UploadShaderStageResourceBinding<PipelineStage::Vertex, PipelineKind::Ordinary>();
      UploadShaderStageResourceBinding<PipelineStage::Pixel, PipelineKind::Ordinary>();
    }
    return status;
  }

  /**
  Assume we have all things needed to build PSO
  If the current encoder is not a compute encoder, switch to it.
  */
  bool
  FinalizeCurrentComputePipeline() {
    if (cmdbuf_state == CommandBufferState::ComputePipelineReady)
      return true;

    SwitchToComputeEncoder();

    auto CS = GetManagedShader<PipelineStage::Compute>();

    if (!CS) {
      ERR("Shader not found?");
      return false;
    }
    MTLCompiledComputePipeline *pipeline = LookupComputePipeline(CS);
    if (unlikely(!pipeline)) {
      return false;
    }

    EmitST([pso = std::move(pipeline),
            tg_size = WMTSize{CS->reflection().ThreadgroupSize[0],
                              CS->reflection().ThreadgroupSize[1],
                              CS->reflection().ThreadgroupSize[2]}](
               ArgumentEncodingContext &enc) {
      MTL_COMPILED_COMPUTE_PIPELINE ComputePipeline;
      pso->GetPipeline(&ComputePipeline); // may block
      if (!ComputePipeline.PipelineState) {
        return;
      }
      auto &cmd = enc.encodeComputeCommand<wmtcmd_compute_setpso>();
      cmd.type = WMTComputeCommandSetPSO;
      cmd.pso = ComputePipeline.PipelineState;
      cmd.threadgroup_size = tg_size;
    });

    cmdbuf_state = CommandBufferState::ComputePipelineReady;
    return true;
  }

  bool
  PreDispatch() {
    if (!FinalizeCurrentComputePipeline()) {
      return false;
    }
    UploadShaderStageResourceBinding<PipelineStage::Compute, PipelineKind::Ordinary>();
    return true;
  }

  void
  UpdateSOTargets() {
    if (!state_.ShaderStages[PipelineStage::Geometry].Shader)
      return;
    if (!state_.StreamOutput.Targets.any_dirty())
      return;
    if (!state_.StreamOutput.Targets.any_bound()) {
      state_.StreamOutput.Targets.clear_dirty();
      return;
    }

    if (cmdbuf_state == CommandBufferState::RenderPipelineReady) {
      if (!state_.ShaderStages[PipelineStage::Geometry].SOLayout) {
        state_.StreamOutput.Targets.clear_dirty();
        return;
      }
      auto offset = PreAllocateArgumentBuffer(16 /* size of two pointer */ * kStreamOutputSlots, 32);
      EmitST([=](ArgumentEncodingContext &enc) { enc.encodeStreamOutputBuffers<PipelineKind::Ordinary>(offset); });
    } else if (cmdbuf_state == CommandBufferState::TessellationRenderPipelineReady) {
      auto offset = PreAllocateArgumentBuffer(16 /* size of two pointer */ * kStreamOutputSlots, 32);
      EmitST([=](ArgumentEncodingContext &enc) { enc.encodeStreamOutputBuffers<PipelineKind::Tessellation>(offset); });
    } else if (cmdbuf_state == CommandBufferState::GeometryRenderPipelineReady) {
      if (!state_.ShaderStages[PipelineStage::Geometry].SOLayout) {
        state_.StreamOutput.Targets.clear_dirty();
        return;
      }
      auto offset = PreAllocateArgumentBuffer(16 /* size of two pointer */ * kStreamOutputSlots, 32);
      EmitST([=](ArgumentEncodingContext &enc) { enc.encodeStreamOutputBuffers<PipelineKind::Geometry>(offset); });
    }

    state_.StreamOutput.Targets.clear_dirty();
  }

  inline void
  RetainBufferInChunk(Buffer *buf) {
    if constexpr (ContextInternalState::is_immediate) {
      ctx_state.cmd_queue.RetainBuffer(buf);
    }
  }

  inline void
  RetainTextureInChunk(Texture *tex) {
    if constexpr (ContextInternalState::is_immediate) {
      ctx_state.cmd_queue.RetainTexture(tex);
    }
  }

  inline void
  RetainSamplerInChunk(Sampler *sampler) {
    if constexpr (ContextInternalState::is_immediate) {
      ctx_state.cmd_queue.RetainSampler(sampler);
    }
  }

  void
  RetainStateResourcesInChunk() {
    if constexpr (ContextInternalState::is_immediate) {
      for (const auto &[slot, element] : state_.InputAssembler.VertexBuffers) {
        RetainBufferInChunk(element.BufferPtr);
      }
      if (state_.InputAssembler.IndexBuffer) {
        RetainBufferInChunk(state_.InputAssembler.IndexBuffer->buffer().ptr());
      }
      for (const auto &stage : state_.ShaderStages) {
        for (const auto &[slot, entry] : stage.ConstantBuffers) {
          RetainBufferInChunk(entry.BufferPtr);
        }
        for (const auto &[slot, entry] : stage.Samplers) {
          if (entry.Sampler)
            RetainSamplerInChunk(entry.Sampler->samplerRef().ptr());
        }
        for (const auto &[slot, entry] : stage.SRVs) {
          if (auto *srv = entry.SRV.ptr()) {
            RetainBufferInChunk(srv->buffer_);
            RetainTextureInChunk(srv->texture_);
          }
        }
      }
    }
  }

  template <PipelineStage Stage>
  void RestoreEncodingContextStageState() {
      auto &ShaderStage = state_.ShaderStages[Stage];
      for (const auto &[slot, entry] : ShaderStage.ConstantBuffers) {
        if constexpr (ContextInternalState::is_immediate) {
          Buffer *buf = entry.BufferPtr;
          RetainBufferInChunk(buf);
          EmitST([slot, buf, offset = entry.FirstConstant << 4](ArgumentEncodingContext &enc) {
            enc.bindConstantBuffer<Stage>(slot, offset, buf);
          });
        } else {
          EmitST([=, buffer = entry.Buffer->buffer(), offset = entry.FirstConstant << 4](ArgumentEncodingContext &enc
               ) mutable { enc.bindConstantBuffer<Stage>(slot, offset, buffer.ptr()); });
        }
      }
      for (const auto &[slot, entry] : ShaderStage.Samplers) {
        if constexpr (ContextInternalState::is_immediate) {
          Sampler *samp = entry.Sampler->samplerRef().ptr();
          RetainSamplerInChunk(samp);
          EmitST([slot, samp](ArgumentEncodingContext &enc) {
            enc.bindSampler<Stage>(slot, samp);
          });
        } else {
          EmitST([=, sampler = entry.Sampler->samplerRef()](ArgumentEncodingContext &enc) mutable {
            enc.bindSampler<Stage>(slot, sampler.ptr());
          });
        }
      }
      for (const auto &[slot, entry] : ShaderStage.SRVs) {
        auto pView = entry.SRV.ptr();
        if constexpr (ContextInternalState::is_immediate) {
          if (pView->buffer_) {
            Buffer *buf = pView->buffer_;
            RetainBufferInChunk(buf);
            EmitST([slot, buf, viewId = pView->viewId(), slice = pView->bufferSlice()](ArgumentEncodingContext &enc) {
              enc.bindBuffer<Stage>(slot, buf, viewId, slice);
            });
          } else {
            Texture *tex = pView->texture_;
            RetainTextureInChunk(tex);
            EmitST([slot, tex, viewId = pView->viewId()](ArgumentEncodingContext &enc) {
              enc.bindTexture<Stage>(slot, tex, viewId);
            });
          }
        } else {
          if (auto buffer = pView->buffer()) {
            EmitST([=, buffer = std::move(buffer), viewId = pView->viewId(),
                  slice = pView->bufferSlice()](ArgumentEncodingContext &enc) mutable {
              enc.bindBuffer<Stage>(slot, buffer.ptr(), viewId, slice);
            });
          } else {
            EmitST([=, texture = pView->texture(), viewId = pView->viewId()](ArgumentEncodingContext &enc) mutable {
              enc.bindTexture<Stage>(slot, texture.ptr(), viewId);
            });
          }
        }
      }
  }

  void
  RestoreEncodingContextState() {
    for (const auto &[slot, element] : state_.InputAssembler.VertexBuffers) {
      if constexpr (ContextInternalState::is_immediate) {
        Buffer *buf = element.BufferPtr;
        RetainBufferInChunk(buf);
        EmitST([slot, buf, offset = element.Offset, stride = element.Stride](ArgumentEncodingContext &enc) {
          enc.bindVertexBuffer(slot, offset, stride, buf);
        });
      } else {
        EmitST([=, buffer = element.Buffer->buffer(), offset = element.Offset,
              stride = element.Stride](ArgumentEncodingContext &enc) mutable {
          enc.bindVertexBuffer(slot, offset, stride, buffer.ptr());
        });
      }
    }

    if (state_.InputAssembler.IndexBuffer) {
      if constexpr (ContextInternalState::is_immediate) {
        Buffer *buf = state_.InputAssembler.IndexBuffer->buffer().ptr();
        RetainBufferInChunk(buf);
        EmitST([buf](ArgumentEncodingContext &enc) {
          enc.bindIndexBuffer(buf);
        });
      } else {
        EmitST([buffer = state_.InputAssembler.IndexBuffer->buffer()](ArgumentEncodingContext &enc) mutable {
          enc.bindIndexBuffer(buffer.ptr());
        });
      }
    }

    {
      RestoreEncodingContextStageState<PipelineStage::Vertex>();
      RestoreEncodingContextStageState<PipelineStage::Pixel>();
      RestoreEncodingContextStageState<PipelineStage::Geometry>();
      RestoreEncodingContextStageState<PipelineStage::Hull>();
      RestoreEncodingContextStageState<PipelineStage::Domain>();
      RestoreEncodingContextStageState<PipelineStage::Compute>();
    }

    for (const auto &[slot, entry] : state_.OutputMerger.UAVs) {
      auto pUAV = entry.View.ptr();
      if (auto buffer = pUAV->buffer()) {
        EmitST([=, buffer = std::move(buffer), viewId = pUAV->viewId(), counter = pUAV->counter(),
              slice = pUAV->bufferSlice()](ArgumentEncodingContext &enc) mutable {
          enc.bindOutputBuffer<PipelineStage::Pixel>(slot, forward_rc(buffer), viewId, forward_rc(counter), slice);
        });
      } else {
        EmitST([=, texture = pUAV->texture(), viewId = pUAV->viewId()](ArgumentEncodingContext &enc) mutable {
          enc.bindOutputTexture<PipelineStage::Pixel>(slot, forward_rc(texture), viewId);
        });
      }
    }
    for (const auto &[slot, entry] : state_.ComputeStageUAV.UAVs) {
      auto pUAV = entry.View.ptr();
      if (auto buffer = pUAV->buffer()) {
        EmitST([=, buffer = std::move(buffer), viewId = pUAV->viewId(), counter = pUAV->counter(),
              slice = pUAV->bufferSlice()](ArgumentEncodingContext &enc) mutable {
          enc.bindOutputBuffer<PipelineStage::Compute>(slot, forward_rc(buffer), viewId, forward_rc(counter), slice);
        });
      } else {
        EmitST([=, texture = pUAV->texture(), viewId = pUAV->viewId()](ArgumentEncodingContext &enc) mutable {
          enc.bindOutputTexture<PipelineStage::Compute>(slot, forward_rc(texture), viewId);
        });
      }
    }
  }

  void ResetEncodingContextState() {
    InvalidateCurrentPass(true);
    // TODO: optimize by clearing only bound resource
    EmitST([](ArgumentEncodingContext& enc) {
      enc.clearState();
    });
    RetainStateResourcesInChunk();
  }

  void ResetD3D11ContextState() {
    state_ = {};
  }

protected:
  MTLD3D11Device *device;
  CommandBufferState cmdbuf_state = CommandBufferState::Idle;
  CommandBufferState previous_render_pipeline_state = CommandBufferState::Idle;
  SM50_INDEX_BUFFER_FORMAT active_pipeline_index_format_ = SM50_INDEX_BUFFER_FORMAT_NONE;
  bool uav_overlap_active_ = false;
  ContextInternalState &ctx_state;
  ContextInternalState::device_mutex_t &mutex;

  IMTLD3D11RasterizerState *default_rasterizer_state;
  IMTLD3D11DepthStencilState *default_depth_stencil_state;
  IMTLD3D11BlendState *default_blend_state;

public:
  enum class DirtyState {
    DepthStencilState,
    RasterizerState,
    BlendFactorAndStencilRef,
    StencilRef,
    Viewport,
    Scissors,
  };

  Flags<DirtyState> dirty_state = 0;

#pragma endregion

protected:
  D3D11ContextState state_;
  D3D11UserDefinedAnnotation annotation_;
  MTLD3D11ContextExt<ContextInternalState> ext_;
  uint64_t max_object_threadgroups_;
  uint32_t gs_max_object_threads_;

public:
  MTLD3D11DeviceContextImplBase(MTLD3D11Device *pDevice, ContextInternalState &ctx_state, ContextInternalState::device_mutex_t &mutex) :
      MTLD3D11DeviceChild(pDevice),
      device(pDevice),
      ctx_state(ctx_state),
      mutex(mutex),
      state_(),
      annotation_(this),
      ext_(this) {
    pDevice->CreateRasterizerState2(&kDefaultRasterizerDesc, (ID3D11RasterizerState2 **)&default_rasterizer_state);
    pDevice->CreateBlendState1(&kDefaultBlendDesc, (ID3D11BlendState1 **)&default_blend_state);
    pDevice->CreateDepthStencilState(
        &kDefaultDepthStencilDesc, (ID3D11DepthStencilState **)&default_depth_stencil_state
    );
    /* we don't need the extra reference as they are always valid */
    default_rasterizer_state->Release();
    default_blend_state->Release();
    default_depth_stencil_state->Release();

    max_object_threadgroups_ = m_parent->GetDXMTDevice().maxObjectThreadgroups();
    gs_max_object_threads_ = m_parent->GetMTLDevice().supportsFamily(WMTGPUFamilyApple9) ? 512u : 256u;
  }
};

template <typename ContextInternalState>
class MTLD3D11ContextExt : public IMTLD3D11ContextExt1 {
  class CachedTemporalScaler {
  public:
    WMTPixelFormat color_pixel_format;
    WMTPixelFormat output_pixel_format;
    WMTPixelFormat depth_pixel_format;
    WMTPixelFormat motion_vector_pixel_format;
    bool auto_exposure;
    uint32_t input_width;
    uint32_t input_height;
    uint32_t output_width;
    uint32_t output_height;
    Rc<TemporalScaler> scaler;
    Rc<Texture> mv_downscaled;
  };
public:
  MTLD3D11ContextExt(MTLD3D11DeviceContextImplBase<ContextInternalState> *context) : ctx_(context){};

  HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid,
                                           void **ppvObject) final {
    return ctx_->QueryInterface(riid, ppvObject);
  }

  ULONG STDMETHODCALLTYPE AddRef() final { return ctx_->AddRef(); }

  ULONG STDMETHODCALLTYPE Release() final { return ctx_->Release(); }

  WMTPixelFormat GetCorrectMotionVectorFormat(WMTPixelFormat format) {
    switch (format) {
    case WMTPixelFormatRG16Uint:
    case WMTPixelFormatRG16Float:
    case WMTPixelFormatRG16Sint:
    case WMTPixelFormatRG16Snorm:
    case WMTPixelFormatRG16Unorm:
      return WMTPixelFormatRG16Float;
    case WMTPixelFormatRG32Uint:
    case WMTPixelFormatRG32Float:
    case WMTPixelFormatRG32Sint:
      return WMTPixelFormatRG32Float;
    case WMTPixelFormatRGBA16Sint:
    case WMTPixelFormatRGBA16Snorm:
    case WMTPixelFormatRGBA16Uint:
    case WMTPixelFormatRGBA16Unorm:
    case WMTPixelFormatRGBA16Float:
      return WMTPixelFormatRGBA16Float;
    default:
      break;
    }
    return WMTPixelFormatInvalid;
  }

  void STDMETHODCALLTYPE TemporalUpscale(const MTL_TEMPORAL_UPSCALE_D3D11_DESC *pDesc) final {
    std::lock_guard<typename ContextInternalState::device_mutex_t> lock(ctx_->mutex);
    Rc<Texture> input, output, depth, motion_vector, exposure;
    if (!(input = static_cast<D3D11ResourceCommon *>(pDesc->Color)->texture()))
      return;
    if (!(output = static_cast<D3D11ResourceCommon *>(pDesc->Output)->texture()))
      return;
    if (!(depth = static_cast<D3D11ResourceCommon *>(pDesc->Depth)->texture()))
      return;
    if (!(motion_vector = static_cast<D3D11ResourceCommon *>(pDesc->MotionVector)->texture()))
      return;
    if (pDesc->ExposureTexture && !(exposure = static_cast<D3D11ResourceCommon *>(pDesc->ExposureTexture)->texture()))
      return;

    WMTPixelFormat motion_vector_format = GetCorrectMotionVectorFormat(motion_vector->pixelFormat());
    if (motion_vector_format == WMTPixelFormatInvalid) {
      ERR("TemporalUpscale: invalid motion vector format ", motion_vector->pixelFormat());
      return;
    }

    Rc<TemporalScaler> scaler;
    Rc<Texture> mv_downscaled;

    for(CachedTemporalScaler& entry: scaler_cache_) {
      if(pDesc->AutoExposure != entry.auto_exposure) continue;
      if(input->width() != entry.input_width) continue;
      if(input->height() != entry.input_height) continue;
      if(output->width() != entry.output_width) continue;
      if(output->height() != entry.output_height) continue;
      if(input->pixelFormat() != entry.color_pixel_format) continue;
      if(output->pixelFormat() != entry.output_pixel_format) continue;
      if(depth->pixelFormat() != entry.depth_pixel_format) continue;
      if(motion_vector_format != entry.motion_vector_pixel_format) continue;
      if(pDesc->MotionVectorInDisplayRes != (entry.mv_downscaled != nullptr)) continue;

      scaler = entry.scaler;
      mv_downscaled = entry.mv_downscaled;
      break;
    }

    if (!scaler) {
      CachedTemporalScaler scaler_entry;
      scaler_entry.color_pixel_format = input->pixelFormat();
      scaler_entry.output_pixel_format = output->pixelFormat();
      scaler_entry.depth_pixel_format = depth->pixelFormat();
      scaler_entry.motion_vector_pixel_format = motion_vector_format;
      WMTFXTemporalScalerInfo info;
      info.color_format = scaler_entry.color_pixel_format;
      info.output_format = scaler_entry.output_pixel_format;
      info.depth_format = scaler_entry.depth_pixel_format;
      info.motion_format = motion_vector_format;
      scaler_entry.auto_exposure = pDesc->AutoExposure;
      scaler_entry.input_width = input->width();
      scaler_entry.input_height = input->height();
      scaler_entry.output_width = output->width();
      scaler_entry.output_height = output->height();
      info.auto_exposure = scaler_entry.auto_exposure;
      info.input_width = scaler_entry.input_width;
      info.input_height = scaler_entry.input_height;
      info.output_width = scaler_entry.output_width;
      info.output_height = scaler_entry.output_height;
      info.input_content_properties_enabled = true;
      info.input_content_min_scale = 1.0f;
      info.input_content_max_scale =  3.0f;
      info.requires_synchronous_initialization = true;
      scaler_entry.scaler = new TemporalScaler(ctx_->device->GetMTLDevice(), info);
      if (pDesc->MotionVectorInDisplayRes) {
        WMTTextureInfo tex_info;
        tex_info.width = scaler_entry.input_width;
        tex_info.height = scaler_entry.input_height;
        tex_info.depth = 1;
        tex_info.array_length = 1;
        tex_info.mipmap_level_count = 1;
        tex_info.pixel_format = motion_vector_format;
        tex_info.sample_count = 1;
        tex_info.type = WMTTextureType2D;
        tex_info.usage = WMTTextureUsageShaderRead | WMTTextureUsageShaderWrite;
        tex_info.options = WMTResourceStorageModePrivate;
        scaler_entry.mv_downscaled = new Texture(tex_info, this->ctx_->device->GetMTLDevice());
        mv_downscaled = scaler_entry.mv_downscaled;
        Flags<TextureAllocationFlag> flags;
        flags.set(TextureAllocationFlag::GpuPrivate);
        mv_downscaled->rename(mv_downscaled->allocate(flags));
      }
      scaler = scaler_entry.scaler;
      scaler_cache_.push_back(std::move(scaler_entry));
      // to simplify implementation, the created scalers are never destroyed
      // as they are not expected to be created frequently
    }

    ctx_->InvalidateCurrentPass();
    ctx_->EmitOP([input = std::move(input), output = std::move(output),
                  depth = std::move(depth),
                  motion_vector = std::move(motion_vector),
                  exposure = std::move(exposure), scaler = std::move(scaler),
                  props =
                      WMTFXTemporalScalerProps{
                          pDesc->InputContentWidth,
                          pDesc->InputContentHeight,
                          (bool)pDesc->InReset,
                          (bool)pDesc->DepthReversed,
                          pDesc->MotionVectorScaleX,
                          pDesc->MotionVectorScaleY,
                          pDesc->JitterOffsetX,
                          pDesc->JitterOffsetY,
                          pDesc->PreExposure,
                      },
                  motion_vector_format, mv_downscaled = std::move(mv_downscaled)
                ](ArgumentEncodingContext &enc) mutable {
      auto mv_view = motion_vector->createView(
          {.format = motion_vector_format,
           .type = WMTTextureType2D,
           .firstMiplevel = 0,
           .miplevelCount = 1,
           .firstArraySlice = 0,
           .arraySize = 1});
      auto &scaler_info = enc.currentFrameStatistics().last_scaler_info;
      scaler_info.type = ScalerType::Temporal;
      scaler_info.auto_exposure = exposure == nullptr;
      scaler_info.input_width = props.input_content_width;
      scaler_info.input_height = props.input_content_height;
      scaler_info.output_width = output->width();
      scaler_info.output_height = output->height();

      scaler_info.motion_vector_highres = mv_downscaled != nullptr;

      if (scaler_info.motion_vector_highres) {
        enc.mv_scale_cmd.dispatch(
            motion_vector, mv_view, mv_downscaled, 0, props.motion_vector_scale_x, props.motion_vector_scale_y
        );
        WMTFXTemporalScalerProps new_props = props;
        new_props.motion_vector_scale_x = 1.0;
        new_props.motion_vector_scale_y = 1.0;
        enc.upscaleTemporal(input, output, depth, mv_downscaled, mv_downscaled->fullView, exposure, scaler, new_props);
      } else {
        enc.upscaleTemporal(input, output, depth, motion_vector, mv_view, exposure, scaler, props);
      }
    });
  }

  void STDMETHODCALLTYPE BeginUAVOverlap() final {
    std::lock_guard<typename ContextInternalState::device_mutex_t> lock(ctx_->mutex);
    ctx_->uav_overlap_active_ = true;
    ctx_->EmitOP([](ArgumentEncodingContext &enc) {
      enc.setIntrapassBarrierControl(kIntrapassControlBitIgnoreUAVWaW);
    });
  }

  void STDMETHODCALLTYPE EndUAVOverlap() final {
    std::lock_guard<typename ContextInternalState::device_mutex_t> lock(ctx_->mutex);
    ctx_->uav_overlap_active_ = false;
    ctx_->EmitOP([](ArgumentEncodingContext &enc) {
      enc.setIntrapassBarrierControl(0);
    });
  }

  virtual HRESULT STDMETHODCALLTYPE
  CheckFeatureSupport(MTL_FEATURE Feature, void *pFeatureSupportData, UINT FeatureSupportDataSize) final {
    if (!pFeatureSupportData)
      return E_INVALIDARG;
    switch (Feature) {
    case MTL_FEATURE_METALFX_TEMPORAL_SCALER: {
      if (FeatureSupportDataSize != sizeof(BOOL))
        return E_INVALIDARG;
      *reinterpret_cast<BOOL *>(pFeatureSupportData) = ctx_->device->GetMTLDevice().supportsFXTemporalScaler();
      return S_OK;
    }
    }
    return E_INVALIDARG;
  };

private:

  MTLD3D11DeviceContextImplBase<ContextInternalState> *ctx_;
  std::vector<CachedTemporalScaler> scaler_cache_;
};

struct used_dynamic_buffer {
  Rc<DynamicBuffer> buffer;
  Rc<BufferAllocation> allocation;
  uint32_t suballocation;
  bool latest;
};

struct used_dynamic_lineartexture {
  Rc<DynamicLinearTexture> texture;
  Rc<TextureAllocation> allocation;
  bool latest;
};

class MTLD3D11CommandList : public ManagedDeviceChild<ID3D11CommandList> {
public:
  MTLD3D11CommandList(MTLD3D11Device *pDevice, MTLD3D11CommandListPoolBase *pPool, UINT context_flag) :
      ManagedDeviceChild(pDevice),
      context_flag(context_flag),
      cmdlist_pool(pPool),
      staging_allocator({pDevice->GetMTLDevice(), WMTResourceOptionCPUCacheModeWriteCombined |
                                       WMTResourceHazardTrackingModeUntracked |
                                       (pDevice->GetMTLDevice().hasUnifiedMemory() ? WMTResourceStorageModeShared : WMTResourceStorageModeManaged),
                                       false, pDevice->GetDXMTDevice().queue().Residency()
      }),
      cpu_command_allocator({}) {};

  ~MTLD3D11CommandList() {
    Reset();
  }

  void Recycle() final {
    Reset();
    cmdlist_pool->RecycleCommandList(this);
  }

  void
  Reset() {
    auto current_seq_id = m_parent->GetDXMTDevice().queue().CurrentSeqId();

    while (!used_dynamic_buffers.empty()) {
      auto &buffer = used_dynamic_buffers.back();
      buffer.buffer->recycle(current_seq_id, std::move(buffer.allocation));
      used_dynamic_buffers.pop_back();
    }
    while (!used_dynamic_lineartextures.empty()) {
      auto &texture = used_dynamic_lineartextures.back();
      texture.texture->recycle(current_seq_id, std::move(texture.allocation));
      used_dynamic_lineartextures.pop_back();
    }
    read_staging_resources.clear();
    written_staging_resources.clear();
    visibility_query_count = 0;
    issued_visibility_query.clear();
    issued_event_query.clear();
    issued_timestamp_query.clear();
    list.reset();
    staging_allocator.free_blocks(~0uLL);
    cpu_command_allocator.free_blocks(~0uLL);

    promote_flush = false;
  };

  HRESULT
  STDMETHODCALLTYPE
  QueryInterface(REFIID riid, void **ppvObject) override {
    if (ppvObject == nullptr)
      return E_POINTER;

    *ppvObject = nullptr;

    if (riid == __uuidof(IUnknown) || riid == __uuidof(ID3D11DeviceChild) || riid == __uuidof(ID3D11CommandList)) {
      *ppvObject = ref(this);
      return S_OK;
    }

    if (logQueryInterfaceError(__uuidof(ID3D11CommandList), riid)) {
      WARN("D3D11CommandList: Unknown interface query ", str::format(riid));
    }
    return E_NOINTERFACE;
  }

  UINT
  STDMETHODCALLTYPE
  GetContextFlags() override {
    return context_flag;
  };

#pragma region DeferredContext-related

  template <typename T>
  moveonly_list<T>
  AllocateCommandData(size_t n) {
    return moveonly_list<T>((T *)allocate_cpu_heap(sizeof(T) * n, alignof(T)), n);
  }

  template <typename T>
  moveonly_list<T>
  AllocateCommandDataUninitialized(size_t n) {
    return moveonly_list<T>((T *)allocate_cpu_heap(sizeof(T) * n, alignof(T)), n, uninitialized_list);
  }

  std::tuple<WMT::Buffer, uint64_t, void *>
  AllocateStagingBuffer(size_t size, size_t alignment) {
    auto [block, offset] = staging_allocator.allocate(1, 0, size, alignment);
    return {block.buffer, offset, block.mapped_address ? ptr_add(block.mapped_address, offset) : nullptr};
  }

  void *
  allocate_cpu_heap(size_t size, size_t alignment) {
    auto [block, offset] = cpu_command_allocator.allocate(1, 0, size, alignment);
    return ptr_add(block.ptr, offset);
  }

  template <typename T>
  T *
  allocate_cpu_heap() {
    return (T *)allocate_cpu_heap(sizeof(T), alignof(T));
  }

  template <CommandWithContext<ArgumentEncodingContext> cmd>
  void Emit(cmd &&fn) {
    list.emit(std::forward<cmd>(fn),
              allocate_cpu_heap(list.calculateCommandSize<cmd>(), 16));
  }

#pragma endregion

#pragma region ImmediateContext-related

  void Execute(ArgumentEncodingContext& ctx) {
    list.execute(ctx);
  };

#pragma endregion

  bool promote_flush = false;

  std::vector<used_dynamic_buffer> used_dynamic_buffers;
  std::vector<used_dynamic_lineartexture> used_dynamic_lineartextures;
  std::vector<Rc<StagingResource>> read_staging_resources;
  std::vector<Rc<StagingResource>> written_staging_resources;
  uint32_t visibility_query_count = 0;
  std::vector<std::pair<Com<MTLD3D11OcclusionQuery>, uint32_t>> issued_visibility_query;
  std::vector<Com<MTLD3D11EventQuery>> issued_event_query;
  std::vector<Com<MTLD3D11TimestampQuery>> issued_timestamp_query;

private:
  UINT context_flag;
  MTLD3D11CommandListPoolBase *cmdlist_pool;

  CommandList<ArgumentEncodingContext> list;

  RingBumpState<StagingBufferBlockAllocator, kStagingBlockSizeForDeferredContext> staging_allocator;
  RingBumpState<HostBufferBlockAllocator, kStagingBlockSizeForDeferredContext, dxmt::null_mutex> cpu_command_allocator; 

};

} // namespace dxmt