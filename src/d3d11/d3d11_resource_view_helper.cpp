#include "dxmt_format.hpp"
#include "d3d11_resource.hpp"

#include <algorithm>

namespace dxmt {

namespace {

bool
ValidateAndNormalizeMipRange(uint32_t miplevelCount, uint32_t mostDetailedMip, uint32_t &mipLevels) {
  if (miplevelCount == 0 || mostDetailedMip >= miplevelCount)
    return false;
  uint32_t remaining = miplevelCount - mostDetailedMip;
  if (~mipLevels == 0)
    mipLevels = remaining;
  if (mipLevels == 0 || mipLevels > remaining)
    return false;
  return true;
}

bool
ValidateMipSlice(uint32_t miplevelCount, uint32_t mipSlice) {
  return miplevelCount > 0 && mipSlice < miplevelCount;
}

bool
ValidateAndNormalizeSliceRange(uint32_t texArraySize, uint32_t firstArraySlice, uint32_t &viewArraySize) {
  if (texArraySize == 0 || firstArraySlice >= texArraySize)
    return false;
  uint32_t remaining = texArraySize - firstArraySlice;
  if (~viewArraySize == 0)
    viewArraySize = remaining;
  if (viewArraySize == 0 || viewArraySize > remaining)
    return false;
  return true;
}

bool
ValidateAndNormalizeCubeRange(uint32_t texArraySize, uint32_t first2DArrayFace, uint32_t &numCubes) {
  if (texArraySize < 6 || first2DArrayFace >= texArraySize)
    return false;
  uint32_t maxCubes = (texArraySize - first2DArrayFace) / 6;
  if (~numCubes == 0)
    numCubes = maxCubes;
  if (numCubes == 0 || numCubes > maxCubes)
    return false;
  return true;
}

bool
ValidateAndNormalize3DRange(
    uint32_t miplevelCount, uint32_t depth, uint32_t mipSlice,
    uint32_t firstWSlice, uint32_t &wSize, uint32_t &mipDepthOut
) {
  if (!ValidateMipSlice(miplevelCount, mipSlice) || depth == 0)
    return false;
  uint32_t mipDepth = mipSlice >= 32 ? 1u : std::max(depth >> mipSlice, 1u);
  if (!ValidateAndNormalizeSliceRange(mipDepth, firstWSlice, wSize))
    return false;
  mipDepthOut = mipDepth;
  return true;
}

void
GetEffectiveTextureBounds(
    D3D11_RESOURCE_DIMENSION resourceDimension, unsigned miplevelCount, unsigned arraySize, Texture *pTexture,
    uint32_t &mipCountOut, uint32_t &sliceCountOut
) {
  mipCountOut = std::min<uint32_t>(miplevelCount, pTexture->miplevelCount());
  if (resourceDimension == D3D11_RESOURCE_DIMENSION_TEXTURE3D) {
    sliceCountOut = std::min<uint32_t>(arraySize, pTexture->depth());
  } else {
    sliceCountOut = std::min<uint32_t>(arraySize, pTexture->arrayLength());
  }
}

bool
IsPureTypelessFormat(DXGI_FORMAT format) {
  switch (format) {
  case DXGI_FORMAT_R32G32B32A32_TYPELESS:
  case DXGI_FORMAT_R32G32B32_TYPELESS:
  case DXGI_FORMAT_R16G16B16A16_TYPELESS:
  case DXGI_FORMAT_R32G32_TYPELESS:
  case DXGI_FORMAT_R32G8X24_TYPELESS:
  case DXGI_FORMAT_R10G10B10A2_TYPELESS:
  case DXGI_FORMAT_R8G8B8A8_TYPELESS:
  case DXGI_FORMAT_R16G16_TYPELESS:
  case DXGI_FORMAT_R32_TYPELESS:
  case DXGI_FORMAT_R24G8_TYPELESS:
  case DXGI_FORMAT_R8G8_TYPELESS:
  case DXGI_FORMAT_R16_TYPELESS:
  case DXGI_FORMAT_R8_TYPELESS:
  case DXGI_FORMAT_BC1_TYPELESS:
  case DXGI_FORMAT_BC2_TYPELESS:
  case DXGI_FORMAT_BC3_TYPELESS:
  case DXGI_FORMAT_BC4_TYPELESS:
  case DXGI_FORMAT_BC5_TYPELESS:
  case DXGI_FORMAT_B8G8R8A8_TYPELESS:
  case DXGI_FORMAT_B8G8R8X8_TYPELESS:
  case DXGI_FORMAT_BC6H_TYPELESS:
  case DXGI_FORMAT_BC7_TYPELESS:
    return true;
  default:
    return false;
  }
}

DXGI_FORMAT
GetTypelessFormatFamily(DXGI_FORMAT format) {
  switch (format) {
  case DXGI_FORMAT_R32G32B32A32_TYPELESS:
  case DXGI_FORMAT_R32G32B32A32_FLOAT:
  case DXGI_FORMAT_R32G32B32A32_UINT:
  case DXGI_FORMAT_R32G32B32A32_SINT:
    return DXGI_FORMAT_R32G32B32A32_TYPELESS;

  case DXGI_FORMAT_R32G32B32_TYPELESS:
  case DXGI_FORMAT_R32G32B32_FLOAT:
  case DXGI_FORMAT_R32G32B32_UINT:
  case DXGI_FORMAT_R32G32B32_SINT:
    return DXGI_FORMAT_R32G32B32_TYPELESS;

  case DXGI_FORMAT_R16G16B16A16_TYPELESS:
  case DXGI_FORMAT_R16G16B16A16_FLOAT:
  case DXGI_FORMAT_R16G16B16A16_UNORM:
  case DXGI_FORMAT_R16G16B16A16_UINT:
  case DXGI_FORMAT_R16G16B16A16_SNORM:
  case DXGI_FORMAT_R16G16B16A16_SINT:
    return DXGI_FORMAT_R16G16B16A16_TYPELESS;

  case DXGI_FORMAT_R32G32_TYPELESS:
  case DXGI_FORMAT_R32G32_FLOAT:
  case DXGI_FORMAT_R32G32_UINT:
  case DXGI_FORMAT_R32G32_SINT:
    return DXGI_FORMAT_R32G32_TYPELESS;

  case DXGI_FORMAT_R32G8X24_TYPELESS:
  case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:
  case DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS:
  case DXGI_FORMAT_X32_TYPELESS_G8X24_UINT:
    return DXGI_FORMAT_R32G8X24_TYPELESS;

  case DXGI_FORMAT_R10G10B10A2_TYPELESS:
  case DXGI_FORMAT_R10G10B10A2_UNORM:
  case DXGI_FORMAT_R10G10B10A2_UINT:
    return DXGI_FORMAT_R10G10B10A2_TYPELESS;

  case DXGI_FORMAT_R8G8B8A8_TYPELESS:
  case DXGI_FORMAT_R8G8B8A8_UNORM:
  case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
  case DXGI_FORMAT_R8G8B8A8_UINT:
  case DXGI_FORMAT_R8G8B8A8_SNORM:
  case DXGI_FORMAT_R8G8B8A8_SINT:
    return DXGI_FORMAT_R8G8B8A8_TYPELESS;

  case DXGI_FORMAT_R16G16_TYPELESS:
  case DXGI_FORMAT_R16G16_FLOAT:
  case DXGI_FORMAT_R16G16_UNORM:
  case DXGI_FORMAT_R16G16_UINT:
  case DXGI_FORMAT_R16G16_SNORM:
  case DXGI_FORMAT_R16G16_SINT:
    return DXGI_FORMAT_R16G16_TYPELESS;

  case DXGI_FORMAT_R32_TYPELESS:
  case DXGI_FORMAT_D32_FLOAT:
  case DXGI_FORMAT_R32_FLOAT:
  case DXGI_FORMAT_R32_UINT:
  case DXGI_FORMAT_R32_SINT:
    return DXGI_FORMAT_R32_TYPELESS;

  case DXGI_FORMAT_R24G8_TYPELESS:
  case DXGI_FORMAT_D24_UNORM_S8_UINT:
  case DXGI_FORMAT_R24_UNORM_X8_TYPELESS:
  case DXGI_FORMAT_X24_TYPELESS_G8_UINT:
    return DXGI_FORMAT_R24G8_TYPELESS;

  case DXGI_FORMAT_R8G8_TYPELESS:
  case DXGI_FORMAT_R8G8_UNORM:
  case DXGI_FORMAT_R8G8_UINT:
  case DXGI_FORMAT_R8G8_SNORM:
  case DXGI_FORMAT_R8G8_SINT:
    return DXGI_FORMAT_R8G8_TYPELESS;

  case DXGI_FORMAT_R16_TYPELESS:
  case DXGI_FORMAT_R16_FLOAT:
  case DXGI_FORMAT_D16_UNORM:
  case DXGI_FORMAT_R16_UNORM:
  case DXGI_FORMAT_R16_UINT:
  case DXGI_FORMAT_R16_SNORM:
  case DXGI_FORMAT_R16_SINT:
    return DXGI_FORMAT_R16_TYPELESS;

  case DXGI_FORMAT_R8_TYPELESS:
  case DXGI_FORMAT_R8_UNORM:
  case DXGI_FORMAT_R8_UINT:
  case DXGI_FORMAT_R8_SNORM:
  case DXGI_FORMAT_R8_SINT:
    return DXGI_FORMAT_R8_TYPELESS;

  case DXGI_FORMAT_BC1_TYPELESS:
  case DXGI_FORMAT_BC1_UNORM:
  case DXGI_FORMAT_BC1_UNORM_SRGB:
    return DXGI_FORMAT_BC1_TYPELESS;

  case DXGI_FORMAT_BC2_TYPELESS:
  case DXGI_FORMAT_BC2_UNORM:
  case DXGI_FORMAT_BC2_UNORM_SRGB:
    return DXGI_FORMAT_BC2_TYPELESS;

  case DXGI_FORMAT_BC3_TYPELESS:
  case DXGI_FORMAT_BC3_UNORM:
  case DXGI_FORMAT_BC3_UNORM_SRGB:
    return DXGI_FORMAT_BC3_TYPELESS;

  case DXGI_FORMAT_BC4_TYPELESS:
  case DXGI_FORMAT_BC4_UNORM:
  case DXGI_FORMAT_BC4_SNORM:
    return DXGI_FORMAT_BC4_TYPELESS;

  case DXGI_FORMAT_BC5_TYPELESS:
  case DXGI_FORMAT_BC5_UNORM:
  case DXGI_FORMAT_BC5_SNORM:
    return DXGI_FORMAT_BC5_TYPELESS;

  case DXGI_FORMAT_B8G8R8A8_TYPELESS:
  case DXGI_FORMAT_B8G8R8A8_UNORM:
  case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
    return DXGI_FORMAT_B8G8R8A8_TYPELESS;

  case DXGI_FORMAT_B8G8R8X8_TYPELESS:
  case DXGI_FORMAT_B8G8R8X8_UNORM:
  case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB:
    return DXGI_FORMAT_B8G8R8X8_TYPELESS;

  case DXGI_FORMAT_BC6H_TYPELESS:
  case DXGI_FORMAT_BC6H_UF16:
  case DXGI_FORMAT_BC6H_SF16:
    return DXGI_FORMAT_BC6H_TYPELESS;

  case DXGI_FORMAT_BC7_TYPELESS:
  case DXGI_FORMAT_BC7_UNORM:
  case DXGI_FORMAT_BC7_UNORM_SRGB:
    return DXGI_FORMAT_BC7_TYPELESS;

  default:
    return DXGI_FORMAT_UNKNOWN;
  }
}

bool
IsDepthStencilViewFormat(DXGI_FORMAT format) {
  switch (format) {
  case DXGI_FORMAT_D16_UNORM:
  case DXGI_FORMAT_D24_UNORM_S8_UINT:
  case DXGI_FORMAT_D32_FLOAT:
  case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:
    return true;
  default:
    return false;
  }
}

bool
IsMetalDepthStencilFormat(WMTPixelFormat format) {
  switch (ORIGINAL_FORMAT(format)) {
  case WMTPixelFormatDepth16Unorm:
  case WMTPixelFormatDepth32Float:
  case WMTPixelFormatStencil8:
  case WMTPixelFormatDepth24Unorm_Stencil8:
  case WMTPixelFormatDepth32Float_Stencil8:
  case WMTPixelFormatX24_Stencil8:
  case WMTPixelFormatX32_Stencil8:
    return true;
  default:
    return false;
  }
}

bool
AreDXGIResourceAndViewFormatsCompatible(DXGI_FORMAT resourceFormat, DXGI_FORMAT viewFormat) {
  if (IsPureTypelessFormat(viewFormat))
    return false;
  if (IsPureTypelessFormat(resourceFormat))
    return GetTypelessFormatFamily(viewFormat) == resourceFormat;
  return viewFormat == resourceFormat;
}

/* D3D11.1+ / D3D11.3 UAV Format Casting: a 32-bit R32_{UINT,SINT,FLOAT} UAV
 * may alias any single-plane 32-bit color *_TYPELESS texture resource
 * (used by deferred lighting/tiling compute shaders to pack/unpack 32-bit
 * texels on R16G16_TYPELESS / R8G8B8A8_TYPELESS / R10G10B10A2_TYPELESS).
 * Backing textures created with BIND_UNORDERED_ACCESS already carry
 * WMTTextureUsagePixelFormatView. */
bool
Is32BitTypelessR32UavCastCompatible(DXGI_FORMAT resourceFormat, DXGI_FORMAT viewFormat) {
  switch (viewFormat) {
  case DXGI_FORMAT_R32_UINT:
  case DXGI_FORMAT_R32_SINT:
  case DXGI_FORMAT_R32_FLOAT:
    break;
  default:
    return false;
  }
  switch (resourceFormat) {
  case DXGI_FORMAT_R8G8B8A8_TYPELESS:
  case DXGI_FORMAT_B8G8R8A8_TYPELESS:
  case DXGI_FORMAT_B8G8R8X8_TYPELESS:
  case DXGI_FORMAT_R10G10B10A2_TYPELESS:
  case DXGI_FORMAT_R16G16_TYPELESS:
    return true;
  default:
    return false;
  }
}

bool
IsSharedMutableSrgbPair(DXGI_FORMAT resourceFormat, DXGI_FORMAT viewFormat, uint32_t resourceMiscFlags) {
  constexpr uint32_t kSharedMiscMask =
      D3D11_RESOURCE_MISC_SHARED | D3D11_RESOURCE_MISC_SHARED_KEYEDMUTEX | D3D11_RESOURCE_MISC_SHARED_NTHANDLE;
  if (!(resourceMiscFlags & kSharedMiscMask))
    return false;
  switch (resourceFormat) {
  case DXGI_FORMAT_R8G8B8A8_UNORM:
    return viewFormat == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
  case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
    return viewFormat == DXGI_FORMAT_R8G8B8A8_UNORM;
  case DXGI_FORMAT_B8G8R8A8_UNORM:
    return viewFormat == DXGI_FORMAT_B8G8R8A8_UNORM_SRGB;
  case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
    return viewFormat == DXGI_FORMAT_B8G8R8A8_UNORM;
  case DXGI_FORMAT_B8G8R8X8_UNORM:
    return viewFormat == DXGI_FORMAT_B8G8R8X8_UNORM_SRGB;
  case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB:
    return viewFormat == DXGI_FORMAT_B8G8R8X8_UNORM;
  default:
    return false;
  }
}

bool
CheckMetalPixelFormatViewInvariant(Texture *pTexture, WMTPixelFormat viewFormat) {
  if (!(pTexture->usage() & WMTTextureUsagePixelFormatView) &&
      ORIGINAL_FORMAT(viewFormat) != ORIGINAL_FORMAT(pTexture->pixelFormat())) {
    return false;
  }
  return true;
}

} // namespace

bool
ValidateTextureSRVFormat(
    DXGI_FORMAT ResourceFormat, DXGI_FORMAT ViewFormat, Texture *pTexture,
    const MTL_DXGI_FORMAT_DESC &ViewMetalFormat, uint32_t ResourceMiscFlags
) {
  if (ViewMetalFormat.PixelFormat == WMTPixelFormatInvalid)
    return false;
  if (IsDepthStencilViewFormat(ViewFormat))
    return false;
  if (!AreDXGIResourceAndViewFormatsCompatible(ResourceFormat, ViewFormat) &&
      !IsSharedMutableSrgbPair(ResourceFormat, ViewFormat, ResourceMiscFlags))
    return false;
  switch (pTexture->pixelFormat()) {
  case WMTPixelFormatDepth16Unorm:
    if (ViewFormat != DXGI_FORMAT_R16_UNORM)
      return false;
    break;
  case WMTPixelFormatDepth32Float:
    if (ViewFormat != DXGI_FORMAT_R32_FLOAT)
      return false;
    break;
  case WMTPixelFormatDepth24Unorm_Stencil8:
  case WMTPixelFormatDepth32Float_Stencil8:
    if (ViewFormat != DXGI_FORMAT_R24_UNORM_X8_TYPELESS &&
        ViewFormat != DXGI_FORMAT_X24_TYPELESS_G8_UINT &&
        ViewFormat != DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS &&
        ViewFormat != DXGI_FORMAT_X32_TYPELESS_G8X24_UINT)
      return false;
    break;
  default:
    break;
  }
  return true;
}

void FixDepthStencilFormat(Texture *pTexture, MTL_DXGI_FORMAT_DESC &Desc) {
  switch (pTexture->pixelFormat()) {
  case WMTPixelFormatDepth16Unorm:
    // DXGI_FORMAT_R16_UNORM
    Desc.PixelFormat = WMTPixelFormatDepth16Unorm;
    break;
  case WMTPixelFormatDepth32Float:
    // DXGI_FORMAT_R32_FLOAT
    Desc.PixelFormat = WMTPixelFormatDepth32Float;
    break;
  default:
    break;
  }
}

template <>
HRESULT
InitializeAndNormalizeViewDescriptor(
    MTLD3D11Device *pDevice, D3D11_RESOURCE_DIMENSION ResourceDimension, DXGI_FORMAT ResourceFormat,
    uint32_t ResourceMiscFlags, unsigned MiplevelCount, unsigned ArraySize, Texture *pTexture,
    D3D11_SHADER_RESOURCE_VIEW_DESC1 &ViewDesc, TextureViewDescriptor &Descriptor
) {
  MTL_DXGI_FORMAT_DESC metal_format;
  if (FAILED(MTLQueryDXGIFormat(pDevice->GetMTLDevice(), ViewDesc.Format, metal_format)) ||
      !ValidateTextureSRVFormat(ResourceFormat, ViewDesc.Format, pTexture, metal_format, ResourceMiscFlags)) {
    WARN("Failed to create SRV: incompatible/unsupported format ", ViewDesc.Format,
         " for resource format ", ResourceFormat);
    return E_INVALIDARG;
  }

  FixDepthStencilFormat(pTexture, metal_format);
  if (metal_format.Flag & MTL_DXGI_FORMAT_EMULATED_RGB32) {
    metal_format.PixelFormat = (WMTPixelFormat)(WMTPixelFormatAlphaIsOne | metal_format.PixelFormat);
  }
  if (!CheckMetalPixelFormatViewInvariant(pTexture, metal_format.PixelFormat)) {
    WARN("SRV format ", ViewDesc.Format, " (wmt=", uint32_t(metal_format.PixelFormat),
         ") requires PixelFormatView on texture format (wmt=", uint32_t(pTexture->pixelFormat()), ")");
    return E_INVALIDARG;
  }

  uint32_t mipCount = 0, sliceCount = 0;
  GetEffectiveTextureBounds(ResourceDimension, MiplevelCount, ArraySize, pTexture, mipCount, sliceCount);
  WMTTextureType TextureType = pTexture->textureType();

  switch (ViewDesc.ViewDimension) {
  default:
    break;
  case D3D_SRV_DIMENSION_TEXTURE1D: {
    if (ResourceDimension != D3D11_RESOURCE_DIMENSION_TEXTURE1D || sliceCount == 0 ||
        (TextureType != WMTTextureType2D && TextureType != WMTTextureType2DArray)) {
      break;
    }
    if (!ValidateAndNormalizeMipRange(mipCount, ViewDesc.Texture1D.MostDetailedMip, ViewDesc.Texture1D.MipLevels)) {
      WARN("SRV Texture1D mip range [", ViewDesc.Texture1D.MostDetailedMip, ", +", ViewDesc.Texture1D.MipLevels,
           ") out of bounds for MipLevels=", mipCount);
      return E_INVALIDARG;
    }
    Descriptor.type = WMTTextureType2D;
    Descriptor.format = metal_format.PixelFormat;
    Descriptor.firstMiplevel = ViewDesc.Texture1D.MostDetailedMip;
    Descriptor.miplevelCount = ViewDesc.Texture1D.MipLevels;
    Descriptor.firstArraySlice = 0;
    Descriptor.arraySize = 1;
    return S_OK;
  }
  case D3D_SRV_DIMENSION_TEXTURE1DARRAY: {
    if (ResourceDimension != D3D11_RESOURCE_DIMENSION_TEXTURE1D ||
        (TextureType != WMTTextureType2D && TextureType != WMTTextureType2DArray)) {
      break;
    }
    if (!ValidateAndNormalizeMipRange(
            mipCount, ViewDesc.Texture1DArray.MostDetailedMip, ViewDesc.Texture1DArray.MipLevels
        )) {
      WARN("SRV Texture1DArray mip range [", ViewDesc.Texture1DArray.MostDetailedMip, ", +",
           ViewDesc.Texture1DArray.MipLevels, ") out of bounds for MipLevels=", mipCount);
      return E_INVALIDARG;
    }
    if (!ValidateAndNormalizeSliceRange(
            sliceCount, ViewDesc.Texture1DArray.FirstArraySlice, ViewDesc.Texture1DArray.ArraySize
        )) {
      WARN("SRV Texture1DArray slice range [", ViewDesc.Texture1DArray.FirstArraySlice, ", +",
           ViewDesc.Texture1DArray.ArraySize, ") out of bounds for ArraySize=", sliceCount);
      return E_INVALIDARG;
    }
    Descriptor.type = WMTTextureType2DArray;
    Descriptor.format = metal_format.PixelFormat;
    Descriptor.firstMiplevel = ViewDesc.Texture1DArray.MostDetailedMip;
    Descriptor.miplevelCount = ViewDesc.Texture1DArray.MipLevels;
    Descriptor.firstArraySlice = ViewDesc.Texture1DArray.FirstArraySlice;
    Descriptor.arraySize = ViewDesc.Texture1DArray.ArraySize;
    return S_OK;
  }
  case D3D_SRV_DIMENSION_TEXTURE2D: {
    if (ResourceDimension != D3D11_RESOURCE_DIMENSION_TEXTURE2D || sliceCount == 0 ||
        ViewDesc.Texture2D.PlaneSlice != 0 ||
        (TextureType != WMTTextureType2D && TextureType != WMTTextureType2DArray &&
         TextureType != WMTTextureTypeCube && TextureType != WMTTextureTypeCubeArray)) {
      break;
    }
    if (!ValidateAndNormalizeMipRange(mipCount, ViewDesc.Texture2D.MostDetailedMip, ViewDesc.Texture2D.MipLevels)) {
      WARN("SRV Texture2D mip range [", ViewDesc.Texture2D.MostDetailedMip, ", +", ViewDesc.Texture2D.MipLevels,
           ") out of bounds for MipLevels=", mipCount);
      return E_INVALIDARG;
    }
    Descriptor.type = WMTTextureType2D;
    Descriptor.format = metal_format.PixelFormat;
    Descriptor.firstMiplevel = ViewDesc.Texture2D.MostDetailedMip;
    Descriptor.miplevelCount = ViewDesc.Texture2D.MipLevels;
    Descriptor.firstArraySlice = 0;
    Descriptor.arraySize = 1;
    return S_OK;
  }
  case D3D_SRV_DIMENSION_TEXTURE2DARRAY: {
    if (ResourceDimension != D3D11_RESOURCE_DIMENSION_TEXTURE2D ||
        ViewDesc.Texture2DArray.PlaneSlice != 0 ||
        (TextureType != WMTTextureType2D && TextureType != WMTTextureType2DArray &&
         TextureType != WMTTextureTypeCube && TextureType != WMTTextureTypeCubeArray)) {
      break;
    }
    if (!ValidateAndNormalizeMipRange(
            mipCount, ViewDesc.Texture2DArray.MostDetailedMip, ViewDesc.Texture2DArray.MipLevels
        )) {
      WARN("SRV Texture2DArray mip range [", ViewDesc.Texture2DArray.MostDetailedMip, ", +",
           ViewDesc.Texture2DArray.MipLevels, ") out of bounds for MipLevels=", mipCount);
      return E_INVALIDARG;
    }
    if (!ValidateAndNormalizeSliceRange(
            sliceCount, ViewDesc.Texture2DArray.FirstArraySlice, ViewDesc.Texture2DArray.ArraySize
        )) {
      WARN("SRV Texture2DArray slice range [", ViewDesc.Texture2DArray.FirstArraySlice, ", +",
           ViewDesc.Texture2DArray.ArraySize, ") out of bounds for ArraySize=", sliceCount);
      return E_INVALIDARG;
    }
    Descriptor.type = WMTTextureType2DArray;
    Descriptor.format = metal_format.PixelFormat;
    Descriptor.firstMiplevel = ViewDesc.Texture2DArray.MostDetailedMip;
    Descriptor.miplevelCount = ViewDesc.Texture2DArray.MipLevels;
    Descriptor.firstArraySlice = ViewDesc.Texture2DArray.FirstArraySlice;
    Descriptor.arraySize = ViewDesc.Texture2DArray.ArraySize;
    return S_OK;
  }
  case D3D_SRV_DIMENSION_TEXTURE2DMS: {
    if (ResourceDimension != D3D11_RESOURCE_DIMENSION_TEXTURE2D || mipCount == 0 || sliceCount == 0) {
      break;
    }
    if (TextureType == WMTTextureType2DMultisample) {
      Descriptor.type = WMTTextureType2DMultisample;
      Descriptor.format = metal_format.PixelFormat;
      Descriptor.firstMiplevel = 0;
      Descriptor.miplevelCount = 1;
      Descriptor.firstArraySlice = 0;
      Descriptor.arraySize = 1;
      return S_OK;
    }
    if (TextureType == WMTTextureType2D) {
      // cursed use case: MS view on non-MS texture (SampleCount = 1)
      Descriptor.type = WMTTextureType2D;
      Descriptor.format = metal_format.PixelFormat;
      Descriptor.firstMiplevel = 0;
      Descriptor.miplevelCount = 1;
      Descriptor.firstArraySlice = 0;
      Descriptor.arraySize = 1;
      return S_OK;
    }
    break;
  }
  case D3D_SRV_DIMENSION_TEXTURE2DMSARRAY: {
    if (ResourceDimension != D3D11_RESOURCE_DIMENSION_TEXTURE2D || mipCount == 0) {
      break;
    }
    if (!ValidateAndNormalizeSliceRange(
            sliceCount, ViewDesc.Texture2DMSArray.FirstArraySlice, ViewDesc.Texture2DMSArray.ArraySize
        )) {
      WARN("SRV Texture2DMSArray slice range [", ViewDesc.Texture2DMSArray.FirstArraySlice, ", +",
           ViewDesc.Texture2DMSArray.ArraySize, ") out of bounds for ArraySize=", sliceCount);
      return E_INVALIDARG;
    }
    if (TextureType == WMTTextureType2DMultisample || TextureType == WMTTextureType2DMultisampleArray) {
      Descriptor.type = WMTTextureType2DMultisampleArray;
      Descriptor.format = metal_format.PixelFormat;
      Descriptor.firstMiplevel = 0;
      Descriptor.miplevelCount = 1;
      Descriptor.firstArraySlice = ViewDesc.Texture2DMSArray.FirstArraySlice;
      Descriptor.arraySize = ViewDesc.Texture2DMSArray.ArraySize;
      return S_OK;
    }
    if (TextureType == WMTTextureType2D || TextureType == WMTTextureType2DArray) {
      // cursed use case: MS view on non-MS texture (SampleCount = 1)
      Descriptor.type = WMTTextureType2DArray;
      Descriptor.format = metal_format.PixelFormat;
      Descriptor.firstMiplevel = 0;
      Descriptor.miplevelCount = 1;
      Descriptor.firstArraySlice = ViewDesc.Texture2DMSArray.FirstArraySlice;
      Descriptor.arraySize = ViewDesc.Texture2DMSArray.ArraySize;
      return S_OK;
    }
    break;
  }
  case D3D_SRV_DIMENSION_TEXTURE3D: {
    if (ResourceDimension != D3D11_RESOURCE_DIMENSION_TEXTURE3D || TextureType != WMTTextureType3D) {
      break;
    }
    if (!ValidateAndNormalizeMipRange(mipCount, ViewDesc.Texture3D.MostDetailedMip, ViewDesc.Texture3D.MipLevels)) {
      WARN("SRV Texture3D mip range [", ViewDesc.Texture3D.MostDetailedMip, ", +", ViewDesc.Texture3D.MipLevels,
           ") out of bounds for MipLevels=", mipCount);
      return E_INVALIDARG;
    }
    Descriptor.type = WMTTextureType3D;
    Descriptor.format = metal_format.PixelFormat;
    Descriptor.firstMiplevel = ViewDesc.Texture3D.MostDetailedMip;
    Descriptor.miplevelCount = ViewDesc.Texture3D.MipLevels;
    Descriptor.firstArraySlice = 0;
    Descriptor.arraySize = 1;
    return S_OK;
  }
  case D3D_SRV_DIMENSION_TEXTURECUBE: {
    if (ResourceDimension != D3D11_RESOURCE_DIMENSION_TEXTURE2D ||
        !(ResourceMiscFlags & D3D11_RESOURCE_MISC_TEXTURECUBE) ||
        pTexture->width() != pTexture->height() || pTexture->sampleCount() != 1 ||
        sliceCount < 6 ||
        (TextureType != WMTTextureType2DArray && TextureType != WMTTextureTypeCube &&
         TextureType != WMTTextureTypeCubeArray)) {
      break;
    }
    if (!ValidateAndNormalizeMipRange(
            mipCount, ViewDesc.TextureCube.MostDetailedMip, ViewDesc.TextureCube.MipLevels
        )) {
      WARN("SRV TextureCube mip range [", ViewDesc.TextureCube.MostDetailedMip, ", +",
           ViewDesc.TextureCube.MipLevels, ") out of bounds for MipLevels=", mipCount);
      return E_INVALIDARG;
    }
    Descriptor.type = WMTTextureTypeCube;
    Descriptor.format = metal_format.PixelFormat;
    Descriptor.firstMiplevel = ViewDesc.TextureCube.MostDetailedMip;
    Descriptor.miplevelCount = ViewDesc.TextureCube.MipLevels;
    Descriptor.firstArraySlice = 0;
    Descriptor.arraySize = 6;
    return S_OK;
  }
  case D3D_SRV_DIMENSION_TEXTURECUBEARRAY: {
    if (ResourceDimension != D3D11_RESOURCE_DIMENSION_TEXTURE2D ||
        !(ResourceMiscFlags & D3D11_RESOURCE_MISC_TEXTURECUBE) ||
        pTexture->width() != pTexture->height() || pTexture->sampleCount() != 1 ||
        (TextureType != WMTTextureType2DArray && TextureType != WMTTextureTypeCube &&
         TextureType != WMTTextureTypeCubeArray)) {
      break;
    }
    if (!ValidateAndNormalizeMipRange(
            mipCount, ViewDesc.TextureCubeArray.MostDetailedMip, ViewDesc.TextureCubeArray.MipLevels
        )) {
      WARN("SRV TextureCubeArray mip range [", ViewDesc.TextureCubeArray.MostDetailedMip, ", +",
           ViewDesc.TextureCubeArray.MipLevels, ") out of bounds for MipLevels=", mipCount);
      return E_INVALIDARG;
    }
    if (!ValidateAndNormalizeCubeRange(
            sliceCount, ViewDesc.TextureCubeArray.First2DArrayFace, ViewDesc.TextureCubeArray.NumCubes
        )) {
      WARN("SRV TextureCubeArray face range [", ViewDesc.TextureCubeArray.First2DArrayFace, ", +",
           ViewDesc.TextureCubeArray.NumCubes, "*6) out of bounds for ArraySize=", sliceCount);
      return E_INVALIDARG;
    }
    Descriptor.type = WMTTextureTypeCubeArray;
    Descriptor.format = metal_format.PixelFormat;
    Descriptor.firstMiplevel = ViewDesc.TextureCubeArray.MostDetailedMip;
    Descriptor.miplevelCount = ViewDesc.TextureCubeArray.MipLevels;
    Descriptor.firstArraySlice = ViewDesc.TextureCubeArray.First2DArrayFace;
    Descriptor.arraySize = ViewDesc.TextureCubeArray.NumCubes * 6;
    return S_OK;
  }
  }
  WARN("Invalid SRV creation: ResourceDim=", uint32_t(ResourceDimension),
       " TextureType=", uint32_t(TextureType), " ViewDimension=", uint32_t(ViewDesc.ViewDimension),
       " MipLevels=", mipCount, " ArraySize=", sliceCount);
  return E_INVALIDARG;
}

template <>
HRESULT
InitializeAndNormalizeViewDescriptor(
    MTLD3D11Device *pDevice, D3D11_RESOURCE_DIMENSION ResourceDimension, DXGI_FORMAT ResourceFormat,
    uint32_t ResourceMiscFlags, unsigned MiplevelCount, unsigned ArraySize, Texture *pTexture,
    D3D11_UNORDERED_ACCESS_VIEW_DESC1 &ViewDesc, TextureViewDescriptor &Descriptor
) {
  (void)ResourceMiscFlags;
  MTL_DXGI_FORMAT_DESC metal_format;
  if (FAILED(MTLQueryDXGIFormat(pDevice->GetMTLDevice(), ViewDesc.Format, metal_format)) ||
      metal_format.PixelFormat == WMTPixelFormatInvalid) {
    WARN("Failed to create UAV due to unsupported format ", ViewDesc.Format);
    return E_INVALIDARG;
  }
  if ((!AreDXGIResourceAndViewFormatsCompatible(ResourceFormat, ViewDesc.Format) &&
       !Is32BitTypelessR32UavCastCompatible(ResourceFormat, ViewDesc.Format)) ||
      (metal_format.Flag & (MTL_DXGI_FORMAT_DEPTH_PLANER | MTL_DXGI_FORMAT_STENCIL_PLANER |
                            MTL_DXGI_FORMAT_BC | MTL_DXGI_FORMAT_EMULATED_RGB32)) ||
      Is_sRGBVariant(metal_format.PixelFormat) ||
      IsMetalDepthStencilFormat(pTexture->pixelFormat())) {
    WARN("Failed to create UAV: incompatible/non-UAV format ", ViewDesc.Format,
         " for resource format ", ResourceFormat);
    return E_INVALIDARG;
  }

  // Metal strips MTLTextureUsageShaderWrite from texture views with a
  // non-identity swizzle (e.g. WMTPixelFormatBGRX8Unorm{_sRGB}); UAVs must
  // use the unswizzled backing pixel format.
  metal_format.PixelFormat = ORIGINAL_FORMAT(metal_format.PixelFormat);
  if (!CheckMetalPixelFormatViewInvariant(pTexture, metal_format.PixelFormat)) {
    WARN("UAV format ", ViewDesc.Format, " (wmt=", uint32_t(metal_format.PixelFormat),
         ") requires PixelFormatView on texture format (wmt=", uint32_t(pTexture->pixelFormat()), ")");
    return E_INVALIDARG;
  }

  uint32_t mipCount = 0, sliceCount = 0;
  GetEffectiveTextureBounds(ResourceDimension, MiplevelCount, ArraySize, pTexture, mipCount, sliceCount);
  WMTTextureType TextureType = pTexture->textureType();

  switch (ViewDesc.ViewDimension) {
  default:
    break;
  case D3D11_UAV_DIMENSION_TEXTURE1D: {
    if (ResourceDimension != D3D11_RESOURCE_DIMENSION_TEXTURE1D || sliceCount == 0 ||
        (TextureType != WMTTextureType2D && TextureType != WMTTextureType2DArray)) {
      break;
    }
    if (!ValidateMipSlice(mipCount, ViewDesc.Texture1D.MipSlice)) {
      WARN("UAV Texture1D MipSlice ", ViewDesc.Texture1D.MipSlice, " out of bounds for MipLevels=", mipCount);
      return E_INVALIDARG;
    }
    Descriptor.type = WMTTextureType2D;
    Descriptor.format = metal_format.PixelFormat;
    Descriptor.firstMiplevel = ViewDesc.Texture1D.MipSlice;
    Descriptor.miplevelCount = 1;
    Descriptor.firstArraySlice = 0;
    Descriptor.arraySize = 1;
    return S_OK;
  }
  case D3D11_UAV_DIMENSION_TEXTURE1DARRAY: {
    if (ResourceDimension != D3D11_RESOURCE_DIMENSION_TEXTURE1D ||
        (TextureType != WMTTextureType2D && TextureType != WMTTextureType2DArray)) {
      break;
    }
    if (!ValidateMipSlice(mipCount, ViewDesc.Texture1DArray.MipSlice)) {
      WARN("UAV Texture1DArray MipSlice ", ViewDesc.Texture1DArray.MipSlice, " out of bounds for MipLevels=", mipCount);
      return E_INVALIDARG;
    }
    if (!ValidateAndNormalizeSliceRange(
            sliceCount, ViewDesc.Texture1DArray.FirstArraySlice, ViewDesc.Texture1DArray.ArraySize
        )) {
      WARN("UAV Texture1DArray slice range [", ViewDesc.Texture1DArray.FirstArraySlice, ", +",
           ViewDesc.Texture1DArray.ArraySize, ") out of bounds for ArraySize=", sliceCount);
      return E_INVALIDARG;
    }
    Descriptor.type = WMTTextureType2DArray;
    Descriptor.format = metal_format.PixelFormat;
    Descriptor.firstMiplevel = ViewDesc.Texture1DArray.MipSlice;
    Descriptor.miplevelCount = 1;
    Descriptor.firstArraySlice = ViewDesc.Texture1DArray.FirstArraySlice;
    Descriptor.arraySize = ViewDesc.Texture1DArray.ArraySize;
    return S_OK;
  }
  case D3D11_UAV_DIMENSION_TEXTURE2D: {
    if (ResourceDimension != D3D11_RESOURCE_DIMENSION_TEXTURE2D || sliceCount == 0 ||
        ViewDesc.Texture2D.PlaneSlice != 0 ||
        (TextureType != WMTTextureType2D && TextureType != WMTTextureType2DArray &&
         TextureType != WMTTextureTypeCube && TextureType != WMTTextureTypeCubeArray)) {
      break;
    }
    if (!ValidateMipSlice(mipCount, ViewDesc.Texture2D.MipSlice)) {
      WARN("UAV Texture2D MipSlice ", ViewDesc.Texture2D.MipSlice, " out of bounds for MipLevels=", mipCount);
      return E_INVALIDARG;
    }
    Descriptor.type = WMTTextureType2D;
    Descriptor.format = metal_format.PixelFormat;
    Descriptor.firstMiplevel = ViewDesc.Texture2D.MipSlice;
    Descriptor.miplevelCount = 1;
    Descriptor.firstArraySlice = 0;
    Descriptor.arraySize = 1;
    return S_OK;
  }
  case D3D11_UAV_DIMENSION_TEXTURE2DARRAY: {
    if (ResourceDimension != D3D11_RESOURCE_DIMENSION_TEXTURE2D ||
        ViewDesc.Texture2DArray.PlaneSlice != 0 ||
        (TextureType != WMTTextureType2D && TextureType != WMTTextureType2DArray &&
         TextureType != WMTTextureTypeCube && TextureType != WMTTextureTypeCubeArray)) {
      break;
    }
    if (!ValidateMipSlice(mipCount, ViewDesc.Texture2DArray.MipSlice)) {
      WARN("UAV Texture2DArray MipSlice ", ViewDesc.Texture2DArray.MipSlice, " out of bounds for MipLevels=", mipCount);
      return E_INVALIDARG;
    }
    if (!ValidateAndNormalizeSliceRange(
            sliceCount, ViewDesc.Texture2DArray.FirstArraySlice, ViewDesc.Texture2DArray.ArraySize
        )) {
      WARN("UAV Texture2DArray slice range [", ViewDesc.Texture2DArray.FirstArraySlice, ", +",
           ViewDesc.Texture2DArray.ArraySize, ") out of bounds for ArraySize=", sliceCount);
      return E_INVALIDARG;
    }
    Descriptor.type = WMTTextureType2DArray;
    Descriptor.format = metal_format.PixelFormat;
    Descriptor.firstMiplevel = ViewDesc.Texture2DArray.MipSlice;
    Descriptor.miplevelCount = 1;
    Descriptor.firstArraySlice = ViewDesc.Texture2DArray.FirstArraySlice;
    Descriptor.arraySize = ViewDesc.Texture2DArray.ArraySize;
    return S_OK;
  }
  case D3D11_UAV_DIMENSION_TEXTURE3D: {
    if (ResourceDimension != D3D11_RESOURCE_DIMENSION_TEXTURE3D || TextureType != WMTTextureType3D) {
      break;
    }
    uint32_t mipDepth = 0;
    if (!ValidateAndNormalize3DRange(
            mipCount, sliceCount, ViewDesc.Texture3D.MipSlice,
            ViewDesc.Texture3D.FirstWSlice, ViewDesc.Texture3D.WSize, mipDepth
        )) {
      WARN("UAV Texture3D range mip=", ViewDesc.Texture3D.MipSlice, " w=[", ViewDesc.Texture3D.FirstWSlice, ", +",
           ViewDesc.Texture3D.WSize, ") out of bounds for MipLevels=", mipCount, " Depth=", sliceCount);
      return E_INVALIDARG;
    }
    if (ViewDesc.Texture3D.FirstWSlice == 0) {
      if (ViewDesc.Texture3D.WSize != mipDepth) {
        WARN("Created a subview of 3D texture.");
      }
      Descriptor.type = WMTTextureType3D;
      Descriptor.format = metal_format.PixelFormat;
      Descriptor.firstMiplevel = ViewDesc.Texture3D.MipSlice;
      Descriptor.miplevelCount = 1;
      Descriptor.firstArraySlice = 0;
      Descriptor.arraySize = 1;
      return S_OK;
    }
    ERR("tex3d uav creation not properly handled: ", ViewDesc.Texture3D.FirstWSlice, ":", ViewDesc.Texture3D.WSize,
        ":", mipDepth);
    return E_FAIL;
  }
  }
  WARN("Invalid UAV creation: ResourceDim=", uint32_t(ResourceDimension),
       " TextureType=", uint32_t(TextureType), " ViewDimension=", uint32_t(ViewDesc.ViewDimension),
       " MipLevels=", mipCount, " ArraySize=", sliceCount);
  return E_INVALIDARG;
}

inline void
GetRenderTargetSize(Texture *pTexture, uint32_t level, MTL_RENDER_PASS_ATTACHMENT_DESC &AttachmentDesc) {
  AttachmentDesc.Width = level >= 32 ? 1u : std::max(1u, pTexture->width() >> level);
  AttachmentDesc.Height = level >= 32 ? 1u : std::max(1u, pTexture->height() >> level);
}

template <>
HRESULT InitializeAndNormalizeViewDescriptor(
    MTLD3D11Device *pDevice, D3D11_RESOURCE_DIMENSION ResourceDimension, DXGI_FORMAT ResourceFormat,
    uint32_t ResourceMiscFlags, unsigned MiplevelCount, unsigned ArraySize, Texture *pTexture,
    D3D11_RENDER_TARGET_VIEW_DESC1 &ViewDesc, MTL_RENDER_PASS_ATTACHMENT_DESC &AttachmentDesc,
    TextureViewDescriptor &Descriptor
) {
  MTL_DXGI_FORMAT_DESC metal_format;
  if (FAILED(MTLQueryDXGIFormat(pDevice->GetMTLDevice(), ViewDesc.Format, metal_format)) ||
      metal_format.PixelFormat == WMTPixelFormatInvalid) {
    WARN("Failed to create RTV due to unsupported format ", ViewDesc.Format);
    return E_INVALIDARG;
  }
  if ((!AreDXGIResourceAndViewFormatsCompatible(ResourceFormat, ViewDesc.Format) &&
       !IsSharedMutableSrgbPair(ResourceFormat, ViewDesc.Format, ResourceMiscFlags)) ||
      (metal_format.Flag & (MTL_DXGI_FORMAT_DEPTH_PLANER | MTL_DXGI_FORMAT_STENCIL_PLANER | MTL_DXGI_FORMAT_BC)) ||
      IsMetalDepthStencilFormat(pTexture->pixelFormat())) {
    WARN("Failed to create RTV: incompatible/non-RT format ", ViewDesc.Format,
         " for resource format ", ResourceFormat);
    return E_INVALIDARG;
  }

  // Metal strips MTLTextureUsageRenderTarget from texture views with a
  // non-identity swizzle (e.g. WMTPixelFormatBGRX8Unorm{_sRGB}); RTVs must
  // use the unswizzled backing pixel format so colorAttachment retains
  // MTLTextureUsageRenderTarget.
  metal_format.PixelFormat = ORIGINAL_FORMAT(metal_format.PixelFormat);
  if (!CheckMetalPixelFormatViewInvariant(pTexture, metal_format.PixelFormat)) {
    WARN("RTV format ", ViewDesc.Format, " (wmt=", uint32_t(metal_format.PixelFormat),
         ") requires PixelFormatView on texture format (wmt=", uint32_t(pTexture->pixelFormat()), ")");
    return E_INVALIDARG;
  }

  AttachmentDesc.DepthPlane = 0;
  AttachmentDesc.RenderTargetArrayLength = 0;
  AttachmentDesc.SampleCount = pTexture->sampleCount();

  uint32_t mipCount = 0, sliceCount = 0;
  GetEffectiveTextureBounds(ResourceDimension, MiplevelCount, ArraySize, pTexture, mipCount, sliceCount);
  auto texture_type = pTexture->textureType();

  switch (ViewDesc.ViewDimension) {
  default:
    break;
  case D3D11_RTV_DIMENSION_TEXTURE1D: {
    if (ResourceDimension != D3D11_RESOURCE_DIMENSION_TEXTURE1D || sliceCount == 0 ||
        (texture_type != WMTTextureType2D && texture_type != WMTTextureType2DArray)) {
      break;
    }
    if (!ValidateMipSlice(mipCount, ViewDesc.Texture1D.MipSlice)) {
      WARN("RTV Texture1D MipSlice ", ViewDesc.Texture1D.MipSlice, " out of bounds for MipLevels=", mipCount);
      return E_INVALIDARG;
    }
    Descriptor.type = WMTTextureType2D;
    Descriptor.format = metal_format.PixelFormat;
    Descriptor.firstMiplevel = ViewDesc.Texture1D.MipSlice;
    Descriptor.miplevelCount = 1;
    Descriptor.firstArraySlice = 0;
    Descriptor.arraySize = 1;
    GetRenderTargetSize(pTexture, Descriptor.firstMiplevel, AttachmentDesc);
    return S_OK;
  }
  case D3D11_RTV_DIMENSION_TEXTURE1DARRAY: {
    if (ResourceDimension != D3D11_RESOURCE_DIMENSION_TEXTURE1D ||
        (texture_type != WMTTextureType2D && texture_type != WMTTextureType2DArray)) {
      break;
    }
    if (!ValidateMipSlice(mipCount, ViewDesc.Texture1DArray.MipSlice)) {
      WARN("RTV Texture1DArray MipSlice ", ViewDesc.Texture1DArray.MipSlice, " out of bounds for MipLevels=", mipCount);
      return E_INVALIDARG;
    }
    if (!ValidateAndNormalizeSliceRange(
            sliceCount, ViewDesc.Texture1DArray.FirstArraySlice, ViewDesc.Texture1DArray.ArraySize
        )) {
      WARN("RTV Texture1DArray slice range [", ViewDesc.Texture1DArray.FirstArraySlice, ", +",
           ViewDesc.Texture1DArray.ArraySize, ") out of bounds for ArraySize=", sliceCount);
      return E_INVALIDARG;
    }
    Descriptor.type = WMTTextureType2DArray;
    Descriptor.format = metal_format.PixelFormat;
    Descriptor.firstMiplevel = ViewDesc.Texture1DArray.MipSlice;
    Descriptor.miplevelCount = 1;
    Descriptor.firstArraySlice = ViewDesc.Texture1DArray.FirstArraySlice;
    Descriptor.arraySize = ViewDesc.Texture1DArray.ArraySize;
    AttachmentDesc.RenderTargetArrayLength = Descriptor.arraySize;
    GetRenderTargetSize(pTexture, Descriptor.firstMiplevel, AttachmentDesc);
    return S_OK;
  }
  case D3D11_RTV_DIMENSION_TEXTURE2D: {
    if (ResourceDimension != D3D11_RESOURCE_DIMENSION_TEXTURE2D || sliceCount == 0 ||
        ViewDesc.Texture2D.PlaneSlice != 0 ||
        (texture_type != WMTTextureType2D && texture_type != WMTTextureType2DArray &&
         texture_type != WMTTextureTypeCube && texture_type != WMTTextureTypeCubeArray)) {
      break;
    }
    if (!ValidateMipSlice(mipCount, ViewDesc.Texture2D.MipSlice)) {
      WARN("RTV Texture2D MipSlice ", ViewDesc.Texture2D.MipSlice, " out of bounds for MipLevels=", mipCount);
      return E_INVALIDARG;
    }
    Descriptor.type = WMTTextureType2D;
    Descriptor.format = metal_format.PixelFormat;
    Descriptor.firstMiplevel = ViewDesc.Texture2D.MipSlice;
    Descriptor.miplevelCount = 1;
    Descriptor.firstArraySlice = 0;
    Descriptor.arraySize = 1;
    GetRenderTargetSize(pTexture, Descriptor.firstMiplevel, AttachmentDesc);
    return S_OK;
  }
  case D3D11_RTV_DIMENSION_TEXTURE2DARRAY: {
    if (ResourceDimension != D3D11_RESOURCE_DIMENSION_TEXTURE2D ||
        ViewDesc.Texture2DArray.PlaneSlice != 0 ||
        (texture_type != WMTTextureType2D && texture_type != WMTTextureType2DArray &&
         texture_type != WMTTextureTypeCube && texture_type != WMTTextureTypeCubeArray)) {
      break;
    }
    if (!ValidateMipSlice(mipCount, ViewDesc.Texture2DArray.MipSlice)) {
      WARN("RTV Texture2DArray MipSlice ", ViewDesc.Texture2DArray.MipSlice, " out of bounds for MipLevels=", mipCount);
      return E_INVALIDARG;
    }
    if (!ValidateAndNormalizeSliceRange(
            sliceCount, ViewDesc.Texture2DArray.FirstArraySlice, ViewDesc.Texture2DArray.ArraySize
        )) {
      WARN("RTV Texture2DArray slice range [", ViewDesc.Texture2DArray.FirstArraySlice, ", +",
           ViewDesc.Texture2DArray.ArraySize, ") out of bounds for ArraySize=", sliceCount);
      return E_INVALIDARG;
    }
    Descriptor.type = WMTTextureType2DArray;
    Descriptor.format = metal_format.PixelFormat;
    Descriptor.firstMiplevel = ViewDesc.Texture2DArray.MipSlice;
    Descriptor.miplevelCount = 1;
    Descriptor.firstArraySlice = ViewDesc.Texture2DArray.FirstArraySlice;
    Descriptor.arraySize = ViewDesc.Texture2DArray.ArraySize;
    AttachmentDesc.RenderTargetArrayLength = Descriptor.arraySize;
    GetRenderTargetSize(pTexture, Descriptor.firstMiplevel, AttachmentDesc);
    return S_OK;
  }
  case D3D11_RTV_DIMENSION_TEXTURE2DMS: {
    if (ResourceDimension != D3D11_RESOURCE_DIMENSION_TEXTURE2D || mipCount == 0 || sliceCount == 0) {
      break;
    }
    if (texture_type == WMTTextureType2DMultisample) {
      Descriptor.type = WMTTextureType2DMultisample;
      Descriptor.format = metal_format.PixelFormat;
      Descriptor.firstMiplevel = 0;
      Descriptor.miplevelCount = 1;
      Descriptor.firstArraySlice = 0;
      Descriptor.arraySize = 1;
      GetRenderTargetSize(pTexture, Descriptor.firstMiplevel, AttachmentDesc);
      return S_OK;
    }
    if (texture_type == WMTTextureType2D) {
      // cursed use case: MS view on non-MS texture (SampleCount = 1)
      Descriptor.type = WMTTextureType2D;
      Descriptor.format = metal_format.PixelFormat;
      Descriptor.firstMiplevel = 0;
      Descriptor.miplevelCount = 1;
      Descriptor.firstArraySlice = 0;
      Descriptor.arraySize = 1;
      GetRenderTargetSize(pTexture, Descriptor.firstMiplevel, AttachmentDesc);
      return S_OK;
    }
    break;
  }
  case D3D11_RTV_DIMENSION_TEXTURE2DMSARRAY: {
    if (ResourceDimension != D3D11_RESOURCE_DIMENSION_TEXTURE2D || mipCount == 0) {
      break;
    }
    if (!ValidateAndNormalizeSliceRange(
            sliceCount, ViewDesc.Texture2DMSArray.FirstArraySlice, ViewDesc.Texture2DMSArray.ArraySize
        )) {
      WARN("RTV Texture2DMSArray slice range [", ViewDesc.Texture2DMSArray.FirstArraySlice, ", +",
           ViewDesc.Texture2DMSArray.ArraySize, ") out of bounds for ArraySize=", sliceCount);
      return E_INVALIDARG;
    }
    if (texture_type == WMTTextureType2DMultisample || texture_type == WMTTextureType2DMultisampleArray) {
      Descriptor.type = WMTTextureType2DMultisampleArray;
      Descriptor.format = metal_format.PixelFormat;
      Descriptor.firstMiplevel = 0;
      Descriptor.miplevelCount = 1;
      Descriptor.firstArraySlice = ViewDesc.Texture2DMSArray.FirstArraySlice;
      Descriptor.arraySize = ViewDesc.Texture2DMSArray.ArraySize;
      AttachmentDesc.RenderTargetArrayLength = Descriptor.arraySize;
      GetRenderTargetSize(pTexture, Descriptor.firstMiplevel, AttachmentDesc);
      return S_OK;
    }
    if (texture_type == WMTTextureType2D || texture_type == WMTTextureType2DArray) {
      // cursed use case: MS view on non-MS texture (SampleCount = 1)
      Descriptor.type = WMTTextureType2DArray;
      Descriptor.format = metal_format.PixelFormat;
      Descriptor.firstMiplevel = 0;
      Descriptor.miplevelCount = 1;
      Descriptor.firstArraySlice = ViewDesc.Texture2DMSArray.FirstArraySlice;
      Descriptor.arraySize = ViewDesc.Texture2DMSArray.ArraySize;
      AttachmentDesc.RenderTargetArrayLength = Descriptor.arraySize;
      GetRenderTargetSize(pTexture, Descriptor.firstMiplevel, AttachmentDesc);
      return S_OK;
    }
    break;
  }
  case D3D11_RTV_DIMENSION_TEXTURE3D: {
    if (ResourceDimension != D3D11_RESOURCE_DIMENSION_TEXTURE3D || texture_type != WMTTextureType3D) {
      break;
    }
    uint32_t mipDepth = 0;
    if (!ValidateAndNormalize3DRange(
            mipCount, sliceCount, ViewDesc.Texture3D.MipSlice,
            ViewDesc.Texture3D.FirstWSlice, ViewDesc.Texture3D.WSize, mipDepth
        )) {
      WARN("RTV Texture3D range mip=", ViewDesc.Texture3D.MipSlice, " w=[", ViewDesc.Texture3D.FirstWSlice, ", +",
           ViewDesc.Texture3D.WSize, ") out of bounds for MipLevels=", mipCount, " Depth=", sliceCount);
      return E_INVALIDARG;
    }
    if (ViewDesc.Texture3D.WSize == 1) {
      Descriptor.type = WMTTextureType3D;
      Descriptor.format = metal_format.PixelFormat;
      Descriptor.firstMiplevel = ViewDesc.Texture3D.MipSlice;
      Descriptor.miplevelCount = 1;
      Descriptor.firstArraySlice = 0;
      Descriptor.arraySize = 1;
      AttachmentDesc.DepthPlane = ViewDesc.Texture3D.FirstWSlice;
      GetRenderTargetSize(pTexture, Descriptor.firstMiplevel, AttachmentDesc);
      return S_OK;
    }
    if (ViewDesc.Texture3D.FirstWSlice == 0) {
      if (ViewDesc.Texture3D.WSize != mipDepth) {
        WARN("Created a subview of 3D texture.");
      }
      Descriptor.type = WMTTextureType3D;
      Descriptor.format = metal_format.PixelFormat;
      Descriptor.firstMiplevel = ViewDesc.Texture3D.MipSlice;
      Descriptor.miplevelCount = 1;
      Descriptor.firstArraySlice = 0;
      Descriptor.arraySize = 1;
      AttachmentDesc.RenderTargetArrayLength = ViewDesc.Texture3D.WSize;
      GetRenderTargetSize(pTexture, Descriptor.firstMiplevel, AttachmentDesc);
      return S_OK;
    }
    ERR("tex3d rtv creation not properly handled: ", ViewDesc.Texture3D.FirstWSlice, ":", ViewDesc.Texture3D.WSize,
        ":", mipDepth);
    return E_FAIL;
  }
  }
  WARN("Invalid RTV creation: ResourceDim=", uint32_t(ResourceDimension),
       " TextureType=", uint32_t(texture_type), " ViewDimension=", uint32_t(ViewDesc.ViewDimension),
       " MipLevels=", mipCount, " ArraySize=", sliceCount);
  return E_INVALIDARG;
}

template <>
HRESULT
InitializeAndNormalizeViewDescriptor(
    MTLD3D11Device *pDevice, D3D11_RESOURCE_DIMENSION ResourceDimension, DXGI_FORMAT ResourceFormat,
    uint32_t ResourceMiscFlags, unsigned MiplevelCount, unsigned ArraySize, Texture *pTexture,
    D3D11_DEPTH_STENCIL_VIEW_DESC &ViewDesc, MTL_RENDER_PASS_ATTACHMENT_DESC &AttachmentDesc,
    TextureViewDescriptor &Descriptor
) {
  (void)ResourceMiscFlags;
  MTL_DXGI_FORMAT_DESC metal_format;
  if (FAILED(MTLQueryDXGIFormat(pDevice->GetMTLDevice(), ViewDesc.Format, metal_format)) ||
      metal_format.PixelFormat == WMTPixelFormatInvalid) {
    WARN("Failed to create DSV due to unsupported format ", ViewDesc.Format);
    return E_INVALIDARG;
  }
  if (!IsDepthStencilViewFormat(ViewDesc.Format) ||
      !AreDXGIResourceAndViewFormatsCompatible(ResourceFormat, ViewDesc.Format) ||
      metal_format.PixelFormat != pTexture->pixelFormat()) {
    WARN("DSV format ", ViewDesc.Format, " (wmt=", uint32_t(metal_format.PixelFormat),
         ") incompatible with resource format ", ResourceFormat,
         " (wmt=", uint32_t(pTexture->pixelFormat()), ")");
    return E_INVALIDARG;
  }

  ViewDesc.Flags = ViewDesc.Flags & 3;
  AttachmentDesc.DepthPlane = 0;
  AttachmentDesc.RenderTargetArrayLength = 0;
  AttachmentDesc.SampleCount = pTexture->sampleCount();

  uint32_t mipCount = 0, sliceCount = 0;
  GetEffectiveTextureBounds(ResourceDimension, MiplevelCount, ArraySize, pTexture, mipCount, sliceCount);
  auto texture_type = pTexture->textureType();

  switch (ViewDesc.ViewDimension) {
  default:
    break;
  case D3D11_DSV_DIMENSION_TEXTURE1D: {
    if (ResourceDimension != D3D11_RESOURCE_DIMENSION_TEXTURE1D || sliceCount == 0 ||
        (texture_type != WMTTextureType2D && texture_type != WMTTextureType2DArray)) {
      break;
    }
    if (!ValidateMipSlice(mipCount, ViewDesc.Texture1D.MipSlice)) {
      WARN("DSV Texture1D MipSlice ", ViewDesc.Texture1D.MipSlice, " out of bounds for MipLevels=", mipCount);
      return E_INVALIDARG;
    }
    Descriptor.type = WMTTextureType2D;
    Descriptor.format = metal_format.PixelFormat;
    Descriptor.firstMiplevel = ViewDesc.Texture1D.MipSlice;
    Descriptor.miplevelCount = 1;
    Descriptor.firstArraySlice = 0;
    Descriptor.arraySize = 1;
    GetRenderTargetSize(pTexture, Descriptor.firstMiplevel, AttachmentDesc);
    return S_OK;
  }
  case D3D11_DSV_DIMENSION_TEXTURE1DARRAY: {
    if (ResourceDimension != D3D11_RESOURCE_DIMENSION_TEXTURE1D ||
        (texture_type != WMTTextureType2D && texture_type != WMTTextureType2DArray)) {
      break;
    }
    if (!ValidateMipSlice(mipCount, ViewDesc.Texture1DArray.MipSlice)) {
      WARN("DSV Texture1DArray MipSlice ", ViewDesc.Texture1DArray.MipSlice, " out of bounds for MipLevels=", mipCount);
      return E_INVALIDARG;
    }
    if (!ValidateAndNormalizeSliceRange(
            sliceCount, ViewDesc.Texture1DArray.FirstArraySlice, ViewDesc.Texture1DArray.ArraySize
        )) {
      WARN("DSV Texture1DArray slice range [", ViewDesc.Texture1DArray.FirstArraySlice, ", +",
           ViewDesc.Texture1DArray.ArraySize, ") out of bounds for ArraySize=", sliceCount);
      return E_INVALIDARG;
    }
    Descriptor.type = WMTTextureType2DArray;
    Descriptor.format = metal_format.PixelFormat;
    Descriptor.firstMiplevel = ViewDesc.Texture1DArray.MipSlice;
    Descriptor.miplevelCount = 1;
    Descriptor.firstArraySlice = ViewDesc.Texture1DArray.FirstArraySlice;
    Descriptor.arraySize = ViewDesc.Texture1DArray.ArraySize;
    AttachmentDesc.RenderTargetArrayLength = Descriptor.arraySize;
    GetRenderTargetSize(pTexture, Descriptor.firstMiplevel, AttachmentDesc);
    return S_OK;
  }
  case D3D11_DSV_DIMENSION_TEXTURE2D: {
    if (ResourceDimension != D3D11_RESOURCE_DIMENSION_TEXTURE2D || sliceCount == 0 ||
        (texture_type != WMTTextureType2D && texture_type != WMTTextureType2DArray &&
         texture_type != WMTTextureTypeCube && texture_type != WMTTextureTypeCubeArray)) {
      break;
    }
    if (!ValidateMipSlice(mipCount, ViewDesc.Texture2D.MipSlice)) {
      WARN("DSV Texture2D MipSlice ", ViewDesc.Texture2D.MipSlice, " out of bounds for MipLevels=", mipCount);
      return E_INVALIDARG;
    }
    Descriptor.type = WMTTextureType2D;
    Descriptor.format = metal_format.PixelFormat;
    Descriptor.firstMiplevel = ViewDesc.Texture2D.MipSlice;
    Descriptor.miplevelCount = 1;
    Descriptor.firstArraySlice = 0;
    Descriptor.arraySize = 1;
    GetRenderTargetSize(pTexture, Descriptor.firstMiplevel, AttachmentDesc);
    return S_OK;
  }
  case D3D11_DSV_DIMENSION_TEXTURE2DARRAY: {
    if (ResourceDimension != D3D11_RESOURCE_DIMENSION_TEXTURE2D ||
        (texture_type != WMTTextureType2D && texture_type != WMTTextureType2DArray &&
         texture_type != WMTTextureTypeCube && texture_type != WMTTextureTypeCubeArray)) {
      break;
    }
    if (!ValidateMipSlice(mipCount, ViewDesc.Texture2DArray.MipSlice)) {
      WARN("DSV Texture2DArray MipSlice ", ViewDesc.Texture2DArray.MipSlice, " out of bounds for MipLevels=", mipCount);
      return E_INVALIDARG;
    }
    if (!ValidateAndNormalizeSliceRange(
            sliceCount, ViewDesc.Texture2DArray.FirstArraySlice, ViewDesc.Texture2DArray.ArraySize
        )) {
      WARN("DSV Texture2DArray slice range [", ViewDesc.Texture2DArray.FirstArraySlice, ", +",
           ViewDesc.Texture2DArray.ArraySize, ") out of bounds for ArraySize=", sliceCount);
      return E_INVALIDARG;
    }
    Descriptor.type = WMTTextureType2DArray;
    Descriptor.format = metal_format.PixelFormat;
    Descriptor.firstMiplevel = ViewDesc.Texture2DArray.MipSlice;
    Descriptor.miplevelCount = 1;
    Descriptor.firstArraySlice = ViewDesc.Texture2DArray.FirstArraySlice;
    Descriptor.arraySize = ViewDesc.Texture2DArray.ArraySize;
    AttachmentDesc.RenderTargetArrayLength = Descriptor.arraySize;
    GetRenderTargetSize(pTexture, Descriptor.firstMiplevel, AttachmentDesc);
    return S_OK;
  }
  case D3D11_DSV_DIMENSION_TEXTURE2DMS: {
    if (ResourceDimension != D3D11_RESOURCE_DIMENSION_TEXTURE2D || mipCount == 0 || sliceCount == 0) {
      break;
    }
    if (texture_type == WMTTextureType2DMultisample || texture_type == WMTTextureType2DMultisampleArray) {
      Descriptor.type = WMTTextureType2DMultisample;
      Descriptor.format = metal_format.PixelFormat;
      Descriptor.firstMiplevel = 0;
      Descriptor.miplevelCount = 1;
      Descriptor.firstArraySlice = 0;
      Descriptor.arraySize = 1;
      GetRenderTargetSize(pTexture, Descriptor.firstMiplevel, AttachmentDesc);
      return S_OK;
    }
    if (texture_type == WMTTextureType2D || texture_type == WMTTextureType2DArray ||
        texture_type == WMTTextureTypeCube || texture_type == WMTTextureTypeCubeArray) {
      // cursed use case: MS view on non-MS texture (SampleCount = 1)
      Descriptor.type = WMTTextureType2D;
      Descriptor.format = metal_format.PixelFormat;
      Descriptor.firstMiplevel = 0;
      Descriptor.miplevelCount = 1;
      Descriptor.firstArraySlice = 0;
      Descriptor.arraySize = 1;
      GetRenderTargetSize(pTexture, Descriptor.firstMiplevel, AttachmentDesc);
      return S_OK;
    }
    break;
  }
  case D3D11_DSV_DIMENSION_TEXTURE2DMSARRAY: {
    if (ResourceDimension != D3D11_RESOURCE_DIMENSION_TEXTURE2D || mipCount == 0) {
      break;
    }
    if (!ValidateAndNormalizeSliceRange(
            sliceCount, ViewDesc.Texture2DMSArray.FirstArraySlice, ViewDesc.Texture2DMSArray.ArraySize
        )) {
      WARN("DSV Texture2DMSArray slice range [", ViewDesc.Texture2DMSArray.FirstArraySlice, ", +",
           ViewDesc.Texture2DMSArray.ArraySize, ") out of bounds for ArraySize=", sliceCount);
      return E_INVALIDARG;
    }
    if (texture_type == WMTTextureType2DMultisample || texture_type == WMTTextureType2DMultisampleArray) {
      Descriptor.type = WMTTextureType2DMultisampleArray;
      Descriptor.format = metal_format.PixelFormat;
      Descriptor.firstMiplevel = 0;
      Descriptor.miplevelCount = 1;
      Descriptor.firstArraySlice = ViewDesc.Texture2DMSArray.FirstArraySlice;
      Descriptor.arraySize = ViewDesc.Texture2DMSArray.ArraySize;
      AttachmentDesc.RenderTargetArrayLength = Descriptor.arraySize;
      GetRenderTargetSize(pTexture, Descriptor.firstMiplevel, AttachmentDesc);
      return S_OK;
    }
    if (texture_type == WMTTextureType2D || texture_type == WMTTextureType2DArray) {
      // cursed use case: MS view on non-MS texture (SampleCount = 1)
      Descriptor.type = WMTTextureType2DArray;
      Descriptor.format = metal_format.PixelFormat;
      Descriptor.firstMiplevel = 0;
      Descriptor.miplevelCount = 1;
      Descriptor.firstArraySlice = ViewDesc.Texture2DMSArray.FirstArraySlice;
      Descriptor.arraySize = ViewDesc.Texture2DMSArray.ArraySize;
      AttachmentDesc.RenderTargetArrayLength = Descriptor.arraySize;
      GetRenderTargetSize(pTexture, Descriptor.firstMiplevel, AttachmentDesc);
      return S_OK;
    }
    break;
  }
  }
  WARN("Invalid DSV creation: ResourceDim=", uint32_t(ResourceDimension),
       " TextureType=", uint32_t(texture_type), " ViewDimension=", uint32_t(ViewDesc.ViewDimension),
       " MipLevels=", mipCount, " ArraySize=", sliceCount);
  return E_INVALIDARG;
}

template <>
void DowngradeViewDescription(const D3D11_SHADER_RESOURCE_VIEW_DESC1 &src,
                              D3D11_SHADER_RESOURCE_VIEW_DESC *pDst) {
  pDst->ViewDimension = src.ViewDimension;
  pDst->Format = src.Format;
  switch (src.ViewDimension) {
  case D3D_SRV_DIMENSION_UNKNOWN:
    break;
  case D3D_SRV_DIMENSION_BUFFER:
    pDst->Buffer = src.Buffer;
    break;
  case D3D_SRV_DIMENSION_TEXTURE1D:
    pDst->Texture1D = src.Texture1D;
    break;
  case D3D_SRV_DIMENSION_TEXTURE1DARRAY:
    pDst->Texture1DArray = src.Texture1DArray;
    break;
  case D3D_SRV_DIMENSION_TEXTURE2D: {
    pDst->Texture2D.MipLevels = src.Texture2D.MipLevels;
    pDst->Texture2D.MostDetailedMip = src.Texture2D.MostDetailedMip;
    break;
  }
  case D3D_SRV_DIMENSION_TEXTURE2DARRAY: {
    pDst->Texture2DArray.ArraySize = src.Texture2DArray.ArraySize;
    pDst->Texture2DArray.FirstArraySlice = src.Texture2DArray.FirstArraySlice;
    pDst->Texture2DArray.MipLevels = src.Texture2DArray.MipLevels;
    pDst->Texture2DArray.MostDetailedMip = src.Texture2DArray.MostDetailedMip;
    break;
  }
  case D3D_SRV_DIMENSION_TEXTURE2DMS:
    pDst->Texture2DMS = src.Texture2DMS;
    break;
  case D3D_SRV_DIMENSION_TEXTURE2DMSARRAY:
    pDst->Texture2DMSArray = src.Texture2DMSArray;
    break;
  case D3D_SRV_DIMENSION_TEXTURE3D:
    pDst->Texture3D = src.Texture3D;
    break;
  case D3D_SRV_DIMENSION_TEXTURECUBE:
    pDst->TextureCube = src.TextureCube;
    break;
  case D3D_SRV_DIMENSION_TEXTURECUBEARRAY:
    pDst->TextureCubeArray = src.TextureCubeArray;
    break;
  case D3D_SRV_DIMENSION_BUFFEREX:
    pDst->BufferEx = src.BufferEx;
    break;
  }
}

template <>
void DowngradeViewDescription(const D3D11_RENDER_TARGET_VIEW_DESC1 &src,
                              D3D11_RENDER_TARGET_VIEW_DESC *pDst) {
  pDst->ViewDimension = src.ViewDimension;
  pDst->Format = src.Format;
  switch (src.ViewDimension) {
  case D3D11_RTV_DIMENSION_UNKNOWN:
    break;
  case D3D11_RTV_DIMENSION_BUFFER:
    pDst->Buffer = src.Buffer;
    break;
  case D3D11_RTV_DIMENSION_TEXTURE1D:
    pDst->Texture1D = src.Texture1D;
    break;
  case D3D11_RTV_DIMENSION_TEXTURE1DARRAY:
    pDst->Texture1DArray = src.Texture1DArray;
    break;
  case D3D11_RTV_DIMENSION_TEXTURE2D: {
    pDst->Texture2D.MipSlice = src.Texture2D.MipSlice;
    break;
  }
  case D3D11_RTV_DIMENSION_TEXTURE2DARRAY: {
    pDst->Texture2DArray.ArraySize = src.Texture2DArray.ArraySize;
    pDst->Texture2DArray.FirstArraySlice = src.Texture2DArray.FirstArraySlice;
    pDst->Texture2DArray.MipSlice = src.Texture2DArray.MipSlice;
    break;
  }
  case D3D11_RTV_DIMENSION_TEXTURE2DMS:
    pDst->Texture2DMS = src.Texture2DMS;
    break;
  case D3D11_RTV_DIMENSION_TEXTURE2DMSARRAY:
    pDst->Texture2DMSArray = src.Texture2DMSArray;
    break;
  case D3D11_RTV_DIMENSION_TEXTURE3D:
    pDst->Texture3D = src.Texture3D;
    break;
  }
}

template <>
void DowngradeViewDescription(const D3D11_UNORDERED_ACCESS_VIEW_DESC1 &src,
                              D3D11_UNORDERED_ACCESS_VIEW_DESC *pDst) {
  pDst->ViewDimension = src.ViewDimension;
  pDst->Format = src.Format;
  switch (src.ViewDimension) {
  case D3D11_UAV_DIMENSION_UNKNOWN:
    break;
  case D3D11_UAV_DIMENSION_BUFFER:
    pDst->Buffer = src.Buffer;
    break;
  case D3D11_UAV_DIMENSION_TEXTURE1D:
    pDst->Texture1D = src.Texture1D;
    break;
  case D3D11_UAV_DIMENSION_TEXTURE1DARRAY:
    pDst->Texture1DArray = src.Texture1DArray;
    break;
  case D3D11_UAV_DIMENSION_TEXTURE2D: {
    pDst->Texture2D.MipSlice = src.Texture2D.MipSlice;
    break;
  }
  case D3D11_UAV_DIMENSION_TEXTURE2DARRAY: {
    pDst->Texture2DArray.MipSlice = src.Texture2DArray.MipSlice;
    pDst->Texture2DArray.FirstArraySlice = src.Texture2DArray.FirstArraySlice;
    pDst->Texture2DArray.ArraySize = src.Texture2DArray.ArraySize;
    break;
  }
  case D3D11_UAV_DIMENSION_TEXTURE3D:
    pDst->Texture3D = src.Texture3D;
    break;
  }
}

template <>
void UpgradeViewDescription(const D3D11_SHADER_RESOURCE_VIEW_DESC *pSrc,
                            D3D11_SHADER_RESOURCE_VIEW_DESC1 &dst) {
  dst.Format = pSrc->Format;
  dst.ViewDimension = pSrc->ViewDimension;
  switch (pSrc->ViewDimension) {
  case D3D_SRV_DIMENSION_UNKNOWN:
    break;
  case D3D_SRV_DIMENSION_BUFFER:
    dst.Buffer = pSrc->Buffer;
    break;
  case D3D_SRV_DIMENSION_TEXTURE1D:
    dst.Texture1D = pSrc->Texture1D;
    break;
  case D3D_SRV_DIMENSION_TEXTURE1DARRAY:
    dst.Texture1DArray = pSrc->Texture1DArray;
    break;
  case D3D_SRV_DIMENSION_TEXTURE2D: {
    dst.Texture2D.MipLevels = pSrc->Texture2D.MipLevels;
    dst.Texture2D.MostDetailedMip = pSrc->Texture2D.MostDetailedMip;
    dst.Texture2D.PlaneSlice = 0;
    break;
  }
  case D3D_SRV_DIMENSION_TEXTURE2DARRAY: {
    dst.Texture2DArray.MipLevels = pSrc->Texture2DArray.MipLevels;
    dst.Texture2DArray.MostDetailedMip = pSrc->Texture2DArray.MostDetailedMip;
    dst.Texture2DArray.ArraySize = pSrc->Texture2DArray.ArraySize;
    dst.Texture2DArray.FirstArraySlice = pSrc->Texture2DArray.FirstArraySlice;
    dst.Texture2DArray.PlaneSlice = 0;
    break;
  }
  case D3D_SRV_DIMENSION_TEXTURE2DMS:
    dst.Texture2DMS = pSrc->Texture2DMS;
    break;
  case D3D_SRV_DIMENSION_TEXTURE2DMSARRAY:
    dst.Texture2DMSArray = pSrc->Texture2DMSArray;
    break;
  case D3D_SRV_DIMENSION_TEXTURE3D:
    dst.Texture3D = pSrc->Texture3D;
    break;
  case D3D_SRV_DIMENSION_TEXTURECUBE:
    dst.TextureCube = pSrc->TextureCube;
    break;
  case D3D_SRV_DIMENSION_TEXTURECUBEARRAY:
    dst.TextureCubeArray = pSrc->TextureCubeArray;
    break;
  case D3D_SRV_DIMENSION_BUFFEREX:
    dst.BufferEx = pSrc->BufferEx;
    break;
  }
};

template <>
void UpgradeViewDescription(const D3D11_UNORDERED_ACCESS_VIEW_DESC *pSrc,
                            D3D11_UNORDERED_ACCESS_VIEW_DESC1 &dst) {
  dst.Format = pSrc->Format;
  dst.ViewDimension = pSrc->ViewDimension;
  switch (pSrc->ViewDimension) {
  case D3D11_UAV_DIMENSION_UNKNOWN:
    break;
  case D3D11_UAV_DIMENSION_BUFFER:
    dst.Buffer = pSrc->Buffer;
    break;
  case D3D11_UAV_DIMENSION_TEXTURE1D:
    dst.Texture1D = pSrc->Texture1D;
    break;
  case D3D11_UAV_DIMENSION_TEXTURE1DARRAY:
    dst.Texture1DArray = pSrc->Texture1DArray;
    break;
  case D3D11_UAV_DIMENSION_TEXTURE2D: {
    dst.Texture2D.MipSlice = pSrc->Texture2D.MipSlice;
    dst.Texture2D.PlaneSlice = 0;
    break;
  }
  case D3D11_UAV_DIMENSION_TEXTURE2DARRAY: {
    dst.Texture2DArray.MipSlice = pSrc->Texture2DArray.MipSlice;
    dst.Texture2DArray.ArraySize = pSrc->Texture2DArray.ArraySize;
    dst.Texture2DArray.FirstArraySlice = pSrc->Texture2DArray.FirstArraySlice;
    dst.Texture2DArray.PlaneSlice = 0;
    break;
  }
  case D3D11_UAV_DIMENSION_TEXTURE3D:
    dst.Texture3D = pSrc->Texture3D;
    break;
  }
};

template <>
void UpgradeViewDescription(const D3D11_RENDER_TARGET_VIEW_DESC *pSrc,
                            D3D11_RENDER_TARGET_VIEW_DESC1 &dst) {
  dst.Format = pSrc->Format;
  dst.ViewDimension = pSrc->ViewDimension;
  switch (pSrc->ViewDimension) {
  case D3D11_RTV_DIMENSION_UNKNOWN:
    break;
  case D3D11_RTV_DIMENSION_BUFFER:
    dst.Buffer = pSrc->Buffer;
    break;
  case D3D11_RTV_DIMENSION_TEXTURE1D:
    dst.Texture1D = pSrc->Texture1D;
    break;
  case D3D11_RTV_DIMENSION_TEXTURE1DARRAY:
    dst.Texture1DArray = pSrc->Texture1DArray;
    break;
  case D3D11_RTV_DIMENSION_TEXTURE2D: {
    dst.Texture2D.MipSlice = pSrc->Texture2D.MipSlice;
    dst.Texture2D.PlaneSlice = 0;
    break;
  }
  case D3D11_RTV_DIMENSION_TEXTURE2DARRAY: {
    dst.Texture2DArray.MipSlice = pSrc->Texture2DArray.MipSlice;
    dst.Texture2DArray.ArraySize = pSrc->Texture2DArray.ArraySize;
    dst.Texture2DArray.FirstArraySlice = pSrc->Texture2DArray.FirstArraySlice;
    dst.Texture2DArray.PlaneSlice = 0;
    break;
  }
  case D3D11_RTV_DIMENSION_TEXTURE2DMS:
    dst.Texture2DMS = pSrc->Texture2DMS;
    break;
  case D3D11_RTV_DIMENSION_TEXTURE2DMSARRAY:
    dst.Texture2DMSArray = pSrc->Texture2DMSArray;
    break;
  case D3D11_RTV_DIMENSION_TEXTURE3D:
    dst.Texture3D = pSrc->Texture3D;
    break;
  }
};

} // namespace dxmt