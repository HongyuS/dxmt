#pragma once

#include "Metal.hpp"
#include <map>

namespace dxmt {
enum class FormatCapability : int {
  None = 0,
  Atomic = 0x1,
  Filter = 0x2,
  Write = 0x4,
  Color = 0x8,
  Blend = 0x10,
  MSAA = 0x20,
  Sparse = 0x40,
  Resolve = 0x80,
  DepthStencil = 0x100,
  TextureBufferRead = 0x200,
  TextureBufferWrite = 0x400,
  TextureBufferReadWrite = 0x800
};

class FormatCapabilityInspector {
public:
  std::map<WMTPixelFormat, FormatCapability> textureCapabilities{};
  void Inspect(WMT::Device device);
};

WMTPixelFormat Forget_sRGB(WMTPixelFormat format);
WMTPixelFormat Recall_sRGB(WMTPixelFormat format);

inline bool
Is_sRGBVariant(WMTPixelFormat format) {
  return Forget_sRGB(format) != format;
}

bool IsBlockCompressionFormat(WMTPixelFormat format);

/* Metal statically type-checks shader outputs against attachment
 * formats, so pipelines that mix float outputs with integer
 * attachments (undefined but legal in D3D11) need the output register
 * redeclared with the attachment's component type. */
inline bool
IsUintColorFormat(WMTPixelFormat format) {
  switch (format) {
  case WMTPixelFormatR8Uint:
  case WMTPixelFormatR16Uint:
  case WMTPixelFormatRG8Uint:
  case WMTPixelFormatR32Uint:
  case WMTPixelFormatRG16Uint:
  case WMTPixelFormatRGBA8Uint:
  case WMTPixelFormatRGB10A2Uint:
  case WMTPixelFormatRG32Uint:
  case WMTPixelFormatRGBA16Uint:
  case WMTPixelFormatRGBA32Uint:
    return true;
  default:
    return false;
  }
}

inline bool
IsSintColorFormat(WMTPixelFormat format) {
  switch (format) {
  case WMTPixelFormatR8Sint:
  case WMTPixelFormatR16Sint:
  case WMTPixelFormatRG8Sint:
  case WMTPixelFormatR32Sint:
  case WMTPixelFormatRG16Sint:
  case WMTPixelFormatRGBA8Sint:
  case WMTPixelFormatRG32Sint:
  case WMTPixelFormatRGBA16Sint:
  case WMTPixelFormatRGBA32Sint:
    return true;
  default:
    return false;
  }
}

inline bool
IsIntegerColorFormat(WMTPixelFormat format) {
  return IsUintColorFormat(format) || IsSintColorFormat(format);
}

uint32_t DepthStencilPlanarFlags(WMTPixelFormat format);

enum MTL_DXGI_FORMAT_FLAG {
  MTL_DXGI_FORMAT_TYPELESS = 1,
  MTL_DXGI_FORMAT_BC = 2,
  MTL_DXGI_FORMAT_BACKBUFFER = 4,
  MTL_DXGI_FORMAT_DEPTH_PLANER = 16,
  MTL_DXGI_FORMAT_STENCIL_PLANER = 32,
  MTL_DXGI_FORMAT_EMULATED_D24 = 256,
  MTL_DXGI_FORMAT_EMULATED_LINEAR_DEPTH_STENCIL = 512,
  /* device has no BC support: PixelFormat is the uncompressed stand-in,
   * EmulatedBC the original BC format; uploads decompress on the CPU */
  MTL_DXGI_FORMAT_EMULATED_BC = 1024,
  /* Metal has no 96-bit RGB32 texture format: PixelFormat is RGBA32*,
   * BytesPerTexel stays 12 for guest pitches, and texture uploads expand
   * 3x32-bit texels to 4x32-bit (with A=1.0f for float or 1 for int). */
  MTL_DXGI_FORMAT_EMULATED_RGB32 = 2048,
};

static inline void
ExpandRGB32ToRGBA32(
    void *dst, const void *src, uint32_t width, uint32_t height, size_t src_row_pitch, bool is_float
) {
  uint32_t alpha_bits = is_float ? 0x3f800000u : 1u;
  auto *out = static_cast<uint32_t *>(dst);
  auto *in_base = static_cast<const uint8_t *>(src);
  size_t row_step = src_row_pitch ? src_row_pitch : (size_t)width * 12;
  for (uint32_t y = 0; y < height; y++) {
    auto *in = reinterpret_cast<const uint32_t *>(in_base + (size_t)y * row_step);
    for (uint32_t x = 0; x < width; x++) {
      out[0] = in[0];
      out[1] = in[1];
      out[2] = in[2];
      out[3] = alpha_bits;
      in += 3;
      out += 4;
    }
  }
}

struct MTL_DXGI_FORMAT_DESC {
  WMTPixelFormat PixelFormat;
  WMTAttributeFormat AttributeFormat;
  union {
    uint32_t BytesPerTexel;
    uint32_t BlockSize;
  };
  uint16_t PlanarCount;
  uint16_t Flag;
  /* the BC format PixelFormat stands in for, when MTL_DXGI_FORMAT_EMULATED_BC */
  WMTPixelFormat EmulatedBC;
};

int32_t MTLQueryDXGIFormat(WMT::Device device, uint32_t format, MTL_DXGI_FORMAT_DESC &description);

uint32_t MTLGetTexelSize(WMTPixelFormat format);

WMTPixelFormat MTLGetUnsignedIntegerFormat(WMTPixelFormat format);

bool IsUnorm8RenderTargetFormat(WMTPixelFormat format);

bool IsIntegerFormat(WMTPixelFormat format);

void SanitizeRTVClearColor(WMTPixelFormat format, WMTClearColor &color);

} // namespace dxmt