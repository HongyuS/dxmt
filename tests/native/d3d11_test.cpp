/*
 * Offscreen D3D11 smoke suite for libdxmt-native.
 *
 * Runs the same binary on macOS and on the headless Apple platforms (iOS,
 * tvOS, ...): no swapchain, no window -- every test renders or computes into
 * ordinary resources and reads the result back through a STAGING copy.
 *
 * Output is line-oriented so runs are diffable across platforms:
 *   [PASS]/[FAIL] <test>: <detail>
 *   [CRC] <test>.<image> = <crc32>      -- payload for cross-platform compare
 *   [INFO] ...                          -- environment, never compared
 * A summary line ends the run.  Exit code is the number of failures.
 */

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d11_4.h>

#include <cinttypes>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/file.h>
#include <string>
#include <unistd.h>
#include <vector>

#include "shaders_dxbc.h"

extern "C" {
void *dxmt_event_create(int manual_reset, int initial_state);
void dxmt_event_close(void *);
int dxmt_event_wait(void *, uint64_t timeout_ns);
int32_t dxmt_d3d11_buffer_bind_external_fd(void *, int fd, uint64_t backing_length, uint32_t cookie);
int dxmt_d3d11_buffer_external_cookie(void *, void *mapped_ptr, uint32_t *out_cookie);
}
#include <sys/mman.h>

static FILE *g_out = nullptr;
static int g_fails = 0;
static int g_passes = 0;

static void
emit(const char *fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  char line[1024];
  vsnprintf(line, sizeof(line), fmt, ap);
  va_end(ap);
  fprintf(g_out, "%s\n", line);
  fflush(g_out);
  if (g_out != stdout) {
    fprintf(stdout, "%s\n", line);
    fflush(stdout);
  }
}

#define CHECK(test, cond, ...)                                                                                         \
  do {                                                                                                                 \
    if (cond) {                                                                                                        \
      g_passes++;                                                                                                      \
      emit("[PASS] %s: %s", test, #cond);                                                                              \
    } else {                                                                                                           \
      g_fails++;                                                                                                       \
      emit("[FAIL] %s: %s", test, #cond);                                                                              \
      __VA_ARGS__;                                                                                                     \
    }                                                                                                                  \
  } while (0)

#define CHECK_HR(test, expr)                                                                                           \
  do {                                                                                                                 \
    HRESULT hr_ = (expr);                                                                                              \
    if (SUCCEEDED(hr_)) {                                                                                              \
      g_passes++;                                                                                                      \
      emit("[PASS] %s: %s", test, #expr);                                                                              \
    } else {                                                                                                           \
      g_fails++;                                                                                                       \
      emit("[FAIL] %s: %s -> hr=0x%08x", test, #expr, (unsigned)hr_);                                                  \
      return;                                                                                                          \
    }                                                                                                                  \
  } while (0)

static uint32_t
crc32_of(const void *data, size_t len) {
  static uint32_t table[256];
  static bool init = false;
  if (!init) {
    for (uint32_t i = 0; i < 256; i++) {
      uint32_t c = i;
      for (int k = 0; k < 8; k++)
        c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
      table[i] = c;
    }
    init = true;
  }
  uint32_t crc = 0xFFFFFFFFu;
  const uint8_t *p = (const uint8_t *)data;
  while (len--)
    crc = table[(crc ^ *p++) & 0xFF] ^ (crc >> 8);
  return crc ^ 0xFFFFFFFFu;
}

template <typename T> struct Com {
  T *p = nullptr;
  ~Com() {
    if (p)
      p->Release();
  }
  T *operator->() const { return p; }
  T **operator&() { return &p; }
  operator T *() const { return p; }
  explicit operator bool() const { return p != nullptr; }
};

struct Vertex {
  float pos[2];
  float uv[2];
  float color[4];
};

static const D3D11_INPUT_ELEMENT_DESC kLayout[] = {
    {"POSITION", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 0, D3D11_INPUT_PER_VERTEX_DATA, 0},
    {"TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 8, D3D11_INPUT_PER_VERTEX_DATA, 0},
    {"COLOR", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 16, D3D11_INPUT_PER_VERTEX_DATA, 0},
};

/* Shared state for the render tests */
struct Ctx {
  Com<ID3D11Device> device;
  Com<ID3D11DeviceContext> ctx;
  D3D_FEATURE_LEVEL fl = (D3D_FEATURE_LEVEL)0;
};

static bool
create_device(Ctx &c) {
  const D3D_FEATURE_LEVEL levels[] = {
      D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_10_1, D3D_FEATURE_LEVEL_10_0
  };
  HRESULT hr = D3D11CreateDevice(
      nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, levels, 4, D3D11_SDK_VERSION, &c.device, &c.fl, &c.ctx
  );
  if (FAILED(hr)) {
    emit("[FAIL] device_create: D3D11CreateDevice -> hr=0x%08x", (unsigned)hr);
    g_fails++;
    return false;
  }
  return true;
}

/* Copy any Texture2D to a fresh STAGING twin and map it. Returns tightly
 * packed bytes (pitch removed). */
static std::vector<uint8_t>
readback_tex2d(Ctx &c, ID3D11Texture2D *tex, UINT subresource, UINT bytes_per_pixel) {
  D3D11_TEXTURE2D_DESC desc;
  tex->GetDesc(&desc);
  desc.Usage = D3D11_USAGE_STAGING;
  desc.BindFlags = 0;
  desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
  desc.MiscFlags = 0;
  Com<ID3D11Texture2D> staging;
  if (FAILED(c.device->CreateTexture2D(&desc, nullptr, &staging)))
    return {};
  c.ctx->CopyResource(staging, tex);
  D3D11_MAPPED_SUBRESOURCE map = {};
  if (FAILED(c.ctx->Map(staging, subresource, D3D11_MAP_READ, 0, &map)))
    return {};
  UINT mip = subresource % desc.MipLevels;
  UINT w = desc.Width >> mip ? desc.Width >> mip : 1;
  UINT h = desc.Height >> mip ? desc.Height >> mip : 1;
  std::vector<uint8_t> out(w * h * bytes_per_pixel);
  for (UINT y = 0; y < h; y++)
    memcpy(&out[y * w * bytes_per_pixel], (uint8_t *)map.pData + y * map.RowPitch, w * bytes_per_pixel);
  c.ctx->Unmap(staging, subresource);
  return out;
}

static std::vector<uint8_t>
readback_buffer(Ctx &c, ID3D11Buffer *buf) {
  D3D11_BUFFER_DESC desc;
  buf->GetDesc(&desc);
  desc.Usage = D3D11_USAGE_STAGING;
  desc.BindFlags = 0;
  desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
  desc.MiscFlags = 0;
  desc.StructureByteStride = 0;
  Com<ID3D11Buffer> staging;
  if (FAILED(c.device->CreateBuffer(&desc, nullptr, &staging)))
    return {};
  c.ctx->CopyResource(staging, buf);
  D3D11_MAPPED_SUBRESOURCE map = {};
  if (FAILED(c.ctx->Map(staging, 0, D3D11_MAP_READ, 0, &map)))
    return {};
  std::vector<uint8_t> out((uint8_t *)map.pData, (uint8_t *)map.pData + desc.ByteWidth);
  c.ctx->Unmap(staging, 0);
  return out;
}

static bool
px_eq(const std::vector<uint8_t> &img, UINT w, UINT x, UINT y, uint8_t r, uint8_t g, uint8_t b, uint8_t a, int tol) {
  const uint8_t *p = &img[(y * w + x) * 4];
  return abs(p[0] - r) <= tol && abs(p[1] - g) <= tol && abs(p[2] - b) <= tol && abs(p[3] - a) <= tol;
}

static void
log_px(const std::vector<uint8_t> &img, UINT w, UINT x, UINT y, const char *tag) {
  const uint8_t *p = &img[(y * w + x) * 4];
  emit("[INFO]   %s px(%u,%u) = %u,%u,%u,%u", tag, x, y, p[0], p[1], p[2], p[3]);
}

/* ============================ tests ============================ */

static void
test_device_info(Ctx &c) {
  const char *T = "device_info";
  emit("[INFO] feature_level = 0x%x", c.fl);
  CHECK(T, c.fl >= D3D_FEATURE_LEVEL_11_0);

  Com<IDXGIDevice> dxgi_dev;
  CHECK_HR(T, c.device->QueryInterface(__uuidof(IDXGIDevice), (void **)&dxgi_dev));
  Com<IDXGIAdapter> adapter;
  CHECK_HR(T, dxgi_dev->GetAdapter(&adapter));
  DXGI_ADAPTER_DESC ad = {};
  CHECK_HR(T, adapter->GetDesc(&ad));
  char name[129] = {};
  for (int i = 0; i < 128 && ad.Description[i]; i++)
    name[i] = (char)(ad.Description[i] < 128 ? ad.Description[i] : '?');
  emit("[INFO] adapter = '%s' vid=0x%04x vram=%zu MB", name, ad.VendorId, (size_t)(ad.DedicatedVideoMemory >> 20));

  D3D11_FEATURE_DATA_THREADING th = {};
  CHECK_HR(T, c.device->CheckFeatureSupport(D3D11_FEATURE_THREADING, &th, sizeof(th)));
  emit("[INFO] threading: concurrent_creates=%d command_lists=%d", th.DriverConcurrentCreates, th.DriverCommandLists);

  Com<ID3D11Device5> dev5;
  CHECK(T, SUCCEEDED(c.device->QueryInterface(__uuidof(ID3D11Device5), (void **)&dev5)));
}

static void
test_format_support(Ctx &c) {
  const char *T = "format_support";
  struct {
    DXGI_FORMAT fmt;
    const char *name;
    UINT required; /* 0 = informational */
  } formats[] = {
      {DXGI_FORMAT_R8G8B8A8_UNORM, "RGBA8", D3D11_FORMAT_SUPPORT_TEXTURE2D | D3D11_FORMAT_SUPPORT_RENDER_TARGET},
      {DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, "RGBA8_SRGB", D3D11_FORMAT_SUPPORT_TEXTURE2D | D3D11_FORMAT_SUPPORT_RENDER_TARGET},
      {DXGI_FORMAT_B8G8R8A8_UNORM, "BGRA8", D3D11_FORMAT_SUPPORT_TEXTURE2D},
      {DXGI_FORMAT_R32G32B32A32_FLOAT, "RGBA32F", D3D11_FORMAT_SUPPORT_TEXTURE2D | D3D11_FORMAT_SUPPORT_RENDER_TARGET},
      {DXGI_FORMAT_R16G16B16A16_FLOAT, "RGBA16F", D3D11_FORMAT_SUPPORT_TEXTURE2D},
      {DXGI_FORMAT_D32_FLOAT, "D32F", D3D11_FORMAT_SUPPORT_DEPTH_STENCIL},
      {DXGI_FORMAT_D24_UNORM_S8_UINT, "D24S8", D3D11_FORMAT_SUPPORT_DEPTH_STENCIL},
      {DXGI_FORMAT_BC1_UNORM, "BC1", 0},
      {DXGI_FORMAT_BC3_UNORM, "BC3", 0},
      {DXGI_FORMAT_BC7_UNORM, "BC7", 0},
  };
  for (auto &f : formats) {
    UINT support = 0;
    HRESULT hr = c.device->CheckFormatSupport(f.fmt, &support);
    emit("[INFO] format %s: hr=0x%08x support=0x%08x", f.name, (unsigned)hr, support);
    if (f.required) {
      char tn[64];
      snprintf(tn, sizeof(tn), "%s.%s", T, f.name);
      CHECK(tn, SUCCEEDED(hr) && (support & f.required) == f.required);
    }
  }
}

/* A typed UAV of B8G8R8A8_UNORM is written as a texture, so the format
 * has UAV_TYPED_STORE (one bit for textures and buffers alike); its X8
 * and sRGB variants allow none.  Metal's texture buffers only read BGRA8,
 * so a typed buffer UAV of it is refused, where one of R8G8B8A8_UNORM is
 * made.  No typed UAV load of BGRA8 either: Metal documents no read_write
 * BGRA8Unorm texture. */
static void
test_format_support2(Ctx &c) {
  const char *T = "format_support2";
  D3D11_FEATURE_DATA_FORMAT_SUPPORT2 a = {DXGI_FORMAT_B8G8R8A8_UNORM, 0};
  D3D11_FEATURE_DATA_FORMAT_SUPPORT2 x = {DXGI_FORMAT_B8G8R8X8_UNORM, 0};
  D3D11_FEATURE_DATA_FORMAT_SUPPORT2 s = {DXGI_FORMAT_B8G8R8A8_UNORM_SRGB, 0};
  CHECK_HR(T, c.device->CheckFeatureSupport(D3D11_FEATURE_FORMAT_SUPPORT2, &a, sizeof(a)));
  CHECK_HR(T, c.device->CheckFeatureSupport(D3D11_FEATURE_FORMAT_SUPPORT2, &x, sizeof(x)));
  CHECK_HR(T, c.device->CheckFeatureSupport(D3D11_FEATURE_FORMAT_SUPPORT2, &s, sizeof(s)));
  emit("[INFO] format_support2 bgra8=0x%08x bgrx8=0x%08x bgra8_srgb=0x%08x", a.OutFormatSupport2,
       x.OutFormatSupport2, s.OutFormatSupport2);
  CHECK(T, (a.OutFormatSupport2 & D3D11_FORMAT_SUPPORT2_UAV_TYPED_STORE) != 0);
  CHECK(T, (x.OutFormatSupport2 & D3D11_FORMAT_SUPPORT2_UAV_TYPED_STORE) == 0);
  CHECK(T, (s.OutFormatSupport2 & D3D11_FORMAT_SUPPORT2_UAV_TYPED_STORE) == 0);
  CHECK(T, ((a.OutFormatSupport2 | x.OutFormatSupport2 | s.OutFormatSupport2) &
            D3D11_FORMAT_SUPPORT2_UAV_TYPED_LOAD) == 0);
  D3D11_FEATURE_DATA_FORMAT_SUPPORT2 r = {DXGI_FORMAT_R8G8B8A8_UNORM, 0};
  CHECK_HR(T, c.device->CheckFeatureSupport(D3D11_FEATURE_FORMAT_SUPPORT2, &r, sizeof(r)));
  CHECK(T, (r.OutFormatSupport2 & D3D11_FORMAT_SUPPORT2_UAV_TYPED_LOAD) != 0);

  D3D11_BUFFER_DESC bd = {};
  bd.ByteWidth = 256;
  bd.Usage = D3D11_USAGE_DEFAULT;
  bd.BindFlags = D3D11_BIND_UNORDERED_ACCESS | D3D11_BIND_SHADER_RESOURCE;
  Com<ID3D11Buffer> buf;
  CHECK_HR(T, c.device->CreateBuffer(&bd, nullptr, &buf));
  D3D11_UNORDERED_ACCESS_VIEW_DESC ud = {};
  ud.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
  ud.Buffer.NumElements = 64;
  ud.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
  Com<ID3D11UnorderedAccessView> rgba;
  CHECK_HR(T, c.device->CreateUnorderedAccessView(buf, &ud, &rgba));
  ud.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
  Com<ID3D11UnorderedAccessView> bgra;
  HRESULT hr = c.device->CreateUnorderedAccessView(buf, &ud, &bgra);
  CHECK(T, hr == E_INVALIDARG && !bgra.p, emit("[INFO] bgra8 buffer uav: hr=0x%08x", (unsigned)hr));
}

static void
test_buffer_roundtrip(Ctx &c) {
  const char *T = "buffer_roundtrip";
  const UINT N = 65536;
  std::vector<uint8_t> pattern(N);
  for (UINT i = 0; i < N; i++)
    pattern[i] = (uint8_t)(i * 2654435761u >> 13);

  /* DEFAULT + UpdateSubresource */
  D3D11_BUFFER_DESC bd = {};
  bd.ByteWidth = N;
  bd.Usage = D3D11_USAGE_DEFAULT;
  bd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
  Com<ID3D11Buffer> buf;
  CHECK_HR(T, c.device->CreateBuffer(&bd, nullptr, &buf));
  c.ctx->UpdateSubresource(buf, 0, nullptr, pattern.data(), 0, 0);
  auto rb = readback_buffer(c, buf);
  CHECK(T, rb == pattern);

  /* IMMUTABLE with init data */
  bd.Usage = D3D11_USAGE_IMMUTABLE;
  D3D11_SUBRESOURCE_DATA init = {pattern.data(), 0, 0};
  Com<ID3D11Buffer> ibuf;
  CHECK_HR(T, c.device->CreateBuffer(&bd, &init, &ibuf));
  rb = readback_buffer(c, ibuf);
  CHECK(T, rb == pattern);

  /* DYNAMIC + Map(WRITE_DISCARD) */
  bd.Usage = D3D11_USAGE_DYNAMIC;
  bd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
  Com<ID3D11Buffer> dbuf;
  CHECK_HR(T, c.device->CreateBuffer(&bd, nullptr, &dbuf));
  D3D11_MAPPED_SUBRESOURCE map = {};
  CHECK_HR(T, c.ctx->Map(dbuf, 0, D3D11_MAP_WRITE_DISCARD, 0, &map));
  memcpy(map.pData, pattern.data(), N);
  c.ctx->Unmap(dbuf, 0);
  rb = readback_buffer(c, dbuf);
  CHECK(T, rb == pattern);

  /* Partial CopySubresourceRegion buffer->buffer */
  Com<ID3D11Buffer> half;
  bd.Usage = D3D11_USAGE_DEFAULT;
  bd.CPUAccessFlags = 0;
  bd.ByteWidth = N / 2;
  CHECK_HR(T, c.device->CreateBuffer(&bd, nullptr, &half));
  D3D11_BOX box = {N / 4, 0, 0, N / 4 + N / 2, 1, 1};
  c.ctx->CopySubresourceRegion(half, 0, 0, 0, 0, buf, 0, &box);
  rb = readback_buffer(c, half);
  CHECK(T, rb.size() == N / 2 && memcmp(rb.data(), pattern.data() + N / 4, N / 2) == 0);
}

static void
test_texture_roundtrip(Ctx &c) {
  const char *T = "texture_roundtrip";
  const UINT W = 64, H = 64;
  std::vector<uint8_t> mip0(W * H * 4), mip1(W / 2 * H / 2 * 4);
  for (size_t i = 0; i < mip0.size(); i++)
    mip0[i] = (uint8_t)(i * 40503u >> 9);
  for (size_t i = 0; i < mip1.size(); i++)
    mip1[i] = (uint8_t)(i * 2246822519u >> 17);

  D3D11_TEXTURE2D_DESC td = {};
  td.Width = W;
  td.Height = H;
  td.MipLevels = 2;
  td.ArraySize = 1;
  td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
  td.SampleDesc = {1, 0};
  td.Usage = D3D11_USAGE_DEFAULT;
  td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
  D3D11_SUBRESOURCE_DATA init[2] = {
      {mip0.data(), W * 4, 0},
      {mip1.data(), W / 2 * 4, 0},
  };
  Com<ID3D11Texture2D> tex;
  CHECK_HR(T, c.device->CreateTexture2D(&td, init, &tex));

  auto rb0 = readback_tex2d(c, tex, 0, 4);
  auto rb1 = readback_tex2d(c, tex, 1, 4);
  CHECK(T, rb0 == mip0);
  CHECK(T, rb1 == mip1);

  /* Partial CopySubresourceRegion into a second texture */
  td.MipLevels = 1;
  Com<ID3D11Texture2D> tex2;
  CHECK_HR(T, c.device->CreateTexture2D(&td, nullptr, &tex2));
  D3D11_BOX box = {8, 8, 0, 40, 40, 1};
  c.ctx->CopySubresourceRegion(tex2, 0, 4, 4, 0, tex, 0, &box);
  auto rb2 = readback_tex2d(c, tex2, 0, 4);
  bool region_ok = true;
  for (UINT y = 0; y < 32 && region_ok; y++)
    region_ok = memcmp(&rb2[((y + 4) * W + 4) * 4], &mip0[((y + 8) * W + 8) * 4], 32 * 4) == 0;
  CHECK(T, region_ok);
}

/* Renders `verts` (triangle list) into a fresh RGBA8 RT of size WxH with the
 * given shaders bound; returns the readback. */
static std::vector<uint8_t>
draw_and_read(
    Ctx &c, UINT W, UINT H, const Vertex *verts, UINT nverts, const void *vs, size_t vs_len, const void *ps,
    size_t ps_len, DXGI_FORMAT rt_format = DXGI_FORMAT_R8G8B8A8_UNORM,
    void (*extra)(Ctx &, ID3D11DeviceContext *) = nullptr, ID3D11DeviceContext *record = nullptr, UINT instances = 0,
    UINT vb_slot = 0
) {
  ID3D11DeviceContext *ctx = record ? record : c.ctx.p;

  D3D11_TEXTURE2D_DESC td = {};
  td.Width = W;
  td.Height = H;
  td.MipLevels = 1;
  td.ArraySize = 1;
  td.Format = rt_format;
  td.SampleDesc = {1, 0};
  td.Usage = D3D11_USAGE_DEFAULT;
  td.BindFlags = D3D11_BIND_RENDER_TARGET;
  Com<ID3D11Texture2D> rt;
  if (FAILED(c.device->CreateTexture2D(&td, nullptr, &rt)))
    return {};
  Com<ID3D11RenderTargetView> rtv;
  if (FAILED(c.device->CreateRenderTargetView(rt, nullptr, &rtv)))
    return {};

  D3D11_BUFFER_DESC bd = {};
  bd.ByteWidth = sizeof(Vertex) * nverts;
  bd.Usage = D3D11_USAGE_IMMUTABLE;
  bd.BindFlags = D3D11_BIND_VERTEX_BUFFER;
  D3D11_SUBRESOURCE_DATA init = {verts, 0, 0};
  Com<ID3D11Buffer> vb;
  if (FAILED(c.device->CreateBuffer(&bd, &init, &vb)))
    return {};

  Com<ID3D11VertexShader> vshader;
  Com<ID3D11PixelShader> pshader;
  Com<ID3D11InputLayout> layout;
  if (FAILED(c.device->CreateVertexShader(vs, vs_len, nullptr, &vshader)))
    return {};
  if (FAILED(c.device->CreatePixelShader(ps, ps_len, nullptr, &pshader)))
    return {};
  D3D11_INPUT_ELEMENT_DESC elems[3];
  memcpy(elems, kLayout, sizeof(elems));
  for (auto &e : elems)
    e.InputSlot = vb_slot;
  if (FAILED(c.device->CreateInputLayout(elems, 3, vs, vs_len, &layout)))
    return {};

  float clear[4] = {0, 0, 0, 1};
  ctx->ClearRenderTargetView(rtv, clear);
  ctx->OMSetRenderTargets(1, &rtv, nullptr);
  D3D11_VIEWPORT vp = {0, 0, (float)W, (float)H, 0, 1};
  ctx->RSSetViewports(1, &vp);
  UINT stride = sizeof(Vertex), offset = 0;
  ctx->IASetVertexBuffers(vb_slot, 1, &vb, &stride, &offset);
  ctx->IASetInputLayout(layout);
  ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
  ctx->VSSetShader(vshader, nullptr, 0);
  ctx->PSSetShader(pshader, nullptr, 0);
  if (extra)
    extra(c, ctx);
  if (instances)
    ctx->DrawInstanced(nverts, instances, 0, 0);
  else
    ctx->Draw(nverts, 0);

  if (record) {
    Com<ID3D11CommandList> cl;
    if (FAILED(((ID3D11DeviceContext *)record)->FinishCommandList(FALSE, &cl)))
      return {};
    c.ctx->ExecuteCommandList(cl, FALSE);
  }
  auto out = readback_tex2d(c, rt, 0, 4);
  c.ctx->ClearState();
  return out;
}

/* Left half of the RT covered by a rectangle (two triangles), flat color.
 * Colors chosen exactly representable in UNORM8. */
static const Vertex kQuadLeft[6] = {
    {{-1, -1}, {0, 1}, {1, 0.5f, 0.25f, 1}}, {{-1, 1}, {0, 0}, {1, 0.5f, 0.25f, 1}},
    {{0, 1}, {0.5f, 0}, {1, 0.5f, 0.25f, 1}}, {{-1, -1}, {0, 1}, {1, 0.5f, 0.25f, 1}},
    {{0, 1}, {0.5f, 0}, {1, 0.5f, 0.25f, 1}}, {{0, -1}, {0.5f, 1}, {1, 0.5f, 0.25f, 1}},
};

static const Vertex kQuadFull[6] = {
    {{-1, -1}, {0, 1}, {1, 1, 1, 1}}, {{-1, 1}, {0, 0}, {1, 1, 1, 1}}, {{1, 1}, {1, 0}, {1, 1, 1, 1}},
    {{-1, -1}, {0, 1}, {1, 1, 1, 1}}, {{1, 1}, {1, 0}, {1, 1, 1, 1}},  {{1, -1}, {1, 1}, {1, 1, 1, 1}},
};

/* UpdateSubresource into STAGING resources (legal per MSDN: only IMMUTABLE and
 * DYNAMIC destinations are excluded): full and boxed writes to a buffer, an
 * RGBA8 2D texture (padded source pitch, a mip), a BC1 texture (block box) and
 * a 3D texture, each read back with Map(READ). */
static void
test_staging_update(Ctx &c) {
  const char *T = "staging_update";
  /* buffer */
  {
    const UINT N = 4096;
    std::vector<uint8_t> zero(N, 0), pat(N), pat2(200);
    for (UINT i = 0; i < N; i++) pat[i] = (uint8_t)(i * 7 + 1);
    for (UINT i = 0; i < 200; i++) pat2[i] = (uint8_t)(0xa0 ^ i);
    D3D11_BUFFER_DESC bd = {N, D3D11_USAGE_STAGING, 0, D3D11_CPU_ACCESS_READ | D3D11_CPU_ACCESS_WRITE, 0, 0};
    D3D11_SUBRESOURCE_DATA init = {zero.data(), 0, 0};
    Com<ID3D11Buffer> sb;
    CHECK_HR(T, c.device->CreateBuffer(&bd, &init, &sb));
    c.ctx->UpdateSubresource(sb, 0, nullptr, pat.data(), 0, 0);
    D3D11_BOX box = {100, 0, 0, 300, 1, 1};
    c.ctx->UpdateSubresource(sb, 0, &box, pat2.data(), 0, 0);
    std::vector<uint8_t> want = pat;
    memcpy(want.data() + 100, pat2.data(), 200);
    D3D11_MAPPED_SUBRESOURCE m = {};
    CHECK_HR(T, c.ctx->Map(sb, 0, D3D11_MAP_READ, 0, &m));
    CHECK(T, memcmp(m.pData, want.data(), N) == 0);
    c.ctx->Unmap(sb, 0);
  }
  /* RGBA8 2D, two mips */
  {
    const UINT W = 64, H = 32, SP = W * 4 + 16;
    D3D11_TEXTURE2D_DESC td = {W, H, 2, 1, DXGI_FORMAT_R8G8B8A8_UNORM, {1, 0}, D3D11_USAGE_STAGING, 0,
                               D3D11_CPU_ACCESS_READ | D3D11_CPU_ACCESS_WRITE, 0};
    Com<ID3D11Texture2D> st;
    CHECK_HR(T, c.device->CreateTexture2D(&td, nullptr, &st));
    std::vector<uint8_t> src(SP * H, 0xee);
    for (UINT y = 0; y < H; y++)
      for (UINT x = 0; x < W * 4; x++) src[y * SP + x] = (uint8_t)(x + y * 3);
    c.ctx->UpdateSubresource(st, 0, nullptr, src.data(), SP, 0);
    /* mip 1 (32x16): zero it, then write the box (8,4)-(24,12) */
    std::vector<uint8_t> z1(32 * 16 * 4, 0), b1(16 * 8 * 4);
    for (UINT i = 0; i < b1.size(); i++) b1[i] = (uint8_t)(0x55 + i);
    c.ctx->UpdateSubresource(st, 1, nullptr, z1.data(), 32 * 4, 0);
    D3D11_BOX box = {8, 4, 0, 24, 12, 1};
    c.ctx->UpdateSubresource(st, 1, &box, b1.data(), 16 * 4, 0);
    D3D11_MAPPED_SUBRESOURCE m = {};
    CHECK_HR(T, c.ctx->Map(st, 0, D3D11_MAP_READ, 0, &m));
    bool ok = true;
    for (UINT y = 0; y < H && ok; y++)
      ok = memcmp((const uint8_t *)m.pData + y * m.RowPitch, src.data() + y * SP, W * 4) == 0;
    CHECK(T, ok);
    c.ctx->Unmap(st, 0);
    CHECK_HR(T, c.ctx->Map(st, 1, D3D11_MAP_READ, 0, &m));
    ok = true;
    for (UINT y = 0; y < 16 && ok; y++)
      for (UINT x = 0; x < 32 && ok; x++) {
        const uint8_t *p = (const uint8_t *)m.pData + y * m.RowPitch + x * 4;
        bool in = x >= 8 && x < 24 && y >= 4 && y < 12;
        const uint8_t *e = in ? &b1[((y - 4) * 16 + (x - 8)) * 4] : &z1[0];
        ok = memcmp(p, e, 4) == 0;
      }
    CHECK(T, ok);
    c.ctx->Unmap(st, 1);
  }
  /* BC1 16x16: write the 2x2-block box at (4,4)-(12,12) */
  {
    D3D11_TEXTURE2D_DESC td = {16, 16, 1, 1, DXGI_FORMAT_BC1_UNORM, {1, 0}, D3D11_USAGE_STAGING, 0,
                               D3D11_CPU_ACCESS_READ | D3D11_CPU_ACCESS_WRITE, 0};
    Com<ID3D11Texture2D> st;
    CHECK_HR(T, c.device->CreateTexture2D(&td, nullptr, &st));
    std::vector<uint8_t> z(4 * 8 * 4, 0), blk(2 * 8 * 2);
    for (UINT i = 0; i < blk.size(); i++) blk[i] = (uint8_t)(0x31 + i);
    c.ctx->UpdateSubresource(st, 0, nullptr, z.data(), 4 * 8, 0);
    D3D11_BOX box = {4, 4, 0, 12, 12, 1};
    c.ctx->UpdateSubresource(st, 0, &box, blk.data(), 2 * 8, 0);
    D3D11_MAPPED_SUBRESOURCE m = {};
    CHECK_HR(T, c.ctx->Map(st, 0, D3D11_MAP_READ, 0, &m));
    bool ok = true;
    for (UINT by = 0; by < 4 && ok; by++)
      for (UINT bx = 0; bx < 4 && ok; bx++) {
        const uint8_t *p = (const uint8_t *)m.pData + by * m.RowPitch + bx * 8;
        bool in = bx >= 1 && bx < 3 && by >= 1 && by < 3;
        ok = in ? memcmp(p, &blk[((by - 1) * 2 + (bx - 1)) * 8], 8) == 0 : memcmp(p, z.data(), 8) == 0;
      }
    CHECK(T, ok);
    c.ctx->Unmap(st, 0);
  }
  /* RGBA8 3D 4x4x3 with a depth pitch */
  {
    D3D11_TEXTURE3D_DESC td = {4, 4, 3, 1, DXGI_FORMAT_R8G8B8A8_UNORM, D3D11_USAGE_STAGING, 0,
                               D3D11_CPU_ACCESS_READ | D3D11_CPU_ACCESS_WRITE, 0};
    Com<ID3D11Texture3D> st;
    CHECK_HR(T, c.device->CreateTexture3D(&td, nullptr, &st));
    const UINT RP = 4 * 4, DP = RP * 4 + 32;
    std::vector<uint8_t> src(DP * 3, 0xcc);
    for (UINT z = 0; z < 3; z++)
      for (UINT i = 0; i < RP * 4; i++) src[z * DP + i] = (uint8_t)(z * 64 + i);
    c.ctx->UpdateSubresource(st, 0, nullptr, src.data(), RP, DP);
    D3D11_MAPPED_SUBRESOURCE m = {};
    CHECK_HR(T, c.ctx->Map(st, 0, D3D11_MAP_READ, 0, &m));
    bool ok = true;
    for (UINT z = 0; z < 3 && ok; z++)
      for (UINT y = 0; y < 4 && ok; y++)
        ok = memcmp((const uint8_t *)m.pData + z * m.DepthPitch + y * m.RowPitch, src.data() + z * DP + y * RP, RP) == 0;
    CHECK(T, ok);
    c.ctx->Unmap(st, 0);
  }
}

static void
test_draw_basic(Ctx &c) {
  const char *T = "draw_basic";
  const UINT W = 128, H = 128;
  auto img =
      draw_and_read(c, W, H, kQuadLeft, 6, dxbc_vs_pass, sizeof(dxbc_vs_pass), dxbc_ps_color, sizeof(dxbc_ps_color));
  CHECK(T, img.size() == W * H * 4, return);
  /* 0.5 -> 127.5: allow the half-ULP rounding either way; 0.25 -> 63.75 */
  CHECK(T, px_eq(img, W, 16, 64, 255, 128, 64, 255, 1), log_px(img, W, 16, 64, "left"));
  CHECK(T, px_eq(img, W, 100, 64, 0, 0, 0, 255, 0), log_px(img, W, 100, 64, "right"));
  emit("[CRC] %s.rt = 0x%08x", T, crc32_of(img.data(), img.size()));
}

/* D3D11 has 32 input slots (D3D11_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT); the
 * same quad drawn from the last one must match slot 0, and the binding must
 * read back through IAGetVertexBuffers and go away with ClearState. */
static Com<ID3D11Buffer> g_hi_vb;
static UINT g_hi_stride, g_hi_offset;

static void
grab_last_vertex_slot(Ctx &, ID3D11DeviceContext *ctx) {
  ctx->IAGetVertexBuffers(31, 1, &g_hi_vb, &g_hi_stride, &g_hi_offset);
}

static void
test_draw_last_vertex_slot(Ctx &c) {
  const char *T = "draw_last_vertex_slot";
  const UINT W = 128, H = 128;
  auto ref =
      draw_and_read(c, W, H, kQuadLeft, 6, dxbc_vs_pass, sizeof(dxbc_vs_pass), dxbc_ps_color, sizeof(dxbc_ps_color));
  auto img = draw_and_read(
      c, W, H, kQuadLeft, 6, dxbc_vs_pass, sizeof(dxbc_vs_pass), dxbc_ps_color, sizeof(dxbc_ps_color),
      DXGI_FORMAT_R8G8B8A8_UNORM, grab_last_vertex_slot, nullptr, 0, 31
  );
  CHECK(T, img.size() == W * H * 4, return);
  CHECK(T, img == ref);
  CHECK(T, g_hi_vb && g_hi_stride == sizeof(Vertex) && g_hi_offset == 0);
  if (g_hi_vb) {
    g_hi_vb->Release();
    g_hi_vb.p = nullptr;
  }
  /* draw_and_read ends with ClearState */
  ID3D11Buffer *after = nullptr;
  UINT stride = 1, offset = 1;
  c.ctx->IAGetVertexBuffers(31, 1, &after, &stride, &offset);
  CHECK(T, after == nullptr && stride == 0 && offset == 0);
  if (after)
    after->Release();
}

/* ps_compat carries the DXBC patterns whose AIR translation used to emit
 * constructs pre-LLVM-8-era bitcode readers reject (fneg/UNOP, funnel-shift
 * intrinsics): on an affected OS (e.g. iOS 16.3) the un-lowered forms fail
 * pipeline creation with AGX "Failed to materializeAll", and the lowered
 * replacements must still compute the same pixels. */
static void
test_compat_shapes(Ctx &c) {
  const char *T = "compat_shapes";
  const UINT W = 64, H = 64;
  auto img = draw_and_read(
      c, W, H, kQuadFull, 6, dxbc_vs_pass, sizeof(dxbc_vs_pass), dxbc_ps_compat, sizeof(dxbc_ps_compat));
  CHECK(T, img.size() == W * H * 4, return);
  /* color=(1,1,1,1): r = saturate(-(1*1)) + 0.5 = 0.5 (half-ULP window),
   * g = ((200<<3)|(200>>29)) & 255 = 64, b = max(100, 55) = 100 */
  CHECK(T, px_eq(img, W, 32, 32, 128, 64, 100, 255, 1), log_px(img, W, 32, 32, "center"));
  emit("[CRC] %s.rt = 0x%08x", T, crc32_of(img.data(), img.size()));
}

static void
test_draw_deferred(Ctx &c) {
  const char *T = "draw_deferred";
  const UINT W = 128, H = 128;
  auto ref =
      draw_and_read(c, W, H, kQuadLeft, 6, dxbc_vs_pass, sizeof(dxbc_vs_pass), dxbc_ps_color, sizeof(dxbc_ps_color));
  Com<ID3D11DeviceContext> def;
  CHECK_HR(T, c.device->CreateDeferredContext(0, &def));
  auto img = draw_and_read(
      c, W, H, kQuadLeft, 6, dxbc_vs_pass, sizeof(dxbc_vs_pass), dxbc_ps_color, sizeof(dxbc_ps_color),
      DXGI_FORMAT_R8G8B8A8_UNORM, nullptr, def.p
  );
  CHECK(T, !img.empty() && img == ref);
}

static Com<ID3D11Buffer> g_cbuf; /* bound by the cbuf extra */

static void
extra_bind_cbuf(Ctx &c, ID3D11DeviceContext *ctx) {
  ctx->PSSetConstantBuffers(0, 1, &g_cbuf);
}

static void
test_draw_cbuffer(Ctx &c) {
  const char *T = "draw_cbuffer";
  const UINT W = 64, H = 64;
  float color[4] = {0.25f, 0.5f, 0.75f, 1.0f};
  D3D11_BUFFER_DESC bd = {};
  bd.ByteWidth = sizeof(color);
  bd.Usage = D3D11_USAGE_DEFAULT;
  bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
  D3D11_SUBRESOURCE_DATA init = {color, 0, 0};
  CHECK_HR(T, c.device->CreateBuffer(&bd, &init, &g_cbuf));
  auto img = draw_and_read(
      c, W, H, kQuadFull, 6, dxbc_vs_pass, sizeof(dxbc_vs_pass), dxbc_ps_cbuf, sizeof(dxbc_ps_cbuf),
      DXGI_FORMAT_R8G8B8A8_UNORM, extra_bind_cbuf
  );
  CHECK(T, img.size() == W * H * 4, return);
  CHECK(T, px_eq(img, W, 32, 32, 64, 128, 191, 255, 1), log_px(img, W, 32, 32, "center"));
  emit("[CRC] %s.rt = 0x%08x", T, crc32_of(img.data(), img.size()));
  g_cbuf.p->Release();
  g_cbuf.p = nullptr;
}

static Com<ID3D11ShaderResourceView> g_srv;
static Com<ID3D11SamplerState> g_sampler;

static void
extra_bind_tex(Ctx &c, ID3D11DeviceContext *ctx) {
  ctx->PSSetShaderResources(0, 1, &g_srv);
  ctx->PSSetSamplers(0, 1, &g_sampler);
}

static void
test_draw_textured(Ctx &c) {
  const char *T = "draw_textured";
  const UINT W = 64, H = 64;
  /* 2x2 texture, one solid color per quadrant */
  const uint8_t texels[16] = {255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 0, 255};
  D3D11_TEXTURE2D_DESC td = {};
  td.Width = 2;
  td.Height = 2;
  td.MipLevels = 1;
  td.ArraySize = 1;
  td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
  td.SampleDesc = {1, 0};
  td.Usage = D3D11_USAGE_IMMUTABLE;
  td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
  D3D11_SUBRESOURCE_DATA init = {texels, 8, 0};
  Com<ID3D11Texture2D> tex;
  CHECK_HR(T, c.device->CreateTexture2D(&td, &init, &tex));
  CHECK_HR(T, c.device->CreateShaderResourceView(tex, nullptr, &g_srv));
  D3D11_SAMPLER_DESC sd = {};
  sd.Filter = D3D11_FILTER_MIN_MAG_MIP_POINT;
  sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
  CHECK_HR(T, c.device->CreateSamplerState(&sd, &g_sampler));

  auto img = draw_and_read(
      c, W, H, kQuadFull, 6, dxbc_vs_pass, sizeof(dxbc_vs_pass), dxbc_ps_tex, sizeof(dxbc_ps_tex),
      DXGI_FORMAT_R8G8B8A8_UNORM, extra_bind_tex
  );
  CHECK(T, img.size() == W * H * 4, return);
  CHECK(T, px_eq(img, W, 16, 16, 255, 0, 0, 255, 0), log_px(img, W, 16, 16, "tl"));
  CHECK(T, px_eq(img, W, 48, 16, 0, 255, 0, 255, 0), log_px(img, W, 48, 16, "tr"));
  CHECK(T, px_eq(img, W, 16, 48, 0, 0, 255, 255, 0), log_px(img, W, 16, 48, "bl"));
  CHECK(T, px_eq(img, W, 48, 48, 255, 255, 0, 255, 0), log_px(img, W, 48, 48, "br"));
  emit("[CRC] %s.rt = 0x%08x", T, crc32_of(img.data(), img.size()));
  g_srv.p->Release();
  g_srv.p = nullptr;
  g_sampler.p->Release();
  g_sampler.p = nullptr;
}

static void
test_draw_instanced(Ctx &c) {
  const char *T = "draw_instanced";
  const UINT W = 128, H = 64;
  /* A narrow quad on the left; instance 1 lands 0.5 NDC (32px) to the right
   * at half intensity (color * 1/2). */
  Vertex verts[6];
  memcpy(verts, kQuadLeft, sizeof(verts));
  for (auto &v : verts) {
    v.pos[0] = v.pos[0] < 0 ? -1.f : -0.5f;
    v.color[0] = 1;
    v.color[1] = 1;
    v.color[2] = 1;
  }
  auto img = draw_and_read(
      c, W, H, verts, 6, dxbc_vs_inst, sizeof(dxbc_vs_inst), dxbc_ps_color, sizeof(dxbc_ps_color),
      DXGI_FORMAT_R8G8B8A8_UNORM, nullptr, nullptr, 2
  );
  CHECK(T, img.size() == W * H * 4, return);
  CHECK(T, px_eq(img, W, 8, 32, 255, 255, 255, 255, 0), log_px(img, W, 8, 32, "inst0"));
  CHECK(T, px_eq(img, W, 40, 32, 128, 128, 128, 128, 1), log_px(img, W, 40, 32, "inst1"));
  CHECK(T, px_eq(img, W, 80, 32, 0, 0, 0, 255, 0), log_px(img, W, 80, 32, "bg"));
  emit("[CRC] %s.rt = 0x%08x", T, crc32_of(img.data(), img.size()));
}

static void
test_depth(Ctx &c) {
  const char *T = "depth";
  const UINT W = 64, H = 64;

  D3D11_TEXTURE2D_DESC td = {};
  td.Width = W;
  td.Height = H;
  td.MipLevels = 1;
  td.ArraySize = 1;
  td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
  td.SampleDesc = {1, 0};
  td.Usage = D3D11_USAGE_DEFAULT;
  td.BindFlags = D3D11_BIND_RENDER_TARGET;
  Com<ID3D11Texture2D> rt;
  CHECK_HR(T, c.device->CreateTexture2D(&td, nullptr, &rt));
  Com<ID3D11RenderTargetView> rtv;
  CHECK_HR(T, c.device->CreateRenderTargetView(rt, nullptr, &rtv));

  td.Format = DXGI_FORMAT_D32_FLOAT;
  td.BindFlags = D3D11_BIND_DEPTH_STENCIL;
  Com<ID3D11Texture2D> ds;
  CHECK_HR(T, c.device->CreateTexture2D(&td, nullptr, &ds));
  Com<ID3D11DepthStencilView> dsv;
  CHECK_HR(T, c.device->CreateDepthStencilView(ds, nullptr, &dsv));

  /* Full-screen green at z=0.25 (uv.x carries z for vs_depth), then
   * full-screen red at z=0.75: depth LESS keeps green. */
  Vertex green[6], red[6];
  memcpy(green, kQuadFull, sizeof(green));
  memcpy(red, kQuadFull, sizeof(red));
  for (auto &v : green) {
    v.uv[0] = 0.25f;
    v.color[0] = 0;
    v.color[1] = 1;
    v.color[2] = 0;
  }
  for (auto &v : red) {
    v.uv[0] = 0.75f;
    v.color[0] = 1;
    v.color[1] = 0;
    v.color[2] = 0;
  }
  Vertex all[12];
  memcpy(all, green, sizeof(green));
  memcpy(all + 6, red, sizeof(red));

  D3D11_BUFFER_DESC bd = {};
  bd.ByteWidth = sizeof(all);
  bd.Usage = D3D11_USAGE_IMMUTABLE;
  bd.BindFlags = D3D11_BIND_VERTEX_BUFFER;
  D3D11_SUBRESOURCE_DATA init = {all, 0, 0};
  Com<ID3D11Buffer> vb;
  CHECK_HR(T, c.device->CreateBuffer(&bd, &init, &vb));

  Com<ID3D11VertexShader> vshader;
  Com<ID3D11PixelShader> pshader;
  Com<ID3D11InputLayout> layout;
  CHECK_HR(T, c.device->CreateVertexShader(dxbc_vs_depth, sizeof(dxbc_vs_depth), nullptr, &vshader));
  CHECK_HR(T, c.device->CreatePixelShader(dxbc_ps_color, sizeof(dxbc_ps_color), nullptr, &pshader));
  CHECK_HR(T, c.device->CreateInputLayout(kLayout, 3, dxbc_vs_depth, sizeof(dxbc_vs_depth), &layout));

  D3D11_DEPTH_STENCIL_DESC dsd = {};
  dsd.DepthEnable = TRUE;
  dsd.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ALL;
  dsd.DepthFunc = D3D11_COMPARISON_LESS;
  Com<ID3D11DepthStencilState> dss;
  CHECK_HR(T, c.device->CreateDepthStencilState(&dsd, &dss));

  float clear[4] = {0, 0, 0, 1};
  c.ctx->ClearRenderTargetView(rtv, clear);
  c.ctx->ClearDepthStencilView(dsv, D3D11_CLEAR_DEPTH, 1.0f, 0);
  c.ctx->OMSetRenderTargets(1, &rtv, dsv);
  c.ctx->OMSetDepthStencilState(dss, 0);
  D3D11_VIEWPORT vp = {0, 0, (float)W, (float)H, 0, 1};
  c.ctx->RSSetViewports(1, &vp);
  UINT stride = sizeof(Vertex), offset = 0;
  c.ctx->IASetVertexBuffers(0, 1, &vb, &stride, &offset);
  c.ctx->IASetInputLayout(layout);
  c.ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
  c.ctx->VSSetShader(vshader, nullptr, 0);
  c.ctx->PSSetShader(pshader, nullptr, 0);
  c.ctx->Draw(12, 0);
  auto img = readback_tex2d(c, rt, 0, 4);
  c.ctx->ClearState();
  CHECK(T, img.size() == W * H * 4, return);
  CHECK(T, px_eq(img, W, 32, 32, 0, 255, 0, 255, 0), log_px(img, W, 32, 32, "center"));
  emit("[CRC] %s.rt = 0x%08x", T, crc32_of(img.data(), img.size()));
}

static Com<ID3D11BlendState> g_blend;

static void
extra_bind_blend(Ctx &c, ID3D11DeviceContext *ctx) {
  float bf[4] = {0, 0, 0, 0};
  ctx->OMSetBlendState(g_blend, bf, 0xFFFFFFFF);
}

static void
test_blend_additive(Ctx &c) {
  const char *T = "blend_additive";
  const UINT W = 64, H = 64;
  D3D11_BLEND_DESC bd = {};
  bd.RenderTarget[0].BlendEnable = TRUE;
  bd.RenderTarget[0].SrcBlend = D3D11_BLEND_ONE;
  bd.RenderTarget[0].DestBlend = D3D11_BLEND_ONE;
  bd.RenderTarget[0].BlendOp = D3D11_BLEND_OP_ADD;
  bd.RenderTarget[0].SrcBlendAlpha = D3D11_BLEND_ONE;
  bd.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_ONE;
  bd.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_ADD;
  bd.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
  CHECK_HR(T, c.device->CreateBlendState(&bd, &g_blend));

  /* Draw the quarter-intensity full quad twice in one Draw call (12 verts):
   * 0.25 + 0.25 = 0.5 over black clear + 1 alpha saturates alpha. */
  Vertex quad[12];
  memcpy(quad, kQuadFull, sizeof(kQuadFull));
  memcpy(quad + 6, kQuadFull, sizeof(kQuadFull));
  for (auto &v : quad) {
    v.color[0] = 0.25f;
    v.color[1] = 0.25f;
    v.color[2] = 0.25f;
    v.color[3] = 0.25f;
  }
  auto img = draw_and_read(
      c, W, H, quad, 12, dxbc_vs_pass, sizeof(dxbc_vs_pass), dxbc_ps_color, sizeof(dxbc_ps_color),
      DXGI_FORMAT_R8G8B8A8_UNORM, extra_bind_blend
  );
  CHECK(T, img.size() == W * H * 4, return);
  CHECK(T, px_eq(img, W, 32, 32, 128, 128, 128, 255, 1), log_px(img, W, 32, 32, "center"));
  emit("[CRC] %s.rt = 0x%08x", T, crc32_of(img.data(), img.size()));
  g_blend.p->Release();
  g_blend.p = nullptr;
}

static void
test_msaa_resolve(Ctx &c) {
  const char *T = "msaa_resolve";
  const UINT W = 64, H = 64;
  UINT quality = 0;
  HRESULT hr = c.device->CheckMultisampleQualityLevels(DXGI_FORMAT_R8G8B8A8_UNORM, 4, &quality);
  emit("[INFO] msaa4 quality levels = %u (hr=0x%08x)", quality, (unsigned)hr);
  if (FAILED(hr) || quality == 0) {
    emit("[INFO] %s: 4x MSAA unsupported, skipping", T);
    return;
  }
  D3D11_TEXTURE2D_DESC td = {};
  td.Width = W;
  td.Height = H;
  td.MipLevels = 1;
  td.ArraySize = 1;
  td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
  td.SampleDesc = {4, 0};
  td.Usage = D3D11_USAGE_DEFAULT;
  td.BindFlags = D3D11_BIND_RENDER_TARGET;
  Com<ID3D11Texture2D> ms;
  CHECK_HR(T, c.device->CreateTexture2D(&td, nullptr, &ms));
  Com<ID3D11RenderTargetView> rtv;
  CHECK_HR(T, c.device->CreateRenderTargetView(ms, nullptr, &rtv));
  td.SampleDesc = {1, 0};
  td.BindFlags = 0;
  Com<ID3D11Texture2D> resolved;
  CHECK_HR(T, c.device->CreateTexture2D(&td, nullptr, &resolved));

  D3D11_BUFFER_DESC bdv = {};
  bdv.ByteWidth = sizeof(kQuadLeft);
  bdv.Usage = D3D11_USAGE_IMMUTABLE;
  bdv.BindFlags = D3D11_BIND_VERTEX_BUFFER;
  D3D11_SUBRESOURCE_DATA init = {kQuadLeft, 0, 0};
  Com<ID3D11Buffer> vb;
  CHECK_HR(T, c.device->CreateBuffer(&bdv, &init, &vb));
  Com<ID3D11VertexShader> vshader;
  Com<ID3D11PixelShader> pshader;
  Com<ID3D11InputLayout> layout;
  CHECK_HR(T, c.device->CreateVertexShader(dxbc_vs_pass, sizeof(dxbc_vs_pass), nullptr, &vshader));
  CHECK_HR(T, c.device->CreatePixelShader(dxbc_ps_color, sizeof(dxbc_ps_color), nullptr, &pshader));
  CHECK_HR(T, c.device->CreateInputLayout(kLayout, 3, dxbc_vs_pass, sizeof(dxbc_vs_pass), &layout));

  float clear[4] = {0, 0, 0, 1};
  c.ctx->ClearRenderTargetView(rtv, clear);
  c.ctx->OMSetRenderTargets(1, &rtv, nullptr);
  D3D11_VIEWPORT vp = {0, 0, (float)W, (float)H, 0, 1};
  c.ctx->RSSetViewports(1, &vp);
  UINT stride = sizeof(Vertex), offset = 0;
  c.ctx->IASetVertexBuffers(0, 1, &vb, &stride, &offset);
  c.ctx->IASetInputLayout(layout);
  c.ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
  c.ctx->VSSetShader(vshader, nullptr, 0);
  c.ctx->PSSetShader(pshader, nullptr, 0);
  c.ctx->Draw(6, 0);
  c.ctx->ResolveSubresource(resolved, 0, ms, 0, DXGI_FORMAT_R8G8B8A8_UNORM);
  auto img = readback_tex2d(c, resolved, 0, 4);
  c.ctx->ClearState();
  CHECK(T, img.size() == W * H * 4, return);
  /* interior pixels are fully covered -> exact */
  CHECK(T, px_eq(img, W, 8, 32, 255, 128, 64, 255, 1), log_px(img, W, 8, 32, "interior"));
  CHECK(T, px_eq(img, W, 56, 32, 0, 0, 0, 255, 0), log_px(img, W, 56, 32, "outside"));
  emit("[CRC] %s.rt = 0x%08x", T, crc32_of(img.data(), img.size()));
}

static void
test_compute(Ctx &c) {
  const char *T = "compute";
  const UINT N = 256;
  std::vector<uint32_t> input(N);
  for (UINT i = 0; i < N; i++)
    input[i] = i * 7 + 3;

  D3D11_BUFFER_DESC bd = {};
  bd.ByteWidth = N * 4;
  bd.Usage = D3D11_USAGE_IMMUTABLE;
  bd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
  bd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
  bd.StructureByteStride = 4;
  D3D11_SUBRESOURCE_DATA init = {input.data(), 0, 0};
  Com<ID3D11Buffer> inbuf;
  CHECK_HR(T, c.device->CreateBuffer(&bd, &init, &inbuf));
  Com<ID3D11ShaderResourceView> srv;
  CHECK_HR(T, c.device->CreateShaderResourceView(inbuf, nullptr, &srv));

  bd.Usage = D3D11_USAGE_DEFAULT;
  bd.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
  Com<ID3D11Buffer> outbuf;
  CHECK_HR(T, c.device->CreateBuffer(&bd, nullptr, &outbuf));
  Com<ID3D11UnorderedAccessView> uav;
  CHECK_HR(T, c.device->CreateUnorderedAccessView(outbuf, nullptr, &uav));

  bd.ByteWidth = 4;
  bd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS;
  bd.StructureByteStride = 0;
  uint32_t zero = 0;
  D3D11_SUBRESOURCE_DATA zinit = {&zero, 0, 0};
  Com<ID3D11Buffer> counter;
  CHECK_HR(T, c.device->CreateBuffer(&bd, &zinit, &counter));
  D3D11_UNORDERED_ACCESS_VIEW_DESC ud = {};
  ud.Format = DXGI_FORMAT_R32_TYPELESS;
  ud.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
  ud.Buffer.NumElements = 1;
  ud.Buffer.Flags = D3D11_BUFFER_UAV_FLAG_RAW;
  Com<ID3D11UnorderedAccessView> counter_uav;
  CHECK_HR(T, c.device->CreateUnorderedAccessView(counter, &ud, &counter_uav));

  Com<ID3D11ComputeShader> cs;
  CHECK_HR(T, c.device->CreateComputeShader(dxbc_cs_main, sizeof(dxbc_cs_main), nullptr, &cs));

  c.ctx->CSSetShader(cs, nullptr, 0);
  c.ctx->CSSetShaderResources(0, 1, &srv);
  ID3D11UnorderedAccessView *uavs[2] = {uav, counter_uav};
  c.ctx->CSSetUnorderedAccessViews(0, 2, uavs, nullptr);
  // Zero-dimension Dispatch is a valid D3D11 no-op and must not reach Metal
  // dispatchThreadgroups: (which asserts non-zero grid under MTL_DEBUG_LAYER=1).
  c.ctx->Dispatch(0, 1, 1);
  c.ctx->Dispatch(1, 0, 1);
  c.ctx->Dispatch(1, 1, 0);
  c.ctx->Dispatch(0, 0, 0);
  c.ctx->Dispatch(N / 64, 1, 1);
  c.ctx->Dispatch(0, 1, 1);
  c.ctx->ClearState();

  auto rb = readback_buffer(c, outbuf);
  CHECK(T, rb.size() == N * 4, return);
  bool values_ok = true;
  const uint32_t *words = (const uint32_t *)rb.data();
  for (UINT i = 0; i < N && values_ok; i++)
    values_ok = words[i] == input[i] * 3 + i;
  CHECK(T, values_ok);

  auto rc = readback_buffer(c, counter);
  CHECK(T, rc.size() == 4, return);
  uint32_t sum = *(const uint32_t *)rc.data();
  CHECK(T, sum == N * (N - 1) / 2, emit("[INFO]   counter = %u expected %u", sum, N * (N - 1) / 2));
}

/* A typed buffer SRV of B8G8R8A8_UNORM on a DEFAULT buffer the GPU may
 * write, read by a compute shader.  Metal reads BGRA8Unorm as a texture
 * buffer but cannot write it as one, and refuses a texture buffer of it
 * made with shader-write usage; the view is made read-only.  The shader
 * reads each texel's channels in RGBA order. */
static void
test_typed_buffer_srv_bgra8(Ctx &c) {
  const char *T = "typed_buffer_srv_bgra8";
  const UINT N = 64;
  std::vector<uint32_t> texels(N);
  for (UINT i = 0; i < N; i++) /* bytes B, G, R, A */
    texels[i] = i | ((255u - i) << 8) | (0x80u << 16) | (0xffu << 24);

  D3D11_BUFFER_DESC bd = {};
  bd.ByteWidth = N * 4;
  bd.Usage = D3D11_USAGE_DEFAULT;
  bd.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
  D3D11_SUBRESOURCE_DATA init = {texels.data(), 0, 0};
  Com<ID3D11Buffer> inbuf;
  CHECK_HR(T, c.device->CreateBuffer(&bd, &init, &inbuf));
  D3D11_SHADER_RESOURCE_VIEW_DESC sd = {};
  sd.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
  sd.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
  sd.Buffer.NumElements = N;
  Com<ID3D11ShaderResourceView> srv;
  CHECK_HR(T, c.device->CreateShaderResourceView(inbuf, &sd, &srv));

  bd.ByteWidth = N * 16;
  bd.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
  bd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
  bd.StructureByteStride = 16;
  Com<ID3D11Buffer> outbuf;
  CHECK_HR(T, c.device->CreateBuffer(&bd, nullptr, &outbuf));
  Com<ID3D11UnorderedAccessView> uav;
  CHECK_HR(T, c.device->CreateUnorderedAccessView(outbuf, nullptr, &uav));

  Com<ID3D11ComputeShader> cs;
  CHECK_HR(T, c.device->CreateComputeShader(dxbc_cs_typed, sizeof(dxbc_cs_typed), nullptr, &cs));
  c.ctx->CSSetShader(cs, nullptr, 0);
  c.ctx->CSSetShaderResources(0, 1, &srv);
  c.ctx->CSSetUnorderedAccessViews(0, 1, &uav, nullptr);
  c.ctx->Dispatch(N / 64, 1, 1);
  c.ctx->ClearState();

  auto rb = readback_buffer(c, outbuf);
  CHECK(T, rb.size() == N * 16, return);
  const float *out = (const float *)rb.data();
  bool ok = true;
  for (UINT i = 0; i < N && ok; i++) {
    const float want[4] = {0x80 / 255.0f, (255u - i) / 255.0f, i / 255.0f, 1.0f};
    for (unsigned k = 0; k < 4; k++)
      ok = ok && std::fabs(out[i * 4 + k] - want[k]) < 1e-6f;
    if (!ok)
      emit("[INFO]   texel %u = (%f, %f, %f, %f)", i, out[i * 4], out[i * 4 + 1], out[i * 4 + 2],
           out[i * 4 + 3]);
  }
  CHECK(T, ok);
}

static void
test_query_event(Ctx &c) {
  const char *T = "query_event";
  D3D11_QUERY_DESC qd = {D3D11_QUERY_EVENT, 0};
  Com<ID3D11Query> q;
  CHECK_HR(T, c.device->CreateQuery(&qd, &q));
  c.ctx->End(q);
  c.ctx->Flush();
  BOOL done = FALSE;
  HRESULT hr = S_FALSE;
  for (int i = 0; i < 10000 && hr == S_FALSE; i++)
    hr = c.ctx->GetData(q, &done, sizeof(done), 0);
  CHECK(T, hr == S_OK && done == TRUE);

  /* Occlusion query around a covered draw.  The draw is inlined: a
   * synchronizing Map between Begin and End would split the command buffer
   * while the visibility counter is live. */
  qd.Query = D3D11_QUERY_OCCLUSION;
  Com<ID3D11Query> oq;
  CHECK_HR(T, c.device->CreateQuery(&qd, &oq));

  const UINT W = 32, H = 32;
  D3D11_TEXTURE2D_DESC td = {};
  td.Width = W;
  td.Height = H;
  td.MipLevels = 1;
  td.ArraySize = 1;
  td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
  td.SampleDesc = {1, 0};
  td.Usage = D3D11_USAGE_DEFAULT;
  td.BindFlags = D3D11_BIND_RENDER_TARGET;
  Com<ID3D11Texture2D> rt;
  CHECK_HR(T, c.device->CreateTexture2D(&td, nullptr, &rt));
  Com<ID3D11RenderTargetView> rtv;
  CHECK_HR(T, c.device->CreateRenderTargetView(rt, nullptr, &rtv));
  D3D11_BUFFER_DESC bd = {};
  bd.ByteWidth = sizeof(kQuadLeft);
  bd.Usage = D3D11_USAGE_IMMUTABLE;
  bd.BindFlags = D3D11_BIND_VERTEX_BUFFER;
  D3D11_SUBRESOURCE_DATA init = {kQuadLeft, 0, 0};
  Com<ID3D11Buffer> vb;
  CHECK_HR(T, c.device->CreateBuffer(&bd, &init, &vb));
  Com<ID3D11VertexShader> vshader;
  Com<ID3D11PixelShader> pshader;
  Com<ID3D11InputLayout> layout;
  CHECK_HR(T, c.device->CreateVertexShader(dxbc_vs_pass, sizeof(dxbc_vs_pass), nullptr, &vshader));
  CHECK_HR(T, c.device->CreatePixelShader(dxbc_ps_color, sizeof(dxbc_ps_color), nullptr, &pshader));
  CHECK_HR(T, c.device->CreateInputLayout(kLayout, 3, dxbc_vs_pass, sizeof(dxbc_vs_pass), &layout));

  float clear[4] = {0, 0, 0, 1};
  c.ctx->ClearRenderTargetView(rtv, clear);
  c.ctx->OMSetRenderTargets(1, &rtv, nullptr);
  D3D11_VIEWPORT vp = {0, 0, (float)W, (float)H, 0, 1};
  c.ctx->RSSetViewports(1, &vp);
  UINT stride = sizeof(Vertex), offset = 0;
  c.ctx->IASetVertexBuffers(0, 1, &vb, &stride, &offset);
  c.ctx->IASetInputLayout(layout);
  c.ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
  c.ctx->VSSetShader(vshader, nullptr, 0);
  c.ctx->PSSetShader(pshader, nullptr, 0);
  c.ctx->Begin(oq);
  c.ctx->Draw(6, 0);
  c.ctx->End(oq);
  c.ctx->Flush();
  UINT64 samples = 0;
  hr = S_FALSE;
  for (int i = 0; i < 5000 && hr == S_FALSE; i++) {
    hr = c.ctx->GetData(oq, &samples, sizeof(samples), 0);
    if (hr == S_FALSE)
      usleep(1000);
  }
  c.ctx->ClearState();
  emit("[INFO] occlusion samples = %llu (hr=0x%08x)", (unsigned long long)samples, (unsigned)hr);
  CHECK(T, hr == S_OK && samples == (W / 2) * H); /* left half covered */
}

static void
test_fence_event(Ctx &c) {
  const char *T = "fence_event";
  Com<ID3D11Device5> dev5;
  if (FAILED(c.device->QueryInterface(__uuidof(ID3D11Device5), (void **)&dev5))) {
    emit("[INFO] %s: ID3D11Device5 unsupported, skipping", T);
    return;
  }
  Com<ID3D11DeviceContext4> ctx4;
  CHECK_HR(T, c.ctx->QueryInterface(__uuidof(ID3D11DeviceContext4), (void **)&ctx4));
  Com<ID3D11Fence> fence;
  CHECK_HR(T, dev5->CreateFence(0, D3D11_FENCE_FLAG_NONE, __uuidof(ID3D11Fence), (void **)&fence));

  void *event = dxmt_event_create(0, 0);
  CHECK(T, event != nullptr, return);
  CHECK_HR(T, fence->SetEventOnCompletion(1, (HANDLE)event));
  CHECK_HR(T, ctx4->Signal(fence, 1));
  c.ctx->Flush();
  int wait = dxmt_event_wait(event, 5ull * 1000 * 1000 * 1000);
  CHECK(T, wait == 0 /* DXMT_WAIT_SIGNALED */, emit("[INFO]   wait = %d", wait));
  CHECK(T, fence->GetCompletedValue() >= 1);
  dxmt_event_close(event);
}

static void
test_srgb(Ctx &c) {
  const char *T = "srgb_write";
  const UINT W = 32, H = 32;
  Vertex quad[6];
  memcpy(quad, kQuadFull, sizeof(quad));
  for (auto &v : quad) {
    v.color[0] = 0.5f;
    v.color[1] = 0.5f;
    v.color[2] = 0.5f;
  }
  auto img = draw_and_read(
      c, W, H, quad, 6, dxbc_vs_pass, sizeof(dxbc_vs_pass), dxbc_ps_color, sizeof(dxbc_ps_color),
      DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
  );
  CHECK(T, img.size() == W * H * 4, return);
  /* sRGB(0.5) = 0.73536 -> 187.5, so 187 or 188 */
  CHECK(T, px_eq(img, W, 16, 16, 188, 188, 188, 255, 1), log_px(img, W, 16, 16, "center"));
  emit("[CRC] %s.rt = 0x%08x", T, crc32_of(img.data(), img.size()));
}

/* BC1 sampling.  8x8 IMMUTABLE BC1 texture = 2x2 blocks, each a solid color;
 * point-sample it over a fullscreen quad and expect one color per quadrant.
 *
 * On devices where Metal has no BC support (iOS < 16.4, A-series GPUs) the
 * formats must not reach Metal at all: CheckFormatSupport reports 0 and
 * creation fails cleanly.  Handing MTLPixelFormatBC1_RGBA (130) to such a
 * device is the `pixelFormat (130) is not a valid MTLPixelFormat' validation
 * abort seen in the field. */
static void
test_bc1_texture(Ctx &c) {
  const char *T = "bc1_texture";
  UINT support = 0;
  HRESULT hr = c.device->CheckFormatSupport(DXGI_FORMAT_BC1_UNORM, &support);
  bool supported = SUCCEEDED(hr) && (support & D3D11_FORMAT_SUPPORT_TEXTURE2D);
  emit("[INFO] bc1: support=0x%08x -> %s", support, supported ? "supported" : "unsupported");

  /* A solid BC1 block: color0 == color1 (RGB565), all indices 0. */
  auto solid_block = [](uint8_t *out, uint16_t c565) {
    out[0] = (uint8_t)(c565 & 0xff);
    out[1] = (uint8_t)(c565 >> 8);
    out[2] = out[0];
    out[3] = out[1];
    out[4] = out[5] = out[6] = out[7] = 0;
  };
  /* Block row 0: red, green; block row 1: blue, yellow. */
  uint8_t blocks[4][8];
  solid_block(blocks[0], 0xF800);
  solid_block(blocks[1], 0x07E0);
  solid_block(blocks[2], 0x001F);
  solid_block(blocks[3], 0xFFE0);

  D3D11_TEXTURE2D_DESC td = {};
  td.Width = 8;
  td.Height = 8;
  td.MipLevels = 1;
  td.ArraySize = 1;
  td.Format = DXGI_FORMAT_BC1_UNORM;
  td.SampleDesc = {1, 0};
  td.Usage = D3D11_USAGE_IMMUTABLE;
  td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
  D3D11_SUBRESOURCE_DATA init = {blocks, 16 /* 2 blocks per row * 8 bytes */, 0};
  Com<ID3D11Texture2D> tex;
  hr = c.device->CreateTexture2D(&td, &init, &tex);
  if (!supported) {
    /* Must fail cleanly -- reaching Metal with a BC pixel format aborts. */
    CHECK(T, FAILED(hr) && !tex);
    return;
  }
  CHECK(T, SUCCEEDED(hr), return);
  CHECK_HR(T, c.device->CreateShaderResourceView(tex, nullptr, &g_srv));
  D3D11_SAMPLER_DESC sd = {};
  sd.Filter = D3D11_FILTER_MIN_MAG_MIP_POINT;
  sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
  CHECK_HR(T, c.device->CreateSamplerState(&sd, &g_sampler));

  const UINT W = 64, H = 64;
  auto img = draw_and_read(
      c, W, H, kQuadFull, 6, dxbc_vs_pass, sizeof(dxbc_vs_pass), dxbc_ps_tex, sizeof(dxbc_ps_tex),
      DXGI_FORMAT_R8G8B8A8_UNORM, extra_bind_tex
  );
  CHECK(T, img.size() == W * H * 4, return);
  CHECK(T, px_eq(img, W, 16, 16, 255, 0, 0, 255, 1), log_px(img, W, 16, 16, "tl"));
  CHECK(T, px_eq(img, W, 48, 16, 0, 255, 0, 255, 1), log_px(img, W, 48, 16, "tr"));
  CHECK(T, px_eq(img, W, 16, 48, 0, 0, 255, 255, 1), log_px(img, W, 16, 48, "bl"));
  CHECK(T, px_eq(img, W, 48, 48, 255, 255, 0, 255, 1), log_px(img, W, 48, 48, "br"));
  emit("[CRC] %s.rt = 0x%08x", T, crc32_of(img.data(), img.size()));

  /* Same content through the other upload paths; each draw must match the
   * IMMUTABLE image bit-for-bit. */
  auto ref = img;

  /* UpdateSubresource on a DEFAULT texture */
  {
    const char *T2 = "bc1_update";
    td.Usage = D3D11_USAGE_DEFAULT;
    Com<ID3D11Texture2D> tex2;
    CHECK_HR(T2, c.device->CreateTexture2D(&td, nullptr, &tex2));
    c.ctx->UpdateSubresource(tex2, 0, nullptr, blocks, 16, 0);
    g_srv.p->Release();
    g_srv.p = nullptr;
    CHECK_HR(T2, c.device->CreateShaderResourceView(tex2, nullptr, &g_srv));
    auto img2 = draw_and_read(
        c, W, H, kQuadFull, 6, dxbc_vs_pass, sizeof(dxbc_vs_pass), dxbc_ps_tex, sizeof(dxbc_ps_tex),
        DXGI_FORMAT_R8G8B8A8_UNORM, extra_bind_tex
    );
    CHECK(T2, img2 == ref);
  }

  /* Rebind a texture as PS resource 0 and draw the reference quad. */
  auto draw_tex = [&](ID3D11Texture2D *t) -> std::vector<uint8_t> {
    if (g_srv.p) {
      g_srv.p->Release();
      g_srv.p = nullptr;
    }
    if (FAILED(c.device->CreateShaderResourceView(t, nullptr, &g_srv)))
      return {};
    return draw_and_read(
        c, W, H, kQuadFull, 6, dxbc_vs_pass, sizeof(dxbc_vs_pass), dxbc_ps_tex, sizeof(dxbc_ps_tex),
        DXGI_FORMAT_R8G8B8A8_UNORM, extra_bind_tex
    );
  };

  /* STAGING texture written through Map, copied into a DEFAULT texture */
  {
    const char *T2 = "bc1_staging_copy";
    D3D11_TEXTURE2D_DESC sd2 = td;
    sd2.Usage = D3D11_USAGE_STAGING;
    sd2.BindFlags = 0;
    sd2.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    Com<ID3D11Texture2D> stage;
    CHECK_HR(T2, c.device->CreateTexture2D(&sd2, nullptr, &stage));
    D3D11_MAPPED_SUBRESOURCE map = {};
    CHECK_HR(T2, c.ctx->Map(stage, 0, D3D11_MAP_WRITE, 0, &map));
    /* two block rows of 2 blocks (8 bytes each) */
    for (unsigned row = 0; row < 2; row++)
      memcpy((char *)map.pData + row * map.RowPitch, blocks[row * 2], 16);
    c.ctx->Unmap(stage, 0);
    td.Usage = D3D11_USAGE_DEFAULT;
    Com<ID3D11Texture2D> tex3;
    CHECK_HR(T2, c.device->CreateTexture2D(&td, nullptr, &tex3));
    c.ctx->CopyResource(tex3, stage);
    CHECK(T2, draw_tex(tex3) == ref);
  }

  /* DYNAMIC texture created with initial data: the creation path uploads
   * through replaceRegion, which must decompress under BC emulation. */
  {
    const char *T2 = "bc1_dynamic_init";
    D3D11_TEXTURE2D_DESC dd = td;
    dd.Usage = D3D11_USAGE_DYNAMIC;
    dd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    dd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    Com<ID3D11Texture2D> dtex;
    CHECK_HR(T2, c.device->CreateTexture2D(&dd, &init, &dtex));
    CHECK(T2, draw_tex(dtex) == ref);
  }

  /* DYNAMIC texture filled through Map(WRITE_DISCARD)/Unmap. */
  {
    const char *T2 = "bc1_dynamic_map";
    D3D11_TEXTURE2D_DESC dd = td;
    dd.Usage = D3D11_USAGE_DYNAMIC;
    dd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    dd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    Com<ID3D11Texture2D> dtex;
    CHECK_HR(T2, c.device->CreateTexture2D(&dd, nullptr, &dtex));
    D3D11_MAPPED_SUBRESOURCE map = {};
    CHECK_HR(T2, c.ctx->Map(dtex, 0, D3D11_MAP_WRITE_DISCARD, 0, &map));
    for (unsigned row = 0; row < 2; row++)
      memcpy((char *)map.pData + row * map.RowPitch, blocks[row * 2], 16);
    c.ctx->Unmap(dtex, 0);
    CHECK(T2, draw_tex(dtex) == ref);
  }

  /* DYNAMIC texture written on a DEFERRED context: the Unmap must read the
   * allocation the deferred Map handed out, not the immediate name. */
  {
    const char *T2 = "bc1_dynamic_deferred";
    D3D11_TEXTURE2D_DESC dd = td;
    dd.Usage = D3D11_USAGE_DYNAMIC;
    dd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    dd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    Com<ID3D11Texture2D> dtex;
    CHECK_HR(T2, c.device->CreateTexture2D(&dd, nullptr, &dtex));
    Com<ID3D11DeviceContext> def;
    CHECK_HR(T2, c.device->CreateDeferredContext(0, &def));
    D3D11_MAPPED_SUBRESOURCE map = {};
    CHECK_HR(T2, def->Map(dtex, 0, D3D11_MAP_WRITE_DISCARD, 0, &map));
    for (unsigned row = 0; row < 2; row++)
      memcpy((char *)map.pData + row * map.RowPitch, blocks[row * 2], 16);
    def->Unmap(dtex, 0);
    Com<ID3D11CommandList> cl;
    CHECK_HR(T2, def->FinishCommandList(FALSE, &cl));
    c.ctx->ExecuteCommandList(cl, FALSE);
    CHECK(T2, draw_tex(dtex) == ref);
  }

  /* A staging->default copy recorded on a DEFERRED context samples the
   * staging contents at ExecuteCommandList time, not at record time. */
  {
    const char *T2 = "bc1_staging_late_write";
    D3D11_TEXTURE2D_DESC sd2 = td;
    sd2.Usage = D3D11_USAGE_STAGING;
    sd2.BindFlags = 0;
    sd2.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    Com<ID3D11Texture2D> stage;
    CHECK_HR(T2, c.device->CreateTexture2D(&sd2, nullptr, &stage));
    td.Usage = D3D11_USAGE_DEFAULT;
    Com<ID3D11Texture2D> dst;
    CHECK_HR(T2, c.device->CreateTexture2D(&td, nullptr, &dst));
    Com<ID3D11DeviceContext> def;
    CHECK_HR(T2, c.device->CreateDeferredContext(0, &def));
    def->CopyResource(dst, stage); /* recorded while `stage` is still empty */
    D3D11_MAPPED_SUBRESOURCE map = {};
    CHECK_HR(T2, c.ctx->Map(stage, 0, D3D11_MAP_WRITE, 0, &map));
    for (unsigned row = 0; row < 2; row++)
      memcpy((char *)map.pData + row * map.RowPitch, blocks[row * 2], 16);
    c.ctx->Unmap(stage, 0);
    Com<ID3D11CommandList> cl;
    CHECK_HR(T2, def->FinishCommandList(FALSE, &cl));
    c.ctx->ExecuteCommandList(cl, FALSE);
    CHECK(T2, draw_tex(dst) == ref);
  }

  /* Reinterpreting upload: BC1 blocks staged as R32G32_UINT texels (one
   * texel per block) copied into a BC1 texture -- the texture-streaming
   * alias trick MSDN permits for CopySubresourceRegion. */
  {
    const char *T2 = "bc1_uint_alias_upload";
    D3D11_TEXTURE2D_DESC ud = {};
    ud.Width = 2;
    ud.Height = 2;
    ud.MipLevels = 1;
    ud.ArraySize = 1;
    ud.Format = DXGI_FORMAT_R32G32_UINT;
    ud.SampleDesc = {1, 0};
    ud.Usage = D3D11_USAGE_STAGING;
    ud.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    Com<ID3D11Texture2D> alias;
    CHECK_HR(T2, c.device->CreateTexture2D(&ud, nullptr, &alias));
    D3D11_MAPPED_SUBRESOURCE map = {};
    CHECK_HR(T2, c.ctx->Map(alias, 0, D3D11_MAP_WRITE, 0, &map));
    for (unsigned row = 0; row < 2; row++)
      memcpy((char *)map.pData + row * map.RowPitch, blocks[row * 2], 16);
    c.ctx->Unmap(alias, 0);
    td.Usage = D3D11_USAGE_DEFAULT;
    Com<ID3D11Texture2D> dst;
    CHECK_HR(T2, c.device->CreateTexture2D(&td, nullptr, &dst));
    c.ctx->CopySubresourceRegion(dst, 0, 0, 0, 0, alias, 0, nullptr);
    CHECK(T2, draw_tex(dst) == ref);
  }

  /* STAGING -> STAGING copy keeps the block layout on both sides. */
  {
    const char *T2 = "bc1_staging_to_staging";
    D3D11_TEXTURE2D_DESC sd2 = td;
    sd2.Usage = D3D11_USAGE_STAGING;
    sd2.BindFlags = 0;
    sd2.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    Com<ID3D11Texture2D> src;
    CHECK_HR(T2, c.device->CreateTexture2D(&sd2, nullptr, &src));
    D3D11_MAPPED_SUBRESOURCE map = {};
    CHECK_HR(T2, c.ctx->Map(src, 0, D3D11_MAP_WRITE, 0, &map));
    for (unsigned row = 0; row < 2; row++)
      memcpy((char *)map.pData + row * map.RowPitch, blocks[row * 2], 16);
    c.ctx->Unmap(src, 0);
    sd2.CPUAccessFlags = D3D11_CPU_ACCESS_READ | D3D11_CPU_ACCESS_WRITE;
    Com<ID3D11Texture2D> dst;
    CHECK_HR(T2, c.device->CreateTexture2D(&sd2, nullptr, &dst));
    c.ctx->CopyResource(dst, src);
    CHECK_HR(T2, c.ctx->Map(dst, 0, D3D11_MAP_READ, 0, &map));
    bool same = true;
    for (unsigned row = 0; row < 2 && same; row++)
      same = memcmp((char *)map.pData + row * map.RowPitch, blocks[row * 2], 16) == 0;
    c.ctx->Unmap(dst, 0);
    CHECK(T2, same);
  }

  /* FORMAT_SUPPORT2 must not advertise typed-UAV/atomic ops for BC formats
   * (under emulation the stand-in's capabilities must not leak through). */
  {
    const char *T2 = "bc_format_support2";
    D3D11_FEATURE_DATA_FORMAT_SUPPORT2 fs2 = {DXGI_FORMAT_BC7_UNORM, 0};
    HRESULT hr2 = c.device->CheckFeatureSupport(D3D11_FEATURE_FORMAT_SUPPORT2, &fs2, sizeof(fs2));
    emit("[INFO] bc7 format_support2 = 0x%08x (hr=0x%08x)", fs2.OutFormatSupport2, (unsigned)hr2);
    const UINT uav_bits = D3D11_FORMAT_SUPPORT2_UAV_TYPED_LOAD | D3D11_FORMAT_SUPPORT2_UAV_TYPED_STORE |
                          D3D11_FORMAT_SUPPORT2_UAV_ATOMIC_ADD | D3D11_FORMAT_SUPPORT2_UAV_ATOMIC_BITWISE_OPS |
                          D3D11_FORMAT_SUPPORT2_UAV_ATOMIC_EXCHANGE;
    CHECK(T2, SUCCEEDED(hr2) && (fs2.OutFormatSupport2 & uav_bits) == 0);
  }

  g_srv.p->Release();
  g_srv.p = nullptr;
  g_sampler.p->Release();
  g_sampler.p = nullptr;
}


/* Embedder-shared DYNAMIC buffer storage (dxmt_d3d11_buffer_bind_external_fd):
 * Map(WRITE_DISCARD) renames onto the shared allocations, the GPU reads what
 * was written through the embedder's own mapping, NO_OVERWRITE stays on the
 * current allocation, a DISCARD with no shared allocation free still succeeds
 * on device memory (no cookie), and that device memory is not reused once the
 * buffer has shared allocations. */
static void
test_dynamic_external(Ctx &c) {
  const char *T = "dynamic_external";
  const UINT N = 1u << 20;
  auto make_shm = [&](void **mapping) -> int {
    char name[64];
    snprintf(name, sizeof(name), "/dxmt-test-%d-%x", getpid(), (unsigned)arc4random());
    int fd = shm_open(name, O_CREAT | O_EXCL | O_RDWR, 0600);
    if (fd < 0)
      return -1;
    shm_unlink(name);
    if (ftruncate(fd, N) != 0) {
      close(fd);
      return -1;
    }
    *mapping = mmap(nullptr, N, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (*mapping == MAP_FAILED) {
      close(fd);
      return -1;
    }
    return fd;
  };
  std::vector<uint8_t> pattern(N), pattern2(N);
  for (UINT i = 0; i < N; i++) {
    pattern[i] = (uint8_t)(i * 2654435761u >> 13);
    pattern2[i] = (uint8_t)(i * 40503u >> 7);
  }

  D3D11_BUFFER_DESC bd = {};
  bd.ByteWidth = N;
  bd.Usage = D3D11_USAGE_DYNAMIC;
  bd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
  bd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
  Com<ID3D11Buffer> dbuf;
  CHECK_HR(T, c.device->CreateBuffer(&bd, nullptr, &dbuf));

  void *shm0 = nullptr, *shm1 = nullptr;
  int fd0 = make_shm(&shm0), fd1 = make_shm(&shm1);
  CHECK(T, fd0 >= 0 && fd1 >= 0);
  if (fd0 < 0 || fd1 < 0)
    return;

  auto map = [&](D3D11_MAP type, D3D11_MAPPED_SUBRESOURCE &m) -> uint32_t {
    uint32_t cookie = ~0u;
    if (FAILED(c.ctx->Map(dbuf, 0, type, 0, &m)))
      return 0xbad;
    if (dxmt_d3d11_buffer_external_cookie(dbuf, m.pData, &cookie) != 0)
      cookie = ~0u;
    return cookie;
  };
  D3D11_MAPPED_SUBRESOURCE m = {};

  /* Before any bind the buffer renames onto device memory. */
  CHECK(T, map(D3D11_MAP_WRITE_DISCARD, m) == ~0u);
  memcpy(m.pData, pattern.data(), N);
  c.ctx->Unmap(dbuf, 0);

  CHECK_HR(T, (HRESULT)dxmt_d3d11_buffer_bind_external_fd(dbuf, fd0, N, 7));
  CHECK_HR(T, (HRESULT)dxmt_d3d11_buffer_bind_external_fd(dbuf, fd1, N, 9));
  auto rb = readback_buffer(c, dbuf);
  CHECK(T, rb == pattern);

  /* The next rename takes the first queued shared allocation; the GPU reads
   * what the Map wrote, which is the embedder's mapping. */
  CHECK(T, map(D3D11_MAP_WRITE_DISCARD, m) == 7);
  memcpy(m.pData, pattern2.data(), N);
  c.ctx->Unmap(dbuf, 0);
  CHECK(T, memcmp(shm0, pattern2.data(), N) == 0);
  rb = readback_buffer(c, dbuf);
  CHECK(T, rb == pattern2);

  /* NO_OVERWRITE stays on it; a write through the embedder's mapping alone
   * reaches the GPU. */
  CHECK(T, map(D3D11_MAP_WRITE_NO_OVERWRITE, m) == 7);
  c.ctx->Unmap(dbuf, 0);
  memcpy(shm0, pattern.data(), N / 2);
  rb = readback_buffer(c, dbuf);
  CHECK(T, memcmp(rb.data(), pattern.data(), N / 2) == 0 && memcmp(rb.data() + N / 2, pattern2.data() + N / 2, N / 2) == 0);

  /* Every command buffer has completed: the free device-memory allocation
   * is dropped rather than reused, so the rename takes the other shared one. */
  CHECK(T, map(D3D11_MAP_WRITE_DISCARD, m) == 9);
  c.ctx->Unmap(dbuf, 0);

  /* Nothing completed since: no shared allocation is free, and the Map
   * still succeeds on device memory, which carries no cookie. */
  CHECK(T, map(D3D11_MAP_WRITE_DISCARD, m) == ~0u);
  memcpy(m.pData, pattern.data(), N);
  c.ctx->Unmap(dbuf, 0);
  rb = readback_buffer(c, dbuf);
  CHECK(T, rb == pattern);

  /* Both shared allocations are free again and come back in rename order. */
  CHECK(T, map(D3D11_MAP_WRITE_DISCARD, m) == 7);
  c.ctx->Unmap(dbuf, 0);
  CHECK(T, map(D3D11_MAP_WRITE_DISCARD, m) == 9);
  c.ctx->Unmap(dbuf, 0);

  /* Rejections: a backing too small for the buffer, and an unaligned one. */
  CHECK(T, dxmt_d3d11_buffer_bind_external_fd(dbuf, fd0, N / 2, 11) != 0);
  CHECK(T, dxmt_d3d11_buffer_bind_external_fd(dbuf, fd0, N - 1, 11) != 0);

  munmap(shm0, N);
  munmap(shm1, N);
  close(fd0);
  close(fd1);
}

static void
test_depth_stencil_update_subresource(Ctx &c) {
  const char *T = "depth_stencil_update_subresource";
  const UINT W = 8, H = 8;

  auto run_d24s8 = [&](DXGI_FORMAT fmt, const char *label) {
    D3D11_TEXTURE2D_DESC td{};
    td.Width = W;
    td.Height = H;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = fmt;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_DEPTH_STENCIL;
    Com<ID3D11Texture2D> tex;
    CHECK_HR(label, c.device->CreateTexture2D(&td, nullptr, &tex));

    std::vector<uint32_t> src(W * H);
    for (UINT y = 0; y < H; y++) {
      for (UINT x = 0; x < W; x++) {
        uint32_t d24 = ((y * W + x + 1) * 0x030201u) & 0xFFFFFFu;
        uint32_t s8 = ((x * 17u + y * 31u + 5u) & 0xFFu);
        src[y * W + x] = (s8 << 24) | d24;
      }
    }
    c.ctx->UpdateSubresource(tex, 0, nullptr, src.data(), W * 4, 0);

    // Also test a partial D3D11_BOX sub-box update (exercises non-zero DstOrigin & DstSize)
    D3D11_BOX box{2, 2, 0, 6, 6, 1};
    std::vector<uint32_t> sub(4 * 4);
    for (UINT y = 0; y < 4; y++) {
      for (UINT x = 0; x < 4; x++) {
        uint32_t d24 = 0x800000u + (y * 4 + x) * 0x1000u;
        uint32_t s8 = 0xA0u + (y * 4 + x);
        sub[y * 4 + x] = (s8 << 24) | d24;
        src[(y + 2) * W + (x + 2)] = sub[y * 4 + x];
      }
    }
    c.ctx->UpdateSubresource(tex, 0, &box, sub.data(), 4 * 4, 0);

    D3D11_TEXTURE2D_DESC sd = td;
    sd.Usage = D3D11_USAGE_STAGING;
    sd.BindFlags = 0;
    sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    Com<ID3D11Texture2D> stg;
    CHECK_HR(label, c.device->CreateTexture2D(&sd, nullptr, &stg));
    c.ctx->CopyResource(stg, tex);

    D3D11_MAPPED_SUBRESOURCE m{};
    CHECK_HR(label, c.ctx->Map(stg, 0, D3D11_MAP_READ, 0, &m));
    bool ok = true;
    for (UINT y = 0; y < H && ok; y++) {
      const uint32_t *row = (const uint32_t *)((const uint8_t *)m.pData + y * m.RowPitch);
      for (UINT x = 0; x < W; x++) {
        uint32_t got = row[x];
        uint32_t exp = src[y * W + x];
        uint32_t got_d = got & 0xFFFFFFu, exp_d = exp & 0xFFFFFFu;
        uint32_t got_s = got >> 24, exp_s = exp >> 24;
        int32_t diff = (int32_t)got_d - (int32_t)exp_d;
        if (diff < -2 || diff > 2 || got_s != exp_s) {
          emit("[INFO] %s mismatch at (%u,%u): got=0x%08x exp=0x%08x", label, x, y, got, exp);
          ok = false;
          break;
        }
      }
    }
    c.ctx->Unmap(stg, 0);
    CHECK(label, ok);
  };

  auto run_d32s8 = [&](DXGI_FORMAT fmt, const char *label) {
    D3D11_TEXTURE2D_DESC td{};
    td.Width = W;
    td.Height = H;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = fmt;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_DEPTH_STENCIL;
    Com<ID3D11Texture2D> tex;
    CHECK_HR(label, c.device->CreateTexture2D(&td, nullptr, &tex));

    struct D32S8 {
      float depth;
      uint8_t stencil;
      uint8_t pad[3];
    };
    std::vector<D32S8> src(W * H);
    for (UINT y = 0; y < H; y++) {
      for (UINT x = 0; x < W; x++) {
        src[y * W + x].depth = (float)(y * W + x) / (float)(W * H);
        src[y * W + x].stencil = (uint8_t)((x * 13u + y * 7u + 3u) & 0xFFu);
        src[y * W + x].pad[0] = src[y * W + x].pad[1] = src[y * W + x].pad[2] = 0;
      }
    }
    c.ctx->UpdateSubresource(tex, 0, nullptr, src.data(), W * 8, 0);

    D3D11_BOX box{1, 3, 0, 5, 7, 1};
    std::vector<D32S8> sub(4 * 4);
    for (UINT y = 0; y < 4; y++) {
      for (UINT x = 0; x < 4; x++) {
        sub[y * 4 + x].depth = 0.25f + 0.03f * (float)(y * 4 + x);
        sub[y * 4 + x].stencil = (uint8_t)(0x50u + y * 4 + x);
        sub[y * 4 + x].pad[0] = sub[y * 4 + x].pad[1] = sub[y * 4 + x].pad[2] = 0;
        src[(y + 3) * W + (x + 1)] = sub[y * 4 + x];
      }
    }
    c.ctx->UpdateSubresource(tex, 0, &box, sub.data(), 4 * 8, 0);

    D3D11_TEXTURE2D_DESC sd = td;
    sd.Usage = D3D11_USAGE_STAGING;
    sd.BindFlags = 0;
    sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    Com<ID3D11Texture2D> stg;
    CHECK_HR(label, c.device->CreateTexture2D(&sd, nullptr, &stg));
    c.ctx->CopyResource(stg, tex);

    D3D11_MAPPED_SUBRESOURCE m{};
    CHECK_HR(label, c.ctx->Map(stg, 0, D3D11_MAP_READ, 0, &m));
    bool ok = true;
    for (UINT y = 0; y < H && ok; y++) {
      const D32S8 *row = (const D32S8 *)((const uint8_t *)m.pData + y * m.RowPitch);
      for (UINT x = 0; x < W; x++) {
        if (fabsf(row[x].depth - src[y * W + x].depth) > 1e-6f || row[x].stencil != src[y * W + x].stencil) {
          emit("[INFO] %s mismatch at (%u,%u): got=(%f, 0x%02x) exp=(%f, 0x%02x)", label, x, y, row[x].depth,
               row[x].stencil, src[y * W + x].depth, src[y * W + x].stencil);
          ok = false;
          break;
        }
      }
    }
    c.ctx->Unmap(stg, 0);
    CHECK(label, ok);
  };

  (void)T;
  run_d24s8(DXGI_FORMAT_R24G8_TYPELESS, "ds_update_r24g8_typeless");
  run_d24s8(DXGI_FORMAT_D24_UNORM_S8_UINT, "ds_update_d24_unorm_s8");
  run_d32s8(DXGI_FORMAT_R32G8X24_TYPELESS, "ds_update_r32g8x24_typeless");
  run_d32s8(DXGI_FORMAT_D32_FLOAT_S8X24_UINT, "ds_update_d32_float_s8x24");
}

static void
test_texturecube_non_multiple_of_6(Ctx &c) {
  const char *T = "texturecube_non_mult6";
  const UINT W = 8, H = 8;

  for (UINT slices : {7u, 13u}) {
    D3D11_TEXTURE2D_DESC td{};
    td.Width = W;
    td.Height = H;
    td.MipLevels = 1;
    td.ArraySize = slices;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET;
    td.MiscFlags = D3D11_RESOURCE_MISC_TEXTURECUBE;
    Com<ID3D11Texture2D> cube;
    CHECK_HR(T, c.device->CreateTexture2D(&td, nullptr, &cube));

    // Upload distinct RGBA color to every slice including the trailing slice >= (slices/6)*6
    std::vector<uint32_t> px(W * H);
    for (UINT s = 0; s < slices; s++) {
      uint32_t color = 0xFF000000u | ((s * 19u + 1u) & 0xFFu) | (((s * 37u + 2u) & 0xFFu) << 8) |
                       (((s * 73u + 3u) & 0xFFu) << 16);
      std::fill(px.begin(), px.end(), color);
      c.ctx->UpdateSubresource(cube, s, nullptr, px.data(), W * 4, 0);
    }

    // Create Cube SRV, CubeArray SRV with non-multiple-of-6 First2DArrayFace=1, and 2DArray SRV
    D3D11_SHADER_RESOURCE_VIEW_DESC srvd{};
    srvd.Format = td.Format;
    srvd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURECUBE;
    srvd.TextureCube.MostDetailedMip = 0;
    srvd.TextureCube.MipLevels = 1;
    Com<ID3D11ShaderResourceView> srv_cube;
    CHECK_HR(T, c.device->CreateShaderResourceView(cube, &srvd, &srv_cube));

    D3D11_SHADER_RESOURCE_VIEW_DESC srvd_arr{};
    srvd_arr.Format = td.Format;
    srvd_arr.ViewDimension = D3D11_SRV_DIMENSION_TEXTURECUBEARRAY;
    srvd_arr.TextureCubeArray.MostDetailedMip = 0;
    srvd_arr.TextureCubeArray.MipLevels = 1;
    srvd_arr.TextureCubeArray.First2DArrayFace = 1;
    srvd_arr.TextureCubeArray.NumCubes = (slices - 1) / 6;
    Com<ID3D11ShaderResourceView> srv_cubearr;
    CHECK_HR(T, c.device->CreateShaderResourceView(cube, &srvd_arr, &srv_cubearr));

    D3D11_SHADER_RESOURCE_VIEW_DESC srvd_2da{};
    srvd_2da.Format = td.Format;
    srvd_2da.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2DARRAY;
    srvd_2da.Texture2DArray.MostDetailedMip = 0;
    srvd_2da.Texture2DArray.MipLevels = 1;
    srvd_2da.Texture2DArray.FirstArraySlice = 0;
    srvd_2da.Texture2DArray.ArraySize = slices;
    Com<ID3D11ShaderResourceView> srv_2da;
    CHECK_HR(T, c.device->CreateShaderResourceView(cube, &srvd_2da, &srv_2da));

    // Execute a real Draw binding srv_2da at t0 so Metal materializes ALL views on `cube`
    // (prepareAllocationViews calls newTextureViewWithPixelFormat:textureType: for
    // WMTTextureTypeCube, WMTTextureTypeCubeArray(First2DArrayFace=1), and WMTTextureType2DArray).
    {
      D3D11_TEXTURE2D_DESC rt_desc{};
      rt_desc.Width = 4;
      rt_desc.Height = 4;
      rt_desc.MipLevels = 1;
      rt_desc.ArraySize = 1;
      rt_desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
      rt_desc.SampleDesc.Count = 1;
      rt_desc.Usage = D3D11_USAGE_DEFAULT;
      rt_desc.BindFlags = D3D11_BIND_RENDER_TARGET;
      Com<ID3D11Texture2D> rt;
      Com<ID3D11RenderTargetView> rtv;
      CHECK_HR(T, c.device->CreateTexture2D(&rt_desc, nullptr, &rt));
      CHECK_HR(T, c.device->CreateRenderTargetView(rt, nullptr, &rtv));
      Com<ID3D11VertexShader> vs;
      Com<ID3D11PixelShader> ps;
      Com<ID3D11InputLayout> il;
      Com<ID3D11SamplerState> samp;
      CHECK_HR(T, c.device->CreateVertexShader(dxbc_vs_pass, sizeof(dxbc_vs_pass), nullptr, &vs));
      CHECK_HR(T, c.device->CreatePixelShader(dxbc_ps_tex, sizeof(dxbc_ps_tex), nullptr, &ps));
      CHECK_HR(T, c.device->CreateInputLayout(kLayout, 3, dxbc_vs_pass, sizeof(dxbc_vs_pass), &il));
      D3D11_SAMPLER_DESC sd_s{};
      sd_s.Filter = D3D11_FILTER_MIN_MAG_MIP_POINT;
      sd_s.AddressU = sd_s.AddressV = sd_s.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
      sd_s.MaxLOD = 3.402823466e+38f;
      CHECK_HR(T, c.device->CreateSamplerState(&sd_s, &samp));
      const Vertex tri[3] = {
          {{-1.f, -1.f}, {0.f, 0.f}, {1.f, 1.f, 1.f, 1.f}},
          {{-1.f, 3.f}, {0.f, 2.f}, {1.f, 1.f, 1.f, 1.f}},
          {{3.f, -1.f}, {2.f, 0.f}, {1.f, 1.f, 1.f, 1.f}},
      };
      D3D11_BUFFER_DESC vbd{};
      vbd.ByteWidth = sizeof(tri);
      vbd.Usage = D3D11_USAGE_IMMUTABLE;
      vbd.BindFlags = D3D11_BIND_VERTEX_BUFFER;
      D3D11_SUBRESOURCE_DATA vinit{tri, 0, 0};
      Com<ID3D11Buffer> vb;
      CHECK_HR(T, c.device->CreateBuffer(&vbd, &vinit, &vb));
      D3D11_VIEWPORT vp{0.f, 0.f, 4.f, 4.f, 0.f, 1.f};
      UINT stride = sizeof(Vertex), off = 0;
      ID3D11Buffer *vbs[1] = {vb};
      ID3D11RenderTargetView *rtvs[1] = {rtv};
      ID3D11ShaderResourceView *srvs[1] = {srv_2da};
      ID3D11SamplerState *samps[1] = {samp};
      c.ctx->IASetInputLayout(il);
      c.ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
      c.ctx->IASetVertexBuffers(0, 1, vbs, &stride, &off);
      c.ctx->VSSetShader(vs, nullptr, 0);
      c.ctx->PSSetShader(ps, nullptr, 0);
      c.ctx->PSSetShaderResources(0, 1, srvs);
      c.ctx->PSSetSamplers(0, 1, samps);
      c.ctx->RSSetViewports(1, &vp);
      c.ctx->OMSetRenderTargets(1, rtvs, nullptr);
      c.ctx->Draw(3, 0);
      c.ctx->Flush();
      ID3D11ShaderResourceView *null_srvs[1] = {nullptr};
      c.ctx->PSSetShaderResources(0, 1, null_srvs);
      ID3D11RenderTargetView *null_rtvs[1] = {nullptr};
      c.ctx->OMSetRenderTargets(1, null_rtvs, nullptr);
    }

    // Read back all slices via staging copy and verify slice 0 and trailing slice (slices - 1)
    D3D11_TEXTURE2D_DESC sd = td;
    sd.Usage = D3D11_USAGE_STAGING;
    sd.BindFlags = 0;
    sd.MiscFlags = 0;
    sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    Com<ID3D11Texture2D> stg;
    CHECK_HR(T, c.device->CreateTexture2D(&sd, nullptr, &stg));
    for (UINT s = 0; s < slices; s++)
      c.ctx->CopySubresourceRegion(stg, s, 0, 0, 0, cube, s, nullptr);

    bool ok = true;
    for (UINT s = 0; s < slices && ok; s++) {
      uint32_t expected = 0xFF000000u | ((s * 19u + 1u) & 0xFFu) | (((s * 37u + 2u) & 0xFFu) << 8) |
                          (((s * 73u + 3u) & 0xFFu) << 16);
      D3D11_MAPPED_SUBRESOURCE m{};
      if (FAILED(c.ctx->Map(stg, s, D3D11_MAP_READ, 0, &m))) {
        ok = false;
        break;
      }
      uint32_t got = *(const uint32_t *)m.pData;
      c.ctx->Unmap(stg, s);
      if (got != expected) {
        emit("[INFO] %s slices=%u slice=%u got=0x%08x exp=0x%08x", T, slices, s, got, expected);
        ok = false;
      }
    }
    CHECK(T, ok);
  }
}

static void
test_copy_unorm_srgb(Ctx &c) {
  const char *T = "copy_unorm_srgb";
  const UINT W = 16, H = 16;

  auto run_pair = [&](DXGI_FORMAT fmt_a, DXGI_FORMAT fmt_b, const char *label) {
    D3D11_TEXTURE2D_DESC td{};
    td.Width = W;
    td.Height = H;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE;

    td.Format = fmt_a;
    Com<ID3D11Texture2D> tex_a;
    CHECK_HR(label, c.device->CreateTexture2D(&td, nullptr, &tex_a));

    td.Format = fmt_b;
    Com<ID3D11Texture2D> tex_b;
    CHECK_HR(label, c.device->CreateTexture2D(&td, nullptr, &tex_b));

    std::vector<uint32_t> pattern(W * H);
    for (UINT i = 0; i < W * H; i++)
      pattern[i] = 0x80000000u | ((i * 3u) & 0xFFu) | (((i * 5u + 17u) & 0xFFu) << 8) |
                   (((i * 7u + 41u) & 0xFFu) << 16);
    c.ctx->UpdateSubresource(tex_a, 0, nullptr, pattern.data(), W * 4, 0);

    // Copy UNORM -> sRGB (or vice versa): raw bits must be preserved with zero Metal validation error
    c.ctx->CopyResource(tex_b, tex_a);

    D3D11_TEXTURE2D_DESC sd = td;
    sd.Format = fmt_b;
    sd.Usage = D3D11_USAGE_STAGING;
    sd.BindFlags = 0;
    sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    Com<ID3D11Texture2D> stg;
    CHECK_HR(label, c.device->CreateTexture2D(&sd, nullptr, &stg));
    c.ctx->CopyResource(stg, tex_b);

    D3D11_MAPPED_SUBRESOURCE m{};
    CHECK_HR(label, c.ctx->Map(stg, 0, D3D11_MAP_READ, 0, &m));
    bool ok = true;
    for (UINT y = 0; y < H && ok; y++) {
      if (memcmp((const uint8_t *)m.pData + y * m.RowPitch, pattern.data() + y * W, W * 4) != 0)
        ok = false;
    }
    c.ctx->Unmap(stg, 0);
    CHECK(label, ok);
  };

  (void)T;
  run_pair(DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, "copy_rgba8_unorm_to_srgb");
  run_pair(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, DXGI_FORMAT_R8G8B8A8_UNORM, "copy_rgba8_srgb_to_unorm");
  run_pair(DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_B8G8R8A8_UNORM_SRGB, "copy_bgra8_unorm_to_srgb");
  run_pair(DXGI_FORMAT_B8G8R8A8_UNORM_SRGB, DXGI_FORMAT_B8G8R8A8_UNORM, "copy_bgra8_srgb_to_unorm");

  // Also test BC1 UNORM <-> sRGB texture copy (hardware BC and DXMT_FORCE_BC_EMULATION=1)
  {
    const char *label = "copy_bc1_unorm_to_srgb";
    D3D11_TEXTURE2D_DESC td{};
    td.Width = W;
    td.Height = H;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    td.Format = DXGI_FORMAT_BC1_UNORM;
    Com<ID3D11Texture2D> bc_a;
    CHECK_HR(label, c.device->CreateTexture2D(&td, nullptr, &bc_a));
    td.Format = DXGI_FORMAT_BC1_UNORM_SRGB;
    Com<ID3D11Texture2D> bc_b;
    CHECK_HR(label, c.device->CreateTexture2D(&td, nullptr, &bc_b));
    std::vector<uint8_t> blocks((W / 4) * (H / 4) * 8, 0xA5);
    c.ctx->UpdateSubresource(bc_a, 0, nullptr, blocks.data(), (W / 4) * 8, 0);
    c.ctx->CopyResource(bc_b, bc_a);
    c.ctx->Flush();
    CHECK(label, true);
  }
}

static void
test_malformed_dxbc_control_flow(Ctx &c) {
  const char *T = "malformed_dxbc_cfg";

  // Locate SHDR/SHEX chunk inside valid dxbc_ps_color and inject unmatched control-flow opcodes
  auto make_bad_ps = [](uint32_t bad_opcode_token) -> std::vector<uint8_t> {
    std::vector<uint8_t> blob(dxbc_ps_color, dxbc_ps_color + dxbc_ps_color_len);
    if (blob.size() < 32)
      return {};
    uint32_t chunk_count = 0;
    memcpy(&chunk_count, blob.data() + 28, 4);
    for (uint32_t i = 0; i < chunk_count; i++) {
      uint32_t off = 0;
      memcpy(&off, blob.data() + 32 + i * 4, 4);
      if (off + 8 > blob.size())
        continue;
      if (memcmp(blob.data() + off, "SHDR", 4) == 0 || memcmp(blob.data() + off, "SHEX", 4) == 0) {
        uint32_t chunk_size = 0;
        memcpy(&chunk_size, blob.data() + off + 4, 4);
        // Shader header is 2 DWORDs (version + total DWORD count); replace last DWORD (ret = 0x0100003e)
        if (chunk_size >= 12 && off + 8 + chunk_size <= blob.size()) {
          uint32_t last_off = off + 8 + chunk_size - 4;
          memcpy(blob.data() + last_off, &bad_opcode_token, 4);
          return blob;
        }
      }
    }
    return {};
  };

  // 1-DWORD SM4/5 opcodes: length=1 in bits [30:24] | opcode in bits [10:0]
  // 2=BREAK, 7=CONTINUE, 10=DEFAULT, 18=ELSE, 21=ENDIF, 22=ENDLOOP, 23=ENDSWITCH
  const uint32_t bad_tokens[] = {
      (1u << 24) | 2u,  // D3D10_SB_OPCODE_BREAK
      (1u << 24) | 7u,  // D3D10_SB_OPCODE_CONTINUE
      (1u << 24) | 10u, // D3D10_SB_OPCODE_DEFAULT
      (1u << 24) | 18u, // D3D10_SB_OPCODE_ELSE
      (1u << 24) | 21u, // D3D10_SB_OPCODE_ENDIF
      (1u << 24) | 22u, // D3D10_SB_OPCODE_ENDLOOP
      (1u << 24) | 23u, // D3D10_SB_OPCODE_ENDSWITCH
  };

  for (uint32_t tok : bad_tokens) {
    auto bad = make_bad_ps(tok);
    CHECK(T, !bad.empty());
    Com<ID3D11PixelShader> ps;
    HRESULT hr = c.device->CreatePixelShader(bad.data(), bad.size(), nullptr, &ps);
    CHECK(T, FAILED(hr) && !ps);
  }
}

static void
test_generate_mips_validation(Ctx &c) {
  const char *T = "generate_mips_validation";

  UINT sup_uint = 0, sup_unorm = 0;
  CHECK_HR(T, c.device->CheckFormatSupport(DXGI_FORMAT_R8G8B8A8_UINT, &sup_uint));
  CHECK(T, (sup_uint & D3D11_FORMAT_SUPPORT_MIP_AUTOGEN) == 0);
  CHECK_HR(T, c.device->CheckFormatSupport(DXGI_FORMAT_R8G8B8A8_UNORM, &sup_unorm));
  CHECK(T, (sup_unorm & D3D11_FORMAT_SUPPORT_MIP_AUTOGEN) != 0);

  auto run_rgba8_case = [&](const char *label, DXGI_FORMAT fmt, UINT misc_flags, bool expect_mips) {
    D3D11_TEXTURE2D_DESC td = {};
    td.Width = 8;
    td.Height = 8;
    td.MipLevels = 0;
    td.ArraySize = 1;
    td.Format = fmt;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
    td.MiscFlags = misc_flags;
    Com<ID3D11Texture2D> tex;
    CHECK_HR(label, c.device->CreateTexture2D(&td, nullptr, &tex));
    Com<ID3D11ShaderResourceView> srv;
    CHECK_HR(label, c.device->CreateShaderResourceView(tex, nullptr, &srv));

    std::vector<uint32_t> mip0(8 * 8, 0xFF00FF00u);
    std::vector<uint32_t> mip1_zero(4 * 4, 0x00000000u);
    c.ctx->UpdateSubresource(tex, 0, nullptr, mip0.data(), 8 * 4, 0);
    c.ctx->UpdateSubresource(tex, 1, nullptr, mip1_zero.data(), 4 * 4, 0);
    c.ctx->GenerateMips(srv);
    auto rb = readback_tex2d(c, tex, 1, 4);
    CHECK(label, rb.size() == 4 * 4 * 4);
    if (rb.size() == 4 * 4 * 4) {
      uint32_t px = 0;
      memcpy(&px, rb.data(), 4);
      CHECK(label, px == (expect_mips ? 0xFF00FF00u : 0x00000000u));
    }
  };

  run_rgba8_case("generate_mips_uint_noop", DXGI_FORMAT_R8G8B8A8_UINT, D3D11_RESOURCE_MISC_GENERATE_MIPS, false);
  run_rgba8_case("generate_mips_no_flag_noop", DXGI_FORMAT_R8G8B8A8_UNORM, 0, false);
  run_rgba8_case("generate_mips_unorm_ok", DXGI_FORMAT_R8G8B8A8_UNORM, D3D11_RESOURCE_MISC_GENERATE_MIPS, true);

  // A8_UNORM triggers GenerateMips' internal A8Unorm -> R8Unorm view cast;
  // requires WMTTextureUsagePixelFormatView under MTL_DEBUG_LAYER=1.
  {
    const char *label = "generate_mips_a8_unorm";
    D3D11_TEXTURE2D_DESC td = {};
    td.Width = 8;
    td.Height = 8;
    td.MipLevels = 0;
    td.ArraySize = 1;
    td.Format = DXGI_FORMAT_A8_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
    td.MiscFlags = D3D11_RESOURCE_MISC_GENERATE_MIPS;
    Com<ID3D11Texture2D> tex;
    CHECK_HR(label, c.device->CreateTexture2D(&td, nullptr, &tex));
    Com<ID3D11ShaderResourceView> srv;
    CHECK_HR(label, c.device->CreateShaderResourceView(tex, nullptr, &srv));

    std::vector<uint8_t> mip0(8 * 8, 0xC0u);
    std::vector<uint8_t> mip1_zero(4 * 4, 0x00u);
    c.ctx->UpdateSubresource(tex, 0, nullptr, mip0.data(), 8, 0);
    c.ctx->UpdateSubresource(tex, 1, nullptr, mip1_zero.data(), 4, 0);
    c.ctx->GenerateMips(srv);
    auto rb = readback_tex2d(c, tex, 1, 1);
    CHECK(label, rb.size() == 4 * 4 && rb[0] == 0xC0u);
  }
}

static void
test_clear_uav_non_typeless(Ctx &c) {
  auto run_uav_clear = [&](const char *label, DXGI_FORMAT fmt, const UINT clear_val[4], uint32_t expected_dword) {
    D3D11_TEXTURE2D_DESC td = {};
    td.Width = 4;
    td.Height = 4;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = fmt;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
    Com<ID3D11Texture2D> tex;
    CHECK_HR(label, c.device->CreateTexture2D(&td, nullptr, &tex));
    Com<ID3D11UnorderedAccessView> uav;
    CHECK_HR(label, c.device->CreateUnorderedAccessView(tex, nullptr, &uav));

    c.ctx->ClearUnorderedAccessViewUint(uav, clear_val);
    auto rb = readback_tex2d(c, tex, 0, 4);
    CHECK(label, rb.size() == 4 * 4 * 4);
    if (rb.size() == 4 * 4 * 4) {
      uint32_t px = 0;
      memcpy(&px, rb.data(), 4);
      CHECK(label, px == expected_dword);
    }
  };

  const UINT rgba8_val[4] = {0x12u, 0x34u, 0x56u, 0x78u};
  run_uav_clear("clear_uav_rgba8_unorm", DXGI_FORMAT_R8G8B8A8_UNORM, rgba8_val, 0x78563412u);

  const UINT rg16f_val[4] = {0x3C00u, 0x4000u, 0u, 0u};
  run_uav_clear("clear_uav_rg16_float", DXGI_FORMAT_R16G16_FLOAT, rg16f_val, 0x40003C00u);

  const UINT r11g11b10_val[4] = {0x3C0u, 0x400u, 0x1E0u, 0u};
  run_uav_clear(
      "clear_uav_r11g11b10_float", DXGI_FORMAT_R11G11B10_FLOAT, r11g11b10_val,
      (0x3C0u) | (0x400u << 11) | (0x1E0u << 22)
  );

  // 2D texture SINT UAVs: uint clear must succeed and float clear must be a safe no-op
  auto run_sint_tex2d = [&](const char *label, DXGI_FORMAT fmt, const UINT uval[4], uint32_t expected_dword) {
    D3D11_TEXTURE2D_DESC td = {};
    td.Width = 4;
    td.Height = 4;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = fmt;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
    Com<ID3D11Texture2D> tex;
    CHECK_HR(label, c.device->CreateTexture2D(&td, nullptr, &tex));
    Com<ID3D11UnorderedAccessView> uav;
    CHECK_HR(label, c.device->CreateUnorderedAccessView(tex, nullptr, &uav));

    c.ctx->ClearUnorderedAccessViewUint(uav, uval);
    const FLOAT fval[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    c.ctx->ClearUnorderedAccessViewFloat(uav, fval); // must be ignored on SINT without Metal error
    auto rb = readback_tex2d(c, tex, 0, 4);
    CHECK(label, rb.size() == 4 * 4 * 4);
    if (rb.size() == 4 * 4 * 4) {
      uint32_t px = 0;
      memcpy(&px, rb.data(), 4);
      CHECK(label, px == expected_dword);
    }
  };
  const UINT r32s_val[4] = {0xDEAD1234u, 0u, 0u, 0u};
  run_sint_tex2d("clear_uav_tex2d_r32_sint", DXGI_FORMAT_R32_SINT, r32s_val, 0xDEAD1234u);
  const UINT rgba8s_val[4] = {0x11u, 0x22u, 0x33u, 0x44u};
  run_sint_tex2d("clear_uav_tex2d_rgba8_sint", DXGI_FORMAT_R8G8B8A8_SINT, rgba8s_val, 0x44332211u);
}

static void
test_clear_buffer_uav_formats(Ctx &c) {
  auto run_buf_uav = [&](const char *label, DXGI_FORMAT fmt, UINT elem_bytes, UINT elem_count,
                         const UINT uval[4], const void *expected_elem, bool test_float_clear,
                         const FLOAT fval[4], const void *expected_float_elem) {
    D3D11_BUFFER_DESC bd = {};
    bd.ByteWidth = elem_bytes * elem_count;
    bd.Usage = D3D11_USAGE_DEFAULT;
    bd.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
    Com<ID3D11Buffer> buf;
    CHECK_HR(label, c.device->CreateBuffer(&bd, nullptr, &buf));

    D3D11_UNORDERED_ACCESS_VIEW_DESC ud = {};
    ud.Format = fmt;
    ud.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
    ud.Buffer.FirstElement = 0;
    ud.Buffer.NumElements = elem_count;
    Com<ID3D11UnorderedAccessView> uav;
    CHECK_HR(label, c.device->CreateUnorderedAccessView(buf, &ud, &uav));

    c.ctx->ClearUnorderedAccessViewUint(uav, uval);
    auto rb = readback_buffer(c, buf);
    CHECK(label, rb.size() == bd.ByteWidth && memcmp(rb.data(), expected_elem, elem_bytes) == 0);

    // Float clear: updates FLOAT/UNORM/SNORM buffers; must be a safe no-op on UINT/SINT buffers
    c.ctx->ClearUnorderedAccessViewFloat(uav, fval);
    auto rb2 = readback_buffer(c, buf);
    const void *expect2 = test_float_clear ? expected_float_elem : expected_elem;
    CHECK(label, rb2.size() == bd.ByteWidth && memcmp(rb2.data(), expect2, elem_bytes) == 0);
  };

  const FLOAT f_one[4] = {1.0f, 0.5f, 0.0f, 1.0f};
  const FLOAT f_neg[4] = {-1.0f, 0.0f, 1.0f, 0.0f};

  const UINT u_r32s[4] = {0xCAFEBABEu, 0, 0, 0};
  const uint32_t exp_r32s = 0xCAFEBABEu;
  run_buf_uav("clear_buf_r32_sint", DXGI_FORMAT_R32_SINT, 4, 16, u_r32s, &exp_r32s, false, f_one, nullptr);

  const UINT u_rgba32s[4] = {0x11111111u, 0x22222222u, 0x33333333u, 0x44444444u};
  run_buf_uav("clear_buf_rgba32_sint", DXGI_FORMAT_R32G32B32A32_SINT, 16, 4, u_rgba32s, u_rgba32s, false, f_one, nullptr);

  const UINT u_r16s[4] = {0x1234u, 0, 0, 0};
  const uint16_t exp_r16s = 0x1234u;
  run_buf_uav("clear_buf_r16_sint", DXGI_FORMAT_R16_SINT, 2, 32, u_r16s, &exp_r16s, false, f_one, nullptr);

  const UINT u_rgba8s[4] = {0x12u, 0x34u, 0x56u, 0x78u};
  const uint32_t exp_rgba8 = 0x78563412u;
  run_buf_uav("clear_buf_rgba8_sint", DXGI_FORMAT_R8G8B8A8_SINT, 4, 16, u_rgba8s, &exp_rgba8, false, f_one, nullptr);

  const uint8_t exp_snorm_f[4] = {0x81u, 0x00u, 0x7Fu, 0x00u};
  run_buf_uav("clear_buf_rgba8_snorm", DXGI_FORMAT_R8G8B8A8_SNORM, 4, 16, u_rgba8s, &exp_rgba8, true, f_neg, exp_snorm_f);

  const uint8_t exp_unorm_f[4] = {0xFFu, 0x80u, 0x00u, 0xFFu};
  run_buf_uav("clear_buf_rgba8_unorm", DXGI_FORMAT_R8G8B8A8_UNORM, 4, 16, u_rgba8s, &exp_rgba8, true, f_one, exp_unorm_f);

  const float exp_r32f = 1.0f;
  run_buf_uav("clear_buf_r32_float", DXGI_FORMAT_R32_FLOAT, 4, 16, u_r32s, &exp_r32s, true, f_one, &exp_r32f);

  const UINT u_r32u[4] = {0xA5A55A5Au, 0, 0, 0};
  const uint32_t exp_r32u = 0xA5A55A5Au;
  run_buf_uav("clear_buf_r32_uint", DXGI_FORMAT_R32_UINT, 4, 16, u_r32u, &exp_r32u, false, f_one, nullptr);
}

static void
test_resource_view_bounds_validation(Ctx &c) {
  const char *T = "view_bounds_validation";

  // Helper to materialize all views registered on a resource via a dummy PS draw
  Com<ID3D11Texture2D> dummy_rt;
  Com<ID3D11RenderTargetView> dummy_rtv;
  Com<ID3D11VertexShader> vs;
  Com<ID3D11PixelShader> ps;
  Com<ID3D11InputLayout> il;
  Com<ID3D11SamplerState> samp;
  Com<ID3D11Buffer> vb;
  {
    D3D11_TEXTURE2D_DESC rt_desc{};
    rt_desc.Width = 4;
    rt_desc.Height = 4;
    rt_desc.MipLevels = 1;
    rt_desc.ArraySize = 1;
    rt_desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    rt_desc.SampleDesc.Count = 1;
    rt_desc.Usage = D3D11_USAGE_DEFAULT;
    rt_desc.BindFlags = D3D11_BIND_RENDER_TARGET;
    CHECK_HR(T, c.device->CreateTexture2D(&rt_desc, nullptr, &dummy_rt));
    CHECK_HR(T, c.device->CreateRenderTargetView(dummy_rt, nullptr, &dummy_rtv));
    CHECK_HR(T, c.device->CreateVertexShader(dxbc_vs_pass, sizeof(dxbc_vs_pass), nullptr, &vs));
    CHECK_HR(T, c.device->CreatePixelShader(dxbc_ps_tex, sizeof(dxbc_ps_tex), nullptr, &ps));
    CHECK_HR(T, c.device->CreateInputLayout(kLayout, 3, dxbc_vs_pass, sizeof(dxbc_vs_pass), &il));
    D3D11_SAMPLER_DESC sd_s{};
    sd_s.Filter = D3D11_FILTER_MIN_MAG_MIP_POINT;
    sd_s.AddressU = sd_s.AddressV = sd_s.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
    sd_s.MaxLOD = 3.402823466e+38f;
    CHECK_HR(T, c.device->CreateSamplerState(&sd_s, &samp));
    const Vertex tri[3] = {
        {{-1.f, -1.f}, {0.f, 0.f}, {1.f, 1.f, 1.f, 1.f}},
        {{-1.f, 3.f}, {0.f, 2.f}, {1.f, 1.f, 1.f, 1.f}},
        {{3.f, -1.f}, {2.f, 0.f}, {1.f, 1.f, 1.f, 1.f}},
    };
    D3D11_BUFFER_DESC vbd{};
    vbd.ByteWidth = sizeof(tri);
    vbd.Usage = D3D11_USAGE_IMMUTABLE;
    vbd.BindFlags = D3D11_BIND_VERTEX_BUFFER;
    D3D11_SUBRESOURCE_DATA vinit{tri, 0, 0};
    CHECK_HR(T, c.device->CreateBuffer(&vbd, &vinit, &vb));
  }

  auto materialize_srv = [&](ID3D11ShaderResourceView *srv) {
    D3D11_VIEWPORT vp{0.f, 0.f, 4.f, 4.f, 0.f, 1.f};
    UINT stride = sizeof(Vertex), off = 0;
    ID3D11Buffer *vbs[1] = {vb};
    ID3D11RenderTargetView *rtvs[1] = {dummy_rtv};
    ID3D11ShaderResourceView *srvs[1] = {srv};
    ID3D11SamplerState *samps[1] = {samp};
    c.ctx->IASetInputLayout(il);
    c.ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    c.ctx->IASetVertexBuffers(0, 1, vbs, &stride, &off);
    c.ctx->VSSetShader(vs, nullptr, 0);
    c.ctx->PSSetShader(ps, nullptr, 0);
    c.ctx->PSSetShaderResources(0, 1, srvs);
    c.ctx->PSSetSamplers(0, 1, samps);
    c.ctx->RSSetViewports(1, &vp);
    c.ctx->OMSetRenderTargets(1, rtvs, nullptr);
    c.ctx->Draw(3, 0);
    ID3D11ShaderResourceView *null_srvs[1] = {nullptr};
    c.ctx->PSSetShaderResources(0, 1, null_srvs);
    ID3D11RenderTargetView *null_rtvs[1] = {nullptr};
    c.ctx->OMSetRenderTargets(1, null_rtvs, nullptr);
  };

  auto expect_invalid_srv = [&](const char *label, ID3D11Resource *res, const D3D11_SHADER_RESOURCE_VIEW_DESC *d) {
    Com<ID3D11ShaderResourceView> v;
    HRESULT hr = c.device->CreateShaderResourceView(res, d, &v);
    HRESULT hr_null = c.device->CreateShaderResourceView(res, d, nullptr);
    CHECK(label, hr == E_INVALIDARG && !v && hr_null == E_INVALIDARG);
  };
  auto expect_invalid_rtv = [&](const char *label, ID3D11Resource *res, const D3D11_RENDER_TARGET_VIEW_DESC *d) {
    Com<ID3D11RenderTargetView> v;
    HRESULT hr = c.device->CreateRenderTargetView(res, d, &v);
    HRESULT hr_null = c.device->CreateRenderTargetView(res, d, nullptr);
    CHECK(label, hr == E_INVALIDARG && !v && hr_null == E_INVALIDARG);
  };
  auto expect_invalid_dsv = [&](const char *label, ID3D11Resource *res, const D3D11_DEPTH_STENCIL_VIEW_DESC *d) {
    Com<ID3D11DepthStencilView> v;
    HRESULT hr = c.device->CreateDepthStencilView(res, d, &v);
    HRESULT hr_null = c.device->CreateDepthStencilView(res, d, nullptr);
    CHECK(label, hr == E_INVALIDARG && !v && hr_null == E_INVALIDARG);
  };
  auto expect_invalid_uav = [&](const char *label, ID3D11Resource *res, const D3D11_UNORDERED_ACCESS_VIEW_DESC *d) {
    Com<ID3D11UnorderedAccessView> v;
    HRESULT hr = c.device->CreateUnorderedAccessView(res, d, &v);
    HRESULT hr_null = c.device->CreateUnorderedAccessView(res, d, nullptr);
    CHECK(label, hr == E_INVALIDARG && !v && hr_null == E_INVALIDARG);
  };

  Com<ID3D11Device3> dev3;
  CHECK_HR(T, c.device->QueryInterface(__uuidof(ID3D11Device3), (void **)&dev3));

  const FLOAT clear_rgba[4] = {0.25f, 0.5f, 0.75f, 1.0f};
  const UINT clear_uint[4] = {1u, 2u, 3u, 4u};

  // 1. Texture2D (ArraySize=1, MipLevels=3) -- includes exact Vista SP2 QA trigger (slice range 2 > 1)
  {
    const char *L = "view_bounds_tex2d_single";
    D3D11_TEXTURE2D_DESC td{};
    td.Width = 8;
    td.Height = 8;
    td.MipLevels = 3;
    td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET | D3D11_BIND_UNORDERED_ACCESS;
    Com<ID3D11Texture2D> tex;
    CHECK_HR(L, c.device->CreateTexture2D(&td, nullptr, &tex));

    // Exact Vista SP2 QA trigger: FirstArraySlice + ArraySize > 1 on ArraySize=1 texture across SRV/RTV/UAV
    D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
    sd.Format = td.Format;
    sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2DARRAY;
    sd.Texture2DArray = {0, 1, 0, 2};
    expect_invalid_srv("tex2d_srv_slice_2_gt_1", tex, &sd);
    sd.Texture2DArray = {0, 1, 1, 1};
    expect_invalid_srv("tex2d_srv_first_slice_oob", tex, &sd);
    sd.Texture2DArray = {0, 1, 1, ~0u};
    expect_invalid_srv("tex2d_srv_slice_neg1_underflow", tex, &sd);
    sd.Texture2DArray = {0, 1, 2, ~0u};
    expect_invalid_srv("tex2d_srv_slice_neg1_underflow2", tex, &sd);
    sd.Texture2DArray = {0, 1, 0, 0};
    expect_invalid_srv("tex2d_srv_slice_zero", tex, &sd);
    sd.Texture2DArray = {0, 1, 0xFFFFFFFFu, 1};
    expect_invalid_srv("tex2d_srv_slice_wraparound", tex, &sd);
    sd.Texture2DArray = {0, 1, 0, 0xFFFFFFFEu};
    expect_invalid_srv("tex2d_srv_slice_near_neg1", tex, &sd);

    // Mip OOB + wraparound + underflow on SRV
    sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
    sd.Texture2D = {3, 1};
    expect_invalid_srv("tex2d_srv_mip_oob", tex, &sd);
    sd.Texture2D = {3, ~0u};
    expect_invalid_srv("tex2d_srv_mip_neg1_eq_count", tex, &sd);
    sd.Texture2D = {4, ~0u};
    expect_invalid_srv("tex2d_srv_mip_neg1_underflow", tex, &sd);
    sd.Texture2D = {0, 0};
    expect_invalid_srv("tex2d_srv_mip_zero", tex, &sd);
    sd.Texture2D = {0, 4};
    expect_invalid_srv("tex2d_srv_mip_exceed", tex, &sd);
    sd.Texture2D = {2, 2};
    expect_invalid_srv("tex2d_srv_mip_sum_exceed", tex, &sd);
    sd.Texture2D = {2, 0xFFFFFFFEu};
    expect_invalid_srv("tex2d_srv_mip_wraparound", tex, &sd);
    sd.Texture2D = {0xFFFFFFFFu, 1};
    expect_invalid_srv("tex2d_srv_mip_max_wraparound", tex, &sd);

    // Cross-dimension + missing MISC_TEXTURECUBE + bad format + bad enum
    sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE1D;
    sd.Texture1D = {0, 1};
    expect_invalid_srv("tex2d_srv_wrong_dim_1d", tex, &sd);
    sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE3D;
    sd.Texture3D = {0, 1};
    expect_invalid_srv("tex2d_srv_wrong_dim_3d", tex, &sd);
    sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURECUBE;
    sd.TextureCube = {0, 1};
    expect_invalid_srv("tex2d_srv_cube_without_flag", tex, &sd);
    sd.ViewDimension = (D3D11_SRV_DIMENSION)999;
    expect_invalid_srv("tex2d_srv_garbage_dim", tex, &sd);

    // PlaneSlice != 0 via ID3D11Device3 (must return E_INVALIDARG, not abort)
    {
      D3D11_SHADER_RESOURCE_VIEW_DESC1 sd1{};
      sd1.Format = td.Format;
      sd1.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
      sd1.Texture2D = {0, 1, 1};
      Com<ID3D11ShaderResourceView1> srv1;
      CHECK(L, dev3->CreateShaderResourceView1(tex, &sd1, &srv1) == E_INVALIDARG && !srv1);

      D3D11_RENDER_TARGET_VIEW_DESC1 rd1{};
      rd1.Format = td.Format;
      rd1.ViewDimension = D3D11_RTV_DIMENSION_TEXTURE2D;
      rd1.Texture2D = {0, 1};
      Com<ID3D11RenderTargetView1> rtv1;
      CHECK(L, dev3->CreateRenderTargetView1(tex, &rd1, &rtv1) == E_INVALIDARG && !rtv1);

      D3D11_UNORDERED_ACCESS_VIEW_DESC1 ud1{};
      ud1.Format = td.Format;
      ud1.ViewDimension = D3D11_UAV_DIMENSION_TEXTURE2D;
      ud1.Texture2D = {0, 1};
      Com<ID3D11UnorderedAccessView1> uav1;
      CHECK(L, dev3->CreateUnorderedAccessView1(tex, &ud1, &uav1) == E_INVALIDARG && !uav1);
    }

    // RTV bounds checks
    D3D11_RENDER_TARGET_VIEW_DESC rd{};
    rd.Format = td.Format;
    rd.ViewDimension = D3D11_RTV_DIMENSION_TEXTURE2DARRAY;
    rd.Texture2DArray = {0, 0, 2};
    expect_invalid_rtv("tex2d_rtv_slice_2_gt_1", tex, &rd);
    rd.Texture2DArray = {0, 1, 1};
    expect_invalid_rtv("tex2d_rtv_first_slice_oob", tex, &rd);
    rd.Texture2DArray = {0, 1, ~0u};
    expect_invalid_rtv("tex2d_rtv_slice_neg1_underflow", tex, &rd);
    rd.Texture2DArray = {0, 0, 0};
    expect_invalid_rtv("tex2d_rtv_slice_zero", tex, &rd);
    rd.Texture2DArray = {0, 0xFFFFFFFFu, 1};
    expect_invalid_rtv("tex2d_rtv_slice_wraparound", tex, &rd);
    rd.ViewDimension = D3D11_RTV_DIMENSION_TEXTURE2D;
    rd.Texture2D = {3};
    expect_invalid_rtv("tex2d_rtv_mip_oob", tex, &rd);
    rd.Texture2D = {0xFFFFFFFFu};
    expect_invalid_rtv("tex2d_rtv_mip_max", tex, &rd);
    rd.Format = DXGI_FORMAT_D32_FLOAT;
    rd.Texture2D = {0};
    expect_invalid_rtv("tex2d_rtv_depth_format", tex, &rd);

    // UAV bounds checks
    D3D11_UNORDERED_ACCESS_VIEW_DESC ud{};
    ud.Format = td.Format;
    ud.ViewDimension = D3D11_UAV_DIMENSION_TEXTURE2DARRAY;
    ud.Texture2DArray = {0, 0, 2};
    expect_invalid_uav("tex2d_uav_slice_2_gt_1", tex, &ud);
    ud.Texture2DArray = {0, 1, ~0u};
    expect_invalid_uav("tex2d_uav_slice_neg1_underflow", tex, &ud);
    ud.Texture2DArray = {0, 0xFFFFFFFFu, 1};
    expect_invalid_uav("tex2d_uav_slice_wraparound", tex, &ud);
    ud.ViewDimension = D3D11_UAV_DIMENSION_TEXTURE2D;
    ud.Texture2D = {3};
    expect_invalid_uav("tex2d_uav_mip_oob", tex, &ud);
    ud.Texture2D = {0xFFFFFFFFu};
    expect_invalid_uav("tex2d_uav_mip_max", tex, &ud);

    // Non-typeless non-UAV texture format mismatch check
    {
      D3D11_TEXTURE2D_DESC td_no_uav = td;
      td_no_uav.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET;
      Com<ID3D11Texture2D> tex_no_uav;
      CHECK_HR(L, c.device->CreateTexture2D(&td_no_uav, nullptr, &tex_no_uav));
      D3D11_SHADER_RESOURCE_VIEW_DESC bad_fmt{};
      bad_fmt.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
      bad_fmt.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
      bad_fmt.Texture2D = {0, 1};
      expect_invalid_srv("tex2d_srv_non_typeless_fmt_mismatch", tex_no_uav, &bad_fmt);
    }

    // Valid views on the SAME texture + -1 expansion verification + Metal materialization under MTL_DEBUG_LAYER=1
    sd.Format = td.Format;
    sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
    sd.Texture2D = {1, ~0u};
    CHECK(L, c.device->CreateShaderResourceView(tex, &sd, nullptr) == S_FALSE);
    Com<ID3D11ShaderResourceView> srv_valid;
    CHECK_HR(L, c.device->CreateShaderResourceView(tex, &sd, &srv_valid));
    D3D11_SHADER_RESOURCE_VIEW_DESC sd_out{};
    srv_valid->GetDesc(&sd_out);
    CHECK(L, sd_out.Texture2D.MostDetailedMip == 1 && sd_out.Texture2D.MipLevels == 2);

    sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2DARRAY;
    sd.Texture2DArray = {1, ~0u, 0, ~0u};
    Com<ID3D11ShaderResourceView> srv_arr_valid;
    CHECK_HR(L, c.device->CreateShaderResourceView(tex, &sd, &srv_arr_valid));
    srv_arr_valid->GetDesc(&sd_out);
    CHECK(L, sd_out.Texture2DArray.MipLevels == 2 && sd_out.Texture2DArray.ArraySize == 1);

    rd.Format = td.Format;
    rd.ViewDimension = D3D11_RTV_DIMENSION_TEXTURE2DARRAY;
    rd.Texture2DArray = {2, 0, ~0u};
    Com<ID3D11RenderTargetView> rtv_valid;
    CHECK_HR(L, c.device->CreateRenderTargetView(tex, &rd, &rtv_valid));
    D3D11_RENDER_TARGET_VIEW_DESC rd_out{};
    rtv_valid->GetDesc(&rd_out);
    CHECK(L, rd_out.Texture2DArray.ArraySize == 1);

    ud.Format = td.Format;
    ud.ViewDimension = D3D11_UAV_DIMENSION_TEXTURE2DARRAY;
    ud.Texture2DArray = {1, 0, ~0u};
    Com<ID3D11UnorderedAccessView> uav_valid;
    CHECK_HR(L, c.device->CreateUnorderedAccessView(tex, &ud, &uav_valid));
    D3D11_UNORDERED_ACCESS_VIEW_DESC ud_out{};
    uav_valid->GetDesc(&ud_out);
    CHECK(L, ud_out.Texture2DArray.ArraySize == 1);

    c.ctx->ClearRenderTargetView(rtv_valid, clear_rgba);
    c.ctx->ClearUnorderedAccessViewUint(uav_valid, clear_uint);
    materialize_srv(srv_valid);
    c.ctx->Flush();
  }

  // 2. Texture2DArray (ArraySize=4, MipLevels=3) across SRV, RTV, DSV, UAV
  {
    const char *L = "view_bounds_tex2d_array";
    D3D11_TEXTURE2D_DESC td{};
    td.Width = 8;
    td.Height = 8;
    td.MipLevels = 3;
    td.ArraySize = 4;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET | D3D11_BIND_UNORDERED_ACCESS;
    Com<ID3D11Texture2D> tex;
    CHECK_HR(L, c.device->CreateTexture2D(&td, nullptr, &tex));

    D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
    sd.Format = td.Format;
    sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2DARRAY;
    sd.Texture2DArray = {0, 1, 2, 3};
    expect_invalid_srv("tex2da_srv_sum_oob", tex, &sd);
    sd.Texture2DArray = {0, 1, 4, 1};
    expect_invalid_srv("tex2da_srv_first_oob", tex, &sd);
    sd.Texture2DArray = {0, 1, 4, ~0u};
    expect_invalid_srv("tex2da_srv_neg1_eq", tex, &sd);
    sd.Texture2DArray = {0, 1, 2, 0xFFFFFFFEu};
    expect_invalid_srv("tex2da_srv_wraparound", tex, &sd);
    sd.Texture2DArray = {0, 1, 0x80000000u, 0x80000001u};
    expect_invalid_srv("tex2da_srv_highbit_wraparound", tex, &sd);
    sd.Texture2DArray = {0, 1, 2, ~0u};
    Com<ID3D11ShaderResourceView> srv;
    CHECK_HR(L, c.device->CreateShaderResourceView(tex, &sd, &srv));
    D3D11_SHADER_RESOURCE_VIEW_DESC sd_out{};
    srv->GetDesc(&sd_out);
    CHECK(L, sd_out.Texture2DArray.FirstArraySlice == 2 && sd_out.Texture2DArray.ArraySize == 2);

    D3D11_RENDER_TARGET_VIEW_DESC rd{};
    rd.Format = td.Format;
    rd.ViewDimension = D3D11_RTV_DIMENSION_TEXTURE2DARRAY;
    rd.Texture2DArray = {0, 2, 3};
    expect_invalid_rtv("tex2da_rtv_sum_oob", tex, &rd);
    rd.Texture2DArray = {0, 2, 0xFFFFFFFEu};
    expect_invalid_rtv("tex2da_rtv_wraparound", tex, &rd);
    rd.Texture2DArray = {2, 2, ~0u};
    Com<ID3D11RenderTargetView> rtv;
    CHECK_HR(L, c.device->CreateRenderTargetView(tex, &rd, &rtv));
    c.ctx->ClearRenderTargetView(rtv, clear_rgba);

    D3D11_UNORDERED_ACCESS_VIEW_DESC ud{};
    ud.Format = td.Format;
    ud.ViewDimension = D3D11_UAV_DIMENSION_TEXTURE2DARRAY;
    ud.Texture2DArray = {0, 2, 3};
    expect_invalid_uav("tex2da_uav_sum_oob", tex, &ud);
    ud.Texture2DArray = {0, 2, 0xFFFFFFFEu};
    expect_invalid_uav("tex2da_uav_wraparound", tex, &ud);
    ud.Texture2DArray = {1, 2, ~0u};
    Com<ID3D11UnorderedAccessView> uav;
    CHECK_HR(L, c.device->CreateUnorderedAccessView(tex, &ud, &uav));
    c.ctx->ClearUnorderedAccessViewUint(uav, clear_uint);
    materialize_srv(srv);
    c.ctx->Flush();

    // Depth-stencil 2DArray + default DSV Flags == 0 regression guard
    D3D11_TEXTURE2D_DESC dtd = td;
    dtd.Format = DXGI_FORMAT_D32_FLOAT;
    dtd.BindFlags = D3D11_BIND_DEPTH_STENCIL;
    Com<ID3D11Texture2D> dtex;
    CHECK_HR(L, c.device->CreateTexture2D(&dtd, nullptr, &dtex));

    D3D11_DEPTH_STENCIL_VIEW_DESC dd{};
    dd.Format = DXGI_FORMAT_D32_FLOAT;
    dd.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2DARRAY;
    dd.Texture2DArray = {0, 2, 3};
    expect_invalid_dsv("tex2da_dsv_sum_oob", dtex, &dd);
    dd.Texture2DArray = {0, 2, 0xFFFFFFFEu};
    expect_invalid_dsv("tex2da_dsv_wraparound", dtex, &dd);
    dd.Texture2DArray = {3, 0, 1};
    expect_invalid_dsv("tex2da_dsv_mip_oob", dtex, &dd);
    dd.Format = DXGI_FORMAT_R32_FLOAT;
    dd.Texture2DArray = {0, 0, 1};
    expect_invalid_dsv("tex2da_dsv_non_depth_fmt", dtex, &dd);

    Com<ID3D11DepthStencilView> dsv_default;
    CHECK_HR(L, c.device->CreateDepthStencilView(dtex, nullptr, &dsv_default));
    D3D11_DEPTH_STENCIL_VIEW_DESC dd_out{};
    dsv_default->GetDesc(&dd_out);
    CHECK(L, dd_out.Flags == 0 && dd_out.Texture2DArray.ArraySize == 4);
    c.ctx->ClearDepthStencilView(dsv_default, D3D11_CLEAR_DEPTH, 1.0f, 0);

    dd.Format = DXGI_FORMAT_D32_FLOAT;
    dd.Texture2DArray = {1, 2, ~0u};
    Com<ID3D11DepthStencilView> dsv_sub;
    CHECK_HR(L, c.device->CreateDepthStencilView(dtex, &dd, &dsv_sub));
    dsv_sub->GetDesc(&dd_out);
    CHECK(L, dd_out.Texture2DArray.ArraySize == 2);
    c.ctx->ClearDepthStencilView(dsv_sub, D3D11_CLEAR_DEPTH, 0.5f, 0);
    c.ctx->Flush();
  }

  // 3. Texture1D (ArraySize=1) & Texture1DArray (ArraySize=6) across SRV, RTV, DSV, UAV
  {
    const char *L = "view_bounds_tex1d";
    D3D11_TEXTURE1D_DESC td1{};
    td1.Width = 8;
    td1.MipLevels = 3;
    td1.ArraySize = 1;
    td1.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    td1.Usage = D3D11_USAGE_DEFAULT;
    td1.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET | D3D11_BIND_UNORDERED_ACCESS;
    Com<ID3D11Texture1D> t1;
    CHECK_HR(L, c.device->CreateTexture1D(&td1, nullptr, &t1));

    D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
    sd.Format = td1.Format;
    sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE1DARRAY;
    sd.Texture1DArray = {0, 1, 0, 2};
    expect_invalid_srv("tex1d_srv_slice_2_gt_1", t1, &sd);
    sd.Texture1DArray = {2, 0xFFFFFFFEu, 0, 1};
    expect_invalid_srv("tex1d_srv_mip_wraparound", t1, &sd);
    sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
    sd.Texture2D = {0, 1};
    expect_invalid_srv("tex1d_srv_wrong_dim_2d", t1, &sd);

    D3D11_RENDER_TARGET_VIEW_DESC rd{};
    rd.Format = td1.Format;
    rd.ViewDimension = D3D11_RTV_DIMENSION_TEXTURE1DARRAY;
    rd.Texture1DArray = {0, 0, 2};
    expect_invalid_rtv("tex1d_rtv_slice_2_gt_1", t1, &rd);
    rd.ViewDimension = D3D11_RTV_DIMENSION_TEXTURE1D;
    rd.Texture1D = {3};
    expect_invalid_rtv("tex1d_rtv_mip_oob", t1, &rd);

    D3D11_UNORDERED_ACCESS_VIEW_DESC ud{};
    ud.Format = td1.Format;
    ud.ViewDimension = D3D11_UAV_DIMENSION_TEXTURE1DARRAY;
    ud.Texture1DArray = {0, 1, ~0u};
    expect_invalid_uav("tex1d_uav_slice_underflow", t1, &ud);
    ud.ViewDimension = D3D11_UAV_DIMENSION_TEXTURE1D;
    ud.Texture1D = {3};
    expect_invalid_uav("tex1d_uav_mip_oob", t1, &ud);

    // 1DArray with ArraySize=6 must still reject TEXTURECUBE (even though backing is WMTTextureType2DArray!)
    td1.ArraySize = 6;
    Com<ID3D11Texture1D> t1a;
    CHECK_HR(L, c.device->CreateTexture1D(&td1, nullptr, &t1a));
    sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURECUBE;
    sd.TextureCube = {0, 1};
    expect_invalid_srv("tex1da_srv_reject_cube", t1a, &sd);
    sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE1DARRAY;
    sd.Texture1DArray = {0, 1, 2, 0xFFFFFFFEu};
    expect_invalid_srv("tex1da_srv_slice_wraparound", t1a, &sd);

    sd.Texture1DArray = {1, ~0u, 2, ~0u};
    Com<ID3D11ShaderResourceView> srv1a;
    CHECK_HR(L, c.device->CreateShaderResourceView(t1a, &sd, &srv1a));
    D3D11_SHADER_RESOURCE_VIEW_DESC sd_out{};
    srv1a->GetDesc(&sd_out);
    CHECK(L, sd_out.Texture1DArray.MipLevels == 2 && sd_out.Texture1DArray.ArraySize == 4);

    rd.ViewDimension = D3D11_RTV_DIMENSION_TEXTURE1DARRAY;
    rd.Texture1DArray = {1, 2, ~0u};
    Com<ID3D11RenderTargetView> rtv1a;
    CHECK_HR(L, c.device->CreateRenderTargetView(t1a, &rd, &rtv1a));
    c.ctx->ClearRenderTargetView(rtv1a, clear_rgba);

    ud.ViewDimension = D3D11_UAV_DIMENSION_TEXTURE1DARRAY;
    ud.Texture1DArray = {2, 3, ~0u};
    Com<ID3D11UnorderedAccessView> uav1a;
    CHECK_HR(L, c.device->CreateUnorderedAccessView(t1a, &ud, &uav1a));
    c.ctx->ClearUnorderedAccessViewUint(uav1a, clear_uint);

    // Texture1D DSV
    D3D11_TEXTURE1D_DESC td1d = td1;
    td1d.Format = DXGI_FORMAT_D32_FLOAT;
    td1d.BindFlags = D3D11_BIND_DEPTH_STENCIL;
    Com<ID3D11Texture1D> t1d;
    CHECK_HR(L, c.device->CreateTexture1D(&td1d, nullptr, &t1d));
    D3D11_DEPTH_STENCIL_VIEW_DESC dd1{};
    dd1.Format = DXGI_FORMAT_D32_FLOAT;
    dd1.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE1DARRAY;
    dd1.Texture1DArray = {0, 4, 3};
    expect_invalid_dsv("tex1da_dsv_sum_oob", t1d, &dd1);
    dd1.Texture1DArray = {1, 2, ~0u};
    Com<ID3D11DepthStencilView> dsv1a;
    CHECK_HR(L, c.device->CreateDepthStencilView(t1d, &dd1, &dsv1a));
    c.ctx->ClearDepthStencilView(dsv1a, D3D11_CLEAR_DEPTH, 1.0f, 0);
    c.ctx->Flush();
  }

  // 4. Texture2DMS (ArraySize=1) & Texture2DMSArray (ArraySize=4) across SRV, RTV, DSV
  {
    const char *L = "view_bounds_tex2dms";
    D3D11_TEXTURE2D_DESC td{};
    td.Width = 8;
    td.Height = 8;
    td.MipLevels = 2;
    td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    td.SampleDesc.Count = 4;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET;
    Com<ID3D11Texture2D> bad_ms;
    CHECK(L, c.device->CreateTexture2D(&td, nullptr, &bad_ms) == E_INVALIDARG && !bad_ms);

    td.MipLevels = 1;
    Com<ID3D11Texture2D> ms1;
    CHECK_HR(L, c.device->CreateTexture2D(&td, nullptr, &ms1));

    // OOB 2DMSArray on ArraySize=1 MSAA texture (previously bypassed because FirstArraySlice/ArraySize were ignored!)
    D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
    sd.Format = td.Format;
    sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2DMSARRAY;
    sd.Texture2DMSArray = {0, 2};
    expect_invalid_srv("tex2dms_srv_slice_2_gt_1", ms1, &sd);
    sd.Texture2DMSArray = {1, 1};
    expect_invalid_srv("tex2dms_srv_first_oob", ms1, &sd);
    sd.Texture2DMSArray = {1, ~0u};
    expect_invalid_srv("tex2dms_srv_neg1_underflow", ms1, &sd);
    sd.Texture2DMSArray = {0, 0};
    expect_invalid_srv("tex2dms_srv_zero", ms1, &sd);
    sd.Texture2DMSArray = {0xFFFFFFFFu, 1};
    expect_invalid_srv("tex2dms_srv_wraparound", ms1, &sd);
    sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
    sd.Texture2D = {0, 1};
    expect_invalid_srv("tex2dms_srv_non_ms_dim", ms1, &sd);

    D3D11_RENDER_TARGET_VIEW_DESC rd{};
    rd.Format = td.Format;
    rd.ViewDimension = D3D11_RTV_DIMENSION_TEXTURE2DMSARRAY;
    rd.Texture2DMSArray = {0, 2};
    expect_invalid_rtv("tex2dms_rtv_slice_2_gt_1", ms1, &rd);
    rd.Texture2DMSArray = {1, ~0u};
    expect_invalid_rtv("tex2dms_rtv_neg1_underflow", ms1, &rd);

    // Valid 2DMS and 2DMSArray (0, -1 -> 1) on ArraySize=1 MSAA texture, materialized on Metal
    sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2DMSARRAY;
    sd.Texture2DMSArray = {0, ~0u};
    Com<ID3D11ShaderResourceView> ms1_srv;
    CHECK_HR(L, c.device->CreateShaderResourceView(ms1, &sd, &ms1_srv));
    D3D11_SHADER_RESOURCE_VIEW_DESC sd_out{};
    ms1_srv->GetDesc(&sd_out);
    CHECK(L, sd_out.Texture2DMSArray.ArraySize == 1);

    rd.ViewDimension = D3D11_RTV_DIMENSION_TEXTURE2DMSARRAY;
    rd.Texture2DMSArray = {0, ~0u};
    Com<ID3D11RenderTargetView> ms1_rtv;
    CHECK_HR(L, c.device->CreateRenderTargetView(ms1, &rd, &ms1_rtv));
    c.ctx->ClearRenderTargetView(ms1_rtv, clear_rgba);

    // ArraySize=4 MSAA array + DSV MSAA array
    td.ArraySize = 4;
    Com<ID3D11Texture2D> ms4;
    CHECK_HR(L, c.device->CreateTexture2D(&td, nullptr, &ms4));
    sd.Texture2DMSArray = {2, 3};
    expect_invalid_srv("tex2dmsa_srv_sum_oob", ms4, &sd);
    sd.Texture2DMSArray = {2, 0xFFFFFFFEu};
    expect_invalid_srv("tex2dmsa_srv_wraparound", ms4, &sd);
    sd.Texture2DMSArray = {1, ~0u};
    Com<ID3D11ShaderResourceView> ms4_srv;
    CHECK_HR(L, c.device->CreateShaderResourceView(ms4, &sd, &ms4_srv));
    rd.Texture2DMSArray = {2, 3};
    expect_invalid_rtv("tex2dmsa_rtv_sum_oob", ms4, &rd);
    rd.Texture2DMSArray = {1, ~0u};
    Com<ID3D11RenderTargetView> ms4_rtv;
    CHECK_HR(L, c.device->CreateRenderTargetView(ms4, &rd, &ms4_rtv));
    c.ctx->ClearRenderTargetView(ms4_rtv, clear_rgba);

    D3D11_TEXTURE2D_DESC dms = td;
    dms.Format = DXGI_FORMAT_D32_FLOAT;
    dms.BindFlags = D3D11_BIND_DEPTH_STENCIL;
    dms.ArraySize = 1;
    Com<ID3D11Texture2D> dms1;
    CHECK_HR(L, c.device->CreateTexture2D(&dms, nullptr, &dms1));
    D3D11_DEPTH_STENCIL_VIEW_DESC ddd{};
    ddd.Format = DXGI_FORMAT_D32_FLOAT;
    ddd.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2DMSARRAY;
    ddd.Texture2DMSArray = {0, 2};
    expect_invalid_dsv("tex2dms_dsv_slice_2_gt_1", dms1, &ddd);
    ddd.Texture2DMSArray = {0, ~0u};
    Com<ID3D11DepthStencilView> dms1_dsv;
    CHECK_HR(L, c.device->CreateDepthStencilView(dms1, &ddd, &dms1_dsv));
    c.ctx->ClearDepthStencilView(dms1_dsv, D3D11_CLEAR_DEPTH, 1.0f, 0);

    dms.ArraySize = 4;
    Com<ID3D11Texture2D> dms4;
    CHECK_HR(L, c.device->CreateTexture2D(&dms, nullptr, &dms4));
    ddd.Texture2DMSArray = {2, 3};
    expect_invalid_dsv("tex2dmsa_dsv_sum_oob", dms4, &ddd);
    ddd.Texture2DMSArray = {2, 0xFFFFFFFEu};
    expect_invalid_dsv("tex2dmsa_dsv_wraparound", dms4, &ddd);
    ddd.Texture2DMSArray = {1, ~0u};
    Com<ID3D11DepthStencilView> dms4_dsv;
    CHECK_HR(L, c.device->CreateDepthStencilView(dms4, &ddd, &dms4_dsv));
    c.ctx->ClearDepthStencilView(dms4_dsv, D3D11_CLEAR_DEPTH, 1.0f, 0);

    // SampleCount=1 non-MS texture viewed as 2DMS / 2DMSArray (DXMT compat path):
    // must still enforce slice bounds while allowing valid FirstArraySlice=0, ArraySize=1/-1
    D3D11_TEXTURE2D_DESC non_ms = td;
    non_ms.SampleDesc.Count = 1;
    non_ms.ArraySize = 1;
    Com<ID3D11Texture2D> non_ms1;
    CHECK_HR(L, c.device->CreateTexture2D(&non_ms, nullptr, &non_ms1));
    sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2DMSARRAY;
    sd.Texture2DMSArray = {0, 2};
    expect_invalid_srv("non_ms1_srv_2dmsa_oob", non_ms1, &sd);
    sd.Texture2DMSArray = {0, ~0u};
    Com<ID3D11ShaderResourceView> non_ms1_srv;
    CHECK_HR(L, c.device->CreateShaderResourceView(non_ms1, &sd, &non_ms1_srv));
    rd.ViewDimension = D3D11_RTV_DIMENSION_TEXTURE2DMSARRAY;
    rd.Texture2DMSArray = {0, 2};
    expect_invalid_rtv("non_ms1_rtv_2dmsa_oob", non_ms1, &rd);
    rd.Texture2DMSArray = {0, ~0u};
    Com<ID3D11RenderTargetView> non_ms1_rtv;
    CHECK_HR(L, c.device->CreateRenderTargetView(non_ms1, &rd, &non_ms1_rtv));
    c.ctx->ClearRenderTargetView(non_ms1_rtv, clear_rgba);

    c.ctx->Flush();
  }

  // 5. TextureCube & TextureCubeArray (including uint32 * 6 overflow & non-square rejection)
  {
    const char *L = "view_bounds_cube";
    D3D11_TEXTURE2D_DESC td{};
    td.Width = 8;
    td.Height = 4; // non-square cube must fail CreateTexture2D
    td.MipLevels = 1;
    td.ArraySize = 6;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    td.MiscFlags = D3D11_RESOURCE_MISC_TEXTURECUBE;
    Com<ID3D11Texture2D> bad_cube;
    CHECK(L, c.device->CreateTexture2D(&td, nullptr, &bad_cube) == E_INVALIDARG && !bad_cube);

    td.Height = 8;
    td.MipLevels = 3;
    td.ArraySize = 12;
    Com<ID3D11Texture2D> cube;
    CHECK_HR(L, c.device->CreateTexture2D(&td, nullptr, &cube));

    D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
    sd.Format = td.Format;
    sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURECUBE;
    sd.TextureCube = {3, 1};
    expect_invalid_srv("cube_srv_mip_oob", cube, &sd);
    sd.TextureCube = {3, ~0u};
    expect_invalid_srv("cube_srv_mip_neg1_eq", cube, &sd);
    sd.TextureCube = {0, 0};
    expect_invalid_srv("cube_srv_mip_zero", cube, &sd);
    sd.TextureCube = {2, 2};
    expect_invalid_srv("cube_srv_mip_sum_oob", cube, &sd);
    sd.TextureCube = {2, 0xFFFFFFFEu};
    expect_invalid_srv("cube_srv_mip_wraparound", cube, &sd);

    sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURECUBEARRAY;
    sd.TextureCubeArray = {0, 1, 0, 0};
    expect_invalid_srv("cubearr_srv_zero_cubes", cube, &sd);
    sd.TextureCubeArray = {0, 1, 0, 3};
    expect_invalid_srv("cubearr_srv_too_many_cubes", cube, &sd);
    sd.TextureCubeArray = {0, 1, 7, 1};
    expect_invalid_srv("cubearr_srv_face_oob", cube, &sd);
    sd.TextureCubeArray = {0, 1, 7, ~0u};
    expect_invalid_srv("cubearr_srv_face_neg1_zero", cube, &sd);
    // uint32_t multiplication (* 6) and addition wraparound attacks!
    sd.TextureCubeArray = {0, 1, 0, 0x2AAAAAABu}; // * 6 == 2 in uint32!
    expect_invalid_srv("cubearr_srv_mul6_wrap_1", cube, &sd);
    sd.TextureCubeArray = {0, 1, 0, 0x2AAAAAACu}; // * 6 == 8 in uint32!
    expect_invalid_srv("cubearr_srv_mul6_wrap_2", cube, &sd);
    sd.TextureCubeArray = {0, 1, 6, 0x55555555u}; // 6 + (* 6) == 4 in uint32!
    expect_invalid_srv("cubearr_srv_add_mul6_wrap", cube, &sd);
    // Mip OOB on CubeArray
    sd.TextureCubeArray = {3, 1, 0, 1};
    expect_invalid_srv("cubearr_srv_mip_oob", cube, &sd);
    sd.TextureCubeArray = {2, 0xFFFFFFFEu, 0, 1};
    expect_invalid_srv("cubearr_srv_mip_wraparound", cube, &sd);

    // Valid Cube + CubeArray views with -1 expansion, materialized on Metal
    sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURECUBE;
    sd.TextureCube = {1, ~0u};
    Com<ID3D11ShaderResourceView> srv_cube;
    CHECK_HR(L, c.device->CreateShaderResourceView(cube, &sd, &srv_cube));
    D3D11_SHADER_RESOURCE_VIEW_DESC sd_out{};
    srv_cube->GetDesc(&sd_out);
    CHECK(L, sd_out.TextureCube.MipLevels == 2);

    sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURECUBEARRAY;
    sd.TextureCubeArray = {1, ~0u, 6, ~0u};
    Com<ID3D11ShaderResourceView> srv_cubearr;
    CHECK_HR(L, c.device->CreateShaderResourceView(cube, &sd, &srv_cubearr));
    srv_cubearr->GetDesc(&sd_out);
    CHECK(L, sd_out.TextureCubeArray.MipLevels == 2 && sd_out.TextureCubeArray.NumCubes == 1);

    // Bind valid 2DArray SRV to trigger Metal prepareAllocationViews for ALL views on `cube`
    sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2DARRAY;
    sd.Texture2DArray = {0, ~0u, 0, ~0u};
    Com<ID3D11ShaderResourceView> srv_2da;
    CHECK_HR(L, c.device->CreateShaderResourceView(cube, &sd, &srv_2da));
    materialize_srv(srv_2da);
    c.ctx->Flush();
  }

  // 6. Texture3D (8x8x8, MipLevels=4 -> mip depths 8, 4, 2, 1) across SRV, RTV, UAV, DSV
  {
    const char *L = "view_bounds_tex3d";
    D3D11_TEXTURE3D_DESC td3{};
    td3.Width = 8;
    td3.Height = 8;
    td3.Depth = 8;
    td3.MipLevels = 4;
    td3.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    td3.Usage = D3D11_USAGE_DEFAULT;
    td3.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET | D3D11_BIND_UNORDERED_ACCESS;
    Com<ID3D11Texture3D> t3;
    CHECK_HR(L, c.device->CreateTexture3D(&td3, nullptr, &t3));

    D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
    sd.Format = td3.Format;
    sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE3D;
    sd.Texture3D = {4, 1};
    expect_invalid_srv("tex3d_srv_mip_oob", t3, &sd);
    sd.Texture3D = {4, ~0u};
    expect_invalid_srv("tex3d_srv_mip_neg1_eq", t3, &sd);
    sd.Texture3D = {0, 0};
    expect_invalid_srv("tex3d_srv_mip_zero", t3, &sd);
    sd.Texture3D = {2, 3};
    expect_invalid_srv("tex3d_srv_mip_sum_oob", t3, &sd);
    sd.Texture3D = {2, 0xFFFFFFFEu};
    expect_invalid_srv("tex3d_srv_mip_wraparound", t3, &sd);
    sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
    sd.Texture2D = {0, 1};
    expect_invalid_srv("tex3d_srv_wrong_dim_2d", t3, &sd);

    D3D11_RENDER_TARGET_VIEW_DESC rd{};
    rd.Format = td3.Format;
    rd.ViewDimension = D3D11_RTV_DIMENSION_TEXTURE3D;
    rd.Texture3D = {4, 0, 1};
    expect_invalid_rtv("tex3d_rtv_mip_oob", t3, &rd);
    rd.Texture3D = {32, 0, 1};
    expect_invalid_rtv("tex3d_rtv_mip_shift_ub", t3, &rd);
    rd.Texture3D = {0xFFFFFFFFu, 0, 1};
    expect_invalid_rtv("tex3d_rtv_mip_max", t3, &rd);
    rd.Texture3D = {0, 8, 1};
    expect_invalid_rtv("tex3d_rtv_w_oob_mip0", t3, &rd);
    rd.Texture3D = {0, 8, ~0u};
    expect_invalid_rtv("tex3d_rtv_w_neg1_underflow", t3, &rd);
    rd.Texture3D = {0, 0, 9};
    expect_invalid_rtv("tex3d_rtv_wsize_oob_mip0", t3, &rd);
    rd.Texture3D = {0, 0, 0};
    expect_invalid_rtv("tex3d_rtv_wsize_zero", t3, &rd);
    rd.Texture3D = {0, 2, 0xFFFFFFFEu};
    expect_invalid_rtv("tex3d_rtv_w_wraparound", t3, &rd);
    // Mip 1 has depth = 4 (valid at mip 0, OOB at mip 1!)
    rd.Texture3D = {1, 4, 1};
    expect_invalid_rtv("tex3d_rtv_w_oob_mip1", t3, &rd);
    rd.Texture3D = {1, 0, 5};
    expect_invalid_rtv("tex3d_rtv_wsize_oob_mip1", t3, &rd);
    rd.Texture3D = {1, 3, 2};
    expect_invalid_rtv("tex3d_rtv_wsum_oob_mip1", t3, &rd);
    // Mip 3 has depth = 1
    rd.Texture3D = {3, 1, 1};
    expect_invalid_rtv("tex3d_rtv_w_oob_mip3", t3, &rd);
    rd.Texture3D = {3, 0, 2};
    expect_invalid_rtv("tex3d_rtv_wsize_oob_mip3", t3, &rd);

    D3D11_UNORDERED_ACCESS_VIEW_DESC ud{};
    ud.Format = td3.Format;
    ud.ViewDimension = D3D11_UAV_DIMENSION_TEXTURE3D;
    ud.Texture3D = {4, 0, 1};
    expect_invalid_uav("tex3d_uav_mip_oob", t3, &ud);
    ud.Texture3D = {35, 0, 1};
    expect_invalid_uav("tex3d_uav_mip_shift_ub", t3, &ud);
    ud.Texture3D = {1, 0, 5};
    expect_invalid_uav("tex3d_uav_wsize_oob_mip1", t3, &ud);
    ud.Texture3D = {1, 4, ~0u};
    expect_invalid_uav("tex3d_uav_w_neg1_oob_mip1", t3, &ud);
    ud.Texture3D = {0, 2, 0xFFFFFFFEu};
    expect_invalid_uav("tex3d_uav_w_wraparound", t3, &ud);
    ud.Texture3D = {0, 0, 0};
    expect_invalid_uav("tex3d_uav_wsize_zero", t3, &ud);

    // DSV on Texture3D must return E_INVALIDARG
    expect_invalid_dsv("tex3d_dsv_null_desc", t3, nullptr);

    // Valid 3D SRV, RTV (single depth plane & -1 full mip1), UAV (-1 full mip1), materialized on Metal
    sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE3D;
    sd.Texture3D = {1, ~0u};
    Com<ID3D11ShaderResourceView> srv3;
    CHECK_HR(L, c.device->CreateShaderResourceView(t3, &sd, &srv3));
    D3D11_SHADER_RESOURCE_VIEW_DESC sd_out{};
    srv3->GetDesc(&sd_out);
    CHECK(L, sd_out.Texture3D.MipLevels == 3);

    rd.Texture3D = {1, 3, 1}; // last depth slice of mip 1 (depth=4)
    Com<ID3D11RenderTargetView> rtv3_plane;
    CHECK_HR(L, c.device->CreateRenderTargetView(t3, &rd, &rtv3_plane));
    c.ctx->ClearRenderTargetView(rtv3_plane, clear_rgba);

    rd.Texture3D = {1, 0, ~0u};
    Com<ID3D11RenderTargetView> rtv3_all;
    CHECK_HR(L, c.device->CreateRenderTargetView(t3, &rd, &rtv3_all));
    D3D11_RENDER_TARGET_VIEW_DESC rd_out{};
    rtv3_all->GetDesc(&rd_out);
    CHECK(L, rd_out.Texture3D.WSize == 4);
    c.ctx->ClearRenderTargetView(rtv3_all, clear_rgba);

    ud.Texture3D = {1, 0, ~0u};
    Com<ID3D11UnorderedAccessView> uav3_all;
    CHECK_HR(L, c.device->CreateUnorderedAccessView(t3, &ud, &uav3_all));
    D3D11_UNORDERED_ACCESS_VIEW_DESC ud_out{};
    uav3_all->GetDesc(&ud_out);
    CHECK(L, ud_out.Texture3D.WSize == 4);
    c.ctx->ClearUnorderedAccessViewUint(uav3_all, clear_uint);
    c.ctx->Flush();

    // 3D texture with Depth > max(Width, Height) and MipLevels=0 computes full mip count including Depth
    D3D11_TEXTURE3D_DESC td3_deep = td3;
    td3_deep.Width = 2;
    td3_deep.Height = 2;
    td3_deep.Depth = 8;
    td3_deep.MipLevels = 0;
    Com<ID3D11Texture3D> t3_deep;
    CHECK_HR(L, c.device->CreateTexture3D(&td3_deep, nullptr, &t3_deep));
    D3D11_TEXTURE3D_DESC td3_out{};
    t3_deep->GetDesc(&td3_out);
    CHECK(L, td3_out.MipLevels == 4);
  }

  // 7. Dynamic linear textures (1D & 2D, USAGE_DYNAMIC, MipLevels=1, ArraySize=1)
  {
    const char *L = "view_bounds_dyn_linear";
    D3D11_TEXTURE2D_DESC td{};
    td.Width = 16;
    td.Height = 16;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DYNAMIC;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    td.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    Com<ID3D11Texture2D> d2;
    CHECK_HR(L, c.device->CreateTexture2D(&td, nullptr, &d2));

    D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
    sd.Format = td.Format;
    sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
    sd.Texture2D = {1, 1};
    expect_invalid_srv("dyn2d_srv_mip_oob", d2, &sd);
    sd.Texture2D = {1, ~0u};
    expect_invalid_srv("dyn2d_srv_mip_neg1_oob", d2, &sd);
    sd.Texture2D = {0, 2};
    expect_invalid_srv("dyn2d_srv_miplevels_oob", d2, &sd);
    sd.Texture2D = {0, 0};
    expect_invalid_srv("dyn2d_srv_miplevels_zero", d2, &sd);
    sd.Texture2D = {0xFFFFFFFFu, 1};
    expect_invalid_srv("dyn2d_srv_mip_wrap", d2, &sd);
    sd.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
    sd.Texture2D = {0, 1};
    expect_invalid_srv("dyn2d_srv_fmt_mismatch", d2, &sd);
    sd.Format = td.Format;
    sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE1D;
    sd.Texture1D = {0, 1};
    expect_invalid_srv("dyn2d_srv_wrong_dim", d2, &sd);

    sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
    sd.Texture2D = {0, ~0u};
    CHECK(L, c.device->CreateShaderResourceView(d2, &sd, nullptr) == S_FALSE);
    Com<ID3D11ShaderResourceView> d2_srv;
    CHECK_HR(L, c.device->CreateShaderResourceView(d2, &sd, &d2_srv));
    materialize_srv(d2_srv);

    D3D11_TEXTURE1D_DESC td1{};
    td1.Width = 16;
    td1.MipLevels = 1;
    td1.ArraySize = 1;
    td1.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    td1.Usage = D3D11_USAGE_DYNAMIC;
    td1.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    td1.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    Com<ID3D11Texture1D> d1;
    CHECK_HR(L, c.device->CreateTexture1D(&td1, nullptr, &d1));
    sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE1D;
    sd.Texture1D = {1, ~0u};
    expect_invalid_srv("dyn1d_srv_mip_neg1_oob", d1, &sd);
    sd.Texture1D = {0, ~0u};
    CHECK(L, c.device->CreateShaderResourceView(d1, &sd, nullptr) == S_FALSE);
    Com<ID3D11ShaderResourceView> d1_srv;
    CHECK_HR(L, c.device->CreateShaderResourceView(d1, &sd, &d1_srv));

    // Non-linear DynamicTexture (ArraySize=2, MipLevels=3) -> exercises DynamicTexture::CreateShaderResourceView
    D3D11_TEXTURE2D_DESC d2a_desc = td;
    d2a_desc.MipLevels = 3;
    d2a_desc.ArraySize = 2;
    Com<ID3D11Texture2D> d2a;
    CHECK_HR(L, c.device->CreateTexture2D(&d2a_desc, nullptr, &d2a));
    sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2DARRAY;
    sd.Texture2DArray = {0, 1, 0, 3};
    expect_invalid_srv("dyn2da_srv_slice_oob", d2a, &sd);
    sd.Texture2DArray = {2, 2, 0, 1};
    expect_invalid_srv("dyn2da_srv_mip_oob", d2a, &sd);
    sd.Texture2DArray = {1, ~0u, 1, ~0u};
    Com<ID3D11ShaderResourceView> d2a_srv;
    CHECK_HR(L, c.device->CreateShaderResourceView(d2a, &sd, &d2a_srv));
    materialize_srv(d2a_srv);

    c.ctx->Flush();
  }

  // 8. Buffer SRV & UAV (Typed, Structured, Raw) bounds, wraparound, flags, BindFlags
  {
    const char *L = "view_bounds_buffer";

    // Typed buffer (64 bytes = 16 R32_FLOAT elements)
    D3D11_BUFFER_DESC bd{};
    bd.ByteWidth = 64;
    bd.Usage = D3D11_USAGE_DEFAULT;
    bd.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
    Com<ID3D11Buffer> tbuf;
    CHECK_HR(L, c.device->CreateBuffer(&bd, nullptr, &tbuf));

    D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
    sd.Format = DXGI_FORMAT_R32_FLOAT;
    sd.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
    sd.Buffer.FirstElement = 0;
    sd.Buffer.NumElements = 0;
    expect_invalid_srv("buf_typed_srv_zero", tbuf, &sd);
    sd.Buffer.FirstElement = 16;
    sd.Buffer.NumElements = 1;
    expect_invalid_srv("buf_typed_srv_first_oob", tbuf, &sd);
    sd.Buffer.FirstElement = 10;
    sd.Buffer.NumElements = 7;
    expect_invalid_srv("buf_typed_srv_sum_oob", tbuf, &sd);
    sd.Buffer.FirstElement = 2;
    sd.Buffer.NumElements = 0xFFFFFFFEu;
    expect_invalid_srv("buf_typed_srv_add_wrap", tbuf, &sd);
    sd.Buffer.FirstElement = 0x40000000u; // * 4 == 0 in uint32!
    sd.Buffer.NumElements = 1;
    expect_invalid_srv("buf_typed_srv_mul_wrap", tbuf, &sd);
    sd.Format = DXGI_FORMAT_R32_TYPELESS;
    sd.Buffer.FirstElement = 0;
    sd.Buffer.NumElements = 16;
    expect_invalid_srv("buf_typed_srv_typeless", tbuf, &sd);
    sd.Format = DXGI_FORMAT_R32_FLOAT;
    sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
    expect_invalid_srv("buf_typed_srv_wrong_dim", tbuf, &sd);
    sd.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
    sd.Buffer.FirstElement = 4;
    sd.Buffer.NumElements = 12;
    CHECK(L, c.device->CreateShaderResourceView(tbuf, &sd, nullptr) == S_FALSE);
    Com<ID3D11ShaderResourceView> tbuf_srv;
    CHECK_HR(L, c.device->CreateShaderResourceView(tbuf, &sd, &tbuf_srv));

    D3D11_UNORDERED_ACCESS_VIEW_DESC ud{};
    ud.Format = DXGI_FORMAT_R32_FLOAT;
    ud.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
    ud.Buffer = {0, 0, 0};
    expect_invalid_uav("buf_typed_uav_zero", tbuf, &ud);
    ud.Buffer = {10, 7, 0};
    expect_invalid_uav("buf_typed_uav_sum_oob", tbuf, &ud);
    ud.Buffer = {2, 0xFFFFFFFEu, 0};
    expect_invalid_uav("buf_typed_uav_wrap", tbuf, &ud);
    ud.Buffer = {0, 4, D3D11_BUFFER_UAV_FLAG_APPEND};
    expect_invalid_uav("buf_typed_uav_append_disallowed", tbuf, &ud);
    ud.Buffer = {4, 12, 0};
    Com<ID3D11UnorderedAccessView> tbuf_uav;
    CHECK_HR(L, c.device->CreateUnorderedAccessView(tbuf, &ud, &tbuf_uav));

    // Buffer without BIND_UNORDERED_ACCESS must reject UAV
    D3D11_BUFFER_DESC bd_srv_only = bd;
    bd_srv_only.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    Com<ID3D11Buffer> srv_only_buf;
    CHECK_HR(L, c.device->CreateBuffer(&bd_srv_only, nullptr, &srv_only_buf));
    expect_invalid_uav("buf_uav_missing_bind_flag", srv_only_buf, &ud);

    // Structured buffer (64 bytes, stride=16 -> 4 elements)
    D3D11_BUFFER_DESC sbd = bd;
    sbd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
    sbd.StructureByteStride = 16;
    Com<ID3D11Buffer> sbuf;
    CHECK_HR(L, c.device->CreateBuffer(&sbd, nullptr, &sbuf));

    sd.Format = DXGI_FORMAT_UNKNOWN;
    sd.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
    sd.Buffer.FirstElement = 0;
    sd.Buffer.NumElements = 0;
    expect_invalid_srv("buf_struct_srv_zero", sbuf, &sd);
    sd.Buffer.FirstElement = 2;
    sd.Buffer.NumElements = 3;
    expect_invalid_srv("buf_struct_srv_sum_oob", sbuf, &sd);
    sd.Buffer.FirstElement = 1;
    sd.Buffer.NumElements = 0xFFFFFFFFu;
    expect_invalid_srv("buf_struct_srv_wrap", sbuf, &sd);
    sd.ViewDimension = D3D11_SRV_DIMENSION_BUFFEREX;
    sd.BufferEx = {0, 4, D3D11_BUFFEREX_SRV_FLAG_RAW};
    expect_invalid_srv("buf_struct_srv_raw_flag", sbuf, &sd);
    sd.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
    sd.Buffer.FirstElement = 1;
    sd.Buffer.NumElements = 3;
    Com<ID3D11ShaderResourceView> sbuf_srv;
    CHECK_HR(L, c.device->CreateShaderResourceView(sbuf, &sd, &sbuf_srv));

    ud.Format = DXGI_FORMAT_UNKNOWN;
    ud.Buffer = {0, 4, D3D11_BUFFER_UAV_FLAG_APPEND | D3D11_BUFFER_UAV_FLAG_COUNTER};
    expect_invalid_uav("buf_struct_uav_append_and_counter", sbuf, &ud);
    ud.Buffer = {2, 3, 0};
    expect_invalid_uav("buf_struct_uav_sum_oob", sbuf, &ud);
    ud.Buffer = {1, 3, D3D11_BUFFER_UAV_FLAG_COUNTER};
    Com<ID3D11UnorderedAccessView> sbuf_uav;
    CHECK_HR(L, c.device->CreateUnorderedAccessView(sbuf, &ud, &sbuf_uav));

    // Structured buffer with StructureByteStride == 0 must fail cleanly without divide-by-zero
    D3D11_BUFFER_DESC sbd_zero = sbd;
    sbd_zero.StructureByteStride = 0;
    Com<ID3D11Buffer> sbuf_zero;
    if (SUCCEEDED(c.device->CreateBuffer(&sbd_zero, nullptr, &sbuf_zero)) && sbuf_zero) {
      expect_invalid_srv("buf_struct_zero_stride_null_desc", sbuf_zero, nullptr);
      expect_invalid_uav("buf_struct_zero_stride_uav_null_desc", sbuf_zero, nullptr);
      sd.Format = DXGI_FORMAT_UNKNOWN;
      sd.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
      sd.Buffer.FirstElement = 0;
      sd.Buffer.NumElements = 1;
      expect_invalid_srv("buf_struct_zero_stride_explicit", sbuf_zero, &sd);
    }

    // Raw buffer (64 bytes = 16 uint32 elements)
    D3D11_BUFFER_DESC rbd = bd;
    rbd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS;
    Com<ID3D11Buffer> rbuf;
    CHECK_HR(L, c.device->CreateBuffer(&rbd, nullptr, &rbuf));

    sd.Format = DXGI_FORMAT_R32_TYPELESS;
    sd.ViewDimension = D3D11_SRV_DIMENSION_BUFFEREX;
    sd.BufferEx = {0, 0, D3D11_BUFFEREX_SRV_FLAG_RAW};
    expect_invalid_srv("buf_raw_srv_zero", rbuf, &sd);
    sd.BufferEx = {10, 7, D3D11_BUFFEREX_SRV_FLAG_RAW};
    expect_invalid_srv("buf_raw_srv_sum_oob", rbuf, &sd);
    sd.BufferEx = {1, 0xFFFFFFFFu, D3D11_BUFFEREX_SRV_FLAG_RAW};
    expect_invalid_srv("buf_raw_srv_wrap", rbuf, &sd);
    sd.BufferEx = {4, 12, D3D11_BUFFEREX_SRV_FLAG_RAW};
    Com<ID3D11ShaderResourceView> rbuf_srv;
    CHECK_HR(L, c.device->CreateShaderResourceView(rbuf, &sd, &rbuf_srv));

    ud.Format = DXGI_FORMAT_R32_TYPELESS;
    ud.Buffer = {10, 7, D3D11_BUFFER_UAV_FLAG_RAW};
    expect_invalid_uav("buf_raw_uav_sum_oob", rbuf, &ud);
    ud.Buffer = {0, 4, D3D11_BUFFER_UAV_FLAG_RAW | D3D11_BUFFER_UAV_FLAG_COUNTER};
    expect_invalid_uav("buf_raw_uav_counter_disallowed", rbuf, &ud);
    ud.Buffer = {4, 12, D3D11_BUFFER_UAV_FLAG_RAW};
    Com<ID3D11UnorderedAccessView> rbuf_uav;
    CHECK_HR(L, c.device->CreateUnorderedAccessView(rbuf, &ud, &rbuf_uav));
  }

  // 9. Typeless + depth-stencil valid non-regression & staging ppView==nullptr validation
  {
    const char *L = "view_bounds_typeless_and_staging";
    D3D11_TEXTURE2D_DESC td{};
    td.Width = 8;
    td.Height = 8;
    td.MipLevels = 2;
    td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R32_TYPELESS;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_DEPTH_STENCIL | D3D11_BIND_SHADER_RESOURCE;
    Com<ID3D11Texture2D> d32t;
    CHECK_HR(L, c.device->CreateTexture2D(&td, nullptr, &d32t));

    D3D11_DEPTH_STENCIL_VIEW_DESC dsvd{};
    dsvd.Format = DXGI_FORMAT_D32_FLOAT;
    dsvd.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2D;
    dsvd.Texture2D.MipSlice = 0;
    Com<ID3D11DepthStencilView> d32_dsv;
    CHECK_HR(L, c.device->CreateDepthStencilView(d32t, &dsvd, &d32_dsv));

    D3D11_SHADER_RESOURCE_VIEW_DESC srvd{};
    srvd.Format = DXGI_FORMAT_R32_FLOAT;
    srvd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
    srvd.Texture2D = {0, ~0u};
    Com<ID3D11ShaderResourceView> d32_srv;
    CHECK_HR(L, c.device->CreateShaderResourceView(d32t, &srvd, &d32_srv));

    // Wrong DSV format on R32_TYPELESS (D24_UNORM_S8_UINT != Depth32Float) must fail cleanly
    dsvd.Format = DXGI_FORMAT_D24_UNORM_S8_UINT;
    expect_invalid_dsv("r32_typeless_wrong_dsv_fmt", d32t, &dsvd);

    c.ctx->ClearDepthStencilView(d32_dsv, D3D11_CLEAR_DEPTH, 1.0f, 0);
    materialize_srv(d32_srv);

    // R24G8_TYPELESS -> D24_UNORM_S8_UINT DSV + R24_UNORM_X8_TYPELESS depth SRV + X24_TYPELESS_G8_UINT stencil SRV
    td.Format = DXGI_FORMAT_R24G8_TYPELESS;
    Com<ID3D11Texture2D> d24t;
    CHECK_HR(L, c.device->CreateTexture2D(&td, nullptr, &d24t));
    dsvd.Format = DXGI_FORMAT_D24_UNORM_S8_UINT;
    Com<ID3D11DepthStencilView> d24_dsv;
    CHECK_HR(L, c.device->CreateDepthStencilView(d24t, &dsvd, &d24_dsv));
    srvd.Format = DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
    Com<ID3D11ShaderResourceView> d24_dsrv;
    CHECK_HR(L, c.device->CreateShaderResourceView(d24t, &srvd, &d24_dsrv));
    srvd.Format = DXGI_FORMAT_X24_TYPELESS_G8_UINT;
    Com<ID3D11ShaderResourceView> d24_ssrv;
    CHECK_HR(L, c.device->CreateShaderResourceView(d24t, &srvd, &d24_ssrv));
    c.ctx->ClearDepthStencilView(d24_dsv, D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, 1.0f, 0);
    materialize_srv(d24_dsrv);

    // R32G8X24_TYPELESS -> D32_FLOAT_S8X24_UINT DSV + R32_FLOAT_X8X24_TYPELESS depth SRV + X32_TYPELESS_G8X24_UINT stencil SRV
    td.Format = DXGI_FORMAT_R32G8X24_TYPELESS;
    Com<ID3D11Texture2D> d32s8t;
    CHECK_HR(L, c.device->CreateTexture2D(&td, nullptr, &d32s8t));
    dsvd.Format = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
    Com<ID3D11DepthStencilView> d32s8_dsv;
    CHECK_HR(L, c.device->CreateDepthStencilView(d32s8t, &dsvd, &d32s8_dsv));
    srvd.Format = DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
    Com<ID3D11ShaderResourceView> d32s8_dsrv;
    CHECK_HR(L, c.device->CreateShaderResourceView(d32s8t, &srvd, &d32s8_dsrv));
    srvd.Format = DXGI_FORMAT_X32_TYPELESS_G8X24_UINT;
    Com<ID3D11ShaderResourceView> d32s8_ssrv;
    CHECK_HR(L, c.device->CreateShaderResourceView(d32s8t, &srvd, &d32s8_ssrv));
    c.ctx->ClearDepthStencilView(d32s8_dsv, D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, 1.0f, 0);
    materialize_srv(d32s8_dsrv);

    // R8G8B8A8_TYPELESS -> sRGB RTV + UNORM SRV + UINT UAV
    td.Format = DXGI_FORMAT_R8G8B8A8_TYPELESS;
    td.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
    Com<ID3D11Texture2D> rgba_t;
    CHECK_HR(L, c.device->CreateTexture2D(&td, nullptr, &rgba_t));
    D3D11_RENDER_TARGET_VIEW_DESC rtvd{};
    rtvd.Format = DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
    rtvd.ViewDimension = D3D11_RTV_DIMENSION_TEXTURE2D;
    Com<ID3D11RenderTargetView> rgba_rtv;
    CHECK_HR(L, c.device->CreateRenderTargetView(rgba_t, &rtvd, &rgba_rtv));
    srvd.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    Com<ID3D11ShaderResourceView> rgba_srv;
    CHECK_HR(L, c.device->CreateShaderResourceView(rgba_t, &srvd, &rgba_srv));
    D3D11_UNORDERED_ACCESS_VIEW_DESC uavd{};
    uavd.Format = DXGI_FORMAT_R8G8B8A8_UINT;
    uavd.ViewDimension = D3D11_UAV_DIMENSION_TEXTURE2D;
    Com<ID3D11UnorderedAccessView> rgba_uav;
    CHECK_HR(L, c.device->CreateUnorderedAccessView(rgba_t, &uavd, &rgba_uav));
    c.ctx->ClearRenderTargetView(rgba_rtv, clear_rgba);
    c.ctx->ClearUnorderedAccessViewUint(rgba_uav, clear_uint);
    materialize_srv(rgba_srv);

    // Staging resource must return E_INVALIDARG even when ppView == nullptr
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    td.Usage = D3D11_USAGE_STAGING;
    td.BindFlags = 0;
    td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    Com<ID3D11Texture2D> stg;
    CHECK_HR(L, c.device->CreateTexture2D(&td, nullptr, &stg));
    CHECK(L, c.device->CreateShaderResourceView(stg, nullptr, nullptr) == E_INVALIDARG);
    CHECK(L, c.device->CreateRenderTargetView(stg, nullptr, nullptr) == E_INVALIDARG);
    CHECK(L, c.device->CreateDepthStencilView(stg, nullptr, nullptr) == E_INVALIDARG);
    CHECK(L, c.device->CreateUnorderedAccessView(stg, nullptr, nullptr) == E_INVALIDARG);

    c.ctx->Flush();
  }

  // 10. Adversarial format-family, pure-typeless, sRGB/depth/BC UAV, depth-SRV, and BindFlags gates
  {
    const char *L = "view_bounds_format_and_bind";

    // 10a. Typeless texture cross-bitwidth / cross-family / pure-typeless view rejection
    D3D11_TEXTURE2D_DESC td{};
    td.Width = 8;
    td.Height = 8;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R8G8B8A8_TYPELESS;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET | D3D11_BIND_UNORDERED_ACCESS;
    Com<ID3D11Texture2D> rgba_tl;
    CHECK_HR(L, c.device->CreateTexture2D(&td, nullptr, &rgba_tl));

    // Pure typeless nullptr / explicit views must all return E_INVALIDARG
    expect_invalid_srv("typeless_srv_null_desc", rgba_tl, nullptr);
    expect_invalid_rtv("typeless_rtv_null_desc", rgba_tl, nullptr);
    expect_invalid_uav("typeless_uav_null_desc", rgba_tl, nullptr);

    D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
    sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
    sd.Texture2D = {0, 1};
    sd.Format = DXGI_FORMAT_R8G8B8A8_TYPELESS;
    expect_invalid_srv("typeless_srv_explicit_typeless", rgba_tl, &sd);
    sd.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
    expect_invalid_srv("typeless_srv_cross_bitwidth", rgba_tl, &sd);
    sd.Format = DXGI_FORMAT_R32_FLOAT;
    expect_invalid_srv("typeless_srv_cross_family_same_bpp", rgba_tl, &sd);

    // Cross-bitwidth RTV on R8G8B8A8_TYPELESS (reproduced Metal SIGABRT before P0-1 fix!)
    D3D11_RENDER_TARGET_VIEW_DESC rd{};
    rd.ViewDimension = D3D11_RTV_DIMENSION_TEXTURE2D;
    rd.Format = DXGI_FORMAT_R8G8B8A8_TYPELESS;
    expect_invalid_rtv("typeless_rtv_explicit_typeless", rgba_tl, &rd);
    rd.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
    expect_invalid_rtv("typeless_rtv_cross_bitwidth", rgba_tl, &rd);
    rd.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    expect_invalid_rtv("typeless_rtv_cross_family", rgba_tl, &rd);

    // UAV with pure typeless, cross-bitwidth, or sRGB must fail
    D3D11_UNORDERED_ACCESS_VIEW_DESC ud{};
    ud.ViewDimension = D3D11_UAV_DIMENSION_TEXTURE2D;
    ud.Format = DXGI_FORMAT_R8G8B8A8_TYPELESS;
    expect_invalid_uav("typeless_uav_explicit_typeless", rgba_tl, &ud);
    ud.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
    expect_invalid_uav("typeless_uav_cross_bitwidth", rgba_tl, &ud);
    ud.Format = DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
    expect_invalid_uav("typeless_uav_srgb_disallowed", rgba_tl, &ud);

    // D3D11.1+ 32-bit typeless -> R32_UINT UAV format casting (e.g. R16G16_TYPELESS / R8G8B8A8_TYPELESS)
    {
      ud.Format = DXGI_FORMAT_R32_UINT;
      Com<ID3D11UnorderedAccessView> rgba_tl_r32u_uav;
      CHECK_HR(L, c.device->CreateUnorderedAccessView(rgba_tl, &ud, &rgba_tl_r32u_uav));
      const UINT clear_u[4] = {0x12345678u, 0, 0, 0};
      c.ctx->ClearUnorderedAccessViewUint(rgba_tl_r32u_uav, clear_u);

      D3D11_TEXTURE2D_DESC rg16_td = td;
      rg16_td.Format = DXGI_FORMAT_R16G16_TYPELESS;
      Com<ID3D11Texture2D> rg16_tl;
      CHECK_HR(L, c.device->CreateTexture2D(&rg16_td, nullptr, &rg16_tl));
      ud.Format = DXGI_FORMAT_R32G32_UINT;
      expect_invalid_uav("rg16_typeless_uav_cross_bitwidth_r32g32", rg16_tl, &ud);
      ud.Format = DXGI_FORMAT_R32_UINT;
      Com<ID3D11UnorderedAccessView> rg16_r32u_uav;
      CHECK_HR(L, c.device->CreateUnorderedAccessView(rg16_tl, &ud, &rg16_r32u_uav));
      c.ctx->ClearUnorderedAccessViewUint(rg16_r32u_uav, clear_u);
      D3D11_SHADER_RESOURCE_VIEW_DESC rg16_sd{};
      rg16_sd.Format = DXGI_FORMAT_R16G16_UINT;
      rg16_sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
      rg16_sd.Texture2D = {0, 1};
      Com<ID3D11ShaderResourceView> rg16_srv;
      CHECK_HR(L, c.device->CreateShaderResourceView(rg16_tl, &rg16_sd, &rg16_srv));
      materialize_srv(rg16_srv);
    }

    // Materialize a valid RTV on rgba_tl to prove no poisoned Metal views exist
    rd.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    Com<ID3D11RenderTargetView> rgba_tl_rtv;
    CHECK_HR(L, c.device->CreateRenderTargetView(rgba_tl, &rd, &rgba_tl_rtv));
    c.ctx->ClearRenderTargetView(rgba_tl_rtv, clear_rgba);

    // 10b. Non-typeless texture WITH BIND_UNORDERED_ACCESS (has PixelFormatView for UAV clear)
    // must STILL reject mismatched view formats (reproduced Metal SIGABRT before P0-1 fix!)
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    Com<ID3D11Texture2D> rgba_uav_tex;
    CHECK_HR(L, c.device->CreateTexture2D(&td, nullptr, &rgba_uav_tex));
    rd.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
    expect_invalid_rtv("non_typeless_uav_tex_rtv_16b", rgba_uav_tex, &rd);
    rd.Format = DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
    expect_invalid_rtv("non_typeless_uav_tex_rtv_srgb", rgba_uav_tex, &rd);
    ud.Format = DXGI_FORMAT_R8G8B8A8_UINT;
    expect_invalid_uav("non_typeless_uav_tex_uav_uint", rgba_uav_tex, &ud);
    sd.Format = DXGI_FORMAT_R8G8B8A8_UINT;
    expect_invalid_srv("non_typeless_uav_tex_srv_uint", rgba_uav_tex, &sd);
    rd.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    Com<ID3D11RenderTargetView> ok_rtv;
    CHECK_HR(L, c.device->CreateRenderTargetView(rgba_uav_tex, &rd, &ok_rtv));
    c.ctx->ClearRenderTargetView(ok_rtv, clear_rgba);

    // 10c. Depth-stencil typeless SRV/DSV/UAV validation (before FixDepthStencilFormat!)
    td.Format = DXGI_FORMAT_R32_TYPELESS;
    td.BindFlags = D3D11_BIND_DEPTH_STENCIL | D3D11_BIND_SHADER_RESOURCE;
    Com<ID3D11Texture2D> d32_tl;
    CHECK_HR(L, c.device->CreateTexture2D(&td, nullptr, &d32_tl));
    expect_invalid_dsv("d32_typeless_dsv_null_desc", d32_tl, nullptr);
    sd.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    expect_invalid_srv("d32_typeless_srv_rgba8", d32_tl, &sd);
    sd.Format = DXGI_FORMAT_R32_UINT;
    expect_invalid_srv("d32_typeless_srv_r32_uint", d32_tl, &sd);
    sd.Format = DXGI_FORMAT_D32_FLOAT;
    expect_invalid_srv("d32_typeless_srv_d32_disallowed", d32_tl, &sd);
    sd.Format = DXGI_FORMAT_R32_FLOAT;
    Com<ID3D11ShaderResourceView> d32_ok_srv;
    CHECK_HR(L, c.device->CreateShaderResourceView(d32_tl, &sd, &d32_ok_srv));
    materialize_srv(d32_ok_srv);

    td.Format = DXGI_FORMAT_R16_TYPELESS;
    Com<ID3D11Texture2D> d16_tl;
    CHECK_HR(L, c.device->CreateTexture2D(&td, nullptr, &d16_tl));
    sd.Format = DXGI_FORMAT_R8G8_UNORM;
    expect_invalid_srv("d16_typeless_srv_rg8", d16_tl, &sd);
    sd.Format = DXGI_FORMAT_R16_UINT;
    expect_invalid_srv("d16_typeless_srv_r16_uint", d16_tl, &sd);
    sd.Format = DXGI_FORMAT_D16_UNORM;
    expect_invalid_srv("d16_typeless_srv_d16_disallowed", d16_tl, &sd);
    sd.Format = DXGI_FORMAT_R16_UNORM;
    Com<ID3D11ShaderResourceView> d16_ok_srv;
    CHECK_HR(L, c.device->CreateShaderResourceView(d16_tl, &sd, &d16_ok_srv));
    D3D11_DEPTH_STENCIL_VIEW_DESC dsvd16{};
    dsvd16.Format = DXGI_FORMAT_D16_UNORM;
    dsvd16.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2D;
    Com<ID3D11DepthStencilView> d16_ok_dsv;
    CHECK_HR(L, c.device->CreateDepthStencilView(d16_tl, &dsvd16, &d16_ok_dsv));
    c.ctx->ClearDepthStencilView(d16_ok_dsv, D3D11_CLEAR_DEPTH, 1.0f, 0);
    materialize_srv(d16_ok_srv);

    td.Format = DXGI_FORMAT_R24G8_TYPELESS;
    Com<ID3D11Texture2D> d24_tl;
    CHECK_HR(L, c.device->CreateTexture2D(&td, nullptr, &d24_tl));
    expect_invalid_dsv("d24_typeless_dsv_null_desc", d24_tl, nullptr);
    sd.Format = DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
    expect_invalid_srv("d24_typeless_srv_wrong_ds_family", d24_tl, &sd);

    // 10d. BC1_TYPELESS cross-family rejection (both native BC & DXMT_FORCE_BC_EMULATION=1)
    td.Format = DXGI_FORMAT_BC1_TYPELESS;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    Com<ID3D11Texture2D> bc1_tl;
    CHECK_HR(L, c.device->CreateTexture2D(&td, nullptr, &bc1_tl));
    expect_invalid_srv("bc1_typeless_srv_null_desc", bc1_tl, nullptr);
    sd.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    expect_invalid_srv("bc1_typeless_srv_rgba8", bc1_tl, &sd);
    sd.Format = DXGI_FORMAT_BC3_UNORM;
    expect_invalid_srv("bc1_typeless_srv_bc3", bc1_tl, &sd);
    sd.Format = DXGI_FORMAT_BC1_UNORM;
    Com<ID3D11ShaderResourceView> bc1_ok_srv;
    CHECK_HR(L, c.device->CreateShaderResourceView(bc1_tl, &sd, &bc1_ok_srv));
    materialize_srv(bc1_ok_srv);

    // 10e. DynamicLinearTexture typeless cross-bitwidth / pure-typeless rejection
    D3D11_TEXTURE2D_DESC dtl{};
    dtl.Width = 8;
    dtl.Height = 8;
    dtl.MipLevels = 1;
    dtl.ArraySize = 1;
    dtl.Format = DXGI_FORMAT_R8G8B8A8_TYPELESS;
    dtl.SampleDesc.Count = 1;
    dtl.Usage = D3D11_USAGE_DYNAMIC;
    dtl.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    dtl.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    Com<ID3D11Texture2D> dyn_tl;
    CHECK_HR(L, c.device->CreateTexture2D(&dtl, nullptr, &dyn_tl));
    expect_invalid_srv("dyn_typeless_srv_null_desc", dyn_tl, nullptr);
    sd.Format = DXGI_FORMAT_R8G8B8A8_TYPELESS;
    expect_invalid_srv("dyn_typeless_srv_explicit_typeless", dyn_tl, &sd);
    sd.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
    expect_invalid_srv("dyn_typeless_srv_16b", dyn_tl, &sd);
    sd.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    Com<ID3D11ShaderResourceView> dyn_tl_ok;
    CHECK_HR(L, c.device->CreateShaderResourceView(dyn_tl, &sd, &dyn_tl_ok));
    materialize_srv(dyn_tl_ok);

    // 10f. Buffer SRV & DynamicTexture SRV require D3D11_BIND_SHADER_RESOURCE;
    // UAV rejects depth / BC / emulated RGB32 formats
    D3D11_BUFFER_DESC vbd_only{};
    vbd_only.ByteWidth = 64;
    vbd_only.Usage = D3D11_USAGE_DEFAULT;
    vbd_only.BindFlags = D3D11_BIND_VERTEX_BUFFER;
    Com<ID3D11Buffer> vb_only;
    CHECK_HR(L, c.device->CreateBuffer(&vbd_only, nullptr, &vb_only));
    D3D11_SHADER_RESOURCE_VIEW_DESC bsd{};
    bsd.Format = DXGI_FORMAT_R32_FLOAT;
    bsd.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
    bsd.Buffer.FirstElement = 0;
    bsd.Buffer.NumElements = 16;
    expect_invalid_srv("buf_srv_missing_bind_flag", vb_only, &bsd);

    {
      D3D11_TEXTURE2D_DESC dyn_no_srv = dtl;
      dyn_no_srv.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
      dyn_no_srv.BindFlags = 0;
      Com<ID3D11Texture2D> d_nosrv;
      if (SUCCEEDED(c.device->CreateTexture2D(&dyn_no_srv, nullptr, &d_nosrv)) && d_nosrv) {
        expect_invalid_srv("dyn_linear_srv_missing_bind_flag", d_nosrv, nullptr);
      }
      dyn_no_srv.ArraySize = 2;
      Com<ID3D11Texture2D> d_nosrv_arr;
      if (SUCCEEDED(c.device->CreateTexture2D(&dyn_no_srv, nullptr, &d_nosrv_arr)) && d_nosrv_arr) {
        expect_invalid_srv("dyn_tex_srv_missing_bind_flag", d_nosrv_arr, nullptr);
      }
    }

    for (DXGI_FORMAT bad_uav_fmt : {DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_BC1_UNORM, DXGI_FORMAT_R32G32B32_FLOAT}) {
      D3D11_TEXTURE2D_DESC utd = td;
      utd.Format = bad_uav_fmt;
      utd.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
      Com<ID3D11Texture2D> utex;
      if (SUCCEEDED(c.device->CreateTexture2D(&utd, nullptr, &utex)) && utex) {
        expect_invalid_uav("tex_uav_disallowed_format", utex, nullptr);
      }
    }

    // 10g. RT-only DeviceTexture (no D3D11_BIND_SHADER_RESOURCE) must remain SRV-readable
    // for Triton's tritonDxgiBltStretch on DXGI BIND_PRESENT swapchain backbuffers
    D3D11_TEXTURE2D_DESC rto{};
    rto.Width = 8;
    rto.Height = 8;
    rto.MipLevels = 1;
    rto.ArraySize = 1;
    rto.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    rto.SampleDesc.Count = 1;
    rto.Usage = D3D11_USAGE_DEFAULT;
    rto.BindFlags = D3D11_BIND_RENDER_TARGET;
    Com<ID3D11Texture2D> rt_only_tex;
    CHECK_HR(L, c.device->CreateTexture2D(&rto, nullptr, &rt_only_tex));
    Com<ID3D11ShaderResourceView> rt_only_srv;
    CHECK_HR(L, c.device->CreateShaderResourceView(rt_only_tex, nullptr, &rt_only_srv));
    materialize_srv(rt_only_srv);

    c.ctx->Flush();
  }
}

/* Regression test for attachmentless SO-only / UAV-only render pass scissor
 * clamping and render-pass merging invariants under MTL_DEBUG_LAYER=1:
 *  - SO-only passes (OMSetRenderTargets(0, nullptr, nullptr) + SOSetTargets)
 *    create a 1x1 Metal render pass; emitting viewport-sized (e.g. 1280x1024)
 *    or oversized scissor rects previously SIGABRTed Metal API validation in
 *    -[MTLDebugRenderCommandEncoder setScissorRects:count:] (3DMark Vantage GT1).
 *  - UAV-only passes resizing via RSSetViewports mid-pass, or transitioning
 *    between UAV-only and SO-only in the same command buffer, must neither
 *    emit out-of-bounds scissors nor merge mismatched-dimension render passes.
 *  - Deferred command lists replayed multiple times must clamp cleanly on
 *    every execution without mutating recorded command-list data. */
static void
test_attachmentless_scissor_clamping(Ctx &c) {
  const char *T = "attachmentless_scissor_clamping";

  Com<ID3D11VertexShader> vs;
  Com<ID3D11PixelShader> ps;
  Com<ID3D11InputLayout> il;
  CHECK_HR(T, c.device->CreateVertexShader(dxbc_vs_pass, sizeof(dxbc_vs_pass), nullptr, &vs));
  CHECK_HR(T, c.device->CreatePixelShader(dxbc_ps_color, sizeof(dxbc_ps_color), nullptr, &ps));
  CHECK_HR(T, c.device->CreateInputLayout(kLayout, 3, dxbc_vs_pass, sizeof(dxbc_vs_pass), &il));

  /* VS-only stream-output layout capturing SV_Position (4 floats) + COLOR (4 floats) */
  const D3D11_SO_DECLARATION_ENTRY so_decl[] = {
      {0, "SV_Position", 0, 0, 4, 0},
      {0, "COLOR", 0, 0, 4, 0},
  };
  const UINT so_stride = 8 * sizeof(float);
  Com<ID3D11GeometryShader> gs_so;
  CHECK_HR(
      T, c.device->CreateGeometryShaderWithStreamOutput(
             dxbc_vs_pass, sizeof(dxbc_vs_pass), so_decl, 2, &so_stride, 1, D3D11_SO_NO_RASTERIZED_STREAM, nullptr,
             &gs_so
         )
  );

  const Vertex verts[3] = {
      {{-0.5f, -0.25f}, {0.0f, 0.0f}, {0.25f, 0.5f, 0.75f, 1.0f}},
      {{0.5f, -0.25f}, {1.0f, 0.0f}, {1.0f, 0.25f, 0.5f, 1.0f}},
      {{0.0f, 0.75f}, {0.5f, 1.0f}, {0.1f, 0.9f, 0.3f, 1.0f}},
  };
  D3D11_BUFFER_DESC vbd{};
  vbd.ByteWidth = sizeof(verts);
  vbd.Usage = D3D11_USAGE_DEFAULT;
  vbd.BindFlags = D3D11_BIND_VERTEX_BUFFER;
  D3D11_SUBRESOURCE_DATA vinit{verts, 0, 0};
  Com<ID3D11Buffer> vb;
  CHECK_HR(T, c.device->CreateBuffer(&vbd, &vinit, &vb));

  D3D11_BUFFER_DESC sobd{};
  sobd.ByteWidth = 3 * so_stride;
  sobd.Usage = D3D11_USAGE_DEFAULT;
  sobd.BindFlags = D3D11_BIND_STREAM_OUTPUT;
  Com<ID3D11Buffer> so_buf;
  CHECK_HR(T, c.device->CreateBuffer(&sobd, nullptr, &so_buf));

  D3D11_BUFFER_DESC stgbd{};
  stgbd.ByteWidth = sobd.ByteWidth;
  stgbd.Usage = D3D11_USAGE_STAGING;
  stgbd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
  Com<ID3D11Buffer> so_stg;
  CHECK_HR(T, c.device->CreateBuffer(&stgbd, nullptr, &so_stg));

  D3D11_RASTERIZER_DESC rs_desc{};
  rs_desc.FillMode = D3D11_FILL_SOLID;
  rs_desc.CullMode = D3D11_CULL_NONE;
  rs_desc.DepthClipEnable = TRUE;
  rs_desc.ScissorEnable = TRUE;
  Com<ID3D11RasterizerState> rs_scissor;
  CHECK_HR(T, c.device->CreateRasterizerState(&rs_desc, &rs_scissor));

  auto readback_so = [&]() -> std::vector<float> {
    c.ctx->CopyResource(so_stg, so_buf);
    D3D11_MAPPED_SUBRESOURCE mapped{};
    std::vector<float> out;
    if (SUCCEEDED(c.ctx->Map(so_stg, 0, D3D11_MAP_READ, 0, &mapped)) && mapped.pData) {
      out.resize(3 * 8);
      memcpy(out.data(), mapped.pData, out.size() * sizeof(float));
      c.ctx->Unmap(so_stg, 0);
    }
    return out;
  };

  auto check_so_vertices = [&](const char *label, const std::vector<float> &out) {
    CHECK(T, out.size() == 24, return);
    bool ok = fabsf(out[0] - (-0.5f)) < 1e-4f && fabsf(out[1] - (-0.25f)) < 1e-4f &&
              fabsf(out[4] - 0.25f) < 1e-4f && fabsf(out[5] - 0.5f) < 1e-4f &&
              fabsf(out[8] - 0.5f) < 1e-4f && fabsf(out[16] - 0.0f) < 1e-4f &&
              fabsf(out[17] - 0.75f) < 1e-4f && fabsf(out[21] - 0.9f) < 1e-4f;
    CHECK(
        T, ok,
        emit(
            "  [%s] got v0=(%.3f,%.3f c=%.3f,%.3f) v1=(%.3f) v2=(%.3f,%.3f c=%.3f)", label, out[0], out[1], out[4],
            out[5], out[8], out[16], out[17], out[21]
        )
    );
  };

  /* 1. Exact 3DMark Vantage GT1 pattern: attachmentless SO-only + 1280x1024
   *    viewport with ScissorEnable=FALSE (default RS) and ScissorEnable=TRUE
   *    with oversized, fully out-of-bounds, negative, inverted, and partial
   *    multi-viewport scissor rect arrays. */
  {
    c.ctx->ClearState();
    UINT stride = sizeof(Vertex), offset = 0, so_offset = 0;
    ID3D11Buffer *vbs[] = {vb};
    ID3D11Buffer *sos[] = {so_buf};
    c.ctx->IASetInputLayout(il);
    c.ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    c.ctx->IASetVertexBuffers(0, 1, vbs, &stride, &offset);
    c.ctx->VSSetShader(vs, nullptr, 0);
    c.ctx->GSSetShader(gs_so, nullptr, 0);
    c.ctx->PSSetShader(nullptr, nullptr, 0);
    c.ctx->OMSetRenderTargets(0, nullptr, nullptr);
    c.ctx->SOSetTargets(1, sos, &so_offset);

    D3D11_VIEWPORT vp1280 = {0.0f, 0.0f, 1280.0f, 1024.0f, 0.0f, 1.0f};
    c.ctx->RSSetViewports(1, &vp1280);

    /* 1a. Default RS (ScissorEnable=FALSE) — exact Vantage GT1 crash */
    c.ctx->Draw(3, 0);

    /* 1b. ScissorEnable=TRUE + oversized rect */
    c.ctx->RSSetState(rs_scissor);
    D3D11_RECT r_big = {0, 0, 1280, 1024};
    c.ctx->RSSetScissorRects(1, &r_big);
    c.ctx->Draw(3, 0);

    /* 1c. ScissorEnable=TRUE + completely out-of-bounds rect */
    D3D11_RECT r_oob = {100, 100, 500, 500};
    c.ctx->RSSetScissorRects(1, &r_oob);
    c.ctx->Draw(3, 0);

    /* 1d. ScissorEnable=TRUE + negative-to-oversized rect */
    D3D11_RECT r_neg = {-10, -20, 2000, 2000};
    c.ctx->RSSetScissorRects(1, &r_neg);
    c.ctx->Draw(3, 0);

    /* 1e. ScissorEnable=TRUE + inverted rect */
    D3D11_RECT r_inv = {50, 50, 10, 10};
    c.ctx->RSSetScissorRects(1, &r_inv);
    c.ctx->Draw(3, 0);

    /* 1f. Multi-viewport (2 viewports, 1 scissor rect) */
    D3D11_VIEWPORT vps2[2] = {vp1280, {0.0f, 0.0f, 640.0f, 480.0f, 0.0f, 1.0f}};
    c.ctx->RSSetViewports(2, vps2);
    c.ctx->RSSetScissorRects(1, &r_big);
    c.ctx->Draw(3, 0);

    /* 1g. Zero viewports bound on SO-only pass */
    c.ctx->RSSetViewports(0, nullptr);
    c.ctx->RSSetScissorRects(0, nullptr);
    c.ctx->Draw(3, 0);

    /* 1h. DrawInstanced + DrawInstancedIndirect + DrawIndexed on SO-only TRIANGLELIST */
    c.ctx->RSSetViewports(1, &vp1280);
    c.ctx->RSSetState(nullptr);
    c.ctx->DrawInstanced(3, 1, 0, 0);

    const UINT indirect_args[4] = {3, 1, 0, 0};
    D3D11_BUFFER_DESC iabd{};
    iabd.ByteWidth = sizeof(indirect_args);
    iabd.Usage = D3D11_USAGE_DEFAULT;
    iabd.MiscFlags = D3D11_RESOURCE_MISC_DRAWINDIRECT_ARGS;
    D3D11_SUBRESOURCE_DATA iainit{indirect_args, 0, 0};
    Com<ID3D11Buffer> indirect_buf;
    CHECK_HR(T, c.device->CreateBuffer(&iabd, &iainit, &indirect_buf));
    c.ctx->DrawInstancedIndirect(indirect_buf, 0);

    const uint16_t indices[3] = {0, 1, 2};
    D3D11_BUFFER_DESC ibd{};
    ibd.ByteWidth = sizeof(indices);
    ibd.Usage = D3D11_USAGE_DEFAULT;
    ibd.BindFlags = D3D11_BIND_INDEX_BUFFER;
    D3D11_SUBRESOURCE_DATA iinit{indices, 0, 0};
    Com<ID3D11Buffer> ib;
    CHECK_HR(T, c.device->CreateBuffer(&ibd, &iinit, &ib));
    c.ctx->IASetIndexBuffer(ib, DXGI_FORMAT_R16_UINT, 0);
    c.ctx->DrawIndexed(3, 0, 0);

    /* Unbind SO before copy/readback */
    ID3D11Buffer *null_so[1] = {nullptr};
    c.ctx->SOSetTargets(1, null_so, &so_offset);
    c.ctx->Flush();
    check_so_vertices("so_only_immediate", readback_so());
  }

  /* 2. Attachmentless UAV-only pass:
   *    - mid-pass RSSetViewports resize (64x64 -> 256x256)
   *    - UAV-only (256x256) <-> SO-only (1x1) transitions in the SAME command
   *      buffer without Flush() (tests pass invalidation + isEncoderSignatureMatched)
   *    - NumViewports == 0 and empty/negative viewports (must not assert/crash) */
  {
    D3D11_BUFFER_DESC ubd{};
    ubd.ByteWidth = 64;
    ubd.Usage = D3D11_USAGE_DEFAULT;
    ubd.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
    ubd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS;
    Com<ID3D11Buffer> uav_buf;
    CHECK_HR(T, c.device->CreateBuffer(&ubd, nullptr, &uav_buf));

    D3D11_UNORDERED_ACCESS_VIEW_DESC udesc{};
    udesc.Format = DXGI_FORMAT_R32_TYPELESS;
    udesc.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
    udesc.Buffer.FirstElement = 0;
    udesc.Buffer.NumElements = 16;
    udesc.Buffer.Flags = D3D11_BUFFER_UAV_FLAG_RAW;
    Com<ID3D11UnorderedAccessView> uav;
    CHECK_HR(T, c.device->CreateUnorderedAccessView(uav_buf, &udesc, &uav));

    c.ctx->ClearState();
    UINT stride = sizeof(Vertex), offset = 0, so_offset = 0;
    ID3D11Buffer *vbs[] = {vb};
    ID3D11Buffer *sos[] = {so_buf};
    ID3D11UnorderedAccessView *uavs[] = {uav};
    ID3D11UnorderedAccessView *null_uavs[] = {nullptr};
    c.ctx->IASetInputLayout(il);
    c.ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    c.ctx->IASetVertexBuffers(0, 1, vbs, &stride, &offset);
    c.ctx->VSSetShader(vs, nullptr, 0);
    c.ctx->PSSetShader(ps, nullptr, 0);

    /* 2a. UAV-only 64x64 -> resize to 256x256 in same command buffer */
    c.ctx->OMSetRenderTargetsAndUnorderedAccessViews(0, nullptr, nullptr, 0, 1, uavs, nullptr);
    D3D11_VIEWPORT vp64 = {0.0f, 0.0f, 64.0f, 64.0f, 0.0f, 1.0f};
    D3D11_VIEWPORT vp256 = {0.0f, 0.0f, 256.0f, 256.0f, 0.0f, 1.0f};
    c.ctx->RSSetViewports(1, &vp64);
    c.ctx->Draw(3, 0);
    c.ctx->RSSetViewports(1, &vp256);
    c.ctx->Draw(3, 0);

    /* 2b. Transition UAV-only (256x256) -> SO-only (1x1) with KEEP_RTVs in same command buffer */
    c.ctx->OMSetRenderTargetsAndUnorderedAccessViews(
        D3D11_KEEP_RENDER_TARGETS_AND_DEPTH_STENCIL, nullptr, nullptr, 0, 1, null_uavs, nullptr
    );
    c.ctx->GSSetShader(gs_so, nullptr, 0);
    c.ctx->PSSetShader(nullptr, nullptr, 0);
    c.ctx->SOSetTargets(1, sos, &so_offset);
    D3D11_VIEWPORT vp1280 = {0.0f, 0.0f, 1280.0f, 1024.0f, 0.0f, 1.0f};
    c.ctx->RSSetViewports(1, &vp1280);
    c.ctx->Draw(3, 0);

    /* 2c. Reverse transition SO-only (1x1) -> UAV-only (256x256) in same command buffer */
    ID3D11Buffer *null_so[1] = {nullptr};
    c.ctx->SOSetTargets(1, null_so, &so_offset);
    c.ctx->GSSetShader(nullptr, nullptr, 0);
    c.ctx->PSSetShader(ps, nullptr, 0);
    c.ctx->OMSetRenderTargetsAndUnorderedAccessViews(
        D3D11_KEEP_RENDER_TARGETS_AND_DEPTH_STENCIL, nullptr, nullptr, 0, 1, uavs, nullptr
    );
    c.ctx->RSSetViewports(1, &vp256);
    c.ctx->Draw(3, 0);

    /* 2d. UAV-only with 0 viewports and empty/negative viewports (must cleanly skip, no assert) */
    c.ctx->RSSetViewports(0, nullptr);
    c.ctx->Draw(3, 0);
    D3D11_VIEWPORT vp_zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f};
    c.ctx->RSSetViewports(1, &vp_zero);
    c.ctx->Draw(3, 0);
    D3D11_VIEWPORT vp_neg = {0.0f, 0.0f, -16.0f, -16.0f, 0.0f, 1.0f};
    c.ctx->RSSetViewports(1, &vp_neg);
    c.ctx->Draw(3, 0);

    c.ctx->ClearState();
    c.ctx->Flush();
    g_passes++;
    emit("[PASS] %s: uav_only_and_so_only_transitions_no_metal_abort", T);
  }

  /* 3. Normal 16x16 RTV draw with scissor clamping edge cases (out-of-bounds,
   *    negative-to-oversized, inverted, and NumViewports 1->2 while scissor enabled) */
  {
    const UINT W = 16, H = 16;
    D3D11_TEXTURE2D_DESC td{};
    td.Width = W;
    td.Height = H;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_RENDER_TARGET;
    Com<ID3D11Texture2D> rt;
    Com<ID3D11RenderTargetView> rtv;
    CHECK_HR(T, c.device->CreateTexture2D(&td, nullptr, &rt));
    CHECK_HR(T, c.device->CreateRenderTargetView(rt, nullptr, &rtv));

    D3D11_BUFFER_DESC qbd{};
    qbd.ByteWidth = sizeof(kQuadFull);
    qbd.Usage = D3D11_USAGE_DEFAULT;
    qbd.BindFlags = D3D11_BIND_VERTEX_BUFFER;
    D3D11_SUBRESOURCE_DATA qinit{kQuadFull, 0, 0};
    Com<ID3D11Buffer> qvb;
    CHECK_HR(T, c.device->CreateBuffer(&qbd, &qinit, &qvb));

    const float clear_black[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    UINT stride = sizeof(Vertex), offset = 0;
    ID3D11Buffer *qvbs[] = {qvb};
    ID3D11RenderTargetView *rtvs[] = {rtv};
    D3D11_VIEWPORT vp16 = {0.0f, 0.0f, (float)W, (float)H, 0.0f, 1.0f};

    /* 3a. Completely out-of-bounds scissor {100,100,200,200}: must clip all pixels */
    c.ctx->ClearState();
    c.ctx->ClearRenderTargetView(rtv, clear_black);
    c.ctx->IASetInputLayout(il);
    c.ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    c.ctx->IASetVertexBuffers(0, 1, qvbs, &stride, &offset);
    c.ctx->VSSetShader(vs, nullptr, 0);
    c.ctx->PSSetShader(ps, nullptr, 0);
    c.ctx->OMSetRenderTargets(1, rtvs, nullptr);
    c.ctx->RSSetViewports(1, &vp16);
    c.ctx->RSSetState(rs_scissor);
    D3D11_RECT r_oob = {100, 100, 200, 200};
    c.ctx->RSSetScissorRects(1, &r_oob);
    c.ctx->Draw(6, 0);
    /* Inverted scissor {10,10,5,5}: must also clip all pixels */
    D3D11_RECT r_inv = {10, 10, 5, 5};
    c.ctx->RSSetScissorRects(1, &r_inv);
    c.ctx->Draw(6, 0);
    c.ctx->ClearState();
    auto img_clipped = readback_tex2d(c, rt, 0, 4);
    CHECK(T, img_clipped.size() == W * H * 4 && px_eq(img_clipped, W, 8, 8, 0, 0, 0, 255, 0));

    /* 3b. Negative-to-oversized scissor {-10,-10,50,50} + NumViewports 1->2 while ScissorEnable=TRUE */
    c.ctx->ClearState();
    c.ctx->ClearRenderTargetView(rtv, clear_black);
    c.ctx->IASetInputLayout(il);
    c.ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    c.ctx->IASetVertexBuffers(0, 1, qvbs, &stride, &offset);
    c.ctx->VSSetShader(vs, nullptr, 0);
    c.ctx->PSSetShader(ps, nullptr, 0);
    c.ctx->OMSetRenderTargets(1, rtvs, nullptr);
    c.ctx->RSSetViewports(1, &vp16);
    c.ctx->RSSetState(rs_scissor);
    D3D11_RECT r_neg_big[2] = {{-10, -10, 50, 50}, {0, 0, 8, 8}};
    c.ctx->RSSetScissorRects(2, r_neg_big);
    c.ctx->Draw(6, 0);
    D3D11_VIEWPORT vps2[2] = {vp16, vp16};
    c.ctx->RSSetViewports(2, vps2);
    c.ctx->Draw(6, 0);
    c.ctx->ClearState();
    auto img_drawn = readback_tex2d(c, rt, 0, 4);
    CHECK(T, img_drawn.size() == W * H * 4 && px_eq(img_drawn, W, 8, 8, 255, 255, 255, 255, 1));
  }

  /* 4. Deferred context SO-only 1280x1024 draw replayed TWICE */
  {
    Com<ID3D11DeviceContext> def;
    CHECK_HR(T, c.device->CreateDeferredContext(0, &def));

    UINT stride = sizeof(Vertex), offset = 0, so_offset = 0;
    ID3D11Buffer *vbs[] = {vb};
    ID3D11Buffer *sos[] = {so_buf};
    D3D11_VIEWPORT vp1280 = {0.0f, 0.0f, 1280.0f, 1024.0f, 0.0f, 1.0f};
    D3D11_RECT r_oob = {100, 100, 500, 500};

    def->IASetInputLayout(il);
    def->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    def->IASetVertexBuffers(0, 1, vbs, &stride, &offset);
    def->VSSetShader(vs, nullptr, 0);
    def->GSSetShader(gs_so, nullptr, 0);
    def->PSSetShader(nullptr, nullptr, 0);
    def->OMSetRenderTargets(0, nullptr, nullptr);
    def->SOSetTargets(1, sos, &so_offset);
    def->RSSetViewports(1, &vp1280);
    def->Draw(3, 0);
    def->RSSetState(rs_scissor);
    def->RSSetScissorRects(1, &r_oob);
    def->Draw(3, 0);

    Com<ID3D11CommandList> cl;
    CHECK_HR(T, def->FinishCommandList(FALSE, &cl));

    c.ctx->ClearState();
    c.ctx->ExecuteCommandList(cl, FALSE);
    c.ctx->Flush();
    c.ctx->ExecuteCommandList(cl, FALSE);
    c.ctx->Flush();
    check_so_vertices("so_only_deferred_replay", readback_so());
    c.ctx->ClearState();
    c.ctx->Flush();
  }
}

/* Regression tests for SM 5.0 (OSG5) CreateGeometryShaderWithStreamOutput:
 *  - OSG5 output-signature parsing (fxc /T gs_5_0 emits OSG5 rather than OSGN;
 *    CSignatureParser previously failed with E_FAIL on every SM 5.0 GS-SO).
 *  - Attachmentless GS-SO without SV_Position + packed register rebasing (o0.w).
 *  - SemanticName == nullptr gap entries & sub-component slicing.
 *  - Multi-slot outputs & omitted pBufferStrides (auto-computed strides).
 *  - TriangleStream (emit_stream / cut_stream) with NO_RASTERIZED_STREAM and
 *    RasterizedStream=0 + RTV + PS.
 *  - GS-SO release/recreate lifecycle (canonical cached SOLayout lifetime).
 *  - Argument validation & NumEntries == 0 normal GS creation. */
static void
test_gs50_stream_output(Ctx &c) {
  const char *T = "gs50_stream_output";

  Com<ID3D11VertexShader> vs;
  Com<ID3D11PixelShader> ps;
  Com<ID3D11InputLayout> il;
  CHECK_HR(T, c.device->CreateVertexShader(dxbc_vs_pass, sizeof(dxbc_vs_pass), nullptr, &vs));
  CHECK_HR(T, c.device->CreatePixelShader(dxbc_ps_color, sizeof(dxbc_ps_color), nullptr, &ps));
  CHECK_HR(T, c.device->CreateInputLayout(kLayout, 3, dxbc_vs_pass, sizeof(dxbc_vs_pass), &il));

  const Vertex pt[1] = {
      {{1.5f, 2.5f}, {7.0f, 8.0f}, {0.25f, 0.5f, 0.75f, 1.0f}},
  };
  D3D11_BUFFER_DESC vbd{};
  vbd.ByteWidth = sizeof(pt);
  vbd.Usage = D3D11_USAGE_DEFAULT;
  vbd.BindFlags = D3D11_BIND_VERTEX_BUFFER;
  D3D11_SUBRESOURCE_DATA vinit{pt, 0, 0};
  Com<ID3D11Buffer> vb;
  CHECK_HR(T, c.device->CreateBuffer(&vbd, &vinit, &vb));

  auto approx_f = [](float a, float b) { return fabsf(a - b) < 1e-4f; };

  auto make_so_buf = [&](UINT byte_width, float sentinel) -> Com<ID3D11Buffer> {
    std::vector<float> init_data(byte_width / sizeof(float), sentinel);
    D3D11_BUFFER_DESC bd{};
    bd.ByteWidth = byte_width;
    bd.Usage = D3D11_USAGE_DEFAULT;
    bd.BindFlags = D3D11_BIND_STREAM_OUTPUT;
    D3D11_SUBRESOURCE_DATA sd{init_data.data(), 0, 0};
    Com<ID3D11Buffer> buf;
    c.device->CreateBuffer(&bd, &sd, &buf);
    return buf;
  };

  /* 1. SM 5.0 OSG5 GS-SO without SV_Position, 3 entries, packed o0.w, stride 32 */
  {
    const D3D11_SO_DECLARATION_ENTRY decl[] = {
        {0, "POSITION", 0, 0, 3, 0},
        {0, "TEXCOORD", 0, 0, 1, 0}, /* packed in o0.w (Mask=0x8 -> elem_base=3) */
        {0, "COLOR",    0, 0, 4, 0},
    };
    const UINT stride = 32;
    Com<ID3D11GeometryShader> gs;
    CHECK_HR(
        T, c.device->CreateGeometryShaderWithStreamOutput(
               dxbc_gs_so_norast, sizeof(dxbc_gs_so_norast), decl, 3, &stride, 1, D3D11_SO_NO_RASTERIZED_STREAM,
               nullptr, &gs
           )
    );

    auto so_buf = make_so_buf(2 * 32, -999.0f);
    CHECK(T, so_buf != nullptr, return);

    UINT vstride = sizeof(Vertex), voff = 0, so_off = 0;
    ID3D11Buffer *vbs[] = {vb};
    ID3D11Buffer *sos[] = {so_buf};
    ID3D11Buffer *null_so[] = {nullptr};
    c.ctx->ClearState();
    c.ctx->OMSetRenderTargets(0, nullptr, nullptr);
    c.ctx->IASetInputLayout(il);
    c.ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_POINTLIST);
    c.ctx->IASetVertexBuffers(0, 1, vbs, &vstride, &voff);
    c.ctx->VSSetShader(vs, nullptr, 0);
    c.ctx->GSSetShader(gs, nullptr, 0);
    c.ctx->PSSetShader(nullptr, nullptr, 0);
    c.ctx->SOSetTargets(1, sos, &so_off);
    c.ctx->Draw(1, 0);
    c.ctx->SOSetTargets(1, null_so, &so_off);
    c.ctx->ClearState();

    auto rb = readback_buffer(c, so_buf);
    CHECK(T, rb.size() == 2 * 32, return);
    const float *f = reinterpret_cast<const float *>(rb.data());
    const float exp[16] = {
        1.5f,  2.5f,  0.5f,  7.0f, 0.25f, 0.5f, 0.75f, 1.0f,
        11.5f, 22.5f, 30.5f, 8.0f, 0.50f, 1.0f, 1.50f, 2.0f,
    };
    bool ok = true;
    for (int i = 0; i < 16; ++i)
      if (!approx_f(f[i], exp[i]))
        ok = false;
    CHECK(
        T, ok,
        emit(
            "  [osg5_norast] v0=(%.2f,%.2f,%.2f,%.2f|%.2f,%.2f,%.2f,%.2f) v1=(%.2f,%.2f,%.2f,%.2f|%.2f,%.2f,%.2f,%.2f)",
            f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7], f[8], f[9], f[10], f[11], f[12], f[13], f[14], f[15]
        )
    );
  }

  /* 2. SM 5.0 OSG5 GS-SO with SemanticName==nullptr gap + sub-component slicing */
  {
    const D3D11_SO_DECLARATION_ENTRY decl[] = {
        {0, "POSITION", 0, 1, 2, 0}, /* o0.yz -> offset 0..7 */
        {0, nullptr,    0, 0, 2, 0}, /* 8-byte skip hole -> offset 8..15 untouched */
        {0, "TEXCOORD", 0, 0, 1, 0}, /* o0.w  -> offset 16..19 */
        {0, "COLOR",    0, 1, 3, 0}, /* o1.gba -> offset 20..31 */
    };
    const UINT stride = 32;
    Com<ID3D11GeometryShader> gs;
    CHECK_HR(
        T, c.device->CreateGeometryShaderWithStreamOutput(
               dxbc_gs_so_norast, sizeof(dxbc_gs_so_norast), decl, 4, &stride, 1, D3D11_SO_NO_RASTERIZED_STREAM,
               nullptr, &gs
           )
    );

    auto so_buf = make_so_buf(2 * 32, -777.0f);
    CHECK(T, so_buf != nullptr, return);

    UINT vstride = sizeof(Vertex), voff = 0, so_off = 0;
    ID3D11Buffer *vbs[] = {vb};
    ID3D11Buffer *sos[] = {so_buf};
    ID3D11Buffer *null_so[] = {nullptr};
    c.ctx->ClearState();
    c.ctx->OMSetRenderTargets(0, nullptr, nullptr);
    c.ctx->IASetInputLayout(il);
    c.ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_POINTLIST);
    c.ctx->IASetVertexBuffers(0, 1, vbs, &vstride, &voff);
    c.ctx->VSSetShader(vs, nullptr, 0);
    c.ctx->GSSetShader(gs, nullptr, 0);
    c.ctx->PSSetShader(nullptr, nullptr, 0);
    c.ctx->SOSetTargets(1, sos, &so_off);
    c.ctx->Draw(1, 0);
    c.ctx->SOSetTargets(1, null_so, &so_off);
    c.ctx->ClearState();

    auto rb = readback_buffer(c, so_buf);
    CHECK(T, rb.size() == 2 * 32, return);
    const float *f = reinterpret_cast<const float *>(rb.data());
    const float exp[16] = {
        2.5f,  0.5f,  -777.0f, -777.0f, 7.0f, 0.5f, 0.75f, 1.0f,
        22.5f, 30.5f, -777.0f, -777.0f, 8.0f, 1.0f, 1.50f, 2.0f,
    };
    bool ok = true;
    for (int i = 0; i < 16; ++i)
      if (!approx_f(f[i], exp[i]))
        ok = false;
    CHECK(T, ok, emit("  [osg5_gap] v0=(%.2f,%.2f,%.1f,%.1f,%.2f,%.2f)", f[0], f[1], f[2], f[3], f[4], f[5]));
  }

  /* 3. SM 5.0 OSG5 multi-slot (slots 0 & 1) with omitted pBufferStrides (auto strides) */
  {
    const D3D11_SO_DECLARATION_ENTRY decl[] = {
        {0, "POSITION", 0, 0, 3, 0},
        {0, "TEXCOORD", 0, 0, 1, 0}, /* slot 0 auto stride = 16 */
        {0, "COLOR",    0, 0, 4, 1}, /* slot 1 auto stride = 16 */
    };
    Com<ID3D11GeometryShader> gs;
    CHECK_HR(
        T, c.device->CreateGeometryShaderWithStreamOutput(
               dxbc_gs_so_norast, sizeof(dxbc_gs_so_norast), decl, 3, nullptr, 0, D3D11_SO_NO_RASTERIZED_STREAM,
               nullptr, &gs
           )
    );

    auto so0 = make_so_buf(2 * 16, -111.0f);
    auto so1 = make_so_buf(2 * 16, -222.0f);
    CHECK(T, so0 != nullptr && so1 != nullptr, return);

    UINT vstride = sizeof(Vertex), voff = 0, so_offs[2] = {0, 0};
    ID3D11Buffer *vbs[] = {vb};
    ID3D11Buffer *sos[2] = {so0, so1};
    ID3D11Buffer *null_so[2] = {nullptr, nullptr};
    c.ctx->ClearState();
    c.ctx->OMSetRenderTargets(0, nullptr, nullptr);
    c.ctx->IASetInputLayout(il);
    c.ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_POINTLIST);
    c.ctx->IASetVertexBuffers(0, 1, vbs, &vstride, &voff);
    c.ctx->VSSetShader(vs, nullptr, 0);
    c.ctx->GSSetShader(gs, nullptr, 0);
    c.ctx->PSSetShader(nullptr, nullptr, 0);
    c.ctx->SOSetTargets(2, sos, so_offs);
    c.ctx->Draw(1, 0);
    c.ctx->SOSetTargets(2, null_so, so_offs);
    c.ctx->ClearState();

    auto rb0 = readback_buffer(c, so0);
    auto rb1 = readback_buffer(c, so1);
    CHECK(T, rb0.size() == 2 * 16 && rb1.size() == 2 * 16, return);
    const float *f0 = reinterpret_cast<const float *>(rb0.data());
    const float *f1 = reinterpret_cast<const float *>(rb1.data());
    const float exp0[8] = {1.5f, 2.5f, 0.5f, 7.0f, 11.5f, 22.5f, 30.5f, 8.0f};
    const float exp1[8] = {0.25f, 0.5f, 0.75f, 1.0f, 0.5f, 1.0f, 1.5f, 2.0f};
    bool ok = true;
    for (int i = 0; i < 8; ++i)
      if (!approx_f(f0[i], exp0[i]) || !approx_f(f1[i], exp1[i]))
        ok = false;
    CHECK(T, ok);
  }

  /* 4. SM 5.0 OSG5 TriangleStream (emit_stream + cut_stream) with NO_RASTERIZED_STREAM
   *    and RasterizedStream=0 + RTV + PS */
  {
    const D3D11_SO_DECLARATION_ENTRY decl[] = {
        {0, "SV_Position", 0, 0, 4, 0},
        {0, "TEXCOORD",    0, 0, 2, 0},
        {0, "COLOR",       0, 0, 4, 0},
    };
    const UINT stride = 40;

    /* 4a. NO_RASTERIZED_STREAM: 4-vertex strip -> 2 tris = 6 SO vertices */
    Com<ID3D11GeometryShader> gs_norast;
    CHECK_HR(
        T, c.device->CreateGeometryShaderWithStreamOutput(
               dxbc_gs_so_tri, sizeof(dxbc_gs_so_tri), decl, 3, &stride, 1, D3D11_SO_NO_RASTERIZED_STREAM, nullptr,
               &gs_norast
           )
    );
    auto so_buf = make_so_buf(6 * stride, -555.0f);
    CHECK(T, so_buf != nullptr, return);

    UINT vstride = sizeof(Vertex), voff = 0, so_off = 0;
    ID3D11Buffer *vbs[] = {vb};
    ID3D11Buffer *sos[] = {so_buf};
    ID3D11Buffer *null_so[] = {nullptr};
    c.ctx->ClearState();
    c.ctx->OMSetRenderTargets(0, nullptr, nullptr);
    c.ctx->IASetInputLayout(il);
    c.ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_POINTLIST);
    c.ctx->IASetVertexBuffers(0, 1, vbs, &vstride, &voff);
    c.ctx->VSSetShader(vs, nullptr, 0);
    c.ctx->GSSetShader(gs_norast, nullptr, 0);
    c.ctx->PSSetShader(nullptr, nullptr, 0);
    c.ctx->SOSetTargets(1, sos, &so_off);
    c.ctx->Draw(1, 0);
    c.ctx->SOSetTargets(1, null_so, &so_off);
    c.ctx->ClearState();

    auto rb = readback_buffer(c, so_buf);
    CHECK(T, rb.size() == 6 * stride, return);
    const float *f = reinterpret_cast<const float *>(rb.data());
    /* Tri 0: (v0, v1, v2); Tri 1 (odd strip): (v1, v3, v2) */
    const float exp_xy[6][2] = {{-1.f, -1.f}, {-1.f, 1.f}, {1.f, -1.f}, {-1.f, 1.f}, {1.f, 1.f}, {1.f, -1.f}};
    bool so_ok = true;
    for (int v = 0; v < 6; ++v) {
      const float *vf = f + v * 10;
      if (!approx_f(vf[0], exp_xy[v][0]) || !approx_f(vf[1], exp_xy[v][1]) || !approx_f(vf[2], 0.5f) ||
          !approx_f(vf[3], 1.0f) || !approx_f(vf[6], 0.25f) || !approx_f(vf[7], 0.5f) || !approx_f(vf[8], 0.75f) ||
          !approx_f(vf[9], 1.0f))
        so_ok = false;
    }
    CHECK(T, so_ok);

    /* 4b. RasterizedStream = 0 + RTV + PS: verifies both SO buffer and rendered pixels */
    const UINT W = 16, H = 16;
    D3D11_TEXTURE2D_DESC td{};
    td.Width = W;
    td.Height = H;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_RENDER_TARGET;
    Com<ID3D11Texture2D> rt;
    Com<ID3D11RenderTargetView> rtv;
    CHECK_HR(T, c.device->CreateTexture2D(&td, nullptr, &rt));
    CHECK_HR(T, c.device->CreateRenderTargetView(rt, nullptr, &rtv));

    Com<ID3D11GeometryShader> gs_rast;
    CHECK_HR(
        T, c.device->CreateGeometryShaderWithStreamOutput(
               dxbc_gs_so_tri, sizeof(dxbc_gs_so_tri), decl, 3, &stride, 1, 0, nullptr, &gs_rast
           )
    );
    auto so_rast = make_so_buf(6 * stride, -666.0f);
    CHECK(T, so_rast != nullptr, return);

    const float clear_col[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    ID3D11RenderTargetView *rtvs[] = {rtv};
    ID3D11Buffer *sos_rast[] = {so_rast};
    D3D11_VIEWPORT vp = {0.0f, 0.0f, (float)W, (float)H, 0.0f, 1.0f};
    c.ctx->ClearState();
    c.ctx->ClearRenderTargetView(rtv, clear_col);
    c.ctx->OMSetRenderTargets(1, rtvs, nullptr);
    c.ctx->RSSetViewports(1, &vp);
    c.ctx->IASetInputLayout(il);
    c.ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_POINTLIST);
    c.ctx->IASetVertexBuffers(0, 1, vbs, &vstride, &voff);
    c.ctx->VSSetShader(vs, nullptr, 0);
    c.ctx->GSSetShader(gs_rast, nullptr, 0);
    c.ctx->PSSetShader(ps, nullptr, 0);
    c.ctx->SOSetTargets(1, sos_rast, &so_off);
    c.ctx->Draw(1, 0);
    c.ctx->SOSetTargets(1, null_so, &so_off);
    c.ctx->ClearState();

    auto rb_rast = readback_buffer(c, so_rast);
    auto img = readback_tex2d(c, rt, 0, 4);
    CHECK(T, rb_rast.size() == 6 * stride && img.size() == W * H * 4, return);
    const float *fr = reinterpret_cast<const float *>(rb_rast.data());
    bool rast_so_ok = true;
    for (int v = 0; v < 6; ++v) {
      const float *vf = fr + v * 10;
      if (!approx_f(vf[0], exp_xy[v][0]) || !approx_f(vf[1], exp_xy[v][1]) || !approx_f(vf[6], 0.25f) ||
          !approx_f(vf[7], 0.5f) || !approx_f(vf[8], 0.75f))
        rast_so_ok = false;
    }
    CHECK(T, rast_so_ok);
    /* Color (0.25, 0.5, 0.75, 1.0) -> (64, 128, 191, 255) across both triangles */
    CHECK(T, px_eq(img, W, 3, 3, 64, 128, 191, 255, 2) && px_eq(img, W, 12, 12, 64, 128, 191, 255, 2));
  }

  /* 5. GS-SO release/recreate lifecycle (guards canonical cached SOLayout lifetime
   *    against dangling pointers & stale PSO cache hits) */
  {
    const D3D11_SO_DECLARATION_ENTRY decl_a[] = {{0, "POSITION", 0, 0, 3, 0}, {0, "TEXCOORD", 0, 0, 1, 0}};
    const D3D11_SO_DECLARATION_ENTRY decl_b[] = {{0, "COLOR", 0, 0, 4, 0}};
    const UINT stride = 16;
    auto so_a = make_so_buf(2 * 16, -1.0f);
    auto so_b = make_so_buf(2 * 16, -2.0f);
    UINT vstride = sizeof(Vertex), voff = 0, so_off = 0;
    ID3D11Buffer *vbs[] = {vb};
    ID3D11Buffer *null_so[] = {nullptr};

    {
      Com<ID3D11GeometryShader> gs_a;
      CHECK_HR(
          T, c.device->CreateGeometryShaderWithStreamOutput(
                 dxbc_gs_so_norast, sizeof(dxbc_gs_so_norast), decl_a, 2, &stride, 1, D3D11_SO_NO_RASTERIZED_STREAM,
                 nullptr, &gs_a
             )
      );
      ID3D11Buffer *sos[] = {so_a};
      c.ctx->ClearState();
      c.ctx->OMSetRenderTargets(0, nullptr, nullptr);
      c.ctx->IASetInputLayout(il);
      c.ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_POINTLIST);
      c.ctx->IASetVertexBuffers(0, 1, vbs, &vstride, &voff);
      c.ctx->VSSetShader(vs, nullptr, 0);
      c.ctx->GSSetShader(gs_a, nullptr, 0);
      c.ctx->SOSetTargets(1, sos, &so_off);
      c.ctx->Draw(1, 0);
      c.ctx->SOSetTargets(1, null_so, &so_off);
      c.ctx->GSSetShader(nullptr, nullptr, 0);
      /* Release gs_a immediately before Flush/readback to exercise async shader compile lifetime */
    }
    {
      Com<ID3D11GeometryShader> gs_b;
      CHECK_HR(
          T, c.device->CreateGeometryShaderWithStreamOutput(
                 dxbc_gs_so_norast, sizeof(dxbc_gs_so_norast), decl_b, 1, &stride, 1, D3D11_SO_NO_RASTERIZED_STREAM,
                 nullptr, &gs_b
             )
      );
      ID3D11Buffer *sos[] = {so_b};
      c.ctx->GSSetShader(gs_b, nullptr, 0);
      c.ctx->SOSetTargets(1, sos, &so_off);
      c.ctx->Draw(1, 0);
      c.ctx->SOSetTargets(1, null_so, &so_off);
      c.ctx->ClearState();
    }
    auto rba = readback_buffer(c, so_a);
    auto rbb = readback_buffer(c, so_b);
    CHECK(T, rba.size() == 32 && rbb.size() == 32, return);
    const float *fa = reinterpret_cast<const float *>(rba.data());
    const float *fb = reinterpret_cast<const float *>(rbb.data());
    CHECK(
        T,
        approx_f(fa[0], 1.5f) && approx_f(fa[3], 7.0f) && approx_f(fa[4], 11.5f) && approx_f(fa[7], 8.0f) &&
            approx_f(fb[0], 0.25f) && approx_f(fb[3], 1.0f) && approx_f(fb[4], 0.5f) && approx_f(fb[7], 2.0f)
    );
  }

  /* 6. Multi-warp / multi-threadgroup SM 5.0 OSG5 GS-SO (Draw(100) + DrawIndexed(100)) */
  {
    const UINT N = 100;
    std::vector<Vertex> pts(N);
    std::vector<uint16_t> idx(N);
    for (UINT i = 0; i < N; ++i) {
      pts[i] = {{(float)i, (float)i * 0.5f}, {(float)i + 1.0f, (float)i + 2.0f}, {0.1f * i, 0.2f, 0.3f, 1.0f}};
      idx[i] = (uint16_t)(N - 1 - i);
    }
    D3D11_BUFFER_DESC mvbd{};
    mvbd.ByteWidth = N * sizeof(Vertex);
    mvbd.Usage = D3D11_USAGE_DEFAULT;
    mvbd.BindFlags = D3D11_BIND_VERTEX_BUFFER;
    D3D11_SUBRESOURCE_DATA mvinit{pts.data(), 0, 0};
    Com<ID3D11Buffer> mvb;
    CHECK_HR(T, c.device->CreateBuffer(&mvbd, &mvinit, &mvb));

    D3D11_BUFFER_DESC ibd{};
    ibd.ByteWidth = N * sizeof(uint16_t);
    ibd.Usage = D3D11_USAGE_DEFAULT;
    ibd.BindFlags = D3D11_BIND_INDEX_BUFFER;
    D3D11_SUBRESOURCE_DATA iinit{idx.data(), 0, 0};
    Com<ID3D11Buffer> ib;
    CHECK_HR(T, c.device->CreateBuffer(&ibd, &iinit, &ib));

    const D3D11_SO_DECLARATION_ENTRY decl[] = {
        {0, "POSITION", 0, 0, 3, 0},
        {0, "TEXCOORD", 0, 0, 1, 0},
        {0, "COLOR",    0, 0, 4, 0},
    };
    const UINT stride = 32;
    Com<ID3D11GeometryShader> gs;
    CHECK_HR(
        T, c.device->CreateGeometryShaderWithStreamOutput(
               dxbc_gs_so_norast, sizeof(dxbc_gs_so_norast), decl, 3, &stride, 1, D3D11_SO_NO_RASTERIZED_STREAM,
               nullptr, &gs
           )
    );

    auto so_draw = make_so_buf(2 * N * 32, -333.0f);
    auto so_idx = make_so_buf(2 * N * 32, -444.0f);
    CHECK(T, so_draw != nullptr && so_idx != nullptr, return);

    UINT vstride = sizeof(Vertex), voff = 0, so_off = 0;
    ID3D11Buffer *vbs[] = {mvb};
    ID3D11Buffer *sos_d[] = {so_draw};
    ID3D11Buffer *sos_i[] = {so_idx};
    ID3D11Buffer *null_so[] = {nullptr};

    c.ctx->ClearState();
    c.ctx->OMSetRenderTargets(0, nullptr, nullptr);
    c.ctx->IASetInputLayout(il);
    c.ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_POINTLIST);
    c.ctx->IASetVertexBuffers(0, 1, vbs, &vstride, &voff);
    c.ctx->VSSetShader(vs, nullptr, 0);
    c.ctx->GSSetShader(gs, nullptr, 0);
    c.ctx->SOSetTargets(1, sos_d, &so_off);
    c.ctx->Draw(N, 0);
    c.ctx->IASetIndexBuffer(ib, DXGI_FORMAT_R16_UINT, 0);
    c.ctx->SOSetTargets(1, sos_i, &so_off);
    c.ctx->DrawIndexed(N, 0, 0);
    c.ctx->SOSetTargets(1, null_so, &so_off);
    c.ctx->ClearState();

    auto rbd = readback_buffer(c, so_draw);
    auto rbi = readback_buffer(c, so_idx);
    CHECK(T, rbd.size() == 2 * N * 32 && rbi.size() == 2 * N * 32, return);
    const float *fd = reinterpret_cast<const float *>(rbd.data());
    const float *fi = reinterpret_cast<const float *>(rbi.data());
    bool ok_d = true, ok_i = true;
    for (UINT i = 0; i < N; ++i) {
      const float *p0 = fd + (i * 2) * 8;
      const float *p1 = fd + (i * 2 + 1) * 8;
      if (!approx_f(p0[0], (float)i) || !approx_f(p0[1], (float)i * 0.5f) || !approx_f(p0[3], (float)i + 1.0f) ||
          !approx_f(p1[0], (float)i + 10.0f) || !approx_f(p1[3], (float)i + 2.0f) || !approx_f(p1[4], 0.2f * i))
        ok_d = false;

      UINT v = idx[i];
      const float *q0 = fi + (i * 2) * 8;
      const float *q1 = fi + (i * 2 + 1) * 8;
      if (!approx_f(q0[0], (float)v) || !approx_f(q0[1], (float)v * 0.5f) || !approx_f(q0[3], (float)v + 1.0f) ||
          !approx_f(q1[0], (float)v + 10.0f) || !approx_f(q1[3], (float)v + 2.0f) || !approx_f(q1[4], 0.2f * v))
        ok_i = false;
    }
    CHECK(T, ok_d);
    CHECK(T, ok_i);
  }

  /* 7. NumEntries == 0 normal GS creation, nullptr ppGeometryShader -> S_FALSE,
   *    and invalid argument validation */
  {
    Com<ID3D11GeometryShader> gs_plain;
    CHECK_HR(
        T, c.device->CreateGeometryShaderWithStreamOutput(
               dxbc_gs_so_tri, sizeof(dxbc_gs_so_tri), nullptr, 0, nullptr, 0, 0, nullptr, &gs_plain
           )
    );
    CHECK(T, gs_plain != nullptr);

    Com<ID3D11GeometryShader> bad_gs;
    const D3D11_SO_DECLARATION_ENTRY good_decl[] = {{0, "POSITION", 0, 0, 3, 0}};
    const D3D11_SO_DECLARATION_ENTRY vs_decl[] = {{0, "SV_Position", 0, 0, 4, 0}};
    const D3D11_SO_DECLARATION_ENTRY bad_sem[] = {{0, "NONEXISTENT", 0, 0, 4, 0}};
    const D3D11_SO_DECLARATION_ENTRY bad_stream[] = {{1, "POSITION", 0, 0, 3, 0}};
    const D3D11_SO_DECLARATION_ENTRY bad_comp[] = {{0, "POSITION", 0, 3, 2, 0}};
    const UINT stride16 = 16;
    const UINT strides5[5] = {16, 16, 16, 16, 16};

    CHECK(
        T, c.device->CreateGeometryShaderWithStreamOutput(
               dxbc_gs_so_tri, sizeof(dxbc_gs_so_tri), nullptr, 0, nullptr, 0, 0, nullptr, nullptr
           ) == S_FALSE
    );
    CHECK(
        T, c.device->CreateGeometryShaderWithStreamOutput(
               dxbc_gs_so_norast, sizeof(dxbc_gs_so_norast), good_decl, 1, &stride16, 1, D3D11_SO_NO_RASTERIZED_STREAM,
               nullptr, nullptr
           ) == S_FALSE
    );
    CHECK(
        T, c.device->CreateGeometryShaderWithStreamOutput(
               dxbc_vs_pass, sizeof(dxbc_vs_pass), vs_decl, 1, &stride16, 1, D3D11_SO_NO_RASTERIZED_STREAM, nullptr,
               nullptr
           ) == S_FALSE
    );
    CHECK(
        T, c.device->CreateGeometryShaderWithStreamOutput(
               dxbc_gs_so_norast, sizeof(dxbc_gs_so_norast), good_decl, D3D11_SO_OUTPUT_COMPONENT_COUNT + 1, &stride16,
               1, D3D11_SO_NO_RASTERIZED_STREAM, nullptr, &bad_gs
           ) == E_INVALIDARG
    );
    CHECK(
        T, c.device->CreateGeometryShaderWithStreamOutput(
               dxbc_gs_so_norast, sizeof(dxbc_gs_so_norast), good_decl, 0x40000001u, &stride16, 1,
               D3D11_SO_NO_RASTERIZED_STREAM, nullptr, &bad_gs
           ) == E_INVALIDARG
    );
    CHECK(
        T, c.device->CreateGeometryShaderWithStreamOutput(
               dxbc_ps_color, sizeof(dxbc_ps_color), good_decl, 1, &stride16, 1, D3D11_SO_NO_RASTERIZED_STREAM,
               nullptr, nullptr
           ) == E_INVALIDARG
    );
    CHECK(
        T, c.device->CreateGeometryShaderWithStreamOutput(
               dxbc_vs_pass, sizeof(dxbc_vs_pass), nullptr, 0, nullptr, 0, D3D11_SO_NO_RASTERIZED_STREAM, nullptr,
               nullptr
           ) == E_INVALIDARG
    );

    CHECK(
        T, c.device->CreateGeometryShaderWithStreamOutput(
               nullptr, 0, good_decl, 1, &stride16, 1, D3D11_SO_NO_RASTERIZED_STREAM, nullptr, &bad_gs
           ) == E_INVALIDARG
    );
    CHECK(
        T, c.device->CreateGeometryShaderWithStreamOutput(
               dxbc_gs_so_norast, sizeof(dxbc_gs_so_norast), nullptr, 1, &stride16, 1, D3D11_SO_NO_RASTERIZED_STREAM,
               nullptr, &bad_gs
           ) == E_INVALIDARG
    );
    CHECK(
        T, c.device->CreateGeometryShaderWithStreamOutput(
               dxbc_gs_so_norast, sizeof(dxbc_gs_so_norast), good_decl, 1, strides5, 5, D3D11_SO_NO_RASTERIZED_STREAM,
               nullptr, &bad_gs
           ) == E_INVALIDARG
    );
    CHECK(
        T, c.device->CreateGeometryShaderWithStreamOutput(
               dxbc_gs_so_norast, sizeof(dxbc_gs_so_norast), good_decl, 1, nullptr, 1, D3D11_SO_NO_RASTERIZED_STREAM,
               nullptr, &bad_gs
           ) == E_INVALIDARG
    );
    CHECK(
        T, c.device->CreateGeometryShaderWithStreamOutput(
               dxbc_gs_so_norast, sizeof(dxbc_gs_so_norast), good_decl, 1, &stride16, 1, 4, nullptr, &bad_gs
           ) == E_INVALIDARG
    );
    CHECK(
        T, c.device->CreateGeometryShaderWithStreamOutput(
               dxbc_gs_so_norast, sizeof(dxbc_gs_so_norast), bad_sem, 1, &stride16, 1, D3D11_SO_NO_RASTERIZED_STREAM,
               nullptr, &bad_gs
           ) == E_INVALIDARG
    );
    CHECK(
        T, c.device->CreateGeometryShaderWithStreamOutput(
               dxbc_gs_so_norast, sizeof(dxbc_gs_so_norast), bad_stream, 1, &stride16, 1, D3D11_SO_NO_RASTERIZED_STREAM,
               nullptr, &bad_gs
           ) == E_INVALIDARG
    );
    CHECK(
        T, c.device->CreateGeometryShaderWithStreamOutput(
               dxbc_gs_so_norast, sizeof(dxbc_gs_so_norast), bad_comp, 1, &stride16, 1, D3D11_SO_NO_RASTERIZED_STREAM,
               nullptr, &bad_gs
           ) == E_INVALIDARG
    );
  }
}

static void
test_shared_mutable_srgb_views(Ctx &c) {
  const char *T = "shared_mutable_srgb_views";
  const UINT W = 16, H = 16;

  auto run_pair = [&](DXGI_FORMAT base_fmt, DXGI_FORMAT srgb_fmt, bool bgra_order, const char *label) {
    D3D11_TEXTURE2D_DESC td = {};
    td.Width = W;
    td.Height = H;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = base_fmt;
    td.SampleDesc = {1, 0};
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
    td.MiscFlags = D3D11_RESOURCE_MISC_SHARED;

    Com<ID3D11Texture2D> tex;
    HRESULT hr = c.device->CreateTexture2D(&td, nullptr, &tex);
    CHECK(label, SUCCEEDED(hr) && tex, return);

    // 1. Producer sRGB RTV on UNORM shared backbuffer (DXGI flip-model linear->sRGB contract)
    D3D11_RENDER_TARGET_VIEW_DESC rtvd = {};
    rtvd.Format = srgb_fmt;
    rtvd.ViewDimension = D3D11_RTV_DIMENSION_TEXTURE2D;
    Com<ID3D11RenderTargetView> srgb_rtv;
    hr = c.device->CreateRenderTargetView(tex, &rtvd, &srgb_rtv);
    CHECK(label, SUCCEEDED(hr) && srgb_rtv, return);

    // Render a fullscreen quad with linear (0.5, 0.25, 0.0, 1.0) through the sRGB RTV:
    // hardware sRGB encoding must write ~188, ~137, 0, 255 (NOT 128, 64, 0, 255).
    Vertex quad[6];
    memcpy(quad, kQuadFull, sizeof(quad));
    for (auto &v : quad) {
      v.color[0] = 0.5f;
      v.color[1] = 0.25f;
      v.color[2] = 0.0f;
      v.color[3] = 1.0f;
    }
    Com<ID3D11Buffer> vb;
    D3D11_BUFFER_DESC vbd = {sizeof(quad), D3D11_USAGE_IMMUTABLE, D3D11_BIND_VERTEX_BUFFER, 0, 0, 0};
    D3D11_SUBRESOURCE_DATA vinit = {quad, 0, 0};
    CHECK(label, SUCCEEDED(c.device->CreateBuffer(&vbd, &vinit, &vb)), return);
    Com<ID3D11VertexShader> vs;
    Com<ID3D11PixelShader> ps;
    Com<ID3D11InputLayout> il;
    CHECK(label, SUCCEEDED(c.device->CreateVertexShader(dxbc_vs_pass, sizeof(dxbc_vs_pass), nullptr, &vs)), return);
    CHECK(label, SUCCEEDED(c.device->CreatePixelShader(dxbc_ps_color, sizeof(dxbc_ps_color), nullptr, &ps)), return);
    CHECK(label, SUCCEEDED(c.device->CreateInputLayout(kLayout, 3, dxbc_vs_pass, sizeof(dxbc_vs_pass), &il)), return);

    const float zero[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    c.ctx->ClearRenderTargetView(srgb_rtv, zero);
    ID3D11RenderTargetView *rtvs[1] = {srgb_rtv};
    c.ctx->OMSetRenderTargets(1, rtvs, nullptr);
    D3D11_VIEWPORT vp = {0, 0, (float)W, (float)H, 0.0f, 1.0f};
    c.ctx->RSSetViewports(1, &vp);
    c.ctx->IASetInputLayout(il);
    UINT stride = sizeof(Vertex), off = 0;
    ID3D11Buffer *vbs[1] = {vb};
    c.ctx->IASetVertexBuffers(0, 1, vbs, &stride, &off);
    c.ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    c.ctx->VSSetShader(vs, nullptr, 0);
    c.ctx->PSSetShader(ps, nullptr, 0);
    c.ctx->Draw(6, 0);
    ID3D11RenderTargetView *null_rtv[1] = {nullptr};
    c.ctx->OMSetRenderTargets(1, null_rtv, nullptr);

    auto img = readback_tex2d(c, tex, 0, 4);
    CHECK(label, img.size() == W * H * 4, return);
    uint8_t exp0 = bgra_order ? 0 : 188;
    uint8_t exp1 = 137;
    uint8_t exp2 = bgra_order ? 188 : 0;
    CHECK(label, px_eq(img, W, 8, 8, exp0, exp1, exp2, 255, 2), log_px(img, W, 8, 8, label));

    // 2. Producer sRGB SRV + UNORM RTV on the same shared texture
    D3D11_SHADER_RESOURCE_VIEW_DESC srvd = {};
    srvd.Format = srgb_fmt;
    srvd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
    srvd.Texture2D = {0, 1};
    Com<ID3D11ShaderResourceView> srgb_srv;
    CHECK(label, SUCCEEDED(c.device->CreateShaderResourceView(tex, &srvd, &srgb_srv)) && srgb_srv);

    rtvd.Format = base_fmt;
    Com<ID3D11RenderTargetView> unorm_rtv;
    CHECK(label, SUCCEEDED(c.device->CreateRenderTargetView(tex, &rtvd, &unorm_rtv)) && unorm_rtv);
    const float half[4] = {0.5f, 0.25f, 0.0f, 1.0f};
    c.ctx->ClearRenderTargetView(unorm_rtv, half);
    auto img_unorm = readback_tex2d(c, tex, 0, 4);
    CHECK(label, img_unorm.size() == W * H * 4, return);
    uint8_t u0 = bgra_order ? 0 : 128;
    uint8_t u1 = 64;
    uint8_t u2 = bgra_order ? 128 : 0;
    CHECK(label, px_eq(img_unorm, W, 8, 8, u0, u1, u2, 255, 2), log_px(img_unorm, W, 8, 8, label));

    // 3. Consumer OpenSharedResource must also accept sRGB RTV & SRV cleanly under MTL_DEBUG_LAYER=1
    Com<IDXGIResource> dxgi_res;
    CHECK(label, SUCCEEDED(tex->QueryInterface(__uuidof(IDXGIResource), (void **)&dxgi_res)) && dxgi_res, return);
    HANDLE shared_handle = nullptr;
    CHECK(label, SUCCEEDED(dxgi_res->GetSharedHandle(&shared_handle)) && shared_handle != nullptr, return);
    Com<ID3D11Texture2D> imported;
    CHECK(
        label,
        SUCCEEDED(c.device->OpenSharedResource(shared_handle, __uuidof(ID3D11Texture2D), (void **)&imported)) &&
            imported,
        return
    );
    rtvd.Format = srgb_fmt;
    Com<ID3D11RenderTargetView> imp_srgb_rtv;
    CHECK(label, SUCCEEDED(c.device->CreateRenderTargetView(imported, &rtvd, &imp_srgb_rtv)) && imp_srgb_rtv);
    Com<ID3D11ShaderResourceView> imp_srgb_srv;
    CHECK(label, SUCCEEDED(c.device->CreateShaderResourceView(imported, &srvd, &imp_srgb_srv)) && imp_srgb_srv);
    c.ctx->ClearRenderTargetView(imp_srgb_rtv, half);
    auto img_imp = readback_tex2d(c, imported, 0, 4);
    CHECK(label, img_imp.size() == W * H * 4, return);
    CHECK(label, px_eq(img_imp, W, 8, 8, exp0, exp1, exp2, 255, 2), log_px(img_imp, W, 8, 8, label));

    // 4. Negative gates: cross-family / non-sRGB casts and sRGB UAV must still fail E_INVALIDARG
    rtvd.Format = (base_fmt == DXGI_FORMAT_R8G8B8A8_UNORM) ? DXGI_FORMAT_B8G8R8A8_UNORM : DXGI_FORMAT_R8G8B8A8_UNORM;
    Com<ID3D11RenderTargetView> bad_rtv;
    CHECK(label, c.device->CreateRenderTargetView(tex, &rtvd, &bad_rtv) == E_INVALIDARG && !bad_rtv);
    rtvd.Format = DXGI_FORMAT_R8G8B8A8_UINT;
    CHECK(label, c.device->CreateRenderTargetView(tex, &rtvd, &bad_rtv) == E_INVALIDARG && !bad_rtv);
    srvd.Format = DXGI_FORMAT_R8G8B8A8_UINT;
    Com<ID3D11ShaderResourceView> bad_srv;
    CHECK(label, c.device->CreateShaderResourceView(tex, &srvd, &bad_srv) == E_INVALIDARG && !bad_srv);
  };

  run_pair(DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, false, "shared_rgba8_unorm_to_srgb");
  run_pair(DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_B8G8R8A8_UNORM_SRGB, true, "shared_bgra8_unorm_to_srgb");
  run_pair(DXGI_FORMAT_B8G8R8X8_UNORM, DXGI_FORMAT_B8G8R8X8_UNORM_SRGB, true, "shared_bgrx8_unorm_to_srgb");

  // Non-shared UNORM texture must still reject sRGB RTV & SRV strictly per D3D11 spec
  D3D11_TEXTURE2D_DESC td = {};
  td.Width = W;
  td.Height = H;
  td.MipLevels = 1;
  td.ArraySize = 1;
  td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
  td.SampleDesc = {1, 0};
  td.Usage = D3D11_USAGE_DEFAULT;
  td.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
  Com<ID3D11Texture2D> non_shared;
  CHECK(T, SUCCEEDED(c.device->CreateTexture2D(&td, nullptr, &non_shared)) && non_shared, return);
  D3D11_RENDER_TARGET_VIEW_DESC rtvd = {};
  rtvd.Format = DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
  rtvd.ViewDimension = D3D11_RTV_DIMENSION_TEXTURE2D;
  Com<ID3D11RenderTargetView> bad_rtv;
  CHECK(T, c.device->CreateRenderTargetView(non_shared, &rtvd, &bad_rtv) == E_INVALIDARG && !bad_rtv);
  D3D11_SHADER_RESOURCE_VIEW_DESC srvd = {};
  srvd.Format = DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
  srvd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
  srvd.Texture2D = {0, 1};
  Com<ID3D11ShaderResourceView> bad_srv;
  CHECK(T, c.device->CreateShaderResourceView(non_shared, &srvd, &bad_srv) == E_INVALIDARG && !bad_srv);
}

/* Regression tests covering hot-path binding/retention invariants:
 *  - Per-chunk resource retention when CB/VB/IB/SRV/Sampler objects are
 *    replaced, unbound, ClearState()'d, hazard-unbound, or state-swapped and
 *    immediately released before Flush (both within one chunk and across chunks).
 *  - ClearState() followed by rebinding the identical objects.
 *  - Dynamic Map(WRITE_DISCARD) across >128 suballocations/page rollovers,
 *    UpdateSubresource1(DISCARD), and DeferredContext replay after caller release.
 *  - Input-layout slot-mask transitions and CreateInputLayout cache hits.
 *  - Single-pass render-encoder state deduplication toggling A -> B -> A. */
static void
test_hotpath_binding_and_retention(Ctx &c) {
  const char *T = "hotpath_binding_retention";
  const UINT W = 16, H = 16;

  D3D11_TEXTURE2D_DESC rtd = {};
  rtd.Width = W;
  rtd.Height = H;
  rtd.MipLevels = 1;
  rtd.ArraySize = 1;
  rtd.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
  rtd.SampleDesc = {1, 0};
  rtd.Usage = D3D11_USAGE_DEFAULT;
  rtd.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;

  Com<ID3D11Texture2D> rt_a, rt_b;
  Com<ID3D11RenderTargetView> rtv_a, rtv_b;
  CHECK_HR(T, c.device->CreateTexture2D(&rtd, nullptr, &rt_a));
  CHECK_HR(T, c.device->CreateTexture2D(&rtd, nullptr, &rt_b));
  CHECK_HR(T, c.device->CreateRenderTargetView(rt_a, nullptr, &rtv_a));
  CHECK_HR(T, c.device->CreateRenderTargetView(rt_b, nullptr, &rtv_b));

  Com<ID3D11VertexShader> vs;
  Com<ID3D11PixelShader> ps_cb, ps_tex, ps_col;
  Com<ID3D11InputLayout> il, il_dup, il_two_slots;
  CHECK_HR(T, c.device->CreateVertexShader(dxbc_vs_pass, sizeof(dxbc_vs_pass), nullptr, &vs));
  CHECK_HR(T, c.device->CreatePixelShader(dxbc_ps_cbuf, sizeof(dxbc_ps_cbuf), nullptr, &ps_cb));
  CHECK_HR(T, c.device->CreatePixelShader(dxbc_ps_tex, sizeof(dxbc_ps_tex), nullptr, &ps_tex));
  CHECK_HR(T, c.device->CreatePixelShader(dxbc_ps_color, sizeof(dxbc_ps_color), nullptr, &ps_col));
  CHECK_HR(T, c.device->CreateInputLayout(kLayout, 3, dxbc_vs_pass, sizeof(dxbc_vs_pass), &il));
  CHECK_HR(T, c.device->CreateInputLayout(kLayout, 3, dxbc_vs_pass, sizeof(dxbc_vs_pass), &il_dup));
  const D3D11_INPUT_ELEMENT_DESC kLayoutTwoSlots[] = {
      {"POSITION", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 0, D3D11_INPUT_PER_VERTEX_DATA, 0},
      {"TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 8, D3D11_INPUT_PER_VERTEX_DATA, 0},
      {"COLOR", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 1, 0, D3D11_INPUT_PER_VERTEX_DATA, 0},
  };
  CHECK_HR(T, c.device->CreateInputLayout(kLayoutTwoSlots, 3, dxbc_vs_pass, sizeof(dxbc_vs_pass), &il_two_slots));

  auto make_solid_tex = [&](uint8_t r, uint8_t g, uint8_t b, uint8_t a, ID3D11Texture2D **out_t,
                            ID3D11ShaderResourceView **out_v, UINT bind_flags = D3D11_BIND_SHADER_RESOURCE) {
    uint32_t px[4] = {};
    uint32_t val = (uint32_t)r | ((uint32_t)g << 8) | ((uint32_t)b << 16) | ((uint32_t)a << 24);
    for (int i = 0; i < 4; i++)
      px[i] = val;
    D3D11_TEXTURE2D_DESC td = {};
    td.Width = 2;
    td.Height = 2;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    td.SampleDesc = {1, 0};
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = bind_flags;
    D3D11_SUBRESOURCE_DATA init = {px, 8, 0};
    HRESULT hr = c.device->CreateTexture2D(&td, &init, out_t);
    if (FAILED(hr))
      return hr;
    return c.device->CreateShaderResourceView(*out_t, nullptr, out_v);
  };

  auto make_vb = [&](const Vertex *verts, UINT count, ID3D11Buffer **out_b) {
    D3D11_BUFFER_DESC bd = {};
    bd.ByteWidth = count * sizeof(Vertex);
    bd.Usage = D3D11_USAGE_DEFAULT;
    bd.BindFlags = D3D11_BIND_VERTEX_BUFFER;
    D3D11_SUBRESOURCE_DATA init = {verts, 0, 0};
    return c.device->CreateBuffer(&bd, &init, out_b);
  };

  auto make_ib = [&](ID3D11Buffer **out_b) {
    uint32_t idx[6] = {0, 1, 2, 3, 4, 5};
    D3D11_BUFFER_DESC bd = {};
    bd.ByteWidth = sizeof(idx);
    bd.Usage = D3D11_USAGE_DEFAULT;
    bd.BindFlags = D3D11_BIND_INDEX_BUFFER;
    D3D11_SUBRESOURCE_DATA init = {idx, 0, 0};
    return c.device->CreateBuffer(&bd, &init, out_b);
  };

  auto make_cb = [&](float r, float g, float b, float a, D3D11_USAGE usage, UINT cpu_flags, ID3D11Buffer **out_b) {
    float data[4] = {r, g, b, a};
    D3D11_BUFFER_DESC bd = {};
    bd.ByteWidth = 256;
    bd.Usage = usage;
    bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    bd.CPUAccessFlags = cpu_flags;
    D3D11_SUBRESOURCE_DATA init = {data, 0, 0};
    return c.device->CreateBuffer(&bd, &init, out_b);
  };

  D3D11_VIEWPORT vp = {0, 0, (float)W, (float)H, 0.0f, 1.0f};
  const UINT stride = sizeof(Vertex);
  const UINT zero = 0;
  const float clear0[4] = {0, 0, 0, 1};

  /* 1. Same-chunk replace + immediate caller release (CB, VB, IB, 6 SRVs, Sampler) */
  {
    ID3D11RenderTargetView *r_a = rtv_a;
    ID3D11RenderTargetView *r_b = rtv_b;
    c.ctx->ClearRenderTargetView(rtv_a, clear0);
    c.ctx->ClearRenderTargetView(rtv_b, clear0);
    c.ctx->RSSetViewports(1, &vp);
    c.ctx->IASetInputLayout(il);
    c.ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    c.ctx->VSSetShader(vs, nullptr, 0);
    c.ctx->PSSetShader(ps_tex, nullptr, 0);

    {
      Com<ID3D11Buffer> vb1, ib1;
      Com<ID3D11Texture2D> t1[6];
      Com<ID3D11ShaderResourceView> srv1[6];
      Com<ID3D11SamplerState> samp1;
      CHECK_HR(T, make_vb(kQuadFull, 6, &vb1));
      CHECK_HR(T, make_ib(&ib1));
      for (int i = 0; i < 6; i++)
        CHECK_HR(T, make_solid_tex(0, 255, 0, 255, &t1[i], &srv1[i]));
      D3D11_SAMPLER_DESC sd = {};
      sd.Filter = D3D11_FILTER_MIN_MAG_MIP_POINT;
      sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
      sd.MaxLOD = D3D11_FLOAT32_MAX;
      CHECK_HR(T, c.device->CreateSamplerState(&sd, &samp1));

      ID3D11Buffer *vbp = vb1;
      ID3D11ShaderResourceView *srvs[6] = {srv1[0], srv1[1], srv1[2], srv1[3], srv1[4], srv1[5]};
      ID3D11SamplerState *sp = samp1;
      c.ctx->OMSetRenderTargets(1, &r_a, nullptr);
      c.ctx->IASetVertexBuffers(0, 1, &vbp, &stride, &zero);
      c.ctx->IASetIndexBuffer(ib1, DXGI_FORMAT_R32_UINT, 0);
      c.ctx->PSSetShaderResources(0, 6, srvs);
      c.ctx->PSSetSamplers(0, 1, &sp);
      c.ctx->DrawIndexed(6, 0, 0);

      /* Replace every slot with a new set in the SAME chunk before scope drops set 1! */
      Com<ID3D11Buffer> vb2, ib2;
      Com<ID3D11Texture2D> t2;
      Com<ID3D11ShaderResourceView> srv2;
      CHECK_HR(T, make_vb(kQuadFull, 6, &vb2));
      CHECK_HR(T, make_ib(&ib2));
      CHECK_HR(T, make_solid_tex(255, 0, 0, 255, &t2, &srv2));
      ID3D11Buffer *vbp2 = vb2;
      ID3D11ShaderResourceView *srvs2[6] = {srv2, nullptr, nullptr, nullptr, nullptr, nullptr};
      c.ctx->OMSetRenderTargets(1, &r_b, nullptr);
      c.ctx->IASetVertexBuffers(0, 1, &vbp2, &stride, &zero);
      c.ctx->IASetIndexBuffer(ib2, DXGI_FORMAT_R32_UINT, 0);
      c.ctx->PSSetShaderResources(0, 6, srvs2);
      c.ctx->DrawIndexed(6, 0, 0);

      /* Flush chunk 1 while set 2 stays bound in state_ (cross-chunk retention test below) */
      c.ctx->Flush();
    } /* <-- set 1 AND set 2 caller COM refs are ALL released here! */

    /* Chunk 2: Draw using set 2 (still bound in state_ from chunk 1), then ClearState()
     * BEFORE Flush -> drops state_'s last COM ref to set 2 while chunk 2 is unsubmitted! */
    c.ctx->ClearRenderTargetView(rtv_b, clear0);
    c.ctx->DrawIndexed(6, 0, 0);
    c.ctx->ClearState();
    c.ctx->Flush();

    auto img_a = readback_tex2d(c, rt_a, 0, 4);
    auto img_b = readback_tex2d(c, rt_b, 0, 4);
    CHECK("hotpath_same_chunk_release", img_a.size() == W * H * 4 && px_eq(img_a, W, 8, 8, 0, 255, 0, 255, 2));
    CHECK("hotpath_cross_chunk_clearstate_release", img_b.size() == W * H * 4 && px_eq(img_b, W, 8, 8, 255, 0, 0, 255, 2));
  }

  /* 2. Hazard-unbind retention (OMSetRenderTargets unbinding RTV-capable SRV) + immediate release */
  {
    c.ctx->ClearRenderTargetView(rtv_a, clear0);
    ID3D11RenderTargetView *r_a = rtv_a;
    c.ctx->OMSetRenderTargets(1, &r_a, nullptr);
    c.ctx->RSSetViewports(1, &vp);
    c.ctx->IASetInputLayout(il);
    c.ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    c.ctx->VSSetShader(vs, nullptr, 0);
    c.ctx->PSSetShader(ps_tex, nullptr, 0);
    {
      Com<ID3D11Buffer> vb;
      Com<ID3D11Texture2D> haz_tex;
      Com<ID3D11ShaderResourceView> haz_srv;
      Com<ID3D11RenderTargetView> haz_rtv;
      CHECK_HR(T, make_vb(kQuadFull, 6, &vb));
      CHECK_HR(T, make_solid_tex(0, 0, 255, 255, &haz_tex, &haz_srv,
                                 D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET));
      CHECK_HR(T, c.device->CreateRenderTargetView(haz_tex, nullptr, &haz_rtv));
      ID3D11Buffer *vbp = vb;
      ID3D11ShaderResourceView *sp = haz_srv;
      c.ctx->IASetVertexBuffers(0, 1, &vbp, &stride, &zero);
      c.ctx->PSSetShaderResources(0, 1, &sp);
      c.ctx->Draw(6, 0);
      /* Binding haz_rtv forces ResolveSRVHazard to unbind haz_srv before Flush */
      ID3D11RenderTargetView *hr = haz_rtv;
      c.ctx->OMSetRenderTargets(1, &hr, nullptr);
    } /* <-- haz_srv/haz_tex caller refs dropped before Flush */
    c.ctx->ClearState();
    c.ctx->Flush();
    auto img = readback_tex2d(c, rt_a, 0, 4);
    CHECK("hotpath_hazard_unbind_release", img.size() == W * H * 4 && px_eq(img, W, 8, 8, 0, 0, 255, 255, 2));
  }

  /* 3. ClearState() + exact same object rebind + SwapDeviceContextState(..., nullptr) */
  {
    Com<ID3D11Buffer> vb, cb_g, cb_r;
    CHECK_HR(T, make_vb(kQuadFull, 6, &vb));
    CHECK_HR(T, make_cb(0.0f, 1.0f, 0.0f, 1.0f, D3D11_USAGE_DEFAULT, 0, &cb_g));
    CHECK_HR(T, make_cb(1.0f, 0.0f, 0.0f, 1.0f, D3D11_USAGE_DEFAULT, 0, &cb_r));
    ID3D11Buffer *vbp = vb;
    ID3D11Buffer *cbp = cb_g;
    ID3D11RenderTargetView *r_a = rtv_a;

    auto bind_all = [&](ID3D11Buffer *cb) {
      c.ctx->OMSetRenderTargets(1, &r_a, nullptr);
      c.ctx->RSSetViewports(1, &vp);
      c.ctx->IASetInputLayout(il);
      c.ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
      c.ctx->VSSetShader(vs, nullptr, 0);
      c.ctx->PSSetShader(ps_cb, nullptr, 0);
      c.ctx->IASetVertexBuffers(0, 1, &vbp, &stride, &zero);
      c.ctx->PSSetConstantBuffers(0, 1, &cb);
    };

    c.ctx->ClearRenderTargetView(rtv_a, clear0);
    bind_all(cb_g);
    c.ctx->Draw(6, 0);
    c.ctx->ClearState();
    c.ctx->ClearRenderTargetView(rtv_a, clear0);
    /* Rebind exact same objects after ClearState() */
    bind_all(cb_g);
    c.ctx->Draw(6, 0);
    auto img1 = readback_tex2d(c, rt_a, 0, 4);
    CHECK("hotpath_clearstate_same_rebind", img1.size() == W * H * 4 && px_eq(img1, W, 8, 8, 0, 255, 0, 255, 2));

    /* SwapDeviceContextState(stateB, nullptr) destroys previous state while chunk is in flight */
    Com<ID3D11Device1> dev1;
    Com<ID3D11DeviceContext1> ctx1;
    if (SUCCEEDED(c.device->QueryInterface(__uuidof(ID3D11Device1), (void **)&dev1)) &&
        SUCCEEDED(c.ctx->QueryInterface(__uuidof(ID3D11DeviceContext1), (void **)&ctx1))) {
      D3D_FEATURE_LEVEL fl = c.fl;
      Com<ID3DDeviceContextState> state_b;
      CHECK_HR(T, dev1->CreateDeviceContextState(0, &fl, 1, D3D11_SDK_VERSION, __uuidof(ID3D11Device), nullptr, &state_b));
      c.ctx->ClearRenderTargetView(rtv_a, clear0);
      c.ctx->ClearRenderTargetView(rtv_b, clear0);
      {
        Com<ID3D11Buffer> temp_cb;
        CHECK_HR(T, make_cb(0.0f, 1.0f, 1.0f, 1.0f, D3D11_USAGE_DEFAULT, 0, &temp_cb));
        bind_all(temp_cb);
        c.ctx->Draw(6, 0);
        ctx1->SwapDeviceContextState(state_b, nullptr);
      } /* <-- temp_cb destroyed after SwapDeviceContextState(..., nullptr) before Flush */
      ID3D11RenderTargetView *r_b = rtv_b;
      c.ctx->OMSetRenderTargets(1, &r_b, nullptr);
      c.ctx->RSSetViewports(1, &vp);
      c.ctx->IASetInputLayout(il);
      c.ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
      c.ctx->VSSetShader(vs, nullptr, 0);
      c.ctx->PSSetShader(ps_cb, nullptr, 0);
      c.ctx->IASetVertexBuffers(0, 1, &vbp, &stride, &zero);
      ID3D11Buffer *cbr = cb_r;
      c.ctx->PSSetConstantBuffers(0, 1, &cbr);
      c.ctx->Draw(6, 0);
      auto img_sw_a = readback_tex2d(c, rt_a, 0, 4);
      auto img_sw_b = readback_tex2d(c, rt_b, 0, 4);
      CHECK("hotpath_swap_state_a", img_sw_a.size() == W * H * 4 && px_eq(img_sw_a, W, 8, 8, 0, 255, 255, 255, 2));
      CHECK("hotpath_swap_state_b", img_sw_b.size() == W * H * 4 && px_eq(img_sw_b, W, 8, 8, 255, 0, 0, 255, 2));
    }
    (void)cbp;
  }

  /* 4. Dynamic Map(DISCARD) >135x in one chunk + UpdateSubresource1(DISCARD) + Deferred replay */
  {
    Com<ID3D11Buffer> vb, cb_dyn, cb_def;
    CHECK_HR(T, make_vb(kQuadFull, 6, &vb));
    CHECK_HR(T, make_cb(0, 0, 0, 1, D3D11_USAGE_DYNAMIC, D3D11_CPU_ACCESS_WRITE, &cb_dyn));
    CHECK_HR(T, make_cb(0, 0, 0, 1, D3D11_USAGE_DEFAULT, 0, &cb_def));

    c.ctx->ClearState();
    c.ctx->ClearRenderTargetView(rtv_a, clear0);
    ID3D11RenderTargetView *r_a = rtv_a;
    ID3D11Buffer *vbp = vb;
    ID3D11Buffer *cbd = cb_dyn;
    c.ctx->OMSetRenderTargets(1, &r_a, nullptr);
    c.ctx->RSSetViewports(1, &vp);
    c.ctx->IASetInputLayout(il);
    c.ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    c.ctx->VSSetShader(vs, nullptr, 0);
    c.ctx->PSSetShader(ps_cb, nullptr, 0);
    c.ctx->IASetVertexBuffers(0, 1, &vbp, &stride, &zero);
    c.ctx->PSSetConstantBuffers(0, 1, &cbd);

    bool dyn_map_ok = true;
    for (int i = 0; i < 140; i++) {
      D3D11_MAPPED_SUBRESOURCE m = {};
      if (FAILED(c.ctx->Map(cb_dyn, 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) {
        dyn_map_ok = false;
        break;
      }
      float col[4] = {(i == 139) ? 1.0f : 0.0f, (i == 139) ? 0.5f : 0.0f, 0.25f, 1.0f};
      memcpy(m.pData, col, sizeof(col));
      c.ctx->Unmap(cb_dyn, 0);
      c.ctx->Draw(6, 0);
    }
    CHECK("hotpath_dynamic_140_discards_map", dyn_map_ok);
    auto img_dyn = readback_tex2d(c, rt_a, 0, 4);
    CHECK("hotpath_dynamic_140_discards", img_dyn.size() == W * H * 4 && px_eq(img_dyn, W, 8, 8, 255, 128, 64, 255, 3));

    /* UpdateSubresource1(DISCARD) fast path on DEFAULT CB */
    Com<ID3D11DeviceContext1> ctx1;
    CHECK_HR(T, c.ctx->QueryInterface(__uuidof(ID3D11DeviceContext1), (void **)&ctx1));
    ID3D11Buffer *cbf = cb_def;
    c.ctx->PSSetConstantBuffers(0, 1, &cbf);
    for (int i = 0; i < 70; i++) {
      float col[4] = {0.25f, (i == 69) ? 1.0f : 0.0f, 0.5f, 1.0f};
      ctx1->UpdateSubresource1(cb_def, 0, nullptr, col, 0, 0, D3D11_COPY_DISCARD);
      c.ctx->Draw(6, 0);
    }
    auto img_upd = readback_tex2d(c, rt_a, 0, 4);
    CHECK("hotpath_update_subresource1_70", img_upd.size() == W * H * 4 && px_eq(img_upd, W, 8, 8, 64, 255, 128, 255, 3));

    /* Deferred command list replay after caller releases all bound resources */
    Com<ID3D11DeviceContext> def_ctx;
    Com<ID3D11CommandList> cmdlist;
    CHECK_HR(T, c.device->CreateDeferredContext(0, &def_ctx));
    {
      Com<ID3D11Buffer> d_vb, d_ib, d_cb;
      CHECK_HR(T, make_vb(kQuadFull, 6, &d_vb));
      CHECK_HR(T, make_ib(&d_ib));
      CHECK_HR(T, make_cb(0.5f, 0.25f, 1.0f, 1.0f, D3D11_USAGE_DEFAULT, 0, &d_cb));
      ID3D11Buffer *dv = d_vb, *dc = d_cb;
      def_ctx->OMSetRenderTargets(1, &r_a, nullptr);
      def_ctx->RSSetViewports(1, &vp);
      def_ctx->IASetInputLayout(il);
      def_ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
      def_ctx->VSSetShader(vs, nullptr, 0);
      def_ctx->PSSetShader(ps_cb, nullptr, 0);
      def_ctx->IASetVertexBuffers(0, 1, &dv, &stride, &zero);
      def_ctx->IASetIndexBuffer(d_ib, DXGI_FORMAT_R32_UINT, 0);
      def_ctx->PSSetConstantBuffers(0, 1, &dc);
      def_ctx->DrawIndexed(6, 0, 0);
      CHECK_HR(T, def_ctx->FinishCommandList(FALSE, &cmdlist));
    } /* <-- d_vb, d_ib, d_cb caller refs released before ExecuteCommandList! */
    c.ctx->ClearRenderTargetView(rtv_a, clear0);
    c.ctx->ExecuteCommandList(cmdlist, TRUE);
    auto img_def1 = readback_tex2d(c, rt_a, 0, 4);
    c.ctx->ClearRenderTargetView(rtv_a, clear0);
    c.ctx->ExecuteCommandList(cmdlist, FALSE);
    auto img_def2 = readback_tex2d(c, rt_a, 0, 4);
    CHECK("hotpath_deferred_replay_restore_true", img_def1.size() == W * H * 4 && px_eq(img_def1, W, 8, 8, 128, 64, 255, 255, 3));
    CHECK("hotpath_deferred_replay_restore_false", img_def2.size() == W * H * 4 && px_eq(img_def2, W, 8, 8, 128, 64, 255, 255, 3));
  }

  /* 5. Input layout slot-mask switching & single-pass Metal state dedup (A -> B -> A) */
  {
    Com<ID3D11Buffer> vb_pos, vb_col;
    CHECK_HR(T, make_vb(kQuadFull, 6, &vb_pos));
    float cols[6 * 4];
    for (int i = 0; i < 6; i++) {
      cols[i * 4 + 0] = 0.0f;
      cols[i * 4 + 1] = 1.0f;
      cols[i * 4 + 2] = 0.0f;
      cols[i * 4 + 3] = 1.0f;
    }
    D3D11_BUFFER_DESC bd = {};
    bd.ByteWidth = sizeof(cols);
    bd.Usage = D3D11_USAGE_DEFAULT;
    bd.BindFlags = D3D11_BIND_VERTEX_BUFFER;
    D3D11_SUBRESOURCE_DATA init = {cols, 0, 0};
    CHECK_HR(T, c.device->CreateBuffer(&bd, &init, &vb_col));

    D3D11_RASTERIZER_DESC rd = {};
    rd.FillMode = D3D11_FILL_SOLID;
    rd.CullMode = D3D11_CULL_NONE;
    rd.DepthClipEnable = TRUE;
    Com<ID3D11RasterizerState> rs_none, rs_front;
    CHECK_HR(T, c.device->CreateRasterizerState(&rd, &rs_none));
    rd.CullMode = D3D11_CULL_FRONT;
    CHECK_HR(T, c.device->CreateRasterizerState(&rd, &rs_front));

    D3D11_BLEND_DESC bsd = {};
    bsd.RenderTarget[0].BlendEnable = TRUE;
    bsd.RenderTarget[0].SrcBlend = D3D11_BLEND_BLEND_FACTOR;
    bsd.RenderTarget[0].DestBlend = D3D11_BLEND_ZERO;
    bsd.RenderTarget[0].BlendOp = D3D11_BLEND_OP_ADD;
    bsd.RenderTarget[0].SrcBlendAlpha = D3D11_BLEND_ONE;
    bsd.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_ZERO;
    bsd.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_ADD;
    bsd.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
    Com<ID3D11BlendState> bs_factor;
    CHECK_HR(T, c.device->CreateBlendState(&bsd, &bs_factor));

    c.ctx->ClearState();
    c.ctx->ClearRenderTargetView(rtv_a, clear0);
    ID3D11RenderTargetView *r_a = rtv_a;
    ID3D11Buffer *vbs[2] = {vb_pos, vb_col};
    UINT strides[2] = {sizeof(Vertex), 16};
    UINT offs[2] = {0, 0};
    c.ctx->OMSetRenderTargets(1, &r_a, nullptr);
    c.ctx->RSSetViewports(1, &vp);
    c.ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    c.ctx->VSSetShader(vs, nullptr, 0);
    c.ctx->PSSetShader(ps_col, nullptr, 0);
    c.ctx->IASetVertexBuffers(0, 2, vbs, strides, offs);

    /* Same-mask switch (il -> il_dup), then different-mask switch (-> il_two_slots) */
    c.ctx->IASetInputLayout(il);
    c.ctx->RSSetState(rs_none);
    const float bf_a[4] = {1.0f, 0.25f, 1.0f, 1.0f};
    const float bf_b[4] = {0.0f, 1.0f, 0.0f, 1.0f};
    c.ctx->OMSetBlendState(bs_factor, bf_a, 0xffffffffu);
    c.ctx->Draw(6, 0);
    /* Toggle cull & blend factor A -> B -> A inside ONE render pass */
    c.ctx->IASetInputLayout(il_dup);
    c.ctx->RSSetState(rs_front);
    c.ctx->OMSetBlendState(bs_factor, bf_b, 0xffffffffu);
    c.ctx->Draw(6, 0);
    c.ctx->IASetInputLayout(il_two_slots);
    c.ctx->RSSetState(rs_none);
    c.ctx->OMSetBlendState(bs_factor, bf_a, 0xffffffffu);
    c.ctx->Draw(6, 0);

    auto img_sd = readback_tex2d(c, rt_a, 0, 4);
    /* il_two_slots reads green (0,1,0,1) from slot 1 multiplied by bf_a (1,0.25,1,1) => (0, 64, 0, 255) */
    CHECK("hotpath_il_mask_and_state_dedup", img_sd.size() == W * H * 4 && px_eq(img_sd, W, 8, 8, 0, 64, 0, 255, 3));
  }

  c.ctx->ClearState();
}

/* Regression tests for DXBC FP contraction & compare-only depth sampling:
 *  - Separate DXBC `mul` + `add`/`sub` must NOT be implicitly contracted into FMA:
 *    for a 36-tap PCF sum == 36.0f, `1.0f / 36.0f` (0x3ce38e39) rounds up by +0.25 ULP,
 *    so fused `fma(-36.0f, 0x3ce38e39, 1.0f)` produces `-7.45e-9` -> `log2 = NaN` ->
 *    `pow(x, 2.2) = NaN` -> `lt(NaN, 1e-4)` is false (skipping discard) -> additive
 *    blend poisons the RT with NaN (black shadow blobs). Unfused binary32 rounds
 *    `36.0f * 0x3ce38e39 == 1.0f`, giving `+0.0f` -> `log2 = -Inf` -> `exp2 = 0.0f` ->
 *    clean discard preserving pre-existing ambient lighting.
 *  - Compare-only `sample_c_lz` must mark the SRV as `sampled = true` (`depth2d<float,sample>`).
 *  - With `d3d11.defuseFma=True`, explicit DXBC `mad` must also clear `AllowContract` so the
 *    split `fmul` + `fadd` is not re-fused back into FMA by the Metal backend. */
static void
test_shadow_pcf_fp_contract(Ctx &c) {
  const char *T = "shadow_pcf_fp_contract";
  const UINT W = 16, H = 16;

  auto f2u = [](float f) -> uint32_t {
    uint32_t u = 0;
    memcpy(&u, &f, 4);
    return u;
  };

  auto build_pcf_ps = [&](bool use_mad) -> std::vector<uint8_t> {
    const uint8_t *base = dxbc_ps_tex;
    uint32_t nchunks = 0;
    memcpy(&nchunks, base + 28, 4);
    std::vector<uint8_t> isgn, osgn;
    for (uint32_t i = 0; i < nchunks; i++) {
      uint32_t off = 0, sz = 0;
      if (32 + (i + 1) * 4 > dxbc_ps_tex_len)
        break;
      memcpy(&off, base + 32 + i * 4, 4);
      if (off + 8 > dxbc_ps_tex_len)
        continue;
      memcpy(&sz, base + off + 4, 4);
      if (off + 8 + sz > dxbc_ps_tex_len)
        continue;
      if (memcmp(base + off, "ISGN", 4) == 0)
        isgn.assign(base + off, base + off + 8 + sz);
      if (memcmp(base + off, "OSGN", 4) == 0)
        osgn.assign(base + off, base + off + 8 + sz);
    }
    if (isgn.empty() || osgn.empty())
      return {};

    std::vector<uint32_t> body;
    auto put = [&](std::initializer_list<uint32_t> tok) { body.insert(body.end(), tok); };
    put({0x0100086au});                         // dcl_globalFlags refactoringAllowed
    put({0x0300085au, 0x00106000u, 0u});        // dcl_sampler s0, mode_comparison
    put({0x04001858u, 0x00107000u, 0u, 0x5555u}); // dcl_resource_texture2d (float,float,float,float) t0
    put({0x03001062u, 0x00101032u, 1u});        // dcl_input_ps linear v1.xy
    put({0x03000065u, 0x001020f2u, 0u});        // dcl_output o0.xyzw
    put({0x02000068u, 2u});                     // dcl_temps 2
    put({0x05000036u, 0x00100012u, 0u, 0x00004001u, f2u(0.0f)}); // mov r0.x, l(0.0)
    put({0x05000036u, 0x00100022u, 1u, 0x00004001u, 0u});        // mov r1.y, l(0)
    put({0x01000030u});                         // loop
    put({0x07000021u, 0x00100042u, 1u, 0x0010001au, 1u, 0x00004001u, 36u}); // ige r1.z, r1.y, l(36)
    put({0x03040003u, 0x0010002au, 1u});        // breakc_nz r1.z
    // sample_c_lz r1.x, v1.xyxx, t0.xxxx, s0, l(0.5)
    put({0x0b000047u, 0x00100012u, 1u, 0x00101046u, 1u, 0x00107006u, 0u, 0x00106000u, 0u, 0x00004001u, f2u(0.5f)});
    put({0x07000000u, 0x00100012u, 0u, 0x0010000au, 0u, 0x0010000au, 1u}); // add r0.x, r0.x, r1.x
    put({0x0700001eu, 0x00100022u, 1u, 0x0010001au, 1u, 0x00004001u, 1u}); // iadd r1.y, r1.y, l(1)
    put({0x01000016u});                         // endloop
    if (!use_mad) {
      // mul r0.x, r0.x, l(0x3ce38e39)  [1.0f / 36.0f]
      put({0x07000038u, 0x00100012u, 0u, 0x0010000au, 0u, 0x00004001u, 0x3ce38e39u});
      // add r0.x, l(1.0), -r0.x
      put({0x08000000u, 0x00100012u, 0u, 0x00004001u, f2u(1.0f), 0x8010000au, 0x00000041u, 0u});
    } else {
      // mad r0.x, -r0.x, l(0x3ce38e39), l(1.0)
      put({0x0a000032u, 0x00100012u, 0u, 0x8010000au, 0x00000041u, 0u, 0x00004001u, 0x3ce38e39u, 0x00004001u,
           f2u(1.0f)});
    }
    put({0x0500002fu, 0x00100012u, 0u, 0x0010000au, 0u}); // log r0.x, r0.x
    put({0x07000038u, 0x00100012u, 0u, 0x0010000au, 0u, 0x00004001u, f2u(2.2f)}); // mul r0.x, r0.x, l(2.2)
    put({0x05000019u, 0x00100012u, 0u, 0x0010000au, 0u}); // exp r0.x, r0.x
    put({0x07000031u, 0x00100022u, 0u, 0x0010000au, 0u, 0x00004001u, f2u(1e-4f)}); // lt r0.y, r0.x, l(1e-4)
    put({0x0304000du, 0x0010001au, 0u});                  // discard_nz r0.y
    put({0x05000036u, 0x001020f2u, 0u, 0x00100006u, 0u}); // mov o0.xyzw, r0.xxxx
    put({0x0100003eu});                                   // ret

    std::vector<uint32_t> shex;
    shex.push_back(0x00000050u); // ps_5_0
    shex.push_back((uint32_t)(body.size() + 2));
    shex.insert(shex.end(), body.begin(), body.end());
    uint32_t shex_bytes = (uint32_t)(shex.size() * 4);

    std::vector<uint8_t> out;
    auto push_u32 = [&](uint32_t v) {
      uint8_t b[4];
      memcpy(b, &v, 4);
      out.insert(out.end(), b, b + 4);
    };
    out.insert(out.end(), {'D', 'X', 'B', 'C'});
    out.insert(out.end(), 16, 0);
    push_u32(1);
    uint32_t off_isgn = 44;
    uint32_t off_osgn = off_isgn + (uint32_t)isgn.size();
    uint32_t off_shex = off_osgn + (uint32_t)osgn.size();
    push_u32(off_shex + 8 + shex_bytes);
    push_u32(3);
    push_u32(off_isgn);
    push_u32(off_osgn);
    push_u32(off_shex);
    out.insert(out.end(), isgn.begin(), isgn.end());
    out.insert(out.end(), osgn.begin(), osgn.end());
    out.insert(out.end(), {'S', 'H', 'E', 'X'});
    push_u32(shex_bytes);
    const uint8_t *sp = reinterpret_cast<const uint8_t *>(shex.data());
    out.insert(out.end(), sp, sp + shex_bytes);
    return out;
  };

  /* Depth shadow map: left half = 0.75 (cmp LESS(0.5, 0.75) = 1.0 -> full umbra sum=36),
   * right half = 0.25 (cmp LESS(0.5, 0.25) = 0.0 -> fully lit sum=0). */
  D3D11_TEXTURE2D_DESC sd{};
  sd.Width = W;
  sd.Height = H;
  sd.MipLevels = 1;
  sd.ArraySize = 1;
  sd.Format = DXGI_FORMAT_R32_TYPELESS;
  sd.SampleDesc = {1, 0};
  sd.Usage = D3D11_USAGE_DEFAULT;
  sd.BindFlags = D3D11_BIND_DEPTH_STENCIL | D3D11_BIND_SHADER_RESOURCE;
  std::vector<float> depth_init(W * H);
  for (UINT y = 0; y < H; y++)
    for (UINT x = 0; x < W; x++)
      depth_init[y * W + x] = (x < W / 2) ? 0.75f : 0.25f;
  D3D11_SUBRESOURCE_DATA sinit{depth_init.data(), W * 4, 0};
  Com<ID3D11Texture2D> shadow_tex;
  CHECK_HR(T, c.device->CreateTexture2D(&sd, &sinit, &shadow_tex));

  D3D11_SHADER_RESOURCE_VIEW_DESC srvd{};
  srvd.Format = DXGI_FORMAT_R32_FLOAT;
  srvd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
  srvd.Texture2D = {0, 1};
  Com<ID3D11ShaderResourceView> shadow_srv;
  CHECK_HR(T, c.device->CreateShaderResourceView(shadow_tex, &srvd, &shadow_srv));

  D3D11_SAMPLER_DESC smpd{};
  smpd.Filter = D3D11_FILTER_COMPARISON_MIN_MAG_MIP_POINT;
  smpd.AddressU = smpd.AddressV = smpd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
  smpd.ComparisonFunc = D3D11_COMPARISON_LESS;
  smpd.MaxLOD = D3D11_FLOAT32_MAX;
  Com<ID3D11SamplerState> cmp_samp;
  CHECK_HR(T, c.device->CreateSamplerState(&smpd, &cmp_samp));

  D3D11_TEXTURE2D_DESC rtd{};
  rtd.Width = W;
  rtd.Height = H;
  rtd.MipLevels = 1;
  rtd.ArraySize = 1;
  rtd.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
  rtd.SampleDesc = {1, 0};
  rtd.Usage = D3D11_USAGE_DEFAULT;
  rtd.BindFlags = D3D11_BIND_RENDER_TARGET;
  Com<ID3D11Texture2D> rt;
  Com<ID3D11RenderTargetView> rtv;
  CHECK_HR(T, c.device->CreateTexture2D(&rtd, nullptr, &rt));
  CHECK_HR(T, c.device->CreateRenderTargetView(rt, nullptr, &rtv));

  D3D11_BLEND_DESC bd{};
  bd.RenderTarget[0].BlendEnable = TRUE;
  bd.RenderTarget[0].SrcBlend = D3D11_BLEND_ONE;
  bd.RenderTarget[0].DestBlend = D3D11_BLEND_ONE;
  bd.RenderTarget[0].BlendOp = D3D11_BLEND_OP_ADD;
  bd.RenderTarget[0].SrcBlendAlpha = D3D11_BLEND_ONE;
  bd.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_ZERO;
  bd.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_ADD;
  bd.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
  Com<ID3D11BlendState> bs_add;
  CHECK_HR(T, c.device->CreateBlendState(&bd, &bs_add));

  Com<ID3D11VertexShader> vs;
  Com<ID3D11InputLayout> il;
  CHECK_HR(T, c.device->CreateVertexShader(dxbc_vs_pass, sizeof(dxbc_vs_pass), nullptr, &vs));
  CHECK_HR(T, c.device->CreateInputLayout(kLayout, 3, dxbc_vs_pass, sizeof(dxbc_vs_pass), &il));

  D3D11_BUFFER_DESC vbd{};
  vbd.ByteWidth = sizeof(kQuadFull);
  vbd.Usage = D3D11_USAGE_DEFAULT;
  vbd.BindFlags = D3D11_BIND_VERTEX_BUFFER;
  D3D11_SUBRESOURCE_DATA vinit{kQuadFull, 0, 0};
  Com<ID3D11Buffer> vb;
  CHECK_HR(T, c.device->CreateBuffer(&vbd, &vinit, &vb));

  auto approx = [](float a, float b) { return !std::isnan(a) && fabsf(a - b) < 1e-3f; };

  auto run_variant = [&](bool use_mad, bool expect_clean_umbra, const char *label) {
    auto ps_dxbc = build_pcf_ps(use_mad);
    Com<ID3D11PixelShader> ps;
    CHECK_HR(label, c.device->CreatePixelShader(ps_dxbc.data(), ps_dxbc.size(), nullptr, &ps));

    const float ambient[4] = {0.25f, 0.50f, 0.75f, 1.0f};
    const float bf[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    D3D11_VIEWPORT vp = {0, 0, (float)W, (float)H, 0.0f, 1.0f};
    UINT stride = sizeof(Vertex), off = 0;
    ID3D11RenderTargetView *rtvp = rtv;
    ID3D11Buffer *vbp = vb;
    ID3D11ShaderResourceView *srvp = shadow_srv;
    ID3D11SamplerState *smpp = cmp_samp;

    c.ctx->ClearRenderTargetView(rtv, ambient);
    c.ctx->OMSetRenderTargets(1, &rtvp, nullptr);
    c.ctx->OMSetBlendState(bs_add, bf, 0xffffffffu);
    c.ctx->RSSetViewports(1, &vp);
    c.ctx->IASetInputLayout(il);
    c.ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    c.ctx->IASetVertexBuffers(0, 1, &vbp, &stride, &off);
    c.ctx->VSSetShader(vs, nullptr, 0);
    c.ctx->PSSetShader(ps, nullptr, 0);
    c.ctx->PSSetShaderResources(0, 1, &srvp);
    c.ctx->PSSetSamplers(0, 1, &smpp);
    c.ctx->Draw(6, 0);
    c.ctx->ClearState();

    auto rb = readback_tex2d(c, rt, 0, 16);
    CHECK(label, rb.size() == W * H * 16, return);
    const float *px_umbra = reinterpret_cast<const float *>(rb.data()) + (8 * W + 4) * 4;
    const float *px_lit = reinterpret_cast<const float *>(rb.data()) + (8 * W + 12) * 4;

    bool lit_ok = approx(px_lit[0], 1.25f) && approx(px_lit[1], 1.50f) && approx(px_lit[2], 1.75f);
    CHECK(label, lit_ok,
          emit("  [%s] lit=(%g,%g,%g,%g)", label, px_lit[0], px_lit[1], px_lit[2], px_lit[3]));
    if (expect_clean_umbra) {
      bool umbra_ok = approx(px_umbra[0], 0.25f) && approx(px_umbra[1], 0.50f) &&
                      approx(px_umbra[2], 0.75f) && approx(px_umbra[3], 1.0f);
      CHECK(label, umbra_ok,
            emit("  [%s] umbra=(%g,%g,%g,%g)", label, px_umbra[0], px_umbra[1], px_umbra[2], px_umbra[3]));
    }
  };

  /* Separate DXBC mul + add MUST preserve ambient in 100%-occluded umbra under default config. */
  run_variant(false, true, "shadow_pcf_mul_add_no_contract");

  /* Explicit DXBC mad: when d3d11.defuseFma=True is active (via DXMT_CONFIG or
   * the built-in SotTR.exe profile via DXMT_APP_NAME / MESA_DRICONF_EXECUTABLE_OVERRIDE),
   * must also avoid FMA re-contraction. */
  const char *cfg_env = getenv("DXMT_CONFIG");
  const char *app_env = getenv("DXMT_APP_NAME");
  if (!app_env || !app_env[0])
    app_env = getenv("MESA_DRICONF_EXECUTABLE_OVERRIDE");
  bool app_sottr = false;
  if (app_env && app_env[0]) {
    const char *base = app_env;
    for (const char *p = app_env; *p; ++p)
      if (*p == '/' || *p == '\\')
        base = p + 1;
    app_sottr = (strcasecmp(base, "sottr.exe") == 0);
  }
  bool defuse_fma_on = app_sottr ||
                       (cfg_env && (strstr(cfg_env, "defuseFma=True") != nullptr ||
                                    strstr(cfg_env, "defuseFma=true") != nullptr ||
                                    strstr(cfg_env, "defuseFma=1") != nullptr));
  run_variant(true, defuse_fma_on, "shadow_pcf_mad_defuse_fma");

  c.ctx->ClearState();
}

/* Comprehensive hazard & edge-case tests for bounded in-compute-encoder
 * buffer copies (CopyBuffer / CopyStructureCount) under MTLDispatchTypeConcurrent. */
static void
test_compute_buffer_copy_hazards(Ctx &c) {
  const char *T = "compute_buffer_copy_hazards";

  Com<ID3D11ComputeShader> cs;
  CHECK_HR(T, c.device->CreateComputeShader(dxbc_cs_main, sizeof(dxbc_cs_main), nullptr, &cs));

  auto make_u32_buf = [&](UINT count, UINT bind_flags, UINT misc_flags, UINT stride,
                          const uint32_t *init_data, Com<ID3D11Buffer> &out) -> bool {
    D3D11_BUFFER_DESC bd = {};
    bd.ByteWidth = count * 4;
    bd.Usage = D3D11_USAGE_DEFAULT;
    bd.BindFlags = bind_flags;
    bd.MiscFlags = misc_flags;
    bd.StructureByteStride = stride;
    D3D11_SUBRESOURCE_DATA sd = {init_data, 0, 0};
    return SUCCEEDED(c.device->CreateBuffer(&bd, init_data ? &sd : nullptr, &out));
  };

  auto make_raw_counter = [&](Com<ID3D11Buffer> &buf, Com<ID3D11UnorderedAccessView> &uav) -> bool {
    uint32_t zero = 0;
    if (!make_u32_buf(1, D3D11_BIND_UNORDERED_ACCESS, D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS, 0, &zero, buf))
      return false;
    D3D11_UNORDERED_ACCESS_VIEW_DESC ud = {};
    ud.Format = DXGI_FORMAT_R32_TYPELESS;
    ud.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
    ud.Buffer.NumElements = 1;
    ud.Buffer.Flags = D3D11_BUFFER_UAV_FLAG_RAW;
    return SUCCEEDED(c.device->CreateUnorderedAccessView(buf, &ud, &uav));
  };

  // 1. Multi-round Compute -> Copy -> Compute RAW & WAR chain with non-dirty bound SRV/UAV
  {
    const char *L = "compute_copy_raw_war_non_dirty";
    const UINT N = 256;
    const UINT ROUNDS = 16;
    std::vector<uint32_t> init(N);
    for (UINT i = 0; i < N; i++)
      init[i] = i + 7u;

    Com<ID3D11Buffer> buf_in, buf_out, counter_buf;
    CHECK(L, make_u32_buf(N, D3D11_BIND_SHADER_RESOURCE, D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, 4, init.data(), buf_in), return);
    CHECK(L, make_u32_buf(N, D3D11_BIND_UNORDERED_ACCESS, D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, 4, nullptr, buf_out), return);
    Com<ID3D11ShaderResourceView> srv_in;
    Com<ID3D11UnorderedAccessView> uav_out, uav_counter;
    CHECK_HR(L, c.device->CreateShaderResourceView(buf_in, nullptr, &srv_in));
    CHECK_HR(L, c.device->CreateUnorderedAccessView(buf_out, nullptr, &uav_out));
    CHECK(L, make_raw_counter(counter_buf, uav_counter), return);

    c.ctx->CSSetShader(cs, nullptr, 0);
    ID3D11ShaderResourceView *srvs[1] = {srv_in};
    ID3D11UnorderedAccessView *uavs[2] = {uav_out, uav_counter};
    c.ctx->CSSetShaderResources(0, 1, srvs);
    c.ctx->CSSetUnorderedAccessViews(0, 2, uavs, nullptr);

    D3D11_BOX box = {0, 0, 0, N * 4, 1, 1};
    for (UINT r = 0; r < ROUNDS; r++) {
      c.ctx->Dispatch(N / 64, 1, 1);
      // Do NOT re-bind t0/u0/CS: exercises DirtyComputeBufferBindings + PSO recovery!
      c.ctx->CopySubresourceRegion(buf_in, 0, 0, 0, 0, buf_out, 0, &box);
    }
    c.ctx->ClearState();

    auto rb = readback_buffer(c, buf_in);
    CHECK(L, rb.size() == N * 4, return);
    const uint32_t *got = (const uint32_t *)rb.data();
    bool ok = true;
    for (UINT i = 0; i < N && ok; i++) {
      uint32_t want = i + 7u;
      for (UINT r = 0; r < ROUNDS; r++)
        want = want * 3u + i;
      if (got[i] != want) {
        emit("[INFO]   elem %u got=%u want=%u", i, got[i], want);
        ok = false;
      }
    }
    CHECK(L, ok);

    auto rc = readback_buffer(c, counter_buf);
    CHECK(L, rc.size() == 4, return);
    uint32_t got_sum = *(const uint32_t *)rc.data();
    uint32_t want_sum = ROUNDS * (N * (N - 1) / 2);
    CHECK(L, got_sum == want_sum, emit("[INFO]   counter=%u want=%u", got_sum, want_sum));
  }

  // 2. Compute -> Copy -> DispatchIndirect (same ComputeEncoder, WAW + RAW on indirect args)
  {
    const char *L = "compute_copy_dispatch_indirect";
    const UINT N = 64;
    // cs_main computes cs_out[i] = cs_in[i]*3 + i:
    //   i=1: 0*3+1 = 1, i=2: 0*3+2 = 2, i=3: 0*3+3 = 3 -> DispatchIndirect(1, 2, 3) = 6 TGs
    std::vector<uint32_t> init_a(N, 0u);
    // Second indirect args source: {2, 1, 1} = 2 TGs
    uint32_t args_b_data[4] = {2u, 1u, 1u, 0u};
    uint32_t zero_args[8] = {};

    Com<ID3D11Buffer> buf_in, buf_out, buf_args, buf_args_b, counter_a, counter_b;
    CHECK(L, make_u32_buf(N, D3D11_BIND_SHADER_RESOURCE, D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, 4, init_a.data(), buf_in), return);
    CHECK(L, make_u32_buf(N, D3D11_BIND_UNORDERED_ACCESS, D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, 4, nullptr, buf_out), return);
    CHECK(L, make_u32_buf(8, D3D11_BIND_UNORDERED_ACCESS, D3D11_RESOURCE_MISC_DRAWINDIRECT_ARGS, 0, zero_args, buf_args), return);
    CHECK(L, make_u32_buf(4, D3D11_BIND_SHADER_RESOURCE, 0, 0, args_b_data, buf_args_b), return);

    Com<ID3D11ShaderResourceView> srv_in;
    Com<ID3D11UnorderedAccessView> uav_out, uav_ca, uav_cb;
    CHECK_HR(L, c.device->CreateShaderResourceView(buf_in, nullptr, &srv_in));
    CHECK_HR(L, c.device->CreateUnorderedAccessView(buf_out, nullptr, &uav_out));
    CHECK(L, make_raw_counter(counter_a, uav_ca), return);
    CHECK(L, make_raw_counter(counter_b, uav_cb), return);

    c.ctx->CSSetShader(cs, nullptr, 0);
    ID3D11ShaderResourceView *srvs[1] = {srv_in};
    ID3D11UnorderedAccessView *uavs1[2] = {uav_out, uav_ca};
    c.ctx->CSSetShaderResources(0, 1, srvs);
    c.ctx->CSSetUnorderedAccessViews(0, 2, uavs1, nullptr);
    c.ctx->Dispatch(1, 1, 1);

    // Copy 12 bytes from buf_out[1..3] ({1,2,3}) to buf_args at byte offset 16
    D3D11_BOX box1 = {4, 0, 0, 16, 1, 1};
    c.ctx->CopySubresourceRegion(buf_args, 0, 16, 0, 0, buf_out, 0, &box1);

    ID3D11UnorderedAccessView *uavs2[2] = {uav_out, uav_cb};
    c.ctx->CSSetUnorderedAccessViews(0, 2, uavs2, nullptr);
    c.ctx->DispatchIndirect(buf_args, 16); // 1*2*3 = 6 TGs -> 6 * 2016 = 12096

    // Overwrite same indirect args at offset 16 with {2,1,1} (WAW + RAW in same encoder!)
    D3D11_BOX box2 = {0, 0, 0, 12, 1, 1};
    c.ctx->CopySubresourceRegion(buf_args, 0, 16, 0, 0, buf_args_b, 0, &box2);
    c.ctx->DispatchIndirect(buf_args, 16); // 2*1*1 = 2 TGs -> +4032 (note dtid.x = 0..127 -> sum(0..127) = 8128!)
    c.ctx->ClearState();

    auto rcb = readback_buffer(c, counter_b);
    CHECK(L, rcb.size() == 4, return);
    // TG(1,2,3): 6 TGs of dtid.x in [0..63] -> 6 * (64*63/2) = 12096
    // TG(2,1,1): 2 TGs of dtid.x in [0..127] -> 128*127/2 = 8128
    const uint32_t want = 12096u + 8128u;
    const uint32_t got = *(const uint32_t *)rcb.data();
    CHECK(L, got == want, emit("[INFO]   indirect counter=%u want=%u", got, want));
  }

  // 3. Compute -> Copy -> DrawInstancedIndirect & DrawIndexedInstancedIndirect (cross-encoder fence)
  {
    const char *L = "compute_copy_draw_indirect";
    const UINT W = 16, H = 16;
    const UINT N = 64;
    // cs_out[0] = 1*3+0 = 3 (vertex/index count), cs_out[1] = 0*3+1 = 1 (instance count)
    std::vector<uint32_t> init_in(N, 0u);
    init_in[0] = 1u;
    uint32_t draw_args_init[5] = {0u, 0u, 0u, 0u, 0u};

    Com<ID3D11Buffer> buf_in, buf_out, counter_buf, draw_args_buf;
    CHECK(L, make_u32_buf(N, D3D11_BIND_SHADER_RESOURCE, D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, 4, init_in.data(), buf_in), return);
    CHECK(L, make_u32_buf(N, D3D11_BIND_UNORDERED_ACCESS, D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, 4, nullptr, buf_out), return);
    CHECK(L, make_u32_buf(5, 0, D3D11_RESOURCE_MISC_DRAWINDIRECT_ARGS, 0, draw_args_init, draw_args_buf), return);

    Com<ID3D11ShaderResourceView> srv_in;
    Com<ID3D11UnorderedAccessView> uav_out, uav_counter;
    CHECK_HR(L, c.device->CreateShaderResourceView(buf_in, nullptr, &srv_in));
    CHECK_HR(L, c.device->CreateUnorderedAccessView(buf_out, nullptr, &uav_out));
    CHECK(L, make_raw_counter(counter_buf, uav_counter), return);

    // Fullscreen green triangle
    struct Vtx { float x, y, u, v, r, g, b, a; };
    const Vtx verts[3] = {
        {-1.0f, -1.0f, 0, 0, 0.0f, 1.0f, 0.0f, 1.0f},
        {-1.0f,  3.0f, 0, 0, 0.0f, 1.0f, 0.0f, 1.0f},
        { 3.0f, -1.0f, 0, 0, 0.0f, 1.0f, 0.0f, 1.0f},
    };
    const uint32_t indices[3] = {0, 1, 2};
    D3D11_BUFFER_DESC vbd = {sizeof(verts), D3D11_USAGE_IMMUTABLE, D3D11_BIND_VERTEX_BUFFER, 0, 0, 0};
    D3D11_SUBRESOURCE_DATA vsd = {verts, 0, 0};
    Com<ID3D11Buffer> vb;
    CHECK_HR(L, c.device->CreateBuffer(&vbd, &vsd, &vb));
    D3D11_BUFFER_DESC ibd = {sizeof(indices), D3D11_USAGE_IMMUTABLE, D3D11_BIND_INDEX_BUFFER, 0, 0, 0};
    D3D11_SUBRESOURCE_DATA isd = {indices, 0, 0};
    Com<ID3D11Buffer> ib;
    CHECK_HR(L, c.device->CreateBuffer(&ibd, &isd, &ib));

    Com<ID3D11VertexShader> vs;
    Com<ID3D11PixelShader> ps;
    CHECK_HR(L, c.device->CreateVertexShader(dxbc_vs_pass, sizeof(dxbc_vs_pass), nullptr, &vs));
    CHECK_HR(L, c.device->CreatePixelShader(dxbc_ps_color, sizeof(dxbc_ps_color), nullptr, &ps));
    D3D11_INPUT_ELEMENT_DESC ied[3] = {
        {"POSITION", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 0, D3D11_INPUT_PER_VERTEX_DATA, 0},
        {"TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 8, D3D11_INPUT_PER_VERTEX_DATA, 0},
        {"COLOR", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 16, D3D11_INPUT_PER_VERTEX_DATA, 0},
    };
    Com<ID3D11InputLayout> il;
    CHECK_HR(L, c.device->CreateInputLayout(ied, 3, dxbc_vs_pass, sizeof(dxbc_vs_pass), &il));

    D3D11_TEXTURE2D_DESC td = {};
    td.Width = W;
    td.Height = H;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_RENDER_TARGET;
    Com<ID3D11Texture2D> rt1, rt2;
    Com<ID3D11RenderTargetView> rtv1, rtv2;
    CHECK_HR(L, c.device->CreateTexture2D(&td, nullptr, &rt1));
    CHECK_HR(L, c.device->CreateTexture2D(&td, nullptr, &rt2));
    CHECK_HR(L, c.device->CreateRenderTargetView(rt1, nullptr, &rtv1));
    CHECK_HR(L, c.device->CreateRenderTargetView(rt2, nullptr, &rtv2));
    const float black[4] = {0, 0, 0, 0};
    c.ctx->ClearRenderTargetView(rtv1, black);
    c.ctx->ClearRenderTargetView(rtv2, black);

    // Compute produces {3, 1}, in-compute copy populates draw_args_buf[0..7]
    c.ctx->CSSetShader(cs, nullptr, 0);
    ID3D11ShaderResourceView *srvs[1] = {srv_in};
    ID3D11UnorderedAccessView *uavs[2] = {uav_out, uav_counter};
    c.ctx->CSSetShaderResources(0, 1, srvs);
    c.ctx->CSSetUnorderedAccessViews(0, 2, uavs, nullptr);
    c.ctx->Dispatch(1, 1, 1);
    D3D11_BOX box = {0, 0, 0, 8, 1, 1};
    c.ctx->CopySubresourceRegion(draw_args_buf, 0, 0, 0, 0, buf_out, 0, &box);

    // Switch straight to RenderEncoder and issue DrawInstancedIndirect + DrawIndexedInstancedIndirect
    D3D11_VIEWPORT vp = {0, 0, (float)W, (float)H, 0.0f, 1.0f};
    UINT stride = sizeof(Vtx), off = 0;
    ID3D11Buffer *vbp = vb;
    c.ctx->RSSetViewports(1, &vp);
    c.ctx->IASetInputLayout(il);
    c.ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    c.ctx->IASetVertexBuffers(0, 1, &vbp, &stride, &off);
    c.ctx->IASetIndexBuffer(ib, DXGI_FORMAT_R32_UINT, 0);
    c.ctx->VSSetShader(vs, nullptr, 0);
    c.ctx->PSSetShader(ps, nullptr, 0);

    ID3D11RenderTargetView *rtvp = rtv1;
    c.ctx->OMSetRenderTargets(1, &rtvp, nullptr);
    c.ctx->DrawInstancedIndirect(draw_args_buf, 0);

    rtvp = rtv2;
    c.ctx->OMSetRenderTargets(1, &rtvp, nullptr);
    c.ctx->DrawIndexedInstancedIndirect(draw_args_buf, 0);
    c.ctx->ClearState();

    auto p1 = readback_tex2d(c, rt1, 0, 4);
    auto p2 = readback_tex2d(c, rt2, 0, 4);
    CHECK(L, p1.size() == W * H * 4 && p2.size() == W * H * 4, return);
    const size_t mid = (8 * W + 8) * 4;
    CHECK(L, p1[mid] == 0 && p1[mid + 1] == 255 && p1[mid + 2] == 0 && p1[mid + 3] == 255);
    CHECK(L, p2[mid] == 0 && p2[mid + 1] == 255 && p2[mid + 2] == 0 && p2[mid + 3] == 255);
  }

  // 4. CopyStructureCount inside ComputeEncoder -> DispatchIndirect + non-dirty SRV read
  {
    const char *L = "compute_copy_structure_count";
    const UINT N = 64;
    std::vector<uint32_t> zeros(N, 0u);
    uint32_t args_init[4] = {0u, 1u, 1u, 0u};

    Com<ID3D11Buffer> buf_in, buf_out, counted_buf, args_buf, counter_buf;
    CHECK(L, make_u32_buf(N, D3D11_BIND_SHADER_RESOURCE, D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, 4, zeros.data(), buf_in), return);
    CHECK(L, make_u32_buf(N, D3D11_BIND_UNORDERED_ACCESS, D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, 4, nullptr, buf_out), return);
    CHECK(L, make_u32_buf(N, D3D11_BIND_UNORDERED_ACCESS, D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, 4, nullptr, counted_buf), return);
    CHECK(L, make_u32_buf(4, D3D11_BIND_UNORDERED_ACCESS, D3D11_RESOURCE_MISC_DRAWINDIRECT_ARGS, 0, args_init, args_buf), return);

    Com<ID3D11ShaderResourceView> srv_in;
    Com<ID3D11UnorderedAccessView> uav_out, uav_counted, uav_counter;
    CHECK_HR(L, c.device->CreateShaderResourceView(buf_in, nullptr, &srv_in));
    CHECK_HR(L, c.device->CreateUnorderedAccessView(buf_out, nullptr, &uav_out));
    D3D11_UNORDERED_ACCESS_VIEW_DESC cud = {};
    cud.Format = DXGI_FORMAT_UNKNOWN;
    cud.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
    cud.Buffer.NumElements = N;
    cud.Buffer.Flags = D3D11_BUFFER_UAV_FLAG_COUNTER;
    CHECK_HR(L, c.device->CreateUnorderedAccessView(counted_buf, &cud, &uav_counted));
    CHECK(L, make_raw_counter(counter_buf, uav_counter), return);

    // Initialize structure counter to 4
    ID3D11UnorderedAccessView *uavs_init[3] = {uav_out, uav_counter, uav_counted};
    UINT init_counts[3] = {~0u, ~0u, 4u};
    c.ctx->CSSetShader(cs, nullptr, 0);
    ID3D11ShaderResourceView *srvs[1] = {srv_in};
    c.ctx->CSSetShaderResources(0, 1, srvs);
    c.ctx->CSSetUnorderedAccessViews(0, 3, uavs_init, init_counts);
    c.ctx->Dispatch(1, 1, 1); // opens ComputeEncoder, counter_buf += 2016

    // Copy structure count (4) into args_buf[0] AND into already-bound non-dirty SRV buf_in[0]
    c.ctx->CopyStructureCount(args_buf, 0, uav_counted);
    c.ctx->CopyStructureCount(buf_in, 0, uav_counted);

    // DispatchIndirect(4, 1, 1) -> 256 threads: dtid.x in [0..255], buf_out[0] = 4*3+0 = 12
    c.ctx->DispatchIndirect(args_buf, 0);
    c.ctx->ClearState();

    auto r_out = readback_buffer(c, buf_out);
    auto r_cnt = readback_buffer(c, counter_buf);
    CHECK(L, r_out.size() == N * 4 && r_cnt.size() == 4, return);
    uint32_t out0 = *(const uint32_t *)r_out.data();
    uint32_t sum = *(const uint32_t *)r_cnt.data();
    // Dispatch(1,1,1): 2016; DispatchIndirect(4,1,1): 256*255/2 = 32640
    CHECK(L, out0 == 12u, emit("[INFO]   out0=%u want=12", out0));
    CHECK(L, sum == 2016u + 32640u, emit("[INFO]   sum=%u want=%u", sum, 2016u + 32640u));
  }

  // 5. Disjoint self-copy (in-compute), overlapping self-copy (Blit fallback),
  //    unaligned offsets/sizes (Blit fallback), large > 64 KiB (Blit fallback), staging fallback
  {
    const char *L = "compute_copy_edge_fallbacks";
    const UINT N = 64;
    std::vector<uint32_t> init_in(N, 1u);
    Com<ID3D11Buffer> buf_in, buf_out, counter_buf;
    CHECK(L, make_u32_buf(N, D3D11_BIND_SHADER_RESOURCE, D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, 4, init_in.data(), buf_in), return);
    CHECK(L, make_u32_buf(N, D3D11_BIND_UNORDERED_ACCESS, D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, 4, nullptr, buf_out), return);
    Com<ID3D11ShaderResourceView> srv_in;
    Com<ID3D11UnorderedAccessView> uav_out, uav_counter;
    CHECK_HR(L, c.device->CreateShaderResourceView(buf_in, nullptr, &srv_in));
    CHECK_HR(L, c.device->CreateUnorderedAccessView(buf_out, nullptr, &uav_out));
    CHECK(L, make_raw_counter(counter_buf, uav_counter), return);

    auto prime_compute = [&]() {
      c.ctx->CSSetShader(cs, nullptr, 0);
      ID3D11ShaderResourceView *srvs[1] = {srv_in};
      ID3D11UnorderedAccessView *uavs[2] = {uav_out, uav_counter};
      c.ctx->CSSetShaderResources(0, 1, srvs);
      c.ctx->CSSetUnorderedAccessViews(0, 2, uavs, nullptr);
      c.ctx->Dispatch(1, 1, 1);
    };

    // 5a. Disjoint self-copy inside ComputeEncoder: [0..64) -> [128..192)
    {
      std::vector<uint32_t> data(64);
      for (UINT i = 0; i < 64; i++) data[i] = 0xA0000000u + i;
      Com<ID3D11Buffer> self_buf;
      CHECK(L, make_u32_buf(64, D3D11_BIND_SHADER_RESOURCE, 0, 0, data.data(), self_buf), return);
      prime_compute();
      D3D11_BOX box = {0, 0, 0, 64, 1, 1};
      c.ctx->CopySubresourceRegion(self_buf, 0, 128, 0, 0, self_buf, 0, &box);
      c.ctx->ClearState();
      auto rb = readback_buffer(c, self_buf);
      CHECK(L, rb.size() == 256, return);
      const uint32_t *w = (const uint32_t *)rb.data();
      bool ok = true;
      for (UINT i = 0; i < 16 && ok; i++)
        ok = (w[i] == 0xA0000000u + i) && (w[32 + i] == 0xA0000000u + i);
      for (UINT i = 16; i < 32 && ok; i++)
        ok = (w[i] == 0xA0000000u + i);
      CHECK(L, ok);
    }

    // 5b. Overlapping self-copy while in ComputeEncoder -> Blit fallback, 0 Metal validation errors
    {
      std::vector<uint32_t> data(64);
      for (UINT i = 0; i < 64; i++) data[i] = 0xB0000000u + i;
      Com<ID3D11Buffer> ov_buf;
      CHECK(L, make_u32_buf(64, D3D11_BIND_SHADER_RESOURCE, 0, 0, data.data(), ov_buf), return);
      prime_compute();
      D3D11_BOX box = {0, 0, 0, 64, 1, 1};
      c.ctx->CopySubresourceRegion(ov_buf, 0, 16, 0, 0, ov_buf, 0, &box);
      c.ctx->ClearState();
      auto rb = readback_buffer(c, ov_buf);
      CHECK(L, rb.size() == 256, return);
      const uint32_t *w = (const uint32_t *)rb.data();
      bool boundaries_ok = true;
      for (UINT i = 0; i < 4 && boundaries_ok; i++)
        boundaries_ok = (w[i] == 0xB0000000u + i);
      for (UINT i = 20; i < 64 && boundaries_ok; i++)
        boundaries_ok = (w[i] == 0xB0000000u + i);
      CHECK(L, boundaries_ok);
    }

    // 5c. Unaligned offsets & odd byte length while in ComputeEncoder -> Blit fallback
    {
      std::vector<uint8_t> src_bytes(64), dst_bytes(64, 0xCC);
      for (UINT i = 0; i < 64; i++) src_bytes[i] = (uint8_t)(0x10 + i);
      D3D11_BUFFER_DESC bd = {64, D3D11_USAGE_DEFAULT, D3D11_BIND_SHADER_RESOURCE, 0, 0, 0};
      D3D11_SUBRESOURCE_DATA sd1 = {src_bytes.data(), 0, 0}, sd2 = {dst_bytes.data(), 0, 0};
      Com<ID3D11Buffer> bsrc, bdst;
      CHECK_HR(L, c.device->CreateBuffer(&bd, &sd1, &bsrc));
      CHECK_HR(L, c.device->CreateBuffer(&bd, &sd2, &bdst));
      prime_compute();
      D3D11_BOX box = {3, 0, 0, 20, 1, 1}; // 17 bytes from offset 3 -> offset 5
      c.ctx->CopySubresourceRegion(bdst, 0, 5, 0, 0, bsrc, 0, &box);
      c.ctx->ClearState();
      auto rb = readback_buffer(c, bdst);
      CHECK(L, rb.size() == 64, return);
      bool ok = true;
      for (UINT i = 0; i < 64 && ok; i++) {
        uint8_t want = (i >= 5 && i < 22) ? src_bytes[3 + (i - 5)] : 0xCC;
        ok = (rb[i] == want);
      }
      CHECK(L, ok);
    }

    // 5d. Large buffer (> 64 KiB = 128 KiB) while in ComputeEncoder -> Blit fallback
    {
      const UINT BIG_N = 32768; // 128 KiB
      std::vector<uint32_t> big_src(BIG_N);
      for (UINT i = 0; i < BIG_N; i++) big_src[i] = (i * 2654435761u) ^ 0x5A5A5A5Au;
      Com<ID3D11Buffer> bsrc, bdst;
      CHECK(L, make_u32_buf(BIG_N, D3D11_BIND_SHADER_RESOURCE, 0, 0, big_src.data(), bsrc), return);
      CHECK(L, make_u32_buf(BIG_N, D3D11_BIND_SHADER_RESOURCE, 0, 0, nullptr, bdst), return);
      prime_compute();
      c.ctx->CopyResource(bdst, bsrc);
      c.ctx->ClearState();
      auto rb = readback_buffer(c, bdst);
      CHECK(L, rb.size() == BIG_N * 4, return);
      CHECK(L, memcmp(rb.data(), big_src.data(), BIG_N * 4) == 0);
    }

    // 5e. Staging upload & readback while in ComputeEncoder -> Blit fallback
    {
      std::vector<uint32_t> pat(32);
      for (UINT i = 0; i < 32; i++) pat[i] = 0xD0000000u + i;
      D3D11_BUFFER_DESC sbd = {128, D3D11_USAGE_STAGING, 0, D3D11_CPU_ACCESS_READ | D3D11_CPU_ACCESS_WRITE, 0, 0};
      D3D11_SUBRESOURCE_DATA ssd = {pat.data(), 0, 0};
      Com<ID3D11Buffer> stg_src, stg_dst, dev_buf;
      CHECK_HR(L, c.device->CreateBuffer(&sbd, &ssd, &stg_src));
      CHECK_HR(L, c.device->CreateBuffer(&sbd, nullptr, &stg_dst));
      CHECK(L, make_u32_buf(32, D3D11_BIND_SHADER_RESOURCE, 0, 0, nullptr, dev_buf), return);
      prime_compute();
      c.ctx->CopyResource(dev_buf, stg_src);
      prime_compute();
      c.ctx->CopyResource(stg_dst, dev_buf);
      c.ctx->ClearState();
      D3D11_MAPPED_SUBRESOURCE map = {};
      CHECK_HR(L, c.ctx->Map(stg_dst, 0, D3D11_MAP_READ, 0, &map));
      bool ok = memcmp(map.pData, pat.data(), 128) == 0;
      c.ctx->Unmap(stg_dst, 0);
      CHECK(L, ok);
    }
  }

  // 6. DeferredContext + ImmediateContext::BeginUAVOverlap() + ExecuteCommandList()
  {
    const char *L = "compute_copy_deferred_uav_overlap";
    const UINT N = 256;
    const UINT ROUNDS = 8;
    std::vector<uint32_t> init(N);
    for (UINT i = 0; i < N; i++) init[i] = i + 3u;

    Com<ID3D11Buffer> buf_in, buf_out, counter_buf;
    CHECK(L, make_u32_buf(N, D3D11_BIND_SHADER_RESOURCE, D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, 4, init.data(), buf_in), return);
    CHECK(L, make_u32_buf(N, D3D11_BIND_UNORDERED_ACCESS, D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, 4, nullptr, buf_out), return);
    Com<ID3D11ShaderResourceView> srv_in;
    Com<ID3D11UnorderedAccessView> uav_out, uav_counter;
    CHECK_HR(L, c.device->CreateShaderResourceView(buf_in, nullptr, &srv_in));
    CHECK_HR(L, c.device->CreateUnorderedAccessView(buf_out, nullptr, &uav_out));
    CHECK(L, make_raw_counter(counter_buf, uav_counter), return);

    Com<ID3D11DeviceContext> def_ctx;
    CHECK_HR(L, c.device->CreateDeferredContext(0, &def_ctx));
    def_ctx->CSSetShader(cs, nullptr, 0);
    ID3D11ShaderResourceView *srvs[1] = {srv_in};
    ID3D11UnorderedAccessView *uavs[2] = {uav_out, uav_counter};
    def_ctx->CSSetShaderResources(0, 1, srvs);
    def_ctx->CSSetUnorderedAccessViews(0, 2, uavs, nullptr);
    D3D11_BOX box = {0, 0, 0, N * 4, 1, 1};
    for (UINT r = 0; r < ROUNDS; r++) {
      def_ctx->Dispatch(N / 64, 1, 1);
      def_ctx->CopySubresourceRegion(buf_in, 0, 0, 0, 0, buf_out, 0, &box);
    }
    Com<ID3D11CommandList> cmdlist;
    CHECK_HR(L, def_ctx->FinishCommandList(FALSE, &cmdlist));

    // Query IMTLD3D11ContextExt ({43ace3ce-1956-448b-a4eb-aee68bdeb283})
    static constexpr GUID kIID_IMTLD3D11ContextExt = {
        0x43ace3ce, 0x1956, 0x448b, {0xa4, 0xeb, 0xae, 0xe6, 0x8b, 0xde, 0xb2, 0x83}
    };
    struct IMTLD3D11ContextExtLocal : public IUnknown {
      virtual void STDMETHODCALLTYPE TemporalUpscale(const void *) = 0;
      virtual void STDMETHODCALLTYPE BeginUAVOverlap() = 0;
      virtual void STDMETHODCALLTYPE EndUAVOverlap() = 0;
    };
    Com<IMTLD3D11ContextExtLocal> ctx_ext;
    CHECK_HR(L, c.ctx->QueryInterface(kIID_IMTLD3D11ContextExt, (void **)&ctx_ext));
    ctx_ext->BeginUAVOverlap();
    c.ctx->ExecuteCommandList(cmdlist, FALSE);
    ctx_ext->EndUAVOverlap();
    c.ctx->ClearState();

    auto rb = readback_buffer(c, buf_in);
    CHECK(L, rb.size() == N * 4, return);
    const uint32_t *got = (const uint32_t *)rb.data();
    bool ok = true;
    for (UINT i = 0; i < N && ok; i++) {
      uint32_t want = i + 3u;
      for (UINT r = 0; r < ROUNDS; r++)
        want = want * 3u + i;
      if (got[i] != want) {
        emit("[INFO]   deferred elem %u got=%u want=%u", i, got[i], want);
        ok = false;
      }
    }
    CHECK(L, ok);
  }
}

int
main(int argc, char **argv) {
  g_out = stdout;
  std::string out_path;
  if (argc > 1) {
    out_path = argv[1];
  } else if (const char *home = getenv("HOME")) {
    /* On the sandboxed platforms results also go to Documents so they can be
     * pulled off the device; harmless on a Mac when no path is given. */
    out_path = std::string(home) + "/Documents/dxmt_results.txt";
    /* Mirror stderr there too: Metal validation aborts print the failure
     * reason to stderr, and syslog redacts it as <private>. */
    std::string err_path = std::string(home) + "/Documents/dxmt_stderr.txt";
    FILE *ef = fopen(err_path.c_str(), "w");
    if (ef) {
      setvbuf(ef, nullptr, _IONBF, 0);
      dup2(fileno(ef), 2);
    }
  }
  if (!out_path.empty()) {
    FILE *f = fopen(out_path.c_str(), "w");
    if (f)
      g_out = f;
    else
      fprintf(stderr, "cannot open %s, using stdout\n", out_path.c_str());
  }
#if defined(__APPLE__)
  emit("[INFO] dxmt-native d3d11 offscreen suite");
#endif

  Ctx c;
  if (!create_device(c)) {
    emit("[SUMMARY] passed=0 failed=1 (no device)");
    return 1;
  }
  g_passes++;
  emit("[PASS] device_create");

  test_device_info(c);
  test_format_support(c);
  test_format_support2(c);
  test_buffer_roundtrip(c);
  test_dynamic_external(c);
  test_texture_roundtrip(c);
  test_staging_update(c);
  test_draw_basic(c);
  test_compat_shapes(c);
  test_draw_deferred(c);
  test_draw_last_vertex_slot(c);
  test_draw_cbuffer(c);
  test_draw_textured(c);
  test_draw_instanced(c);
  test_depth(c);
  test_blend_additive(c);
  test_msaa_resolve(c);
  test_compute(c);
  test_typed_buffer_srv_bgra8(c);
  test_query_event(c);
  test_fence_event(c);
  test_srgb(c);
  test_bc1_texture(c);
  test_depth_stencil_update_subresource(c);
  test_texturecube_non_multiple_of_6(c);
  test_copy_unorm_srgb(c);
  test_malformed_dxbc_control_flow(c);
  test_generate_mips_validation(c);
  test_clear_uav_non_typeless(c);
  test_clear_buffer_uav_formats(c);
  test_resource_view_bounds_validation(c);
  test_attachmentless_scissor_clamping(c);
  test_gs50_stream_output(c);
  test_shared_mutable_srgb_views(c);
  test_hotpath_binding_and_retention(c);
  test_shadow_pcf_fp_contract(c);
  test_compute_buffer_copy_hazards(c);

  emit("[SUMMARY] passed=%d failed=%d", g_passes, g_fails);
  if (g_out != stdout)
    fclose(g_out);
  return g_fails;
}
