#include "stddef.h"
#include "stdint.h"
#include "stdbool.h"

#ifndef __AIRCONV_H
#define __AIRCONV_H

#define AIRCONV_VERSION 37

#ifdef __cplusplus
#include <string>

enum class SM50BindingType : uint32_t {
  ConstantBuffer,
  Sampler,
  SRV,
  UAV,
};
#else
typedef uint32_t SM50BindingType;
#endif

enum SM50_BINDING_INDEX: uint32_t {
  SM50_BINDING_INDEX_CONSTANT_BUFFER = 0,
  SM50_BINDING_INDEX_ARGUMENT_TABLE = 1,
  SM50_BINDING_INDEX_VERTEX_BUFFER = 2,
  SM50_BINDING_INDEX_INDEX_BUFFER = 3,
  SM50_BINDING_INDEX_DRAW_ARGUMENTS = 4,
  SM50_BINDING_INDEX_INDIRECT_ARGUMENTS = 4,
  SM50_BINDING_INDEX_STREAM_OUTPUT0 = 5,
  /* For multiple stages in the same shader function */
  SM50_BINDING_INDEX_CONSTANT_BUFFER2 = 6,
  SM50_BINDING_INDEX_ARGUMENT_TABLE2 = 7,

  SM50_BINDING_INDEX_ROOT_ARGUMENTS = 0,
  SM50_BINDING_INDEX_STATIC_SAMPLERS = 1,
};

enum MTL_SM50_SHADER_ARGUMENT_FLAG : uint32_t {
  MTL_SM50_SHADER_ARGUMENT_BUFFER = 1 << 0,
  MTL_SM50_SHADER_ARGUMENT_TEXTURE = 1 << 1,
  MTL_SM50_SHADER_ARGUMENT_ELEMENT_WIDTH = 1 << 2,
  MTL_SM50_SHADER_ARGUMENT_UAV_COUNTER = 1 << 3,
  MTL_SM50_SHADER_ARGUMENT_TEXTURE_MINLOD_CLAMP = 1 << 4,
  MTL_SM50_SHADER_ARGUMENT_TBUFFER_OFFSET = 1 << 5,
  MTL_SM50_SHADER_ARGUMENT_TEXTURE_ARRAY = 1 << 6,
  MTL_SM50_SHADER_ARGUMENT_READ_ACCESS = 1 << 10,
  MTL_SM50_SHADER_ARGUMENT_WRITE_ACCESS = 1 << 11,
};

struct MTL_SM50_SHADER_ARGUMENT {
  SM50BindingType Type;
  /**
  bind point of it's corresponding resource space
  constant buffer:    cb1 -> 1
  srv:                t10 -> 10
  uav:                u0  -> 0
  sampler:            s2  -> 2
  */
  uint32_t SM50BindingSlot;
  enum MTL_SM50_SHADER_ARGUMENT_FLAG Flags;
  uint32_t StructurePtrOffset;
};

enum MTL_TESSELLATOR_OUTPUT_PRIMITIVE {
  MTL_TESSELLATOR_OUTPUT_POINT = 1,
  MTL_TESSELLATOR_OUTPUT_LINE = 2,
  MTL_TESSELLATOR_OUTPUT_TRIANGLE_CW = 3,
  MTL_TESSELLATOR_TRIANGLE_CCW = 4
};

struct MTL_TESSELLATOR_REFLECTION {
  uint32_t Partition;
  float MaxFactor;
  enum MTL_TESSELLATOR_OUTPUT_PRIMITIVE OutputPrimitive;
  uint8_t Domain;
  uint8_t InputControlPointCount;
  uint8_t OutputControlPointCount;
  uint8_t MaxPatchConstantOutputReg; /* bits 0..6: reg count, bit 7: has_cp_tgsm */
  uint32_t RawThreadsPerPatch;       /* unpadded threads/patch for D3D11 wide Object TG */
};

struct MTL_GEOMETRY_SHADER_PASS_THROUGH {
  uint8_t RenderTargetArrayIndexReg;
  uint8_t RenderTargetArrayIndexComponent;
  uint8_t ViewportArrayIndexReg;
  uint8_t ViewportArrayIndexComponent;
};

struct MTL_GEOMETRY_SHADER_REFLECTION {
  union {
    struct MTL_GEOMETRY_SHADER_PASS_THROUGH Data;
    uint32_t GSPassThrough;
  };
  uint32_t Primitive;
  uint8_t MeshThreadsList;
  uint8_t MeshThreadsStrip;
  uint8_t MeshThreadsNoRastList;
  uint8_t MeshThreadsNoRastStrip;
  uint16_t MaxVertexOutput;
  uint16_t MaxPrimitiveOutput;
  uint16_t VertexOutputBytes;
  uint16_t PrimitiveOutputBytes;
  uint8_t InstanceCount;
  uint8_t OutputTopology;
  uint16_t Reserved;
};

struct MTL_POST_TESSELLATOR_REFLECTION {
  uint32_t MaxPotentialTessFactor;
  uint32_t MaxPatchConstantInputReg;
  uint32_t NumClipDistanceScalars;
  uint32_t DefaultMeshThreadgroupSize;
};

struct MTL_PIXEL_SHADER_REFLECTION {
  uint32_t ValidRenderTargets;
  uint32_t HasCoverageOutput;
};

struct MTL_SHADER_REFLECTION {
  uint32_t ConstanttBufferTableBindIndex;
  uint32_t ArgumentBufferBindIndex;
  uint32_t NumConstantBuffers;
  uint32_t NumArguments;
  union {
    uint32_t ThreadgroupSize[3];
    struct MTL_TESSELLATOR_REFLECTION Tessellator;
    struct MTL_GEOMETRY_SHADER_REFLECTION GeometryShader;
    struct MTL_POST_TESSELLATOR_REFLECTION PostTessellator;
    /**
    \deprecated for compatibility, use PixelShader.ValidRenderTargets instead
     */
    uint32_t PSValidRenderTargets;
    struct {
      struct MTL_PIXEL_SHADER_REFLECTION PixelShader;
      /* Output registers declared uint/sint in the DXBC signature.
       * Float-declared outputs are redeclared to match an integer RTV
       * (see uint/sint_output_reg_mask), so only these registers can
       * still type-mismatch an integer attachment. */
      uint32_t PSUintOutputRegisterMask;
      uint32_t PSSintOutputRegisterMask;
    };
  };
  uint16_t ConstantBufferSlotMask;
  uint16_t SamplerSlotMask;
  uint64_t UAVSlotMask;
  uint64_t SRVSlotMaskHi;
  uint64_t SRVSlotMaskLo;
  uint32_t NumOutputElement;
  uint32_t ThreadsPerPatch;
  uint32_t ArgumentTableQwords;
};

#if defined(__LP64__) || defined(_WIN64)
typedef void *sm50_ptr64_t;
#else
typedef struct sm50_ptr64_t {
  uint64_t impl;

#ifdef __cplusplus
  sm50_ptr64_t() {
    impl = 0;
  }

  sm50_ptr64_t(void * ptr) {
    impl = (uint64_t)ptr;
  }

  sm50_ptr64_t(uint64_t v) {
    impl = v;
  }

  operator uint64_t () const {
    return impl;
  }
#endif

} sm50_ptr64_t;
#endif

typedef sm50_ptr64_t sm50_shader_t;
typedef sm50_ptr64_t sm50_bitcode_t;
typedef sm50_ptr64_t sm50_error_t;

#ifdef _WIN32
#ifdef WIN_EXPORT
#define AIRCONV_API __declspec(dllexport)
#else
#define AIRCONV_API __declspec(dllimport)
#endif
#else
#define AIRCONV_API __attribute__((sysv_abi))
#endif

struct SM50_COMPILED_BITCODE {
  sm50_ptr64_t Data;
  uint64_t Size;
};

#ifdef __cplusplus

inline uint32_t
GetArgumentIndex(SM50BindingType Type, uint32_t SM50BindingSlot) {
  switch (Type) {
  case SM50BindingType::ConstantBuffer:
    return SM50BindingSlot;
  case SM50BindingType::Sampler:
    return SM50BindingSlot + 32;
  case SM50BindingType::SRV:
    return SM50BindingSlot * 3 + 128;
  case SM50BindingType::UAV:
    return SM50BindingSlot * 3 + 512;
  }
};

inline uint32_t GetArgumentIndex(struct MTL_SM50_SHADER_ARGUMENT &Argument) {
  return GetArgumentIndex(Argument.Type, Argument.SM50BindingSlot);
};

extern "C" {
#endif

enum SM50_SHADER_COMPILATION_ARGUMENT_TYPE {
  SM50_SHADER_EMULATE_VERTEX_STREAM_OUTPUT = 1,
  SM50_SHADER_COMMON = 2,
  SM50_SHADER_PSO_PIXEL_SHADER = 3,
  SM50_SHADER_IA_INPUT_LAYOUT = 4,
  SM50_SHADER_GS_PASS_THROUGH = 5,
  SM50_SHADER_PSO_GEOMETRY_SHADER = 6,
  SM50_SHADER_PSO_TESSELLATOR = 7,
  SM50_SHADER_ROOT_SIGNATURE = 8,
  SM50_SHADER_ROOT_SIGNATURE2 = 9,
  SM50_SHADER_ARGUMENT_TYPE_MAX = 0xffffffff,
};

struct SM50_SHADER_COMPILATION_ARGUMENT_DATA {
  void *next;
  enum SM50_SHADER_COMPILATION_ARGUMENT_TYPE type;
};

struct SM50_STREAM_OUTPUT_ELEMENT {
  uint32_t reg_id;
  uint32_t component;
  uint32_t output_slot;
  uint32_t offset;
};

struct SM50_SHADER_EMULATE_VERTEX_STREAM_OUTPUT_DATA {
  void *next;
  enum SM50_SHADER_COMPILATION_ARGUMENT_TYPE type;
  uint32_t num_output_slots;
  uint32_t num_elements;
  uint32_t strides[4];
  struct SM50_STREAM_OUTPUT_ELEMENT *elements;
};

enum SM50_SHADER_METAL_VERSION {
  SM50_SHADER_METAL_300 = 300,
  SM50_SHADER_METAL_310 = 310,
  SM50_SHADER_METAL_320 = 320,
  SM50_SHADER_METAL_MAX = 0xffffffff,
};

enum SM50_SHADER_FLAG {
  SM50_SHADER_FLAG_SAMPLE_NAN_TO_ZERO = 1 << 0,
  SM50_SHADER_FLAG_DEFUSE_FMA = 1 << 1,
  SM50_SHADER_FLAG_NARROW_VARYINGS = 1 << 2,
};

struct SM50_SHADER_COMMON_DATA {
  void *next;
  enum SM50_SHADER_COMPILATION_ARGUMENT_TYPE type;
  enum SM50_SHADER_METAL_VERSION metal_version;
  enum SM50_SHADER_FLAG flags;
};

struct SM50_SHADER_PSO_PIXEL_SHADER_DATA {
  void *next;
  enum SM50_SHADER_COMPILATION_ARGUMENT_TYPE type;
  uint32_t sample_mask;
  bool dual_source_blending;
  bool disable_depth_output;
  uint32_t unorm_output_reg_mask;
  /** MTLPixelFormat */
  uint32_t pixel_formats[8];
  /* Float-typed output registers redeclared as uint/int because the
   * bound RTV has an integer format (undefined in D3D11; real hardware
   * bit-reinterprets, and Metal rejects the pipeline otherwise). */
  uint32_t uint_output_reg_mask;
  uint32_t sint_output_reg_mask;
};

struct SM50_IA_INPUT_ELEMENT {
  uint32_t reg;
  uint32_t slot;
  uint32_t aligned_byte_offset;
  /** MTLAttributeFormat */
  uint32_t format;
  uint32_t step_function: 1;
  uint32_t step_rate: 31;
};

enum SM50_INDEX_BUFFER_FORMAT {
  SM50_INDEX_BUFFER_FORMAT_NONE = 0,
  SM50_INDEX_BUFFER_FORMAT_UINT16 = 1,
  SM50_INDEX_BUFFER_FORMAT_UINT32 = 2,
  SM50_INDEX_BUFFER_FORMAT_DYNAMIC = 3,
};

struct SM50_SHADER_IA_INPUT_LAYOUT_DATA {
  void *next;
  enum SM50_SHADER_COMPILATION_ARGUMENT_TYPE type;
  enum SM50_INDEX_BUFFER_FORMAT index_buffer_format;
  uint32_t slot_mask;
  uint32_t num_elements;
  struct SM50_IA_INPUT_ELEMENT *elements;
};

struct SM50_SHADER_GS_PASS_THROUGH_DATA {
  void *next;
  enum SM50_SHADER_COMPILATION_ARGUMENT_TYPE type;
  union {
    struct MTL_GEOMETRY_SHADER_PASS_THROUGH Data;
    uint32_t DataEncoded;
  };
  bool RasterizationDisabled;
};

struct SM50_SHADER_PSO_GEOMETRY_SHADER_DATA {
  void *next;
  enum SM50_SHADER_COMPILATION_ARGUMENT_TYPE type;
  bool strip_topology;
  bool rasterization_disabled;
  uint32_t mesh_tg_size;
  uint32_t max_object_threads;
};

struct SM50_SHADER_PSO_TESSELLATOR_DATA {
  void *next;
  enum SM50_SHADER_COMPILATION_ARGUMENT_TYPE type;
  uint32_t max_potential_tess_factor;
  uint32_t mesh_tg_size;
  uint32_t patch_per_group;
  uint32_t ds_pc_reg_count_plus_one; /* 0 = use HS max_patch_constant_output_register, k+1 = k regs */
};

struct SM50_SHADER_ROOT_SIGNATURE_DATA {
  void *next;
  enum SM50_SHADER_COMPILATION_ARGUMENT_TYPE type;
  const void* bytecode;
  size_t bytecode_length;
};

AIRCONV_API int SM50Initialize(
  const void *pBytecode, size_t BytecodeSize, sm50_shader_t *ppShader,
  struct MTL_SHADER_REFLECTION *pRefl, sm50_error_t *ppError
);
AIRCONV_API void SM50Destroy(sm50_shader_t pShader);
AIRCONV_API int SM50Compile(
  sm50_shader_t pShader, struct SM50_SHADER_COMPILATION_ARGUMENT_DATA *pArgs,
  const char *FunctionName, sm50_bitcode_t *ppBitcode, sm50_error_t *ppError
);
AIRCONV_API void SM50GetCompiledBitcode(
  sm50_bitcode_t pBitcode, struct SM50_COMPILED_BITCODE *pData
);
AIRCONV_API void SM50DestroyBitcode(sm50_bitcode_t pBitcode);
AIRCONV_API size_t SM50GetErrorMessage(sm50_error_t pError, char *pBuffer, size_t BufferSize);
AIRCONV_API void SM50FreeError(sm50_error_t pError);

AIRCONV_API int SM50CompileTessellationPipelineHull(
  sm50_shader_t pVertexShader, sm50_shader_t pHullShader,
  struct SM50_SHADER_COMPILATION_ARGUMENT_DATA *pHullShaderArgs,
  const char *FunctionName, sm50_bitcode_t *ppBitcode, sm50_error_t *ppError
);
AIRCONV_API int SM50CompileTessellationPipelineDomain(
  sm50_shader_t pHullShader, sm50_shader_t pDomainShader,
  struct SM50_SHADER_COMPILATION_ARGUMENT_DATA *pDomainShaderArgs,
  const char *FunctionName, sm50_bitcode_t *ppBitcode, sm50_error_t *ppError
);

AIRCONV_API int SM50CompileGeometryPipelineVertex(
  sm50_shader_t pVertexShader, sm50_shader_t pGeometryShader,
  struct SM50_SHADER_COMPILATION_ARGUMENT_DATA *pVertexShaderArgs,
  const char *FunctionName, sm50_bitcode_t *ppBitcode, sm50_error_t *ppError
);
AIRCONV_API int SM50CompileGeometryPipelineGeometry(
  sm50_shader_t pVertexShader, sm50_shader_t pGeometryShader,
  struct SM50_SHADER_COMPILATION_ARGUMENT_DATA *pGeometryShaderArgs,
  const char *FunctionName, sm50_bitcode_t *ppBitcode, sm50_error_t *ppError
);

AIRCONV_API void SM50GetArgumentsInfo(
  sm50_shader_t pShader, struct MTL_SM50_SHADER_ARGUMENT *pConstantBuffers,
  struct MTL_SM50_SHADER_ARGUMENT *pArguments
);

#ifdef __cplusplus
};

struct SM50_GS_WARP_CONFIG {
  uint32_t vertex_per_warp;
  uint32_t vertex_increment;
  uint32_t warp_primitive_count;
  uint32_t vertex_per_primitive;
  uint32_t num_mask_words;
  uint32_t header_bytes;
  uint32_t payload_bytes;
  uint32_t mesh_tg_size;
};

inline SM50_GS_WARP_CONFIG
SM50ComputeGSWarpConfig(
    uint32_t primitive, bool is_strip, uint32_t vs_num_output_elements,
    uint32_t gs_max_vertex_output, uint32_t gs_max_primitive_output,
    uint32_t gs_vertex_output_bytes, uint32_t gs_primitive_output_bytes,
    uint32_t gs_instance_count, bool rasterization_disabled,
    uint32_t max_object_threads
) {
  SM50_GS_WARP_CONFIG cfg{};
  constexpr uint32_t kMaxPayloadBytes = 16256u;
  constexpr uint32_t kMaxMeshGridGroups = 1024u;
  constexpr uint32_t kMeshOutputBudgetBytes = 12288u;
  constexpr uint32_t kMaxMeshTGSize = 64u;

  uint32_t vpp = 0;
  bool eff_strip = false;
  bool is_triadj_strip = false;
  if (primitive == 1u) {
    vpp = 1u;
  } else if (primitive == 2u) {
    vpp = 2u;
    eff_strip = is_strip;
  } else if (primitive == 3u) {
    vpp = 3u;
    eff_strip = is_strip;
  } else if (primitive == 6u) {
    vpp = 4u;
    eff_strip = is_strip;
  } else if (primitive == 7u) {
    vpp = 6u;
    is_triadj_strip = is_strip;
  } else if (primitive >= 8u && primitive <= 39u) {
    vpp = primitive - 7u;
  } else {
    return cfg;
  }

  uint32_t vs_regs = vs_num_output_elements > 0u ? vs_num_output_elements : 1u;
  uint32_t vs_stride = vs_regs * 16u;
  uint32_t inst_count = gs_instance_count > 0u ? gs_instance_count : 1u;
  uint32_t max_mesh_prims = max_object_threads >= 512u ? 512u : 256u;

  auto compute_k_upper = [&](bool no_rast) -> uint32_t {
    if (no_rast)
      return 32u;
    if (gs_max_vertex_output == 0u || gs_max_primitive_output == 0u)
      return 1u;
    uint32_t v_bytes = gs_vertex_output_bytes >= 16u ? gs_vertex_output_bytes : 16u;
    uint32_t p_bytes = gs_primitive_output_bytes;
    uint32_t bytes_per_invoc = gs_max_vertex_output * v_bytes + gs_max_primitive_output * p_bytes;
    uint32_t k = kMaxMeshTGSize;
    uint32_t k_v = 256u / gs_max_vertex_output;
    uint32_t k_p = max_mesh_prims / gs_max_primitive_output;
    if (k_v < k) k = k_v;
    if (k_p < k) k = k_p;
    if (bytes_per_invoc > 0u) {
      uint32_t k_b = kMeshOutputBudgetBytes / bytes_per_invoc;
      if (k_b < k) k = k_b;
    }
    return k < 1u ? 1u : k;
  };

  cfg.vertex_per_primitive = vpp;

  if (max_object_threads == 0u) {
    // Legacy 32-thread mode (used by callers like D3D12 that dispatch fixed 32-thread warps).
    if (is_triadj_strip) {
      cfg.vertex_per_warp = 32u;
      cfg.vertex_increment = 28u;
      cfg.warp_primitive_count = 14u;
    } else if (eff_strip) {
      cfg.vertex_per_warp = 32u;
      uint32_t overlap = vpp - 1u;
      cfg.vertex_increment = 32u - overlap;
      cfg.warp_primitive_count = 32u - overlap;
    } else if (vpp > 16u) {
      cfg.vertex_per_warp = vpp;
      cfg.vertex_increment = vpp;
      cfg.warp_primitive_count = 1u;
    } else {
      cfg.warp_primitive_count = 32u / vpp;
      cfg.vertex_per_warp = cfg.warp_primitive_count * vpp;
      cfg.vertex_increment = cfg.vertex_per_warp;
    }
    cfg.num_mask_words = 1u;
    cfg.header_bytes = 16u;
  } else if (is_triadj_strip) {
    // Triangle-adjacency strip uses 32-thread wrap-around modular indexing.
    cfg.vertex_per_warp = 32u;
    cfg.vertex_increment = 28u;
    cfg.warp_primitive_count = 14u;
    cfg.num_mask_words = 1u;
    cfg.header_bytes = 16u;
  } else {
    uint32_t obj_cap = max_object_threads > 512u ? 512u : max_object_threads;
    if (obj_cap < 32u)
      obj_cap = 32u;
    uint32_t k_rast_upper = compute_k_upper(false);
    uint32_t k_for_grid = (k_rast_upper > 32u) ? (k_rast_upper & ~31u) : k_rast_upper;
    uint32_t max_prims_grid = (kMaxMeshGridGroups * k_for_grid) / inst_count;
    if (max_prims_grid < 1u)
      max_prims_grid = 1u;

    auto fit_for_header = [&](uint32_t hdr_bytes) {
      uint32_t max_v_payload = (hdr_bytes < kMaxPayloadBytes) ? ((kMaxPayloadBytes - hdr_bytes) / vs_stride) : 0u;
      uint32_t max_v = obj_cap < max_v_payload ? obj_cap : max_v_payload;
      if (!eff_strip) {
        uint32_t p = max_v / vpp;
        if (p > max_prims_grid) p = max_prims_grid;
        if (p < 1u) p = 1u;
        cfg.warp_primitive_count = p;
        cfg.vertex_per_warp = p * vpp;
        cfg.vertex_increment = cfg.vertex_per_warp;
      } else if (primitive == 2u) {
        uint32_t v = max_v < (max_prims_grid + 1u) ? max_v : (max_prims_grid + 1u);
        if (v < 2u) v = 2u;
        cfg.vertex_per_warp = v;
        cfg.vertex_increment = v - 1u;
        cfg.warp_primitive_count = v - 1u;
      } else if (primitive == 3u) {
        // Keep vertex_per_warp even so vertex_increment = V - 2 is even (preserves strip winding parity).
        uint32_t v = max_v < (max_prims_grid + 2u) ? max_v : (max_prims_grid + 2u);
        v &= ~1u;
        if (v < 4u) v = 4u;
        cfg.vertex_per_warp = v;
        cfg.vertex_increment = v - 2u;
        cfg.warp_primitive_count = v - 2u;
      } else {
        uint32_t v = max_v < (max_prims_grid + 3u) ? max_v : (max_prims_grid + 3u);
        if (v < 4u) v = 4u;
        cfg.vertex_per_warp = v;
        cfg.vertex_increment = v - 3u;
        cfg.warp_primitive_count = v - 3u;
      }
      cfg.num_mask_words = (cfg.warp_primitive_count + 31u) / 32u;
      cfg.header_bytes = ((2u + cfg.num_mask_words) * 4u + 15u) & ~15u;
    };

    fit_for_header(16u);
    if (cfg.header_bytes + cfg.vertex_per_warp * vs_stride > kMaxPayloadBytes) {
      fit_for_header(cfg.header_bytes);
    }
  }

  uint32_t payload_bytes = (cfg.header_bytes + cfg.vertex_per_warp * vs_stride + 15u) & ~15u;
  if (payload_bytes > kMaxPayloadBytes)
    payload_bytes = kMaxPayloadBytes;
  if (payload_bytes < 16u)
    payload_bytes = 16u;
  cfg.payload_bytes = payload_bytes;

  uint32_t total_invocations = cfg.warp_primitive_count * inst_count;
  uint32_t k_upper = compute_k_upper(rasterization_disabled);
  uint32_t k = k_upper < total_invocations ? k_upper : total_invocations;
  if (k > 32u && k < total_invocations) {
    k &= ~31u;
  }
  cfg.mesh_tg_size = k < 1u ? 1u : k;

  return cfg;
}

inline std::string SM50GetErrorMessageString(sm50_error_t pError) {
  std::string str;
  str.resize(256);
  auto size = SM50GetErrorMessage(pError, str.data(), str.size());
  str.resize(size);
  return str;
};

#endif

#endif
