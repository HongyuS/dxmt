#include <metal_stdlib>

using namespace metal;

enum class partitioning {
  integer,
  pow2,
  fractional_odd,
  fractional_even,
};

enum class ts_topo : uint {
  triangle_cw = 0,
  triangle_ccw = 1,
  line = 2,
  point = 3,
};

// 65-entry constant reciprocal LUT replacing 64-bit fxp32_invb
constant float kRecipLUT[65] = {
    0.0f,
    1.0f / 1.0f,  1.0f / 2.0f,  1.0f / 3.0f,  1.0f / 4.0f,
    1.0f / 5.0f,  1.0f / 6.0f,  1.0f / 7.0f,  1.0f / 8.0f,
    1.0f / 9.0f,  1.0f / 10.0f, 1.0f / 11.0f, 1.0f / 12.0f,
    1.0f / 13.0f, 1.0f / 14.0f, 1.0f / 15.0f, 1.0f / 16.0f,
    1.0f / 17.0f, 1.0f / 18.0f, 1.0f / 19.0f, 1.0f / 20.0f,
    1.0f / 21.0f, 1.0f / 22.0f, 1.0f / 23.0f, 1.0f / 24.0f,
    1.0f / 25.0f, 1.0f / 26.0f, 1.0f / 27.0f, 1.0f / 28.0f,
    1.0f / 29.0f, 1.0f / 30.0f, 1.0f / 31.0f, 1.0f / 32.0f,
    1.0f / 33.0f, 1.0f / 34.0f, 1.0f / 35.0f, 1.0f / 36.0f,
    1.0f / 37.0f, 1.0f / 38.0f, 1.0f / 39.0f, 1.0f / 40.0f,
    1.0f / 41.0f, 1.0f / 42.0f, 1.0f / 43.0f, 1.0f / 44.0f,
    1.0f / 45.0f, 1.0f / 46.0f, 1.0f / 47.0f, 1.0f / 48.0f,
    1.0f / 49.0f, 1.0f / 50.0f, 1.0f / 51.0f, 1.0f / 52.0f,
    1.0f / 53.0f, 1.0f / 54.0f, 1.0f / 55.0f, 1.0f / 56.0f,
    1.0f / 57.0f, 1.0f / 58.0f, 1.0f / 59.0f, 1.0f / 60.0f,
    1.0f / 61.0f, 1.0f / 62.0f, 1.0f / 63.0f, 1.0f / 64.0f,
};

// Small epsilon above 1.0f so fractional_odd promotes 1.0 -> ceil_odd == 3 smoothly
constant float kFracOddPromoteMin = 1.0f + (1.0f / 65536.0f);

static inline float clamp_non_nan(float v, float lo, float hi) {
  float safe = isnan(v) ? 0.0f : v;
  return clamp(safe, lo, hi);
}

template <partitioning P>
static inline float regularize_factor(float f, float max_f) {
  float c = clamp_non_nan(f, 1.0f, max_f);
  return clamp(ceil(c), 1.0f, 64.0f);
}

template <>
inline float regularize_factor<partitioning::pow2>(float f, float max_f) {
  uint c = (uint)clamp(ceil(clamp_non_nan(f, 1.0f, max_f)), 1.0f, 64.0f);
  uint p2 = (c <= 1u) ? 1u : (1u << (32u - clz(c - 1u)));
  return (float)min(p2, 64u);
}

template <>
inline float regularize_factor<partitioning::fractional_odd>(float f, float max_f) {
  return clamp_non_nan(f, 1.0f, min(max_f, 63.0f));
}

template <>
inline float regularize_factor<partitioning::fractional_even>(float f, float max_f) {
  return clamp_non_nan(f, 2.0f, min(max_f, 64.0f));
}

template <partitioning P>
static inline uint get_int_factor(float f) {
  return (uint)ceil(f);
}

template <>
inline uint get_int_factor<partitioning::fractional_odd>(float f) {
  uint c = (uint)ceil(f);
  return (c & 1u) ? c : (c + 1u);
}

template <>
inline uint get_int_factor<partitioning::fractional_even>(float f) {
  uint c = (uint)ceil(f);
  return (c & 1u) ? (c + 1u) : c;
}

template <partitioning P>
static inline float place_half_1d_inv(uint i, uint n_int, float inv_f) {
  if (i == 0u)
    return 0.0f;
  if (i * 2u == n_int)
    return 0.5f;
  return (float)i * kRecipLUT[n_int];
}

template <>
inline float place_half_1d_inv<partitioning::fractional_odd>(uint i, uint n_int, float inv_f) {
  if (i == 0u || n_int <= 1u)
    return 0.0f;
  float maxh = fma(-0.5f, inv_f, 0.5f);
  return min((float)i * inv_f, maxh);
}

template <>
inline float place_half_1d_inv<partitioning::fractional_even>(uint i, uint n_int, float inv_f) {
  if (i == 0u)
    return 0.0f;
  if (i * 2u == n_int)
    return 0.5f;
  return min((float)i * inv_f, 0.5f);
}

template <partitioning P>
static inline float place_sym_1d_inv(uint i, uint n_int, float inv_f) {
  if (n_int == 0u)
    return 0.5f;
  uint i_ref = n_int - i;
  if (i == i_ref)
    return 0.5f;
  float t = place_half_1d_inv<P>(min(i, i_ref), n_int, inv_f);
  return (i_ref < i) ? (1.0f - t) : t;
}

template <partitioning P>
static inline float place_sym_1d(uint i, uint n_int, float f) {
  float inv_f = (P == partitioning::integer || P == partitioning::pow2) ? kRecipLUT[n_int] : (1.0f / f);
  return place_sym_1d_inv<P>(i, n_int, inv_f);
}

// ---------------------------------------------------------------------------
// O(1) Trapezoid Strip Slot Counting & Decoding (Pure {k, k+1, k+2} Strip)
// ---------------------------------------------------------------------------

static inline uint fan_slots(uint c) {
  return c ? (3u * ((c + 1u) >> 1) + ((c & 1u) ? 0u : 1u)) : 0u;
}

static inline uint trapezoid_slots(uint n_out, uint n_in) {
  uint a = max(n_out, n_in);
  uint b = min(n_out, n_in);
  if (a <= b + 2u) {
    return a + b + 2u;
  }
  uint e = a - (b + 2u);
  uint e_l = e >> 1;
  uint e_r = e - e_l;
  return fan_slots(e_l) + (2u * b + 4u) + fan_slots(e_r);
}

struct TrapElem {
  ushort idx;
  bool is_inner;
  bool starts_tri;
  bool flip;
};

static inline TrapElem decode_case2(uint b, uint k, uint l_base, bool swap_oi) {
  uint total = 2u * b + 4u;
  TrapElem res;
  if (k == 0u) {
    res.idx = (ushort)l_base;
    res.is_inner = swap_oi;
  } else if (k == total - 1u) {
    res.idx = (ushort)(l_base + b + 2u);
    res.is_inner = swap_oi;
  } else if ((k & 1u) != 0u) {
    res.idx = (ushort)(l_base + ((k + 1u) >> 1));
    res.is_inner = swap_oi;
  } else {
    res.idx = (ushort)((k - 2u) >> 1);
    res.is_inner = !swap_oi;
  }
  res.starts_tri = (k + 2u < total);
  res.flip = (((k & 1u) != 0u) != swap_oi);
  return res;
}

static inline TrapElem decode_fan(uint c, uint k, uint l_base, uint s_apex, bool swap_oi) {
  // Exact floor(k / 3) for all k <= 511
  uint g = (k * 171u) >> 9;
  uint r = k - g * 3u;
  TrapElem res;
  if (r == 2u) {
    res.idx = (ushort)s_apex;
    res.is_inner = !swap_oi;
    res.starts_tri = false;
    res.flip = false;
  } else {
    res.idx = (ushort)(l_base + 2u * g + r);
    res.is_inner = swap_oi;
    res.starts_tri = (2u * g + r < c);
    res.flip = ((r != 0u) != swap_oi);
  }
  return res;
}

static inline TrapElem decode_trapezoid(uint n_out, uint n_in, uint k) {
  bool swap_oi = (n_in > n_out);
  uint a = swap_oi ? n_in : n_out;
  uint b = swap_oi ? n_out : n_in;

  if (a == b) {
    uint total = 2u * a + 2u;
    TrapElem res;
    bool odd = (k & 1u) != 0u;
    res.idx = (ushort)(k >> 1);
    res.is_inner = (odd != swap_oi);
    res.starts_tri = (k + 2u < total);
    res.flip = ((!odd) != swap_oi);
    return res;
  }
  if (a == b + 1u) {
    uint total = 2u * b + 3u;
    TrapElem res;
    if (k == 0u) {
      res.idx = 0;
      res.is_inner = swap_oi;
    } else if ((k & 1u) != 0u) {
      res.idx = (ushort)((k + 1u) >> 1);
      res.is_inner = swap_oi;
    } else {
      res.idx = (ushort)((k - 2u) >> 1);
      res.is_inner = !swap_oi;
    }
    res.starts_tri = (k + 2u < total);
    res.flip = (((k & 1u) != 0u) != swap_oi);
    return res;
  }
  if (a == b + 2u) {
    return decode_case2(b, k, 0u, swap_oi);
  }

  uint e = a - (b + 2u);
  uint e_l = e >> 1;
  uint e_r = e - e_l;
  uint s_l = fan_slots(e_l);
  uint s_m = 2u * b + 4u;
  if (k < s_l) {
    return decode_fan(e_l, k, 0u, 0u, swap_oi);
  }
  k -= s_l;
  if (k < s_m) {
    return decode_case2(b, k, e_l, swap_oi);
  }
  k -= s_m;
  return decode_fan(e_r, k, e_l + b + 2u, b, swap_oi);
}

// ---------------------------------------------------------------------------
// Object-Stage Patch Evaluation (O(1) Slot Count + Compact Descriptor Write)
// ---------------------------------------------------------------------------

template <partitioning P, bool IsPoint>
static inline uint eval_tri_impl(
    uint orig_p, float max_f, float in_raw, float out0_raw, float out1_raw, float out2_raw,
    threadgroup uint *tg_desc_dst
) {
  if (isnan(out0_raw) || out0_raw <= 0.0f) return 0u;
  if (isnan(out1_raw) || out1_raw <= 0.0f) return 0u;
  if (isnan(out2_raw) || out2_raw <= 0.0f) return 0u;

  float in0f = regularize_factor<P>(in_raw, max_f);
  float out0f = regularize_factor<P>(out0_raw, max_f);
  float out1f = regularize_factor<P>(out1_raw, max_f);
  float out2f = regularize_factor<P>(out2_raw, max_f);

  if (P == partitioning::fractional_odd) {
    if (out0f != 1.0f || out1f != 1.0f || out2f != 1.0f || in0f != 1.0f) {
      in0f = max(kFracOddPromoteMin, in0f);
    }
  } else if (P != partitioning::fractional_even) {
    if (out0f != 1.0f || out1f != 1.0f || out2f != 1.0f) {
      in0f = max(2.0f, in0f);
    }
  }

  uint o0 = get_int_factor<P>(out0f);
  uint o1 = get_int_factor<P>(out1f);
  uint o2 = get_int_factor<P>(out2f);
  uint in0 = get_int_factor<P>(in0f);

  if (P == partitioning::integer || P == partitioning::pow2) {
    tg_desc_dst[0] = o0 | (o1 << 8) | (o2 << 16) | (in0 << 24);
    tg_desc_dst[1] = orig_p;
  } else {
    tg_desc_dst[0] = as_type<uint>(out0f);
    tg_desc_dst[1] = as_type<uint>(out1f);
    tg_desc_dst[2] = as_type<uint>(out2f);
    tg_desc_dst[3] = as_type<uint>(in0f);
    tg_desc_dst[4] = orig_p;
  }

  uint R = in0 >> 1;
  uint p = in0 & 1u;

  if (IsPoint) {
    if (R == 0u)
      return 3u;
    uint ring0 = o0 + o1 + o2;
    uint interior = 3u * (R - 1u) * (R + p);
    uint center = p ? 3u : 1u;
    return ring0 + interior + center;
  } else {
    if (R == 0u)
      return 3u;
    uint in_r0 = in0 - 2u;
    uint ring0 = trapezoid_slots(o1, in_r0) + trapezoid_slots(o2, in_r0) + trapezoid_slots(o0, in_r0);
    uint interior = 6u * (R - 1u) * (R + p);
    uint center = p ? 3u : 0u;
    return ring0 + interior + center;
  }
}

template <partitioning P, bool IsPoint>
static inline uint eval_quad_impl(
    uint orig_p, float max_f, float in0_raw, float in1_raw,
    float out0_raw, float out1_raw, float out2_raw, float out3_raw,
    threadgroup uint *tg_desc_dst
) {
  if (isnan(out0_raw) || out0_raw <= 0.0f) return 0u;
  if (isnan(out1_raw) || out1_raw <= 0.0f) return 0u;
  if (isnan(out2_raw) || out2_raw <= 0.0f) return 0u;
  if (isnan(out3_raw) || out3_raw <= 0.0f) return 0u;

  float in0f = regularize_factor<P>(in0_raw, max_f);
  float in1f = regularize_factor<P>(in1_raw, max_f);
  float out0f = regularize_factor<P>(out0_raw, max_f);
  float out1f = regularize_factor<P>(out1_raw, max_f);
  float out2f = regularize_factor<P>(out2_raw, max_f);
  float out3f = regularize_factor<P>(out3_raw, max_f);

  if (P == partitioning::fractional_odd) {
    if (out0f != 1.0f || out1f != 1.0f || out2f != 1.0f || out3f != 1.0f || in0f != 1.0f || in1f != 1.0f) {
      in0f = max(kFracOddPromoteMin, in0f);
      in1f = max(kFracOddPromoteMin, in1f);
    }
  } else if (P != partitioning::fractional_even) {
    if (out0f != 1.0f || out1f != 1.0f || out2f != 1.0f || out3f != 1.0f) {
      in0f = max(2.0f, in0f);
      in1f = max(2.0f, in1f);
    } else if (in0f == 1.0f || in1f == 1.0f) {
      // DX11 quad spec: if all outside==1 and either inside==1, emit single 1x1 quad
      in0f = 1.0f;
      in1f = 1.0f;
    }
  }

  uint o0 = get_int_factor<P>(out0f);
  uint o1 = get_int_factor<P>(out1f);
  uint o2 = get_int_factor<P>(out2f);
  uint o3 = get_int_factor<P>(out3f);
  uint in0i = get_int_factor<P>(in0f);
  uint in1i = get_int_factor<P>(in1f);

  if (P == partitioning::integer || P == partitioning::pow2) {
    tg_desc_dst[0] = o0 | (o1 << 8) | (o2 << 16) | (o3 << 24);
    tg_desc_dst[1] = in0i | (in1i << 8) | (orig_p << 16);
  } else {
    tg_desc_dst[0] = as_type<uint>(out0f);
    tg_desc_dst[1] = as_type<uint>(out1f);
    tg_desc_dst[2] = as_type<uint>(out2f);
    tg_desc_dst[3] = as_type<uint>(out3f);
    tg_desc_dst[4] = as_type<uint>(in0f);
    tg_desc_dst[5] = as_type<uint>(in1f);
    tg_desc_dst[6] = orig_p;
  }

  uint min_in = min(in0i, in1i);
  uint R = min_in >> 1;

  if (IsPoint) {
    if (R == 0u)
      return 4u;
    uint outer = o0 + o1 + o2 + o3;
    uint interior = (in0i - 1u) * (in1i - 1u);
    return outer + interior;
  } else {
    if (R == 0u) {
      uint center_segs = max(in0i, in1i);
      return 2u * center_segs + 2u;
    }
    uint ring0 = trapezoid_slots(o0, in1i - 2u) + trapezoid_slots(o1, in0i - 2u) +
                 trapezoid_slots(o2, in1i - 2u) + trapezoid_slots(o3, in0i - 2u);
    uint m = R - 1u;
    uint u_base = in0i - 2u * m;
    uint v_base = in1i - 2u * m;
    uint interior = 4u * m * (2u * m + u_base + v_base - 2u);
    uint center = (min_in & 1u) ? (2u * (max(in0i, in1i) - 2u * R) + 2u) : 0u;
    return ring0 + interior + center;
  }
}

template <partitioning P>
static inline uint eval_iso_impl(
    uint orig_p, float max_f, float detail_raw, float density_raw, threadgroup uint *tg_desc_dst
) {
  if (isnan(detail_raw) || detail_raw <= 0.0f) return 0u;
  if (isnan(density_raw) || density_raw <= 0.0f) return 0u;

  float detail_f = regularize_factor<P>(detail_raw, max_f);
  float density_f = regularize_factor<P>(density_raw, max_f);
  uint detail_i = get_int_factor<P>(detail_f);
  uint density_i = get_int_factor<P>(density_f);

  if (P == partitioning::integer || P == partitioning::pow2) {
    tg_desc_dst[0] = detail_i | (density_i << 8);
    tg_desc_dst[1] = orig_p;
  } else {
    tg_desc_dst[0] = as_type<uint>(detail_f);
    tg_desc_dst[1] = as_type<uint>(density_f);
    tg_desc_dst[2] = orig_p;
  }

  return density_i * (detail_i + 1u);
}

// ---------------------------------------------------------------------------
// Object-Stage Parallel SIMD/TG Prefix Sum + Active Patch Compaction
// Returns grid_x (valid on flat_tid == 0)
// ---------------------------------------------------------------------------

__attribute__((always_inline)) uint ts_prefix_sum_compact(
    uint flat_tid, uint patch_per_group, uint desc_u32s, uint mesh_stride, uint topo_kind,
    uint batched_patch_start, threadgroup uint *tg_slots, threadgroup uint *tg_desc,
    threadgroup uint *tg_sg_scratch, object_data uint *payload_hdr, object_data uint *payload_prefix,
    object_data uint *payload_desc
) asm("dxmt.ts.prefix_sum_compact");

__attribute__((always_inline)) uint ts_prefix_sum_compact(
    uint flat_tid, uint patch_per_group, uint desc_u32s, uint mesh_stride, uint topo_kind,
    uint batched_patch_start, threadgroup uint *tg_slots, threadgroup uint *tg_desc,
    threadgroup uint *tg_sg_scratch, object_data uint *payload_hdr, object_data uint *payload_prefix,
    object_data uint *payload_desc
) {
  uint grid_x = 0u;

  if (patch_per_group <= 32u) {
    // Fast single-SIMDgroup path: ZERO barriers!
    if (flat_tid < 32u) {
      uint s = (flat_tid < patch_per_group) ? tg_slots[flat_tid] : 0u;
      uint active = (s > 0u) ? 1u : 0u;
      uint incl_slots = simd_prefix_inclusive_sum(s);
      uint excl_active = simd_prefix_exclusive_sum(active);
      uint total_slots = simd_sum(s);
      uint total_active = simd_sum(active);

      if (active != 0u) {
        payload_prefix[excl_active] = incl_slots;
        uint src_off = flat_tid * desc_u32s;
        uint dst_off = excl_active * desc_u32s;
        for (uint i = 0u; i < desc_u32s; i++) {
          payload_desc[dst_off + i] = tg_desc[src_off + i];
        }
      }

      if (flat_tid == 0u) {
        payload_hdr[0] = batched_patch_start;
        payload_hdr[1] = total_active;
        payload_hdr[2] = total_slots;
        payload_hdr[3] = 0u;
        if (total_slots > 0u) {
          if (topo_kind == (uint)ts_topo::point) {
            grid_x = (total_slots + mesh_stride - 1u) / mesh_stride;
          } else if (topo_kind == (uint)ts_topo::line) {
            grid_x = (total_slots <= 2u) ? 1u : ((total_slots - 2u) / mesh_stride + 1u);
          } else {
            grid_x = (total_slots <= 3u) ? 1u : ((total_slots - 3u) / mesh_stride + 1u);
          }
          grid_x = min(grid_x, 1024u);
        }
      }
    }
    return grid_x;
  }

  // General 2-SIMDgroup path for 33 <= patch_per_group <= 64 (1 barrier)
  uint s = 0u;
  uint active = 0u;
  uint incl_slots = 0u;
  uint excl_active = 0u;

  if (flat_tid < 64u) {
    s = (flat_tid < patch_per_group) ? tg_slots[flat_tid] : 0u;
    active = (s > 0u) ? 1u : 0u;
    incl_slots = simd_prefix_inclusive_sum(s);
    excl_active = simd_prefix_exclusive_sum(active);
    uint sg_total_slots = simd_sum(s);
    uint sg_total_active = simd_sum(active);
    if ((flat_tid & 31u) == 0u) {
      uint sg = flat_tid >> 5;
      tg_sg_scratch[sg] = sg_total_slots;
      tg_sg_scratch[2u + sg] = sg_total_active;
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (flat_tid < patch_per_group) {
    uint base_slots = (flat_tid >= 32u) ? tg_sg_scratch[0] : 0u;
    uint base_active = (flat_tid >= 32u) ? tg_sg_scratch[2] : 0u;
    if (active != 0u) {
      uint dst_a = base_active + excl_active;
      payload_prefix[dst_a] = base_slots + incl_slots;
      uint src_off = flat_tid * desc_u32s;
      uint dst_off = dst_a * desc_u32s;
      for (uint i = 0u; i < desc_u32s; i++) {
        payload_desc[dst_off + i] = tg_desc[src_off + i];
      }
    }
  }

  if (flat_tid == 0u) {
    uint total_slots = tg_sg_scratch[0] + tg_sg_scratch[1];
    uint total_active = tg_sg_scratch[2] + tg_sg_scratch[3];
    payload_hdr[0] = batched_patch_start;
    payload_hdr[1] = total_active;
    payload_hdr[2] = total_slots;
    payload_hdr[3] = 0u;
    if (total_slots > 0u) {
      if (topo_kind == (uint)ts_topo::point) {
        grid_x = (total_slots + mesh_stride - 1u) / mesh_stride;
      } else if (topo_kind == (uint)ts_topo::line) {
        grid_x = (total_slots <= 2u) ? 1u : ((total_slots - 2u) / mesh_stride + 1u);
      } else {
        grid_x = (total_slots <= 3u) ? 1u : ((total_slots - 3u) / mesh_stride + 1u);
      }
      grid_x = min(grid_x, 1024u);
    }
  }
  return grid_x;
}

// ---------------------------------------------------------------------------
// Mesh-Stage Binary Search & O(1) Domain Coordinate Decoders
// ---------------------------------------------------------------------------

struct ts_decode_result {
  float u;
  float v;
  float w;
  uint orig_patch_id;
  uint flags; // bit 0: active, bit 1: emit_prim, bit 2: flip_winding
};

static inline uint binary_search_prefix(
    uint global_slot, uint active_count, object_data const uint *prefix
) {
  uint lo = 0u;
  uint hi = active_count - 1u;
  while (lo < hi) {
    uint mid = (lo + hi) >> 1;
    if (global_slot < prefix[mid]) {
      hi = mid;
    } else {
      lo = mid + 1u;
    }
  }
  return lo;
}

template <partitioning P>
static inline float3 tri_outer_edge_point(uint edge, uint idx, uint n_seg, float f_edge) {
  float a = place_sym_1d<P>(idx, n_seg, f_edge);
  float b = 1.0f - a;
  if (edge == 0u)
    return float3(a, 0.0f, b);
  if (edge == 1u)
    return float3(b, a, 0.0f);
  return float3(0.0f, b, a);
}

template <partitioning P>
static inline float3 tri_interior_point(uint edge, uint ring_v, uint idx, uint n_seg, uint in0, float inv_in0) {
  if (n_seg == 0u) {
    return float3(1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 3.0f);
  }
  float p_r = place_half_1d_inv<P>(ring_v, in0, inv_in0);
  float s_inset = (2.0f / 3.0f) * p_r;
  uint idx_ref = n_seg - idx;
  float a, b;
  if (idx == idx_ref) {
    a = 0.5f * (1.0f - s_inset);
    b = a;
  } else {
    uint m_idx = min(idx, idx_ref);
    float delta = place_half_1d_inv<P>(ring_v + m_idx, in0, inv_in0) - p_r;
    float lo_v = s_inset + delta;
    float hi_v = fma(-2.0f, s_inset, 1.0f) - delta;
    a = (idx_ref < idx) ? hi_v : lo_v;
    b = (idx_ref < idx) ? lo_v : hi_v;
  }
  if (edge == 0u)
    return float3(a, s_inset, b);
  if (edge == 1u)
    return float3(b, a, s_inset);
  return float3(s_inset, b, a);
}

template <partitioning P, uint TopoKind>
static inline ts_decode_result decode_tri_impl(
    uint global_slot, uint tid, uint mesh_stride, object_data const uint *hdr,
    object_data const uint *prefix, object_data const uint *desc_buf
) {
  ts_decode_result out = {0.0f, 0.0f, 0.0f, 0u, 0u};
  uint total_slots = hdr[2];
  if (global_slot >= total_slots)
    return out;

  uint active_count = hdr[1];
  uint a;
  if (active_count <= 1u) {
    a = 0u;
  } else {
    // Uniform single-patch Mesh TG fast path (skips per-thread binary search at f>=16)
    uint tg_base = global_slot - tid;
    uint a0 = binary_search_prefix(tg_base, active_count, prefix);
    uint tg_end = tg_base + mesh_stride + ((TopoKind == (uint)ts_topo::point) ? 0u : 1u);
    a = (tg_end < prefix[a0]) ? a0 : binary_search_prefix(global_slot, active_count, prefix);
  }
  uint prev = (a > 0u) ? prefix[a - 1u] : 0u;
  uint local_slot = global_slot - prev;

  uint o0, o1, o2, in0, orig_p;
  float out0f, out1f, out2f, in0f;
  if (P == partitioning::integer || P == partitioning::pow2) {
    uint w0 = desc_buf[a * 2u + 0u];
    uint w1 = desc_buf[a * 2u + 1u];
    o0 = w0 & 0xFFu;
    o1 = (w0 >> 8) & 0xFFu;
    o2 = (w0 >> 16) & 0xFFu;
    in0 = (w0 >> 24) & 0xFFu;
    orig_p = w1;
    out0f = (float)o0;
    out1f = (float)o1;
    out2f = (float)o2;
    in0f = (float)in0;
  } else {
    uint base = a * 5u;
    out0f = as_type<float>(desc_buf[base + 0u]);
    out1f = as_type<float>(desc_buf[base + 1u]);
    out2f = as_type<float>(desc_buf[base + 2u]);
    in0f = as_type<float>(desc_buf[base + 3u]);
    orig_p = desc_buf[base + 4u];
    o0 = get_int_factor<P>(out0f);
    o1 = get_int_factor<P>(out1f);
    o2 = get_int_factor<P>(out2f);
    in0 = get_int_factor<P>(in0f);
  }

  float inv_in0 = (P == partitioning::integer || P == partitioning::pow2) ? kRecipLUT[in0] : (1.0f / in0f);
  out.orig_patch_id = orig_p;
  uint R = in0 >> 1;
  uint p = in0 & 1u;

  if (TopoKind == (uint)ts_topo::point) {
    float3 uvw;
    if (R == 0u) {
      uvw = (local_slot == 0u) ? float3(0.0f, 0.0f, 1.0f)
          : (local_slot == 1u) ? float3(1.0f, 0.0f, 0.0f)
                               : float3(0.0f, 1.0f, 0.0f);
    } else {
      uint ring0 = o0 + o1 + o2;
      uint interior = 3u * (R - 1u) * (R + p);
      if (local_slot < ring0) {
        if (local_slot < o1) {
          uvw = tri_outer_edge_point<P>(0u, local_slot, o1, out1f);
        } else if (local_slot < o1 + o2) {
          uvw = tri_outer_edge_point<P>(1u, local_slot - o1, o2, out2f);
        } else {
          uvw = tri_outer_edge_point<P>(2u, local_slot - o1 - o2, o0, out0f);
        }
      } else if (local_slot < ring0 + interior) {
        uint x = local_slot - ring0;
        uint q = x / 3u;
        uint b_lin = 1u + p;
        uint j = (uint)(0.5f * (sqrt((float)(b_lin * b_lin + 4u * q)) - (float)b_lin));
        if ((j + 1u) * (j + 1u + b_lin) <= q) j++;
        if (j * (j + b_lin) > q) j--;
        uint rem = x - 3u * j * (j + b_lin);
        uint n_ring = 2u * j + 2u + p;
        uint edge = (rem >= n_ring) ? ((rem >= 2u * n_ring) ? 2u : 1u) : 0u;
        uint idx = rem - edge * n_ring;
        uint r = (R - 1u) - j;
        uvw = tri_interior_point<P>(edge, r, idx, n_ring, in0, inv_in0);
      } else {
        uint c_idx = local_slot - ring0 - interior;
        if (p != 0u) {
          float s_inset = (2.0f / 3.0f) * place_half_1d_inv<P>(R, in0, inv_in0);
          float hi = fma(-2.0f, s_inset, 1.0f);
          uvw = (c_idx == 0u) ? float3(s_inset, s_inset, hi)
              : (c_idx == 1u) ? float3(hi, s_inset, s_inset)
                              : float3(s_inset, hi, s_inset);
        } else {
          uvw = float3(1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 3.0f);
        }
      }
    }
    out.u = uvw.x;
    out.v = uvw.y;
    out.w = uvw.z;
    out.flags = 1u | 2u;
    return out;
  }

  constexpr bool is_ccw = (TopoKind == (uint)ts_topo::triangle_ccw);
  float3 uvw;
  bool starts_tri = false;
  bool flip = false;

  if (R == 0u) {
    uvw = (local_slot == 0u) ? float3(0.0f, 0.0f, 1.0f)
        : (local_slot == 1u) ? float3(1.0f, 0.0f, 0.0f)
                             : float3(0.0f, 1.0f, 0.0f);
    starts_tri = (local_slot == 0u);
    flip = is_ccw;
  } else {
    uint in_r0 = in0 - 2u;
    bool uniform_r0 = (o0 == in0 && o1 == in0 && o2 == in0);
    uint s0 = uniform_r0 ? (2u * in0) : trapezoid_slots(o1, in_r0);
    uint s1 = uniform_r0 ? (2u * in0) : trapezoid_slots(o2, in_r0);
    uint s2 = uniform_r0 ? (2u * in0) : trapezoid_slots(o0, in_r0);
    uint ring0 = s0 + s1 + s2;
    uint interior = 6u * (R - 1u) * (R + p);

    if (local_slot < ring0) {
      uint edge, n_out, local_k;
      float f_out;
      if (local_slot < s0) {
        edge = 0u; n_out = o1; f_out = out1f; local_k = local_slot;
      } else if (local_slot < s0 + s1) {
        edge = 1u; n_out = o2; f_out = out2f; local_k = local_slot - s0;
      } else {
        edge = 2u; n_out = o0; f_out = out0f; local_k = local_slot - s0 - s1;
      }
      TrapElem te = uniform_r0 ? decode_case2(in_r0, local_k, 0u, false)
                               : decode_trapezoid(n_out, in_r0, local_k);
      if (te.is_inner) {
        uvw = tri_interior_point<P>(edge, 1u, te.idx, in_r0, in0, inv_in0);
      } else {
        uvw = tri_outer_edge_point<P>(edge, te.idx, n_out, f_out);
      }
      starts_tri = te.starts_tri;
      flip = (te.flip != is_ccw);
    } else if (local_slot < ring0 + interior) {
      uint x = local_slot - ring0;
      uint q = (x * 43691u) >> 18;
      uint b_lin = 1u + p;
      uint j = (uint)(0.5f * (sqrt((float)(b_lin * b_lin + 4u * q)) - (float)b_lin));
      if ((j + 1u) * (j + 1u + b_lin) <= q) j++;
      if (j * (j + b_lin) > q) j--;
      uint rem = x - 6u * j * (j + b_lin);
      uint n_in = 2u * j + p;
      uint n_out = n_in + 2u;
      uint edge_slots = 2u * n_out;
      uint edge = (rem >= edge_slots) ? ((rem >= 2u * edge_slots) ? 2u : 1u) : 0u;
      uint local_k = rem - edge * edge_slots;
      uint r = (R - 1u) - j;

      TrapElem te = decode_case2(n_in, local_k, 0u, false);
      uint ring_v = te.is_inner ? (r + 1u) : r;
      uint n_seg = te.is_inner ? n_in : n_out;
      uvw = tri_interior_point<P>(edge, ring_v, te.idx, n_seg, in0, inv_in0);
      starts_tri = te.starts_tri;
      flip = (te.flip != is_ccw);
    } else {
      uint c_idx = local_slot - ring0 - interior;
      float s_inset = (2.0f / 3.0f) * place_half_1d_inv<P>(R, in0, inv_in0);
      float hi = fma(-2.0f, s_inset, 1.0f);
      uvw = (c_idx == 0u) ? float3(s_inset, s_inset, hi)
          : (c_idx == 1u) ? float3(hi, s_inset, s_inset)
                          : float3(s_inset, hi, s_inset);
      starts_tri = (c_idx == 0u);
      flip = is_ccw;
    }
  }

  out.u = uvw.x;
  out.v = uvw.y;
  out.w = uvw.z;
  bool emit = starts_tri && (tid < mesh_stride);
  out.flags = 1u | (emit ? 2u : 0u) | (flip ? 4u : 0u);
  return out;
}

template <partitioning P>
static inline float2 quad_outer_edge_point(uint edge, uint idx, uint n_seg, float f_edge) {
  if (edge == 0u) return float2(0.0f, place_sym_1d<P>(n_seg - idx, n_seg, f_edge));
  if (edge == 1u) return float2(place_sym_1d<P>(idx, n_seg, f_edge), 0.0f);
  if (edge == 2u) return float2(1.0f, place_sym_1d<P>(idx, n_seg, f_edge));
  return float2(place_sym_1d<P>(n_seg - idx, n_seg, f_edge), 1.0f);
}

template <partitioning P>
static inline float2 quad_interior_point(
    uint edge, uint ring_v, uint idx, uint n_seg, uint in0i, uint in1i, float inv_in0, float inv_in1
) {
  if (edge == 0u) {
    float x = place_half_1d_inv<P>(ring_v, in0i, inv_in0);
    float v = place_sym_1d_inv<P>(ring_v + (n_seg - idx), in1i, inv_in1);
    return float2(x, v);
  }
  if (edge == 1u) {
    float y = place_half_1d_inv<P>(ring_v, in1i, inv_in1);
    float u = place_sym_1d_inv<P>(ring_v + idx, in0i, inv_in0);
    return float2(u, y);
  }
  if (edge == 2u) {
    float x = place_half_1d_inv<P>(ring_v, in0i, inv_in0);
    float v = place_sym_1d_inv<P>(ring_v + idx, in1i, inv_in1);
    return float2(1.0f - x, v);
  }
  float y = place_half_1d_inv<P>(ring_v, in1i, inv_in1);
  float u = place_sym_1d_inv<P>(ring_v + (n_seg - idx), in0i, inv_in0);
  return float2(u, 1.0f - y);
}

template <partitioning P, uint TopoKind>
static inline ts_decode_result decode_quad_impl(
    uint global_slot, uint tid, uint mesh_stride, object_data const uint *hdr,
    object_data const uint *prefix, object_data const uint *desc_buf
) {
  ts_decode_result out = {0.0f, 0.0f, 0.0f, 0u, 0u};
  uint total_slots = hdr[2];
  if (global_slot >= total_slots)
    return out;

  uint active_count = hdr[1];
  uint a;
  if (active_count <= 1u) {
    a = 0u;
  } else {
    uint tg_base = global_slot - tid;
    uint a0 = binary_search_prefix(tg_base, active_count, prefix);
    uint tg_end = tg_base + mesh_stride + ((TopoKind == (uint)ts_topo::point) ? 0u : 1u);
    a = (tg_end < prefix[a0]) ? a0 : binary_search_prefix(global_slot, active_count, prefix);
  }
  uint prev = (a > 0u) ? prefix[a - 1u] : 0u;
  uint local_slot = global_slot - prev;

  uint o0, o1, o2, o3, in0i, in1i, orig_p;
  float out0f, out1f, out2f, out3f, in0f, in1f;
  if (P == partitioning::integer || P == partitioning::pow2) {
    uint w0 = desc_buf[a * 2u + 0u];
    uint w1 = desc_buf[a * 2u + 1u];
    o0 = w0 & 0xFFu;
    o1 = (w0 >> 8) & 0xFFu;
    o2 = (w0 >> 16) & 0xFFu;
    o3 = (w0 >> 24) & 0xFFu;
    in0i = w1 & 0xFFu;
    in1i = (w1 >> 8) & 0xFFu;
    orig_p = w1 >> 16;
    out0f = (float)o0;
    out1f = (float)o1;
    out2f = (float)o2;
    out3f = (float)o3;
    in0f = (float)in0i;
    in1f = (float)in1i;
  } else {
    uint base = a * 7u;
    out0f = as_type<float>(desc_buf[base + 0u]);
    out1f = as_type<float>(desc_buf[base + 1u]);
    out2f = as_type<float>(desc_buf[base + 2u]);
    out3f = as_type<float>(desc_buf[base + 3u]);
    in0f = as_type<float>(desc_buf[base + 4u]);
    in1f = as_type<float>(desc_buf[base + 5u]);
    orig_p = desc_buf[base + 6u];
    o0 = get_int_factor<P>(out0f);
    o1 = get_int_factor<P>(out1f);
    o2 = get_int_factor<P>(out2f);
    o3 = get_int_factor<P>(out3f);
    in0i = get_int_factor<P>(in0f);
    in1i = get_int_factor<P>(in1f);
  }

  float inv_in0 = (P == partitioning::integer || P == partitioning::pow2) ? kRecipLUT[in0i] : (1.0f / in0f);
  float inv_in1 = (P == partitioning::integer || P == partitioning::pow2) ? kRecipLUT[in1i] : (1.0f / in1f);
  out.orig_patch_id = orig_p;
  uint min_in = min(in0i, in1i);
  uint R = min_in >> 1;

  if (TopoKind == (uint)ts_topo::point) {
    float2 uv;
    if (R == 0u) {
      uv = (local_slot == 0u) ? float2(0.0f, 0.0f)
         : (local_slot == 1u) ? float2(1.0f, 0.0f)
         : (local_slot == 2u) ? float2(1.0f, 1.0f)
                              : float2(0.0f, 1.0f);
    } else {
      uint outer = o0 + o1 + o2 + o3;
      if (local_slot < outer) {
        if (local_slot < o0) {
          uv = quad_outer_edge_point<P>(0u, local_slot, o0, out0f);
        } else if (local_slot < o0 + o1) {
          uv = quad_outer_edge_point<P>(1u, local_slot - o0, o1, out1f);
        } else if (local_slot < o0 + o1 + o2) {
          uv = quad_outer_edge_point<P>(2u, local_slot - o0 - o1, o2, out2f);
        } else {
          uv = quad_outer_edge_point<P>(3u, local_slot - o0 - o1 - o2, o3, out3f);
        }
      } else {
        uint idx = local_slot - outer;
        uint cols = in0i - 1u;
        uint ix = 1u + (idx % cols);
        uint iy = 1u + (idx / cols);
        uv = float2(place_sym_1d_inv<P>(ix, in0i, inv_in0), place_sym_1d_inv<P>(iy, in1i, inv_in1));
      }
    }
    out.u = uv.x;
    out.v = uv.y;
    out.w = 0.0f;
    out.flags = 1u | 2u;
    return out;
  }

  constexpr bool is_ccw = (TopoKind == (uint)ts_topo::triangle_ccw);
  float2 uv;
  bool starts_tri = false;
  bool flip = false;

  if (R == 0u) {
    uint center_segs = max(in0i, in1i);
    TrapElem te = decode_trapezoid(center_segs, center_segs, local_slot);
    if (in0i >= in1i) {
      float u = place_sym_1d_inv<P>(te.idx, center_segs, inv_in0);
      uv = float2(u, te.is_inner ? 1.0f : 0.0f);
    } else {
      float v = place_sym_1d_inv<P>(center_segs - te.idx, center_segs, inv_in1);
      uv = float2(te.is_inner ? 1.0f : 0.0f, v);
    }
    starts_tri = te.starts_tri;
    flip = (te.flip != is_ccw);
  } else {
    bool uniform_r0 = (o0 == in1i && o1 == in0i && o2 == in1i && o3 == in0i);
    uint s0 = uniform_r0 ? (2u * in1i) : trapezoid_slots(o0, in1i - 2u);
    uint s1 = uniform_r0 ? (2u * in0i) : trapezoid_slots(o1, in0i - 2u);
    uint s2 = uniform_r0 ? (2u * in1i) : trapezoid_slots(o2, in1i - 2u);
    uint s3 = uniform_r0 ? (2u * in0i) : trapezoid_slots(o3, in0i - 2u);
    uint ring0 = s0 + s1 + s2 + s3;
    uint m = R - 1u;
    uint u_base = in0i - 2u * m;
    uint v_base = in1i - 2u * m;
    uint b_lin = u_base + v_base - 2u;
    uint interior = 4u * m * (2u * m + b_lin);

    if (local_slot < ring0) {
      uint edge, n_out, n_in, local_k;
      float f_out;
      if (local_slot < s0) {
        edge = 0u; n_out = o0; n_in = in1i - 2u; f_out = out0f; local_k = local_slot;
      } else if (local_slot < s0 + s1) {
        edge = 1u; n_out = o1; n_in = in0i - 2u; f_out = out1f; local_k = local_slot - s0;
      } else if (local_slot < s0 + s1 + s2) {
        edge = 2u; n_out = o2; n_in = in1i - 2u; f_out = out2f; local_k = local_slot - s0 - s1;
      } else {
        edge = 3u; n_out = o3; n_in = in0i - 2u; f_out = out3f; local_k = local_slot - s0 - s1 - s2;
      }
      TrapElem te = uniform_r0 ? decode_case2(n_in, local_k, 0u, false)
                               : decode_trapezoid(n_out, n_in, local_k);
      if (te.is_inner) {
        uv = quad_interior_point<P>(edge, 1u, te.idx, n_in, in0i, in1i, inv_in0, inv_in1);
      } else {
        uv = quad_outer_edge_point<P>(edge, te.idx, n_out, f_out);
      }
      starts_tri = te.starts_tri;
      flip = (te.flip != is_ccw);
    } else if (local_slot < ring0 + interior) {
      uint x = local_slot - ring0;
      uint q = x >> 2;
      uint j = (uint)(0.25f * (sqrt((float)(b_lin * b_lin + 8u * q)) - (float)b_lin));
      if ((j + 1u) * (2u * (j + 1u) + b_lin) <= q) j++;
      if (j * (2u * j + b_lin) > q) j--;
      uint rem = x - 4u * j * (2u * j + b_lin);
      uint u_out = u_base + 2u * j;
      uint v_out = v_base + 2u * j;
      uint eV = 2u * v_out;
      uint eU = 2u * u_out;
      uint edge, n_out, local_k;
      if (rem < eV) {
        edge = 0u; n_out = v_out; local_k = rem;
      } else if (rem < eV + eU) {
        edge = 1u; n_out = u_out; local_k = rem - eV;
      } else if (rem < 2u * eV + eU) {
        edge = 2u; n_out = v_out; local_k = rem - eV - eU;
      } else {
        edge = 3u; n_out = u_out; local_k = rem - 2u * eV - eU;
      }
      uint r = (R - 1u) - j;
      uint n_in = n_out - 2u;
      TrapElem te = decode_case2(n_in, local_k, 0u, false);
      uint ring_v = te.is_inner ? (r + 1u) : r;
      uint n_seg = te.is_inner ? n_in : n_out;
      uv = quad_interior_point<P>(edge, ring_v, te.idx, n_seg, in0i, in1i, inv_in0, inv_in1);
      starts_tri = te.starts_tri;
      flip = (te.flip != is_ccw);
    } else {
      uint c_k = local_slot - ring0 - interior;
      uint center_segs = max(in0i, in1i) - 2u * R;
      TrapElem te = decode_trapezoid(center_segs, center_segs, c_k);
      if (in0i >= in1i) {
        float yR = place_half_1d_inv<P>(R, in1i, inv_in1);
        float u = place_sym_1d_inv<P>(R + te.idx, in0i, inv_in0);
        uv = float2(u, te.is_inner ? (1.0f - yR) : yR);
      } else {
        float xR = place_half_1d_inv<P>(R, in0i, inv_in0);
        float v = place_sym_1d_inv<P>(R + (center_segs - te.idx), in1i, inv_in1);
        uv = float2(te.is_inner ? (1.0f - xR) : xR, v);
      }
      starts_tri = te.starts_tri;
      flip = (te.flip != is_ccw);
    }
  }

  out.u = uv.x;
  out.v = uv.y;
  out.w = 0.0f;
  bool emit = starts_tri && (tid < mesh_stride);
  out.flags = 1u | (emit ? 2u : 0u) | (flip ? 4u : 0u);
  return out;
}

template <partitioning P, uint TopoKind>
static inline ts_decode_result decode_iso_impl(
    uint global_slot, uint tid, uint mesh_stride, object_data const uint *hdr,
    object_data const uint *prefix, object_data const uint *desc_buf
) {
  ts_decode_result out = {0.0f, 0.0f, 0.0f, 0u, 0u};
  uint total_slots = hdr[2];
  if (global_slot >= total_slots)
    return out;

  uint active_count = hdr[1];
  uint a = (active_count <= 1u) ? 0u : binary_search_prefix(global_slot, active_count, prefix);
  uint prev = (a > 0u) ? prefix[a - 1u] : 0u;
  uint local_slot = global_slot - prev;

  uint detail_i, density_i, orig_p;
  float detail_f, density_f;
  if (P == partitioning::integer || P == partitioning::pow2) {
    uint w0 = desc_buf[a * 2u + 0u];
    uint w1 = desc_buf[a * 2u + 1u];
    detail_i = w0 & 0xFFu;
    density_i = (w0 >> 8) & 0xFFu;
    orig_p = w1;
    detail_f = (float)detail_i;
    density_f = (float)density_i;
  } else {
    uint base = a * 3u;
    detail_f = as_type<float>(desc_buf[base + 0u]);
    density_f = as_type<float>(desc_buf[base + 1u]);
    orig_p = desc_buf[base + 2u];
    detail_i = get_int_factor<P>(detail_f);
    density_i = get_int_factor<P>(density_f);
  }

  uint pts_per_line = detail_i + 1u;
  uint line_idx = local_slot / pts_per_line;
  uint seg_idx = local_slot - line_idx * pts_per_line;

  out.u = place_sym_1d<P>(seg_idx, detail_i, detail_f);
  out.v = place_sym_1d<P>(line_idx, density_i, density_f);
  out.w = 0.0f;
  out.orig_patch_id = orig_p;

  bool emit;
  if (TopoKind == (uint)ts_topo::point) {
    emit = true;
  } else {
    emit = (seg_idx < detail_i) && (tid < mesh_stride);
  }
  out.flags = 1u | (emit ? 2u : 0u);
  return out;
}

// ---------------------------------------------------------------------------
// Mesh-Stage Compacted Primitive Index Emitter
// Returns compacted prim_idx (for primitive outputs like RTA/VA index)
// ---------------------------------------------------------------------------

struct dummy_vertex {
  float4 pos [[position]];
};

using MeshOut = metal::mesh<dummy_vertex, void, 256, 254, topology::triangle>;

static inline uint compact_emit_index(
    uint emit, uint tid, uint mesh_tg_size, threadgroup uint *sg_sums, thread uint &total_prims
) {
  uint lane_off = simd_prefix_exclusive_sum(emit);
  uint sg_sum = simd_sum(emit);
  if (mesh_tg_size <= 32u) {
    total_prims = sg_sum;
    return lane_off;
  }
  uint sg_id = tid >> 5;
  uint lane_id = tid & 31u;
  uint num_sgs = mesh_tg_size >> 5;
  if (lane_id == 0u) {
    sg_sums[sg_id] = sg_sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint base = 0u;
  uint tot = 0u;
  for (uint i = 0u; i < num_sgs; i++) {
    uint v = sg_sums[i];
    if (i < sg_id)
      base += v;
    tot += v;
  }
  total_prims = tot;
  return base + lane_off;
}

__attribute__((always_inline)) uint ts_emit_primitives_tri(
    uint flags, uint tid, uint mesh_tg_size, threadgroup uint *sg_sums, MeshOut mesh
) asm("dxmt.ts.emit_prims.tri");

__attribute__((always_inline)) uint ts_emit_primitives_tri(
    uint flags, uint tid, uint mesh_tg_size, threadgroup uint *sg_sums, MeshOut mesh
) {
  uint emit = (flags >> 1) & 1u;
  uint total_prims = 0u;
  uint prim_idx = compact_emit_index(emit, tid, mesh_tg_size, sg_sums, total_prims);
  if (emit != 0u) {
    bool flip = (flags & 4u) != 0u;
    mesh.set_index(prim_idx * 3u + 0u, tid);
    mesh.set_index(prim_idx * 3u + 1u, flip ? (tid + 2u) : (tid + 1u));
    mesh.set_index(prim_idx * 3u + 2u, flip ? (tid + 1u) : (tid + 2u));
  }
  if (tid == 0u) {
    mesh.set_primitive_count(total_prims);
  }
  return prim_idx;
}

__attribute__((always_inline)) uint ts_emit_primitives_line(
    uint flags, uint tid, uint mesh_tg_size, threadgroup uint *sg_sums, MeshOut mesh
) asm("dxmt.ts.emit_prims.line");

__attribute__((always_inline)) uint ts_emit_primitives_line(
    uint flags, uint tid, uint mesh_tg_size, threadgroup uint *sg_sums, MeshOut mesh
) {
  uint emit = (flags >> 1) & 1u;
  uint total_prims = 0u;
  uint prim_idx = compact_emit_index(emit, tid, mesh_tg_size, sg_sums, total_prims);
  if (emit != 0u) {
    mesh.set_index(prim_idx * 2u + 0u, tid);
    mesh.set_index(prim_idx * 2u + 1u, tid + 1u);
  }
  if (tid == 0u) {
    mesh.set_primitive_count(total_prims);
  }
  return prim_idx;
}

__attribute__((always_inline)) uint ts_emit_primitives_point(
    uint flags, uint tid, uint mesh_tg_size, uint tg_x, object_data const uint *hdr, MeshOut mesh
) asm("dxmt.ts.emit_prims.point");

__attribute__((always_inline)) uint ts_emit_primitives_point(
    uint flags, uint tid, uint mesh_tg_size, uint tg_x, object_data const uint *hdr, MeshOut mesh
) {
  uint total_slots = hdr[2];
  uint base = tg_x * mesh_tg_size;
  uint count = (base < total_slots) ? min(mesh_tg_size, total_slots - base) : 0u;
  if (tid < count) {
    mesh.set_index(tid, tid);
  }
  if (tid == 0u) {
    mesh.set_primitive_count(count);
  }
  return tid;
}

// ---------------------------------------------------------------------------
// Exported Always-Inline Entry Points (Linked via LinkOnlyNeeded)
// ---------------------------------------------------------------------------

#define DEFINE_EVAL_TRI(SYM, FN, PART, IS_PT)                                                               \
  __attribute__((always_inline)) uint eval_tri_##FN(                                                        \
      uint orig_p, float max_f, float in0, float out0, float out1, float out2, threadgroup uint *tg_desc    \
  ) asm("dxmt.ts.eval.tri." SYM);                                                                           \
  __attribute__((always_inline)) uint eval_tri_##FN(                                                        \
      uint orig_p, float max_f, float in0, float out0, float out1, float out2, threadgroup uint *tg_desc    \
  ) {                                                                                                       \
    return eval_tri_impl<PART, IS_PT>(orig_p, max_f, in0, out0, out1, out2, tg_desc);                       \
  }

DEFINE_EVAL_TRI("integer.tri",   int_tri,  partitioning::integer,         false)
DEFINE_EVAL_TRI("pow2.tri",      pow2_tri, partitioning::pow2,            false)
DEFINE_EVAL_TRI("odd.tri",       odd_tri,  partitioning::fractional_odd,  false)
DEFINE_EVAL_TRI("even.tri",      even_tri, partitioning::fractional_even, false)
DEFINE_EVAL_TRI("integer.point", int_pt,   partitioning::integer,         true)
DEFINE_EVAL_TRI("pow2.point",    pow2_pt,  partitioning::pow2,            true)
DEFINE_EVAL_TRI("odd.point",     odd_pt,   partitioning::fractional_odd,  true)
DEFINE_EVAL_TRI("even.point",    even_pt,  partitioning::fractional_even, true)

#define DEFINE_EVAL_QUAD(SYM, FN, PART, IS_PT)                                                              \
  __attribute__((always_inline)) uint eval_quad_##FN(                                                       \
      uint orig_p, float max_f, float in0, float in1, float out0, float out1, float out2, float out3,       \
      threadgroup uint *tg_desc                                                                             \
  ) asm("dxmt.ts.eval.quad." SYM);                                                                          \
  __attribute__((always_inline)) uint eval_quad_##FN(                                                       \
      uint orig_p, float max_f, float in0, float in1, float out0, float out1, float out2, float out3,       \
      threadgroup uint *tg_desc                                                                             \
  ) {                                                                                                       \
    return eval_quad_impl<PART, IS_PT>(orig_p, max_f, in0, in1, out0, out1, out2, out3, tg_desc);           \
  }

DEFINE_EVAL_QUAD("integer.tri",   int_tri,  partitioning::integer,         false)
DEFINE_EVAL_QUAD("pow2.tri",      pow2_tri, partitioning::pow2,            false)
DEFINE_EVAL_QUAD("odd.tri",       odd_tri,  partitioning::fractional_odd,  false)
DEFINE_EVAL_QUAD("even.tri",      even_tri, partitioning::fractional_even, false)
DEFINE_EVAL_QUAD("integer.point", int_pt,   partitioning::integer,         true)
DEFINE_EVAL_QUAD("pow2.point",    pow2_pt,  partitioning::pow2,            true)
DEFINE_EVAL_QUAD("odd.point",     odd_pt,   partitioning::fractional_odd,  true)
DEFINE_EVAL_QUAD("even.point",    even_pt,  partitioning::fractional_even, true)

#define DEFINE_EVAL_ISO(NAME, PART)                                                                         \
  __attribute__((always_inline)) uint eval_iso_##NAME(                                                      \
      uint orig_p, float max_f, float detail, float density, threadgroup uint *tg_desc                      \
  ) asm("dxmt.ts.eval.iso." #NAME);                                                                         \
  __attribute__((always_inline)) uint eval_iso_##NAME(                                                      \
      uint orig_p, float max_f, float detail, float density, threadgroup uint *tg_desc                      \
  ) {                                                                                                       \
    return eval_iso_impl<PART>(orig_p, max_f, detail, density, tg_desc);                                    \
  }

DEFINE_EVAL_ISO(integer, partitioning::integer)
DEFINE_EVAL_ISO(pow2, partitioning::pow2)
DEFINE_EVAL_ISO(odd, partitioning::fractional_odd)
DEFINE_EVAL_ISO(even, partitioning::fractional_even)

#define DEFINE_DECODE_TRI(SYM, FN, PART, TOPO)                                                              \
  __attribute__((always_inline)) ts_decode_result decode_tri_##FN(                                          \
      uint global_slot, uint tid, uint mesh_stride, object_data const uint *hdr,                            \
      object_data const uint *prefix, object_data const uint *desc_buf                                      \
  ) asm("dxmt.ts.decode.tri." SYM);                                                                         \
  __attribute__((always_inline)) ts_decode_result decode_tri_##FN(                                          \
      uint global_slot, uint tid, uint mesh_stride, object_data const uint *hdr,                            \
      object_data const uint *prefix, object_data const uint *desc_buf                                      \
  ) {                                                                                                       \
    return decode_tri_impl<PART, (uint)TOPO>(global_slot, tid, mesh_stride, hdr, prefix, desc_buf);         \
  }

DEFINE_DECODE_TRI("integer.cw",    int_cw,    partitioning::integer,         ts_topo::triangle_cw)
DEFINE_DECODE_TRI("integer.ccw",   int_ccw,   partitioning::integer,         ts_topo::triangle_ccw)
DEFINE_DECODE_TRI("integer.point", int_pt,    partitioning::integer,         ts_topo::point)
DEFINE_DECODE_TRI("pow2.cw",       pow2_cw,   partitioning::pow2,            ts_topo::triangle_cw)
DEFINE_DECODE_TRI("pow2.ccw",      pow2_ccw,  partitioning::pow2,            ts_topo::triangle_ccw)
DEFINE_DECODE_TRI("pow2.point",    pow2_pt,   partitioning::pow2,            ts_topo::point)
DEFINE_DECODE_TRI("odd.cw",        odd_cw,    partitioning::fractional_odd,  ts_topo::triangle_cw)
DEFINE_DECODE_TRI("odd.ccw",       odd_ccw,   partitioning::fractional_odd,  ts_topo::triangle_ccw)
DEFINE_DECODE_TRI("odd.point",     odd_pt,    partitioning::fractional_odd,  ts_topo::point)
DEFINE_DECODE_TRI("even.cw",       even_cw,   partitioning::fractional_even, ts_topo::triangle_cw)
DEFINE_DECODE_TRI("even.ccw",      even_ccw,  partitioning::fractional_even, ts_topo::triangle_ccw)
DEFINE_DECODE_TRI("even.point",    even_pt,   partitioning::fractional_even, ts_topo::point)

#define DEFINE_DECODE_QUAD(SYM, FN, PART, TOPO)                                                             \
  __attribute__((always_inline)) ts_decode_result decode_quad_##FN(                                         \
      uint global_slot, uint tid, uint mesh_stride, object_data const uint *hdr,                            \
      object_data const uint *prefix, object_data const uint *desc_buf                                      \
  ) asm("dxmt.ts.decode.quad." SYM);                                                                        \
  __attribute__((always_inline)) ts_decode_result decode_quad_##FN(                                         \
      uint global_slot, uint tid, uint mesh_stride, object_data const uint *hdr,                            \
      object_data const uint *prefix, object_data const uint *desc_buf                                      \
  ) {                                                                                                       \
    return decode_quad_impl<PART, (uint)TOPO>(global_slot, tid, mesh_stride, hdr, prefix, desc_buf);        \
  }

DEFINE_DECODE_QUAD("integer.cw",    int_cw,    partitioning::integer,         ts_topo::triangle_cw)
DEFINE_DECODE_QUAD("integer.ccw",   int_ccw,   partitioning::integer,         ts_topo::triangle_ccw)
DEFINE_DECODE_QUAD("integer.point", int_pt,    partitioning::integer,         ts_topo::point)
DEFINE_DECODE_QUAD("pow2.cw",       pow2_cw,   partitioning::pow2,            ts_topo::triangle_cw)
DEFINE_DECODE_QUAD("pow2.ccw",      pow2_ccw,  partitioning::pow2,            ts_topo::triangle_ccw)
DEFINE_DECODE_QUAD("pow2.point",    pow2_pt,   partitioning::pow2,            ts_topo::point)
DEFINE_DECODE_QUAD("odd.cw",        odd_cw,    partitioning::fractional_odd,  ts_topo::triangle_cw)
DEFINE_DECODE_QUAD("odd.ccw",       odd_ccw,   partitioning::fractional_odd,  ts_topo::triangle_ccw)
DEFINE_DECODE_QUAD("odd.point",     odd_pt,    partitioning::fractional_odd,  ts_topo::point)
DEFINE_DECODE_QUAD("even.cw",       even_cw,   partitioning::fractional_even, ts_topo::triangle_cw)
DEFINE_DECODE_QUAD("even.ccw",      even_ccw,  partitioning::fractional_even, ts_topo::triangle_ccw)
DEFINE_DECODE_QUAD("even.point",    even_pt,   partitioning::fractional_even, ts_topo::point)

#define DEFINE_DECODE_ISO(SYM, FN, PART, TOPO)                                                              \
  __attribute__((always_inline)) ts_decode_result decode_iso_##FN(                                          \
      uint global_slot, uint tid, uint mesh_stride, object_data const uint *hdr,                            \
      object_data const uint *prefix, object_data const uint *desc_buf                                      \
  ) asm("dxmt.ts.decode.iso." SYM);                                                                         \
  __attribute__((always_inline)) ts_decode_result decode_iso_##FN(                                          \
      uint global_slot, uint tid, uint mesh_stride, object_data const uint *hdr,                            \
      object_data const uint *prefix, object_data const uint *desc_buf                                      \
  ) {                                                                                                       \
    return decode_iso_impl<PART, (uint)TOPO>(global_slot, tid, mesh_stride, hdr, prefix, desc_buf);         \
  }

DEFINE_DECODE_ISO("integer.line",  int_line,  partitioning::integer,         ts_topo::line)
DEFINE_DECODE_ISO("integer.point", int_pt,    partitioning::integer,         ts_topo::point)
DEFINE_DECODE_ISO("pow2.line",     pow2_line, partitioning::pow2,            ts_topo::line)
DEFINE_DECODE_ISO("pow2.point",    pow2_pt,   partitioning::pow2,            ts_topo::point)
DEFINE_DECODE_ISO("odd.line",      odd_line,  partitioning::fractional_odd,  ts_topo::line)
DEFINE_DECODE_ISO("odd.point",     odd_pt,    partitioning::fractional_odd,  ts_topo::point)
DEFINE_DECODE_ISO("even.line",     even_line, partitioning::fractional_even, ts_topo::line)
DEFINE_DECODE_ISO("even.point",    even_pt,   partitioning::fractional_even, ts_topo::point)
