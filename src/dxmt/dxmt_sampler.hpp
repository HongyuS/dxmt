#pragma once
#include "Metal.hpp"
#include "rc/util_rc_ptr.hpp"
#include "util_likely.hpp"
#include <atomic>

namespace dxmt {

class Sampler {
public:
  void
  incRef() noexcept {
    refcount_.fetch_add(1u, std::memory_order_relaxed);
  }
  void
  decRef() {
    if (unlikely(refcount_.fetch_sub(1u, std::memory_order_release) == 1u)) {
      std::atomic_thread_fence(std::memory_order_acquire);
      destroySlow();
    }
  }

  /* readonly */
  float lod_bias;
  WMT::Reference<WMT::SamplerState> sampler_state;
  WMT::Reference<WMT::SamplerState> sampler_state_cube;
  uint64_t sampler_state_handle;
  uint64_t sampler_state_cube_handle;

  static Rc<Sampler> createSampler(WMT::Device device, const WMTSamplerInfo &info, float lod_bias);

  uint64_t
  lastRetainedSeqId() const noexcept {
    return last_retained_seq_id_;
  }
  void
  setLastRetainedSeqId(uint64_t seq) noexcept {
    last_retained_seq_id_ = seq;
  }

private:
  void destroySlow();
  WMTSamplerInfo info_;
  std::atomic<uint32_t> refcount_ = {0u};
  uint64_t last_retained_seq_id_ = 0;
};

} // namespace dxmt