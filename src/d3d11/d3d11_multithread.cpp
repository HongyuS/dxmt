#include "d3d11_multithread.hpp"
#include "dxmt_profile.hpp"
#include "thread.hpp"
#include "util_bit.hpp"
#include "util_likely.hpp"
#include <atomic>

namespace dxmt {

void d3d11_device_mutex::lock_slow() {
  const bool prof = profileEnabled();
  const uint64_t t0 = unlikely(prof) ? profileNowNs() : 0;
  static thread_local uint32_t tl_tid = 0;
  uint32_t tid = tl_tid;
  if (unlikely(!tid)) {
    tid = dxmt::this_thread::get_id();
    tl_tid = tid;
  }
  uint32_t expected = 0;
  while (!owner_.compare_exchange_weak(expected, tid, std::memory_order_acquire, std::memory_order_relaxed)) {
    if (unlikely(expected == tid))
      break;
    // better to spin here
    while (owner_.load(std::memory_order_relaxed)) {
#if defined(DXMT_ARCH_X86)
      _mm_pause();
#elif defined(DXMT_ARCH_ARM64)
      __asm__ __volatile__("yield");
#else
// do nothing
#endif
    }
    expected = 0;
  }
  if (unlikely(prof) && counter_ == 0) {
    const uint64_t t1 = profileNowNs();
    profileRecordLockWait(t1 >= t0 ? t1 - t0 : 0);
    hold_t0_ = t1;
  }
  counter_++;
}
void d3d11_device_mutex::unlock_slow() noexcept {
  counter_--;
  if (likely(counter_ == 0)) {
    const uint64_t t0 = hold_t0_;
    hold_t0_ = 0;
    owner_.store(0, std::memory_order_release);
    if (unlikely(t0 != 0)) {
      const uint64_t t1 = profileNowNs();
      profileRecordLockHold(t1 >= t0 ? t1 - t0 : 0);
    }
  }
}

bool d3d11_device_mutex::set_protected(bool Protected) {
  bool ret = protected_;
  protected_ = Protected;
  if (ret && !Protected) {
    counter_ = 0;
    owner_.store(0, std::memory_order_release);
  }
  return ret;
}
bool d3d11_device_mutex::get_protected() { return protected_; }

}; // namespace dxmt