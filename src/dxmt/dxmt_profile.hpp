/*
 * Copyright 2026 Feifan He for CodeWeavers
 * Copyright 2026 Virtual Aero Glass Contributors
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

#pragma once

#include "util_likely.hpp"
#include <atomic>
#include <cstdint>
#include <time.h>

namespace dxmt {

struct DxmtProfileState {
  std::atomic<uint64_t> submits{0};
  std::atomic<uint64_t> encode_ns{0};
  std::atomic<uint64_t> encode_prepare_ns{0};
  std::atomic<uint64_t> encode_flush_ns{0};
  std::atomic<uint64_t> encode_max_ns{0};
  std::atomic<uint64_t> render_passes{0};
  std::atomic<uint64_t> compute_passes{0};
  std::atomic<uint64_t> blit_passes{0};
  std::atomic<uint64_t> present_passes{0};

  std::atomic<uint64_t> sync_waits{0};
  std::atomic<uint64_t> sync_wait_ns{0};
  std::atomic<uint64_t> sync_wait_max_ns{0};
  std::atomic<uint64_t> commit_wait_ns{0};
  std::atomic<uint64_t> gpu_finish_ns{0};

  std::atomic<uint64_t> shader_hits{0};
  std::atomic<uint64_t> shader_misses{0};
  std::atomic<uint64_t> shader_disk_hits{0};
  std::atomic<uint64_t> shader_compiles{0};
  std::atomic<uint64_t> shader_compile_ns{0};
  std::atomic<uint64_t> shader_compile_max_ns{0};

  std::atomic<uint64_t> pso_hits{0};
  std::atomic<uint64_t> pso_misses{0};
  std::atomic<uint64_t> pso_compiles{0};
  std::atomic<uint64_t> pso_compile_ns{0};
  std::atomic<uint64_t> pso_compile_max_ns{0};
  std::atomic<uint64_t> pso_waits{0};
  std::atomic<uint64_t> pso_wait_ns{0};
  std::atomic<uint64_t> pso_wait_max_ns{0};

  std::atomic<uint64_t> lock_epochs{0};
  std::atomic<uint64_t> lock_wait_ns{0};
  std::atomic<uint64_t> lock_hold_ns{0};
  std::atomic<uint64_t> lock_max_wait_ns{0};

  uint64_t init_ns{0};
  uint64_t period_ns{1000000000ull};
  std::atomic<uint64_t> last_dump_ns{0};
};

extern bool g_dxmt_profile_enabled;
extern DxmtProfileState g_dxmt_profile;

inline bool
profileEnabled() noexcept {
  return unlikely(g_dxmt_profile_enabled);
}

inline uint64_t
profileNowNs() noexcept {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<uint64_t>(ts.tv_sec) * 1000000000ull +
         static_cast<uint64_t>(ts.tv_nsec);
}

inline void
profileUpdateMax(std::atomic<uint64_t> &slot, uint64_t val) noexcept {
  uint64_t cur = slot.load(std::memory_order_relaxed);
  while (val > cur &&
         !slot.compare_exchange_weak(
             cur, val, std::memory_order_relaxed, std::memory_order_relaxed
         )) {
  }
}

void profileDump(const char *reason) noexcept;
void profileMaybeDump() noexcept;

inline void
profileRecordLockWait(uint64_t wait_ns) noexcept {
  g_dxmt_profile.lock_epochs.fetch_add(1, std::memory_order_relaxed);
  g_dxmt_profile.lock_wait_ns.fetch_add(wait_ns, std::memory_order_relaxed);
  profileUpdateMax(g_dxmt_profile.lock_max_wait_ns, wait_ns);
}

inline void
profileRecordLockHold(uint64_t hold_ns) noexcept {
  g_dxmt_profile.lock_hold_ns.fetch_add(hold_ns, std::memory_order_relaxed);
}

inline void
profileRecordSyncWait(uint64_t wait_ns) noexcept {
  g_dxmt_profile.sync_waits.fetch_add(1, std::memory_order_relaxed);
  g_dxmt_profile.sync_wait_ns.fetch_add(wait_ns, std::memory_order_relaxed);
  profileUpdateMax(g_dxmt_profile.sync_wait_max_ns, wait_ns);
}

inline void
profileRecordShaderCompile(uint64_t compile_ns, bool from_disk_cache) noexcept {
  if (from_disk_cache) {
    g_dxmt_profile.shader_disk_hits.fetch_add(1, std::memory_order_relaxed);
  } else {
    g_dxmt_profile.shader_compiles.fetch_add(1, std::memory_order_relaxed);
  }
  g_dxmt_profile.shader_compile_ns.fetch_add(compile_ns, std::memory_order_relaxed);
  profileUpdateMax(g_dxmt_profile.shader_compile_max_ns, compile_ns);
}

inline void
profileRecordPsoCompile(uint64_t compile_ns) noexcept {
  g_dxmt_profile.pso_compiles.fetch_add(1, std::memory_order_relaxed);
  g_dxmt_profile.pso_compile_ns.fetch_add(compile_ns, std::memory_order_relaxed);
  profileUpdateMax(g_dxmt_profile.pso_compile_max_ns, compile_ns);
}

inline void
profileRecordPsoWait(uint64_t wait_ns) noexcept {
  g_dxmt_profile.pso_waits.fetch_add(1, std::memory_order_relaxed);
  g_dxmt_profile.pso_wait_ns.fetch_add(wait_ns, std::memory_order_relaxed);
  profileUpdateMax(g_dxmt_profile.pso_wait_max_ns, wait_ns);
}

template <typename Mutex> class ProfileLockGuard {
public:
  explicit ProfileLockGuard(Mutex &m) : mtx_(m), hold_t0_(0), active_(false) {
    if (profileEnabled()) {
      const uint64_t t0 = profileNowNs();
      mtx_.lock();
      const uint64_t t1 = profileNowNs();
      profileRecordLockWait(t1 >= t0 ? t1 - t0 : 0);
      hold_t0_ = t1;
      active_ = true;
    } else {
      mtx_.lock();
    }
  }

  ~ProfileLockGuard() {
    if (unlikely(active_)) {
      const uint64_t t2 = profileNowNs();
      mtx_.unlock();
      profileRecordLockHold(t2 >= hold_t0_ ? t2 - hold_t0_ : 0);
    } else {
      mtx_.unlock();
    }
  }

  ProfileLockGuard(const ProfileLockGuard &) = delete;
  ProfileLockGuard &operator=(const ProfileLockGuard &) = delete;

private:
  Mutex &mtx_;
  uint64_t hold_t0_;
  bool active_;
};

template <typename SharedMutex> class ProfileSharedLockGuard {
public:
  explicit ProfileSharedLockGuard(SharedMutex &m)
      : mtx_(m), hold_t0_(0), active_(false) {
    if (profileEnabled()) {
      const uint64_t t0 = profileNowNs();
      mtx_.lock_shared();
      const uint64_t t1 = profileNowNs();
      profileRecordLockWait(t1 >= t0 ? t1 - t0 : 0);
      hold_t0_ = t1;
      active_ = true;
    } else {
      mtx_.lock_shared();
    }
  }

  ~ProfileSharedLockGuard() {
    if (unlikely(active_)) {
      const uint64_t t2 = profileNowNs();
      mtx_.unlock_shared();
      profileRecordLockHold(t2 >= hold_t0_ ? t2 - hold_t0_ : 0);
    } else {
      mtx_.unlock_shared();
    }
  }

  ProfileSharedLockGuard(const ProfileSharedLockGuard &) = delete;
  ProfileSharedLockGuard &operator=(const ProfileSharedLockGuard &) = delete;

private:
  SharedMutex &mtx_;
  uint64_t hold_t0_;
  bool active_;
};

} // namespace dxmt
