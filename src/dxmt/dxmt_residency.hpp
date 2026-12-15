#pragma once
#include "Metal.hpp"
#include "winemetal.h"
#include "log/log.hpp"
#include "thread.hpp"
#include "util_env.hpp"
#include "util_likely.hpp"
#include <atomic>
#include <cstdint>
#include <mutex>
#include <vector>
#include "ftl.hpp"

namespace dxmt {

enum DXMT_RESOURCE_RESIDENCY : uint32_t {
  DXMT_RESOURCE_RESIDENCY_NULL = 0,
  DXMT_RESOURCE_RESIDENCY_VERTEX_READ = 1 << 0,
  DXMT_RESOURCE_RESIDENCY_VERTEX_WRITE = 1 << 1,
  DXMT_RESOURCE_RESIDENCY_FRAGMENT_READ = 1 << 2,
  DXMT_RESOURCE_RESIDENCY_FRAGMENT_WRITE = 1 << 3,
  DXMT_RESOURCE_RESIDENCY_OBJECT_READ = 1 << 4,
  DXMT_RESOURCE_RESIDENCY_OBJECT_WRITE = 1 << 5,
  DXMT_RESOURCE_RESIDENCY_MESH_READ = 1 << 6,
  DXMT_RESOURCE_RESIDENCY_MESH_WRITE = 1 << 7,
  DXMT_RESOURCE_RESIDENCY_MESH_GS_READ = 1 << 8,
  DXMT_RESOURCE_RESIDENCY_MESH_GS_WRITE = 1 << 9,
  DXMT_RESOURCE_RESIDENCY_OBJECT_GS_READ = 1 << 10,
  DXMT_RESOURCE_RESIDENCY_OBJECT_GS_WRITE = 1 << 11,
  DXMT_RESOURCE_RESIDENCY_READ = DXMT_RESOURCE_RESIDENCY_VERTEX_READ | DXMT_RESOURCE_RESIDENCY_FRAGMENT_READ |
                                 DXMT_RESOURCE_RESIDENCY_OBJECT_READ | DXMT_RESOURCE_RESIDENCY_MESH_READ |
                                 DXMT_RESOURCE_RESIDENCY_MESH_GS_READ | DXMT_RESOURCE_RESIDENCY_OBJECT_GS_READ,
  DXMT_RESOURCE_RESIDENCY_WRITE = DXMT_RESOURCE_RESIDENCY_VERTEX_WRITE | DXMT_RESOURCE_RESIDENCY_FRAGMENT_WRITE |
                                  DXMT_RESOURCE_RESIDENCY_OBJECT_WRITE | DXMT_RESOURCE_RESIDENCY_MESH_WRITE |
                                  DXMT_RESOURCE_RESIDENCY_MESH_GS_WRITE | DXMT_RESOURCE_RESIDENCY_OBJECT_GS_WRITE,
};

struct DXMT_RESOURCE_RESIDENCY_STATE {
  uint64_t last_encoder_id = 0;
  DXMT_RESOURCE_RESIDENCY last_residency_mask = DXMT_RESOURCE_RESIDENCY_NULL;
};

constexpr bool
CheckResourceResidency(DXMT_RESOURCE_RESIDENCY_STATE &state, uint64_t encoder_id, DXMT_RESOURCE_RESIDENCY &requested) {
  if (encoder_id > state.last_encoder_id) {
    state.last_residency_mask = requested;
    state.last_encoder_id = encoder_id;
    requested = state.last_residency_mask;
    return true;
  }
  if (encoder_id == state.last_encoder_id) {
    if ((state.last_residency_mask & requested) == requested) {
      // it's already resident
      return false;
    }
    state.last_residency_mask = requested | state.last_residency_mask;
    requested = state.last_residency_mask;
    return true;
  }
  // invalid
  return false;
};

constexpr WMTResourceUsage
GetUsageFromResidencyMask(DXMT_RESOURCE_RESIDENCY mask) {
  return ((mask & DXMT_RESOURCE_RESIDENCY_READ) ? WMTResourceUsageRead : WMTResourceUsage(0)) |
         ((mask & DXMT_RESOURCE_RESIDENCY_WRITE) ? WMTResourceUsageWrite : WMTResourceUsage(0));
}

constexpr WMTRenderStages
GetStagesFromResidencyMask(DXMT_RESOURCE_RESIDENCY mask) {
  return ((mask & (DXMT_RESOURCE_RESIDENCY_FRAGMENT_READ | DXMT_RESOURCE_RESIDENCY_FRAGMENT_WRITE))
              ? WMTRenderStageFragment
              : WMTRenderStages(0)) |
         ((mask & (DXMT_RESOURCE_RESIDENCY_VERTEX_READ | DXMT_RESOURCE_RESIDENCY_VERTEX_WRITE))
              ? WMTRenderStageVertex
              : WMTRenderStages(0)) |
         ((mask & (DXMT_RESOURCE_RESIDENCY_OBJECT_READ | DXMT_RESOURCE_RESIDENCY_OBJECT_WRITE |
                   DXMT_RESOURCE_RESIDENCY_OBJECT_GS_READ | DXMT_RESOURCE_RESIDENCY_OBJECT_GS_WRITE))
              ? WMTRenderStageObject
              : WMTRenderStages(0)) |
         ((mask & (DXMT_RESOURCE_RESIDENCY_MESH_READ | DXMT_RESOURCE_RESIDENCY_MESH_WRITE |
                   DXMT_RESOURCE_RESIDENCY_MESH_GS_READ | DXMT_RESOURCE_RESIDENCY_MESH_GS_WRITE))
              ? WMTRenderStageMesh
              : WMTRenderStages(0));
}

class ResidencyRegistry {
public:
  void
  incRef() {
    refcount_.fetch_add(1u, std::memory_order_relaxed);
  }
  void
  decRef() {
    if (refcount_.fetch_sub(1u, std::memory_order_release) == 1u) {
      std::atomic_thread_fence(std::memory_order_acquire);
      delete this;
    }
  }

  ResidencyRegistry(WMT::Device device) {
    if (env::getEnvVar("DXMT_DISABLE_RESIDENCY_SET") == "1") {
      return;
    }
    WMT::Reference<WMT::Error> err;
    residency_set_ = device.newResidencySet(256, err);
    if (!residency_set_) {
      if (err)
        WARN("MTLResidencySet unavailable, falling back to per-encoder useResource: ", err.description().getUTF8String());
    }
  }

  ~ResidencyRegistry() {
    shutdown();
  }

  ResidencyRegistry(const ResidencyRegistry &) = delete;
  ResidencyRegistry &operator=(const ResidencyRegistry &) = delete;

  bool
  active() const noexcept {
    return bool(residency_set_);
  }

  void
  attachToQueue(WMT::CommandQueue queue) {
    if (residency_set_)
      queue.addResidencySet(residency_set_);
  }

  void
  addAllocation(WMT::Allocation alloc) {
    if (!alloc)
      return;
    std::lock_guard<dxmt::mutex> lock(mutex_);
    if (!residency_set_)
      return;
    pending_adds_.emplace_back(alloc);
    dirty_.store(true, std::memory_order_release);
  }

  void
  addAllocationOnEncodeThread(WMT::Allocation alloc) {
    if (!alloc)
      return;
    encode_adds_.push_back(alloc);
  }

  struct DeferredCleanup {
    void *ctx;
    void (*fn)(void *);
  };

  bool
  removeAllocation(WMT::Allocation alloc, void *cleanup_ctx = nullptr, void (*cleanup_fn)(void *) = nullptr) {
    if (!alloc)
      return false;
    std::lock_guard<dxmt::mutex> lock(mutex_);
    if (!residency_set_)
      return false;
    pending_removals_.emplace_back(alloc);
    if (cleanup_fn)
      pending_cleanups_.push_back({cleanup_ctx, cleanup_fn});
    dirty_.store(true, std::memory_order_release);
    return true;
  }

  void
  commit() {
    if (likely(encode_adds_.empty() && !dirty_.load(std::memory_order_acquire)))
      return;
    std::vector<DeferredCleanup> cleanups;
    {
      std::lock_guard<dxmt::mutex> lock(mutex_);
      if (!residency_set_) {
        encode_adds_.clear();
        pending_adds_.clear();
        pending_removals_.clear();
        cleanups.swap(pending_cleanups_);
        dirty_.store(false, std::memory_order_relaxed);
      } else {
        bool changed = false;
        if (!encode_adds_.empty()) {
          residency_set_.addAllocations(encode_adds_.data(), encode_adds_.size());
          encode_adds_.clear();
          changed = true;
        }
        if (!pending_adds_.empty()) {
          scratch_handles_.clear();
          scratch_handles_.reserve(pending_adds_.size());
          for (auto &ref : pending_adds_)
            scratch_handles_.push_back(ref);
          residency_set_.addAllocations(scratch_handles_.data(), scratch_handles_.size());
          changed = true;
        }
        if (!pending_removals_.empty()) {
          scratch_handles_.clear();
          scratch_handles_.reserve(pending_removals_.size());
          for (auto &ref : pending_removals_)
            scratch_handles_.push_back(ref);
          residency_set_.removeAllocations(scratch_handles_.data(), scratch_handles_.size());
          changed = true;
        }
        if (changed) {
          residency_set_.commit();
        }
        pending_adds_.clear();
        pending_removals_.clear();
        cleanups.swap(pending_cleanups_);
        dirty_.store(false, std::memory_order_relaxed);
      }
    }
    for (auto &c : cleanups)
      c.fn(c.ctx);
  }

  void
  shutdown() {
    std::vector<DeferredCleanup> cleanups;
    {
      std::lock_guard<dxmt::mutex> lock(mutex_);
      encode_adds_.clear();
      pending_adds_.clear();
      if (residency_set_) {
        residency_set_.removeAllAllocations();
        residency_set_.commit();
        residency_set_ = nullptr;
      }
      pending_removals_.clear();
      cleanups.swap(pending_cleanups_);
      dirty_.store(false, std::memory_order_relaxed);
    }
    for (auto &c : cleanups)
      c.fn(c.ctx);
  }

private:
  WMT::Reference<WMT::ResidencySet> residency_set_;
  dxmt::mutex mutex_;
  std::atomic<bool> dirty_{false};
  std::vector<WMT::Allocation> encode_adds_;
  std::vector<WMT::Reference<WMT::Allocation>> pending_adds_;
  std::vector<WMT::Reference<WMT::Allocation>> pending_removals_;
  std::vector<DeferredCleanup> pending_cleanups_;
  std::vector<WMT::Allocation> scratch_handles_;
  std::atomic<uint32_t> refcount_{0u};
};

} // namespace dxmt
