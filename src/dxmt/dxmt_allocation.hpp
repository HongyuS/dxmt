/*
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

#pragma once

#include "dxmt_residency.hpp"
#include "rc/util_rc_ptr.hpp"
#include "util_likely.hpp"
#include <atomic>
#include <cstdint>

namespace dxmt {

class Allocation {
public:
  void
  incRef() noexcept {
    refcount_.fetch_add(1u, std::memory_order_relaxed);
  }
  void
  decRef() {
    if (unlikely(refcount_.fetch_sub(1u, std::memory_order_release) == 1u)) {
      std::atomic_thread_fence(std::memory_order_acquire);
      this->free();
    }
  }

  bool
  checkRetained(uint64_t seq_id) {
    // FIXME: is a compare-and-swap necessary?
    if (seq_id == last_retained_seq_id)
      return true;
    last_retained_seq_id = seq_id;
    return false;
  }

  virtual WMT::Allocation
  residencyAllocation() const {
    return {};
  }

  bool
  hasResidency() const noexcept {
    return bool(residency_);
  }

  void
  attachResidency(Rc<ResidencyRegistry> const &residency) {
    residency_ = residency;
  }

protected:
  bool
  detachResidency(void *cleanup_ctx = nullptr, void (*cleanup_fn)(void *) = nullptr) {
    if (residency_) {
      bool deferred = false;
      if (auto alloc = residencyAllocation())
        deferred = residency_->removeAllocation(alloc, cleanup_ctx, cleanup_fn);
      residency_ = nullptr;
      return deferred;
    }
    return false;
  }

private:
  virtual void free() = 0;

  std::atomic<uint32_t> refcount_ = {0u};
  uint64_t last_retained_seq_id = 0;
  Rc<ResidencyRegistry> residency_;
};

class AllocationRefTracking {
public:
  AllocationRefTracking();

  bool track(Allocation *allocation);

  void addStorage(void *ptr, size_t length);

  void clear();

private:
  template <size_t Size = 1> struct RefAddChunk {
    RefAddChunk *next_chunk;
    size_t capacity;
    size_t size;
    Allocation *allocations[Size];
  };
  RefAddChunk<29> chunk_placed;
  RefAddChunk<> *chunk_last = nullptr;
};

} // namespace dxmt
