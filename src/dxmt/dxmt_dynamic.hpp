#pragma once
#include "dxmt_buffer.hpp"
#include "dxmt_texture.hpp"
#include <queue>

namespace dxmt {

class DynamicBuffer {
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

  Rc<BufferAllocation> allocate(uint64_t coherent_seq_id);
  /* Queue an external allocation for allocate() to hand out before it
   * would create a new internal one.  From then on, internal allocations
   * that come back free are dropped instead of reused, so renames keep
   * landing on external ones. */
  void addExternal(Rc<BufferAllocation> &&allocation);
  Flags<BufferAllocationFlag>
  allocationFlags() const {
    return flags_;
  }
  void updateImmediateName(uint64_t current_seq_id, Rc<BufferAllocation> &&allocation, uint32_t suballocation, bool owned_by_command_list);
  void recycle(uint64_t current_seq_id, Rc<BufferAllocation> &&allocation);
  uint32_t
  nextSuballocation() noexcept {
    if (name_->hasSuballocatoin(name_suballocation_ + 1)) {
      return ++name_suballocation_;
    }
    return 0;
  }

  Rc<BufferAllocation>
  immediateName() {
    return name_;
  }

  BufferAllocation *
  immediateNamePtr() const noexcept {
    return name_.ptr();
  }

  uint64_t
  lastRetainedSeqId() const noexcept {
    return last_retained_seq_id_;
  }

  void
  setLastRetainedSeqId(uint64_t seq_id) noexcept {
    last_retained_seq_id_ = seq_id;
  }

  uint32_t
  immediateSuballocation() {
    return name_suballocation_;
  }

  void *
  immediateMappedMemory() {
    return name_->mappedMemory(name_suballocation_);
  }

  DynamicBuffer(Buffer *buffer, Flags<BufferAllocationFlag> flags);

  struct QueueEntry {
    Rc<BufferAllocation> allocation;
    uint64_t will_free_at;
  };

  /**
   * readonly
   */
  Buffer *buffer;

private:
  void destroySlow();
  Flags<BufferAllocationFlag> flags_;
  std::atomic<uint32_t> refcount_ = {0u};
  std::queue<QueueEntry> fifo;
  std::queue<Rc<BufferAllocation>> fresh_external_;
  bool external_mode_ = false;
  dxmt::mutex mutex_;
  Rc<BufferAllocation> name_;
  uint32_t name_suballocation_ = 0;
  bool owned_by_command_list_ = false;
  uint64_t last_retained_seq_id_ = 0;
};

class DynamicLinearTexture {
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

  Rc<TextureAllocation> allocate(uint64_t coherent_seq_id);
  void updateImmediateName(uint64_t current_seq_id, Rc<TextureAllocation> &&allocation, bool owned_by_command_list);
  void recycle(uint64_t current_seq_id, Rc<TextureAllocation> &&allocation);

  Rc<TextureAllocation>
  immediateName() {
    return name_;
  };

  void *
  mappedMemory() {
    return name_->mappedMemory;
  }

  DynamicLinearTexture(Texture *buffer, Flags<TextureAllocationFlag> flags);

  struct QueueEntry {
    Rc<TextureAllocation> allocation;
    uint64_t will_free_at;
  };
  /**
   * readonly
   */
  Texture *texture;

private:
  void destroySlow();
  Flags<TextureAllocationFlag> flags_;
  std::atomic<uint32_t> refcount_ = {0u};
  std::queue<QueueEntry> fifo;
  dxmt::mutex mutex_;
  Rc<TextureAllocation> name_;
  bool owned_by_command_list_ = false;
};

} // namespace dxmt
