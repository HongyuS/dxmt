/*
 * Copyright 2026 Feifan He for CodeWeavers
 * Copyright 2026 Marc-Aurel Zent for CodeWeavers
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

#include "Metal.hpp"
#include "dxmt_allocation.hpp"
#include "dxmt_capture.hpp"
#include "dxmt_command.hpp"
#include "dxmt_command_list.hpp"
#include "dxmt_context.hpp"
#include "dxmt_counter.hpp"
#include "dxmt_occlusion_query.hpp"
#include "dxmt_profile.hpp"
#include "dxmt_resource_initializer.hpp"
#include "dxmt_ring_bump_allocator.hpp"
#include "dxmt_statistics.hpp"
#include "log/log.hpp"
#include "thread.hpp"
#include "util_cpu_fence.hpp"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>

namespace dxmt {

struct uninitialized_list_t {};
inline constexpr uninitialized_list_t uninitialized_list{};

template <typename T> class moveonly_list {
public:
  moveonly_list(T *storage, size_t size) : storage(storage), size_(size) {
    for (unsigned i = 0; i < size_; i++) {
      new (storage + i) T();
    }
  }
  moveonly_list(T *storage, size_t size, uninitialized_list_t) : storage(storage), size_(size) {}

  moveonly_list(const moveonly_list &copy) = delete;
  moveonly_list(moveonly_list &&move) {
    storage = move.storage;
    move.storage = nullptr;
    size_ = move.size_;
    move.size_ = 0;
  };

  ~moveonly_list() requires std::is_trivially_destructible_v<T> = default;
  ~moveonly_list() requires (!std::is_trivially_destructible_v<T>) {
    for (unsigned i = 0; i < size_; i++) {
      storage[i].~T();
    }
  };

  T &
  operator[](int index) {
    return storage[index];
  }

  std::span<T>
  span() const {
    return std::span<T>(storage, size_);
  }

  T *
  data() const {
    return storage;
  }

  size_t
  size() const {
    return size_;
  }

private:
  T *storage;
  size_t size_;
};

constexpr uint32_t kCommandChunkCount = 32;

class CommandQueue;

class CommandChunk {
public:
  CommandChunk(const CommandChunk &) = delete; // delete copy constructor

  inline void *
  allocate_cpu_heap(size_t size, size_t alignment);

  template <CommandWithContext<ArgumentEncodingContext> F>
  void
  emitcc(F &&func) {
    list_enc.emit(std::forward<F>(func), allocate_cpu_heap(list_enc.calculateCommandSize<F>(), 16));
  }

  void
  encode(WMT::CommandBuffer cmdbuf, ArgumentEncodingContext &enc) {
    enc.$$setEncodingContext(
      chunk_id,
      frame_
    );
    auto& statistics = enc.currentFrameStatistics();
    auto t0 = clock::now();
    list_enc.execute(enc);
    attached_cmdbuf = cmdbuf;
    auto t1 = clock::now();
    readback = enc.flushCommands(cmdbuf, chunk_id, chunk_event_id);
    max_encoder_id = enc.currentMaxEncoderId();
    auto t2 = clock::now();
    statistics.encode_prepare_interval += (t1 - t0);
    statistics.encode_flush_interval += (t2 - t1);
    if (profileEnabled()) {
      const uint64_t prep_ns = static_cast<uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
      const uint64_t flush_ns = static_cast<uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t1).count());
      const uint64_t total_ns = prep_ns + flush_ns;
      g_dxmt_profile.encode_prepare_ns.fetch_add(prep_ns, std::memory_order_relaxed);
      g_dxmt_profile.encode_flush_ns.fetch_add(flush_ns, std::memory_order_relaxed);
      g_dxmt_profile.encode_ns.fetch_add(total_ns, std::memory_order_relaxed);
      profileUpdateMax(g_dxmt_profile.encode_max_ns, total_ns);
    }
  };

  uint64_t chunk_id;
  uint64_t chunk_event_id;
  uint64_t frame_;
  uint64_t signal_frame_latency_fence_;
  QueryReadbacks readback;
  uint64_t resource_initializer_event_id;
  uint64_t max_encoder_id = 0;

private:
  CommandQueue *queue;
  WMT::Reference<WMT::CommandBuffer> attached_cmdbuf;
  
  CommandList<ArgumentEncodingContext> list_enc;
  std::vector<Rc<Buffer>> retained_buffers_;
  std::vector<Rc<Texture>> retained_textures_;
  std::vector<Rc<Sampler>> retained_samplers_;
  AllocationRefTracking ref_tracker;

  friend class CommandQueue;

public:
  CommandChunk() {}

  void
  reset() noexcept {
    signal_frame_latency_fence_ = ~0ull;
    max_encoder_id = 0;
    readback = {};
    list_enc.reset();
    retained_buffers_.clear();
    retained_textures_.clear();
    retained_samplers_.clear();
    ref_tracker.clear();
    attached_cmdbuf = nullptr;
  }
};

class CommandQueue {

private:
  void CommitChunkInternal(CommandChunk &chunk, uint64_t seq);

  uint32_t EncodingThread();

  uint32_t WaitForFinishThread();

  alignas(128) std::atomic_uint64_t ready_for_encode = 1; // we start from 1, so 0 is always coherent
  alignas(128) std::atomic_uint64_t ready_for_commit = 1;
  alignas(128) std::atomic_uint64_t chunk_ongoing = 0;
  alignas(128) std::atomic_uint64_t completed_encoder_id = 0;
  alignas(128) CpuFence cpu_coherent;
  alignas(128) CpuFence frame_latency_fence_;
  std::atomic_bool stopped;

  alignas(128) CommandChunk *current_chunk_ = nullptr;
  uint64_t current_chunk_id_ = 1;
  char *cpu_cmd_base_ = nullptr;
  size_t cpu_cmd_offset_ = 0;
  size_t cpu_cmd_limit_ = 0;
  size_t cpu_cmd_chunk_start_offset_ = 0;

  void *AllocateCommandDataSlow(size_t size, size_t alignment);
  void refreshCpuCommandCache();

  std::array<CommandChunk, kCommandChunkCount> chunks;
  uint64_t encoder_seq = 1;
  uint64_t frame_count = 0;
  uint32_t max_latency_ = 3;

  dxmt::thread encodeThread;
  dxmt::thread finishThread;
  WMT::Device device;
  Rc<ResidencyRegistry> residency_;
  WMT::Reference<WMT::CommandQueue> commandQueue;

  obj_handle_t shared_event_listener;
  dxmt::thread event_listener_thread;

  friend class CommandChunk;
  uint64_t
  GetNextEncoderId() {
    return encoder_seq++;
  }

  RingBumpState<StagingBufferBlockAllocator> staging_allocator;
  RingBumpState<GpuPrivateBufferBlockAllocator> copy_temp_allocator;
  RingBumpState<StagingBufferBlockAllocator, kCommandChunkGPUHeapSize> argbuf_allocator;
  RingBumpState<HostBufferBlockAllocator, kCommandChunkCPUHeapSize, dxmt::null_mutex> cpu_command_allocator;
  RingBumpState<HostBufferBlockAllocator, 0x1000 /* 4kB */> reftracker_storage_allocator;
  CaptureState capture_state;

public:
  InternalCommandLibrary cmd_library;
  ArgumentEncodingContext argument_encoding_ctx;
  WMT::Reference<WMT::SharedEvent> event;
  std::uint64_t current_event_seq_id = 0;
  FrameStatisticsContainer statistics;
  ResourceInitializer initializer;
  CounterPool counter_pool;
  VisibilityBufferPool visibility_pool;

  CommandQueue(WMT::Device device);

  ~CommandQueue();

  CommandChunk *
  CurrentChunk() {
    return current_chunk_;
  };

  uint64_t
  CoherentSeqId() {
    return cpu_coherent.signaledValue();
  };

  inline void
  RetainBuffer(Buffer *buf) {
    if (unlikely(buf && buf->lastRetainedSeqId() != current_chunk_id_)) {
      buf->setLastRetainedSeqId(current_chunk_id_);
      current_chunk_->retained_buffers_.emplace_back(buf);
    }
  }

  inline void
  RetainTexture(Texture *tex) {
    if (unlikely(tex && tex->lastRetainedSeqId() != current_chunk_id_)) {
      tex->setLastRetainedSeqId(current_chunk_id_);
      current_chunk_->retained_textures_.emplace_back(tex);
    }
  }

  inline void
  RetainSampler(Sampler *sampler) {
    if (unlikely(sampler && sampler->lastRetainedSeqId() != current_chunk_id_)) {
      sampler->setLastRetainedSeqId(current_chunk_id_);
      current_chunk_->retained_samplers_.emplace_back(sampler);
    }
  }

  uint64_t
  CompletedEncoderId() const {
    return completed_encoder_id.load(std::memory_order_acquire);
  };

  uint64_t
  CurrentSeqId() {
    return current_chunk_id_;
  };

  uint64_t
  GetNextEventSeqId() {
    return ++current_event_seq_id;
  };

  uint64_t
  GetCurrentEventSeqId() {
    return current_event_seq_id;
  };


  uint64_t
  SignaledEventSeqId() {
    return event.signaledValue();
  };

  obj_handle_t GetSharedEventListener() {
    return shared_event_listener;
  }

  /**
  This is not thread-safe!
  CurrentChunk & CommitCurrentChunk should be called on the same thread

  */
  void CommitCurrentChunk();

  uint64_t CurrentFrameSeq() {
    return frame_count + 1;
  }

  FrameStatistics& CurrentFrameStatistics() {
    return statistics.at(frame_count);
  }

  void
  PresentBoundary() {
    statistics.compute(frame_count);
    frame_count++;
    statistics.at(frame_count).reset();
    // After present N-th frame (N starts from 1), wait for (N - max_latency)-th frame to finish rendering 
    if (likely(frame_count > max_latency_)) {
      auto t0 = clock::now();
      frame_latency_fence_.wait(frame_count - max_latency_);
      auto t1 = clock::now();
      statistics.at(frame_count).present_latency_interval += (t1 - t0);
      if (profileEnabled()) {
        const uint64_t wait_ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
        profileRecordSyncWait(wait_ns);
      }
    }
    statistics.at(frame_count).latency = max_latency_;
  }

  uint32_t GetMaxLatency() { return max_latency_; }

  void SetMaxLatency(uint32_t value) { max_latency_ = value; };

  void
  WaitCPUFence(uint64_t seq) {
    if (profileEnabled()) {
      const uint64_t t0 = profileNowNs();
      cpu_coherent.wait(seq);
      const uint64_t t1 = profileNowNs();
      profileRecordSyncWait(t1 >= t0 ? t1 - t0 : 0);
      return;
    }
    cpu_coherent.wait(seq);
  };

  std::tuple<WMT::Buffer, uint64_t, void *>
  AllocateStagingBuffer(size_t size, size_t alignment) {
    auto [block, offset] = staging_allocator.allocate(ready_for_encode, cpu_coherent.signaledValue(), size, alignment);
    return {block.buffer, offset, block.mapped_address ? ptr_add(block.mapped_address, offset) : nullptr};
  }

  std::pair<WMT::Buffer, uint64_t>
  AllocateTempBuffer(uint64_t seq, size_t size, size_t alignment) {
    auto [block, offset] = copy_temp_allocator.allocate(seq, cpu_coherent.signaledValue(), size, alignment);
    return {block.buffer, offset};
  }

  AllocatedTempBufferSlice
  AllocateTempBuffer1(uint64_t seq, size_t size, size_t alignment) {
    auto [block, offset] = copy_temp_allocator.allocate(seq, cpu_coherent.signaledValue(), size, alignment);
    return {block.buffer, offset, block.gpu_address};
  }

  std::tuple<void *, WMT::Buffer, uint64_t>
  AllocateArgumentBuffer(uint64_t seq, size_t size) {
    auto [block, offset] = argbuf_allocator.allocate(seq, cpu_coherent.signaledValue(), size, 64);
    return {ptr_add(block.mapped_address, offset), block.buffer, offset};
  }

  inline void *
  AllocateCommandData(size_t size, size_t alignment) {
    size_t aligned = (cpu_cmd_offset_ + alignment - 1u) & ~(alignment - 1u);
    if (likely(cpu_cmd_base_ != nullptr && aligned <= cpu_cmd_limit_ && size <= cpu_cmd_limit_ - aligned)) {
      cpu_cmd_offset_ = aligned + size;
      return cpu_cmd_base_ + aligned;
    }
    return AllocateCommandDataSlow(size, alignment);
  }

  void Retain(uint64_t seq, Allocation *allocation);

  Rc<ResidencyRegistry> const &
  Residency() const {
    return residency_;
  }
};

inline void *
CommandChunk::allocate_cpu_heap(size_t size, size_t alignment) {
  return queue->AllocateCommandData(size, alignment);
}

} // namespace dxmt