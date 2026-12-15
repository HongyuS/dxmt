#include "dxmt_deptrack.hpp"
#include <algorithm>
#include <cassert>

namespace dxmt {

static inline void
addFenceWait(
    EncoderId prev, EncoderId cur, EncoderId synced_id, FenceSet &wait_fences, bool &needs_barrier
) {
  if (prev <= synced_id)
    return;
  if (cur - prev < kParityLane) {
    wait_fences.set(prev);
  } else {
    needs_barrier = true;
  }
}

void
GenericAccessTracker::accessSharedSlow(
    EncoderId id, FenceSet &wait_fences, EncoderBarrierState &barrier_state,
    EncoderId synced_id, bool &needs_barrier
) {
  if (exclusive_ == id) {
    if (isShared)
      return;
    isShared = 1;
    barrier_state.barrierSet |= kBarrierTypeRW;
    return;
  }
  assert(exclusive_ < id);
  if (shared_.isLastAccess(id))
    return;
  shared_.add(id);
  addFenceWait(exclusive_, id, synced_id, wait_fences, needs_barrier);
}

void
GenericAccessTracker::accessExclusive(
    EncoderId id, FenceSet &wait_fences, EncoderBarrierState &barrier_state, bool uav,
    EncoderId synced_id, bool &needs_barrier
) {
  isShared = 0;
  if (exclusive_ == id) {
    barrier_state.barrierSet |= (1 << uav);
    return;
  }
  if (shared_.isLastAccess(id)) {
    barrier_state.barrierSet |= kBarrierTypeRW;
  }
  if (shared_.overflowId() > synced_id)
    needs_barrier = true;
  shared_.enumerate(id, synced_id, [&](EncoderId prev) {
    addFenceWait(prev, id, synced_id, wait_fences, needs_barrier);
  });
  shared_.clear();
  addFenceWait(exclusive_, id, synced_id, wait_fences, needs_barrier);
  exclusive_ = id;
}

void
GenericAccessTracker::accessSharedPreRasterSlow(
    EncoderId id, FenceSet &wait_fences, EncoderBarrierState &barrier_state,
    EncoderId synced_id, bool &needs_barrier
) {
  if (exclusive_ == id + 1) {
    if (isSharedPreRaster)
      return;
    isSharedPreRaster = 1;
    if (lastWriteFromPreRaster)
      barrier_state.barrierPreRasterSet |= kBarrierTypeRW;
    else
      barrier_state.barrierPreRasterAfterFragmentSet |= kBarrierTypeRW;
    return;
  }
  if (exclusive_ == id) {
    if (isSharedPreRaster)
      return;
    isSharedPreRaster = 1;
    barrier_state.barrierPreRasterSet |= kBarrierTypeRW;
    return;
  }
  assert(exclusive_ < id);
  if (shared_.isLastAccess(id + 1)) {
    if (isSharedPreRaster)
      return;
    isSharedPreRaster = 1;
    addFenceWait(exclusive_, id, synced_id, wait_fences, needs_barrier);
    return;
  } else if (shared_.isLastAccess(id)) {
    // NOP
    return;
  }
  shared_.add(id);
  addFenceWait(exclusive_, id, synced_id, wait_fences, needs_barrier);
  isSharedPreRaster = 1;
  isShared = 0;
}

void
GenericAccessTracker::accessExclusivePreRaster(
    EncoderId id, FenceSet &wait_fences, EncoderBarrierState &barrier_state, bool uav,
    EncoderId synced_id, bool &needs_barrier
) {
  auto last_exclusive = exclusive_;
  exclusive_ = id;

  if (last_exclusive == id + 1) {
    auto last = lastWriteFromPreRaster;
    lastWriteFromPreRaster = 1;
    if (!isShared && !isSharedPreRaster) {
      if (last)
        barrier_state.barrierPreRasterSet |= (1 << uav);
      else
        barrier_state.barrierPreRasterAfterFragmentSet |= (1 << uav);
      return;
    }
    if (isSharedPreRaster) {
      isSharedPreRaster = 0;
      barrier_state.barrierPreRasterSet |= kBarrierTypeRW;
    }
    if (isShared) {
      isShared = 0;
      barrier_state.barrierPreRasterAfterFragmentSet |= kBarrierTypeRW;
    }
    return;
  }
  if (last_exclusive == id) {
    if (!isShared && !isSharedPreRaster) {
      barrier_state.barrierPreRasterSet |= (1 << uav);
    }
    if (isSharedPreRaster) {
      isSharedPreRaster = 0;
      barrier_state.barrierPreRasterSet |= kBarrierTypeRW;
    }
    if (isShared) {
      isShared = 0;
      barrier_state.barrierPreRasterAfterFragmentSet |= kBarrierTypeRW;
    }
    return;
  }
  if (shared_.overflowId() > synced_id)
    needs_barrier = true;
  shared_.enumerate(id, synced_id, [&](EncoderId prev) {
    addFenceWait(prev, id, synced_id, wait_fences, needs_barrier);
  });
  addFenceWait(last_exclusive, id, synced_id, wait_fences, needs_barrier);

  if (shared_.isLastAccess(id + 1) || shared_.isLastAccess(id)) {
    if (isSharedPreRaster) {
      isSharedPreRaster = 0;
      barrier_state.barrierPreRasterSet |= kBarrierTypeRW;
    }
    if (isShared) {
      isShared = 0;
      barrier_state.barrierPreRasterAfterFragmentSet |= kBarrierTypeRW;
    }
    shared_.clear();
    return;
  }
  shared_.clear();
  isShared = 0;
  isSharedPreRaster = 0;
}

void
GenericAccessTracker::accessSharedFragmentSlow(
    EncoderId id, FenceSet &wait_fences, EncoderBarrierState &barrier_state,
    EncoderId synced_id, bool &needs_barrier
) {
  if (exclusive_ == id) {
    if (isShared)
      return;
    isShared = 1;
    if (isSharedPreRaster)
      return; // IMPLICIT BARRIER
    if (lastWriteFromPreRaster)
      barrier_state.barrierFragmentAfterPreRasterSet |= kBarrierTypeRW;
    else
      barrier_state.barrierSet |= kBarrierTypeRW;
    return;
  }
  if (exclusive_ == id - 1) {
    if (isShared)
      return;
    isShared = 1;
    if (isSharedPreRaster)
      return; // IMPLICIT BARRIER
    barrier_state.barrierFragmentAfterPreRasterSet |= kBarrierTypeRW;
    return;
  }
  assert(exclusive_ < id - 1);
  if (shared_.isLastAccess(id))
    return;
  bool isVertexLastAccess = shared_.isLastAccess(id - 1);
  addFenceWait(exclusive_, id, synced_id, wait_fences, needs_barrier);
  shared_.add(id);
  isShared = 1;
  if (!isVertexLastAccess)
    isSharedPreRaster = 0;
}

void
GenericAccessTracker::accessExclusiveFragment(
    EncoderId id, FenceSet &wait_fences, EncoderBarrierState &barrier_state, bool uav,
    EncoderId synced_id, bool &needs_barrier
) {
  auto last_exclusive = exclusive_;
  exclusive_ = id;
  if (last_exclusive == id) {
    auto last = lastWriteFromPreRaster;
    lastWriteFromPreRaster = 0;
    if (!isShared && !isSharedPreRaster) {
      if (last)
        barrier_state.barrierFragmentAfterPreRasterSet |= (1 << uav);
      else
        barrier_state.barrierSet |= (1 << uav);
      return;
    }
    if (isSharedPreRaster) {
      isSharedPreRaster = 0;
      barrier_state.barrierFragmentAfterPreRasterSet |= kBarrierTypeRW;
    }
    if (isShared) {
      isShared = 0;
      barrier_state.barrierSet |= kBarrierTypeRW;
    }
    return;
  }
  lastWriteFromPreRaster = 0;
  if (last_exclusive == id - 1) {
    if (!isShared && !isSharedPreRaster) {
      barrier_state.barrierFragmentAfterPreRasterSet |= (1 << uav);
      return;
    }
    if (isSharedPreRaster) {
      isSharedPreRaster = 0;
      barrier_state.barrierFragmentAfterPreRasterSet |= kBarrierTypeRW;
    }
    if (isShared) {
      isShared = 0;
      barrier_state.barrierSet |= kBarrierTypeRW;
    }
    return;
  }
  if (shared_.overflowId() > synced_id)
    needs_barrier = true;
  shared_.enumerate(id, synced_id, [&](EncoderId prev) {
    addFenceWait(prev, id, synced_id, wait_fences, needs_barrier);
  });
  addFenceWait(last_exclusive, id, synced_id, wait_fences, needs_barrier);
  if (shared_.isLastAccess(id) || shared_.isLastAccess(id - 1)) {
    if (isSharedPreRaster) {
      isSharedPreRaster = 0;
      barrier_state.barrierFragmentAfterPreRasterSet |= kBarrierTypeRW;
    }
    if (isShared) {
      isShared = 0;
      barrier_state.barrierSet |= kBarrierTypeRW;
    }
    shared_.clear();
    return;
  }
  shared_.clear();
  isShared = 0;
  isSharedPreRaster = 0;
}

FenceSet
FenceLocalityCheck::collectAndSimplifyWaits(
    FenceSet strong_fences, EncoderId id, EncoderId synced_id, bool implicit_pre_raster_wait
) {
  if (implicit_pre_raster_wait && id > synced_id + 1)
    strong_fences.set(id - 1);

  if (strong_fences.empty()) {
    summary_[id % kParityLane] = {};
    return {};
  }

  FenceSet minimal_fences;
  FenceSet accessible_fences;

  EncoderId max_offset = id > synced_id + 1 ? std::min<EncoderId>(kParityLane - 1, id - synced_id - 1) : 0;

  for (EncoderId offset = 1; offset <= max_offset; offset++) {
    EncoderId prev_encoder_id = id - offset;

    if (strong_fences.test(prev_encoder_id) && !accessible_fences.testAndSet(prev_encoder_id))
      minimal_fences.set(prev_encoder_id);
    if (accessible_fences.test(prev_encoder_id))
      accessible_fences.merge(summary_[prev_encoder_id % kParityLane]);
    if (accessible_fences.contains(strong_fences))
      break;
  }

  summary_[id % kParityLane] = strong_fences;

  if (implicit_pre_raster_wait)
    minimal_fences.unset(id - 1);

  return minimal_fences;
}

} // namespace dxmt