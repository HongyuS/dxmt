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

#include "dxmt_profile.hpp"
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace dxmt {

bool g_dxmt_profile_enabled = false;
DxmtProfileState g_dxmt_profile;

namespace {

bool
envHasProfileToken(const char *val) noexcept {
  if (!val || !val[0])
    return false;
  const char *p = val;
  while (*p) {
    while (*p && (*p == ',' || *p == ':' || *p == ';' ||
                  std::isspace(static_cast<unsigned char>(*p))))
      p++;
    const char *start = p;
    while (*p && *p != ',' && *p != ':' && *p != ';' &&
           !std::isspace(static_cast<unsigned char>(*p)))
      p++;
    const size_t len = static_cast<size_t>(p - start);
    if (len == 7 && std::strncmp(start, "profile", 7) == 0)
      return true;
  }
  return false;
}

uint64_t
parsePeriodNs() noexcept {
  const char *raw = std::getenv("DXMT_PROFILE_PERIOD_MS");
  if (!raw || !raw[0])
    raw = std::getenv("NPT_PROFILE_PERIOD_MS");
  if (!raw || !raw[0])
    return 1000ull * 1000000ull;
  char *end = nullptr;
  long ms = std::strtol(raw, &end, 10);
  if (end == raw || ms < 50 || ms > 60000)
    return 1000ull * 1000000ull;
  return static_cast<uint64_t>(ms) * 1000000ull;
}

struct DxmtProfileBootstrap {
  DxmtProfileBootstrap() noexcept {
    const char *dxmt_prof = std::getenv("DXMT_PROFILE");
    bool enabled = false;
    if (dxmt_prof && dxmt_prof[0] && std::strcmp(dxmt_prof, "0") != 0 &&
        std::strcmp(dxmt_prof, "false") != 0 &&
        std::strcmp(dxmt_prof, "off") != 0) {
      enabled = true;
    } else if (envHasProfileToken(std::getenv("NPT_DEBUG"))) {
      enabled = true;
    }

    const uint64_t now = profileNowNs();
    g_dxmt_profile.init_ns = now;
    g_dxmt_profile.period_ns = parsePeriodNs();
    g_dxmt_profile.last_dump_ns.store(now, std::memory_order_relaxed);
    g_dxmt_profile_enabled = enabled;
  }

  ~DxmtProfileBootstrap() noexcept {
    if (!g_dxmt_profile_enabled)
      return;
    if (g_dxmt_profile.submits.load(std::memory_order_relaxed) > 0 ||
        g_dxmt_profile.shader_misses.load(std::memory_order_relaxed) > 0 ||
        g_dxmt_profile.pso_misses.load(std::memory_order_relaxed) > 0) {
      profileDump("exit");
    }
  }
};

DxmtProfileBootstrap g_dxmt_profile_bootstrap;

} // namespace

void
profileDump(const char *reason) noexcept {
  if (!profileEnabled())
    return;

  const uint64_t now = profileNowNs();
  const uint64_t wall_ns =
      now >= g_dxmt_profile.init_ns ? now - g_dxmt_profile.init_ns : 0;

  char line[1024];
  const int n = std::snprintf(
      line, sizeof(line),
      "DXMT-PROF reason=%s window_wall_ns=%llu submits=%llu encode_ns=%llu "
      "encode_prepare_ns=%llu encode_flush_ns=%llu encode_max_ns=%llu "
      "render_passes=%llu compute_passes=%llu blit_passes=%llu "
      "present_passes=%llu sync_waits=%llu sync_wait_ns=%llu "
      "sync_wait_max_ns=%llu commit_wait_ns=%llu gpu_finish_ns=%llu "
      "shader_hits=%llu shader_misses=%llu shader_disk_hits=%llu "
      "shader_compiles=%llu shader_compile_ns=%llu shader_compile_max_ns=%llu "
      "pso_hits=%llu pso_misses=%llu pso_compiles=%llu pso_compile_ns=%llu "
      "pso_compile_max_ns=%llu pso_waits=%llu pso_wait_ns=%llu "
      "pso_wait_max_ns=%llu lock_epochs=%llu lock_wait_ns=%llu "
      "lock_hold_ns=%llu lock_max_wait_ns=%llu\n",
      reason ? reason : "?",
      static_cast<unsigned long long>(wall_ns),
      static_cast<unsigned long long>(
          g_dxmt_profile.submits.load(std::memory_order_relaxed)),
      static_cast<unsigned long long>(
          g_dxmt_profile.encode_ns.load(std::memory_order_relaxed)),
      static_cast<unsigned long long>(
          g_dxmt_profile.encode_prepare_ns.load(std::memory_order_relaxed)),
      static_cast<unsigned long long>(
          g_dxmt_profile.encode_flush_ns.load(std::memory_order_relaxed)),
      static_cast<unsigned long long>(
          g_dxmt_profile.encode_max_ns.load(std::memory_order_relaxed)),
      static_cast<unsigned long long>(
          g_dxmt_profile.render_passes.load(std::memory_order_relaxed)),
      static_cast<unsigned long long>(
          g_dxmt_profile.compute_passes.load(std::memory_order_relaxed)),
      static_cast<unsigned long long>(
          g_dxmt_profile.blit_passes.load(std::memory_order_relaxed)),
      static_cast<unsigned long long>(
          g_dxmt_profile.present_passes.load(std::memory_order_relaxed)),
      static_cast<unsigned long long>(
          g_dxmt_profile.sync_waits.load(std::memory_order_relaxed)),
      static_cast<unsigned long long>(
          g_dxmt_profile.sync_wait_ns.load(std::memory_order_relaxed)),
      static_cast<unsigned long long>(
          g_dxmt_profile.sync_wait_max_ns.load(std::memory_order_relaxed)),
      static_cast<unsigned long long>(
          g_dxmt_profile.commit_wait_ns.load(std::memory_order_relaxed)),
      static_cast<unsigned long long>(
          g_dxmt_profile.gpu_finish_ns.load(std::memory_order_relaxed)),
      static_cast<unsigned long long>(
          g_dxmt_profile.shader_hits.load(std::memory_order_relaxed)),
      static_cast<unsigned long long>(
          g_dxmt_profile.shader_misses.load(std::memory_order_relaxed)),
      static_cast<unsigned long long>(
          g_dxmt_profile.shader_disk_hits.load(std::memory_order_relaxed)),
      static_cast<unsigned long long>(
          g_dxmt_profile.shader_compiles.load(std::memory_order_relaxed)),
      static_cast<unsigned long long>(
          g_dxmt_profile.shader_compile_ns.load(std::memory_order_relaxed)),
      static_cast<unsigned long long>(
          g_dxmt_profile.shader_compile_max_ns.load(std::memory_order_relaxed)),
      static_cast<unsigned long long>(
          g_dxmt_profile.pso_hits.load(std::memory_order_relaxed)),
      static_cast<unsigned long long>(
          g_dxmt_profile.pso_misses.load(std::memory_order_relaxed)),
      static_cast<unsigned long long>(
          g_dxmt_profile.pso_compiles.load(std::memory_order_relaxed)),
      static_cast<unsigned long long>(
          g_dxmt_profile.pso_compile_ns.load(std::memory_order_relaxed)),
      static_cast<unsigned long long>(
          g_dxmt_profile.pso_compile_max_ns.load(std::memory_order_relaxed)),
      static_cast<unsigned long long>(
          g_dxmt_profile.pso_waits.load(std::memory_order_relaxed)),
      static_cast<unsigned long long>(
          g_dxmt_profile.pso_wait_ns.load(std::memory_order_relaxed)),
      static_cast<unsigned long long>(
          g_dxmt_profile.pso_wait_max_ns.load(std::memory_order_relaxed)),
      static_cast<unsigned long long>(
          g_dxmt_profile.lock_epochs.load(std::memory_order_relaxed)),
      static_cast<unsigned long long>(
          g_dxmt_profile.lock_wait_ns.load(std::memory_order_relaxed)),
      static_cast<unsigned long long>(
          g_dxmt_profile.lock_hold_ns.load(std::memory_order_relaxed)),
      static_cast<unsigned long long>(
          g_dxmt_profile.lock_max_wait_ns.load(std::memory_order_relaxed)));
  if (n > 0) {
    std::fputs(line, stderr);
    std::fflush(stderr);
  }
}

void
profileMaybeDump() noexcept {
  if (!profileEnabled())
    return;
  const uint64_t now = profileNowNs();
  uint64_t last = g_dxmt_profile.last_dump_ns.load(std::memory_order_relaxed);
  if (now > last && now - last >= g_dxmt_profile.period_ns) {
    if (g_dxmt_profile.last_dump_ns.compare_exchange_strong(
            last, now, std::memory_order_acq_rel, std::memory_order_relaxed
        )) {
      profileDump("periodic");
    }
  }
}

} // namespace dxmt
