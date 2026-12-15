# AGENTS.md — DXMT Neptune Fork (`HongyuS/dxmt`, branch `neptune`)

This repository (`https://github.com/HongyuS/dxmt`, branch `neptune`) is an
independent **LGPL-2.1-or-later** fork of [3Shain/dxmt](https://github.com/3Shain/dxmt)
layered over [utmapp/dxmt](https://github.com/utmapp/dxmt)'s native macOS ABI.

## Governance & AI Policy

- **AI-led and AI-assisted development is welcomed on this fork.** This is an
  explicit governance divergence from upstream `3Shain/dxmt`, which strictly
  prohibits AI-generated contributions.
- **Respect upstream's policy:** NEVER open pull requests or submit AI-authored
  or AI-assisted code from this fork back to `3Shain/dxmt`.
- **License & copyright compliance (LGPL-2.1-or-later):**
  - Keep `LICENSE`, `COPYING.LIB`, and `LICENSE.OLD` intact.
  - Always preserve upstream (`Feifan He / CodeWeavers`) and UTM (`osy`,
    `utmapp/dxmt` contributors) copyright headers and original Git authorship
    when cherry-picking or rebasing.

## Scope & Optimization Target

- **Primary target:** Native macOS / Apple Silicon `arm64` (`libdxmt-native.dylib`)
  driving the Neptune / Triton WDDM guest graphics stack in
  [VirtualAeroGlassOnAppleSilicon](https://github.com/HongyuS/VirtualAeroGlassOnAppleSilicon)
  (Windows 7+ DX8/DX9Ex-on-D3D11, DX10, DX10.1, DX11 workloads on Metal 3.x).
- **Out of scope:** Wine / CrossOver / Winelib targets (`build-win64.txt`,
  `build-win32.txt`, `build-arm64ec.txt`). Do not spend effort optimizing Wine
  thunks or Wine-only presentation paths at the expense of native Apple Silicon
  performance, while keeping native Metal/D3D11 semantics spec-compliant.

## Branch Topology

- `main`: Clean mirror of `upstream/main` (`3Shain/dxmt`). Never commit directly.
- `utm-native`: `main` + cherry-picked commits from `utmapp/dxmt` (`utm/main`),
  preserving original authors and commit messages for clean tracking.
- `neptune-p2-baseline`: Verified Phase 2 (`v0.81` + Win7 RGB32/stability +
  CB/GS/TS P0–P2) rollback checkpoint.
- `neptune`: Active development and release branch consumed by
  `VirtualAeroGlassOnAppleSilicon` via `Source/vendor/upstream-sources.json`.

## Build & Verification Gates

Build natively on Apple Silicon (requires `meson`, `ninja`, `llvm@15`):

```sh
meson setup build-native \
  -Dnative_llvm_path="$(brew --prefix llvm@15)" \
  --buildtype=release
ninja -C build-native
```

Every functional or performance change on `neptune` must pass:
1. **Zero Metal validation errors** under `MTL_DEBUG_LAYER=1`.
2. **Host Layer 0 conformance** (`npt_backend_test`, `324/324 PASS` with `MTL_DEBUG_LAYER=1`).
3. **Guest conformance** (`vag-dxtest` x64 + wow64 + x86) and visual inspection on
   Windows 7 SP1 before bumping `Source/vendor/upstream-sources.json`.
