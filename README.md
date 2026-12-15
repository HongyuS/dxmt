# DXMT (Neptune / Apple Silicon Native Fork)

> **Fork Notice:** `HongyuS/dxmt` (`neptune` branch) is an independent
> **LGPL-2.1-or-later** fork of [3Shain/dxmt](https://github.com/3Shain/dxmt)
> (`v0.81` + upstream fixes) built on top of [utmapp/dxmt](https://github.com/utmapp/dxmt)'s
> native macOS ABI (`libdxmt-native.dylib`).
>
> - **Target:** Native Apple Silicon (`arm64`) Metal translation for
>   [VirtualAeroGlassOnAppleSilicon](https://github.com/HongyuS/VirtualAeroGlassOnAppleSilicon)
>   (Neptune / Triton WDDM guest stack). Wine targets are out of scope for this fork.
> - **Governance:** AI-led / AI-assisted development is welcomed here (see
>   [AGENTS.md](AGENTS.md) and [CONTRIBUTING.md](CONTRIBUTING.md)). Do **not**
>   submit PRs from this fork to upstream `3Shain/dxmt`.
> - **Credits & License:** Licensed under **GNU LGPL-2.1-or-later** (see
>   [LICENSE](LICENSE) and [COPYING.LIB](COPYING.LIB)). Original DXMT copyright
>   (c) 2023–2026 Feifan He for CodeWeavers; native macOS/embedder ABI and
>   shared-memory support cherry-picked from [utmapp/dxmt](https://github.com/utmapp/dxmt)
>   (osy and contributors).

## Branches

- `main` — untouched mirror of `3Shain/dxmt` (`upstream/main`)
- `utm-native` — `main` + cherry-picked commits from `utmapp/dxmt` (`utm/main`)
- `neptune-p2-baseline` — verified Phase 2 baseline checkpoint
- `neptune` — active Neptune / Apple Silicon optimization branch

## Native backend

A native (non-Wine) macOS build links every module into a single
`libdxmt-native.dylib` that exports the standard D3D11/DXGI/D3D10 entry
points plus a small embedder API (`dxmt_native.h`): Win32-style events
(`dxmt_event_*`) and cross-process shared textures over POSIX shm. An
embedder `dlopen()`s the one dylib; `pkg-config --cflags --libs
dxmt-native` provides the include and link flags. Build it by configuring
without a cross file (see [DEVELOPMENT.md](docs/DEVELOPMENT.md)).
