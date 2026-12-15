# Contributing to `HongyuS/dxmt` (`neptune` fork)

This fork (`HongyuS/dxmt`, branch `neptune`) is an independent native-macOS /
Apple Silicon derivative of [3Shain/dxmt](https://github.com/3Shain/dxmt) and
[utmapp/dxmt](https://github.com/utmapp/dxmt), licensed under **LGPL-2.1-or-later**.

## Commit Messages

We follow semantic commit messages:

Format: `<type>(<scope>): <subject>`

Valid types: `feat`, `fix`, `perf`, `refactor`, `chore`, `docs`, `build`, `ci`.

Please sign off commits (`git commit -s`) and preserve upstream / UTM authorship
when cherry-picking (`git cherry-pick -x`).

## AI Policy (Fork Governance)

Unlike upstream `3Shain/dxmt` (which prohibits AI-generated contributions),
**AI-led and AI-assisted contributions are accepted on the `neptune` branch of
this fork**, provided that:

1. All changes are verified against `MTL_DEBUG_LAYER=1` and our D3D10/D3D11
   conformance gates without regressions.
2. Changes comply with **LGPL-2.1-or-later** and preserve all upstream and
   `utmapp/dxmt` copyright and attribution notices.
3. **Do NOT submit code from this fork back to upstream `3Shain/dxmt`**, in
   strict respect of upstream's no-AI policy.
