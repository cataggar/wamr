# Installing Zamr

Pre-built binaries are published to [GitHub Releases](https://github.com/wazig-dev/zamr/releases).

## ghr (recommended)

[ghr](https://cataggar.github.io/ghr/) is an installer for GitHub releases. It downloads the right binary for your platform, places it on `PATH`, and can upgrade it later.

```sh
ghr install wazig-dev/zamr
```

To install a specific version:

```sh
ghr install wazig-dev/zamr@v1.0.0-beta.1
```

Upgrade to the latest release:

```sh
ghr upgrade zamr
```

`ghr` checks downloads against their GitHub build attestations. To check a downloaded archive yourself:

```sh
gh attestation verify <archive> --repo wazig-dev/zamr
```

The Windows programs are not signed, so Windows may show a warning when you first run one.

## Upgrading from wamr

Zamr was published as `wamr` from `cataggar/wamr` until version 3.0.0-dev.14. Its versions start again at 1.0.0-beta.1, so 1.0.0-beta.1 is newer than every `wamr` release.

Install Zamr as above, then remove the old programs:

```sh
ghr uninstall cataggar/wamr
```

There are no `wamr` aliases, so scripts and code that use the old names need to change:

- **Programs:** run `zamr` and `zamrc` instead of `wamr` and `wamrc`. The subcommands and options are the same.
- **Environment variables:** `WAMR_*` is now `ZAMR_*`, for example `ZAMR_LOG_LEVEL` and `ZAMR_CONFIG_*`. The old names are ignored without a warning.
- **Guest environment:** guests no longer see the host's environment variables, a change made after 3.0.0-dev.14. Pass `--env NAME` for the ones they need, or `--inherit-env` for all of them.
- **Precompiled files:** compile `.cwasm` files and component manifests again with `zamrc`.
- **Compile cache:** the default folder is now `zamr/cwasm` instead of `wamr/cwasm`. You can delete the old folder.
- **C API:** the headers are `zamr_ext.h` and `zamr_aot.h`, the library is `libzamr`, and functions, types and constants start with `zamr_` or `ZAMR_`. The standard `wasm.h` and `wasi.h` names are the same.
- **Zig:** the package in `build.zig.zon` and its artifacts are named `zamr`. The Unikraft modules are `zamr-aot` and `zamr-jit`.

The `wamr-bin` and `wamrc-bin` packages on PyPI are no longer updated.

## dist

[dist](https://github.com/ekristen/distillery) is a GitHub release installer.

```sh
dist install wazig-dev/zamr
```

## From source

Requires [Zig](https://ziglang.org/) 0.17.1. No other dependencies.

```sh
git clone https://github.com/wazig-dev/zamr
cd zamr
zig build -Doptimize=safe
```

Binaries are written to `zig-out/bin/`.

### JIT mode

The pre-built binaries above (GitHub Releases, `ghr`, `dist`) are all
**AOT-only** — the release workflow does not pass
`-Djit`. To get a `zamr` that compiles and runs a plain `.wasm` module
directly in one step (no separate `zamrc` precompile), build from
source with the flag added:

```sh
zig build -Doptimize=safe -Djit=true
```

See the [JIT mode section of the README](README.md#jit-mode) for what
this trades off (bigger binary, per-invocation compile latency) and
how the two flows compare.
