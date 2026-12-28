# vikings-larp

> **Runs only on Windows 10 or 11 (x64) with an NVIDIA RTX graphics card.** Linux, Proton, Wine and AMD or Intel graphics are not supported: the program refuses to start there. AMD and Intel processors are fine.

A Windows runtime for the Xbox version of Grand Theft Auto VI, tuned for NVIDIA RTX cards with 8 GB of video memory. It comes with a launcher.

Based on [Tequila](https://github.com/recompdev/tequila) by recompdev. All credits are in [ATTRIBUTION.md](ATTRIBUTION.md).

No game files are included, and neither are the runtime files of NVIDIA and Microsoft: the launcher's **Runtimes** tab downloads those. You need your own copy of the game.

## What it adds to Tequila

- **Fewer stutters** while the world streams in and when shaders are first needed.
- **Less trouble on 8 GB cards:** video memory is reused and tidied up in small steps.
- **Shorter starts** after an update or a changed option.
- **Saves are finished** when the game is stopped, the graphics card fails or memory runs out.
- **Many input fixes** for keyboard, mouse and controllers.
- **Clearer messages** when the game ends, and more checks in **PC Setup**.

The full list is in [CHANGELOG.md](CHANGELOG.md).

## Requirements

- Windows 10 or 11, x64
- NVIDIA RTX graphics card with a current driver (a laptop may also have an integrated one)
- AMD or Intel processor with AVX2
- 16 GB of RAM and an SSD
- [Microsoft Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe) (x64)

## Start

1. Extract `vikings-larp-win64.zip` to a folder of its own, outside the game folder.
2. Start `vikings-larp-launcher.exe` and choose your game folder.
3. Install the runtime files in the **Runtimes** tab and apply what **PC Setup** recommends.
4. Press **Play**. The first start prepares the shaders and takes several minutes.

## Build

You need Git, Rust (`rust-toolchain.toml` picks the version), the Visual Studio C++ build tools, a Windows SDK with `dxc.exe`, Node.js 22.18 or newer and pnpm. NSIS is needed only for the installer. Clone the repository, then run in its folder:

```powershell
.\scripts\build-release.ps1 -SkipInstaller
```

The package is written to `dist\vikings-larp-win64.zip`. Uncommitted changes stop the build unless you pass `-AllowDirty`. `.\scripts\check.ps1` runs the tests.

Builds do not update themselves. To enable the updater, set `VIKINGS_LARP_UPDATE_REPO` to a GitHub `owner/name` before building.

## Documentation

| Topic | |
|---|---|
| Recommended settings | [docs/RECOMMENDED_CONFIG.md](https://github.com/astronordic/vikings-larp-win64/blob/main/docs/RECOMMENDED_CONFIG.md) |
| Mods | [docs/mods.md](https://github.com/astronordic/vikings-larp-win64/blob/main/docs/mods.md) |
| Frame Warp | [docs/frame-warp.md](https://github.com/astronordic/vikings-larp-win64/blob/main/docs/frame-warp.md) |
| Discord Rich Presence | [docs/discord-rpc.md](https://github.com/astronordic/vikings-larp-win64/blob/main/docs/discord-rpc.md) |
| Benchmark route | [docs/benchmark-route.md](https://github.com/astronordic/vikings-larp-win64/blob/main/docs/benchmark-route.md) |
| Replay and picture comparison | [docs/gpu-replay.md](https://github.com/astronordic/vikings-larp-win64/blob/main/docs/gpu-replay.md), [docs/cpu-replay.md](https://github.com/astronordic/vikings-larp-win64/blob/main/docs/cpu-replay.md), [docs/visual-regression.md](https://github.com/astronordic/vikings-larp-win64/blob/main/docs/visual-regression.md) |

## License

GPL-3.0-or-later. See [LICENSE](LICENSE).
