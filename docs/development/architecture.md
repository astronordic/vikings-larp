# Source layout

## Top level

| Folder | Contents |
|---|---|
| `apps/larp` | The runtime program, `vikings-larp.exe` |
| `crates` | The libraries it is built from |
| `launcher` | The launcher: the web page in `src`, its Rust side in `src-tauri` |
| `shaders` | Replacement shaders (`replace`) and their smooth variants (`smooth`) |
| `scripts` | Build, check and download scripts; `bench`, `replay`, `release` and `mods` hold the tools of each task, `tests` their tests |
| `docs` | `guides` for players, `development` for work on the source |
| `licenses`, `third-party` | Licence texts, and the sources of bundled libraries |

## Crates

| Crate | Contents |
|---|---|
| `larp-core` | Paths, logging and the guard that keeps game data out of the source tree |
| `larp-pe`, `larp-loader` | Reading the console's program, and running it inside our process |
| `larp-hle` | The console's system functions; `modules` has one file per console API |
| `larp-gpu` | The console's graphics commands and memory on Direct3D 12 |
| `larp-shader` | Console shaders to PC shaders |
| `larp-formats`, `larp-pipeline` | Texture and audio formats, and converting game data with a cache |
| `larp-game` | What is specific to the game: containers, builds, patches, settings |
| `larp-modman`, `larp-ultrawide` | The mods folder, and ultrawide support |
| `larp-deflate`, `larp-opus`, `larp-tracy` | Bindings to bundled libraries and the profiler |

The large crates group their modules in folders by subject. Each group is
re-exported from the crate root, so code names a module as `crate::host` and
not by its folder. Log targets do carry the folder:
`LARP_LOG=larp_gpu::backend::host=debug`.

### `larp-gpu`

| Folder | Contents |
|---|---|
| `api` | The console's Direct3D objects: lists, descriptors, resources |
| `backend` | The host device, submissions and barriers |
| `title_memory`, `card_memory` | The game's memory, and the graphics card's |
| `buffers`, `textures` | Host copies of both, and what keeps them current |
| `drawing`, `raytracing`, `upscaling` | Draws, ray tracing, DLSS and frame generation |
| `pipeline` | Pipeline state and its cache |
| `presentation` | The window, frame pacing and the overlay |
| `diagnostics` | Counters, captures and logs |

## Launcher page

| Folder in `launcher/src` | Contents |
|---|---|
| `main.ts` | Start-up |
| `app` | Shared state, navigation, and the listeners and actions of the page |
| `pages` | One module per tab; the Settings tabs are in `pages/settings` |
| `services` | Work behind the pages: saving, bindings, runtime files, updates |
| `data` | Types, setting descriptions, palettes and key names |
| `ui` | Page helpers and effects |
| `i18n`, `styles`, `assets` | Translations, style sheets, fonts and pictures |

## Files that must not move or change without a reason

Their contents or paths are part of a cache's identity. Changing them makes
every player prepare shaders or convert textures again:

- `crates/larp-shader/src`
- the files in `PIPELINE_CODE` of `crates/larp-gpu/build.rs`, and that file
- `crates/larp-formats/src/bcpack`
- the shader sources in `shaders/replace`

`crates/larp-gpu/tests/v072_cache_compat.rs` fails when one of the pinned
values changes. This is why these files keep their old places and sizes.

## Conventions

- A large module is `name.rs` with its shared types and entry points, and a
  folder `name/` with one child module per subject.
- Tests of more than about 150 lines are in a file of their own.
