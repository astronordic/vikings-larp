# Third-Party & Upstream Attribution

vikings-larp is a modified version of **Tequila**, changed since 2026-12-25 and distributed under the same license, the GNU General Public License v3.0 or later ([LICENSE](LICENSE)).

## Direct Upstream
- **Tequila** (`recompdev/tequila`, v0.6.0 at commit `1ef00cb203e1b918b7c07902dafdaf17db357c89`, GPL-3.0-or-later) by **recompdev**: the project vikings-larp is based on. All of its code, except for the changes made here, comes from it.

## Changes Adapted by vikings-larp
- **Vodka Continued** (`ClemEsBot1/vodka-continued`, GPL-3.0-or-later):
  - the alias pool's mapped resources kept until the card has run their submission (`5b614d92`, by **ClemEsBot1**).
  - textures that are ready land before the wait for the ones a worker holds (`4e882ee0`, by **Ibn-batutta**).
  - near textures kept whole when only the PC's own memory keeps the texture pool from growing (`002f402b`, by **skuzadev**).
  - idle upload arenas let go when the PC is short of memory, off their locks, and a refused arena retried at the exact size (`0e10bed0`, by **Ibn-batutta**, and `6f7d9d7b`, by **skuzadev**).
  - texture heap compaction keeps its position when the memory pressure changes (`66c0ef26`, by **Ibn-batutta**).
  - kept textures that compaction evicts let go after the handles' lock (`7b84270b`, by **Ibn-batutta**).
  - threads that wait for an upload heap take memory given back meanwhile (`975d9130`, by **Ibn-batutta**).
  - the cap of kept streaming pages moves in steps when memory runs low (`016b73ec`, `a8b052b7` and `53f208aa`, by **skuzadev**), here on every PC.
  - one second of shader waits shared by the draws of a frame, and none for a shader already given up on (`82bd68cd5` and `6bc3164d5`, by **ClemEsBot1**).
  - a pipeline a draw waits for is published before it is saved (`9266d16d4`, by **Ibn-batutta**).
  - frame generation ordered behind the compute work that writes its picture (`a41228f09`, by **xicvz**).
  - lamp shadows above Low without dark tiles, by **DexterZoo** for Jaxe (`JaxeMaster/Jaxe#364`, GPL-3.0; `fce3f097`, by **ClemEsBot1**).
  - the softer filter for those shadows (`83340ca1` and `e4df26cc`, by **ClemEsBot1**).
  - the particle program of viewport sprites held to a bounded dispatch (`ffb4198a`, by **samblian**).
  - a package is not missing over its license text alone (`d9f13705`, by **ClemEsBot1**).
  - long lines of the support bundle keep the failure they end with (`abcfc8e4`, by **ClemEsBot1**).
  - a shader preparation that reads only the files with shaders (`fc639879`, by **ClemEsBot1**)
  - launcher options that cannot change a pipeline keep the warm start (`d00d4e7b`, by **hombagay** through **skuzadev**)
  - a shader preparation short of memory gives back the pages it shares with the driver's cache (`820c5027`, by **skuzadev**)
  - idle read and inflate buffers change places instead of being allocated again (`f8e9d46e`, by **Ibn-batutta**)
  - the warm start kept across updates that leave the pipeline code alone (`fc639879`, by **ClemEsBot1**)
  - what a pipeline's programs are to the recording of its draws, kept with the pipeline (`59c056f5`, by **skuzadev**)
  - the staged views of a table fetched a few entries ahead, off by default (`d1bcdd2e`, by **skuzadev**)
  - the list translator kept a function of its own in builds with training data (`5e4013d0`, by **ClemEsBot1**)
  - no crash on the title screen from an unchecked kind lookup (`38f85f85`, by **hombx**)
  - a frame rate limit of 60 by default (`142b391f`, by **ClemEsBot1**)
  - map markers where the cursor is, and menu clicks on the item under it (`27988e9d`, by **skuzadev** with **twinsticks**)
  - the on-foot controller layout kept while the title rebuilds its table (`a2adbe8f`, by **tckqt** with **troyhayes**, and `6fd911a4`, by **skuzadev**)
  - damaged records up to 16 MiB read again (`d2ef1df6`, by **hombx**)
  - a pause between the attempts to find a sound output, and none on an audio manager left half made (`7fc23cf9`, by **skuzadev**)
  - the title's low memory reserved first (`090fd416`, by **skuzadev** with **twinsticks**)
  - a task queued as its port closes is run (`46069e38`, by **rodziggy**)
  - the control lock released on unwind (`d7dcd5b5`, by **Ibn-batutta**)
  - the weapon keys' jump mapping taken from an active one (`c6644fc3`, by **hombx**)
  - `bindings.ini` saved from the game despite an unreadable line (`1059d8d0`, by **rodziggy**)
  - map keys at the mouse (`eddcb41a`, by **zDiazG**)
  - the right stick taking the camera back (`d136bc78`, by **Ibn-batutta**)
  - mouse clicks in the vehicle's radial wheel (`9339e184`, by **skuzadev**)
  - `VehicleAutoCenter = off` with keyboard and mouse off (`f6206398`, by **hombx**)
  - no IME in the game window (`9c233531`, by **rodziggy**)
  - overlapping input script steps (`14fc11f0`, by **rodziggy**)
  - the launcher names more causes of a crash: a broken heap (`6c50955a`, by **hombx**, and `08fe9be9`, by **rodziggy**), the mods on the stack (`973a4ef5`, by **hombx**), long waits for the card (`336847d2`, by **Ibn-batutta**), the fault behind the crash reporter (`26495f30`, by **rodrigoyeahgfx**), RivaTuner and NVIDIA 621.47 (`e0a1e096`, `57b55ebf`, `dc9edc06`, by **skuzadev**). It reads only the reports of the run that ended, names the exception behind the exit code and takes from the file what stderr lost (`bc10254c`, `0585b408`, `0f3cfc61`, `711d725b`, by **skuzadev**).
  - translations of the crash messages (`cb543d28`, by **ClemEsBot1**).
  - the launcher names a damaged game archive and a lost drive (`90727ad7` and `4ad13ec2`, by **hombx**).
  - a second WebView2 profile when the first does not open (`a299fba4`, by **hombx**, and `60eeedae`, by **ClemEsBot1**), and a message when the launcher cannot start (`2d96fd1a`, by **hombx**, and `ad61e457`, by **skuza-oss**).
  - processor and memory errors that Windows logged (`461e1cf8`, by **hombx**), time limits on queries (`9651cbf9`, by **ClemEsBot1**) and free disk space asked from Windows (`a99e7d95`, by **skuzadev**).
  - a new `launcher.log` when the old one is large (`15449c1f`, by **skuzadev**).
  - details about the card kept on after a lost device until a run ends well (`cdbffb37`, by **skuzadev**).
  - a frame rate limit of 25 (`79f81e41`, by **hombx**).
  - a check for memory that sits behind one channel (`86c293bc`, by **skuzadev** and **Nikita-P**).
- **LarpCity** (`larpcity/larp`, GPL-3.0-or-later):
  - the bound on the title's list of visible objects, on both functions that fill it (`29618fff1`, by **gamingwithhomie**, with the bulk function and the layout found by **santoimam**, after **skuzadev** and **sanleesam** for VODKA).
  - the Enter of Alt+Enter is kept from the game (`bb541ca3d`, by **gamingwithhomie**).
  - what a reset of the graphics card means, in plain words (`a5e7e6b47`, by **gamingwithhomie**).
  - a benchmark route by the clock on a copy of the save only (`ab6467f1f`, by **gamingwithhomie** and **ExzoTikStyle**), hangs told from pauses (`6b06a1bab`, by **Tang** and **vanya890**) and a VRAM peak that counts only when sampled throughout (`58f945723`, by **vanya890**).
  - the paint records a ray hit looks up end with their view, so an object seen in a reflection keeps its colour (`579e4a76b`, by **gamingwithhomie**, idea by **ZakME**)
  - a placed texture whose first copy found no upload memory is copied later and not shown before (`98b6dca0a`, by **gamingwithhomie** and **vanya890**, after an idea and patch by **Jadezor**)
  - the compiled pipelines a start loads read from one crash-safe file, as second copies beside their own (`f7fa77e1f`, by **vanya890** and contributors; the store itself from larp-more-better `0d3544b`)
- **v3070** (GPL-3.0-or-later):
  - inflating reuses the idle read buffer (`5c24e4a2`, by **giangero1**).
- **VIrage** (`VIrage-bench/VIrage`, GPL-3.0-or-later):
  - the camera flight of the benchmark route, the addresses it uses and its paths (`753f9a4`, by **fixafail**, and `a96efbc`, by **Fournet Enzo**); VIrage took the path through the city from the reference routes of **Legend** (GPL-3.0).
- **larp-more-better (LMB)** (GPL-3.0-or-later):
  - large geometry buffers answered while recording with no lock (`8e44352`)
  - the next alias pool takes the heap of the one before it (`62b38a7`, by **relaymlg**)
- **VODKA** (`skuza-oss/vodka`, GPL-3.0-or-later):
  - host lists handed over by pointer, and a state cleared once per use (`b19a8878` and `823ce578`, by **skuzadev**)
- **Jaxe** (`JaxeMaster/Jaxe`, GPL-3.0-or-later):
  - depth textures that shaders also write take card memory at their first need, off by default (`fe2f362` and `9327d52`, by **JaxeMaster**)

Everything below is Tequila's own attribution. It applies to vikings-larp too.

## Tequila's Attribution

Tequila is free and open-source software distributed under the GNU General Public License v3.0 or later ([LICENSE](LICENSE)).
In addition to Tequila's own development (**recompdev**, **Xmarc**), Tequila builds upon and adapts code and fixes from the following upstream open-source projects and community contributors:

## Upstream Projects
- **VODKA** (`skuza-oss/vodka`, up to v0.8.1, GPL-3.0-or-later): base runtime, D3D12 translation layer, shader translator, launcher foundation and its translation system, v0.8.0/v0.8.1 memory, CPU and audio work, 8–10 GB VRAM pool and copy-slab fixes, non-blocking logging, and frame-limit defaults.
- **larp-more-better (LMB)** (up to v0.7.0, GPL-3.0-or-later): stability and crash guards (`crashguard`, `recguard`, `rtultra`, WDDM paging-stall watchdog), visual safety clamps, native ray-tile sorting fixes, whole-refresh VSync, lock-free 64 KiB shadow radix page table, the ray-tile sort group wait and the weather fix.
- **larp-more-better (LMB) v0.8.1 "Beer RR"** (GPL-3.0-or-later): opt-in raw reflections for DLSS Ray Reconstruction, the "Max Ray Tracing" option in Tequila (`LARP_RR_RAW_TITLE=beer`), including the translator's raw sibling programs.
- **larp-more-better (LMB) v0.8.1** (GPL-3.0-or-later): DualSense speaker, police radio, Bluetooth haptics and PS5 feel, ported to Tequila by **Ememas07**.
- **larp-more-better (LMB) v0.8.1** (GPL-3.0-or-later): draw distance held every frame, tree quality above the title's own, hair in the sun's shadow tiles, water disturber order.
- **VODKA** v0.9.0 (GPL-3.0-or-later): raw mouse wheel, key binding, settings, launcher configuration, DirectStorage retry and task queue fixes.
- **VODKA** v0.9.1 (GPL-3.0-or-later): the order textures and geometry are read in and the protection of the first two readers, lamp shadow tiles (by **hodenbaer**), two mission crash guards, no heap destroyed on a frame's thread when RAM runs low, SDR after a refused HDR10 swap chain, the DLSS model by graphics card and the Ray Reconstruction model kept with older drivers (by **skuzadev**).
- **Whiskey** (`nerofrizzy`, GPL-3.0-or-later): core v0.4.0 performance, streaming, shader, and submission optimization work, subrender worker expansion, and paired shadow improvements.
- **NEAT** (`clemthohere/NEAT-Xbox-compatibility-layer`, v0.2.0, GPL-3.0-or-later): opt-in raw sun and lamp shadows for Ray Reconstruction and the RR guide decode fix.
- **larp-weather-fix** (`sov87`, GPL-3.0-or-later, via larp-more-better): the weather cycle fix.
- **Beer** (`readmet3xt-lab/Beer-by-Foxhound`), **Darner** (`tyr0nsur/Darner`) and **DarlingLucia** (GPL-3.0-or-later): smaller fixes adapted in earlier releases.

## Libraries & Community Contributions
- **D3D12 Memory Allocator (D3D12MA)** by **AMD** (MIT): GPU memory allocation backend (see `licenses/D3D12MA-LICENSE.txt` and `licenses/D3D12MA-NOTICES.txt`).
- **Unbounded** (The Unbounded Project Authors), SIL Open Font License 1.1: launcher and in-game overlay display type (see `licenses/Unbounded-LICENSE.txt`).
- **Archivo** (The Archivo Project Authors), SIL Open Font License 1.1, and **Yellowtail** (Astigmatic), Apache License 2.0: launcher type (see `licenses/Archivo-LICENSE.txt` and `licenses/Yellowtail-LICENSE.txt`).
- **FidelityFX CAS**, **FidelityFX FSR** (RCAS) and **addrlib** by **AMD** (MIT): sharpening (`crates/larp-gpu/src/upscaling/sharpen.rs`) and texture layouts (`crates/larp-formats/src/texture.rs`; see `licenses/AMD-LICENSE.txt`).
- **NVIDIA Image Scaling** by **NVIDIA** (MIT): sharpening (see `licenses/NIS-LICENSE.txt`).
- **Opus** 1.5.2 by **Xiph.Org** and contributors (BSD-3-Clause): audio decoding (see `licenses/Opus-LICENSE.txt`).
- **libdeflate** 1.27 by **Eric Biggers** (MIT): decompression (see `licenses/libdeflate-LICENSE.txt`).
- **mimalloc**, **iced-x86**, **opus-pure**, **fast-bcpack** and the other Rust and npm libraries built into both programs: see `licenses/THIRD-PARTY.txt`.
- **VI-Ultrawide** by **outcome**: ultrawide aspect-ratio support (see `licenses/VI-Ultrawide-CREDITS.txt`).
- **LarpCity** (`gamingwithhomie69/larpcity`), **deebsy**, **SASKOMANDO** & **wh0am-i**: warm pipeline manifest foundation and mod loader support.
- **PadLights** (`WaterFB/PadLights`): light colours of third-party RGB controllers, used with **WaterFB**'s permission and adapted by **Ememas07**.
- **Ememas07**: DualSense light bar and audio port, DualSense speaker over Bluetooth, controller light settings, Photo Mode pictures, Discord Rich Presence.
- **lobomfz** (`VIctory-xmem`): memory utilities.
- **@ddxsuperman**: `LARP_HEAP_DIRECT` direct-heap path.
- **tomk134**: experimental Reflex Frame Warp support.
- **Yol**, **Mj** & **Toxik**: in-game testing of the 0.4.3 T-pose fix.
- **Devcloud**: tracking down the 0.4.3 ASI mod clash.
- **Devcloud**, **saintsrfb**, **Dark**, **Wr250r**, **exotxmarzog** & **Aces**: testing the 0.5.0 builds (stutters, crashes, DLSS 5, Support Bundles).
- **Community testers on Fluxer**: live testing, bug reports, and validation across 6–16 GB+ GPUs.
