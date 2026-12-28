# Frame Warp experiments

vikings-larp warps with compute shaders of its own and needs no other file. With `LARP_FRAME_WARP_BACKEND=ngx` it uses NVIDIA NGX directly instead, with the optional `nvngx_latewarp.dll` (see below), which it never ships. The Streamline Latewarp bridge is unnecessary.

The camera controls, mirrored margins and field experiment adapt [tomk134's fw4 patch](https://github.com/tomk134/vodka-fw/tree/02792df2492a711c77b4903384f251dcb30741f6) for this presentation path. Frame Warp stays off by default. In an isolated test profile, select `frame_warp = on` in `settings.ini`. Set environment overrides before starting the process. Remove them and restart to restore defaults.

| Variable | Default | Effect |
| --- | --- | --- |
| `LARP_FRAME_WARP_BACKEND` | native | `ngx` asks for NVIDIA's Latewarp, with the built-in warp when it is not available. |
| `LARP_FRAME_WARP_ORBIT` | 1 | Scales third-person translation from 0 to 1. Zero keeps the eye stationary. |
| `LARP_FRAME_WARP_PITCH` | 1 | Scales predicted residual stick pitch from 0 to 1. Mouse motion and observed camera changes remain intact. |
| `LARP_FRAME_WARP_EDGE_PAD` | 96 | Mirrors color and depth at each edge before warping and crops afterward. Values are output pixels per edge, rounded down to multiples of 8 and capped at 256. Zero turns it off. Mirrored edges can duplicate objects. |
| `LARP_FRAME_WARP_WITH_FG` | 1 | The experimental combination with DLSS Frame Generation. Zero pauses Frame Warp while frames are generated. |
| `LARP_FRAME_WARP_FG_FIELD` | 1 | With the preceding switch and DLSS-G active, describes the warp as a bidirectional distortion field. Forces rotation only. |

The mirrored path tracks at most two padded sizes and eight in-flight descriptor ranges. An unsupported layout or busy range falls back to the original warp. A failed evaluation leaves the picture unwarped.

The field maps both directions between the original camera and the displayed camera. The depth and motion vectors stay in rendered coordinates. After the first field, stationary frames write zero offsets. A refused field disables corrected warping until resize or restart. If Streamline rejects the tags, that frame uses the ordinary presentation path and skips generation.

[NVIDIA's Reflex 2 guide](https://www.nvidia.com/en-us/geforce/news/reflex-2-the-finals-pc-latency-optimization-guide/) lists a compatibility restriction with DLSS Frame Generation. The field follows the [Streamline normalized UV example](https://github.com/NVIDIA-RTX/Streamline/blob/v2.14.16/docs/ProgrammingGuideDLSS_G.md#54-bidirectional-distortion-field-buffer-generation-code-sample). [Issue 63](https://github.com/NVIDIA-RTX/Streamline/issues/63) concerns how the plugin interprets non-unit motion scales. The combination remains experimental.

## The latewarp DLL

`nvngx_latewarp.dll` is NVIDIA's and is not redistributable. No vikings-larp package contains it, and only `LARP_FRAME_WARP_BACKEND=ngx` uses it. The launcher's Runtimes tab can download it into `dlss\` from the release that VODKA's developers published (`skuza-oss/vodka-runtimes`), and checks its SHA-256. The program itself downloads nothing: it looks in this order and uses the first copy found:

1. the folders named by `LARP_LATEWARP_PATH`, `LARP_DLSS_PATH`, `LARP_STREAMLINE_DIR` (each may name a folder that contains `nvngx_latewarp.dll`, or the DLL file itself);
2. the folder of `vikings-larp.exe`, then its `dlss\` and `streamline\` subfolders;
3. NVIDIA's over-the-air models folder, `C:\ProgramData\NVIDIA\NGX\models\latewarp`, including up to 3 subfolders below it.

If the NGX backend is asked for and no copy is found, the built-in warp takes its place and the log has a line listing every location searched. The same happens when NGX refuses the feature. The search runs once per process: restart after adding the DLL.

## Limits

- **Warp angle.** Each frame's warp is limited to 1.9 degrees of camera rotation (scaled down further by the camera profile). `frame_warp_reach` in `settings.ini` or F10 sets another limit, and `LARP_FRAME_WARP_MAX_DEG` one that wins over it, from 0.5 to 15. From 2.0 degrees on the DLL leaves its clean single-pass path, which is logged.
- **With frame generation.** The rendered frame is warped before generation and the warp is described to DLSS-G as a distortion field, which is **rotation-only**: third-person translation is not warped. With `LARP_FRAME_WARP_FG_FIELD=0` there is no field and third-person orbit translation is kept (`LARP_FRAME_WARP_ORBIT`). With `LARP_FRAME_WARP_WITH_FG=0`, frame generation consumes the frame's inputs and Frame Warp leaves the picture unwarped. (This describes the code; the combinations with generation have not been checked in game yet.)
- **Motion vector scale.** The title gives its motion vectors with a scale; Streamline is told `scale / vector size`. A scale that is not 1 in texels at some quality and resolution is a suspected cause of double images with generation ([Issue 63](https://github.com/NVIDIA-RTX/Streamline/issues/63)). With DLSS generation it is logged once at info, as "DLSS frame generation: motion vector scale given to Streamline" (render, vector size, the title's scale, the value given, and the picture size); check it in the log before blaming the warp.

## Verification

```powershell
cargo test --locked --offline -p larp-gpu --lib -- framewarp:: dlssfg::tests streamline::tests pipeline::manifest::tests
cargo test --locked --offline -p larp-gpu --lib framewarp::field::tests::gpu_rotation_and_identity_match_reference -- --ignored --nocapture --test-threads=1
```

The second command requires an NVIDIA D3D12 adapter. It checks both directions at every texel and checks for stale offsets on the next frame. It runs independently of the game and DLSS-G.

For live checks, use the same camera turns, input device and resolution with one change per run. Inspect HUD stability, screen edges, near characters, rapid direction reversals and stops. Test resizing, Alt-Tab, toggling generation and repeated changes in render size. Record allocation pressure and verify that generation resumes after a rejected frame. Check generation on a supported RTX 40 or newer card. Measure input-to-display latency independently. The F9 GPU timer covers the warp and any padding, excludes the subsequent field pass and cannot measure end-to-end latency.
