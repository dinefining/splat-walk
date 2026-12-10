# Splat Walk

As you move your phone around, the camera paints a live 3D world of soft Gaussian splats that stays anchored in space.

It doesn't capture first and show you later: the world builds itself while you look. Every capture, AR tracking gives the camera pose, the depth sensor gives the distance to each point, and the camera image gives its colour. Each sample becomes a soft splat in world space. Turn off the camera feed and you're standing inside the splat world you just made.

A Maybe Machine by Ravi Popat: https://ravipopat.info/maybe-machines

## Files

| file | what |
|---|---|
| `index.html` | start screen, HUD, info popup (all inside the dom-overlay root `#app`) |
| `style.css` | VT323, off-white text with a dark shadow |
| `main.js` | WebXR session, capture loop, splat store, rendering, export |

Plain static files, no build step. three.js r170 loads from cdn.jsdelivr.net. VT323 loads from Google Fonts.

## Requirements

- An **Android** phone with **Google Play Services for AR (ARCore)** and **depth support** (most recent mid- and high-end phones; see Google's ARCore supported-devices list, "Supports Depth API").
- **Chrome for Android** (recent). Splat Walk needs the WebXR `immersive-ar` session with:
  - `local` reference space (required)
  - `depth-sensing`, `cpu-optimized`, `luminance-alpha` or `float32` (required)
  - `camera-access`, raw camera frames through `XRWebGLBinding.getCameraImage` (required)
  - `dom-overlay` for the UI (optional; without it the AR view still works but the HUD is hidden)
- **HTTPS** (or `localhost`). WebXR doesn't run on plain http.

If any of this is missing, the page shows one plain message and does nothing else. There's no fallback.

## Testing on a phone over HTTPS

**GitHub Pages (simplest)**
1. Put the four files in a repo (root or `/docs`).
2. Settings → Pages → deploy from the branch.
3. Open `https://<you>.github.io/<repo>/` in Chrome on the phone.

**From your computer, using USB port forwarding** (fast iteration, and you get devtools)
1. On the computer, from this folder: `python3 -m http.server 8000`
2. Phone: enable Developer options and USB debugging, then plug it in.
3. Desktop Chrome → `chrome://inspect/#devices` → Port forwarding → `8000` → `localhost:8000`, enable.
4. On the phone open `http://localhost:8000`. localhost counts as a secure context.
5. Use `chrome://inspect` → inspect, to see console output from the phone.

**From your computer, using a tunnel:** any HTTPS tunnel (cloudflared, ngrok, etc.) pointed at the local server also works.

On first start Chrome asks for camera permission and may ask you to install or update Google Play Services for AR.

## Using it

- **start**: enters AR. Walk slowly and point at things.
- **Tap and hold** anywhere: pause capture while you keep looking.
- **Two-finger pinch**: global splat size.
- **Mode label** (bottom left), tap to cycle:
  - **accumulate**: splats persist. Moving people smear into ghost trails.
  - **memory**: splats age. New ones are small and sharp; over a minute they swell and soften. Looking at an area again refreshes it.
  - **torch**: only the circle in the middle of the screen captures. Sweep the phone to paint.
  - **still**: splats need to be confirmed again and again (same voxel, similar colour) to become solid. If the depth sensor later sees *through* a splat, it loses stability and dies, so anything that moves keeps breaking apart.
- **Look** (above the mode label), tap to cycle the splat shape:
  - **contour** (default): each splat is an ellipse lying flat on the surface it came from, tilted with that surface. Where the camera image has an edge, the splat stretches *along* the edge and thins across it, so it follows the outline of things. In flat areas it stays a round disc. The core is solid with a smooth rim, so neighbours merge into one surface rather than reading as pixels or blur. Depth is smoothed (bilinear, but never across depth edges), so surfaces don't stair-step on the low-res depth map.
  - **dots**: hard-edged round dots, depth-tested and drawn at full screen resolution. Crisp at any distance, with small gaps like pointillism.
  - **pixels**: hard squares that tile into a blocky, voxel-like surface.
  - **soft**: the original Gaussian splats, blended with no sorting. Dreamier and blurrier.
  In dots and pixels, fading (memory mode, still mode's doubt) drops whole splats instead of making them see-through, so the shapes stay sharp.
- **Colour** (top of the bottom-left stack), tap to cycle where colour comes from:
  - **true colour**: the camera.
  - **time**: when you last looked at each spot, as a looping gradient. Your path through the room shows up as bands.
  - **depth**: distance from the phone *right now*, near = cream, far = indigo. The whole world re-colours as you walk.
  - **height**: contour bands every 40 cm, like a topographic map.
  - **gradient map**: the camera's brightness mapped onto the indigo → rose → amber → cream gradient.
  Colour modes are visual only; `.ply` export always saves true colour.
- **Eye** (bottom right): turns the camera feed off, leaving the splats on black.
- **Readout** (top left): `84,213 splats · accumulate · capturing`.
- **clear** (top right): tap twice to clear.
- **save** (top right) → `.ply` (the splat world) or `.png` (the current view, including the camera image if the feed is on).
- Android back button: leave AR. Your splats stay in memory, and the start screen offers **resume** and **save .ply**.

## The PLY file

Binary little-endian, one vertex per splat, in the standard 3D Gaussian Splatting layout:

`x y z nx ny nz f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3` (float), then `red green blue` (uchar).

- Colours are stored as SH degree 0 (`f_dc = (c − 0.5) / 0.2821`) and as plain RGB bytes, so both splat viewers (SuperSplat, antimatter15/splat and others) and point-cloud tools (MeshLab, CloudCompare) show colour.
- Opacity is stored as a logit and scale as a log of the Gaussian sigma, matching the trained-3DGS convention. Each splat is exported as an **oriented, flattened Gaussian**: scale_0 runs along the contour, scale_1 across it, scale_2 is thin along the surface normal, `rot` is the quaternion (w, x, y, z), and `nx ny nz` holds the normal.
- Coordinates are WebXR `local` space: metres, **Y up**, −Z forward from where the session started. Viewers that expect COLMAP-style Y-down will show the scene upside down; flip it in the viewer.

## Tuning

All settings are in the `CONFIG` object at the top of `main.js`. Start with these three:

1. **`CAPTURE_HZ`** (default `10`): captures per second. Higher fills the world faster but costs CPU and a GPU readback each time. Rendering runs at full frame rate either way. Try 5–15.
2. **`SAMPLES_ACROSS`** (default `48`): sample spacing, given as grid columns across the short side of the screen (about 48 × 104 samples per capture in portrait). Higher gives denser, smaller splats and more CPU. Phone depth maps are low resolution (often 160×90 to 256×192), so going far past ~64 mostly adds colour detail, not geometry. Splat size follows spacing automatically.
3. **`VOXEL`** (default `0.02` m): dedup grid. A new sample in an occupied voxel averages into the existing splat instead of adding one. Bigger voxels give fewer, steadier splats and reach the 300k cap later. Smaller voxels give finer detail but more noise and fill the cap sooner.

Others:

- `MAX_DEPTH` (4 m), `MIN_DEPTH`: depth range kept.
- `MAX_SPLATS` (300,000): when full, the oldest splats are recycled.
- `RENDER_SCALE` (1.0): resolution of the blend buffers for the **soft** look only. Lower is faster but blurrier. Dots and pixels always draw at full resolution.
- `COLOR_SIZE` (256): resolution of the camera image read back for colours. Higher gives each splat a more accurate colour.
- `CONTOUR_STRETCH` (2.2): how far contour splats stretch along image edges. 0 gives plain surface discs; 3–4 gives long brush strokes.
- `LOOKS` / `COLOURS` (just below `CONFIG`): the shape list and per-shape size. Raise a look's `size` to close the gaps between dots.
- `SPLAT_OVERLAP`: splat radius relative to sample spacing.
- `TORCH_RADIUS`, `MEMORY_SECONDS`, `STILL_CARVE_PER_CAPTURE`, `STILL_COLOR_TOL`: mode behaviour.
- `DEPTH_FLIP_Y` / `CAMERA_FLIP_Y`: if a particular device shows geometry or colours flipped top-to-bottom relative to the real world, toggle these.

## How it works

- **Session**: `immersive-ar` with `local`, `depth-sensing` (cpu-optimized) and `camera-access` required, `dom-overlay` optional. The XR loop is driven by hand. three.js renders into a render target that wraps the XR layer's framebuffer, using the view's projection and pose directly.
- **Capture** (throttled): the camera texture from `getCameraImage` is drawn into a ~256×144 framebuffer and read back for colours. A jittered grid over the view samples the CPU depth map (via `normDepthBufferFromNormView`). Each sample is unprojected with the inverse projection, scaled to the measured depth and moved into world space with the viewer pose. Two neighbouring depth samples give the surface's tangent directions, and the luminance gradient of the camera image gives the edge direction. Together they set each splat's two world-space axes.
- **Store**: typed arrays (position, colour, size/time/stability/seed) bound directly as instanced attributes. Changed indices are tracked in 2048-splat chunks and only those ranges are uploaded. Deduplication uses an open-addressing voxel hash in typed arrays, so there's no allocation in the frame loop.
- **Render**: instanced camera-facing quads with a Gaussian falloff, drawn with **weighted blended order-independent transparency** into two half-float targets (weighted colour, and summed −log(1−α) for exact revealage), then composited over the passthrough camera, or over black when the feed is off. No sorting. If the GPU can't render to half-float targets, it falls back to unsorted premultiplied blending.
