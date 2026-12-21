# app/ — demo server + camera-control UI

- `b16_app/server.py` — websocket JSON control server (`python -m b16_app.server`)
- `b16_app/mock_server.py` — GPU-free UI/protocol mock (`python -m b16_app.mock_server`)
- `static/index.html` — browser UI: prompt/image input, video display, key overlay

The browser tracks held keys with keydown/keyup and sends only the latest
desired action. The server continuously generates chunks after `start`,
sampling that input once at each chunk boundary (16 output frames = 1 second
of video), so control is per-chunk, not per-frame; there is no stale input
queue. Releasing all keys returns the next chunk to `idle`. Playback is 16 fps
after a one-chunk initial prebuffer and acknowledged chunk by chunk, so
generation does not run far ahead into a stale future. The key overlay shows
pressed keys immediately and flashes when the first frame of the applied
chunk is displayed. WASD and left/right arrows are always visible; R/F and
up/down arrows appear only after enabling `extra controls` in the Esc
settings. A top-left HUD shows playback fps, input-to-apply latency,
per-chunk generation time, and VRAM usage; the control reference appears as a
popup while the session prepares.

Env: `B16_DIT_DIR` (transformers checkpoint dir), `B16_AUX_DIR`
(kv_refiner/pixel_decoder safetensors), `B16_T5_ID`, `B16_VAE_ID`,
`B16_PORT` (8160), `B16_HOST` (127.0.0.1), `B16_STEPS` (4),
`B16_DEVICE` (cuda), `B16_PROFILE` (launcher default `demo-losa`; `demo`
selects the validated non-LoSA path), `B16_CHECKPOINT_ROOT` (checkpoint root
used by the launcher), `B16_IMAGE_PRESET` (precomputed custom image preset),
`B16_PRESET_DIR` (named preset directory, default `outputs/presets`, with packaged presets as fallback),
`B16_CAMERA_TURN_DEG` (keyboard turn speed in degrees per latent frame,
default `3.0`).
Serve with `PYTHONPATH=engine:app`, or use the reference demo launcher
`../scripts/run_interactive_server.sh` after following `../docs/INSTALL.md`.

For UI development without a GPU or checkpoints:

```sh
PYTHONPATH=engine:app python -m b16_app.mock_server
# then open http://localhost:8160/
```

## Image input and custom presets

Packaged starts are available as `preset:stonehenge` and `preset:greatwall`.
User presets in `B16_PRESET_DIR` or `outputs/presets` take
precedence over packaged files with the same name. These packaged `.pt.xz`
files are data artifacts, not Apache-2.0 project code; their licenses and
provenance are in `NOTICE`.

Browser image upload accepts common browser-decodable images (JPEG/PNG/WebP).
The input is converted to RGB, alpha is composited on white, center-cropped
to the 832×464 demo aspect ratio, and used as the first-frame conditioning.
A sharp, static, landscape image close to 832×464 works best. Runtime upload
transiently needs the Wan VAE beside the resident pipeline; on 16 GB cards it
may retry at half spatial resolution.

For a reproducible lower-memory start, encode the image and prompt before
the server starts. Preset encoding uses the Wan2.1 diffusers VAE in fp32 and
fails rather than silently using the half-resolution runtime fallback:

```bash
PYTHONPATH=engine:app .venv/bin/python -m b16_app.make_preset input.jpg \
    --prompt "a cinematic camera explores this place" \
    --output outputs/myscene.pt.xz --frames 512
B16_IMAGE_PRESET=outputs/myscene.pt.xz ./scripts/run_interactive_server.sh
# in the browser use prompt: preset:custom
# or place it in outputs/presets/myscene.pt.xz and use: preset:myscene
```

`--frames` is RGB frames at 16 fps: use `--frames 480` for 30 seconds or
`--frames 960` for 60 seconds. Long presets do not require a long VAE encode:
the black-frame conditioning converges bit-exactly and the steady tail is
repeated. An existing preset can be extended without the image or GPU:

```bash
PYTHONPATH=engine:app .venv/bin/python -m b16_app.make_preset \
    --extend outputs/presets/myscene.pt.xz \
    --output outputs/presets/myscene60.pt.xz --frames 960
```

## Writing prompts for presets

Write prompts long and specific — a full sentence to a short paragraph, not
a few words. Cover the scene type and setting, the important subject and
where it sits, lighting/time of day, style, and atmosphere. The prompt is
baked into the preset's text embedding at encode time and cannot be adjusted
at runtime, so iterate on the wording before encoding. State that the camera
is static unless keyboard input moves it: asking for autonomous camera
motion makes the world drift instead of idling until keys are pressed.

Example shape (adapt the subject to the image):

```text
A quiet hillside overlooking a stone garden at dusk, the central weathered
statue in sharp focus among low shrubs, soft warm side lighting with long
shadows, gentle atmospheric haze in the distance. The scene is completely
still; the camera does not move on its own and only responds to keyboard
input.
```

Subject choice matters as much as wording. Static scenes with ground,
occluders, and depth are easier than face-only portraits or flat
backgrounds. Flat-shaded 2D anime-style images tend to stay strikingly
stable because flat colors and line art hide latent error, while realistic
close-up faces soften or develop eye/outline artifacts from the first
chunk — that is a property of the model, not of the preset encoding.
