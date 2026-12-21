"""Engine-level constants for the LingBot-World-family pipeline.

Numbers below are the observable conditioning contract of the running
system (latent grid, chunk size, camera ray packaging, step schedule);
they are duplicated here rather than read from any vendored code.
"""

# --- output geometry --------------------------------------------------------
HEIGHT = 464                      # generated video height (pixels)
WIDTH = 832                       # generated video width (pixels)
LATENT_H = HEIGHT // 8            # 58
LATENT_W = WIDTH // 8             # 104
FRAME_TOKENS = (LATENT_H // 2) * (LATENT_W // 2)  # 29*52 = 1508 tokens/frame

# --- chunked generation -----------------------------------------------------
CHUNK = 4                         # latent frames denoised per step
SINK_FRAMES = 6                   # leading frames pinned in the KV cache
CACHE_FRAMES = 18                 # validated rolling-window length incl. sink
MAX_LATENTS = 1024                # upstream RoPE table length

# --- camera conditioning ----------------------------------------------------
# Intrinsics of the reference 480x832 stream (fx, fy, cx, cy), pixel units.
DEFAULT_INTRINSICS = (502.9116, 503.10812, 415.77786, 239.77779)

# --- text conditioning ------------------------------------------------------
TEXT_LEN = 512
