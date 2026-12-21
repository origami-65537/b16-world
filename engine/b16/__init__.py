"""b16 engine: interactive world-model inference for Blackwell 16GB GPUs.

Clean-room reimplementation of the FastFrames-style realtime pipeline.
"""

from .conditioning import KeyboardCamera, LiveCamera, Trajectory, image_condition, latent_count, text_context
from .dit import CausalVideoDiT, DiTConfig, KVCache
from .pipeline import Pipeline
from .pixel_decoder import PixelDecoder, StreamingDecoder
from .refiner import KVRefinementNetwork, KVRefiner

__all__ = ["CausalVideoDiT", "DiTConfig", "KVCache", "Pipeline",
           "KVRefinementNetwork", "KVRefiner", "PixelDecoder",
           "StreamingDecoder", "Trajectory", "LiveCamera", "KeyboardCamera",
           "text_context", "image_condition", "latent_count"]
