"""Smart Recycling Bin - vision & classification subsystem.

Public API for teammates (e.g. the backend):

    from smartbin_vision import build_pipeline, CallbackSink, ClassificationResult
"""

from .config import Config, load_config
from .output import CallbackSink, StdoutSink, TcpJsonSink
from .pipeline import VisionPipeline, build_pipeline
from .types import UNCERTAIN, ClassificationResult

__version__ = "0.3.0"

__all__ = [
    "CallbackSink",
    "ClassificationResult",
    "Config",
    "StdoutSink",
    "TcpJsonSink",
    "UNCERTAIN",
    "VisionPipeline",
    "build_pipeline",
    "load_config",
]
