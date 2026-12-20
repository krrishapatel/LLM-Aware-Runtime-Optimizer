"""Quantize a PyTorch transformer, then measure whether it got faster.

Imports are plain and unguarded, so a broken module fails loudly on import.

`onnx_export` is not imported here, because onnx is an optional dependency.
Import it directly when you need it.
"""

__version__ = "0.2.0"

from . import analysis, benchmark
from .core import LLMOptimizer
from .packaging import SageMakerPackageBuilder
from .quantization import QuantizationPipeline
from .utils import OptimizationConfig, get_system_info, setup_logging, validate_environment

__all__ = [
    "LLMOptimizer",
    "OptimizationConfig",
    "QuantizationPipeline",
    "SageMakerPackageBuilder",
    "analysis",
    "benchmark",
    "get_system_info",
    "setup_logging",
    "validate_environment",
]
