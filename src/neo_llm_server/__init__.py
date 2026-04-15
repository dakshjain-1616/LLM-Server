"""Neo LLM Server - Zero-config, self-optimizing launcher for vLLM and Ollama."""

__version__ = "0.1.0"
__author__ = "Neo LLM Server Team"
__license__ = "MIT"

from .hardware import HardwareDetector, GPUInfo, HardwareInfo
from .config import ConfigGenerator, ServerConfig, VLLMConfig, OllamaConfig
from .server import VLLMServer, OllamaServer, ServerManager
from .cli import main

__all__ = [
    "__version__",
    "HardwareDetector",
    "GPUInfo",
    "HardwareInfo",
    "ConfigGenerator",
    "ServerConfig",
    "VLLMConfig",
    "OllamaConfig",
    "VLLMServer",
    "OllamaServer",
    "ServerManager",
    "main",
]
