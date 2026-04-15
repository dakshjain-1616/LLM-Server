"""Constants and defaults for neo-llm-server."""

from typing import Dict, Any

# Default ports
DEFAULT_VLLM_PORT = 8000
DEFAULT_OLLAMA_PORT = 11434

# Port ranges for auto-allocation
VLLM_PORT_RANGE = (8000, 8100)
OLLAMA_PORT_RANGE = (11434, 11534)

# GPU memory utilization defaults
DEFAULT_GPU_MEMORY_UTILIZATION = 0.90
MAX_GPU_MEMORY_UTILIZATION = 0.95
MIN_GPU_MEMORY_UTILIZATION = 0.50

# Context length defaults
DEFAULT_MAX_MODEL_LEN = 4096
MAX_MAX_MODEL_LEN = 131072

# Model presets with parameter counts (in billions) and recommended settings
MODEL_PRESETS: Dict[str, Dict[str, Any]] = {
    # Llama family
    "llama-3-8b": {
        "params": 8,
        "quantization": None,
        "tensor_parallel": 1,
        "context_length": 8192,
    },
    "llama-3-70b": {
        "params": 70,
        "quantization": "fp16",
        "tensor_parallel": 2,
        "context_length": 8192,
    },
    "llama-3.1-8b": {
        "params": 8,
        "quantization": None,
        "tensor_parallel": 1,
        "context_length": 131072,
    },
    "llama-3.1-70b": {
        "params": 70,
        "quantization": "fp16",
        "tensor_parallel": 2,
        "context_length": 131072,
    },
    "llama-3.1-405b": {
        "params": 405,
        "quantization": "fp8",
        "tensor_parallel": 8,
        "context_length": 131072,
    },
    # Mistral family
    "mistral-7b": {
        "params": 7,
        "quantization": None,
        "tensor_parallel": 1,
        "context_length": 32768,
    },
    "mistral-7b-instruct": {
        "params": 7,
        "quantization": None,
        "tensor_parallel": 1,
        "context_length": 32768,
    },
    "mixtral-8x7b": {
        "params": 47,
        "quantization": "fp16",
        "tensor_parallel": 2,
        "context_length": 32768,
    },
    "mixtral-8x22b": {
        "params": 141,
        "quantization": "fp8",
        "tensor_parallel": 4,
        "context_length": 65536,
    },
    # Qwen family
    "qwen-7b": {
        "params": 7,
        "quantization": None,
        "tensor_parallel": 1,
        "context_length": 32768,
    },
    "qwen-14b": {
        "params": 14,
        "quantization": None,
        "tensor_parallel": 1,
        "context_length": 32768,
    },
    "qwen-72b": {
        "params": 72,
        "quantization": "fp16",
        "tensor_parallel": 2,
        "context_length": 32768,
    },
    "qwen2-7b": {
        "params": 7,
        "quantization": None,
        "tensor_parallel": 1,
        "context_length": 131072,
    },
    "qwen2-72b": {
        "params": 72,
        "quantization": "fp16",
        "tensor_parallel": 2,
        "context_length": 131072,
    },
    # Phi family
    "phi-3-mini": {
        "params": 3.8,
        "quantization": None,
        "tensor_parallel": 1,
        "context_length": 128000,
    },
    "phi-3-small": {
        "params": 7,
        "quantization": None,
        "tensor_parallel": 1,
        "context_length": 128000,
    },
    "phi-3-medium": {
        "params": 14,
        "quantization": None,
        "tensor_parallel": 1,
        "context_length": 128000,
    },
    # Gemma family
    "gemma-2b": {
        "params": 2,
        "quantization": None,
        "tensor_parallel": 1,
        "context_length": 8192,
    },
    "gemma-7b": {
        "params": 7,
        "quantization": None,
        "tensor_parallel": 1,
        "context_length": 8192,
    },
    "gemma-2-9b": {
        "params": 9,
        "quantization": None,
        "tensor_parallel": 1,
        "context_length": 8192,
    },
    "gemma-2-27b": {
        "params": 27,
        "quantization": "fp16",
        "tensor_parallel": 1,
        "context_length": 8192,
    },
}

# Memory requirements per parameter (in GB) for different precisions
MEMORY_PER_PARAM = {
    "fp32": 4.0,
    "fp16": 2.0,
    "bf16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "int4": 0.5,
    "awq": 0.5,
    "gptq": 0.5,
}

# KV cache memory estimation (bytes per token per head)
KV_CACHE_BYTES_PER_TOKEN = 2 * 4

# Default timeouts
SERVER_START_TIMEOUT = 300
SERVER_STOP_TIMEOUT = 30

# Log file settings
MAX_LOG_SIZE_MB = 100
MAX_LOG_BACKUPS = 5

# PID file directory
PID_DIR = "/tmp/neo_llm_server"
