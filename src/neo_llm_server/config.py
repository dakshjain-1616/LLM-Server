"""Configuration generation module for optimal vLLM and Ollama settings."""

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, Field, field_validator

from .constants import (
    DEFAULT_GPU_MEMORY_UTILIZATION,
    DEFAULT_MAX_MODEL_LEN,
    DEFAULT_OLLAMA_PORT,
    DEFAULT_VLLM_PORT,
    MAX_GPU_MEMORY_UTILIZATION,
    MAX_MAX_MODEL_LEN,
    MEMORY_PER_PARAM,
    MIN_GPU_MEMORY_UTILIZATION,
    MODEL_PRESETS,
)
from .hardware import GPUInfo, HardwareInfo

logger = logging.getLogger(__name__)


class VLLMConfig(BaseModel):
    """Configuration for vLLM server."""
    model: str
    tensor_parallel_size: int = Field(default=1, ge=1)
    gpu_memory_utilization: float = Field(default=0.90, ge=0.1, le=0.99)
    max_model_len: Optional[int] = Field(default=None, ge=1)
    quantization: Optional[str] = Field(default=None)
    dtype: str = Field(default="auto")
    port: int = Field(default=DEFAULT_VLLM_PORT, ge=1024, le=65535)
    host: str = Field(default="0.0.0.0")
    api_key: Optional[str] = Field(default=None)
    served_model_name: Optional[str] = Field(default=None)
    chat_template: Optional[str] = Field(default=None)
    enable_prefix_caching: bool = Field(default=True)
    enable_chunked_prefill: bool = Field(default=True)
    max_num_seqs: Optional[int] = Field(default=None, ge=1)
    max_num_batched_tokens: Optional[int] = Field(default=None, ge=1)
    trust_remote_code: bool = Field(default=False)
    download_dir: Optional[str] = Field(default=None)
    load_format: str = Field(default="auto")
    extra_args: Dict[str, Any] = Field(default_factory=dict)

    def to_cli_args(self) -> List[str]:
        """Convert configuration to vLLM CLI arguments."""
        args = ["--model", self.model]
        args.extend(["--tensor-parallel-size", str(self.tensor_parallel_size)])
        args.extend(["--gpu-memory-utilization", str(self.gpu_memory_utilization)])
        args.extend(["--port", str(self.port)])
        args.extend(["--host", self.host])
        args.extend(["--dtype", self.dtype])

        if self.max_model_len:
            args.extend(["--max-model-len", str(self.max_model_len)])

        if self.quantization:
            args.extend(["--quantization", self.quantization])

        if self.served_model_name:
            args.extend(["--served-model-name", self.served_model_name])

        if self.chat_template:
            args.extend(["--chat-template", self.chat_template])

        if self.enable_prefix_caching:
            args.append("--enable-prefix-caching")

        if self.enable_chunked_prefill:
            args.append("--enable-chunked-prefill")

        if self.max_num_seqs:
            args.extend(["--max-num-seqs", str(self.max_num_seqs)])

        if self.max_num_batched_tokens:
            args.extend(["--max-num-batched-tokens", str(self.max_num_batched_tokens)])

        if self.trust_remote_code:
            args.append("--trust-remote-code")

        if self.download_dir:
            args.extend(["--download-dir", self.download_dir])

        if self.load_format != "auto":
            args.extend(["--load-format", self.load_format])

        if self.api_key:
            args.extend(["--api-key", self.api_key])

        # Add extra args
        for key, value in self.extra_args.items():
            arg_name = f"--{key.replace('_', '-')}"
            if isinstance(value, bool):
                if value:
                    args.append(arg_name)
            else:
                args.extend([arg_name, str(value)])

        return args


class OllamaConfig(BaseModel):
    """Configuration for Ollama server."""
    model: str
    port: int = Field(default=DEFAULT_OLLAMA_PORT, ge=1024, le=65535)
    host: str = Field(default="0.0.0.0")
    num_parallel: int = Field(default=1, ge=1)
    max_loaded_models: int = Field(default=1, ge=1)
    max_queue: int = Field(default=512, ge=1)
    num_gpu: Optional[int] = Field(default=None, ge=0)
    gpu_layers: Optional[int] = Field(default=None, ge=0)
    context_length: Optional[int] = Field(default=None, ge=1)
    extra_env: Dict[str, str] = Field(default_factory=dict)

    def get_env_vars(self) -> Dict[str, str]:
        """Get environment variables for Ollama."""
        env = {
            "OLLAMA_HOST": f"{self.host}:{self.port}",
            "OLLAMA_NUM_PARALLEL": str(self.num_parallel),
            "OLLAMA_MAX_LOADED_MODELS": str(self.max_loaded_models),
            "OLLAMA_MAX_QUEUE": str(self.max_queue),
        }

        if self.num_gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(self.num_gpu))

        if self.gpu_layers is not None:
            env["OLLAMA_GPU_LAYERS"] = str(self.gpu_layers)

        if self.context_length:
            env["OLLAMA_CONTEXT_LENGTH"] = str(self.context_length)

        # Merge extra env vars
        env.update(self.extra_env)

        return env


class ServerConfig(BaseModel):
    """Complete server configuration."""
    backend: str = Field(default="vllm", pattern="^(vllm|ollama)$")
    model: str
    vllm_config: Optional[VLLMConfig] = Field(default=None)
    ollama_config: Optional[OllamaConfig] = Field(default=None)
    hardware_info: Optional[Dict[str, Any]] = Field(default=None)
    estimated_memory_gb: float = Field(default=0.0)
    recommended_quantization: Optional[str] = Field(default=None)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "backend": self.backend,
            "model": self.model,
            "vllm_config": self.vllm_config.model_dump() if self.vllm_config else None,
            "ollama_config": self.ollama_config.model_dump() if self.ollama_config else None,
            "hardware_info": self.hardware_info,
            "estimated_memory_gb": self.estimated_memory_gb,
            "recommended_quantization": self.recommended_quantization,
        }


class ConfigGenerator:
    """Generates optimal configuration based on hardware and model."""

    def __init__(self, hardware_info: HardwareInfo):
        self.hardware = hardware_info
        self.logger = logging.getLogger(__name__)

    def _estimate_model_params(self, model_name: str) -> float:
        """Estimate parameter count from model name."""
        # Check presets first
        model_key = self._normalize_model_name(model_name)
        if model_key in MODEL_PRESETS:
            return MODEL_PRESETS[model_key]["params"]

        # Try to extract from name
        patterns = [
            r'(\d+\.?\d*)b',
            r'(\d+\.?\d*)B',
        ]

        for pattern in patterns:
            match = re.search(pattern, model_name.lower())
            if match:
                try:
                    return float(match.group(1))
                except ValueError:
                    continue

        # Default assumption
        self.logger.warning(f"Could not determine parameter count for {model_name}, assuming 7B")
        return 7.0

    def _normalize_model_name(self, model_name: str) -> str:
        """Normalize model name for preset lookup."""
        # Remove organization prefix
        name = model_name.split('/')[-1] if '/' in model_name else model_name
        # Convert to lowercase and remove common suffixes
        name = name.lower()
        name = name.replace('-instruct', '')
        name = name.replace('-chat', '')
        name = name.replace('-base', '')
        return name

    def _get_preset_config(self, model_name: str) -> Optional[Dict[str, Any]]:
        """Get preset configuration for a model."""
        model_key = self._normalize_model_name(model_name)
        return MODEL_PRESETS.get(model_key)

    def _estimate_memory_requirement(
        self,
        params_b: float,
        quantization: Optional[str],
        context_length: int,
        batch_size: int = 1
    ) -> float:
        """Estimate memory requirement in GB."""
        # Base memory for model weights
        precision = quantization if quantization else "fp16"
        bytes_per_param = MEMORY_PER_PARAM.get(precision, 2.0)
        model_memory_gb = params_b * bytes_per_param

        # KV cache memory (rough estimate)
        kv_cache_per_token = 2 * 32 * 128 * 2 / (1024 ** 3)
        kv_cache_gb = kv_cache_per_token * context_length * batch_size

        # Activation memory (rough estimate)
        activation_gb = params_b * 0.1

        # Overhead
        overhead_gb = 2.0

        total_gb = model_memory_gb + kv_cache_gb + activation_gb + overhead_gb
        return total_gb

    def _calculate_optimal_tensor_parallel(self, memory_required_gb: float) -> int:
        """Calculate optimal tensor parallel size."""
        if self.hardware.gpu_count <= 1:
            return 1

        # Get memory per GPU
        gpu_memories = [gpu.total_memory_gb for gpu in self.hardware.gpus]
        max_single_gpu = max(gpu_memories)

        # If fits on single GPU, no parallelism needed
        if memory_required_gb < max_single_gpu * DEFAULT_GPU_MEMORY_UTILIZATION:
            return 1

        # Calculate how many GPUs needed
        total_gpu_memory = sum(gpu_memories)
        if memory_required_gb > total_gpu_memory * DEFAULT_GPU_MEMORY_UTILIZATION:
            self.logger.warning(
                f"Model may not fit in available GPU memory. "
                f"Required: {memory_required_gb:.1f} GB, "
                f"Available: {total_gpu_memory:.1f} GB"
            )
            return self.hardware.gpu_count

        # Use minimum GPUs needed (prefer fewer GPUs for efficiency)
        sorted_gpus = sorted(gpu_memories, reverse=True)
        cumulative_memory = 0
        gpus_needed = 0

        for mem in sorted_gpus:
            cumulative_memory += mem
            gpus_needed += 1
            if cumulative_memory * DEFAULT_GPU_MEMORY_UTILIZATION >= memory_required_gb:
                break

        return gpus_needed

    def _recommend_quantization(
        self,
        params_b: float,
        available_memory_gb: float,
        preferred: Optional[str] = None
    ) -> Optional[str]:
        """Recommend quantization based on model size and available memory."""
        if preferred:
            return preferred

        # Calculate memory needed for fp16
        fp16_memory = params_b * MEMORY_PER_PARAM["fp16"]

        if fp16_memory < available_memory_gb * DEFAULT_GPU_MEMORY_UTILIZATION:
            return None

        # Try progressively more aggressive quantization
        if fp16_memory < available_memory_gb * MAX_GPU_MEMORY_UTILIZATION:
            return None

        # Try fp8
        fp8_memory = params_b * MEMORY_PER_PARAM["fp8"]
        if fp8_memory < available_memory_gb * DEFAULT_GPU_MEMORY_UTILIZATION:
            return "fp8"

        # Try int8
        int8_memory = params_b * MEMORY_PER_PARAM["int8"]
        if int8_memory < available_memory_gb * DEFAULT_GPU_MEMORY_UTILIZATION:
            return "int8"

        # Try int4/awq/gptq
        int4_memory = params_b * MEMORY_PER_PARAM["int4"]
        if int4_memory < available_memory_gb * DEFAULT_GPU_MEMORY_UTILIZATION:
            return "awq"

        return "awq"

    def _calculate_max_model_len(
        self,
        params_b: float,
        quantization: Optional[str],
        available_memory_gb: float,
        tensor_parallel: int,
        preset_context: Optional[int] = None
    ) -> int:
        """Calculate maximum model length based on available memory."""
        if preset_context:
            # Check if we can support the preset context
            memory_with_preset = self._estimate_memory_requirement(
                params_b, quantization, preset_context
            )
            if memory_with_preset < available_memory_gb * DEFAULT_GPU_MEMORY_UTILIZATION:
                return preset_context

        # Start with default and increase if possible
        max_len = DEFAULT_MAX_MODEL_LEN

        # Try to find optimal length
        for test_len in [8192, 16384, 32768, 65536, 131072]:
            memory_needed = self._estimate_memory_requirement(
                params_b, quantization, test_len
            )
            if memory_needed < available_memory_gb * DEFAULT_GPU_MEMORY_UTILIZATION:
                max_len = test_len
            else:
                break

        return min(max_len, MAX_MAX_MODEL_LEN)

    def generate_vllm_config(
        self,
        model: str,
        port: int = DEFAULT_VLLM_PORT,
        quantization: Optional[str] = None,
        max_model_len: Optional[int] = None,
        tensor_parallel: Optional[int] = None,
        gpu_memory_utilization: Optional[float] = None,
        extra_args: Optional[Dict[str, Any]] = None,
    ) -> VLLMConfig:
        """Generate optimal vLLM configuration."""
        self.logger.info(f"Generating vLLM config for {model}")

        # Get model info
        params_b = self._estimate_model_params(model)
        preset = self._get_preset_config(model)

        # Get available memory
        if self.hardware.gpus:
            available_memory = max(gpu.total_memory_gb for gpu in self.hardware.gpus)
        else:
            available_memory = self.hardware.total_ram_gb
            self.logger.warning("No GPUs detected, using system RAM")

        # Determine quantization
        rec_quantization = self._recommend_quantization(
            params_b, available_memory, quantization
        )

        # Determine tensor parallel
        if tensor_parallel is not None:
            tp_size = tensor_parallel
        elif preset and preset.get("tensor_parallel"):
            tp_size = preset["tensor_parallel"]
        else:
            memory_needed = self._estimate_memory_requirement(
                params_b, rec_quantization, DEFAULT_MAX_MODEL_LEN
            )
            tp_size = self._calculate_optimal_tensor_parallel(memory_needed)

        # Adjust available memory for tensor parallel
        if tp_size > 1 and self.hardware.gpus:
            available_memory = sum(
                gpu.total_memory_gb for gpu in self.hardware.gpus[:tp_size]
            )

        # Determine max model length
        if max_model_len is not None:
            max_len = max_model_len
        elif preset and preset.get("context_length"):
            max_len = self._calculate_max_model_len(
                params_b,
                rec_quantization,
                available_memory / max(1, tp_size),
                tp_size,
                preset["context_length"]
            )
        else:
            max_len = self._calculate_max_model_len(
                params_b,
                rec_quantization,
                available_memory / max(1, tp_size),
                tp_size,
            )

        # Determine GPU memory utilization
        if gpu_memory_utilization is not None:
            gpu_mem_util = max(
                MIN_GPU_MEMORY_UTILIZATION,
                min(MAX_GPU_MEMORY_UTILIZATION, gpu_memory_utilization)
            )
        else:
            gpu_mem_util = DEFAULT_GPU_MEMORY_UTILIZATION

        config = VLLMConfig(
            model=model,
            tensor_parallel_size=tp_size,
            gpu_memory_utilization=gpu_mem_util,
            max_model_len=max_len,
            quantization=rec_quantization,
            port=port,
            extra_args=extra_args or {},
        )

        self.logger.info(
            f"Generated vLLM config: TP={tp_size}, quant={rec_quantization}, "
            f"max_len={max_len}, gpu_util={gpu_mem_util:.2f}"
        )

        return config

    def generate_ollama_config(
        self,
        model: str,
        port: int = DEFAULT_OLLAMA_PORT,
        context_length: Optional[int] = None,
        num_gpu: Optional[int] = None,
        extra_env: Optional[Dict[str, str]] = None,
    ) -> OllamaConfig:
        """Generate optimal Ollama configuration."""
        self.logger.info(f"Generating Ollama config for {model}")

        # Get model info
        params_b = self._estimate_model_params(model)
        preset = self._get_preset_config(model)

        # Determine context length
        if context_length is not None:
            ctx_len = context_length
        elif preset and preset.get("context_length"):
            ctx_len = preset["context_length"]
        else:
            ctx_len = DEFAULT_MAX_MODEL_LEN

        # Determine GPU settings
        if num_gpu is not None:
            ngpu = num_gpu
        elif self.hardware.gpu_count > 0:
            ngpu = self.hardware.gpu_count
        else:
            ngpu = 0

        config = OllamaConfig(
            model=model,
            port=port,
            context_length=ctx_len,
            num_gpu=ngpu if ngpu > 0 else None,
            extra_env=extra_env or {},
        )

        self.logger.info(
            f"Generated Ollama config: port={port}, ctx_len={ctx_len}, num_gpu={ngpu}"
        )

        return config

    def generate_config(
        self,
        model: str,
        backend: str = "vllm",
        port: Optional[int] = None,
        quantization: Optional[str] = None,
        max_model_len: Optional[int] = None,
        tensor_parallel: Optional[int] = None,
        **kwargs
    ) -> ServerConfig:
        """Generate complete server configuration."""
        backend = backend.lower()

        if backend == "vllm":
            vllm_config = self.generate_vllm_config(
                model=model,
                port=port or DEFAULT_VLLM_PORT,
                quantization=quantization,
                max_model_len=max_model_len,
                tensor_parallel=tensor_parallel,
                extra_args=kwargs.get("extra_args"),
            )
            ollama_config = None
            estimated_memory = self._estimate_memory_requirement(
                self._estimate_model_params(model),
                vllm_config.quantization,
                vllm_config.max_model_len or DEFAULT_MAX_MODEL_LEN,
            )
            rec_quant = vllm_config.quantization
        elif backend == "ollama":
            ollama_config = self.generate_ollama_config(
                model=model,
                port=port or DEFAULT_OLLAMA_PORT,
                context_length=max_model_len,
                num_gpu=tensor_parallel,
                extra_env=kwargs.get("extra_env"),
            )
            vllm_config = None
            estimated_memory = self._estimate_memory_requirement(
                self._estimate_model_params(model),
                None,
                ollama_config.context_length or DEFAULT_MAX_MODEL_LEN,
            )
            rec_quant = None
        else:
            raise ValueError(f"Unsupported backend: {backend}")

        return ServerConfig(
            backend=backend,
            model=model,
            vllm_config=vllm_config,
            ollama_config=ollama_config,
            hardware_info=self.hardware.to_dict(),
            estimated_memory_gb=estimated_memory,
            recommended_quantization=rec_quant,
        )
