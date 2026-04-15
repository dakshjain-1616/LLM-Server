"""Hardware detection module for GPU and system resources."""

import logging
import os
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any

import psutil

logger = logging.getLogger(__name__)


@dataclass
class GPUInfo:
    """Information about a GPU device."""
    index: int
    name: str
    total_memory_gb: float
    free_memory_gb: float
    used_memory_gb: float
    compute_capability: str
    uuid: str
    pci_bus_id: str
    temperature: Optional[float] = None
    utilization: Optional[float] = None
    power_draw: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "index": self.index,
            "name": self.name,
            "total_memory_gb": self.total_memory_gb,
            "free_memory_gb": self.free_memory_gb,
            "used_memory_gb": self.used_memory_gb,
            "compute_capability": self.compute_capability,
            "uuid": self.uuid,
            "pci_bus_id": self.pci_bus_id,
            "temperature": self.temperature,
            "utilization": self.utilization,
            "power_draw": self.power_draw,
        }


@dataclass
class HardwareInfo:
    """Complete hardware information."""
    cpu_count: int
    cpu_freq_mhz: Optional[float]
    total_ram_gb: float
    available_ram_gb: float
    gpu_count: int
    gpus: List[GPUInfo] = field(default_factory=list)
    cuda_available: bool = False
    cuda_version: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "cpu_count": self.cpu_count,
            "cpu_freq_mhz": self.cpu_freq_mhz,
            "total_ram_gb": self.total_ram_gb,
            "available_ram_gb": self.available_ram_gb,
            "gpu_count": self.gpu_count,
            "gpus": [gpu.to_dict() for gpu in self.gpus],
            "cuda_available": self.cuda_available,
            "cuda_version": self.cuda_version,
        }

    @property
    def total_gpu_memory_gb(self) -> float:
        """Get total GPU memory across all devices."""
        return sum(gpu.total_memory_gb for gpu in self.gpus)

    @property
    def total_free_gpu_memory_gb(self) -> float:
        """Get total free GPU memory across all devices."""
        return sum(gpu.free_memory_gb for gpu in self.gpus)

    @property
    def max_tensor_parallel_size(self) -> int:
        """Get maximum tensor parallel size based on GPU count."""
        return max(1, len(self.gpus))


class HardwareDetector:
    """Detects hardware resources including GPUs and system memory."""

    def __init__(self):
        self._nvml_initialized = False
        self._pynvml = None

    def _init_nvml(self) -> bool:
        """Initialize NVML for GPU detection."""
        if self._nvml_initialized:
            return True

        try:
            import pynvml
            self._pynvml = pynvml
            pynvml.nvmlInit()
            self._nvml_initialized = True
            logger.debug("NVML initialized successfully")
            return True
        except ImportError:
            logger.warning("pynvml not available, GPU detection disabled")
            return False
        except Exception as e:
            logger.warning(f"Failed to initialize NVML: {e}")
            return False

    def _shutdown_nvml(self) -> None:
        """Shutdown NVML."""
        if self._nvml_initialized and self._pynvml:
            try:
                self._pynvml.nvmlShutdown()
                self._nvml_initialized = False
            except Exception as e:
                logger.debug(f"Error shutting down NVML: {e}")

    def detect_gpus(self) -> List[GPUInfo]:
        """Detect all available GPUs using NVML."""
        gpus = []

        if not self._init_nvml():
            return gpus

        try:
            device_count = self._pynvml.nvmlDeviceGetCount()
            logger.info(f"Detected {device_count} GPU(s)")

            for i in range(device_count):
                try:
                    handle = self._pynvml.nvmlDeviceGetHandleByIndex(i)

                    # Get basic info
                    name = self._pynvml.nvmlDeviceGetName(handle)
                    if isinstance(name, bytes):
                        name = name.decode('utf-8')

                    # Memory info
                    mem_info = self._pynvml.nvmlDeviceGetMemoryInfo(handle)
                    total_gb = mem_info.total / (1024 ** 3)
                    free_gb = mem_info.free / (1024 ** 3)
                    used_gb = mem_info.used / (1024 ** 3)

                    # Compute capability
                    try:
                        major, minor = self._pynvml.nvmlDeviceGetCudaComputeCapability(handle)
                        compute_capability = f"{major}.{minor}"
                    except Exception:
                        compute_capability = "unknown"

                    # UUID and PCI info
                    uuid = self._pynvml.nvmlDeviceGetUUID(handle)
                    if isinstance(uuid, bytes):
                        uuid = uuid.decode('utf-8')

                    pci_info = self._pynvml.nvmlDeviceGetPciInfo(handle)
                    pci_bus_id = pci_info.busId if hasattr(pci_info, 'busId') else str(i)
                    if isinstance(pci_bus_id, bytes):
                        pci_bus_id = pci_bus_id.decode('utf-8')

                    # Optional: Temperature
                    temperature = None
                    try:
                        temp = self._pynvml.nvmlDeviceGetTemperature(
                            handle, self._pynvml.NVML_TEMPERATURE_GPU
                        )
                        temperature = float(temp)
                    except Exception:
                        pass

                    # Optional: Utilization
                    utilization = None
                    try:
                        util = self._pynvml.nvmlDeviceGetUtilizationRates(handle)
                        utilization = float(util.gpu)
                    except Exception:
                        pass

                    # Optional: Power draw
                    power_draw = None
                    try:
                        power = self._pynvml.nvmlDeviceGetPowerUsage(handle)
                        power_draw = float(power) / 1000.0
                    except Exception:
                        pass

                    gpu_info = GPUInfo(
                        index=i,
                        name=name,
                        total_memory_gb=total_gb,
                        free_memory_gb=free_gb,
                        used_memory_gb=used_gb,
                        compute_capability=compute_capability,
                        uuid=uuid,
                        pci_bus_id=pci_bus_id,
                        temperature=temperature,
                        utilization=utilization,
                        power_draw=power_draw,
                    )
                    gpus.append(gpu_info)
                    logger.info(
                        f"GPU {i}: {name} ({total_gb:.1f} GB total, {free_gb:.1f} GB free)"
                    )

                except Exception as e:
                    logger.warning(f"Failed to get info for GPU {i}: {e}")

        except Exception as e:
            logger.error(f"Error detecting GPUs: {e}")

        return gpus

    def detect_cuda(self) -> tuple[bool, Optional[str]]:
        """Detect CUDA availability and version."""
        cuda_available = False
        cuda_version = None

        # Check for CUDA via environment
        cuda_path = os.environ.get('CUDA_PATH') or os.environ.get('CUDA_HOME')
        if cuda_path and os.path.exists(cuda_path):
            cuda_available = True

        # Try to get version from nvcc
        try:
            import subprocess
            result = subprocess.run(
                ['nvcc', '--version'],
                capture_output=True,
                text=True,
                timeout=5
            )
            if result.returncode == 0:
                cuda_available = True
                # Parse version from output
                for line in result.stdout.split('\n'):
                    if 'release' in line.lower():
                        parts = line.split()
                        for i, part in enumerate(parts):
                            if part == 'release':
                                cuda_version = parts[i + 1].rstrip(',')
                                break
                        break
        except Exception:
            pass

        # Check via torch if available
        if not cuda_available:
            try:
                import torch
                if torch.cuda.is_available():
                    cuda_available = True
                    cuda_version = torch.version.cuda
            except ImportError:
                pass

        return cuda_available, cuda_version

    def detect_system_memory(self) -> tuple[float, float]:
        """Detect system RAM."""
        mem = psutil.virtual_memory()
        total_gb = mem.total / (1024 ** 3)
        available_gb = mem.available / (1024 ** 3)
        return total_gb, available_gb

    def detect_cpu(self) -> tuple[int, Optional[float]]:
        """Detect CPU information."""
        cpu_count = os.cpu_count() or psutil.cpu_count()

        cpu_freq = None
        try:
            freq = psutil.cpu_freq()
            if freq:
                cpu_freq = freq.current
        except Exception:
            pass

        return cpu_count, cpu_freq

    def detect_all(self) -> HardwareInfo:
        """Detect all hardware information."""
        logger.info("Starting hardware detection...")

        # Detect GPUs
        gpus = self.detect_gpus()

        # Detect CUDA
        cuda_available, cuda_version = self.detect_cuda()

        # Detect system memory
        total_ram, available_ram = self.detect_system_memory()

        # Detect CPU
        cpu_count, cpu_freq = self.detect_cpu()

        hardware_info = HardwareInfo(
            cpu_count=cpu_count or 0,
            cpu_freq_mhz=cpu_freq,
            total_ram_gb=total_ram,
            available_ram_gb=available_ram,
            gpu_count=len(gpus),
            gpus=gpus,
            cuda_available=cuda_available,
            cuda_version=cuda_version,
        )

        logger.info(
            f"Hardware detection complete: {hardware_info.cpu_count} CPUs, "
            f"{hardware_info.gpu_count} GPUs, {hardware_info.total_ram_gb:.1f} GB RAM"
        )

        return hardware_info

    def get_recommended_tensor_parallel(self, model_params_b: float) -> int:
        """Get recommended tensor parallel size based on model size and available GPUs."""
        hardware = self.detect_all()

        if hardware.gpu_count <= 1:
            return 1

        # Estimate memory needed
        # Rough estimate: params * 2 bytes (fp16) + overhead
        estimated_memory_gb = model_params_b * 2.5

        # Check if single GPU can handle it
        if hardware.gpus:
            max_gpu_memory = max(gpu.total_memory_gb for gpu in hardware.gpus)
            if estimated_memory_gb < max_gpu_memory * 0.8:
                return 1

        # Calculate needed parallelism
        total_gpu_memory = hardware.total_gpu_memory_gb
        if estimated_memory_gb > total_gpu_memory * 0.8:
            # Not enough memory even with all GPUs
            logger.warning(
                f"Model may not fit in available GPU memory. "
                f"Estimated: {estimated_memory_gb:.1f} GB, "
                f"Available: {total_gpu_memory:.1f} GB"
            )
            return hardware.gpu_count

        # Use minimum GPUs needed
        gpus_needed = 1
        current_memory = 0
        for gpu in sorted(hardware.gpus, key=lambda g: g.total_memory_gb, reverse=True):
            current_memory += gpu.total_memory_gb
            if current_memory >= estimated_memory_gb * 1.2:  # 20% buffer
                break
            gpus_needed += 1

        return min(gpus_needed, hardware.gpu_count)


def get_hardware_detector() -> HardwareDetector:
    """Get a hardware detector instance."""
    return HardwareDetector()


def detect_hardware() -> HardwareInfo:
    """Convenience function to detect all hardware."""
    detector = HardwareDetector()
    return detector.detect_all()
