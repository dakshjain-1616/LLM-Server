"""Server management module for vLLM and Ollama processes."""

import asyncio
import json
import logging
import os
import signal
import subprocess
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import psutil

from .config import OllamaConfig, ServerConfig, VLLMConfig
from .constants import DEFAULT_OLLAMA_PORT, DEFAULT_VLLM_PORT, PID_DIR, SERVER_START_TIMEOUT, SERVER_STOP_TIMEOUT
from .exceptions import PortConflictError, ServerNotFoundError, ServerStartError, ServerStopError

logger = logging.getLogger(__name__)


@dataclass
class ServerStatus:
    """Status of a running server."""
    model: str
    backend: str
    pid: Optional[int]
    port: int
    host: str
    status: str  # "running", "stopped", "error"
    uptime_seconds: Optional[float] = None
    memory_usage_mb: Optional[float] = None
    gpu_memory_mb: Optional[float] = None
    error_message: Optional[str] = None
    config: Optional[Dict[str, Any]] = None


class BaseServer(ABC):
    """Abstract base class for LLM servers."""

    def __init__(self, config: ServerConfig):
        self.config = config
        self.process: Optional[subprocess.Popen] = None
        self.pid_file: Optional[Path] = None
        self.log_file: Optional[Path] = None
        self._setup_pid_dir()

    def _setup_pid_dir(self) -> None:
        """Ensure PID directory exists."""
        Path(PID_DIR).mkdir(parents=True, exist_ok=True)

    def _get_pid_file_path(self) -> Path:
        """Get path to PID file for this server."""
        model_safe = self.config.model.replace("/", "_").replace(":", "_")
        return Path(PID_DIR) / f"{self.config.backend}_{model_safe}.pid"

    def _get_log_file_path(self) -> Path:
        """Get path to log file for this server."""
        model_safe = self.config.model.replace("/", "_").replace(":", "_")
        log_dir = Path(PID_DIR) / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        return log_dir / f"{self.config.backend}_{model_safe}.log"

    def _write_pid_file(self, pid: int) -> None:
        """Write PID to file."""
        pid_file = self._get_pid_file_path()
        with open(pid_file, "w") as f:
            json.dump({
                "pid": pid,
                "model": self.config.model,
                "backend": self.config.backend,
                "port": self._get_port(),
                "host": self._get_host(),
                "start_time": time.time(),
                "config": self.config.to_dict(),
            }, f)
        self.pid_file = pid_file

    def _read_pid_file(self) -> Optional[Dict[str, Any]]:
        """Read PID from file."""
        pid_file = self._get_pid_file_path()
        if pid_file.exists():
            try:
                with open(pid_file, "r") as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Failed to read PID file: {e}")
        return None

    def _remove_pid_file(self) -> None:
        """Remove PID file."""
        pid_file = self._get_pid_file_path()
        if pid_file.exists():
            try:
                pid_file.unlink()
            except Exception as e:
                logger.warning(f"Failed to remove PID file: {e}")

    def _is_port_in_use(self, port: int) -> bool:
        """Check if a port is in use."""
        import socket
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("0.0.0.0", port))
                return False
            except socket.error:
                return True

    def _find_free_port(self, start_port: int, end_port: int) -> int:
        """Find a free port in range."""
        for port in range(start_port, end_port + 1):
            if not self._is_port_in_use(port):
                return port
        raise PortConflictError(f"No free ports available in range {start_port}-{end_port}")

    @abstractmethod
    def _get_port(self) -> int:
        """Get the port this server uses."""
        pass

    @abstractmethod
    def _get_host(self) -> str:
        """Get the host this server binds to."""
        pass

    @abstractmethod
    def _build_command(self) -> List[str]:
        """Build the command to start the server."""
        pass

    @abstractmethod
    async def start(self, timeout: int = SERVER_START_TIMEOUT) -> None:
        """Start the server."""
        pass

    @abstractmethod
    async def stop(self, timeout: int = SERVER_STOP_TIMEOUT) -> None:
        """Stop the server."""
        pass

    @abstractmethod
    def get_status(self) -> ServerStatus:
        """Get current server status."""
        pass


class VLLMServer(BaseServer):
    """vLLM server implementation."""

    def __init__(self, config: ServerConfig):
        super().__init__(config)
        self.vllm_config = config.vllm_config
        if not self.vllm_config:
            raise ValueError("VLLMConfig required for VLLMServer")

    def _get_port(self) -> int:
        return self.vllm_config.port

    def _get_host(self) -> str:
        return self.vllm_config.host

    def _build_command(self) -> List[str]:
        """Build vLLM serve command."""
        cmd = ["python", "-m", "vllm.entrypoints.openai.api_server"]
        cmd.extend(self.vllm_config.to_cli_args())
        return cmd

    def _check_vllm_installed(self) -> bool:
        """Check if vLLM is installed."""
        try:
            subprocess.run(
                ["python", "-m", "vllm", "--help"],
                capture_output=True,
                timeout=5
            )
            return True
        except Exception:
            return False

    async def start(self, timeout: int = SERVER_START_TIMEOUT) -> None:
        """Start vLLM server."""
        if not self._check_vllm_installed():
            raise ServerStartError(
                "vLLM is not installed. Install with: pip install vllm"
            )

        # Check if already running
        pid_info = self._read_pid_file()
        if pid_info:
            pid = pid_info.get("pid")
            if pid and psutil.pid_exists(pid):
                logger.info(f"vLLM server already running (PID: {pid})")
                return

        # Check port availability
        if self._is_port_in_use(self.vllm_config.port):
            logger.warning(f"Port {self.vllm_config.port} is in use, finding alternative...")
            self.vllm_config.port = self._find_free_port(
                self.vllm_config.port + 1, self.vllm_config.port + 100
            )
            logger.info(f"Using alternative port: {self.vllm_config.port}")

        # Build command
        cmd = self._build_command()
        logger.info(f"Starting vLLM server: {' '.join(cmd)}")

        # Start process
        self.log_file = self._get_log_file_path()
        try:
            with open(self.log_file, "w") as log:
                self.process = subprocess.Popen(
                    cmd,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )

            self._write_pid_file(self.process.pid)

            # Wait for server to be ready
            start_time = time.time()
            while time.time() - start_time < timeout:
                if self.process.poll() is not None:
                    # Process exited
                    raise ServerStartError(
                        f"vLLM server exited with code {self.process.poll()}"
                    )

                # Check if port is open
                if not self._is_port_in_use(self.vllm_config.port):
                    logger.info(f"vLLM server started on port {self.vllm_config.port}")
                    return

                await asyncio.sleep(1)

            raise ServerStartError(f"vLLM server failed to start within {timeout} seconds")

        except Exception as e:
            self._cleanup()
            raise ServerStartError(f"Failed to start vLLM server: {e}")

    async def stop(self, timeout: int = SERVER_STOP_TIMEOUT) -> None:
        """Stop vLLM server."""
        pid_info = self._read_pid_file()

        if pid_info:
            pid = pid_info.get("pid")
            if pid and psutil.pid_exists(pid):
                try:
                    process = psutil.Process(pid)
                    process.terminate()

                    # Wait for graceful shutdown
                    try:
                        process.wait(timeout=timeout)
                    except psutil.TimeoutExpired:
                        logger.warning(f"Force killing vLLM server (PID: {pid})")
                        process.kill()
                        process.wait()

                    logger.info(f"vLLM server stopped (PID: {pid})")
                except Exception as e:
                    raise ServerStopError(f"Failed to stop vLLM server: {e}")

        self._cleanup()

    def _cleanup(self) -> None:
        """Clean up resources."""
        self._remove_pid_file()
        self.process = None

    def get_status(self) -> ServerStatus:
        """Get vLLM server status."""
        pid_info = self._read_pid_file()

        if not pid_info:
            return ServerStatus(
                model=self.config.model,
                backend="vllm",
                pid=None,
                port=self.vllm_config.port,
                host=self.vllm_config.host,
                status="stopped",
            )

        pid = pid_info.get("pid")
        start_time = pid_info.get("start_time")

        if pid and psutil.pid_exists(pid):
            process = psutil.Process(pid)
            uptime = time.time() - start_time if start_time else None
            memory_mb = process.memory_info().rss / (1024 * 1024)

            return ServerStatus(
                model=self.config.model,
                backend="vllm",
                pid=pid,
                port=pid_info.get("port", self.vllm_config.port),
                host=pid_info.get("host", self.vllm_config.host),
                status="running",
                uptime_seconds=uptime,
                memory_usage_mb=memory_mb,
                config=pid_info.get("config"),
            )
        else:
            return ServerStatus(
                model=self.config.model,
                backend="vllm",
                pid=pid,
                port=pid_info.get("port", self.vllm_config.port),
                host=pid_info.get("host", self.vllm_config.host),
                status="stopped",
                error_message="Process not found",
            )

    def get_logs(self, lines: int = 100) -> List[str]:
        """Get recent log lines."""
        log_file = self._get_log_file_path()
        if not log_file.exists():
            return []

        try:
            with open(log_file, "r") as f:
                all_lines = f.readlines()
                return all_lines[-lines:] if len(all_lines) > lines else all_lines
        except Exception as e:
            logger.warning(f"Failed to read logs: {e}")
            return []


class OllamaServer(BaseServer):
    """Ollama server implementation."""

    def __init__(self, config: ServerConfig):
        super().__init__(config)
        self.ollama_config = config.ollama_config
        if not self.ollama_config:
            raise ValueError("OllamaConfig required for OllamaServer")
        self._server_process: Optional[subprocess.Popen] = None

    def _get_port(self) -> int:
        return self.ollama_config.port

    def _get_host(self) -> str:
        return self.ollama_config.host

    def _check_ollama_installed(self) -> bool:
        """Check if Ollama is installed."""
        try:
            subprocess.run(
                ["which", "ollama"],
                capture_output=True,
                timeout=5
            )
            return True
        except Exception:
            return False

    def _is_ollama_running(self) -> bool:
        """Check if Ollama server is already running."""
        try:
            import urllib.request
            req = urllib.request.Request(
                f"http://{self.ollama_config.host}:{self.ollama_config.port}/api/tags",
                method="GET"
            )
            with urllib.request.urlopen(req, timeout=2) as response:
                return response.status == 200
        except Exception:
            return False

    async def start(self, timeout: int = SERVER_START_TIMEOUT) -> None:
        """Start Ollama server."""
        if not self._check_ollama_installed():
            raise ServerStartError(
                "Ollama is not installed. Install from: https://ollama.com"
            )

        # Check if already running
        if self._is_ollama_running():
            logger.info("Ollama server already running")
            self._write_pid_file(0)  # Mark as running
            return

        # Check port
        if self._is_port_in_use(self.ollama_config.port):
            logger.warning(f"Port {self.ollama_config.port} is in use, finding alternative...")
            self.ollama_config.port = self._find_free_port(
                self.ollama_config.port + 1, self.ollama_config.port + 100
            )

        # Set environment variables
        env = os.environ.copy()
        env.update(self.ollama_config.get_env_vars())

        # Start Ollama server
        cmd = ["ollama", "serve"]
        logger.info(f"Starting Ollama server: {' '.join(cmd)}")

        self.log_file = self._get_log_file_path()
        try:
            with open(self.log_file, "w") as log:
                self._server_process = subprocess.Popen(
                    cmd,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=env,
                    start_new_session=True,
                )

            # Wait for server to be ready
            start_time = time.time()
            while time.time() - start_time < timeout:
                if self._server_process.poll() is not None:
                    raise ServerStartError(
                        f"Ollama server exited with code {self._server_process.poll()}"
                    )

                if self._is_ollama_running():
                    logger.info(f"Ollama server started on port {self.ollama_config.port}")
                    self._write_pid_file(self._server_process.pid)
                    return

                await asyncio.sleep(1)

            raise ServerStartError(
                f"Ollama server failed to start within {timeout} seconds"
            )

        except Exception as e:
            self._cleanup()
            raise ServerStartError(f"Failed to start Ollama server: {e}")

    async def stop(self, timeout: int = SERVER_STOP_TIMEOUT) -> None:
        """Stop Ollama server."""
        pid_info = self._read_pid_file()

        if pid_info:
            pid = pid_info.get("pid")
            if pid and pid > 0 and psutil.pid_exists(pid):
                try:
                    process = psutil.Process(pid)
                    process.terminate()
                    try:
                        process.wait(timeout=timeout)
                    except psutil.TimeoutExpired:
                        process.kill()
                        process.wait()
                    logger.info(f"Ollama server stopped (PID: {pid})")
                except Exception as e:
                    logger.warning(f"Error stopping Ollama: {e}")

        self._cleanup()

    def _cleanup(self) -> None:
        """Clean up resources."""
        self._remove_pid_file()
        self._server_process = None

    def get_status(self) -> ServerStatus:
        """Get Ollama server status."""
        is_running = self._is_ollama_running()
        pid_info = self._read_pid_file()

        if is_running:
            pid = pid_info.get("pid") if pid_info else None
            return ServerStatus(
                model=self.config.model,
                backend="ollama",
                pid=pid,
                port=self.ollama_config.port,
                host=self.ollama_config.host,
                status="running",
                config=pid_info.get("config") if pid_info else None,
            )
        else:
            return ServerStatus(
                model=self.config.model,
                backend="ollama",
                pid=pid_info.get("pid") if pid_info else None,
                port=self.ollama_config.port,
                host=self.ollama_config.host,
                status="stopped",
            )

    def get_logs(self, lines: int = 100) -> List[str]:
        """Get recent log lines."""
        log_file = self._get_log_file_path()
        if not log_file.exists():
            return []

        try:
            with open(log_file, "r") as f:
                all_lines = f.readlines()
                return all_lines[-lines:] if len(all_lines) > lines else all_lines
        except Exception as e:
            logger.warning(f"Failed to read logs: {e}")
            return []


class ServerManager:
    """Manages multiple LLM servers."""

    def __init__(self):
        self.servers: Dict[str, BaseServer] = {}
        self._setup_pid_dir()

    def _setup_pid_dir(self) -> None:
        """Ensure PID directory exists."""
        Path(PID_DIR).mkdir(parents=True, exist_ok=True)

    def register_server(self, server: BaseServer) -> None:
        """Register a server instance."""
        key = f"{server.config.backend}:{server.config.model}"
        self.servers[key] = server

    def unregister_server(self, backend: str, model: str) -> None:
        """Unregister a server."""
        key = f"{backend}:{model}"
        if key in self.servers:
            del self.servers[key]

    async def start_server(self, config: ServerConfig, timeout: int = SERVER_START_TIMEOUT) -> None:
        """Start a server from configuration."""
        if config.backend == "vllm":
            server = VLLMServer(config)
        elif config.backend == "ollama":
            server = OllamaServer(config)
        else:
            raise ValueError(f"Unsupported backend: {config.backend}")

        self.register_server(server)
        await server.start(timeout)

    async def stop_server(self, backend: str, model: str, timeout: int = SERVER_STOP_TIMEOUT) -> None:
        """Stop a server."""
        key = f"{backend}:{model}"

        if key in self.servers:
            await self.servers[key].stop(timeout)
            self.unregister_server(backend, model)
        else:
            # Try to find and stop from PID file
            model_safe = model.replace("/", "_").replace(":", "_")
            pid_file = Path(PID_DIR) / f"{backend}_{model_safe}.pid"

            if pid_file.exists():
                try:
                    with open(pid_file, "r") as f:
                        pid_info = json.load(f)

                    pid = pid_info.get("pid")
                    if pid and psutil.pid_exists(pid):
                        process = psutil.Process(pid)
                        process.terminate()
                        try:
                            process.wait(timeout=timeout)
                        except psutil.TimeoutExpired:
                            process.kill()
                            process.wait()

                    pid_file.unlink()
                    logger.info(f"Stopped {backend} server for {model}")
                except Exception as e:
                    raise ServerStopError(f"Failed to stop server: {e}")
            else:
                raise ServerNotFoundError(f"No running server found for {backend}:{model}")

    def get_server_status(self, backend: str, model: str) -> ServerStatus:
        """Get status of a specific server."""
        key = f"{backend}:{model}"

        if key in self.servers:
            return self.servers[key].get_status()

        # Try to read from PID file
        model_safe = model.replace("/", "_").replace(":", "_")
        pid_file = Path(PID_DIR) / f"{backend}_{model_safe}.pid"

        if pid_file.exists():
            try:
                with open(pid_file, "r") as f:
                    pid_info = json.load(f)

                pid = pid_info.get("pid")
                if pid and psutil.pid_exists(pid):
                    process = psutil.Process(pid)
                    return ServerStatus(
                        model=model,
                        backend=backend,
                        pid=pid,
                        port=pid_info.get("port", 0),
                        host=pid_info.get("host", "0.0.0.0"),
                        status="running",
                        uptime_seconds=time.time() - pid_info.get("start_time", time.time()),
                        memory_usage_mb=process.memory_info().rss / (1024 * 1024),
                        config=pid_info.get("config"),
                    )
                else:
                    return ServerStatus(
                        model=model,
                        backend=backend,
                        pid=pid,
                        port=pid_info.get("port", 0),
                        host=pid_info.get("host", "0.0.0.0"),
                        status="stopped",
                        error_message="Process not found",
                    )
            except Exception as e:
                logger.warning(f"Error reading PID file: {e}")

        return ServerStatus(
            model=model,
            backend=backend,
            pid=None,
            port=DEFAULT_VLLM_PORT if backend == "vllm" else DEFAULT_OLLAMA_PORT,
            host="0.0.0.0",
            status="stopped",
        )

    def list_servers(self) -> List[ServerStatus]:
        """List all known servers."""
        statuses = []

        # Check registered servers
        for key, server in self.servers.items():
            statuses.append(server.get_status())

        # Check PID files for other servers
        pid_dir = Path(PID_DIR)
        if pid_dir.exists():
            for pid_file in pid_dir.glob("*.pid"):
                try:
                    with open(pid_file, "r") as f:
                        pid_info = json.load(f)

                    backend = pid_info.get("backend")
                    model = pid_info.get("model")

                    if backend and model:
                        key = f"{backend}:{model}"
                        if key not in self.servers:
                            statuses.append(self.get_server_status(backend, model))
                except Exception:
                    pass

        return statuses

    def get_logs(self, backend: str, model: str, lines: int = 100) -> List[str]:
        """Get logs for a server."""
        key = f"{backend}:{model}"

        if key in self.servers:
            return self.servers[key].get_logs(lines)

        # Try to read directly from log file
        model_safe = model.replace("/", "_").replace(":", "_")
        log_file = Path(PID_DIR) / "logs" / f"{backend}_{model_safe}.log"

        if log_file.exists():
            try:
                with open(log_file, "r") as f:
                    all_lines = f.readlines()
                    return all_lines[-lines:] if len(all_lines) > lines else all_lines
            except Exception as e:
                logger.warning(f"Failed to read logs: {e}")

        return []
