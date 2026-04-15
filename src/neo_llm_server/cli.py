"""Command-line interface for neo-llm-server."""

import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Optional

import click
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .config import ConfigGenerator, ServerConfig
from .constants import DEFAULT_OLLAMA_PORT, DEFAULT_VLLM_PORT
from .exceptions import NeoLLMServerError
from .hardware import detect_hardware
from .server import ServerManager

console = Console()


def setup_logging(verbose: bool = False) -> None:
    """Setup logging configuration."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler(sys.stderr)],
    )


@click.group()
@click.option("--verbose", "-v", is_flag=True, help="Enable verbose output")
@click.pass_context
def cli(ctx: click.Context, verbose: bool) -> None:
    """Neo LLM Server - Zero-config, self-optimizing launcher for vLLM and Ollama."""
    setup_logging(verbose)
    ctx.ensure_object(dict)
    ctx.obj["verbose"] = verbose


@cli.command()
@click.argument("model")
@click.option("--backend", "-b", type=click.Choice(["vllm", "ollama"]), default="vllm",
              help="Backend to use (vllm or ollama)")
@click.option("--port", "-p", type=int, default=None,
              help="Port to run the server on")
@click.option("--quantization", "-q", type=str, default=None,
              help="Quantization method (awq, gptq, fp8, int8, int4)")
@click.option("--max-model-len", "-l", type=int, default=None,
              help="Maximum model context length")
@click.option("--tensor-parallel", "-tp", type=int, default=None,
              help="Tensor parallel size")
@click.option("--gpu-memory-utilization", "-g", type=float, default=None,
              help="GPU memory utilization (0.0-1.0)")
@click.option("--dry-run", is_flag=True,
              help="Show configuration without starting server")
@click.option("--api-key", type=str, default=None,
              help="API key for authentication (vLLM only)")
@click.pass_context
def start(
    ctx: click.Context,
    model: str,
    backend: str,
    port: Optional[int],
    quantization: Optional[str],
    max_model_len: Optional[int],
    tensor_parallel: Optional[int],
    gpu_memory_utilization: Optional[float],
    dry_run: bool,
    api_key: Optional[str],
) -> None:
    """Start an LLM server with auto-optimized configuration."""
    try:
        # Detect hardware
        console.print("[cyan]Detecting hardware...[/cyan]")
        hardware = detect_hardware()

        # Show hardware info
        table = Table(title="Hardware Detection")
        table.add_column("Component", style="cyan")
        table.add_column("Value", style="green")

        table.add_row("CPUs", str(hardware.cpu_count))
        table.add_row("Total RAM", f"{hardware.total_ram_gb:.1f} GB")
        table.add_row("GPUs Detected", str(hardware.gpu_count))

        for gpu in hardware.gpus:
            table.add_row(
                f"GPU {gpu.index}",
                f"{gpu.name} ({gpu.total_memory_gb:.1f} GB)"
            )

        console.print(table)

        # Generate configuration
        console.print(f"\n[cyan]Generating optimal configuration for {model}...[/cyan]")
        config_gen = ConfigGenerator(hardware)

        extra_args = {}
        if api_key:
            extra_args["api_key"] = api_key

        config = config_gen.generate_config(
            model=model,
            backend=backend,
            port=port,
            quantization=quantization,
            max_model_len=max_model_len,
            tensor_parallel=tensor_parallel,
            gpu_memory_utilization=gpu_memory_utilization,
            extra_args=extra_args if extra_args else None,
        )

        # Show configuration
        config_table = Table(title=f"Generated Configuration ({backend})")
        config_table.add_column("Setting", style="cyan")
        config_table.add_column("Value", style="green")

        config_table.add_row("Model", config.model)
        config_table.add_row("Backend", config.backend)
        config_table.add_row("Estimated Memory", f"{config.estimated_memory_gb:.1f} GB")

        if config.recommended_quantization:
            config_table.add_row("Recommended Quantization", config.recommended_quantization)

        if config.vllm_config:
            config_table.add_row("Port", str(config.vllm_config.port))
            config_table.add_row("Tensor Parallel", str(config.vllm_config.tensor_parallel_size))
            config_table.add_row("GPU Memory Util", f"{config.vllm_config.gpu_memory_utilization:.2f}")
            config_table.add_row("Max Model Length", str(config.vllm_config.max_model_len))
            if config.vllm_config.quantization:
                config_table.add_row("Quantization", config.vllm_config.quantization)

        if config.ollama_config:
            config_table.add_row("Port", str(config.ollama_config.port))
            config_table.add_row("Context Length", str(config.ollama_config.context_length))

        console.print(config_table)

        if dry_run:
            console.print("\n[yellow]Dry run mode - server not started[/yellow]")
            return

        # Start server
        console.print(f"\n[cyan]Starting {backend} server...[/cyan]")
        manager = ServerManager()
        asyncio.run(manager.start_server(config))

        if backend == "vllm" and config.vllm_config:
            console.print(
                f"\n[green]✓ Server started successfully![/green]\n"
                f"  Model: {model}\n"
                f"  URL: http://{config.vllm_config.host}:{config.vllm_config.port}\n"
                f"  API: http://{config.vllm_config.host}:{config.vllm_config.port}/v1"
            )
        elif backend == "ollama" and config.ollama_config:
            console.print(
                f"\n[green]✓ Server started successfully![/green]\n"
                f"  Model: {model}\n"
                f"  URL: http://{config.ollama_config.host}:{config.ollama_config.port}"
            )

    except NeoLLMServerError as e:
        console.print(f"[red]Error: {e}[/red]")
        sys.exit(1)
    except Exception as e:
        console.print(f"[red]Unexpected error: {e}[/red]")
        if ctx.obj.get("verbose"):
            raise
        sys.exit(1)


@cli.command()
@click.argument("model", required=False)
@click.option("--backend", "-b", type=click.Choice(["vllm", "ollama"]), default=None,
              help="Backend to stop (required if model specified)")
@click.option("--all", "stop_all", is_flag=True,
              help="Stop all running servers")
@click.pass_context
def stop(
    ctx: click.Context,
    model: Optional[str],
    backend: Optional[str],
    stop_all: bool,
) -> None:
    """Stop a running LLM server."""
    try:
        manager = ServerManager()

        if stop_all:
            servers = manager.list_servers()
            running = [s for s in servers if s.status == "running"]

            if not running:
                console.print("[yellow]No running servers found[/yellow]")
                return

            console.print(f"Stopping {len(running)} server(s)...")
            for server in running:
                console.print(f"  Stopping {server.backend}:{server.model}...")
                asyncio.run(manager.stop_server(server.backend, server.model))

            console.print("[green]✓ All servers stopped[/green]")

        elif model and backend:
            console.print(f"Stopping {backend} server for {model}...")
            asyncio.run(manager.stop_server(backend, model))
            console.print(f"[green]✓ Server stopped[/green]")

        else:
            console.print(
                "[red]Error: Specify either --all or both MODEL and --backend[/red]\n"
                "  Examples:\n"
                "    neo-llm-server stop --all\n"
                "    neo-llm-server stop meta-llama/Llama-3-8B --backend vllm"
            )
            sys.exit(1)

    except NeoLLMServerError as e:
        console.print(f"[red]Error: {e}[/red]")
        sys.exit(1)


@cli.command()
@click.option("--backend", "-b", type=click.Choice(["vllm", "ollama"]), default=None,
              help="Filter by backend")
def status(backend: Optional[str]) -> None:
    """Show status of running servers."""
    try:
        manager = ServerManager()
        servers = manager.list_servers()

        if backend:
            servers = [s for s in servers if s.backend == backend]

        if not servers:
            console.print("[yellow]No servers found[/yellow]")
            return

        table = Table(title="Server Status")
        table.add_column("Model", style="cyan", no_wrap=True)
        table.add_column("Backend", style="blue")
        table.add_column("Status", style="green")
        table.add_column("Port", style="yellow")
        table.add_column("PID", style="magenta")
        table.add_column("Uptime", style="white")
        table.add_column("Memory", style="white")

        for server in servers:
            status_color = {
                "running": "green",
                "stopped": "red",
                "error": "red",
            }.get(server.status, "yellow")

            uptime_str = "-"
            if server.uptime_seconds:
                hours = int(server.uptime_seconds // 3600)
                minutes = int((server.uptime_seconds % 3600) // 60)
                if hours > 0:
                    uptime_str = f"{hours}h {minutes}m"
                else:
                    uptime_str = f"{minutes}m"

            memory_str = "-"
            if server.memory_usage_mb:
                memory_str = f"{server.memory_usage_mb:.0f} MB"

            table.add_row(
                server.model,
                server.backend,
                f"[{status_color}]{server.status}[/{status_color}]",
                str(server.port),
                str(server.pid) if server.pid else "-",
                uptime_str,
                memory_str,
            )

        console.print(table)

    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")


@cli.command()
@click.argument("model")
@click.option("--backend", "-b", type=click.Choice(["vllm", "ollama"]), default="vllm")
@click.option("--lines", "-n", type=int, default=50,
              help="Number of log lines to show")
def logs(model: str, backend: str, lines: int) -> None:
    """Show logs for a server."""
    try:
        manager = ServerManager()
        log_lines = manager.get_logs(backend, model, lines)

        if not log_lines:
            console.print(f"[yellow]No logs found for {backend}:{model}[/yellow]")
            return

        console.print(f"[cyan]Logs for {backend}:{model}:[/cyan]\n")
        for line in log_lines:
            console.print(line.rstrip())

    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")


@cli.command()
@click.argument("model")
@click.option("--backend", "-b", type=click.Choice(["vllm", "ollama"]), default="vllm")
@click.option("--port", "-p", type=int, default=None)
@click.option("--quantization", "-q", type=str, default=None)
@click.option("--max-model-len", "-l", type=int, default=None)
@click.option("--tensor-parallel", "-tp", type=int, default=None)
@click.option("--json", "output_json", is_flag=True,
              help="Output as JSON")
def config(
    model: str,
    backend: str,
    port: Optional[int],
    quantization: Optional[str],
    max_model_len: Optional[int],
    tensor_parallel: Optional[int],
    output_json: bool,
) -> None:
    """Show auto-generated configuration for a model without starting server."""
    try:
        hardware = detect_hardware()
        config_gen = ConfigGenerator(hardware)

        server_config = config_gen.generate_config(
            model=model,
            backend=backend,
            port=port,
            quantization=quantization,
            max_model_len=max_model_len,
            tensor_parallel=tensor_parallel,
        )

        if output_json:
            output = {
                "model": server_config.model,
                "backend": server_config.backend,
                "estimated_memory_gb": server_config.estimated_memory_gb,
                "recommended_quantization": server_config.recommended_quantization,
                "hardware": server_config.hardware_info,
            }

            if server_config.vllm_config:
                output["config"] = {
                    "tensor_parallel_size": server_config.vllm_config.tensor_parallel_size,
                    "gpu_memory_utilization": server_config.vllm_config.gpu_memory_utilization,
                    "max_model_len": server_config.vllm_config.max_model_len,
                    "quantization": server_config.vllm_config.quantization,
                    "port": server_config.vllm_config.port,
                    "host": server_config.vllm_config.host,
                    "dtype": server_config.vllm_config.dtype,
                    "cli_args": server_config.vllm_config.to_cli_args(),
                }

            if server_config.ollama_config:
                output["config"] = {
                    "port": server_config.ollama_config.port,
                    "host": server_config.ollama_config.host,
                    "context_length": server_config.ollama_config.context_length,
                    "num_gpu": server_config.ollama_config.num_gpu,
                    "env_vars": server_config.ollama_config.get_env_vars(),
                }

            console.print(json.dumps(output, indent=2))
        else:
            # Display as table
            table = Table(title=f"Configuration for {model}")
            table.add_column("Setting", style="cyan")
            table.add_column("Value", style="green")

            table.add_row("Backend", backend)
            table.add_row("Estimated Memory", f"{server_config.estimated_memory_gb:.1f} GB")

            if server_config.recommended_quantization:
                table.add_row("Recommended Quantization", server_config.recommended_quantization)

            if server_config.vllm_config:
                table.add_row("Tensor Parallel", str(server_config.vllm_config.tensor_parallel_size))
                table.add_row("GPU Memory Util", f"{server_config.vllm_config.gpu_memory_utilization:.2f}")
                table.add_row("Max Model Length", str(server_config.vllm_config.max_model_len))
                table.add_row("Quantization", server_config.vllm_config.quantization or "None")
                table.add_row("Port", str(server_config.vllm_config.port))
                table.add_row("Host", server_config.vllm_config.host)
                table.add_row("Dtype", server_config.vllm_config.dtype)

                console.print(table)

                console.print("\n[cyan]vLLM CLI Arguments:[/cyan]")
                cli_args = server_config.vllm_config.to_cli_args()
                for i in range(0, len(cli_args), 2):
                    if i + 1 < len(cli_args):
                        console.print(f"  {cli_args[i]} {cli_args[i+1]}")
                    else:
                        console.print(f"  {cli_args[i]}")

            if server_config.ollama_config:
                table.add_row("Port", str(server_config.ollama_config.port))
                table.add_row("Host", server_config.ollama_config.host)
                table.add_row("Context Length", str(server_config.ollama_config.context_length))

                console.print(table)

                console.print("\n[cyan]Ollama Environment Variables:[/cyan]")
                env_vars = server_config.ollama_config.get_env_vars()
                for key, value in env_vars.items():
                    console.print(f"  {key}={value}")

    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")


@cli.command()
def hardware() -> None:
    """Show detected hardware information."""
    try:
        hw = detect_hardware()

        table = Table(title="Hardware Information")
        table.add_column("Component", style="cyan")
        table.add_column("Details", style="green")

        table.add_row("CPU Count", str(hw.cpu_count))
        if hw.cpu_freq_mhz:
            table.add_row("CPU Frequency", f"{hw.cpu_freq_mhz:.0f} MHz")

        table.add_row("Total RAM", f"{hw.total_ram_gb:.1f} GB")
        table.add_row("Available RAM", f"{hw.available_ram_gb:.1f} GB")

        table.add_row("CUDA Available", str(hw.cuda_available))
        if hw.cuda_version:
            table.add_row("CUDA Version", hw.cuda_version)

        table.add_row("GPU Count", str(hw.gpu_count))

        for gpu in hw.gpus:
            gpu_info = (
                f"{gpu.name}\n"
                f"  Memory: {gpu.total_memory_gb:.1f} GB total, "
                f"{gpu.free_memory_gb:.1f} GB free\n"
                f"  Compute: {gpu.compute_capability}\n"
                f"  UUID: {gpu.uuid[:20]}..."
            )
            if gpu.temperature:
                gpu_info += f"\n  Temperature: {gpu.temperature:.1f}°C"
            if gpu.utilization:
                gpu_info += f"\n  Utilization: {gpu.utilization:.1f}%"

            table.add_row(f"GPU {gpu.index}", gpu_info)

        console.print(table)

    except Exception as e:
        console.print(f"[red]Error detecting hardware: {e}[/red]")


def main() -> None:
    """Main entry point."""
    cli()


if __name__ == "__main__":
    main()
