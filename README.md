# Neo LLM Server

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A zero-config, self-optimizing launcher for vLLM and Ollama.

## Features

- 🚀 **Zero Configuration**: Automatically detects hardware and optimizes settings
- 🎯 **Smart Defaults**: Auto-configures tensor parallelism, quantization, and memory usage
- 🔧 **Dual Backend**: Supports both vLLM and Ollama
- 📊 **Hardware Detection**: Automatically detects GPUs, memory, and compute capabilities
- ⚡ **Auto-Optimization**: Calculates optimal context lengths and batch sizes
- 🖥️ **Rich CLI**: Beautiful terminal output with status tables and logs
- 🔒 **Process Management**: PID tracking, graceful shutdown, log management

## Installation

### From Source

```bash
git clone https://github.com/neo-llm/neo-llm-server.git
cd neo-llm-server
pip install -e .
```

### Requirements

- Python 3.8+
- For vLLM backend: `pip install vllm`
- For Ollama backend: [Install Ollama](https://ollama.com)
- NVIDIA GPU with CUDA (optional, for GPU acceleration)

## Quick Start

### Start a Server

```bash
# Start with auto-detected optimal settings
neo-llm-server start meta-llama/Llama-3-8B

# Start with Ollama backend
neo-llm-server start llama3 --backend ollama

# Start with custom settings
neo-llm-server start meta-llama/Llama-3-70B \
    --tensor-parallel 2 \
    --quantization fp16 \
    --max-model-len 8192
```

### Check Configuration

```bash
# Preview configuration without starting
neo-llm-server config meta-llama/Llama-3-8B

# Output as JSON
neo-llm-server config meta-llama/Llama-3-8B --json
```

### Manage Servers

```bash
# Check status of all servers
neo-llm-server status

# View logs
neo-llm-server logs meta-llama/Llama-3-8B --backend vllm

# Stop a server
neo-llm-server stop meta-llama/Llama-3-8B --backend vllm

# Stop all servers
neo-llm-server stop --all
```

## Supported Models

Neo LLM Server includes optimized presets for:

- **Llama Family**: Llama-3 (8B, 70B, 405B), Llama-3.1 (8B, 70B, 405B)
- **Mistral Family**: Mistral-7B, Mixtral-8x7B, Mixtral-8x22B
- **Qwen Family**: Qwen-7B, Qwen-14B, Qwen-72B, Qwen2-7B, Qwen2-72B
- **Phi Family**: Phi-3-mini, Phi-3-small, Phi-3-medium
- **Gemma Family**: Gemma-2B, Gemma-7B, Gemma-2-9B, Gemma-2-27B

Custom models are supported with automatic parameter detection.

## Configuration

### Auto-Generated Settings

The tool automatically configures:

| Setting | Auto-Detection |
|---------|----------------|
| Tensor Parallel Size | Based on GPU count and model size |
| GPU Memory Utilization | 0.90 (configurable) |
| Max Model Length | Based on available GPU memory |
| Quantization | Recommended if model doesn't fit |
| Port | Auto-allocated if default in use |

### Environment Variables

```bash
# vLLM specific
export CUDA_VISIBLE_DEVICES=0,1  # Select GPUs

# Ollama specific
export OLLAMA_HOST=0.0.0.0:11434
export OLLAMA_NUM_PARALLEL=4
export OLLAMA_MAX_LOADED_MODELS=2
```

## API Usage

Once started, servers expose standard APIs:

### vLLM (OpenAI-compatible)

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "meta-llama/Llama-3-8B",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

### Ollama

```bash
curl http://localhost:11434/api/generate \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama3",
    "prompt": "Hello!"
  }'
```

## Architecture

```
neo-llm-server/
├── src/neo_llm_server/
│   ├── __init__.py          # Package exports
│   ├── __main__.py          # Module entry point
│   ├── cli.py               # Command-line interface
│   ├── hardware.py          # Hardware detection (GPU, CPU, RAM)
│   ├── config.py            # Configuration generation
│   ├── server.py            # Server process management
│   ├── constants.py         # Default values and presets
│   ├── exceptions.py        # Custom exceptions
│   └── version.py           # Version info
├── pyproject.toml           # Package configuration
└── README.md                # Documentation
```

## Development

### Setup

```bash
pip install -e ".[dev]"
```

### Running Tests

```bash
pytest tests/
```

### Code Style

```bash
black src/
ruff check src/
mypy src/
```

## Troubleshooting

### vLLM Not Found

```bash
pip install vllm
```

### Ollama Not Found

Install from [ollama.com](https://ollama.com)

### GPU Not Detected

Ensure NVIDIA drivers and CUDA are properly installed:

```bash
nvidia-smi
nvcc --version
```

### Port Conflicts

The tool automatically finds alternative ports if defaults are in use.

## License

MIT License - see [LICENSE](LICENSE) file.

## Contributing

Contributions welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Run tests and linting
4. Submit a pull request

## Acknowledgments

- [vLLM](https://github.com/vllm-project/vllm) - High-throughput LLM inference
- [Ollama](https://ollama.com) - Local LLM management
