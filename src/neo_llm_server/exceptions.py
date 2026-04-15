"""Custom exceptions for neo-llm-server."""


class NeoLLMServerError(Exception):
    """Base exception for neo-llm-server."""
    pass


class HardwareDetectionError(NeoLLMServerError):
    """Raised when hardware detection fails."""
    pass


class ConfigurationError(NeoLLMServerError):
    """Raised when configuration generation fails."""
    pass


class ServerStartError(NeoLLMServerError):
    """Raised when server fails to start."""
    pass


class ServerStopError(NeoLLMServerError):
    """Raised when server fails to stop."""
    pass


class ServerNotFoundError(NeoLLMServerError):
    """Raised when a server is not found."""
    pass


class PortConflictError(NeoLLMServerError):
    """Raised when there's a port conflict."""
    pass


class ModelNotSupportedError(NeoLLMServerError):
    """Raised when a model is not supported."""
    pass


class BackendNotInstalledError(NeoLLMServerError):
    """Raised when a backend (vLLM/Ollama) is not installed."""
    pass
