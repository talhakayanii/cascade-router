"""Route LLM requests between local and cloud models."""

from cascade_router.classify import assess
from cascade_router.policy import ConfigError, RouterConfig, Tier, load_config
from cascade_router.router import Attempt, Router, RouteResult
from cascade_router.types import Assessment, Completion, Request, Usage

__version__ = "0.1.0"

__all__ = [
    "Assessment",
    "Attempt",
    "Completion",
    "ConfigError",
    "Request",
    "RouteResult",
    "Router",
    "RouterConfig",
    "Tier",
    "Usage",
    "assess",
    "load_config",
]
