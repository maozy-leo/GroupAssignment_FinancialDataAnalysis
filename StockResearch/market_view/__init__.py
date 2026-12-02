"""Local market dashboard, research-price charts and a dedicated DeepSeek close editor."""

from .api import register_api
from .ui import layout, register_callbacks

__all__ = ["layout", "register_api", "register_callbacks"]
