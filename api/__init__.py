from __future__ import annotations

from api.app import app, create_app
from api.config import API_PREFIX, API_VERSION


__all__ = [
    "API_PREFIX",
    "API_VERSION",
    "app",
    "create_app",
]
