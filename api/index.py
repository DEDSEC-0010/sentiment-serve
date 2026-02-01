"""
Vercel Serverless Entry Point

This file adapts our FastAPI app for Vercel's serverless Python runtime.
Vercel looks for a `handler` or an ASGI app in api/index.py
"""

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.api.main import app  # noqa: E402

handler = app
