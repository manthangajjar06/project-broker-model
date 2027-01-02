"""Start the unified Live Indicator API (works both locally on port 8003 and on Render via $PORT)."""

import os
import sys
from pathlib import Path

import uvicorn

API_DIR = Path(__file__).resolve().parent / "api"
sys.path.insert(0, str(API_DIR))

from unified_server_fixed import app  # noqa: E402


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8003"))
    host = "0.0.0.0" if "PORT" in os.environ else "127.0.0.1"
    uvicorn.run(app, host=host, port=port)
