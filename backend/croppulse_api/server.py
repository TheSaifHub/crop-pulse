"""Entry point: ``python -m croppulse_api.server`` serves http://127.0.0.1:8000."""
from __future__ import annotations

import argparse
import logging

import uvicorn

from .main import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the CropPulse local server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    print(f"CropPulse is starting at http://{args.host}:{args.port}  (Ctrl+C to stop)", flush=True)
    uvicorn.run(create_app(), host=args.host, port=args.port, log_level="warning", timeout_graceful_shutdown=3)


if __name__ == "__main__":
    main()
