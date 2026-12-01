#!/usr/bin/env python3
"""Cross-platform launcher for STEM-EELS Scratch Workbench."""
import argparse
import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Start STEM-EELS Scratch Workbench")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Port (default: 8765)")
    args = parser.parse_args()
    print(f"Starting STEM-EELS Scratch Workbench at http://{args.host}:{args.port}")
    uvicorn.run("workbench.server:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
