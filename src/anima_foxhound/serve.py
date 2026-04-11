"""Serve entry point for FOXHOUND API."""

import argparse
import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="FOXHOUND API Server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: localhost)")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    uvicorn.run(
        "anima_foxhound.api:app",
        host=args.host,
        port=args.port,
        workers=1,
    )


if __name__ == "__main__":
    main()
