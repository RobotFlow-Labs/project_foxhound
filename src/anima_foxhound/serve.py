"""Serve entry point for FOXHOUND API."""

import uvicorn


def main() -> None:
    uvicorn.run(
        "anima_foxhound.api:app",
        host="0.0.0.0",
        port=8000,
        workers=1,
    )


if __name__ == "__main__":
    main()
