#!/usr/bin/env python3
"""
Sketch Server: mounts the sketch-flow routes (sketches.py), the robot protocol
routes (robots.py), and the front-end pages (pages.py).
"""

import uvicorn
from fastapi import FastAPI

from . import pages, robots, sketches
from .config import ADMIN_TOKEN, PARLEY_API_KEY

app = FastAPI()

for module in (pages, robots, sketches):
    app.include_router(module.router)


if __name__ == "__main__":
    print("=" * 60)
    print("  Sketch Server")
    print("=" * 60)
    print("  Server       : http://localhost:5000/")
    if ADMIN_TOKEN == "test":
        print("  ⚠  WARNING: Using default ADMIN_TOKEN!")
    else:
        print(f"  Admin token  : {ADMIN_TOKEN}")
    print(f"  Parley key   : {'set ✓' if PARLEY_API_KEY else 'NOT SET ✗'}")
    print("=" * 60)

    print()
    uvicorn.run(app, host="0.0.0.0", port=5000)
