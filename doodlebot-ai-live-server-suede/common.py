"""Shared auth and response types."""

from fastapi import Request, HTTPException
from pydantic import BaseModel

from .config import ADMIN_TOKEN


def require_admin(req: Request) -> None:
    token = req.headers.get("X-Admin-Token") or req.query_params.get("token")
    if token != ADMIN_TOKEN:
        raise HTTPException(status_code=401, detail="Unauthorized")


class SuccessResponse(BaseModel):
    success: bool = True
