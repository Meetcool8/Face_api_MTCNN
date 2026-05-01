from __future__ import annotations

import logging

from workroomface.app import app, create_app
from workroomface.config import get_settings

__all__ = ["app", "create_app"]


if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    uvicorn.run(
        "demo:app",
        host=settings.host,
        port=settings.port,
        reload=settings.reload,
    )
