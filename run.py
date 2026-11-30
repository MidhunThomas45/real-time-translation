import uvicorn

from app.core.config import get_settings

if __name__ == "__main__":
    settings = get_settings()
    is_dev = settings.app_env == "development"
    uvicorn.run(
        "app.main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=is_dev,
        reload_dirs=["app"] if is_dev else None,
    )
