from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.config import settings
from app.database.db import init_db
from app.api.routes import router, init_services

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Initialize Database and AI Models / Retrieval Engines
    print(f"==================================================")
    print(f"Starting {settings.PROJECT_NAME}")
    print(f"Subtitle: {settings.PROJECT_SUBTITLE}")
    print(f"Version: {settings.VERSION}")
    print(f"==================================================")
    
    init_db()
    init_services()
    
    yield
    # Shutdown
    print("Shutting down Semantic Search Engine.")

app = FastAPI(
    title=settings.PROJECT_NAME,
    description=settings.PROJECT_SUBTITLE,
    version=settings.VERSION,
    lifespan=lifespan
)

# Enable CORS for local React Frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API Router
app.include_router(router)

@app.get("/")
def root():
    return {
        "project": settings.PROJECT_NAME,
        "subtitle": settings.PROJECT_SUBTITLE,
        "version": settings.VERSION,
        "docs_url": "/docs",
        "status": "active"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)
