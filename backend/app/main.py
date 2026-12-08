from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.config import settings
from app.database.db import init_db
from app.api.routes import router, init_services


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("========== STARTUP BEGIN ==========", flush=True)

    try:
        print("STEP 1: Initializing database...", flush=True)
        init_db()
        print("STEP 1 COMPLETE: Database initialized.", flush=True)

        print("STEP 2: Initializing services...", flush=True)
        init_services()
        print("STEP 2 COMPLETE: Services initialized.", flush=True)

        print("========== STARTUP COMPLETE ==========", flush=True)

        yield

    except Exception as e:
        print(f"STARTUP ERROR: {type(e).__name__}: {e}", flush=True)
        raise

    finally:
        print("Shutting down Semantic Search Engine.", flush=True)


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
