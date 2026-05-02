from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager

from .config import settings
from .middleware.auth import RoleBasedAccessMiddleware
from .routers import customer, agent, ai


@asynccontextmanager
async def lifespan(app: FastAPI):
    print(f"Starting {settings.APP_NAME} v{settings.VERSION}")
    print(f"Debug mode: {settings.DEBUG}")
    print(f"C-End prefix: {settings.C_END_PREFIX}")
    print(f"B-End prefix: {settings.B_END_PREFIX}")
    print(f"AI-End prefix: {settings.AI_END_PREFIX}")
    yield
    print(f"Shutting down {settings.APP_NAME}")


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.VERSION,
    description="A decoupled customer support helpdesk with LLM integration",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url=None
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


app.add_middleware(RoleBasedAccessMiddleware)


app.include_router(
    customer.router,
    prefix=settings.C_END_PREFIX
)

app.include_router(
    agent.router,
    prefix=settings.B_END_PREFIX
)

app.include_router(
    ai.router,
    prefix=settings.AI_END_PREFIX
)


@app.get("/")
async def root():
    return {
        "app": settings.APP_NAME,
        "version": settings.VERSION,
        "endpoints": {
            "customer": f"{settings.C_END_PREFIX}",
            "agent": f"{settings.B_END_PREFIX}",
            "ai": f"{settings.AI_END_PREFIX}",
            "docs": "/docs",
            "health": "/health"
        },
        "docs": "Visit /docs for interactive API documentation"
    }


@app.get("/health")
async def health_check():
    return {"status": "healthy", "app": settings.APP_NAME}
