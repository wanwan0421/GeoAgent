import logging
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware


load_dotenv(Path(__file__).resolve().parent / ".env")

from agents.runs.supervisor import install_exception_handlers, router as agent_runs_router


logging.basicConfig(level=logging.INFO)

app = FastAPI(title="GeoAgent Supervisor", version="2")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-Agent-Token"],
)
app.include_router(agent_runs_router)
install_exception_handlers(app)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}
