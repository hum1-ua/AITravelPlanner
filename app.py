"""FastAPI application: web page and API endpoints."""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from backend import (
    LLMRateLimitError,
    close_travel_graph,
    initialize_travel_graph,
    run_travel_agent,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

BASE_DIR = Path(__file__).resolve().parent
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await initialize_travel_graph()
    try:
        yield
    finally:
        await close_travel_graph()


app = FastAPI(
    title="TripMate AI",
    description="LangGraph Multi-Agent Travel Planner with FastAPI Frontend",
    version="1.0.0",
    lifespan=lifespan
)


app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "templates")


class TravelRequest(BaseModel):
    # The limits protect the model quota and the database from oversized input.
    message: str = Field(max_length=2000)
    thread_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,64}$")


def _error_response(status_code: int, message: str) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"success": False, "error": message})


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={}
    )


@app.post("/api/travel")
async def travel_planner(request_data: TravelRequest):
    user_message = request_data.message.strip()

    if not user_message:
        return _error_response(400, "Message cannot be empty.")

    try:
        result = await run_travel_agent(
            user_input=user_message,
            thread_id=request_data.thread_id,
        )
    except LLMRateLimitError:
        logger.warning("Groq rate limit reached")
        return _error_response(
            429, "The AI service is busy right now. Please wait a minute and try again."
        )
    except Exception:
        logger.exception("Travel request failed")
        return _error_response(500, "Could not generate the travel plan. Please try again.")

    return JSONResponse(content={"success": True, **result})


@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "message": "AI Travel Planner API is running"
    }


@app.get("/favicon.ico")
async def favicon():
    return JSONResponse(content={})


if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )
