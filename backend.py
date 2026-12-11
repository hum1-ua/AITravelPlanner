"""Travel planning workflow.

Three agents (flights, hotels, weather) run in parallel. Their results feed
the itinerary agent, and the final agent formats the answer.
"""

import asyncio
import json
import logging
import operator
import uuid
from typing import Annotated, TypedDict

# config loads .env, so it must be imported before the libraries below.
import config

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.graph import END, START, StateGraph
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

import prompts
from mcp_client import (
    aviation_mcp_call,
    forecast_mcp_search,
    tavily_mcp_search,
    weather_mcp_search,
)

logger = logging.getLogger(__name__)

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    api_key=config.GROQ_API_KEY,
    # Reasoning tokens use up max_tokens and can leave the answer cut or empty.
    reasoning_effort="low",
)


# =========================
# State
# =========================

def _add_llm_calls(current: int, update: int | None) -> int:
    """Add up the LLM calls of one request. None resets the counter."""
    # Without the reset, the count would carry over from earlier requests
    # saved in the same thread.
    if update is None:
        return 0
    return current + update


class TravelState(TypedDict):
    """Data shared by all agents. Each agent returns the fields it updates."""

    messages: Annotated[list[AnyMessage], operator.add]
    llm_calls: Annotated[int, _add_llm_calls]
    user_query: str
    flight_results: str
    hotel_results: str
    weather_results: str
    itinerary: str


# =========================
# Helpers
# =========================

def _truncate(value: object, max_chars: int = 1000) -> str:
    """Shorten a value so the prompt stays within the model's token limits."""
    text = str(value)
    if len(text) > max_chars:
        return f"{text[:max_chars]}\n[truncated]"
    return text


def _content_to_text(result: object) -> str:
    """Return the plain text of an MCP tool result (a list of content blocks)."""
    if isinstance(result, list):
        return "\n".join(
            str(item.get("text", item)) if isinstance(item, dict) else str(item)
            for item in result
        )
    return str(result)


async def _ask_llm(system_prompt: str, user_prompt: str, max_tokens: int) -> AIMessage:
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]
    return await llm.ainvoke(messages, max_tokens=max_tokens)


# =========================
# Flight agent
# =========================

def _aviation_tool_error(result: object) -> str | None:
    """Return the error reported inside an AviationStack result, if any."""
    if not isinstance(result, list):
        return None

    for item in result:
        if not isinstance(item, dict) or not isinstance(item.get("text"), str):
            continue

        try:
            data = json.loads(item["text"])
        except json.JSONDecodeError:
            continue

        if isinstance(data, dict) and data.get("ok") is False:
            return str(data.get("error", "AviationStack request failed."))

    return None


async def _fetch_aviation_data(tool_name: str) -> tuple[bool, str]:
    """Call an AviationStack tool. Return (succeeded, text for the prompt)."""
    try:
        result = await aviation_mcp_call(tool_name)
    except Exception as error:
        return False, f"Unavailable: {error}"

    error_message = _aviation_tool_error(result)
    if error_message:
        return False, f"Unavailable: {error_message}"

    return True, str(result)[:100]


async def flight_agent(state: TravelState):
    llm_calls = 0

    try:
        (airports_ok, airport_data), (airlines_ok, airline_data) = await asyncio.gather(
            _fetch_aviation_data("list_airports"),
            _fetch_aviation_data("list_airlines"),
        )

        if airports_ok or airlines_ok:
            prompt = prompts.FLIGHT_PROMPT.format(
                query=_truncate(state["user_query"]),
                airport_data=airport_data,
                airline_data=airline_data,
            )
            response = await _ask_llm(prompts.FLIGHT_SYSTEM, prompt, max_tokens=512)
            flight_results = response.content
            llm_calls = 1
        else:
            # Some AviationStack plans do not allow these lookups.
            flight_results = (
                "Flight information is unavailable because the current "
                "AviationStack plan restricts airport and airline lookups."
            )
    except Exception:
        logger.exception("Flight agent failed")
        flight_results = "Flight information unavailable."

    return {
        "flight_results": flight_results,
        "messages": [AIMessage(content="Flight recommendations generated")],
        "llm_calls": llm_calls,
    }


# =========================
# Hotel agent
# =========================

async def hotel_agent(state: TravelState):
    query = f"Best hotels for {state['user_query']}"

    try:
        hotel_results = _content_to_text(await tavily_mcp_search(query))
    except Exception:
        # Log only: the error can include the Tavily URL, which carries the API key.
        logger.exception("Hotel agent failed")
        hotel_results = "Hotel information unavailable."

    return {
        "hotel_results": hotel_results,
        "messages": [AIMessage(content="Hotel information fetched.")],
    }


# =========================
# Weather agent
# =========================

async def extract_destination(query: str) -> str:
    """Ask the model for the destination named in the user's request."""
    response = await llm.ainvoke(prompts.DESTINATION_PROMPT.format(query=query))
    return response.content.strip()


def _weather_text(result: object, label: str) -> str:
    """Turn a weather lookup result, or its exception, into text."""
    if isinstance(result, Exception):
        logger.warning("%s failed: %s", label, result)
        return "Unavailable"
    return _content_to_text(result)


async def weather_agent(state: TravelState):
    llm_calls = 0
    current = forecast = "Unavailable"

    try:
        city = await extract_destination(state["user_query"])
        llm_calls = 1

        current_result, forecast_result = await asyncio.gather(
            weather_mcp_search(city),
            forecast_mcp_search(city),
            return_exceptions=True,
        )
        current = _weather_text(current_result, "Current weather")
        forecast = _weather_text(forecast_result, "Forecast")
    except Exception:
        logger.exception("Weather agent failed")

    return {
        "weather_results": f"Current Weather:\n{current}\n\nForecast:\n{forecast}",
        "messages": [AIMessage(content="Weather information fetched")],
        "llm_calls": llm_calls,
    }


# =========================
# Itinerary agent
# =========================

async def itinerary_agent(state: TravelState):
    prompt = prompts.ITINERARY_PROMPT.format(
        query=_truncate(state["user_query"]),
        flights=_truncate(state["flight_results"]),
        hotels=_truncate(state["hotel_results"]),
        weather=_truncate(state["weather_results"]),
    )
    response = await _ask_llm(prompts.ITINERARY_SYSTEM, prompt, max_tokens=1024)

    return {
        "itinerary": response.content,
        "messages": [response],
        "llm_calls": 1,
    }


# =========================
# Final response agent
# =========================

async def final_agent(state: TravelState):
    prompt = prompts.FINAL_PROMPT.format(
        query=_truncate(state["user_query"]),
        flights=_truncate(state["flight_results"]),
        hotels=_truncate(state["hotel_results"]),
        weather=_truncate(state["weather_results"]),
        itinerary=_truncate(state["itinerary"], max_chars=3500),
    )
    response = await _ask_llm(prompts.FINAL_SYSTEM, prompt, max_tokens=1800)

    if not response.content.strip():
        response = AIMessage(content=state["itinerary"])

    return {
        "messages": [response],
        "llm_calls": 1,
    }


# =========================
# Graph
# =========================

def _build_graph() -> StateGraph:
    builder = StateGraph(TravelState)

    builder.add_node("flight_agent", flight_agent)
    builder.add_node("hotel_agent", hotel_agent)
    builder.add_node("weather_agent", weather_agent)
    builder.add_node("itinerary_agent", itinerary_agent)
    builder.add_node("final_agent", final_agent)

    for agent in ("flight_agent", "hotel_agent", "weather_agent"):
        builder.add_edge(START, agent)
        builder.add_edge(agent, "itinerary_agent")

    builder.add_edge("itinerary_agent", "final_agent")
    builder.add_edge("final_agent", END)

    return builder


graph = _build_graph()


# =========================
# PostgreSQL checkpointer
# =========================

# Replaced at startup by a graph that saves its state, if the database is reachable.
travel_graph = graph.compile()
_pool: AsyncConnectionPool | None = None


async def initialize_travel_graph():
    global _pool, travel_graph

    try:
        # A pool replaces connections that the server has dropped
        # (hosted databases close idle ones).
        _pool = AsyncConnectionPool(
            config.get_database_url(),
            min_size=1,
            max_size=5,
            kwargs={
                "autocommit": True,
                "row_factory": dict_row,
                "connect_timeout": 5,
            },
            check=AsyncConnectionPool.check_connection,
            open=False,
        )
        await _pool.open(wait=True, timeout=10)

        checkpointer = AsyncPostgresSaver(_pool)
        await checkpointer.setup()
        travel_graph = graph.compile(checkpointer=checkpointer)
    except Exception as error:
        print(f"WARNING: PostgreSQL checkpointer unavailable: {error}")
        await close_travel_graph()
        travel_graph = graph.compile()


async def close_travel_graph():
    global _pool

    if _pool is not None:
        await _pool.close()
        _pool = None


# =========================
# Entry point for FastAPI
# =========================

async def run_travel_agent(user_input: str, thread_id: str | None = None):
    thread_id = thread_id or f"user_{uuid.uuid4().hex}"

    initial_state = {
        "messages": [HumanMessage(content=user_input)],
        "llm_calls": None,
        "user_query": user_input,
        "flight_results": "",
        "hotel_results": "",
        "weather_results": "",
        "itinerary": "",
    }
    result = await travel_graph.ainvoke(
        initial_state,
        config={"configurable": {"thread_id": thread_id}},
    )

    return {
        "thread_id": thread_id,
        "answer": result["messages"][-1].content,
        "flight_results": result.get("flight_results", ""),
        "hotel_results": result.get("hotel_results", ""),
        "weather_results": result.get("weather_results", ""),
        "itinerary": result.get("itinerary", ""),
        "llm_calls": result.get("llm_calls", 0),
    }
