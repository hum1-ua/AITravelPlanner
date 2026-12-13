"""Travel planning workflow.

1. input_guard checks the user's message. A message that is not a safe trip
   request is answered with a refusal and the workflow stops.
2. understand_request turns the message (and earlier messages in the same
   conversation) into one complete trip request.
3. Three agents (flights, hotels, weather) run in parallel.
4. The itinerary agent combines their results and the final agent formats the answer.
5. output_guard checks the answer before it is returned and saved.
"""

import asyncio
import json
import logging
import operator
import re
import uuid
from typing import Annotated, TypedDict

# config loads .env, so it must be imported before the libraries below.
import config

from groq import RateLimitError as LLMRateLimitError
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import InMemorySaver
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

__all__ = [
    "LLMRateLimitError",
    "close_travel_graph",
    "initialize_travel_graph",
    "run_travel_agent",
]

logger = logging.getLogger(__name__)

# Name given to the final answer, so later requests can tell it from other AI messages.
FINAL_ANSWER_NAME = "travel_plan"
# How many earlier exchanges (question and answer) the model gets to read.
HISTORY_EXCHANGES = 2
# Routes requested from AviationStack for one trip.
ROUTES_LIMIT = 20
IATA_CODE = re.compile(r"^[A-Z]{3}$")
# Tags that wrap the text given to the guards, so the text cannot close them.
GUARD_TAGS = re.compile(r"</?\s*(message|answer)\s*>", re.IGNORECASE)

REFUSAL_MESSAGE = (
    "I can only help plan trips. Describe the trip you want, "
    "for example where you want to go and when."
)
UNSAFE_ANSWER_MESSAGE = (
    "I couldn't produce a safe travel plan for this request. "
    "Try describing the trip in a different way."
)

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    api_key=config.GROQ_API_KEY,
    # Reasoning tokens use up max_tokens and can leave the answer cut or empty.
    reasoning_effort="low",
    timeout=60,
    # Groq answers 429 when the tokens-per-minute limit is reached; retrying waits for it.
    max_retries=4,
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
    """Data shared by all agents. Each agent returns the fields it updates.

    user_query is what the user typed; trip_request is the complete request
    after taking the conversation into account, and is what the agents use.
    """

    messages: Annotated[list[AnyMessage], operator.add]
    llm_calls: Annotated[int, _add_llm_calls]
    user_query: str
    input_ok: bool
    trip_request: str
    destination: str
    origin_iata: str
    destination_iata: str
    flight_results: str
    hotel_results: str
    weather_results: str
    itinerary: str
    answer: str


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

# =========================
# Guard agents
# =========================

def _guard_passes(response: AIMessage, passing_verdict: str, stage: str) -> bool:
    """True only if the guard's JSON answer has the passing verdict.

    A missing, malformed or different answer counts as not passing, so a guard
    that fails to answer never lets a message through.
    """
    match = re.search(r"\{.*\}", str(response.content), re.DOTALL)
    try:
        data = json.loads(match.group()) if match else None
    except json.JSONDecodeError:
        data = None

    if not isinstance(data, dict):
        logger.warning("The %s guard did not return a valid verdict; blocking.", stage)
        return False

    passed = str(data.get("verdict", "")).strip().lower() == passing_verdict
    if not passed:
        # The reason comes from the model; the user's text is never logged.
        logger.warning("The %s guard blocked a request: %s", stage, _truncate(data.get("reason", ""), 100))
    return passed


async def input_guard(state: TravelState):
    prompt = prompts.INPUT_GUARD_PROMPT.format(
        # The last message is the one being checked now.
        history=_format_history(state["messages"][:-1]) or "(none)",
        message=GUARD_TAGS.sub("", _truncate(state["user_query"], 2000)),
    )
    response = await _ask_llm(prompts.GUARD_SYSTEM, prompt, max_tokens=500)

    return {
        "input_ok": _guard_passes(response, "ok", "input"),
        "llm_calls": 1,
    }


async def refuse_agent(state: TravelState):
    # Not named as a travel plan, so it does not become part of the history.
    return {"messages": [AIMessage(content=REFUSAL_MESSAGE)]}


def _route_after_input_guard(state: TravelState) -> str:
    return "understand_request" if state["input_ok"] else "refuse_agent"


async def output_guard(state: TravelState):
    answer = state["answer"]
    prompt = prompts.OUTPUT_GUARD_PROMPT.format(
        # Long enough for any answer the final agent can write, so no part is unchecked.
        answer=GUARD_TAGS.sub("", _truncate(answer, 8000)),
    )
    response = await _ask_llm(prompts.GUARD_SYSTEM, prompt, max_tokens=500)

    if _guard_passes(response, "safe", "output"):
        # Only an answer that passed is kept as conversation history.
        return {
            "messages": [AIMessage(content=answer, name=FINAL_ANSWER_NAME)],
            "llm_calls": 1,
        }

    return {
        "messages": [AIMessage(content=UNSAFE_ANSWER_MESSAGE)],
        "answer": UNSAFE_ANSWER_MESSAGE,
        # The rejected text may come from the intermediate results too.
        "flight_results": "",
        "hotel_results": "",
        "weather_results": "",
        "itinerary": "",
        "llm_calls": 1,
    }


# =========================
# Understand request
# =========================

def _format_history(messages: list[AnyMessage]) -> str:
    """Write the last exchanges of the conversation as text for the prompt."""
    lines = []
    for message, reply in zip(messages, messages[1:]):
        # Only exchanges that got a travel plan count. Refused or blocked messages
        # are left out, so they cannot influence later requests.
        if (
            isinstance(message, HumanMessage)
            and isinstance(reply, AIMessage)
            and reply.name == FINAL_ANSWER_NAME
        ):
            lines.append(f"User: {_truncate(message.content, 300)}")
            lines.append(f"Assistant: {_truncate(reply.content, 500)}")
    return "\n".join(lines[-2 * HISTORY_EXCHANGES:])


def _parse_trip(text: str, user_query: str) -> dict[str, str]:
    """Read the model's JSON answer. On any problem, use the user's own message."""
    trip = {
        "trip_request": user_query,
        "destination": "",
        "origin_iata": "",
        "destination_iata": "",
    }

    match = re.search(r"\{.*\}", text, re.DOTALL)
    try:
        data = json.loads(match.group()) if match else None
    except json.JSONDecodeError:
        data = None

    if not isinstance(data, dict):
        logger.warning("The model did not return a valid trip description.")
        return trip

    for key in ("trip_request", "destination"):
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            trip[key] = value.strip()

    for key in ("origin_iata", "destination_iata"):
        code = str(data.get(key) or "").strip().upper()
        if IATA_CODE.match(code):
            trip[key] = code

    return trip


async def understand_request(state: TravelState):
    prompt = prompts.UNDERSTAND_PROMPT.format(
        # The last message is the one being answered now.
        history=_format_history(state["messages"][:-1]) or "(none)",
        message=_truncate(state["user_query"], 2000),
    )

    try:
        response = await llm.ainvoke(prompt, max_tokens=600)
    except LLMRateLimitError:
        raise
    except Exception:
        logger.exception("Could not understand the request")
        return _parse_trip("", state["user_query"])

    return {
        **_parse_trip(response.content, state["user_query"]),
        "llm_calls": 1,
    }


# =========================
# Flight agent
# =========================

def _parse_aviation_result(result: object) -> tuple[list[dict], str | None]:
    """Return (records, error) from an AviationStack tool result."""
    if isinstance(result, list):
        for item in result:
            text = item.get("text") if isinstance(item, dict) else None
            try:
                data = json.loads(text) if isinstance(text, str) else None
            except json.JSONDecodeError:
                continue

            if not isinstance(data, dict):
                continue
            if data.get("ok") is False:
                return [], str(data.get("error", "AviationStack request failed."))
            if isinstance(data.get("data"), list):
                return data["data"], None

    return [], "AviationStack returned an unexpected response."


def _format_routes(records: list[dict]) -> str:
    """Summarize routes as one line per airline, with its flight numbers."""
    flights_by_airline: dict[str, list[str]] = {}

    for record in records:
        airline = str(record.get("airline_iata") or "?")
        flight = f"{airline}{record.get('flight_number') or ''}"
        flights = flights_by_airline.setdefault(airline, [])
        if flight not in flights:
            flights.append(flight)

    if not flights_by_airline:
        return "No direct route found."

    return "\n".join(
        f"{airline}: {', '.join(flights[:5])}"
        for airline, flights in list(flights_by_airline.items())[:15]
    )


def _flight_update(flight_results: str, llm_calls: int = 0) -> dict:
    return {"flight_results": flight_results, "llm_calls": llm_calls}


async def flight_agent(state: TravelState):
    origin, destination = state["origin_iata"], state["destination_iata"]

    if not origin or not destination:
        return _flight_update(
            "Flight information is unavailable because the departure and arrival "
            "airports could not be identified. Mention both cities in the request."
        )

    try:
        result = await aviation_mcp_call(
            "list_routes",
            {"dep_iata": origin, "arr_iata": destination, "limit": ROUTES_LIMIT},
        )
        records, error = _parse_aviation_result(result)
    except Exception:
        logger.exception("Flight route lookup failed")
        records, error = [], "The request failed."

    if error:
        # Some AviationStack plans do not include route lookups.
        logger.warning("AviationStack routes unavailable: %s", error)
        return _flight_update(
            "Flight information is unavailable because AviationStack could not "
            "return routes (some plans do not include route lookups)."
        )

    try:
        prompt = prompts.FLIGHT_PROMPT.format(
            query=_truncate(state["trip_request"]),
            origin=origin,
            destination=destination,
            route_data=_format_routes(records),
        )
        response = await _ask_llm(prompts.FLIGHT_SYSTEM, prompt, max_tokens=512)
    except LLMRateLimitError:
        raise
    except Exception:
        logger.exception("Flight agent failed")
        return _flight_update("Flight information unavailable.")

    return _flight_update(response.content, llm_calls=1)


# =========================
# Hotel agent
# =========================

async def hotel_agent(state: TravelState):
    query = f"Best hotels for {state['trip_request']}"

    try:
        hotel_results = _content_to_text(await tavily_mcp_search(query))
    except Exception:
        # Log only: the error can include the Tavily URL, which carries the API key.
        logger.exception("Hotel agent failed")
        hotel_results = "Hotel information unavailable."

    return {"hotel_results": hotel_results}


# =========================
# Weather agent
# =========================

def _weather_text(result: object, label: str) -> str:
    """Turn a weather lookup result, or its exception, into text."""
    if isinstance(result, Exception):
        logger.warning("%s failed: %s", label, result)
        return "Unavailable"
    return _content_to_text(result)


async def weather_agent(state: TravelState):
    city = state["destination"]
    current = forecast = "Unavailable"

    if city:
        current_result, forecast_result = await asyncio.gather(
            weather_mcp_search(city),
            forecast_mcp_search(city),
            return_exceptions=True,
        )
        current = _weather_text(current_result, "Current weather")
        forecast = _weather_text(forecast_result, "Forecast")

    return {
        "weather_results": f"Current Weather:\n{current}\n\nForecast:\n{forecast}",
    }


# =========================
# Itinerary agent
# =========================

async def itinerary_agent(state: TravelState):
    prompt = prompts.ITINERARY_PROMPT.format(
        query=_truncate(state["trip_request"]),
        flights=_truncate(state["flight_results"]),
        hotels=_truncate(state["hotel_results"]),
        weather=_truncate(state["weather_results"]),
    )
    response = await _ask_llm(prompts.ITINERARY_SYSTEM, prompt, max_tokens=1024)

    return {"itinerary": response.content, "llm_calls": 1}


# =========================
# Final response agent
# =========================

async def final_agent(state: TravelState):
    prompt = prompts.FINAL_PROMPT.format(
        query=_truncate(state["trip_request"]),
        flights=_truncate(state["flight_results"]),
        hotels=_truncate(state["hotel_results"]),
        weather=_truncate(state["weather_results"]),
        itinerary=_truncate(state["itinerary"], max_chars=3500),
    )
    response = await _ask_llm(prompts.FINAL_SYSTEM, prompt, max_tokens=1800)

    answer = response.content.strip() or state["itinerary"]

    # output_guard checks the answer and saves it as part of the conversation.
    return {"answer": answer, "llm_calls": 1}


# =========================
# Graph
# =========================

def _build_graph() -> StateGraph:
    builder = StateGraph(TravelState)

    builder.add_node("input_guard", input_guard)
    builder.add_node("refuse_agent", refuse_agent)
    builder.add_node("understand_request", understand_request)
    builder.add_node("flight_agent", flight_agent)
    builder.add_node("hotel_agent", hotel_agent)
    builder.add_node("weather_agent", weather_agent)
    builder.add_node("itinerary_agent", itinerary_agent)
    builder.add_node("final_agent", final_agent)
    builder.add_node("output_guard", output_guard)

    builder.add_edge(START, "input_guard")
    builder.add_conditional_edges(
        "input_guard", _route_after_input_guard, ["understand_request", "refuse_agent"]
    )
    builder.add_edge("refuse_agent", END)

    for agent in ("flight_agent", "hotel_agent", "weather_agent"):
        builder.add_edge("understand_request", agent)
        builder.add_edge(agent, "itinerary_agent")

    builder.add_edge("itinerary_agent", "final_agent")
    builder.add_edge("final_agent", "output_guard")
    builder.add_edge("output_guard", END)

    return builder


graph = _build_graph()


# =========================
# PostgreSQL checkpointer
# =========================

# Replaced at startup by a graph that saves its state in PostgreSQL, or in memory if
# the database is not reachable.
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
                # A free database that was suspended needs a few seconds to wake up.
                "connect_timeout": 10,
            },
            check=AsyncConnectionPool.check_connection,
            open=False,
        )
        await _pool.open(wait=True, timeout=30)

        checkpointer = AsyncPostgresSaver(_pool)
        await checkpointer.setup()
        travel_graph = graph.compile(checkpointer=checkpointer)
    except Exception:
        logger.exception(
            "PostgreSQL checkpointer unavailable; "
            "conversations are kept in memory until the app restarts"
        )
        await close_travel_graph()
        travel_graph = graph.compile(checkpointer=InMemorySaver())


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
        "input_ok": False,
        "trip_request": user_input,
        "destination": "",
        "origin_iata": "",
        "destination_iata": "",
        "flight_results": "",
        "hotel_results": "",
        "weather_results": "",
        "itinerary": "",
        "answer": "",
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
