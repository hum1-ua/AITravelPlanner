# AI Travel Planner ✈️

An AI-powered travel planner with a web interface and a FastAPI backend. Describe a trip to get flight information, hotel search results, weather and forecast data, and a personalized itinerary. Try it here! https://aitravelplanner-bl5z.onrender.com

![TripMate AI frontend](UI.png)

## Features

- Web form for trip requests and a responsive interface.
- Flight routes between the departure and arrival airports of the request, through the AviationStack MCP server.
- Conversation memory: follow-up messages such as "make it cheaper" continue the previous trip (kept in PostgreSQL, or in memory while the app runs if there is no database).
- Hotel and web search through Tavily MCP.
- Current weather and forecast through a local OpenWeather MCP server.
- Trip planning and itinerary generation with Groq's `openai/gpt-oss-120b` model.
- Conversation state persistence in PostgreSQL using LangGraph.
- Guardrails: two agents in the graph check the user's message and the final answer (see [Guardrails](#guardrails)).

> Flight information depends on AviationStack's API and plan. Route lookups require the Basic plan or higher; without it, the flight section says the information is unavailable. Ticket prices are never returned, so fares in the answer are estimates.

## Technology stack

- Python, FastAPI, and Uvicorn
- LangGraph, LangChain, and `langchain-mcp-adapters`
- MCP Python SDK (`mcp`)
- Groq, Tavily, AviationStack, and OpenWeather
- PostgreSQL and `langgraph-checkpoint-postgres`
- HTML, CSS, and JavaScript

## Requirements

- Python 3.10 or later.
- A PostgreSQL database accessible from the environment where the app runs (optional: without it, conversations are kept in memory and lost when the app restarts).
- API keys for Groq, Tavily, AviationStack, and OpenWeather.
- Astral `uv` installed and available on `PATH`. The AviationStack MCP server is launched with `uvx aviationstack-mcp`.

The pinned Python dependencies are listed in `requirements.txt`. In particular, `langchain-mcp-adapters==0.3.0` connects LangChain to MCP servers, and `mcp==1.28.1` provides the MCP SDK used by the local weather server.

## Installation

From the project root, create and activate a virtual environment in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Install Astral `uv` separately if it is not already installed, and confirm that `uvx` is available on `PATH`; `uv` is not a Python dependency in `requirements.txt`.

If PowerShell prevents environment activation, run commands directly with `.\.venv\Scripts\python.exe`.

## Configuration

Create a `.env` file in the project root with your own credentials:

```dotenv
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key
AVIATIONSTACK_API_KEY=your_aviationstack_api_key
OPENWEATHER_API_KEY=your_openweather_api_key
DATABASE_URL=postgresql://user:password@host:5432/database_name
```

Use these variable names exactly:

- `GROQ_API_KEY` configures the Groq model.
- `TAVILY_API_KEY` is used by the remote Tavily MCP endpoint.
- `AVIATIONSTACK_API_KEY` is read by the app and passed to the AviationStack MCP process as `AVIATION_STACK_API_KEY`.
- `OPENWEATHER_API_KEY` is passed to the local Weather MCP server.
- `DATABASE_URL` is the PostgreSQL connection string.

`DATABASE_URL` must point to an active, reachable database. Free Render databases expire after 30 days; a provider without expiry, such as Neon, avoids having to change the URL every month. With Neon, use the direct (not pooled) connection string. For a database hosted on Render, use its **External Database URL** when running locally. The backend adds `sslmode=require` if the URL does not already include an `sslmode` parameter. Keep `.env` private; do not commit it or share credentials.

## MCP servers

The MCP client is configured in `mcp_client.py` and connects to each server independently:

| Server | Transport | Purpose |
| --- | --- | --- |
| Tavily | Remote Streamable HTTP | Web search, including hotel research (`tavily_search`). |
| AviationStack | Local stdio process launched by `uvx aviationstack-mcp` | Airlines and flight numbers operating the route (`list_routes`). |
| Weather | Local stdio process launched with the active Python interpreter | Current conditions (`get_current_weather`) and forecast (`get_forecast`) from OpenWeather. |

The Weather server implementation is in `custom_weather_mcp_server.py`. Its path is resolved from the project directory, and its API key is passed through the server process environment.

## Run the application

With the virtual environment activated:

```powershell
uvicorn app:app --reload --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser. You can also start the app with `python app.py`.

The backend initializes the asynchronous PostgreSQL checkpointer during application startup, so the environment variables must be configured before starting the app. If the database cannot be reached (it waits up to 30 seconds, enough for a suspended free database to wake up), the app still starts and keeps conversations in memory until it restarts. MCP processes are started when their tools are requested.

## API

### `POST /api/travel`

Send a travel request as JSON:

```json
{
  "message": "I want to travel from New York to Paris from June 10 to June 17 with a budget of USD 2,000."
}
```

Send the `thread_id` from a previous response to continue that conversation (optional, up to 64 letters, digits, `_` or `-`). The message can have up to 2000 characters.

The response includes `answer`, `flight_results`, `hotel_results`, `weather_results`, `itinerary`, `thread_id`, and `llm_calls`.

### `GET /health`

Returns the basic API status.

## Guardrails

Two agents in the LangGraph workflow (`input_guard` and `output_guard` in `backend.py`, prompts in `prompts.py`) use the same Groq model to filter what goes in and what comes out:

```text
input_guard ── ok ──► understand_request ─► flights / hotels / weather ─► itinerary ─► final ─► output_guard ─► answer
     └── block ──► refusal (the workflow stops; no search or flight tool is called)
```

- **Input guard:** runs first. It blocks messages that try to change the assistant's role or rules, ask for its prompts or keys, ask for code or anything that is not about travel, or ask for illegal or harmful help. Short follow-ups such as "make it cheaper" are allowed because the guard also reads the earlier exchange.
- **Output guard:** runs on the final answer. It withholds answers that ask for passwords or card numbers, contain phishing-like or unrelated links, reveal instructions or keys, include code, or contain harmful content. The user then gets a safe message and the other fields of the response (flights, hotels, weather, itinerary) are emptied.
- **Fail closed:** if a guard does not return a clear verdict, the message or answer is blocked. If Groq's rate limit is hit, the request fails with HTTP 429 as usual.
- **History:** a blocked message, a refusal and a rejected answer are not saved as part of the conversation, so they cannot influence later requests.
- **Privacy:** the user's text is not written to the logs when a guard blocks it. Only the guard's short reason is logged.
- The text being checked is wrapped in tags that it cannot close, and the guard is told not to follow instructions found inside it.

**Limits to know about:**

- The guards are language models, so they are not a guarantee. A carefully written attack can get through, and a valid request can occasionally be blocked. They reduce the risk, they do not remove it.
- Each request makes 2 extra model calls (about 3,000 tokens, most of them for the output check). With Groq's free-plan limit of 8,000 tokens per minute, two requests in a row may have to wait or fail with "The AI service is busy".
- The web content found by the hotel search is not checked on its own; only the final answer is.
- Requests are not limited per user or IP address. To limit abuse of the API keys, add rate limiting at the proxy or hosting level.

## Project structure

```text
AITravelPlanner/
├── app.py                       # FastAPI application and endpoints
├── backend.py                   # LangGraph agents, guards and PostgreSQL persistence
├── prompts.py                   # Prompts sent to the model, including the guard prompts
├── config.py                    # Environment variables and API keys
├── mcp_client.py                # Tavily, AviationStack, and Weather MCP clients
├── custom_weather_mcp_server.py # Local OpenWeather MCP server
├── requirements.txt             # Pinned Python dependencies
├── static/
│   ├── script.js                # Form submission and result rendering
│   └── style.css                # Interface styles
└── templates/
    └── index.html               # Travel planner page
```

![AI Travel Planner architecture](schema.jpg)

## Troubleshooting

- **PostgreSQL connection error:** Confirm the database is running, the URL is correct, and the host and port are reachable.
- **Missing API key:** Check that `.env` is in the project root and that the variable names above match exactly.
- **AviationStack MCP cannot start:** Check that `uvx` is available on `PATH` and that the AviationStack key is valid.
- **Weather data is unavailable:** Verify the OpenWeather key and the destination name sent to the server.
- **"The AI service is busy" (HTTP 429):** Groq's free plan limits the tokens per minute. The app already retries; wait a minute and try again.
- **"I can only help plan trips":** The input guard blocked the message. Rephrase it as a trip request. A message that is a bit unusual can be blocked by mistake.
- **"I couldn't produce a safe travel plan":** The output guard withheld the answer. Try the request again or describe the trip differently.
- **No flight prices returned:** AviationStack may provide flight information without fares, depending on the route and API plan.
