"""Prompts sent to the language model. Values in {braces} are filled in by backend.py."""

FLIGHT_SYSTEM = "You are an expert travel flight planner."
ITINERARY_SYSTEM = "You are an expert travel planner."
FINAL_SYSTEM = "You are a professional AI travel booking assistant."

UNDERSTAND_PROMPT = """
You prepare travel requests for a trip planner.

Conversation so far (may be empty):
{history}

New user message:
{message}

If the new message continues or changes the earlier trip (for example "make it cheaper"),
merge both into one complete request. If it is about a different trip, ignore the earlier ones.

Reply with one JSON object and nothing else, using these keys:
- "trip_request": the complete, self-contained request, in the user's language
- "destination": the main city of the trip in English (for a country, its capital or best-known city), or ""
- "origin_iata": the 3-letter IATA code of the main departure airport, or ""
- "destination_iata": the 3-letter IATA code of the main arrival airport, or ""
"""

FLIGHT_PROMPT = """
You are a travel flight expert.

Trip request:
{query}

Route {origin} -> {destination}, from the AviationStack database:
{route_data}

Write concise flight guidance:

1. Airlines and flight numbers on this route (only those in the data above)
2. Typical flight duration (estimate)
3. Estimated airfare range (estimate)
4. Peak season pricing warning
5. Booking advice

Only the airlines and flight numbers above are confirmed. Label anything else as an estimate.
If no route was found, say so and suggest checking connecting flights.
"""

ITINERARY_PROMPT = """
Create a complete travel itinerary.

User Query:
{query}

Flight Results:
{flights}

Hotel Results:
{hotels}

Weather Results:
{weather}

Make the itinerary practical, budget-aware, and easy to follow.
"""

FINAL_PROMPT = """
Generate the final travel response for the user.

User Request:
{query}

Flights:
{flights}

Hotels:
{hotels}

Weather:
{weather}

Itinerary:
{itinerary}

Format the final answer beautifully using these sections:

1. Trip Summary
2. Flight Information
3. Hotel Suggestions
4. Weather Information
5. Day-by-Day Itinerary
6. Estimated Budget
7. Final Recommendations


Important:
- Be clear and practical.
- Mention that live flight API may not provide ticket prices if pricing is unavailable.
- Include weather-based travel advice.
- Keep the response useful for real travel planning.
"""
