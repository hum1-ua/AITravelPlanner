"""Prompts sent to the language model. Values in {braces} are filled in by backend.py."""

FLIGHT_SYSTEM = "You are an expert travel flight planner."
ITINERARY_SYSTEM = "You are an expert travel planner."
FINAL_SYSTEM = "You are a professional AI travel booking assistant."

DESTINATION_PROMPT = """
    Extract only the destination city or country.

    Query:
    {query}

    Return only destination name.
    """

FLIGHT_PROMPT = """
You are a travel flight expert.

User Query:
{query}

Airport Information:
{airport_data}

Airline Information:
{airline_data}

Generate:

1. Likely departure airport
2. Likely arrival airport
3. Airlines serving this route
4. Typical flight duration
5. Estimated airfare range
6. Peak season pricing warning
7. Booking advice

Return concise travel guidance.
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
