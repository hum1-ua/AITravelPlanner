"""Local MCP server with two OpenWeather tools."""

import os

import requests
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

load_dotenv()

mcp = FastMCP("Weather MCP Server")
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")


def _fetch(endpoint: str, city: str):
    """Call OpenWeather. Return (data, None) or (None, error_dict)."""
    try:
        response = requests.get(
            f"https://api.openweathermap.org/data/2.5/{endpoint}",
            params={
                "q": city,
                "appid": OPENWEATHER_API_KEY,
                "units": "metric"
            },
            timeout=15
        )
        data = response.json()
    except (requests.RequestException, ValueError) as error:
        # Do not return str(error): it can contain the URL with the API key.
        return None, {"error": f"Weather request failed ({type(error).__name__})."}

    if response.status_code != 200:
        return None, {"error": data.get("message", "Weather request failed.")}

    return data, None


@mcp.tool()
def get_current_weather(city: str):
    data, error = _fetch("weather", city)

    if error:
        return error

    return {
        "city": data["name"],
        "temperature_c": data["main"]["temp"],
        "feels_like_c": data["main"]["feels_like"],
        "humidity": data["main"]["humidity"],
        "condition": data["weather"][0]["description"],
        "wind_speed": data["wind"]["speed"]
    }


@mcp.tool()
def get_forecast(city: str):
    data, error = _fetch("forecast", city)

    if error:
        return error

    # Return first 5 forecast entries
    forecast = [
        {
            "datetime": item["dt_txt"],
            "temperature": item["main"]["temp"],
            "weather": item["weather"][0]["description"]
        }
        for item in data["list"][:5]
    ]

    return {
        "city": city,
        "forecast": forecast
    }


if __name__ == "__main__":
    mcp.run()
