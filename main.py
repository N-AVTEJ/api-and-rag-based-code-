import os

from dotenv import load_dotenv
from google import genai
from google.genai import types


def get_weather(city: str) -> dict[str, str]:
    """Return sample weather information for a supported city."""
    weather_data = {
        "hyderabad": {"temperature": "29°C", "condition": "Sunny"},
        "mumbai": {"temperature": "31°C", "condition": "Cloudy"},
        "delhi": {"temperature": "24°C", "condition": "Clear"},
        "lucknow": {"temperature": "28°C", "condition": "Partly cloudy"},
    }
    return weather_data.get(
        city.strip().casefold(), {"error": "Weather information unavailable"}
    )


def main() -> None:
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "your_api_key_here":
        raise SystemExit(
            "Set your Gemini API key in the GEMINI_API_KEY environment "
            "variable or in .env."
        )

    client = genai.Client(api_key=api_key)
    config = types.GenerateContentConfig(
        tools=[get_weather],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(
            disable=False
        ),
        system_instruction=(
            "The weather tool returns static sample data, not live weather. "
            "For a supported city, report its sample temperature and "
            "condition. If no sample is available, say so clearly."
        ),
    )

    question = input("Ask about the weather: ")
    chat = client.chats.create(model="gemini-3.5-flash-lite", config=config)
    response = chat.send_message(question)
    if response.text is None:
        raise RuntimeError("Gemini returned no text response.")
    print(response.text)


if __name__ == "__main__":
    main()