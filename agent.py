import asyncio
import os
import urllib.request
import urllib.parse
import json

from openai import AsyncOpenAI
from agents import (
    Agent,
    Runner,
    function_tool,
    OpenAIChatCompletionsModel,
    set_tracing_disabled,
)

# Disable tracing and load environment variables
set_tracing_disabled(True)
from dotenv import load_dotenv

load_dotenv()

# Create Groq API client
groq_client = AsyncOpenAI(
    api_key=os.environ["GROQ_API_KEY"],
    base_url="https://api.groq.com/openai/v1",
)

# Configure the Groq AI model
groq_model = OpenAIChatCompletionsModel(
    model="openai/gpt-oss-20b",
    openai_client=groq_client,
)

# Weather tool to get the current weather of a city
@function_tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    url = f"https://wttr.in/{urllib.parse.quote(city)}?format=j1"

    try:
        with urllib.request.urlopen(url, timeout=10) as response:
            data = json.loads(response.read().decode())

        current = data["current_condition"][0]

        return (
            f"Weather in {city}: "
            f"{current['temp_C']}°C, "
            f"{current['weatherDesc'][0]['value']}, "
            f"humidity {current['humidity']}%."
        )

    except Exception as e:
        return f"Could not get weather for {city}: {e}"


# News tool to get recent headlines about a topic
@function_tool
def get_news(topic: str) -> str:
    """Get recent news headlines about a topic."""
    url = (
        "https://news.google.com/rss/search?"
        f"q={urllib.parse.quote(topic)}"
        "&hl=en-US&gl=US&ceid=US:en"
    )

    try:
        with urllib.request.urlopen(url, timeout=10) as response:
            xml = response.read().decode()

        items = xml.split("<item>")[1:6]

        if not items:
            return f"No news found for {topic}."

        headlines = []

        for item in items:
            start = item.find("<title>")
            end = item.find("</title>")

            if start != -1 and end != -1:
                headlines.append(item[start + 7:end])

        return (
            f"Latest news about {topic}:\n"
            + "\n".join(f"- {h}" for h in headlines)
        )

    except Exception as e:
        return f"Could not get news for {topic}: {e}"


# Create the AI agent and provide the available tools
agent = Agent(
    name="News and Weather Assistant",
    instructions=(
        "You are a helpful assistant. "
        "Use get_weather for weather questions. "
        "Use get_news for news questions. "
        "Use both tools when both are requested."
    ),
    model=groq_model,
    tools=[get_weather, get_news],
)


# Main function to take user input and run the agent
async def main():
    print("===================================")
    print("   News & Weather AI Agent")
    print("===================================")
    print("Type 'exit' to stop.\n")

    while True:
        user_input = input("You: ")

        if user_input.lower() == "exit":
            break

        result = await Runner.run(agent, user_input)

        print("\nAgent:", result.final_output)
        print()


# Start the application
if __name__ == "__main__":
    asyncio.run(main())