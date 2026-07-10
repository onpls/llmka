"""Tools + structured output: call a tool, then submit a validated Pydantic result.

Run:  GEMINI_API_KEY=... python examples/tools_and_structured_output.py
      OPENAI_API_KEY=... python examples/tools_and_structured_output.py -p openai
"""

import asyncio
from typing import Annotated

from pydantic import BaseModel, Field

from _common import cli_provider
from llmka import Message, Model, create_agent, model_terminator, tool

_WEATHER = {"Oslo": (4, "cloudy"), "Cairo": (33, "sunny")}


@tool
async def get_weather(city: Annotated[str, "City name"]) -> str:
    """Return the current temperature in Celsius and the sky for a city."""
    if city in _WEATHER:
        temp, sky = _WEATHER[city]
        return f"{temp}C, {sky}"
    return f"No data for {city}"


class Report(BaseModel):
    city: str = Field(description="City")
    temp_c: int = Field(description="Temperature in Celsius")
    advice: str = Field(description="One-line clothing advice")


submit = model_terminator(Report)


async def main() -> None:
    provider, api_key, _ = cli_provider()
    agent = create_agent(
        provider=provider,
        api_key=api_key,
        model=Model.WORKHORSE,
        tools=[get_weather],
        terminators=[submit],
        system_prompt="Look up the weather with the tool, then submit a Report.",
        prefix_messages=[],
        reasoning_effort=None,
        max_steps=5,
        timeout_seconds=90.0,
    )
    result = await agent.run([Message.user("Weather report for Oslo?")])
    print("report:", submit.parse(result))
    print(f"cost: ${result.cost_usd:.5f}")


if __name__ == "__main__":
    asyncio.run(main())
