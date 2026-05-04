from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field
from pydantic_ai import (
    Agent,
    ModelMessage,
    ModelResponse,
    RunContext,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIChatModelSettings
from pydantic_ai.profiles.openai import OpenAIModelProfile
from pydantic_ai.providers.openai import OpenAIProvider

from song_guess_demo.catalog import SongExample

LOCAL_MODEL_NAMES = {"local", "offline", "function"}
LMSTUDIO_MODEL_NAMES = {"lmstudio", "lm-studio"}
DEFAULT_LMSTUDIO_BASE_URL = "http://localhost:1234/v1"
DEFAULT_LMSTUDIO_MODEL = "gemma-3-270m-it-mlx"


class SongQuestion(BaseModel):
    """Structured output returned by the Pydantic-AI agent."""

    round_number: int
    question: str
    clue_lines: list[str] = Field(min_length=5, max_length=5)
    artist_options: list[str] = Field(min_length=2, max_length=2)
    correct_artist: str
    song_title: str
    safety_note: str


@dataclass(frozen=True)
class GameDeps:
    """Complex context object passed to Pydantic-AI through `deps`."""

    player_name: str
    round_number: int
    catalog_size: int
    selected_song: SongExample
    artist_options: tuple[str, str]
    clue_style: str = "lyric-style paraphrases"
    safety_policy: str = "Use paraphrased clues only; do not quote song lyrics."

    def to_question(self) -> SongQuestion:
        return SongQuestion(
            round_number=self.round_number,
            question=f"{self.player_name}, which artist performs this song?",
            clue_lines=list(self.selected_song.clue_lines),
            artist_options=list(self.artist_options),
            correct_artist=self.selected_song.artist,
            song_title=self.selected_song.title,
            safety_note=self.safety_policy,
        )


async def _local_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Local deterministic model that asks Pydantic-AI to call our tool."""

    tool_result = _latest_tool_result(messages, tool_name="make_song_question")
    if tool_result is None:
        return ModelResponse(parts=[ToolCallPart("make_song_question", {})])

    output_tool_name = info.output_tools[0].name
    return ModelResponse(parts=[ToolCallPart(output_tool_name, _as_tool_args(tool_result))])


def _latest_tool_result(messages: list[ModelMessage], tool_name: str) -> Any | None:
    for message in reversed(messages):
        for part in reversed(message.parts):
            if isinstance(part, ToolReturnPart) and part.tool_name == tool_name:
                return part.content
    return None


def _as_tool_args(value: Any) -> dict[str, Any]:
    if isinstance(value, BaseModel):
        return value.model_dump()
    if isinstance(value, dict):
        return value
    raise TypeError(f"Unsupported tool return content: {type(value)!r}")


def create_song_agent(
    model: str = "local",
    *,
    lmstudio_base_url: str = DEFAULT_LMSTUDIO_BASE_URL,
    lmstudio_api_key: str = "lm-studio",
    lmstudio_model: str = DEFAULT_LMSTUDIO_MODEL,
) -> Agent[GameDeps, SongQuestion]:
    """Create the quizmaster agent.

    `model="local"` keeps the demo deterministic and API-key free. Any Pydantic-AI
    model string, such as `google-gla:gemini-2.5-flash`, can be passed instead.
    Use `model="lmstudio"` or `model="lmstudio:<model-id>"` for LM Studio.
    """

    resolved_model = resolve_model(
        model,
        lmstudio_base_url=lmstudio_base_url,
        lmstudio_api_key=lmstudio_api_key,
        lmstudio_model=lmstudio_model,
    )
    agent = Agent(
        resolved_model,
        deps_type=GameDeps,
        output_type=SongQuestion,
        instructions=(
            "You are a song quizmaster. Call the `make_song_question` tool exactly once. "
            "Return the tool data unchanged as the final structured output. "
            "Do not invent, quote, or complete copyrighted lyrics."
        ),
    )

    @agent.tool
    def make_song_question(ctx: RunContext[GameDeps]) -> SongQuestion:
        """Build the current round from the complex game context."""

        return ctx.deps.to_question()

    return agent


def resolve_model(
    model: str,
    *,
    lmstudio_base_url: str = DEFAULT_LMSTUDIO_BASE_URL,
    lmstudio_api_key: str = "lm-studio",
    lmstudio_model: str = DEFAULT_LMSTUDIO_MODEL,
) -> FunctionModel | OpenAIChatModel | str:
    if model in LOCAL_MODEL_NAMES:
        return FunctionModel(_local_model, model_name="local-song-quiz")

    if model in LMSTUDIO_MODEL_NAMES:
        return create_lmstudio_model(
            model_name=lmstudio_model,
            base_url=lmstudio_base_url,
            api_key=lmstudio_api_key,
        )

    if model.startswith("lmstudio:") or model.startswith("lm-studio:"):
        _, model_name = model.split(":", maxsplit=1)
        return create_lmstudio_model(
            model_name=model_name,
            base_url=lmstudio_base_url,
            api_key=lmstudio_api_key,
        )

    return model


def create_lmstudio_model(
    *,
    model_name: str,
    base_url: str = DEFAULT_LMSTUDIO_BASE_URL,
    api_key: str = "lm-studio",
) -> OpenAIChatModel:
    return OpenAIChatModel(
        model_name,
        provider=OpenAIProvider(base_url=base_url, api_key=api_key),
        profile=OpenAIModelProfile(
            openai_supports_strict_tool_definition=False,
            openai_supports_tool_choice_required=False,
        ),
        settings=OpenAIChatModelSettings(temperature=0.0, max_tokens=800),
    )


def build_song_question(
    deps: GameDeps,
    model: str = "local",
    *,
    lmstudio_base_url: str = DEFAULT_LMSTUDIO_BASE_URL,
    lmstudio_api_key: str = "lm-studio",
    lmstudio_model: str = DEFAULT_LMSTUDIO_MODEL,
) -> SongQuestion:
    """Run the Pydantic-AI agent and return one structured quiz question."""

    agent = create_song_agent(
        model,
        lmstudio_base_url=lmstudio_base_url,
        lmstudio_api_key=lmstudio_api_key,
        lmstudio_model=lmstudio_model,
    )
    result = agent.run_sync(
        "Create the next guess-the-song round from the provided dependencies.",
        deps=deps,
    )
    return result.output


def build_host_line(
    _question: SongQuestion,
    model: str,
    *,
    lmstudio_base_url: str = DEFAULT_LMSTUDIO_BASE_URL,
    lmstudio_api_key: str = "lm-studio",
    lmstudio_model: str = DEFAULT_LMSTUDIO_MODEL,
) -> str:
    """Ask a real model for a tiny host line without relying on tool calling."""

    resolved_model = resolve_model(
        model,
        lmstudio_base_url=lmstudio_base_url,
        lmstudio_api_key=lmstudio_api_key,
        lmstudio_model=lmstudio_model,
    )
    host_agent = Agent(
        resolved_model,
        instructions=(
            "You are a concise music quiz host. Write one short sentence, "
            "max 18 words. Do not reveal the song title or artist."
        ),
    )
    result = host_agent.run_sync(
        "Invite the player to guess a song from five clues and two artist options."
    )
    return single_line(str(result.output))


def single_line(text: str) -> str:
    return " ".join(text.strip().split())
