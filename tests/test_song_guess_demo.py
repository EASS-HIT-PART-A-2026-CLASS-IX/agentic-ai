from __future__ import annotations

from pydantic_ai import ToolCallPart, capture_run_messages

from pydantic_ai.models.openai import OpenAIChatModel

from song_guess_demo.agent import GameDeps, build_song_question, resolve_model
from song_guess_demo.catalog import get_catalog
from song_guess_demo.cli import normalize_lmstudio_base_url


def test_catalog_contains_at_least_60_safe_examples() -> None:
    catalog = get_catalog()

    assert len(catalog) >= 60
    assert {song.artist for song in catalog} >= {
        "Omer Adam",
        "Taylor Swift",
        "Britney Spears",
        "Michael Jackson",
        "Netta",
        "Noa Kirel",
        "BTS",
        "BLACKPINK",
    }
    assert all(len(song.clue_lines) == 5 for song in catalog)
    assert len({song.song_id for song in catalog}) == len(catalog)
    assert len({(song.title, song.artist) for song in catalog}) == len(catalog)
    assert all(song.artist != song.decoy_artist for song in catalog)
    assert all(clue for song in catalog for clue in song.clue_lines)


def test_local_agent_uses_tool_context_to_build_question() -> None:
    song = get_catalog()[0]
    deps = GameDeps(
        player_name="Tester",
        round_number=1,
        catalog_size=len(get_catalog()),
        selected_song=song,
        artist_options=(song.decoy_artist, song.artist),
    )

    with capture_run_messages() as messages:
        question = build_song_question(deps, model="local")

    tool_calls = [
        part
        for message in messages
        for part in message.parts
        if isinstance(part, ToolCallPart) and part.tool_name == "make_song_question"
    ]

    assert tool_calls
    assert question.round_number == 1
    assert question.question.startswith("Tester,")
    assert question.artist_options == [song.decoy_artist, song.artist]
    assert question.correct_artist == song.artist
    assert question.song_title == song.title


def test_lmstudio_model_alias_builds_openai_compatible_model() -> None:
    model = resolve_model(
        "lmstudio:gemma-3-270m-it-mlx",
        lmstudio_base_url="http://localhost:1234/v1",
        lmstudio_api_key="test-key",
    )

    assert isinstance(model, OpenAIChatModel)
    assert model.model_name == "gemma-3-270m-it-mlx"


def test_lmstudio_base_url_accepts_host_without_v1() -> None:
    assert normalize_lmstudio_base_url("http://localhost:1234") == "http://localhost:1234/v1"
