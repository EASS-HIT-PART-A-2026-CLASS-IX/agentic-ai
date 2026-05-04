from __future__ import annotations

import argparse
import os
import random
from collections.abc import Sequence

import httpx

from song_guess_demo.agent import (
    DEFAULT_LMSTUDIO_BASE_URL,
    DEFAULT_LMSTUDIO_MODEL,
    GameDeps,
    SongQuestion,
    build_host_line,
    build_song_question,
)
from song_guess_demo.catalog import SongExample, get_catalog


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    catalog = list(get_catalog())

    if args.list_songs:
        list_songs(catalog)
        return

    if args.check_lmstudio:
        check_lmstudio(args.lmstudio_base_url, args.lmstudio_api_key)
        return

    rng = random.Random(args.seed)
    rng.shuffle(catalog)
    rounds = min(args.rounds, len(catalog))
    score = 0
    lmstudio_model = selected_lmstudio_model(args)

    if lmstudio_model is not None:
        ensure_lmstudio_model_available(
            args.lmstudio_base_url,
            args.lmstudio_api_key,
            lmstudio_model,
        )

    print("Guess the Song - Pydantic-AI CLI")
    print("Five paraphrased lyric-style clues. Pick the artist.")
    print(model_label(args))

    for round_number, song in enumerate(catalog[:rounds], start=1):
        options = make_artist_options(song, rng)
        deps = GameDeps(
            player_name=args.player,
            round_number=round_number,
            catalog_size=len(catalog),
            selected_song=song,
            artist_options=options,
        )
        question_model = "local" if lmstudio_model is not None else args.model
        question = build_song_question(
            deps,
            model=question_model,
            lmstudio_base_url=args.lmstudio_base_url,
            lmstudio_api_key=args.lmstudio_api_key,
            lmstudio_model=args.lmstudio_model,
        )

        print(f"\nRound {round_number}/{rounds}")
        if lmstudio_model is not None:
            host_line = make_lmstudio_host_line(args, question)
            if host_line:
                print(f"Host: {host_line}")
        print(question.question)
        for index, clue in enumerate(question.clue_lines, start=1):
            print(f"  {index}. {clue}")

        print("\nArtists:")
        for index, artist in enumerate(question.artist_options, start=1):
            print(f"  {index}. {artist}")

        choice = choose_answer(question.artist_options, question.correct_artist, demo=args.demo)
        if question.artist_options[choice - 1] == question.correct_artist:
            score += 1
            print(f"Correct. It was {question.song_title} by {question.correct_artist}.")
        else:
            print(f"Wrong. It was {question.song_title} by {question.correct_artist}.")

    print(f"\nFinal score: {score}/{rounds}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Guess the song from five clue lines and two artist options."
    )
    parser.add_argument(
        "--rounds",
        type=positive_int,
        default=5,
        help="Number of rounds to play.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed for repeatable rounds.")
    parser.add_argument("--player", default="Player", help="Name used in the Pydantic-AI context object.")
    parser.add_argument(
        "--model",
        default=os.getenv("PYDANTIC_AI_MODEL", "local"),
        help=(
            "Pydantic-AI model string, 'local', 'lmstudio', "
            "or 'lmstudio:<model-id>'."
        ),
    )
    parser.add_argument(
        "--lmstudio-base-url",
        default=os.getenv("LMSTUDIO_BASE_URL", DEFAULT_LMSTUDIO_BASE_URL),
        type=normalize_lmstudio_base_url,
        help="LM Studio OpenAI-compatible base URL. Default: http://localhost:1234/v1",
    )
    parser.add_argument(
        "--lmstudio-model",
        default=os.getenv("LMSTUDIO_MODEL", DEFAULT_LMSTUDIO_MODEL),
        help="LM Studio model id to use when --model lmstudio is selected.",
    )
    parser.add_argument(
        "--lmstudio-api-key",
        default=os.getenv("LMSTUDIO_API_KEY", "lm-studio"),
        help="API key sent to LM Studio when authentication is enabled.",
    )
    parser.add_argument("--demo", action="store_true", help="Auto-answer correctly for non-interactive demos.")
    parser.add_argument(
        "--check-lmstudio",
        action="store_true",
        help="List models exposed by the LM Studio local server and exit.",
    )
    parser.add_argument("--list-songs", action="store_true", help="Print the built-in catalog and exit.")
    return parser.parse_args(argv)


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be 1 or greater")
    return parsed


def normalize_lmstudio_base_url(value: str) -> str:
    normalized = value.rstrip("/")
    if normalized.endswith("/v1"):
        return normalized
    return f"{normalized}/v1"


def model_label(args: argparse.Namespace) -> str:
    lmstudio_model = selected_lmstudio_model(args)
    if lmstudio_model is not None:
        return f"Model: LM Studio {lmstudio_model} at {args.lmstudio_base_url}"
    return f"Model: {args.model}"


def selected_lmstudio_model(args: argparse.Namespace) -> str | None:
    if args.model in {"lmstudio", "lm-studio"}:
        return args.lmstudio_model
    if args.model.startswith("lmstudio:") or args.model.startswith("lm-studio:"):
        return args.model.split(":", maxsplit=1)[1]
    return None


def ensure_lmstudio_model_available(base_url: str, api_key: str, model_id: str) -> None:
    models = fetch_lmstudio_models(base_url, api_key)
    if model_id in models:
        return

    available = "\n".join(f"  - {model}" for model in models) or "  <none>"
    raise SystemExit(
        f"LM Studio is reachable, but `{model_id}` is not loaded/exposed.\n"
        "Load the model in LM Studio or pass one of these ids:\n"
        f"{available}"
    )


def make_lmstudio_host_line(args: argparse.Namespace, question: SongQuestion) -> str:
    try:
        return build_host_line(
            question,
            args.model,
            lmstudio_base_url=args.lmstudio_base_url,
            lmstudio_api_key=args.lmstudio_api_key,
            lmstudio_model=args.lmstudio_model,
        )
    except Exception as exc:
        print(f"Host: LM Studio host line skipped ({exc}).")
        return ""


def check_lmstudio(base_url: str, api_key: str) -> None:
    models = fetch_lmstudio_models(base_url, api_key)
    if not models:
        print("LM Studio is reachable, but it did not return any models.")
        return

    print(f"LM Studio models at {base_url}:")
    for model in models:
        print(f"  - {model}")


def fetch_lmstudio_models(base_url: str, api_key: str) -> list[str]:
    try:
        response = httpx.get(
            f"{base_url}/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=5,
        )
        response.raise_for_status()
    except httpx.HTTPError as exc:
        raise SystemExit(
            "Could not reach LM Studio. Start the local server in LM Studio's "
            f"Developer tab, then retry. URL checked: {base_url}/models\n{exc}"
        ) from exc

    models = response.json().get("data", [])
    return [model["id"] for model in models if "id" in model]


def make_artist_options(song: SongExample, rng: random.Random) -> tuple[str, str]:
    options = [song.artist, song.decoy_artist]
    rng.shuffle(options)
    return (options[0], options[1])


def choose_answer(options: Sequence[str], correct_artist: str, *, demo: bool = False) -> int:
    if demo:
        choice = options.index(correct_artist) + 1
        print(f"\nYour answer: {choice}")
        return choice

    while True:
        raw = input("\nYour answer (1 or 2, q to quit): ").strip().lower()
        if raw == "q":
            raise SystemExit(0)
        if raw in {"1", "2"}:
            return int(raw)
        print("Please enter 1, 2, or q.")


def list_songs(catalog: Sequence[SongExample]) -> None:
    for index, song in enumerate(catalog, start=1):
        print(f"{index:2}. {song.title} - {song.artist}")


if __name__ == "__main__":
    main()
