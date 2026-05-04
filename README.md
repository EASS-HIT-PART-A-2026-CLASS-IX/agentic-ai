# Pydantic-AI Song Guess CLI

A small `uv` project that demonstrates passing a complex context object into a Pydantic-AI agent with `deps_type` and reading it inside a tool with `RunContext`.

The game has 60+ built-in rounds. Each round shows five lyric-style clues and two possible artists. The player chooses the artist, and the CLI reveals the song title.

The included clues are paraphrased prompts, not copied song lyrics.

## Run

```bash
uv sync
uv run song-guess
```

Run a non-interactive demo round:

```bash
uv run song-guess --rounds 1 --demo
```

Use a real model instead of the local deterministic model:

```bash
export GOOGLE_API_KEY="..."
uv run song-guess --model google-gla:gemini-2.5-flash
```

or:

```bash
export OPENAI_API_KEY="..."
uv run song-guess --model openai:gpt-5.2
```

Use LM Studio:

1. Open LM Studio.
2. Download and load the model, for example `gemma-3-270m-it-mlx`.
3. Start the local server from the Developer tab. The default OpenAI-compatible base URL is `http://localhost:1234/v1`.
4. Check the model id exposed by LM Studio:

```bash
uv run song-guess --check-lmstudio
```

5. Run the game with that model id:

```bash
uv run song-guess --model lmstudio
```

Equivalent shorthand:

```bash
uv run song-guess --model lmstudio:gemma-3-270m-it-mlx
```

Environment variables are also supported:

```bash
export LMSTUDIO_BASE_URL="http://localhost:1234/v1"
export LMSTUDIO_MODEL="gemma-3-270m-it-mlx"
uv run song-guess --model lmstudio
```

## What to Look At

- `GameDeps` is the complex context object passed through `deps=...`.
- `create_song_agent(..., deps_type=GameDeps)` tells Pydantic-AI what dependency type the agent expects.
- `make_song_question(ctx: RunContext[GameDeps])` reads the live round data via `ctx.deps`.
- The default `local` model is a Pydantic-AI `FunctionModel`, so the demo works without an API key while still executing the agent tool path.
- In CLI mode, `lmstudio` uses `OpenAIChatModel` with `OpenAIProvider(base_url="http://localhost:1234/v1")` for the short host line. The structured question still uses the local Pydantic-AI `FunctionModel` so tiny models like Gemma 270M do not have to perform tool calling or structured output.

## Test

```bash
uv run pytest
```

# agentic-ai
