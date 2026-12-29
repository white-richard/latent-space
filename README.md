# Latent Space

Lightly organized ML code I've written or gathered,
including a substantial amount of third-party code.

## Setup

Requires Python 3.10 or later and [uv](https://docs.astral.sh/uv/).

```bash
git submodule update --init --recursive
uv sync --all-extras
```

Optional dependencies are defined in [pyproject.toml](pyproject.toml).

## Tests

```bash
uv run --all-extras pytest tests -q
```
