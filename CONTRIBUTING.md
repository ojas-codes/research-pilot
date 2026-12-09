# Contributing to ResearchPilot

Thank you for contributing! ResearchPilot uses a `src` package layout, strict type checking,
automated security linting, and offline retrieval regression gates.

## Local Development Setup

```bash
git clone https://github.com/ojas-codes/research-pilot.git
cd research-pilot
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[api,dense,ui,dev]"
pre-commit install
```

## Quality Checks

Run the full check suite before opening a pull request:

```bash
make check           # ruff lint + mypy + pytest (>= 85% coverage gate)
make eval-retrieval  # offline retrieval benchmark + regression gate
```

## Guidelines

- **Offline-first tests**: Unit tests must never make live Anthropic API calls. Use the
  `FakeClaude` client and `HashEmbedder` in `tests/conftest.py`.
- **Typing & style**: All functions under `src/research_pilot` require complete type annotations
  (`mypy`) and must pass `ruff check` (including Bandit security rules `S`) and `ruff format`.
- **Evaluation changes**: Any change to chunking, tokenization, embeddings, or reranking must
  include an updated retrieval benchmark report (`rp eval retrieval --rerank`).
- **Pull requests**: Keep commits focused and explain the engineering trade-offs behind design changes.
