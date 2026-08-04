# Contributing to SWA-ASK

Thank you for your interest in contributing to SWA-ASK! This document
describes the workflow and conventions for this project.

## 📋 Table of Contents

- [Development Setup](#development-setup)
- [Code Style](#code-style)
- [Testing](#testing)
- [Pull Request Workflow](#pull-request-workflow)
- [Project Structure](#project-structure)

---

## Development Setup

```bash
# Clone the repository
git clone https://github.com/smart-orbit/swa-ask.git
cd swa-ask

# Install in editable mode with dev dependencies
pip install -e ".[dev]"
```

> **Note:** `orekit` requires Java (JRE >= 11). Install it separately:
> ```bash
> sudo apt install default-jre   # Ubuntu/Debian
> brew install openjdk           # macOS
> ```

---

## Code Style

This project uses:

| Tool       | Purpose              | Config          |
|------------|----------------------|-----------------|
| **Ruff**   | Linting              | `pyproject.toml`|
| **Black**  | Code formatting      | `pyproject.toml`|
| **isort**  | Import sorting       | `pyproject.toml`|

Before committing, run:

```bash
# Format code
black swa_ask/ tests/ scripts/
isort swa_ask/ tests/ scripts/

# Lint
ruff check swa_ask/ tests/ scripts/
```

### Conventions

- Use **type hints** on all public functions.
- Use **`logging`** module instead of `print()` for runtime output.
- Keep functions **under 80 lines** where possible.
- Document complex logic with **docstrings** (Google style).

---

## Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=swa_ask --cov-report=term-missing

# Run a specific test file
pytest tests/test_config.py
```

Tests that require Orekit are marked and can be skipped in CI environments
where Orekit is not installed.

---

## Pull Request Workflow

1. **Fork** the repository and create a feature branch:
   ```bash
   git checkout -b feature/my-new-feature
   ```

2. **Write tests** for your changes.

3. **Ensure all checks pass**:
   ```bash
   ruff check swa_ask/ tests/
   black --check swa_ask/ tests/
   pytest
   ```

4. **Commit** with a clear message:
   ```bash
   git commit -m "feat: add support for GCRS frame conversion"
   ```

   Use [Conventional Commits](https://www.conventionalcommits.org/):
   - `feat:` — new feature
   - `fix:` — bug fix
   - `docs:` — documentation only
   - `refactor:` — code restructuring
   - `test:` — test additions/changes

5. **Open a Pull Request** and describe your changes.

---

## Project Structure

```
SWA-ASK/
├── swa_ask/              # Importable Python package
│   ├── __init__.py
│   ├── config.py         # All tunable parameters
│   ├── callbacks.py      # TensorBoard callback
│   ├── train.py          # SAC training logic
│   ├── eval.py           # Evaluation logic
│   └── envs/
│       ├── __init__.py
│       ├── core_env.py   # OrbitZoo-based core environment
│       └── hybrid_env.py # SB3/Gymnasium wrapper
├── scripts/              # CLI entry points & batch scripts
│   └── train_all_modes.sh
├── tests/                # Unit tests
├── data/                 # Date configuration files
├── pyproject.toml        # Build config + tool settings
├── requirements.txt      # Pinned dependencies (alternative)
├── CONTRIBUTING.md
├── LICENSE
└── README.md
```

---

## Questions?

Feel free to open an [issue](https://github.com/smart-orbit/swa-ask/issues)
for any questions or suggestions.
