import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "live_llm: opt-in tests executing against a real configured LLM endpoint via llm.py",
    )
