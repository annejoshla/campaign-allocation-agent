"""Expose the implementation package when running modules from the repo root."""

from pathlib import Path

__path__ = [str(Path(__file__).resolve().parents[1] / "code" / "agent")]
