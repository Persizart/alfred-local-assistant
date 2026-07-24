from __future__ import annotations


def main() -> int:
    from desktop.app import main as run_desktop

    return run_desktop()


__all__ = ["main"]