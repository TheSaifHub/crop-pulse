"""``python -m croppulse_api.reset``: start a fresh simulated session.

Removes simulated readings, simulated alerts and rule counters and sets every
simulated plot back to the normal scenario. Uploaded scans, saved snapshots and
comparisons, device records and trained models are preserved.
"""
from __future__ import annotations

from .config import load_settings
from .db import make_engine, make_session_factory
from .sensors import reset_simulated


def main() -> None:
    s = load_settings()
    engine = make_engine(s.db_path)
    with make_session_factory(engine)() as session:
        out = reset_simulated(session)
    engine.dispose()
    print(f"Simulated session reset: {out['readings_removed']} readings and {out['alerts_removed']} alerts removed; "
          "scans, comparisons, devices and models kept.")


if __name__ == "__main__":
    main()
