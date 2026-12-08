"""``python -m voicebatch`` entry point (forwards to :mod:`voicebatch.cli`)."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
