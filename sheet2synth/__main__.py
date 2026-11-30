import sys

# Windows consoles default to cp1252: a video title with an emoji (or any
# character outside it) must not crash a conversion just by being printed.
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass

from .pipeline import main  # noqa: E402

main()
