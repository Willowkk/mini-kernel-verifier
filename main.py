"""Compatibility entry point for ``python main.py``.

The installed command is ``mini-kv`` and the module entry point is
``python -m mini_kv``.
"""

from mini_kv.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
