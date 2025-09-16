"""Importability checks for the CLI driver."""
from __future__ import annotations

import importlib


class TestGRIDDeseason:
    """Smoke test class for the GRID_deseason module."""

    @classmethod
    def setup_class(cls) -> None:
        """Store module path used across tests."""
        cls.mod_path = "os_l3_publication.GRID_deseason"

    def test_cli_importable(self) -> None:
        """Module should import and expose `main`."""
        mod = importlib.import_module(self.mod_path)
        assert hasattr(mod, "main")
