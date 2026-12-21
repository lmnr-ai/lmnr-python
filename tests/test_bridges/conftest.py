"""Shared fixtures for the bridges' `test_initialize.py` files.

They check what `Laminar.initialize(bridges=[...])` changes in Laminar's own
setup, with `init_tracing` mocked: the arguments `initialize` derives from the
bridges, not real tracing.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Mapping
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from lmnr.opentelemetry_lib.bridges import uninstall_bridges
from lmnr.opentelemetry_lib.tracing.context import set_inherit_global_context
from lmnr.sdk.laminar import Laminar


@pytest.fixture
def init_tracing(
    monkeypatch: pytest.MonkeyPatch, laminar_state: None
) -> Generator[MagicMock, None, None]:
    """`lmnr.sdk.laminar.init_tracing`, mocked, with Laminar uninitialized.
    Teardown removes the installed bridges and their global-context switch."""
    monkeypatch.setattr(Laminar, "_Laminar__initialized", False)
    with patch("lmnr.sdk.laminar.init_tracing") as mock:
        yield mock
    uninstall_bridges()
    set_inherit_global_context(False)


@pytest.fixture
def init_kwargs(init_tracing: MagicMock) -> Callable[[], Mapping[str, Any]]:
    """The kwargs of the one `init_tracing` call made by `initialize`."""

    def kwargs() -> Mapping[str, Any]:
        init_tracing.assert_called_once()
        return init_tracing.call_args.kwargs

    return kwargs
