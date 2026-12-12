##########################################################################################
# tests/conftest.py
##########################################################################################
"""Shared pytest fixtures for the psiops test suite."""

from collections.abc import Iterator

import pytest

from psiops import _filter
from psiops._filter import _use_shortcuts


@pytest.fixture(autouse=True)
def _restore_shortcuts() -> Iterator[None]:
    """Restore the global shortcut setting after every test.

    Many tests toggle the module-level `_use_shortcuts` flag to exercise both the
    optimized and the general code paths. Restoring it here keeps individual tests
    independent so they can be run in any order or in parallel.
    """

    saved = _use_shortcuts()
    yield
    _use_shortcuts(saved)


@pytest.fixture(autouse=True)
def _restore_memory_limit() -> Iterator[None]:
    """Restore the process-wide memory-limit setting after every test.

    Several tests call `set_memory_limit()` to force the layered and tiled filter code
    paths. Restoring the raw module attribute here keeps individual tests independent so
    they can be run in any order or in parallel, mirroring `_restore_shortcuts`. (The
    `memory_limit()` context manager restores itself.)
    """

    saved = _filter._GLOBAL_SETTINGS
    yield
    _filter._GLOBAL_SETTINGS = saved


@pytest.fixture(params=[False, True], ids=['no_shortcuts', 'shortcuts'])
def shortcuts(request: pytest.FixtureRequest) -> bool:
    """Parametrize a test over both shortcut settings.

    A test that takes this fixture runs twice: once with shortcut optimizations
    disabled and once with them enabled. The global flag is restored afterward by
    the autouse `_restore_shortcuts` fixture.
    """

    _use_shortcuts(request.param)
    return request.param

##########################################################################################
