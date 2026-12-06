"""Typed component registries for generators, contaminations, preprocessing, and estimators."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Generic, TypeVar

from lrdbench.interfaces import BaseContamination, BaseEstimator, BaseGenerator, BasePreprocessing

if TYPE_CHECKING:
    from lrdbench.schema import EstimatorSpec

T = TypeVar("T")


class Registry(Generic[T]):
    """Generic string-keyed registry storing named plugin or built-in components."""

    def __init__(self) -> None:
        """Initialise an empty component registry."""
        self._items: dict[str, T] = {}

    def register(self, name: str, obj: T) -> None:
        """Register ``obj`` under stripped key ``name``.

        Args:
            name: Non-empty registry key string.
            obj: Component instance or factory callable to store.

        Raises:
            ValueError: If ``name`` is empty after stripping whitespace.
        """
        key = name.strip()
        if not key:
            raise ValueError("registry name must be non-empty")
        self._items[key] = obj

    def get(self, name: str) -> T:
        """Retrieve a registered entry by exact key name.

        Args:
            name: Registered component identifier.

        Returns:
            Stored component instance or factory.

        Raises:
            KeyError: If ``name`` has not been registered.
        """
        if name not in self._items:
            raise KeyError(f"unknown registry entry: {name!r}")
        return self._items[name]

    def list(self) -> tuple[str, ...]:
        """Return all registered component keys in sorted order.

        Returns:
            Sorted tuple of registered names.
        """
        return tuple(sorted(self._items))


class GeneratorRegistry(Registry[BaseGenerator]):
    """Registry mapping family names to :class:`BaseGenerator` instances."""


class ContaminationRegistry(Registry[BaseContamination]):
    """Registry mapping operator names to :class:`BaseContamination` instances."""


class PreprocessingRegistry(Registry[BasePreprocessing]):
    """Registry mapping operator names to :class:`BasePreprocessing` instances."""


EstimatorBuilder = Callable[["EstimatorSpec"], BaseEstimator]


class EstimatorRegistry(Registry[EstimatorBuilder]):
    """Registry mapping estimator names to ``Callable[[EstimatorSpec], BaseEstimator]``."""

    pass
