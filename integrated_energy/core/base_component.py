from abc import ABC, abstractmethod
from typing import Mapping


class PhysicalComponent(ABC):
    """Minimal stateful device contract; it intentionally has no Gym/RL API."""

    @abstractmethod
    def reset(self, initial_state: Mapping[str, object] | None = None) -> dict: ...

    @abstractmethod
    def step(self, command: object, inputs: object, dt_hours: float) -> dict: ...

    @abstractmethod
    def get_state(self) -> dict: ...
