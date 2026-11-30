"""The interface RVSA needs from a learner. Exactness (Theorem 1) requires that
`train_slice` is a deterministic function of (state, batches, context_state, seed)."""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Protocol

from ..regions import View


class Trainer(Protocol):
    def init_state(self, component: int, seed: int) -> Any:
        """Fresh adapter (+ head) for component 0 (context) or 1..S (shards)."""

    def train_slice(
        self,
        state: Any,
        batches: Iterable[List[View]],
        context_state: Optional[Any],
        seed: int,
    ) -> Any:
        """Run one slice's optimisation steps. For shards, `context_state` is A0 (+h0),
        frozen. For the context component it is None."""

    def serialize(self, state: Any) -> bytes: ...

    def deserialize(self, blob: bytes) -> Any: ...

    def aggregate(self, context_state: Any, shard_states: Dict[int, Any], mode: str) -> Any:
        """Gamma: deterministic combination into the deployed model."""

    def serialize_model(self, model: Any) -> bytes: ...

    def spec(self) -> str:
        """Hyper-parameters and code version; committed in the model commitment."""
