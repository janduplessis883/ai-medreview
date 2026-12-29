"""Keep the dashboard transcript tied to the reviews supplied to the model."""

from collections.abc import MutableMapping
from hashlib import sha256


def sync_chat_history(state: MutableMapping, context: str | None) -> None:
    if context is None:
        state.pop("chat_scope", None)
        state.pop("chat_messages", None)
        return

    scope = sha256(context.encode("utf-8")).hexdigest()
    if state.get("chat_scope") != scope:
        state["chat_scope"] = scope
        state["chat_messages"] = []
