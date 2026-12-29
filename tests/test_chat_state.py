from ai_medreview.chat_state import sync_chat_history


def test_chat_history_follows_the_reviews_sent_to_the_model():
    state = {}
    original = "Surgery A: first review"
    sync_chat_history(state, original)
    state["chat_messages"].append("Answer about A")

    sync_chat_history(state, original)
    assert state["chat_messages"] == ["Answer about A"]

    for context in (
        "Surgery B: first review",
        "Surgery B: edited review",
        "Surgery B: edited review, second review",
    ):
        sync_chat_history(state, context)
        assert state["chat_messages"] == []
        state["chat_messages"].append("Answer")


def test_empty_selection_clears_history_even_if_the_same_reviews_return():
    state = {"other": True}
    sync_chat_history(state, "Surgery A")
    state["chat_messages"].append("Answer")
    sync_chat_history(state, None)
    assert state == {"other": True}

    sync_chat_history(state, "Surgery A")
    assert state["chat_messages"] == []
