import pytest

import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest


@pytest.fixture
def dashboard(monkeypatch):
    reviews = pd.DataFrame({
        "time": ["2026-01-01", "2026-01-02"],
        "review": ["Call (today)", "C++."],
        "surgery": ["A", "B"],
        "rating_score": 5,
        "jev_sentiment": "Positive",
        "jev_primary_topic": "Access",
        "jev_secondary_topics": "",
        "jev_staff_group": "Reception",
        "jev_primary_topic_confidence": 0.9,
        "jev_staff_group_confidence": 0.9,
        "jev_sentiment_confidence": 0.9,
        "jev_sentiment_strength": 2,
        "jev_actionability": 1,
        "jev_urgency": 1,
        "jev_clinical_safety_concern": False,
        "jev_dignity_or_inclusion_concern": False,
        "jev_leaving_risk": False,
    })
    st.cache_data.clear()
    monkeypatch.setattr(pd, "read_csv", lambda *args, **kwargs: reviews.copy())
    try:
        app = AppTest.from_file("../../streamlit_app.py", default_timeout=15).run()
        assert not app.exception
        yield app
    finally:
        st.cache_data.clear()
