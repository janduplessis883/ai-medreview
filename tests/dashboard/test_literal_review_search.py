def test_literal_review_search(dashboard):
    app = dashboard
    for query, count in [("(", 1), (".", 1), ("c++", 1), ("   ", 2)]:
        app.text_input[0].set_value(query).run()
        assert not app.exception
        assert f"{count} matching reviews" in [c.value for c in app.caption]
