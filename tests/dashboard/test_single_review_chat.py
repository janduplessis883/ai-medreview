def test_single_review_chat(dashboard):
    app = dashboard
    assert app.slider[0].max == 2
    app.multiselect[0].set_value(["A"]).run()
    assert not app.exception
    assert not app.slider
    assert app.chat_input
    app.multiselect[0].set_value([]).run()
    assert not app.exception
    assert not app.chat_input
    app.multiselect[0].set_value(["A", "B"]).run()
    assert app.slider[0].max == 2
