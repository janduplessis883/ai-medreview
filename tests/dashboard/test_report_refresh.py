from unittest.mock import Mock

from ai_medreview import monthly_report


def test_download_invalidated_when_selected_review_changes(monkeypatch, dashboard):
    generate = Mock(return_value=b"%PDF-test")
    monkeypatch.setattr(monthly_report, "generate_monthly_report_pdf", generate)
    app = dashboard
    app.button(key="generate_monthly_report").click().run(timeout=30)
    assert app.download_button

    original_filter = monthly_report.filter_report_reviews
    changed = False

    def refreshed_reviews(df, surgery, month):
        refreshed = df.copy()
        mask = refreshed["surgery"] == surgery
        if changed:
            selected = original_filter(df, surgery, month)
            refreshed.loc[selected.index[0], "review"] = "Updated feedback"
        else:
            refreshed.loc[~mask, "review"] = "Unrelated update"
        return original_filter(refreshed, surgery, month)

    monkeypatch.setattr(monthly_report, "filter_report_reviews", refreshed_reviews)
    app.run(timeout=30)
    assert app.download_button
    changed = True
    app.run(timeout=30)
    assert not app.exception
    assert not app.download_button
    generate.assert_called_once()
