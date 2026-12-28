"""Execute the current dashboard pages against the API without loading data locally."""

from __future__ import annotations

from streamlit.testing.v1 import AppTest

PAGES = {
    "overview": "overview_page",
    "graph_page": "graph_page",
    "predictions": "prediction_page",
    "transactions": "transaction_page",
}


def main() -> None:
    pages = [*PAGES.items(), ("transactions", "alerts_page")]
    for module, function in pages:
        app = AppTest.from_string(
            f"from fraud_detection.dashboard.{module} import {function}\n{function}()",
            default_timeout=60,
        ).run()
        assert not app.exception and not app.error, function
        if function == "graph_page":
            next(
                button for button in app.button if button.label == "Load graph"
            ).click().run()
            assert not app.exception and not app.error
        print(f"Dashboard page {function}: passed")


if __name__ == "__main__":
    main()
