import pytest

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest


@pytest.fixture
def app(paths):
    return AppTest.from_file(str(paths.root / "app" / "dashboard.py"), default_timeout=60).run()


def metric(app, label):
    return next(m for m in app.metric if m.label == label)


def test_dashboard_opens_without_errors(app):
    assert not app.exception
    assert len(app.tabs) == 3


def test_choosing_an_event_type_changes_the_event(app):
    app.multiselect[0].select("demand").run()
    assert not app.exception
    assert app.selectbox[0].options[0] == "02 Apr 2025: US announces sweeping tariffs"
    assert metric(app, "Two-day move").value == "-6.7%"
    assert metric(app, "Unusual?").value == "Not clearly"


def test_price_range_follows_the_inputs(app):
    def low():
        return float(metric(app, "If the price falls to the low end").value.strip("$"))

    after_20_days = low()
    app.slider[1].set_value(1).run()
    assert low() > after_20_days
    app.number_input[0].set_value(50.0).run()
    assert 40 < low() < 50
    assert not app.exception
