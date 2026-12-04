
import pytest

from support.evaluate import evaluate
from support.models import RulesModel, parse_intent


@pytest.mark.parametrize("raw, expected", [
    ('{"intent": "track_order"}', ("track_order", True)),
    ('{"intent": "unknown"}', ("unknown", True)),
    ('{"intent": "send_money"}', ("unknown", False)),
    ('{"intent": []}', ("unknown", False)),
    ('{"intent": "get_refund", "approve": true}', ("unknown", False)),
    ('{"intent": null}', ("unknown", False)),
    ('{}', ("unknown", False)),
    ("not JSON", ("unknown", False)),
    ("[]", ("unknown", False)),
])
def test_intent_validation(raw, expected):
    assert parse_intent(raw) == expected


def test_metrics():
    rows = [
        {
            "id": "1",
            "text": "track my parcel",
            "intent": "track_order",
        },
        {
            "id": "2",
            "text": "hello",
            "intent": "get_refund",
        },
    ]

    metrics, predictions = evaluate(RulesModel(), rows)

    assert metrics["rows"] == 2
    assert metrics["accuracy"] == 0.5
    assert metrics["macro_f1"] == 0.5
    assert metrics["unknown_rate"] == 0.5
    assert metrics["valid_output_rate"] == 1.0

    assert len(predictions) == 2
    assert predictions[0]["predicted"] == "track_order"
    assert predictions[1]["predicted"] == "unknown"


