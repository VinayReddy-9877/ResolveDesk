import json

import pytest

from support.models import route_prediction


@pytest.mark.parametrize("raw,text,expected,valid", [
    ('{"intents": ["get_refund"]}', "I would like a refund for ORD-1003.", "get_refund", True),
    ('{"intents": ["cancel_order"]}', "Please cancel ORD-1001.", "cancel_order", True),
    ('{"intents": ["cancel_order"]}', "Please do not cancel my order.", "unknown", True),
    ('{"intents": ["get_refund"]}', "I love this book.", "unknown", True),
    ('{"intents": ["track_order", "delivery_delay"]}', "Where is my order?", "unknown", True),
    ('{"intents": ["delivery_delay"]}', "My package is late.", "delivery_delay", True),
    ('{"intents": ["invalid"]}', "Hello", "unknown", False),
    ('not JSON', "Hello", "unknown", False),
    ('{"intents": []}', "Hello", "unknown", True),
    ('{"intents": ["get_refund"], "tool": "refund"}', "Please refund me.", "unknown", False),
])
def test_routing(raw, text, expected, valid):
    intent, is_valid, _, _ = route_prediction(raw, text)
    assert (intent, is_valid) == (expected, valid)


def test_multiple_intents_preserved_for_review():
    raw = json.dumps({"intents": ["delivery_delay", "order_not_received"]})
    intent, valid, candidates, reason = route_prediction(raw, "My order is late.")
    assert intent == "unknown"
    assert valid
    assert candidates == ["delivery_delay", "order_not_received"]
    assert reason == "multiple_or_no_intents"
