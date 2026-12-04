
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from psycopg import sql

from support.api import create_app
from support.models import RulesModel
from support.settings import TEST_DB
from support.workflow import Store


ALICE = {"X-API-Key": "a"}
BOB = {"X-API-Key": "b"}
REVIEWER = {"X-API-Key": "r"}


@pytest.fixture
def client():
    schema = f"test_api_{uuid4().hex}"
    store = Store(TEST_DB, schema=schema)

    app = create_app(
        store=store,
        model=RulesModel(),
        graph=False,
        keys={"alice": "a", "bob": "b", "reviewer": "r"},
    )

    try:
        with TestClient(app) as client:
            yield client
    finally:
        with store.connect() as db:
            db.execute(
                sql.SQL("DROP SCHEMA {} CASCADE").format(
                    sql.Identifier(schema)
                )
            )


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["model"] == "rules-demo"


def test_ticket_validation(client):
    response = client.post(
        "/tickets",
        json={"text": "refund ORD-1003"},
    )
    assert response.status_code == 401

    response = client.post(
        "/tickets",
        headers=ALICE,
        json={"text": "  "},
    )
    assert response.status_code == 422


def test_customer_access(client):
    response = client.post(
        "/tickets",
        headers=ALICE,
        json={"text": "refund ORD-1003"},
    )

    assert response.status_code == 201

    case_id = response.json()["case_id"]

    response = client.get(f"/tickets/{case_id}", headers=BOB)
    assert response.status_code == 404

    response = client.get("/reviews", headers=ALICE)
    assert response.status_code == 403

    response = client.post(
        f"/reviews/{case_id}",
        headers=ALICE,
        json={"approve": True},
    )
    assert response.status_code == 403


def test_ticket_approval(client):
    response = client.post(
        "/tickets",
        headers=ALICE,
        json={"text": "refund ORD-1003"},
    )

    assert response.status_code == 201

    case = response.json()
    case_id = case["case_id"]

    assert case["status"] == "awaiting_approval"

    response = client.get("/reviews", headers=REVIEWER)

    assert response.status_code == 200
    assert len(response.json()) == 1
    assert response.json()[0]["case_id"] == case_id

    response = client.post(
        f"/reviews/{case_id}",
        headers=REVIEWER,
        json={"approve": True},
    )

    assert response.status_code == 200
    assert response.json()["status"] == "completed"

    response = client.post(
        f"/reviews/{case_id}",
        headers=REVIEWER,
        json={"approve": True},
    )
    assert response.status_code == 409

    response = client.get(f"/tickets/{case_id}", headers=ALICE)

    assert response.status_code == 200
    assert response.json()["status"] == "completed"

    response = client.get("/metrics", headers=REVIEWER)

    assert response.status_code == 200
    assert response.json()["cases"] == 1


