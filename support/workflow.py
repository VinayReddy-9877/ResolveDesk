"""Order lookups, support policies and simulated approvals."""
import re
import time
import uuid
from contextlib import contextmanager
from typing import TypedDict

import psycopg
from psycopg import sql
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from support.settings import INTENTS, REAL_INTENTS, UNKNOWN

ORDERS = [
    ("ORD-1001", "alice", "placed", "paid", 249900, 0),
    ("ORD-1002", "alice", "shipped", "paid", 499900, 0),
    ("ORD-1003", "alice", "delivered", "paid", 159900, 3),
    ("ORD-1004", "bob", "placed", "unpaid", 99900, 0),
    ("ORD-1005", "bob", "delivered", "paid", 799900, 21),
    ("ORD-1006", "alice", "placed", "unpaid", 89900, 0),
]
TOOLS = {
    "track_order": "lookup_order",
    "payment_issue": "lookup_payment",
    "track_refund": "lookup_refund",
    "get_refund": "check_refund",
    "cancel_order": "check_cancellation",
    "check_refund_policy": "refund_policy",
}

DEPARTMENTS = {
    "ORDER": "Order support",
    "PAYMENT": "Billing",
    "REFUND": "Billing",
    "INVOICE": "Billing",
    "DELIVERY": "Logistics",
    "SHIPPING_ADDRESS": "Logistics",
    "ACCOUNT": "Account support",
    "CONTACT": "Customer service",
    "CANCEL": "Order support",
    "FEEDBACK": "Customer service",
    "NEWSLETTER": "Account support",
}


class Store:
    def __init__(self, database, schema="public"):
        if not re.fullmatch(r"[a-z_][a-z0-9_]{0,62}", schema):
            raise ValueError("Invalid database schema name")

        self.database = database
        self.schema = schema

        with self.connect() as db:
            if schema != "public":
                db.execute(
                    sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(
                        sql.Identifier(schema)
                    )
                )

            db.execute("""
                CREATE TABLE IF NOT EXISTS orders (
                    id TEXT PRIMARY KEY,
                    customer TEXT NOT NULL,
                    status TEXT NOT NULL,
                    payment TEXT NOT NULL,
                    amount_paise INTEGER NOT NULL,
                    days_since_delivery INTEGER NOT NULL
                )
            """)

            db.execute("""
                CREATE TABLE IF NOT EXISTS cases (
                    id TEXT PRIMARY KEY,
                    customer TEXT NOT NULL,
                    order_id TEXT,
                    result JSONB NOT NULL,
                    status TEXT NOT NULL,
                    action TEXT,
                    created DOUBLE PRECISION NOT NULL,
                    reviewed DOUBLE PRECISION,
                    reviewer TEXT
                )
            """)

            db.execute("""
                CREATE TABLE IF NOT EXISTS events (
                    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                    case_id TEXT NOT NULL REFERENCES cases(id),
                    step TEXT NOT NULL,
                    detail TEXT NOT NULL,
                    created DOUBLE PRECISION NOT NULL
                )
            """)

            with db.cursor() as cursor:
                cursor.executemany(
                    """
                    INSERT INTO orders (
                        id, customer, status, payment,
                        amount_paise, days_since_delivery
                    )
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (id) DO NOTHING
                    """,
                    ORDERS,
                )

    @contextmanager
    def connect(self):
        with psycopg.connect(
            dbname=self.database,
            row_factory=dict_row,
            options=f"-c search_path={self.schema}",
            connect_timeout=10,
        ) as db:
            yield db

    def order(self, customer, order_id, db=None):
        if db is None:
            with self.connect() as conn:
                return self.order(customer, order_id, conn)

        return db.execute(
            "SELECT * FROM orders WHERE customer = %s AND id = %s",
            (customer, order_id),
        ).fetchone()

    def add_case(self, customer, order_id, result):
        case_id = uuid.uuid4().hex

        with self.connect() as db:
            db.execute(
                """
                INSERT INTO cases (
                    id, customer, order_id, result, status, action, created
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    case_id, customer, order_id, Jsonb(result),
                    result["status"], result["action"], time.time(),
                ),
            )

            for event in result["trace"]:
                self.event(db, case_id, event["step"], event["detail"])

        return self.case(case_id, customer)

    def event(self, db, case_id, step, detail):
        db.execute(
            "INSERT INTO events (case_id, step, detail, created) "
            "VALUES (%s, %s, %s, %s)",
            (case_id, step, detail, time.time()),
        )

    def case(self, case_id, customer=None):
        with self.connect() as db:
            # Read the case and its events from the same snapshot.
            db.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")

            if customer is None:
                row = db.execute(
                    "SELECT * FROM cases WHERE id = %s", (case_id,)
                ).fetchone()
            else:
                row = db.execute(
                    "SELECT * FROM cases WHERE id = %s AND customer = %s",
                    (case_id, customer),
                ).fetchone()

            if row is None:
                raise LookupError("Case not found")

            result = row["result"]
            result.update(
                case_id=case_id,
                customer=row["customer"],
                order_id=row["order_id"],
                status=row["status"],
                reviewer=row["reviewer"],
            )

            result["trace"] = db.execute(
                "SELECT step, detail FROM events WHERE case_id = %s ORDER BY id",
                (case_id,),
            ).fetchall()

            if row["reviewed"] is not None:
                result["message"] = result["trace"][-1]["detail"]

            return result

    def pending(self):
        with self.connect() as db:
            rows = db.execute(
                "SELECT id FROM cases WHERE status = 'awaiting_approval' "
                "ORDER BY created"
            ).fetchall()

        cases = [self.case(row["id"]) for row in rows]
        return [case for case in cases if case["status"] == "awaiting_approval"]

    def review(self, case_id, reviewer, approve):
        with self.connect() as db:
            db.execute("SET TRANSACTION ISOLATION LEVEL READ COMMITTED")

            # Lock both records so competing approvals cannot change the same order.
            row = db.execute(
                "SELECT * FROM cases WHERE id = %s FOR UPDATE",
                (case_id,),
            ).fetchone()

            if row is None:
                raise LookupError("Case not found")

            if row["status"] != "awaiting_approval":
                raise ValueError("Case is no longer awaiting approval")

            status = "rejected"
            detail = "Reviewer rejected the proposed action."

            if approve:
                order = db.execute(
                    "SELECT * FROM orders WHERE id = %s AND customer = %s FOR UPDATE",
                    (row["order_id"], row["customer"]),
                ).fetchone()
                action = row["action"]

                if order and eligible(order, action):
                    if action == "refund":
                        db.execute(
                            "UPDATE orders SET payment = 'refunded' "
                            "WHERE id = %s AND customer = %s",
                            (row["order_id"], row["customer"]),
                        )
                    elif action == "cancel":
                        db.execute(
                            """
                            UPDATE orders
                            SET status = 'cancelled',
                                payment = CASE
                                    WHEN payment = 'paid' THEN 'refunded'
                                    ELSE payment
                                END
                            WHERE id = %s AND customer = %s
                            """,
                            (row["order_id"], row["customer"]),
                        )

                    status = "completed"
                    detail = "Simulated action committed."
                else:
                    status = "escalated"
                    detail = "Order no longer meets the policy."

            db.execute(
                "UPDATE cases SET status = %s, reviewed = %s, reviewer = %s "
                "WHERE id = %s",
                (status, time.time(), reviewer, case_id),
            )
            self.event(db, case_id, "review", detail)

        return self.case(case_id)

    def metrics(self):
        with self.connect() as db:
            cases = db.execute("SELECT status, result FROM cases").fetchall()

        counts = {}
        models = {}
        invalid_outputs = 0

        for row in cases:
            status = row["status"]
            counts[status] = counts.get(status, 0) + 1

            result = row["result"]
            record = models.setdefault(
                result["model"], {"cases": 0, "latency_ms_total": 0}
            )
            record["cases"] += 1
            record["latency_ms_total"] += result["latency_ms"]
            invalid_outputs += not result["valid_output"]

        for record in models.values():
            record["mean_latency_ms"] = (
                record.pop("latency_ms_total") / record["cases"]
            )

        return {
            "cases": len(cases),
            "statuses": counts,
            "models": models,
            "invalid_outputs": invalid_outputs,
        }


def eligible(order, action):
    if action == "refund":
        return (
            order["status"] == "delivered"
            and order["payment"] == "paid"
            and 0 <= order["days_since_delivery"] <= 14
        )
    if action == "cancel":
        return order["status"] == "placed" and order["payment"] in ("paid", "unpaid")
    return False


def extract_order(text):
    matches = set(re.findall(r'\bORD-\d{4}\b', text.upper()))
    return next(iter(matches)) if len(matches) == 1 else None


def classify(model, text):
    details = {}
    categories = INTENTS
    if hasattr(model, "predict_details"):
        intent, valid, candidates, reason = model.predict_details(text)
        categories = REAL_INTENTS
        details = {
            "predicted_intents": candidates,
            "routing_reason": reason,
            "customer_message": text,
        }
    else:
        intent, valid = model.predict(text)

    if not isinstance(intent, str) or (
        intent not in categories and intent != UNKNOWN
    ):
        intent = UNKNOWN
        valid = False

    if not valid:
        intent = UNKNOWN

    category = categories.get(intent, "UNKNOWN")
    needs_review = (
        intent in ("payment_issue", "get_refund", "cancel_order", UNKNOWN)
        or details.get("routing_reason") == "manual_only_intent"
    )

    return {
        "intent": intent,
        "category": category,
        "department": DEPARTMENTS.get(category, "Customer service"),
        "priority": "review" if needs_review else "normal",
        "valid_output": valid,
        **details,
    }


class CaseState(TypedDict, total=False):
    text: str
    customer: str
    order_id: str | None
    result: dict
    tool: str


def process(store, model, customer, text, order_id=None, graph=False):
    start = time.perf_counter()
    found = extract_order(text)
    candidates = set(re.findall(r'\bORD-\d{4}\b', text.upper()))
    if len(candidates) > 1 or (order_id and found and found != order_id):
        raise ValueError("Submit one order per ticket; order references must agree")
    order_id = order_id or found

    def classify_node(state):
        result = classify(model, state["text"])
        result.update(
            status="escalated",
            action=None,
            model=model.name,
            proposed_amount_paise=None,
            trace=[{"step": "classify", "detail": result["intent"]}],
        )
        return {"result": result}

    def select_node(state):
        result = state["result"]
        permitted = TOOLS.get(result["intent"]) if result["valid_output"] else None
        allowed = [permitted, "escalate"] if permitted else ["escalate"]
        if hasattr(model, "choose_tool") and permitted:
            tool = model.choose_tool(state["text"], allowed)
        else:
            tool = permitted or "escalate"
        if tool not in allowed:
            tool = "escalate"
        result["trace"].append({"step": "select_tool", "detail": tool})
        return {"tool": tool, "result": result}

    def execute_node(state):
        result, tool = state["result"], state["tool"]
        if tool == "escalate":
            message = "Route to a support employee for review."
        elif tool == "refund_policy":
            result["status"] = "completed"
            message = (
                "Demo policy: paid orders delivered within 14 days "
                "may be refunded after review."
            )
        elif not state["order_id"]:
            message = "An order reference is required before checking records."
        else:
            order = store.order(state["customer"], state["order_id"])
            if not order:
                message = "No matching order was found for this customer."
            elif tool in ("lookup_order", "lookup_payment", "lookup_refund"):
                result["status"] = "completed"
                message = (
                    f"Order status: {order['status']}. "
                    f"Payment status: {order['payment']}."
                )
            elif tool in ("check_refund", "check_cancellation"):
                action = "refund" if tool == "check_refund" else "cancel"
                if eligible(order, action):
                    amount = (
                        order["amount_paise"] if order["payment"] == "paid" else 0
                    )
                    result.update(
                        status="awaiting_approval",
                        action=action,
                        proposed_amount_paise=amount,
                    )
                    message = (
                        "Eligible under the demo policy; "
                        "a reviewer must approve the action."
                    )
                else:
                    message = (
                        "Order does not meet the demo policy. "
                        "Refer to a support employee."
                    )
            else:
                message = "Route to a support employee for review."
        result["message"] = message
        result["trace"].append({"step": "execute_tool", "detail": message})
        return {"result": result}

    state = {"text": text, "customer": customer, "order_id": order_id}
    if graph:
        from langgraph.graph import END, START, StateGraph

        builder = StateGraph(CaseState)
        builder.add_node("classify", classify_node)
        builder.add_node("select", select_node)
        builder.add_node("execute", execute_node)
        builder.add_edge(START, "classify")
        builder.add_edge("classify", "select")
        builder.add_edge("select", "execute")
        builder.add_edge("execute", END)
        state = builder.compile().invoke(state)
    else:
        for node in (classify_node, select_node, execute_node):
            state.update(node(state))
    result = state["result"]
    result["latency_ms"] = round((time.perf_counter() - start) * 1000, 2)
    return store.add_case(customer, order_id, result)


