"""Conversational support workspace backed by the existing FastAPI service."""
import hashlib
import json
import os
import re
import uuid
from urllib.parse import urlsplit

import httpx
import pandas as pd
import streamlit as st

from support.settings import ARTIFACTS

st.set_page_config(page_title="ResolveDesk | AI Customer Support", page_icon="💬", layout="wide")

# Native Streamlit widgets handle interaction; CSS changes presentation only.
st.markdown("""
<style>
.block-container {max-width: 1160px; padding-top: 4rem; padding-bottom: 3rem;}
[data-testid="stSidebar"] {border-right: 1px solid rgba(128,128,128,.16);}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap: .65rem;}
[data-testid="stSidebar"] button {text-align: left; justify-content: flex-start;}
[data-testid="stChatMessage"] {background: transparent; padding: .7rem .4rem;
    border-radius: 16px; margin: .35rem 0;}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background: transparent; flex-direction: row-reverse;}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {
    flex: 0 1 auto; max-width: 82%; width: fit-content; border-radius: 22px;
    background: rgba(128,128,128,.13); padding: .65rem 1rem;}
[data-testid="stChatMessage"] [data-testid="stText"] {font-family: inherit; white-space: pre-wrap; overflow-wrap: anywhere;}
[data-testid="stChatInput"] {border-radius: 24px;}
[data-testid="stChatInput"] textarea {font-size: 1rem;}
[data-testid="stMetric"] {padding: 1rem; border: 1px solid rgba(128,128,128,.2);
    border-radius: 14px; min-height: 96px;}
[data-testid="stMetricValue"] {font-size: 1.35rem; white-space: normal;}
.desk-kicker {font-size: .72rem; font-weight: 650; letter-spacing: .14em; opacity: .65;}
.desk-welcome {text-align: center; padding: 3rem .5rem 1.2rem;}
.desk-welcome h1 {font-size: clamp(1.7rem, 4vw, 2.5rem); font-weight: 600; margin: 0; padding: 0;}
.desk-welcome p {opacity: .7; margin: .65rem 0;}
.desk-header h1 {font-size: 1.85rem; font-weight: 620; padding: 0; margin: .3rem 0;}
.desk-header p {opacity: .72; margin: .5rem 0 1rem;}
</style>
""", unsafe_allow_html=True)

BASE_URL = os.getenv("SUPPORT_API_URL", "http://127.0.0.1:8000").rstrip("/")
LOCAL_API = urlsplit(BASE_URL).hostname in {"127.0.0.1", "localhost", "::1"}
PAGES = ["Support chat", "Approval queue", "Model evaluation", "Monitoring"]
ACCOUNT_NAMES = {"alice": "Alice · Customer", "bob": "Bob · Customer", "reviewer": "Support reviewer"}


def readable(value):
    return str(value or "Not available").replace("_", " ").capitalize()


def request(method, path, **kwargs):
    try:
        response = httpx.request(
            method, BASE_URL + path, headers={"X-API-Key": api_key},
            timeout=180, **kwargs,
        )
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        messages = {
            401: "Invalid API key.",
            403: "This identity cannot access this resource.",
            404: "Record not found.",
            409: "This case is no longer awaiting approval.",
            422: "Check the message and order reference.",
            503: "Service temporarily unavailable.",
        }
        st.error(f"{status}: {messages.get(status, 'API request failed. Check the server terminal.')}")
    except httpx.TimeoutException:
        st.error("Request timed out. Check the server or approval queue before submitting again.")
    except (httpx.RequestError, ValueError):
        st.error("Cannot read the API response. Check that FastAPI is running.")
    return None


def new_chat(workspace):
    chat_id = uuid.uuid4().hex
    workspace["chats"][chat_id] = {"title": "New conversation", "turns": []}
    workspace["active"] = chat_id


def chat_workspace(role, api_key):
    # Separate local histories by API, identity and credential, not just display name.
    scope = hashlib.sha256(f"{BASE_URL}\0{role}\0{api_key}".encode()).hexdigest()
    workspaces = st.session_state.setdefault("chat_workspaces", {})
    workspace = workspaces.setdefault(scope, {"chats": {}, "active": None})
    if not workspace["active"]:
        new_chat(workspace)
    return workspace


with st.sidebar:
    st.title("ResolveDesk")
    page = st.radio("Workspace", PAGES, label_visibility="collapsed")
    st.divider()
    role, api_key = None, ""
    if page != PAGES[2]:
        if page == PAGES[0]:
            role = st.selectbox("Customer account", ["alice", "bob"],
                                format_func=ACCOUNT_NAMES.get, key=f"role_{page}")
        else:
            role = "reviewer"
            st.caption("Account")
            st.text(ACCOUNT_NAMES[role])
        with st.expander("Access settings"):
            api_key = st.text_input("API key", type="password", key=f"api_key_{role}",
                                    value=f"{role}-local" if LOCAL_API else "")
    workspace = None
    if page == PAGES[0]:
        workspace = chat_workspace(role, api_key)
        if st.button("＋  New chat", type="primary", use_container_width=True):
            new_chat(workspace)
        st.caption("Recent conversations · this session")
        for chat_id, chat in list(workspace["chats"].items())[::-1][:12]:
            if st.button(chat["title"], key=f"chat_{chat_id}", use_container_width=True,
                         type="secondary" if chat_id == workspace["active"] else "tertiary"):
                workspace["active"] = chat_id


def show_case(case):
    status = case.get("status")
    message = case.get("message", "No message returned.")
    if status == "completed":
        st.success(message)
    elif status in {"awaiting_approval", "escalated"}:
        st.warning(message)
    else:
        st.info(message)

    a, b, c = st.columns(3)
    a.metric("Routed intent", readable(case.get("intent")))
    b.metric("Status", readable(status))
    latency = case.get("latency_ms")
    c.metric("Processing time", f"{latency / 1000:.2f} s" if isinstance(latency, (int, float)) else "Not recorded")
    st.caption(f"{case.get('department', 'Support')} · {case.get('model', 'Unknown model')}")
    amount = case.get("proposed_amount_paise")
    if amount is not None:
        st.write(f"Proposed amount: ₹{amount / 100:,.2f} (simulated)")
    with st.expander("Case details and model predictions"):
        left, right = st.columns(2)
        left.caption("Order reference")
        left.text(case.get("order_id") or "Not supplied")
        right.caption("Priority")
        right.text(readable(case.get("priority")))
        left.caption("Case reference")
        left.text(case.get("case_id", ""))
        right.caption("Reviewed by")
        right.text(case.get("reviewer") or "Not reviewed")
        if "predicted_intents" in case:
            st.caption("Original model predictions (unverified)")
            st.text(", ".join(case.get("predicted_intents") or []) or "None")
            st.caption("Routing decision")
            st.text(readable(case.get("routing_reason")))
        st.caption("Valid model output: " + ("Yes" if case.get("valid_output") else "No"))
    with st.expander("Workflow trace"):
        trace = case.get("trace", [])
        for event in trace:
            st.markdown("**" + readable(event.get("step")) + "**")
            st.text(str(event.get("detail", "")))
        if not trace:
            st.caption("No trace recorded.")


def show_turn(turn):
    with st.chat_message("user"):
        st.text(turn["text"])
        if turn.get("order_id"):
            st.caption("Order reference: " + turn["order_id"])
    with st.chat_message("assistant"):
        case = turn.get("case")
        if not case:
            st.warning("No case response was received. Check the API or approval queue before submitting again.")
            return
        show_case(case)
        if st.button("Refresh status", key=f"refresh_{case['case_id']}_{turn['id']}"):
            updated = request("GET", f"/tickets/{case['case_id']}")
            if updated:
                turn["case"] = updated
                st.rerun()


def customer_workspace():
    health = request("GET", "/health")
    chat = workspace["chats"][workspace["active"]]
    turns = chat["turns"]
    suggestion = None
    if not turns:
        st.markdown('''<div class="desk-welcome"><div class="desk-kicker">SUPPORT WORKSPACE</div>
        <h1>How can we help you?</h1><p>Track an order, check a payment or request a refund.</p></div>''', unsafe_allow_html=True)
        examples = (["Where is my order ORD-1002?", "I would like a refund for ORD-1003.",
                     "Please cancel my order ORD-1001."] if role == "alice" else
                    ["Where is my order ORD-1004?", "I would like a refund for ORD-1005.",
                     "Please cancel my order ORD-1004."])
        cols = st.columns(3)
        for i, (col, text) in enumerate(zip(cols, examples)):
            if col.button(text, key=f"example_{i}", use_container_width=True, disabled=not bool(health)):
                suggestion = text
    else:
        for turn in turns:
            show_turn(turn)
    with st.expander("Order reference and conversation limits"):
        order = st.text_input("Order reference (optional)", placeholder="ORD-1002",
                              key=f"order_{workspace['active']}")
        st.caption("Alice: ORD-1001, ORD-1002, ORD-1003, ORD-1006 · Bob: ORD-1004, ORD-1005")
        st.caption("Include the order reference in the message or in the field above. Each message creates a separate ticket; the model does not use earlier chat turns as context.")
        st.caption("Refunds and cancellations require reviewer approval. No real transactions are made.")
    prompt = st.chat_input("Message ResolveDesk", max_chars=2000, disabled=not bool(health))
    text = (prompt or suggestion or "").strip()
    if not text:
        return
    if len(text) < 3:
        st.warning("Enter at least three characters.")
        return
    order_id = order.strip().upper() if not suggestion else ""
    if order_id and not re.fullmatch(r"ORD-\d{4}", order_id):
        st.warning("Use an order reference such as ORD-1002.")
        return
    if not turns:
        # Keep the navigation label plain and free of Markdown syntax.
        title = re.sub(r"[^\w\s-]", "", text).strip()
        title = " ".join(title.split()) or "Support request"
        chat["title"] = title[:38] + ("…" if len(title) > 38 else "")
    turn = {"id": uuid.uuid4().hex, "text": text, "order_id": order_id or None, "case": None}
    turns.append(turn)
    with st.chat_message("user"):
        st.text(text)
        if order_id:
            st.caption("Order reference: " + order_id)
    with st.chat_message("assistant"):
        with st.spinner("Analyzing your request and checking policy…"):
            case = request("POST", "/tickets", json={"text": text, "order_id": order_id or None})
        if case:
            turn["case"] = case
            st.rerun()
        else:
            st.caption("Check the server before trying again. Requests are not automatically retried.")


def approval_queue():
    st.caption("Review simulated actions. The backend rechecks order eligibility before execution.")
    st.button("Refresh queue")
    pending = request("GET", "/reviews")
    if pending is None:
        return
    # Scope notices to the active reviewer credential.
    notice_key = "review_notice_" + hashlib.sha256(f"{BASE_URL}\0{api_key}".encode()).hexdigest()
    if notice_key in st.session_state:
        st.info(st.session_state.pop(notice_key))
    st.metric("Awaiting approval", len(pending))
    if not pending:
        st.info("No pending approvals.")
    for case in pending:
        case_id = case["case_id"]
        with st.container(border=True):
            st.subheader(f"{readable(case.get('intent'))} · {case.get('order_id') or 'No order'}")
            st.caption(f"Customer: {case.get('customer', 'Unknown')} · Case {case_id[:8]}")
            st.text(case.get("customer_message", "Customer message not recorded."))
            show_case(case)
            approve, reject = st.columns(2)
            decision = None
            if approve.button("Approve simulated action", key=f"approve_{case_id}", type="primary", use_container_width=True):
                decision = True
            if reject.button("Reject proposal", key=f"reject_{case_id}", use_container_width=True):
                decision = False
            if decision is not None:
                result = request("POST", f"/reviews/{case_id}", json={"approve": decision})
                if result:
                    st.session_state[notice_key] = f"{case_id[:8]}: {readable(result.get('status'))}. {result.get('message', '')}"
                    st.rerun()


def read_report(filename):
    path = ARTIFACTS / filename
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = data if isinstance(data, list) else data["results"]
        if not isinstance(rows, list) or not rows:
            raise ValueError("Missing results")
        return pd.DataFrame(rows)
    except (OSError, ValueError, KeyError, TypeError):
        st.warning(f"Report unavailable or unreadable: {filename}")
        return None


def evaluation_report(filename, heldout=False):
    frame = read_report(filename)
    if frame is None:
        return
    macro = "macro_f1_present_intents" if heldout else "macro_f1"
    scores = ["exact_match", "micro_f1", macro]
    if not set(["model", *scores]).issubset(frame.columns):
        st.warning("Classification metrics are missing from this report.")
        return
    names = {"model": "Model", "exact_match": "Exact match (%)", "micro_f1": "Micro F1 (%)",
             macro: "Macro F1 (%)", "samples_per_second": "Messages/sec",
             "peak_allocated_gpu_gib": "Peak allocated GPU (GiB)",
             "unknown_supported_intent_rate": "Unsupported assigned known intent (%)",
             "unknown_valid_empty_rate": "Unsupported correctly rejected (%)",
             "unknown_invalid_output_rate": "Unsupported invalid output (%)"}
    optional = [c for c in names if c not in ["model", *scores] and c in frame]
    table = frame[["model", *scores, *optional]].copy()
    for c in scores + [c for c in optional if c.startswith("unknown_")]:
        table[c] = pd.to_numeric(table[c], errors="coerce") * 100
    table = table.rename(columns=names)
    st.bar_chart(table.set_index("Model")[[names[c] for c in scores]], stack=False)
    st.dataframe(table.round(2), hide_index=True, use_container_width=True)
    if heldout:
        st.warning("The raw fine-tuned models failed to reject unsupported requests. The application routing guard is separate and its held-out rejection performance has not been measured.")
    performance = [c for c in ("samples_per_second", "peak_allocated_gpu_gib") if c in frame]
    if performance:
        st.markdown("**Inference benchmark**")
        cols = st.columns(len(performance))
        for col, c in zip(cols, performance):
            col.caption(names[c])
            col.bar_chart(frame.set_index("model")[[c]].rename(columns=names))
    if heldout and "per_intent" in frame:
        with st.expander("Per-intent F1 and sample counts"):
            model_name = st.selectbox("Model", frame["model"].tolist(), key="intent_report_model")
            details = frame.loc[frame["model"] == model_name, "per_intent"].iloc[0]
            if isinstance(details, dict):
                st.dataframe(pd.DataFrame.from_dict(details, orient="index").rename_axis("Intent").reset_index(), hide_index=True, use_container_width=True)


def model_evaluation():
    st.caption("Saved experiment results · no live accuracy estimates")
    validation, heldout = st.tabs(["Weak-label validation", "AI-assisted held-out"])
    with validation:
        st.caption("405 weakly labelled examples. Scores measure agreement with automatic labels.")
        evaluation_report("llm_validation.json")
    with heldout:
        st.caption("64 supported and 68 unsupported messages; 18 ambiguous cases excluded. Macro F1 covers the 12 present intent categories.")
        evaluation_report("llm_heldout_ai_assisted.json", heldout=True)
    st.caption("Neither evaluation uses independently human-verified ground truth. Compare timings only across compatible runs.")


def monitoring():
    st.button("Refresh metrics")
    data = request("GET", "/metrics")
    if data is None:
        return
    statuses = data.get("statuses", {})
    a, b, c, d = st.columns(4)
    a.metric("Processed cases", data.get("cases", 0))
    b.metric("Completed", statuses.get("completed", 0))
    c.metric("Awaiting approval", statuses.get("awaiting_approval", 0))
    d.metric("Invalid outputs", data.get("invalid_outputs", 0))
    left, right = st.columns(2)
    with left:
        st.markdown("**Case status distribution**")
        if statuses:
            frame = pd.DataFrame({"Status": [readable(s) for s in statuses], "Cases": list(statuses.values())})
            st.bar_chart(frame.set_index("Status"))
        else:
            st.info("No cases recorded.")
    with right:
        st.markdown("**Mean processing latency by model**")
        models = data.get("models", {})
        if models:
            frame = pd.DataFrame.from_dict(models, orient="index").rename_axis("Model").reset_index()
            frame["Mean latency (s)"] = frame["mean_latency_ms"] / 1000
            st.bar_chart(frame.set_index("Model")[["Mean latency (s)"]])
            st.dataframe(frame[["Model", "cases", "Mean latency (s)"]].round(2), hide_index=True, use_container_width=True)
        else:
            st.info("No model activity recorded.")
    st.caption("Metrics are cumulative from the simulated database. CPU and GPU requests may be combined. Live classification accuracy requires labelled data.")


HEADINGS = {
    PAGES[1]: ("Approval queue", "Review proposals before committing simulated transactions."),
    PAGES[2]: ("Model evaluation", "Compare fine-tuning results, inference throughput and GPU memory."),
    PAGES[3]: ("Operations monitoring", "Inspect actual case outcomes and recorded model latency."),
}
if page != PAGES[0]:
    heading, subtitle = HEADINGS[page]
    st.markdown(f'<div class="desk-header"><div class="desk-kicker">RESOLVEDESK</div><h1>{heading}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)

{
    PAGES[0]: customer_workspace,
    PAGES[1]: approval_queue,
    PAGES[2]: model_evaluation,
    PAGES[3]: monitoring,
}[page]()
