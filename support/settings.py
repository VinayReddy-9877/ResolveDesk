import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DATASET = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"

SEED = 42
UNKNOWN = "unknown"

DB = os.getenv("SUPPORT_DB", "support_ticket_ai")
TEST_DB = os.getenv("SUPPORT_TEST_DB", "support_ticket_ai_test")

# Intent categories used by the support workflow.
INTENTS = {
    "cancel_order": "ORDER",
    "change_order": "ORDER",
    "place_order": "ORDER",
    "track_order": "ORDER",

    "check_cancellation_fee": "CANCEL",

    "check_invoice": "INVOICE",
    "get_invoice": "INVOICE",

    "check_payment_methods": "PAYMENT",
    "payment_issue": "PAYMENT",

    "check_refund_policy": "REFUND",
    "get_refund": "REFUND",
    "track_refund": "REFUND",

    "change_shipping_address": "SHIPPING_ADDRESS",
    "set_up_shipping_address": "SHIPPING_ADDRESS",

    "delivery_options": "DELIVERY",
    "delivery_period": "DELIVERY",

    "contact_customer_service": "CONTACT",
    "contact_human_agent": "CONTACT",

    "create_account": "ACCOUNT",
    "delete_account": "ACCOUNT",
    "edit_account": "ACCOUNT",
    "recover_password": "ACCOUNT",
    "registration_problems": "ACCOUNT",
    "switch_account": "ACCOUNT",

    "newsletter_subscription": "NEWSLETTER",

    "complaint": "FEEDBACK",
    "review": "FEEDBACK",
}




# Labels used for the real customer support training corpus.
REAL_INTENTS = {
    "cancel_order": "ORDER",
    "change_shipping_address": "SHIPPING_ADDRESS",
    "delivered_but_not_received": "DELIVERY",
    "delivery_delay": "DELIVERY",
    "exchange_item": "ORDER",
    "get_refund": "REFUND",
    "order_not_received": "DELIVERY",
    "payment_issue": "PAYMENT",
    "product_condition_issue": "ORDER",
    "recover_password": "ACCOUNT",
    "return_item": "ORDER",
    "subscription_billing": "PAYMENT",
    "track_order": "ORDER",
    "track_refund": "REFUND",
}
DOMAIN_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
