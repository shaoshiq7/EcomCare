"""Define the EcomCare business evaluation taxonomy and expert routing.

The nine domains and seventeen domain/action pairs are the project contract.
OTHER is a conversational fallback; PROMOTION is a legacy POLICY alias. Neither
is an extra business label in evaluation reports.
"""

BUSINESS_TAXONOMY: dict[str, tuple[str, ...]] = {
    "ORDER": ("QUERY", "MODIFY", "CANCEL"),
    "AFTER_SALES": ("APPLY", "CONSULT"),
    "POLICY": ("CONSULT",),
    "LOGISTICS": ("QUERY",),
    "ACCOUNT": ("QUERY", "MODIFY"),
    "PAYMENT": ("QUERY",),
    "PRODUCT": ("QUERY", "COMPARE"),
    "CART": ("QUERY", "ADD", "REMOVE"),
    "COMPLAINT": ("APPLY", "QUERY"),
}

INTENT_AGENT_MAP: dict[str, str] = {
    "ORDER": "order_agent",
    "AFTER_SALES": "after_sales",
    "POLICY": "policy_agent",
    "LOGISTICS": "logistics",
    "ACCOUNT": "account",
    "PAYMENT": "payment",
    "PRODUCT": "product",
    "CART": "cart",
    "COMPLAINT": "complaint",
    "PROMOTION": "policy_agent",
    "OTHER": "policy_agent",
}
