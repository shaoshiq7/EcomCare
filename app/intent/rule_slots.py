"""Extract explicit business slots without an LLM or external I/O."""

import re

_ORDER_NUMBER = re.compile(r"(?<![A-Za-z0-9])SN\d+(?![A-Za-z0-9])", re.IGNORECASE)
_ACTION_PATTERNS = (
    ("EXCHANGE", re.compile(r"换货|换一个|换件")),
    ("REPAIR", re.compile(r"维修|修理|保修")),
    ("REFUND", re.compile(r"退货|退款|退钱")),
)
_TOPIC_PATTERNS = (
    ("退货政策", re.compile(r"退货|退款|退换")),
    ("换货政策", re.compile(r"换货")),
    ("运费说明", re.compile(r"运费|邮费|快递费")),
    ("售后时效", re.compile(r"维修|保修|售后")),
)


def extract_explicit_slots(query: str) -> dict[str, str]:
    """Extract only values explicitly present in the user's message."""
    slots: dict[str, str] = {}
    if match := _ORDER_NUMBER.search(query):
        slots["order_sn"] = match.group(0).upper()
    for action, pattern in _ACTION_PATTERNS:
        if pattern.search(query):
            slots["action_type"] = action
            break
    for topic, pattern in _TOPIC_PATTERNS:
        if pattern.search(query):
            slots["policy_topic"] = topic
            break
    for field in ("地址", "电话", "收件人"):
        if field in query:
            slots["modify_field"] = field
            break
    for reason in ("质量问题", "不合适", "不喜欢", "发错货", "破损", "少件"):
        if reason in query:
            slots["reason_category"] = reason
            break
    return slots
