"""Check the deployed app and asynchronous task registration contract."""

from app.celery_app import celery_app
from app.main import app
from scripts.seed_data import _DEFAULT_AGENT_CONFIGS, _DEFAULT_ROUTING_RULES


def test_ecomcare_bootstrap_all_periodic_tasks_are_registered():
    """Beat entries must resolve to tasks a worker can actually execute."""
    celery_app.loader.import_default_modules()
    assert all(item["task"] in celery_app.tasks for item in celery_app.conf.beat_schedule.values())
    assert app.title == "EcomCare test"


def test_ecomcare_seed_separates_after_sales_and_complaint_experts():
    """Initial configuration must expose nine distinct executable experts."""
    names = {item["agent_name"] for item in _DEFAULT_AGENT_CONFIGS}
    assert len(names) == 9
    routes = {item["intent_category"]: item["target_agent"] for item in _DEFAULT_ROUTING_RULES}
    assert routes["AFTER_SALES"] == "after_sales"
    assert routes["COMPLAINT"] == "complaint"
