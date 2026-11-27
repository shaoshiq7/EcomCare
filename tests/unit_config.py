"""Provide non-secret defaults for explicitly selected isolated unit tests."""

import os


def configure_unit_environment() -> None:
    """Configure dummy endpoints before application modules are imported."""
    defaults = {
        "PROJECT_NAME": "EcomCare test",
        "API_V1_STR": "/api/v1",
        "POSTGRES_SERVER": "127.0.0.1",
        "POSTGRES_PORT": "5432",
        "POSTGRES_USER": "unit",
        "POSTGRES_PASSWORD": "unit",
        "POSTGRES_DB": "test_ecomcare",
        "REDIS_HOST": "127.0.0.1",
        "REDIS_PORT": "6379",
        "REDIS_PASSWORD": "unit",
        "OPENAI_BASE_URL": "https://example.invalid/v1",
        "OPENAI_API_KEY": "dummy",
        "DASHSCOPE_API_KEY": "dummy",
        "QDRANT_API_KEY": "dummy",
        "RERANK_BASE_URL": "https://example.invalid/rerank",
        "SECRET_KEY": "unit-tests-only-not-a-production-secret",
        "ALGORITHM": "HS256",
        "ACCESS_TOKEN_EXPIRE_MINUTES": "60",
        "CELERY_BROKER_URL": "memory://",
        "CELERY_RESULT_BACKEND": "cache+memory://",
        "OTEL_EXPORTER_OTLP_ENDPOINT": "",
    }
    for name, value in defaults.items():
        os.environ.setdefault(name, value)
