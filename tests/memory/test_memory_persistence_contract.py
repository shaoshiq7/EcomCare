"""Check serialized cache values and background preference persistence."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlmodel import Session, SQLModel, create_engine, select

from app.memory.extractor import FactExtractor
from app.memory.structured_manager import StructuredMemoryManager
from app.models.memory import UserFact, UserPreference, UserProfile
from app.models.user import User
from app.tasks.memory_tasks import _save_facts_body


@pytest.mark.asyncio
async def test_structured_profile_cache_serializes_datetime_to_json():
    profile = UserProfile(user_id=1, membership_level="gold")
    cache = MagicMock(get_profile=AsyncMock(return_value=None), set_profile=AsyncMock())
    result = MagicMock()
    result.one_or_none.return_value = profile
    session = MagicMock(exec=AsyncMock(return_value=result))
    manager = StructuredMemoryManager(cache_manager=cache)
    assert await manager.get_user_profile(session, 1) is profile
    payload = cache.set_profile.await_args.args[1]
    assert isinstance(payload["created_at"], str)
    json.dumps(payload)


@pytest.mark.asyncio
async def test_fact_extractor_rejects_bad_scores_and_keeps_structured_preferences():
    llm = MagicMock(
        ainvoke=AsyncMock(
            return_value=SimpleNamespace(
                content=json.dumps(
                    [
                        {"fact_type": "general", "content": "bad", "confidence": "invalid"},
                        {"fact_type": "general", "content": "bad", "confidence": 1.2},
                        {
                            "fact_type": "preference",
                            "content": "likes blue",
                            "confidence": 0.9,
                            "preference_key": "preferred_color",
                            "preference_value": "blue",
                        },
                    ]
                )
            )
        )
    )
    facts = await FactExtractor(llm=llm).extract_facts(1, "thread", [], "好的", "我喜欢蓝色")
    assert len(facts) == 1
    assert facts[0]["preference_key"] == "preferred_color"
    assert facts[0]["preference_value"] == "blue"


def test_celery_memory_write_is_idempotent_and_isolates_preference_users():
    engine = create_engine("sqlite://")
    SQLModel.metadata.create_all(
        engine,
        tables=[
            SQLModel.metadata.tables[name] for name in ("users", "user_facts", "user_preferences")
        ],
    )
    task = MagicMock()
    with Session(engine) as session:
        session.add_all(
            [
                User(
                    id=1,
                    username="one",
                    email="one@example.test",
                    full_name="One",
                    password_hash="x",
                ),
                User(
                    id=2,
                    username="two",
                    email="two@example.test",
                    full_name="Two",
                    password_hash="x",
                ),
            ]
        )
        session.commit()
        fact = {
            "fact_type": "preference",
            "content": "likes blue",
            "confidence": 0.9,
            "preference_key": "color",
            "preference_value": "blue",
        }
        with patch("app.tasks.memory_tasks._invalidate_memory_cache") as invalidate:
            first = _save_facts_body(task, 1, "thread-1", [fact], session)
            duplicate = _save_facts_body(task, 1, "thread-1", [fact], session)
            assert first["preferences_saved"] == 1
            assert duplicate["facts_extracted"] == 0
            assert duplicate["preferences_saved"] == 0
            invalidate.assert_called_once_with(1)
        assert len(session.exec(select(UserFact)).all()) == 1
        assert session.exec(select(UserPreference).where(UserPreference.user_id == 2)).all() == []
        red_fact = {**fact, "content": "likes red", "preference_value": "red"}
        with patch("app.tasks.memory_tasks._invalidate_memory_cache"):
            _save_facts_body(task, 1, "thread-2", [red_fact], session)
        preferences = session.exec(select(UserPreference).where(UserPreference.user_id == 1)).all()
        assert len(preferences) == 1
        assert preferences[0].preference_value == "red"
        # An old delivery retry must not overwrite a newer preference.
        with patch("app.tasks.memory_tasks._invalidate_memory_cache"):
            _save_facts_body(task, 1, "thread-1", [fact], session)
        session.refresh(preferences[0])
        assert preferences[0].preference_value == "red"
    engine.dispose()
