"""意图识别服务层"""

from __future__ import annotations

import json
import logging
import re

import redis.asyncio as aioredis
from langchain_core.language_models.chat_models import BaseChatModel

from app.core.cache import CacheManager
from app.intent.clarification import ClarificationEngine, ClarificationResponse
from app.intent.classifier import IntentClassifier
from app.intent.models import ClarificationState, IntentAction, IntentCategory, IntentResult
from app.intent.multi_intent import MultiIntentProcessor
from app.intent.rule_slots import extract_explicit_slots
from app.intent.safety import SafetyCheckResult, SafetyConfig, SafetyFilter
from app.intent.slot_validator import SlotValidator
from app.intent.topic_switch import TopicSwitchDetector

logger = logging.getLogger(__name__)


class IntentRecognitionService:
    def __init__(
        self,
        llm: BaseChatModel,
        redis_client: aioredis.Redis,
        result_cache_ttl: int = 300,
        session_cache_ttl: int = 1800,
        cache_manager: CacheManager | None = None,
    ):
        self.llm = llm
        self.redis = redis_client
        self.result_cache_ttl = result_cache_ttl
        self.session_cache_ttl = session_cache_ttl
        self.classifier = IntentClassifier(llm=llm)
        self.slot_validator = SlotValidator()
        self.clarification_engine = ClarificationEngine(slot_validator=self.slot_validator)
        self.topic_switch_detector = TopicSwitchDetector()
        self.multi_intent_processor = MultiIntentProcessor(classifier=self.classifier, llm=llm)
        self.safety_filter = SafetyFilter(llm=llm, config=SafetyConfig())
        self._cache = cache_manager or CacheManager(redis_client)

    async def recognize(
        self,
        query: str,
        session_id: str,
        conversation_history: list | None = None,
    ) -> IntentResult:
        safety_result = await self.safety_filter.check(query)
        if not safety_result.is_safe:
            return self._create_safety_warning_result(query, safety_result)

        state = await self._load_session_state(session_id)
        if state and state.current_intent and self._is_slot_reply(state, query):
            result = state.current_intent.model_copy(deep=True)
            supplied = extract_explicit_slots(query)
            if state.pending_slot and state.pending_slot not in supplied:
                supplied[state.pending_slot] = query.strip()
            result.slots = {**(result.slots or {}), **supplied}
            state.collected_slots.update(result.slots)
            state.pending_slot = None
            result.raw_query = f"{result.raw_query}\n补充信息：{query}"
            result.needs_clarification = False
            result.clarification_question = None
        else:
            # Context-dependent answers must never share a query-only cache key.
            cache_key = json.dumps(
                [
                    session_id,
                    query,
                    conversation_history or [],
                    state.current_intent.model_dump(mode="json")
                    if state and state.current_intent
                    else None,
                ],
                ensure_ascii=False,
                sort_keys=True,
            )
            cached_result = await self._get_cached_result(cache_key)
            if cached_result:
                result = cached_result.model_copy(deep=True)
            else:
                multi = await self.multi_intent_processor.process(query, conversation_history)
                intents = multi.sub_intents
                if not intents:
                    context = {"history": conversation_history} if conversation_history else None
                    intents = [await self.classifier.classify(query, context)]
                # Clarify every required business request before dispatching the plan.
                for intent in intents:
                    intent.slots = {**multi.shared_slots, **(intent.slots or {})}
                first_incomplete = next(
                    (
                        i
                        for i, intent in enumerate(intents)
                        if not self.slot_validator.validate(intent).is_complete
                    ),
                    0,
                )
                if first_incomplete:
                    intents.insert(0, intents.pop(first_incomplete))
                result = intents[0]
                if len(intents) > 1:
                    result.slots = {
                        **(result.slots or {}),
                        "pending_intents": [si.model_dump(mode="json") for si in intents[1:]],
                    }
                await self._cache_result(cache_key, result)

            previous = state.current_intent if state else None
            switch = self.topic_switch_detector.detect(result, previous, query)
            if switch.is_switch and switch.should_reset_context:
                state = ClarificationState(session_id=session_id)
            elif state and state.pending_slot:
                # An independently classified request supersedes an unfinished slot prompt.
                state = ClarificationState(session_id=session_id)

        validation = self.slot_validator.validate(result)
        result.missing_slots = validation.missing_p0_slots
        if not validation.is_complete:
            result.needs_clarification = True
        if state is None:
            state = ClarificationState(session_id=session_id)
        state.current_intent = result
        state.collected_slots = {**state.collected_slots, **(result.slots or {})}
        await self._save_session_state(state)
        return result

    def _is_slot_reply(self, state: ClarificationState, query: str) -> bool:
        """Recognize explicit slot answers without overwriting the active intent."""
        if not state.pending_slot or any(
            marker in query.lower()
            for marker in self.topic_switch_detector.EXPLICIT_SWITCH_KEYWORDS
        ):
            return False
        if state.pending_slot == "order_sn":
            return bool(
                re.fullmatch(
                    r"\s*(?:(?:我的)?订单号?(?:是|为|：|:)?\s*)?SN\d+[。.!！]?\s*",
                    query,
                    re.IGNORECASE,
                )
            )
        if state.pending_slot == "action_type":
            return query.strip() in {"退货", "退款", "退货退款", "换货", "维修"}
        return len(query.strip()) <= 40 and not any(
            marker in query for marker in ("查订单", "查询订单", "投诉", "购物车", "我要")
        )

    async def clarify(self, session_id: str, user_response: str) -> ClarificationResponse:
        state = await self._load_session_state(session_id)
        if not state or not state.current_intent:
            return ClarificationResponse(
                response="会话已过期，请重新描述您的问题。",
                state=ClarificationState(session_id=session_id),
                is_complete=True,
            )

        safety_result = await self.safety_filter.check(user_response)
        if not safety_result.is_safe:
            return ClarificationResponse(
                response="输入包含不安全内容，请重新输入。",
                state=state,
                is_complete=False,
            )

        validation = self.slot_validator.validate(state.current_intent)
        response = await self.clarification_engine.handle_user_response(
            state, user_response, validation
        )

        if response.state.current_intent and response.state.collected_slots:
            if response.state.current_intent.slots is None:
                response.state.current_intent.slots = {}
            response.state.current_intent.slots.update(response.state.collected_slots)

        await self._save_session_state(response.state)
        return response

    async def _load_session_state(self, session_id: str) -> ClarificationState | None:
        try:
            key = f"intent:session:{session_id}"
            data = await self.redis.get(key)
            if data:
                return ClarificationState.model_validate_json(data)
        except (aioredis.RedisError, json.JSONDecodeError) as e:
            logger.warning(f"Failed to load session state: {e}")
        return None

    async def _save_session_state(self, state: ClarificationState) -> None:
        try:
            key = f"intent:session:{state.session_id}"
            await self.redis.setex(key, self.session_cache_ttl, state.model_dump_json())
        except aioredis.RedisError as e:
            logger.warning(f"Failed to save session state: {e}")

    async def _get_cached_result(self, query: str) -> IntentResult | None:
        try:
            cached = await self._cache.get_intent(query)
            if cached is not None:
                return IntentResult.model_validate(cached)
        except Exception as e:
            logger.warning("Failed to get cached intent result: %s", e)
        return None

    async def _cache_result(self, query: str, result: IntentResult) -> None:
        try:
            await self._cache.set_intent(query, result.model_dump())
        except Exception as e:
            logger.warning("Failed to cache intent result: %s", e)

    def _create_safety_warning_result(
        self, query: str, safety_result: SafetyCheckResult
    ) -> IntentResult:
        return IntentResult(
            primary_intent=IntentCategory.OTHER,
            secondary_intent=IntentAction.CONSULT,
            confidence=0.0,
            needs_clarification=True,
            clarification_question=f"输入包含不安全内容（{safety_result.reason}），请重新输入。",
            raw_query=query,
        )
