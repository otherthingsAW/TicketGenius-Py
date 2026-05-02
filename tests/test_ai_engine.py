import pytest
import json
from unittest.mock import MagicMock, AsyncMock, patch
from httpx import AsyncClient
from fastapi import status
from sqlalchemy.ext.asyncio import AsyncSession

from app.main import app
from app.config import settings
from app.models.enums import (
    TicketStatus, UserRole, TicketPriority,
    SentimentLabel, CategoryLabel
)
from app.models.models import Ticket, TicketTransition
from app.services.llm_client import (
    LLMClient, LLMResponse, TicketAnalyzer, TicketAnalysisResult,
    DEFAULT_ANALYSIS_PROMPT
)
from app.services.ai_engine import AIAnalysisEngine, AnalysisUpdateResult
from app.middleware.auth import create_test_token


def get_agent_headers():
    token = create_test_token(
        user_id="agent_001",
        role=UserRole.AGENT,
        email="agent@example.com",
        name="Test Agent"
    )
    return {"Authorization": f"Bearer {token}"}


def get_customer_headers():
    token = create_test_token(
        user_id="customer_001",
        role=UserRole.CUSTOMER,
        email="customer@example.com",
        name="Test Customer"
    )
    return {"Authorization": f"Bearer {token}"}


async def create_test_ticket(db: AsyncSession, customer_id: str = "customer_001") -> Ticket:
    ticket = Ticket(
        title="Test Ticket",
        description="This is a test ticket description",
        status=TicketStatus.OPEN,
        priority=TicketPriority.MEDIUM,
        customer_id=customer_id
    )
    db.add(ticket)
    await db.flush()
    await db.refresh(ticket)
    return ticket


VALID_LLM_RESPONSE = {
    "sentiment": {
        "label": "negative",
        "score": 0.85,
        "reason": "Customer is frustrated about billing issue"
    },
    "category": {
        "label": "billing",
        "confidence": 0.92,
        "reason": "Issue is about incorrect charges"
    },
    "summary": "Customer reports unexpected charges on their bill",
    "keywords": ["billing", "charge", "refund", "unexpected"]
}


@pytest.fixture
def mock_ai_config():
    original_key = settings.SILICONFLOW_API_KEY
    original_enabled = settings.AI_ANALYSIS_ENABLED
    
    settings.SILICONFLOW_API_KEY = "test-api-key-12345"
    settings.AI_ANALYSIS_ENABLED = True
    
    yield
    
    settings.SILICONFLOW_API_KEY = original_key
    settings.AI_ANALYSIS_ENABLED = original_enabled


class TestLLMClient:

    @pytest.mark.asyncio
    async def test_llm_client_initialization(self):
        client = LLMClient(
            api_key="test_key",
            base_url="https://test.example.com/v1",
            model="test-model",
            timeout=60,
            max_tokens=2048,
            temperature=0.5
        )
        
        assert client.api_key == "test_key"
        assert client.base_url == "https://test.example.com/v1"
        assert client.model == "test-model"
        assert client.timeout == 60
        assert client.max_tokens == 2048
        assert client.temperature == 0.5
    
    @pytest.mark.asyncio
    @patch.object(LLMClient, '_get_client')
    async def test_chat_completion_success(self, mock_get_client):
        mock_openai_client = AsyncMock()
        
        mock_choice = AsyncMock()
        mock_choice.message.content = json.dumps(VALID_LLM_RESPONSE)
        
        mock_response = AsyncMock()
        mock_response.choices = [mock_choice]
        mock_response.usage = AsyncMock(
            prompt_tokens=100,
            completion_tokens=50,
            total_tokens=150
        )
        mock_response.model_dump.return_value = {
            "id": "test-123",
            "choices": [{"message": {"content": json.dumps(VALID_LLM_RESPONSE)}}]
        }
        
        mock_openai_client.chat.completions.create = AsyncMock(return_value=mock_response)
        mock_get_client.return_value = mock_openai_client
        
        client = LLMClient(api_key="test_key")
        result = await client.chat_completion(
            messages=[{"role": "user", "content": "Test message"}]
        )
        
        assert result.success is True
        assert result.content is not None
        assert result.usage is not None
        assert result.usage["total_tokens"] == 150
        
        await client.close()
    
    @pytest.mark.asyncio
    @patch.object(LLMClient, '_get_client')
    async def test_chat_completion_no_choices(self, mock_get_client):
        mock_openai_client = AsyncMock()
        
        mock_response = AsyncMock()
        mock_response.choices = []
        
        mock_openai_client.chat.completions.create = AsyncMock(return_value=mock_response)
        mock_get_client.return_value = mock_openai_client
        
        client = LLMClient(api_key="test_key")
        result = await client.chat_completion(
            messages=[{"role": "user", "content": "Test"}]
        )
        
        assert result.success is False
        assert "No response choices" in result.error
        
        await client.close()
    
    @pytest.mark.asyncio
    @patch.object(LLMClient, '_get_client')
    async def test_chat_completion_exception(self, mock_get_client):
        mock_openai_client = AsyncMock()
        
        mock_openai_client.chat.completions.create = AsyncMock(side_effect=Exception("API Error"))
        mock_get_client.return_value = mock_openai_client
        
        client = LLMClient(api_key="test_key")
        result = await client.chat_completion(
            messages=[{"role": "user", "content": "Test"}]
        )
        
        assert result.success is False
        assert "API call failed" in result.error
        assert "API Error" in result.error
        
        await client.close()


class TestTicketAnalyzer:

    def test_build_prompt(self):
        analyzer = TicketAnalyzer()
        prompt = analyzer._build_prompt(
            title="Test Title",
            description="Test Description"
        )
        
        assert "Test Title" in prompt
        assert "Test Description" in prompt
    
    def test_parse_sentiment_label(self):
        analyzer = TicketAnalyzer()
        
        assert analyzer._parse_sentiment_label("positive") == SentimentLabel.POSITIVE
        assert analyzer._parse_sentiment_label("POSITIVE") == SentimentLabel.POSITIVE
        assert analyzer._parse_sentiment_label("neutral") == SentimentLabel.NEUTRAL
        assert analyzer._parse_sentiment_label("negative") == SentimentLabel.NEGATIVE
        assert analyzer._parse_sentiment_label("unknown") == SentimentLabel.UNKNOWN
        assert analyzer._parse_sentiment_label("invalid") == SentimentLabel.UNKNOWN
    
    def test_parse_category_label(self):
        analyzer = TicketAnalyzer()
        
        assert analyzer._parse_category_label("billing") == CategoryLabel.BILLING
        assert analyzer._parse_category_label("BILLING") == CategoryLabel.BILLING
        assert analyzer._parse_category_label("technical") == CategoryLabel.TECHNICAL
        assert analyzer._parse_category_label("product") == CategoryLabel.PRODUCT
        assert analyzer._parse_category_label("account") == CategoryLabel.ACCOUNT
        assert analyzer._parse_category_label("feedback") == CategoryLabel.FEEDBACK
        assert analyzer._parse_category_label("other") == CategoryLabel.OTHER
        assert analyzer._parse_category_label("invalid") == CategoryLabel.OTHER
    
    def test_validate_score(self):
        analyzer = TicketAnalyzer()
        
        assert analyzer._validate_score(0.5) == 0.5
        assert analyzer._validate_score(0.0) == 0.0
        assert analyzer._validate_score(1.0) == 1.0
        assert analyzer._validate_score(-0.5) == 0.0
        assert analyzer._validate_score(1.5) == 1.0
        assert analyzer._validate_score("invalid") == 0.5
        assert analyzer._validate_score(None) == 0.5
    
    def test_parse_llm_response_success(self):
        analyzer = TicketAnalyzer()
        
        llm_response = LLMResponse(
            success=True,
            content=json.dumps(VALID_LLM_RESPONSE),
            usage={"total_tokens": 150}
        )
        
        result = analyzer._parse_llm_response(llm_response)
        
        assert result.success is True
        assert result.sentiment_label == SentimentLabel.NEGATIVE
        assert result.sentiment_score == 0.85
        assert result.category_label == CategoryLabel.BILLING
        assert result.category_confidence == 0.92
        assert result.ai_analysis is not None
        assert result.ai_analysis["summary"] == "Customer reports unexpected charges on their bill"
        assert result.ai_analysis["keywords"] == ["billing", "charge", "refund", "unexpected"]
    
    def test_parse_llm_response_with_code_block(self):
        analyzer = TicketAnalyzer()
        
        content_with_codeblock = f"""```json
{json.dumps(VALID_LLM_RESPONSE)}
```"""
        
        llm_response = LLMResponse(
            success=True,
            content=content_with_codeblock
        )
        
        result = analyzer._parse_llm_response(llm_response)
        
        assert result.success is True
        assert result.sentiment_label == SentimentLabel.NEGATIVE
    
    def test_parse_llm_response_failed_llm(self):
        analyzer = TicketAnalyzer()
        
        llm_response = LLMResponse(
            success=False,
            error="LLM API call failed"
        )
        
        result = analyzer._parse_llm_response(llm_response)
        
        assert result.success is False
        assert "LLM API call failed" in result.error
    
    def test_parse_llm_response_empty_content(self):
        analyzer = TicketAnalyzer()
        
        llm_response = LLMResponse(
            success=True,
            content=""
        )
        
        result = analyzer._parse_llm_response(llm_response)
        
        assert result.success is False
        assert "Empty response" in result.error
    
    def test_parse_llm_response_invalid_json(self):
        analyzer = TicketAnalyzer()
        
        llm_response = LLMResponse(
            success=True,
            content="This is not valid JSON"
        )
        
        result = analyzer._parse_llm_response(llm_response)
        
        assert result.success is False
        assert "parse" in result.error.lower()
    
    @pytest.mark.asyncio
    @patch.object(LLMClient, 'chat_completion')
    async def test_analyze_success(self, mock_chat_completion):
        mock_chat_completion.return_value = LLMResponse(
            success=True,
            content=json.dumps(VALID_LLM_RESPONSE),
            usage={"total_tokens": 150}
        )
        
        llm_client = LLMClient(api_key="test_key")
        analyzer = TicketAnalyzer(llm_client=llm_client)
        
        result = await analyzer.analyze(
            title="Test Title",
            description="Test Description"
        )
        
        assert result.success is True
        assert result.sentiment_label == SentimentLabel.NEGATIVE
        assert result.category_label == CategoryLabel.BILLING
    
    @pytest.mark.asyncio
    @patch.object(LLMClient, 'chat_completion')
    async def test_analyze_retry_logic(self, mock_chat_completion):
        mock_chat_completion.side_effect = [
            LLMResponse(success=False, error="First error"),
            LLMResponse(success=True, content=json.dumps(VALID_LLM_RESPONSE))
        ]
        
        llm_client = LLMClient(api_key="test_key")
        analyzer = TicketAnalyzer(llm_client=llm_client, retry_count=2, retry_delay=0.01)
        
        result = await analyzer.analyze(
            title="Test",
            description="Test"
        )
        
        assert result.success is True
        assert mock_chat_completion.call_count == 2


class TestAIAnalysisEngine:

    @pytest.mark.asyncio
    async def test_get_ticket_success(self, db_session: AsyncSession):
        ticket = await create_test_ticket(db_session)
        
        engine = AIAnalysisEngine(db=db_session, enabled=True)
        found_ticket = await engine.get_ticket(ticket.id)
        
        assert found_ticket is not None
        assert found_ticket.id == ticket.id
    
    @pytest.mark.asyncio
    async def test_get_ticket_not_found(self, db_session: AsyncSession):
        engine = AIAnalysisEngine(db=db_session, enabled=True)
        found_ticket = await engine.get_ticket("non-existent-id")
        
        assert found_ticket is None
    
    @pytest.mark.asyncio
    async def test_analyze_ticket_disabled(self, db_session: AsyncSession):
        ticket = await create_test_ticket(db_session)
        
        engine = AIAnalysisEngine(db=db_session, enabled=False)
        result = await engine.analyze_ticket(ticket.id)
        
        assert result.success is False
        assert "disabled" in result.error
    
    @pytest.mark.asyncio
    async def test_analyze_ticket_not_found(self, db_session: AsyncSession):
        engine = AIAnalysisEngine(db=db_session, enabled=True)
        result = await engine.analyze_ticket("non-existent-id")
        
        assert result.success is False
        assert "not found" in result.error.lower()
    
    @pytest.mark.asyncio
    @patch.object(TicketAnalyzer, 'analyze')
    async def test_analyze_ticket_success_with_save(
        self, mock_analyzer_analyze, db_session: AsyncSession
    ):
        mock_analyzer_analyze.return_value = TicketAnalysisResult(
            success=True,
            sentiment_label=SentimentLabel.NEGATIVE,
            sentiment_score=0.85,
            category_label=CategoryLabel.BILLING,
            category_confidence=0.92,
            ai_analysis={"summary": "Test summary"}
        )
        
        ticket = await create_test_ticket(db_session)
        
        mock_analyzer = TicketAnalyzer()
        engine = AIAnalysisEngine(db=db_session, analyzer=mock_analyzer, enabled=True)
        
        result = await engine.analyze_ticket(ticket.id, auto_save=True)
        
        assert result.success is True
        assert result.ticket is not None
        assert result.ticket.sentiment_label == SentimentLabel.NEGATIVE
        assert result.ticket.sentiment_score == 0.85
        assert result.ticket.category_label == CategoryLabel.BILLING
        assert result.ticket.category_confidence == 0.92
        assert result.ticket.ai_analysis is not None
    
    @pytest.mark.asyncio
    async def test_manual_update_analysis(self, db_session: AsyncSession):
        ticket = await create_test_ticket(db_session)
        
        engine = AIAnalysisEngine(db=db_session, enabled=True)
        
        result = await engine.manual_update_analysis(
            ticket_id=ticket.id,
            sentiment_label=SentimentLabel.POSITIVE,
            sentiment_score=0.75,
            category_label=CategoryLabel.TECHNICAL,
            category_confidence=0.88,
            ai_analysis={"manual_note": "Updated by agent"},
            actor_id="agent_001",
            reason="Manual review"
        )
        
        assert result.success is True
        assert result.ticket is not None
        assert result.ticket.sentiment_label == SentimentLabel.POSITIVE
        assert result.ticket.sentiment_score == 0.75
        assert result.ticket.category_label == CategoryLabel.TECHNICAL
        assert result.ticket.category_confidence == 0.88
        assert result.ticket.ai_analysis["manual_note"] == "Updated by agent"
    
    @pytest.mark.asyncio
    async def test_manual_update_analysis_ticket_not_found(self, db_session: AsyncSession):
        engine = AIAnalysisEngine(db=db_session, enabled=True)
        
        result = await engine.manual_update_analysis(
            ticket_id="non-existent-id",
            sentiment_label=SentimentLabel.POSITIVE
        )
        
        assert result.success is False
        assert "not found" in result.error.lower()
    
    @pytest.mark.asyncio
    async def test_manual_update_score_clamping(self, db_session: AsyncSession):
        ticket = await create_test_ticket(db_session)
        
        engine = AIAnalysisEngine(db=db_session, enabled=True)
        
        result = await engine.manual_update_analysis(
            ticket_id=ticket.id,
            sentiment_score=1.5,
            category_confidence=-0.5
        )
        
        assert result.success is True
        assert result.ticket.sentiment_score == 1.0
        assert result.ticket.category_confidence == 0.0


class TestAIRoutes:

    @pytest.mark.asyncio
    async def test_ai_health_check(self):
        async with AsyncClient(app=app, base_url="http://test") as client:
            response = await client.get(
                f"{settings.AI_END_PREFIX}/health",
                headers=get_agent_headers()
            )
            
            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["status"] == "ok"
            assert "enabled" in data
            assert "model" in data
    
    @pytest.mark.asyncio
    async def test_ai_config_endpoint(self, mock_ai_config):
        async with AsyncClient(app=app, base_url="http://test") as client:
            response = await client.get(
                f"{settings.AI_END_PREFIX}/config",
                headers=get_agent_headers()
            )
            
            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert "enabled" in data
            assert "model" in data
            assert "timeout" in data
            assert "max_tokens" in data
    
    @pytest.mark.asyncio
    async def test_customer_cannot_access_ai_endpoints(self, mock_ai_config):
        async with AsyncClient(app=app, base_url="http://test") as client:
            response = await client.get(
                f"{settings.AI_END_PREFIX}/config",
                headers=get_customer_headers()
            )
            
            assert response.status_code == status.HTTP_403_FORBIDDEN
    
    @pytest.mark.asyncio
    async def test_analyze_text_requires_auth(self):
        async with AsyncClient(app=app, base_url="http://test") as client:
            response = await client.post(
                f"{settings.AI_END_PREFIX}/analyze/text",
                json={
                    "title": "Test",
                    "description": "Test description"
                }
            )
            
            assert response.status_code == status.HTTP_403_FORBIDDEN
    
    @pytest.mark.asyncio
    @patch('app.routers.ai.TicketAnalyzer')
    async def test_analyze_text_endpoint(self, mock_analyzer_class, mock_ai_config):
        mock_analyzer = MagicMock()
        mock_analyzer.analyze = AsyncMock(return_value=TicketAnalysisResult(
            success=True,
            sentiment_label=SentimentLabel.NEGATIVE,
            sentiment_score=0.85,
            category_label=CategoryLabel.BILLING,
            category_confidence=0.92,
            ai_analysis={"summary": "Test"}
        ))
        mock_analyzer_class.return_value = mock_analyzer
        
        async with AsyncClient(app=app, base_url="http://test") as client:
            response = await client.post(
                f"{settings.AI_END_PREFIX}/analyze/text",
                headers=get_agent_headers(),
                json={
                    "title": "Billing Issue",
                    "description": "I have an unexpected charge on my bill"
                }
            )
            
            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["success"] is True
            assert data["sentiment_label"] == "negative"
            assert data["category_label"] == "billing"
    
    @pytest.mark.asyncio
    @patch('app.routers.ai.TicketAnalyzer')
    async def test_analyze_ticket_endpoint(self, mock_analyzer_class, mock_ai_config):
        mock_analyzer = MagicMock()
        mock_analyzer.analyze = AsyncMock(return_value=TicketAnalysisResult(
            success=True,
            sentiment_label=SentimentLabel.NEGATIVE,
            sentiment_score=0.85,
            category_label=CategoryLabel.BILLING,
            category_confidence=0.92,
            ai_analysis={"summary": "Test"}
        ))
        mock_analyzer_class.return_value = mock_analyzer
        
        async with AsyncClient(app=app, base_url="http://test") as client:
            create_response = await client.post(
                f"{settings.C_END_PREFIX}/tickets",
                headers=get_customer_headers(),
                json={
                    "title": "Test Ticket",
                    "description": "Test description",
                    "priority": "medium"
                }
            )
            ticket_id = create_response.json()["id"]
            
            analyze_response = await client.post(
                f"{settings.AI_END_PREFIX}/tickets/{ticket_id}/analyze",
                headers=get_agent_headers()
            )
            
            assert analyze_response.status_code == status.HTTP_200_OK
            data = analyze_response.json()
            assert data["sentiment_label"] == "negative"
            assert data["category_label"] == "billing"
    
    @pytest.mark.asyncio
    async def test_analyze_ticket_not_found(self, mock_ai_config):
        async with AsyncClient(app=app, base_url="http://test") as client:
            response = await client.post(
                f"{settings.AI_END_PREFIX}/tickets/non-existent-id/analyze",
                headers=get_agent_headers()
            )
            
            assert response.status_code == status.HTTP_404_NOT_FOUND
    
    @pytest.mark.asyncio
    async def test_update_ticket_analysis_endpoint(self, mock_ai_config):
        async with AsyncClient(app=app, base_url="http://test") as client:
            create_response = await client.post(
                f"{settings.C_END_PREFIX}/tickets",
                headers=get_customer_headers(),
                json={
                    "title": "Test Ticket",
                    "description": "Test description",
                    "priority": "medium"
                }
            )
            ticket_id = create_response.json()["id"]
            
            update_response = await client.patch(
                f"{settings.AI_END_PREFIX}/tickets/{ticket_id}/analysis",
                headers=get_agent_headers(),
                json={
                    "sentiment_label": "positive",
                    "sentiment_score": 0.75,
                    "category_label": "technical",
                    "category_confidence": 0.88,
                    "ai_analysis": {
                        "manual_review": "Reviewed by agent",
                        "priority_override": "high"
                    }
                }
            )
            
            assert update_response.status_code == status.HTTP_200_OK
            data = update_response.json()
            assert data["sentiment_label"] == "positive"
            assert data["sentiment_score"] == 0.75
            assert data["category_label"] == "technical"
            assert data["category_confidence"] == 0.88
            assert data["ai_analysis"]["manual_review"] == "Reviewed by agent"
    
    @pytest.mark.asyncio
    async def test_update_analysis_ticket_not_found(self, mock_ai_config):
        async with AsyncClient(app=app, base_url="http://test") as client:
            response = await client.patch(
                f"{settings.AI_END_PREFIX}/tickets/non-existent-id/analysis",
                headers=get_agent_headers(),
                json={
                    "sentiment_label": "positive"
                }
            )
            
            assert response.status_code == status.HTTP_404_NOT_FOUND
