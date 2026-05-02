import pytest
from httpx import AsyncClient
from fastapi import status
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
from sqlalchemy.pool import StaticPool

from app.main import app
from app.config import settings
from app.database import Base, get_db
from app.models.schemas import TicketStatus, UserRole, TicketPriority
from app.models.models import Ticket, TicketTransition
from app.services.state_machine import (
    TicketStateMachine,
    can_transition,
    can_role_transition,
    STATE_TRANSITIONS,
    ROLE_ALLOWED_TRANSITIONS
)
from app.middleware.auth import create_test_token


TEST_DATABASE_URL = "sqlite+aiosqlite:///:memory:"

engine = create_async_engine(
    TEST_DATABASE_URL,
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)

TestingSessionLocal = async_sessionmaker(
    engine, class_=AsyncSession, expire_on_commit=False
)


async def override_get_db():
    async with TestingSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


app.dependency_overrides[get_db] = override_get_db


@pytest.fixture(autouse=True)
async def setup_database():
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)


def get_customer_headers():
    token = create_test_token(
        user_id="customer_001",
        role=UserRole.CUSTOMER,
        email="customer@example.com",
        name="Test Customer"
    )
    return {"Authorization": f"Bearer {token}"}


def get_agent_headers():
    token = create_test_token(
        user_id="agent_001",
        role=UserRole.AGENT,
        email="agent@example.com",
        name="Test Agent"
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


class TestStateTransitionRules:

    def test_valid_state_transitions(self):
        assert can_transition(TicketStatus.OPEN, TicketStatus.IN_PROGRESS) is True
        assert can_transition(TicketStatus.IN_PROGRESS, TicketStatus.RESOLVED) is True
        assert can_transition(TicketStatus.IN_PROGRESS, TicketStatus.IN_PROGRESS) is True
        assert can_transition(TicketStatus.RESOLVED, TicketStatus.CLOSED) is True
        assert can_transition(TicketStatus.RESOLVED, TicketStatus.IN_PROGRESS) is True

    def test_invalid_state_transitions(self):
        assert can_transition(TicketStatus.OPEN, TicketStatus.RESOLVED) is False
        assert can_transition(TicketStatus.OPEN, TicketStatus.CLOSED) is False
        assert can_transition(TicketStatus.IN_PROGRESS, TicketStatus.CLOSED) is False
        assert can_transition(TicketStatus.RESOLVED, TicketStatus.OPEN) is False
        assert can_transition(TicketStatus.CLOSED, TicketStatus.OPEN) is False
        assert can_transition(TicketStatus.CLOSED, TicketStatus.IN_PROGRESS) is False
        assert can_transition(TicketStatus.CLOSED, TicketStatus.RESOLVED) is False

    def test_same_state_is_allowed(self):
        assert can_transition(TicketStatus.OPEN, TicketStatus.OPEN) is True
        assert can_transition(TicketStatus.IN_PROGRESS, TicketStatus.IN_PROGRESS) is True
        assert can_transition(TicketStatus.RESOLVED, TicketStatus.RESOLVED) is True
        assert can_transition(TicketStatus.CLOSED, TicketStatus.CLOSED) is True


class TestRoleBasedTransitions:

    def test_customer_allowed_transitions(self):
        assert can_role_transition(UserRole.CUSTOMER, TicketStatus.RESOLVED, TicketStatus.CLOSED) is True

    def test_customer_forbidden_transitions(self):
        assert can_role_transition(UserRole.CUSTOMER, TicketStatus.OPEN, TicketStatus.IN_PROGRESS) is False
        assert can_role_transition(UserRole.CUSTOMER, TicketStatus.IN_PROGRESS, TicketStatus.RESOLVED) is False
        assert can_role_transition(UserRole.CUSTOMER, TicketStatus.RESOLVED, TicketStatus.IN_PROGRESS) is False
        assert can_role_transition(UserRole.CUSTOMER, TicketStatus.IN_PROGRESS, TicketStatus.IN_PROGRESS) is False

    def test_agent_allowed_transitions(self):
        assert can_role_transition(UserRole.AGENT, TicketStatus.OPEN, TicketStatus.IN_PROGRESS) is True
        assert can_role_transition(UserRole.AGENT, TicketStatus.IN_PROGRESS, TicketStatus.RESOLVED) is True
        assert can_role_transition(UserRole.AGENT, TicketStatus.RESOLVED, TicketStatus.CLOSED) is True
        assert can_role_transition(UserRole.AGENT, TicketStatus.RESOLVED, TicketStatus.IN_PROGRESS) is True

    def test_agent_forbidden_transitions(self):
        assert can_role_transition(UserRole.AGENT, TicketStatus.OPEN, TicketStatus.RESOLVED) is False
        assert can_role_transition(UserRole.AGENT, TicketStatus.OPEN, TicketStatus.CLOSED) is False
        assert can_role_transition(UserRole.AGENT, TicketStatus.IN_PROGRESS, TicketStatus.CLOSED) is False


class TestStateMachineService:

    @pytest.mark.asyncio
    async def test_assign_agent_transitions_to_in_progress(self):
        async with TestingSessionLocal() as db:
            ticket = await create_test_ticket(db)
            assert ticket.status == TicketStatus.OPEN
            
            state_machine = TicketStateMachine(db)
            result = await state_machine.assign_agent(
                ticket_id=ticket.id,
                agent_id="agent_001",
                actor_id="agent_001",
                actor_role=UserRole.AGENT
            )
            
            assert result.success is True
            assert result.ticket.status == TicketStatus.IN_PROGRESS
            assert result.ticket.assigned_agent_id == "agent_001"

    @pytest.mark.asyncio
    async def test_resolve_from_in_progress(self):
        async with TestingSessionLocal() as db:
            ticket = await create_test_ticket(db)
            ticket.status = TicketStatus.IN_PROGRESS
            ticket.assigned_agent_id = "agent_001"
            await db.flush()
            
            state_machine = TicketStateMachine(db)
            result = await state_machine.resolve(
                ticket_id=ticket.id,
                actor_id="agent_001",
                actor_role=UserRole.AGENT
            )
            
            assert result.success is True
            assert result.ticket.status == TicketStatus.RESOLVED
            assert result.ticket.resolved_at is not None

    @pytest.mark.asyncio
    async def test_close_from_resolved(self):
        async with TestingSessionLocal() as db:
            ticket = await create_test_ticket(db)
            ticket.status = TicketStatus.RESOLVED
            await db.flush()
            
            state_machine = TicketStateMachine(db)
            result = await state_machine.close(
                ticket_id=ticket.id,
                actor_id="agent_001",
                actor_role=UserRole.AGENT
            )
            
            assert result.success is True
            assert result.ticket.status == TicketStatus.CLOSED
            assert result.ticket.closed_at is not None

    @pytest.mark.asyncio
    async def test_reopen_from_resolved(self):
        async with TestingSessionLocal() as db:
            ticket = await create_test_ticket(db)
            ticket.status = TicketStatus.RESOLVED
            await db.flush()
            
            state_machine = TicketStateMachine(db)
            result = await state_machine.reopen(
                ticket_id=ticket.id,
                actor_id="agent_001",
                actor_role=UserRole.AGENT
            )
            
            assert result.success is True
            assert result.ticket.status == TicketStatus.IN_PROGRESS

    @pytest.mark.asyncio
    async def test_invalid_transition_fails(self):
        async with TestingSessionLocal() as db:
            ticket = await create_test_ticket(db)
            assert ticket.status == TicketStatus.OPEN
            
            state_machine = TicketStateMachine(db)
            result = await state_machine.resolve(
                ticket_id=ticket.id,
                actor_id="agent_001",
                actor_role=UserRole.AGENT
            )
            
            assert result.success is False
            assert "Invalid state transition" in result.error
            assert ticket.status == TicketStatus.OPEN

    @pytest.mark.asyncio
    async def test_customer_cannot_resolve_ticket(self):
        async with TestingSessionLocal() as db:
            ticket = await create_test_ticket(db)
            ticket.status = TicketStatus.IN_PROGRESS
            await db.flush()
            
            state_machine = TicketStateMachine(db)
            result = await state_machine.resolve(
                ticket_id=ticket.id,
                actor_id="customer_001",
                actor_role=UserRole.CUSTOMER
            )
            
            assert result.success is False
            assert "not allowed" in result.error

    @pytest.mark.asyncio
    async def test_transition_record_created(self):
        async with TestingSessionLocal() as db:
            ticket = await create_test_ticket(db)
            
            state_machine = TicketStateMachine(db)
            result = await state_machine.assign_agent(
                ticket_id=ticket.id,
                agent_id="agent_001",
                actor_id="agent_001",
                actor_role=UserRole.AGENT,
                reason="Assigning to myself"
            )
            
            assert result.success is True
            assert result.transition is not None
            assert result.transition.from_status == TicketStatus.OPEN
            assert result.transition.to_status == TicketStatus.IN_PROGRESS
            assert result.transition.actor_id == "agent_001"
            assert result.transition.reason == "Assigning to myself"


class TestTicketAPI:

    @pytest.mark.asyncio
    async def test_create_ticket(self):
        async with AsyncClient(app=app, base_url="http://test") as client:
            response = await client.post(
                f"{settings.C_END_PREFIX}/tickets",
                headers=get_customer_headers(),
                json={
                    "title": "My Test Ticket",
                    "description": "This is a test ticket description",
                    "priority": "high"
                }
            )
            
            assert response.status_code == status.HTTP_201_CREATED
            data = response.json()
            assert data["title"] == "My Test Ticket"
            assert data["status"] == "open"
            assert data["priority"] == "high"
            assert "id" in data

    @pytest.mark.asyncio
    async def test_assign_ticket_via_api(self):
        async with AsyncClient(app=app, base_url="http://test") as client:
            create_response = await client.post(
                f"{settings.C_END_PREFIX}/tickets",
                headers=get_customer_headers(),
                json={
                    "title": "Test Ticket for Assignment",
                    "description": "Test ticket description",
                    "priority": "medium"
                }
            )
            ticket_id = create_response.json()["id"]
            
            assign_response = await client.post(
                f"{settings.B_END_PREFIX}/tickets/{ticket_id}/assign",
                headers=get_agent_headers()
            )
            
            assert assign_response.status_code == status.HTTP_200_OK
            data = assign_response.json()
            assert data["status"] == "in_progress"
            assert data["assigned_to"] == "agent_001"

    @pytest.mark.asyncio
    async def test_customer_cannot_assign_ticket(self):
        async with AsyncClient(app=app, base_url="http://test") as client:
            create_response = await client.post(
                f"{settings.C_END_PREFIX}/tickets",
                headers=get_customer_headers(),
                json={
                    "title": "Test Ticket",
                    "description": "Test ticket description",
                    "priority": "medium"
                }
            )
            ticket_id = create_response.json()["id"]
            
            assign_response = await client.post(
                f"{settings.B_END_PREFIX}/tickets/{ticket_id}/assign",
                headers=get_customer_headers()
            )
            
            assert assign_response.status_code == status.HTTP_403_FORBIDDEN

    @pytest.mark.asyncio
    async def test_illegal_direct_status_change_via_put(self):
        async with AsyncClient(app=app, base_url="http://test") as client:
            create_response = await client.post(
                f"{settings.C_END_PREFIX}/tickets",
                headers=get_customer_headers(),
                json={
                    "title": "Test Ticket",
                    "description": "Test ticket description",
                    "priority": "medium"
                }
            )
            ticket_id = create_response.json()["id"]
            
            update_response = await client.put(
                f"{settings.B_END_PREFIX}/tickets/{ticket_id}",
                headers=get_agent_headers(),
                json={"status": "resolved"}
            )
            
            assert update_response.status_code == status.HTTP_400_BAD_REQUEST
            data = update_response.json()
            assert "Invalid state transition" in data["detail"]

    @pytest.mark.asyncio
    async def test_full_lifecycle_workflow(self):
        async with AsyncClient(app=app, base_url="http://test") as client:
            create_response = await client.post(
                f"{settings.C_END_PREFIX}/tickets",
                headers=get_customer_headers(),
                json={
                    "title": "Full Lifecycle Test",
                    "description": "Testing the complete ticket lifecycle",
                    "priority": "urgent"
                }
            )
            ticket_id = create_response.json()["id"]
            assert create_response.json()["status"] == "open"
            
            assign_response = await client.post(
                f"{settings.B_END_PREFIX}/tickets/{ticket_id}/assign",
                headers=get_agent_headers()
            )
            assert assign_response.json()["status"] == "in_progress"
            
            resolve_response = await client.post(
                f"{settings.B_END_PREFIX}/tickets/{ticket_id}/resolve",
                headers=get_agent_headers()
            )
            assert resolve_response.status_code == status.HTTP_200_OK
            assert resolve_response.json()["status"] == "resolved"
            
            close_response = await client.post(
                f"{settings.B_END_PREFIX}/tickets/{ticket_id}/close",
                headers=get_agent_headers()
            )
            assert close_response.status_code == status.HTTP_200_OK
            assert close_response.json()["status"] == "closed"

    @pytest.mark.asyncio
    async def test_customer_can_close_resolved_ticket(self):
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
            
            await client.post(
                f"{settings.B_END_PREFIX}/tickets/{ticket_id}/assign",
                headers=get_agent_headers()
            )
            
            await client.post(
                f"{settings.B_END_PREFIX}/tickets/{ticket_id}/resolve",
                headers=get_agent_headers()
            )
            
            close_response = await client.post(
                f"{settings.C_END_PREFIX}/tickets/{ticket_id}/close",
                headers=get_customer_headers()
            )
            
            assert close_response.status_code == status.HTTP_200_OK
            assert close_response.json()["status"] == "closed"

    @pytest.mark.asyncio
    async def test_transition_history(self):
        async with AsyncClient(app=app, base_url="http://test") as client:
            create_response = await client.post(
                f"{settings.C_END_PREFIX}/tickets",
                headers=get_customer_headers(),
                json={
                    "title": "History Test",
                    "description": "Test transition history",
                    "priority": "medium"
                }
            )
            ticket_id = create_response.json()["id"]
            
            await client.post(
                f"{settings.B_END_PREFIX}/tickets/{ticket_id}/assign",
                headers=get_agent_headers()
            )
            
            history_response = await client.get(
                f"{settings.C_END_PREFIX}/tickets/{ticket_id}/history",
                headers=get_customer_headers()
            )
            
            assert history_response.status_code == status.HTTP_200_OK
            history = history_response.json()
            assert len(history) == 1
            assert history[0]["from_status"] == "open"
            assert history[0]["to_status"] == "in_progress"

    @pytest.mark.asyncio
    async def test_reopen_resolved_ticket(self):
        async with AsyncClient(app=app, base_url="http://test") as client:
            create_response = await client.post(
                f"{settings.C_END_PREFIX}/tickets",
                headers=get_customer_headers(),
                json={
                    "title": "Reopen Test",
                    "description": "Test reopening a ticket",
                    "priority": "medium"
                }
            )
            ticket_id = create_response.json()["id"]
            
            await client.post(
                f"{settings.B_END_PREFIX}/tickets/{ticket_id}/assign",
                headers=get_agent_headers()
            )
            
            await client.post(
                f"{settings.B_END_PREFIX}/tickets/{ticket_id}/resolve",
                headers=get_agent_headers()
            )
            
            reopen_response = await client.post(
                f"{settings.B_END_PREFIX}/tickets/{ticket_id}/reopen",
                headers=get_agent_headers()
            )
            
            assert reopen_response.status_code == status.HTTP_200_OK
            assert reopen_response.json()["status"] == "in_progress"


class TestAIAnalysisFields:

    @pytest.mark.asyncio
    async def test_update_ai_analysis(self):
        async with AsyncClient(app=app, base_url="http://test") as client:
            create_response = await client.post(
                f"{settings.C_END_PREFIX}/tickets",
                headers=get_customer_headers(),
                json={
                    "title": "AI Test",
                    "description": "Test AI analysis fields",
                    "priority": "medium"
                }
            )
            ticket_id = create_response.json()["id"]
            
            ai_response = await client.patch(
                f"{settings.B_END_PREFIX}/tickets/{ticket_id}/ai-analysis",
                headers=get_agent_headers(),
                json={
                    "sentiment_label": "negative",
                    "sentiment_score": 0.85,
                    "category_label": "technical",
                    "category_confidence": 0.92,
                    "ai_analysis": {
                        "keywords": ["error", "bug", "crash"],
                        "suggested_response": "We apologize for the inconvenience..."
                    }
                }
            )
            
            assert ai_response.status_code == status.HTTP_200_OK
            data = ai_response.json()
            assert data["sentiment_label"] == "negative"
            assert data["sentiment_score"] == 0.85
            assert data["category_label"] == "technical"
            assert data["category_confidence"] == 0.92
            assert data["ai_analysis"]["keywords"] == ["error", "bug", "crash"]
