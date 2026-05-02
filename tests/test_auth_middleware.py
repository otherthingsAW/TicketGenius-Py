import pytest
from httpx import AsyncClient
from fastapi import status
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
from sqlalchemy.pool import StaticPool

from app.main import app
from app.config import settings
from app.database import Base, get_db
from app.middleware.auth import create_test_token
from app.models.enums import UserRole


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


class TestCustomerAccess:

    @pytest.mark.asyncio
    async def test_customer_can_access_c_end(self):
        async with AsyncClient(app=app, base_url="http://test") as client:
            response = await client.get(
                f"{settings.C_END_PREFIX}/health",
                headers=get_customer_headers()
            )
            
            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["status"] == "ok"
            assert data["endpoint"] == "customer"

    @pytest.mark.asyncio
    async def test_customer_cannot_access_b_end(self):
        async with AsyncClient(app=app, base_url="http://test") as client:
            response = await client.get(
                f"{settings.B_END_PREFIX}/health",
                headers=get_customer_headers()
            )
            
            assert response.status_code == status.HTTP_403_FORBIDDEN
            data = response.json()
            assert data["error"] == "Forbidden"
            assert "Agent access only" in data["detail"]

    @pytest.mark.asyncio
    async def test_customer_cannot_access_b_end_dashboard(self):
        async with AsyncClient(app=app, base_url="http://test") as client:
            response = await client.get(
                f"{settings.B_END_PREFIX}/dashboard/stats",
                headers=get_customer_headers()
            )
            
            assert response.status_code == status.HTTP_403_FORBIDDEN

    @pytest.mark.asyncio
    async def test_unauthenticated_cannot_access_c_end(self):
        async with AsyncClient(app=app, base_url="http://test") as client:
            response = await client.get(f"{settings.C_END_PREFIX}/health")
            
            assert response.status_code == status.HTTP_403_FORBIDDEN

    @pytest.mark.asyncio
    async def test_invalid_token_cannot_access_c_end(self):
        async with AsyncClient(app=app, base_url="http://test") as client:
            headers = {"Authorization": "Bearer invalid_token_here"}
            response = await client.get(
                f"{settings.C_END_PREFIX}/health",
                headers=headers
            )
            
            assert response.status_code == status.HTTP_403_FORBIDDEN

    @pytest.mark.asyncio
    async def test_wrong_scheme_cannot_access(self):
        async with AsyncClient(app=app, base_url="http://test") as client:
            token = create_test_token("user_001", UserRole.CUSTOMER)
            headers = {"Authorization": f"Basic {token}"}
            response = await client.get(
                f"{settings.C_END_PREFIX}/health",
                headers=headers
            )
            
            assert response.status_code == status.HTTP_403_FORBIDDEN


class TestAgentAccess:

    @pytest.mark.asyncio
    async def test_agent_can_access_c_end(self):
        async with AsyncClient(app=app, base_url="http://test") as client:
            response = await client.get(
                f"{settings.C_END_PREFIX}/health",
                headers=get_agent_headers()
            )
            
            assert response.status_code == status.HTTP_200_OK

    @pytest.mark.asyncio
    async def test_agent_can_access_b_end(self):
        async with AsyncClient(app=app, base_url="http://test") as client:
            response = await client.get(
                f"{settings.B_END_PREFIX}/health",
                headers=get_agent_headers()
            )
            
            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["status"] == "ok"
            assert data["endpoint"] == "agent"

    @pytest.mark.asyncio
    async def test_agent_can_access_dashboard(self):
        async with AsyncClient(app=app, base_url="http://test") as client:
            response = await client.get(
                f"{settings.B_END_PREFIX}/dashboard/stats",
                headers=get_agent_headers()
            )
            
            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert "total_tickets" in data
            assert "by_status" in data
            assert "by_priority" in data

    @pytest.mark.asyncio
    async def test_unauthenticated_cannot_access_b_end(self):
        async with AsyncClient(app=app, base_url="http://test") as client:
            response = await client.get(f"{settings.B_END_PREFIX}/health")
            
            assert response.status_code == status.HTTP_403_FORBIDDEN


class TestPublicRoutes:

    @pytest.mark.asyncio
    async def test_root_endpoint_is_public(self):
        async with AsyncClient(app=app, base_url="http://test") as client:
            response = await client.get("/")
            
            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["app"] == settings.APP_NAME

    @pytest.mark.asyncio
    async def test_health_endpoint_is_public(self):
        async with AsyncClient(app=app, base_url="http://test") as client:
            response = await client.get("/health")
            
            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["status"] == "healthy"


class TestInvalidRole:

    @pytest.mark.asyncio
    async def test_invalid_role_token_is_rejected(self):
        from jose import jwt
        from datetime import datetime, timedelta
        
        expire = datetime.utcnow() + timedelta(minutes=30)
        to_encode = {
            "sub": "invalid_user",
            "role": "invalid_role",
            "exp": expire
        }
        invalid_token = jwt.encode(to_encode, settings.SECRET_KEY, algorithm=settings.ALGORITHM)
        
        async with AsyncClient(app=app, base_url="http://test") as client:
            headers = {"Authorization": f"Bearer {invalid_token}"}
            response = await client.get(
                f"{settings.C_END_PREFIX}/health",
                headers=headers
            )
            
            assert response.status_code == status.HTTP_403_FORBIDDEN
