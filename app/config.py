from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Literal, Optional


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env")
    
    APP_NAME: str = "TicketGenius-Py"
    VERSION: str = "1.0.0"
    DEBUG: bool = True
    
    SECRET_KEY: str = "your-secret-key-change-in-production"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    
    ROLE_CUSTOMER: Literal["customer"] = "customer"
    ROLE_AGENT: Literal["agent"] = "agent"
    
    C_END_PREFIX: str = "/api/c"
    B_END_PREFIX: str = "/api/b"
    
    DATABASE_URL: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/ticketgenius"
    TEST_DATABASE_URL: Optional[str] = None


settings = Settings()
