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
    AI_END_PREFIX: str = "/api/ai"
    
    DATABASE_URL: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/ticketgenius"
    TEST_DATABASE_URL: Optional[str] = None
    
    SILICONFLOW_API_KEY: str = ""
    SILICONFLOW_BASE_URL: str = "https://api.siliconflow.cn/v1"
    SILICONFLOW_MODEL: str = "deepseek-ai/DeepSeek-V2.5"
    SILICONFLOW_TIMEOUT: int = 30
    SILICONFLOW_MAX_TOKENS: int = 1024
    SILICONFLOW_TEMPERATURE: float = 0.1
    
    AI_ANALYSIS_ENABLED: bool = True
    AI_ANALYSIS_RETRY_COUNT: int = 3
    AI_ANALYSIS_RETRY_DELAY: float = 1.0


settings = Settings()
