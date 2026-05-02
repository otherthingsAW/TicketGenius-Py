from pydantic_settings import BaseSettings
from typing import Literal


class Settings(BaseSettings):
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

    class Config:
        env_file = ".env"


settings = Settings()
