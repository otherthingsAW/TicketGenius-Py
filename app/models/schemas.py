from pydantic import BaseModel, Field, ConfigDict
from typing import Optional
from datetime import datetime
from enum import Enum


class TicketStatus(str, Enum):
    OPEN = "open"
    IN_PROGRESS = "in_progress"
    RESOLVED = "resolved"
    CLOSED = "closed"


class TicketPriority(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    URGENT = "urgent"


class TicketCreate(BaseModel):
    title: str = Field(..., min_length=5, max_length=100)
    description: str = Field(..., min_length=10, max_length=1000)
    priority: TicketPriority = TicketPriority.MEDIUM


class TicketResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    
    id: str
    title: str
    description: str
    status: TicketStatus
    priority: TicketPriority
    customer_id: str
    created_at: datetime
    updated_at: datetime
    assigned_agent_id: Optional[str] = None


class TicketUpdate(BaseModel):
    status: Optional[TicketStatus] = None
    priority: Optional[TicketPriority] = None
    assigned_agent_id: Optional[str] = None


class UserRole(str, Enum):
    CUSTOMER = "customer"
    AGENT = "agent"


class UserInfo(BaseModel):
    user_id: str
    role: UserRole
    email: Optional[str] = None
    name: Optional[str] = None
