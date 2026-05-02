from pydantic import BaseModel, Field, ConfigDict
from typing import Optional, Dict, Any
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


class SentimentLabel(str, Enum):
    POSITIVE = "positive"
    NEUTRAL = "neutral"
    NEGATIVE = "negative"
    UNKNOWN = "unknown"


class CategoryLabel(str, Enum):
    BILLING = "billing"
    TECHNICAL = "technical"
    PRODUCT = "product"
    ACCOUNT = "account"
    FEEDBACK = "feedback"
    OTHER = "other"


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
    
    sentiment_label: Optional[SentimentLabel] = None
    sentiment_score: Optional[float] = None
    category_label: Optional[CategoryLabel] = None
    category_confidence: Optional[float] = None
    ai_analysis: Optional[Dict[str, Any]] = None
    
    resolved_at: Optional[datetime] = None
    closed_at: Optional[datetime] = None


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


class TicketTransitionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    
    id: str
    ticket_id: str
    from_status: TicketStatus
    to_status: TicketStatus
    actor_id: str
    actor_role: str
    reason: Optional[str] = None
    metadata_: Optional[Dict[str, Any]] = Field(None, alias="metadata")
    created_at: datetime


class AIAnalysisUpdate(BaseModel):
    sentiment_label: Optional[SentimentLabel] = None
    sentiment_score: Optional[float] = Field(None, ge=0.0, le=1.0)
    category_label: Optional[CategoryLabel] = None
    category_confidence: Optional[float] = Field(None, ge=0.0, le=1.0)
    ai_analysis: Optional[Dict[str, Any]] = None
