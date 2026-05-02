from sqlalchemy import Column, String, Text, DateTime, Enum, ForeignKey, Float, JSON
from sqlalchemy.orm import relationship
from datetime import datetime, UTC
import uuid
from ..database import Base
from ..models.schemas import TicketStatus, TicketPriority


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


class Ticket(Base):
    __tablename__ = "tickets"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    title = Column(String(100), nullable=False)
    description = Column(Text, nullable=False)
    status = Column(Enum(TicketStatus), default=TicketStatus.OPEN, nullable=False, index=True)
    priority = Column(Enum(TicketPriority), default=TicketPriority.MEDIUM, nullable=False, index=True)
    
    customer_id = Column(String, nullable=False, index=True)
    assigned_agent_id = Column(String, nullable=True, index=True)
    
    sentiment_label = Column(Enum(SentimentLabel), default=SentimentLabel.UNKNOWN, nullable=True)
    sentiment_score = Column(Float, default=0.0, nullable=True)
    
    category_label = Column(Enum(CategoryLabel), default=CategoryLabel.OTHER, nullable=True)
    category_confidence = Column(Float, default=0.0, nullable=True)
    
    ai_analysis = Column(JSON, nullable=True)
    
    created_at = Column(DateTime, default=lambda: datetime.now(UTC), nullable=False, index=True)
    updated_at = Column(DateTime, default=lambda: datetime.now(UTC), onupdate=lambda: datetime.now(UTC), nullable=False)
    resolved_at = Column(DateTime, nullable=True)
    closed_at = Column(DateTime, nullable=True)

    transitions = relationship("TicketTransition", back_populates="ticket", order_by="TicketTransition.created_at")


class TicketTransition(Base):
    __tablename__ = "ticket_transitions"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    ticket_id = Column(String, ForeignKey("tickets.id", ondelete="CASCADE"), nullable=False, index=True)
    
    from_status = Column(Enum(TicketStatus), nullable=False)
    to_status = Column(Enum(TicketStatus), nullable=False)
    
    actor_id = Column(String, nullable=False, index=True)
    actor_role = Column(String, nullable=False)
    
    reason = Column(Text, nullable=True)
    metadata_ = Column("metadata", JSON, nullable=True)
    
    created_at = Column(DateTime, default=lambda: datetime.now(UTC), nullable=False, index=True)

    ticket = relationship("Ticket", back_populates="transitions")
