from typing import Optional, Dict, Any
from dataclasses import dataclass
from datetime import datetime, timezone
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.future import select

from ..config import settings
from ..models.models import Ticket, TicketTransition
from ..models.enums import TicketStatus, UserRole, SentimentLabel, CategoryLabel
from .llm_client import TicketAnalyzer, TicketAnalysisResult


@dataclass
class AnalysisUpdateResult:
    success: bool
    ticket: Optional[Ticket] = None
    analysis: Optional[TicketAnalysisResult] = None
    error: Optional[str] = None


class AIAnalysisEngine:
    def __init__(
        self,
        db: AsyncSession,
        analyzer: Optional[TicketAnalyzer] = None,
        enabled: Optional[bool] = None,
    ):
        self.db = db
        self.analyzer = analyzer or TicketAnalyzer()
        self.enabled = enabled if enabled is not None else settings.AI_ANALYSIS_ENABLED
    
    async def get_ticket(self, ticket_id: str) -> Optional[Ticket]:
        result = await self.db.execute(
            select(Ticket).where(Ticket.id == ticket_id)
        )
        return result.scalar_one_or_none()
    
    async def analyze_ticket(
        self,
        ticket_id: str,
        auto_save: bool = True,
    ) -> AnalysisUpdateResult:
        if not self.enabled:
            return AnalysisUpdateResult(
                success=False,
                error="AI analysis is disabled"
            )
        
        ticket = await self.get_ticket(ticket_id)
        if not ticket:
            return AnalysisUpdateResult(
                success=False,
                error=f"Ticket {ticket_id} not found"
            )
        
        analysis = await self.analyzer.analyze(
            title=ticket.title,
            description=ticket.description
        )
        
        if not analysis.success:
            return AnalysisUpdateResult(
                success=False,
                error=analysis.error or "Analysis failed"
            )
        
        if auto_save:
            update_result = await self.update_ticket_with_analysis(
                ticket_id=ticket_id,
                analysis=analysis
            )
            return update_result
        
        return AnalysisUpdateResult(
            success=True,
            ticket=ticket,
            analysis=analysis
        )
    
    async def update_ticket_with_analysis(
        self,
        ticket_id: str,
        analysis: TicketAnalysisResult,
        actor_id: Optional[str] = None,
        reason: Optional[str] = None,
    ) -> AnalysisUpdateResult:
        ticket = await self.get_ticket(ticket_id)
        if not ticket:
            return AnalysisUpdateResult(
                success=False,
                error=f"Ticket {ticket_id} not found"
            )
        
        if analysis.sentiment_label is not None:
            ticket.sentiment_label = analysis.sentiment_label
        if analysis.sentiment_score is not None:
            ticket.sentiment_score = analysis.sentiment_score
        if analysis.category_label is not None:
            ticket.category_label = analysis.category_label
        if analysis.category_confidence is not None:
            ticket.category_confidence = analysis.category_confidence
        
        if analysis.ai_analysis:
            existing_analysis = ticket.ai_analysis or {}
            existing_analysis.update(analysis.ai_analysis)
            existing_analysis["analyzed_at"] = datetime.now(timezone.utc).isoformat()
            ticket.ai_analysis = existing_analysis
        
        ticket.updated_at = datetime.now(timezone.utc)
        
        transition = TicketTransition(
            ticket_id=ticket.id,
            from_status=ticket.status,
            to_status=ticket.status,
            actor_id=actor_id or "ai-system",
            actor_role=UserRole.AGENT.value,
            reason=reason or "AI analysis updated",
            metadata_={
                "analysis_type": "ai_sentiment_category",
                "sentiment_label": analysis.sentiment_label.value,
                "sentiment_score": analysis.sentiment_score,
                "category_label": analysis.category_label.value,
                "category_confidence": analysis.category_confidence,
                "ai_analysis_summary": analysis.ai_analysis.get("summary") if analysis.ai_analysis else None,
            }
        )
        self.db.add(transition)
        
        await self.db.flush()
        await self.db.refresh(ticket)
        
        return AnalysisUpdateResult(
            success=True,
            ticket=ticket,
            analysis=analysis
        )
    
    async def manual_update_analysis(
        self,
        ticket_id: str,
        sentiment_label: Optional[SentimentLabel] = None,
        sentiment_score: Optional[float] = None,
        category_label: Optional[CategoryLabel] = None,
        category_confidence: Optional[float] = None,
        ai_analysis: Optional[Dict[str, Any]] = None,
        actor_id: Optional[str] = None,
        reason: Optional[str] = None,
    ) -> AnalysisUpdateResult:
        ticket = await self.get_ticket(ticket_id)
        if not ticket:
            return AnalysisUpdateResult(
                success=False,
                error=f"Ticket {ticket_id} not found"
            )
        
        if sentiment_label is not None:
            ticket.sentiment_label = sentiment_label
        if sentiment_score is not None:
            ticket.sentiment_score = max(0.0, min(1.0, sentiment_score))
        if category_label is not None:
            ticket.category_label = category_label
        if category_confidence is not None:
            ticket.category_confidence = max(0.0, min(1.0, category_confidence))
        
        if ai_analysis:
            existing_analysis = ticket.ai_analysis or {}
            existing_analysis.update(ai_analysis)
            existing_analysis["updated_at"] = datetime.now(timezone.utc).isoformat()
            existing_analysis["update_source"] = "manual"
            ticket.ai_analysis = existing_analysis
        
        ticket.updated_at = datetime.now(timezone.utc)
        
        transition_metadata = {
            "analysis_type": "manual_update",
        }
        if sentiment_label:
            transition_metadata["sentiment_label"] = sentiment_label.value
        if sentiment_score is not None:
            transition_metadata["sentiment_score"] = sentiment_score
        if category_label:
            transition_metadata["category_label"] = category_label.value
        if category_confidence is not None:
            transition_metadata["category_confidence"] = category_confidence
        
        transition = TicketTransition(
            ticket_id=ticket.id,
            from_status=ticket.status,
            to_status=ticket.status,
            actor_id=actor_id or "manual",
            actor_role=UserRole.AGENT.value,
            reason=reason or "Manual analysis update",
            metadata_=transition_metadata
        )
        self.db.add(transition)
        
        await self.db.flush()
        await self.db.refresh(ticket)
        
        analysis = TicketAnalysisResult(
            success=True,
            sentiment_label=ticket.sentiment_label or SentimentLabel.UNKNOWN,
            sentiment_score=ticket.sentiment_score or 0.0,
            category_label=ticket.category_label or CategoryLabel.OTHER,
            category_confidence=ticket.category_confidence or 0.0,
            ai_analysis=ticket.ai_analysis,
        )
        
        return AnalysisUpdateResult(
            success=True,
            ticket=ticket,
            analysis=analysis
        )
