from fastapi import APIRouter, Request, HTTPException, status, Depends, BackgroundTasks
from typing import Optional, Dict, Any
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from ..database import get_db
from ..models.schemas import (
    TicketResponse,
    AIAnalysisUpdate,
    UserInfo,
)
from ..models.enums import SentimentLabel, CategoryLabel
from ..services.ai_engine import AIAnalysisEngine
from ..services.llm_client import TicketAnalyzer, LLMClient, TicketAnalysisResult
from ..config import settings


router = APIRouter(tags=["AI Analysis"])


class TextAnalysisRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=100)
    description: str = Field(..., min_length=1, max_length=2000)


class TextAnalysisResponse(BaseModel):
    success: bool
    sentiment_label: SentimentLabel = SentimentLabel.UNKNOWN
    sentiment_score: float = 0.0
    category_label: CategoryLabel = CategoryLabel.OTHER
    category_confidence: float = 0.0
    ai_analysis: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


class BatchAnalysisRequest(BaseModel):
    ticket_ids: list[str] = Field(..., min_length=1, max_length=50)


class BatchAnalysisResult(BaseModel):
    ticket_id: str
    success: bool
    sentiment_label: Optional[SentimentLabel] = None
    sentiment_score: Optional[float] = None
    category_label: Optional[CategoryLabel] = None
    category_confidence: Optional[float] = None
    error: Optional[str] = None


class BatchAnalysisResponse(BaseModel):
    total: int
    success_count: int
    failed_count: int
    results: list[BatchAnalysisResult]


@router.get("/health")
async def ai_health_check():
    return {
        "status": "ok",
        "endpoint": "ai",
        "enabled": settings.AI_ANALYSIS_ENABLED,
        "model": settings.SILICONFLOW_MODEL,
        "api_configured": bool(settings.SILICONFLOW_API_KEY)
    }


@router.post("/analyze/text", response_model=TextAnalysisResponse)
async def analyze_text(
    request: Request,
    analysis_request: TextAnalysisRequest,
    db: AsyncSession = Depends(get_db),
):
    if not settings.AI_ANALYSIS_ENABLED:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="AI analysis is disabled"
        )
    
    if not settings.SILICONFLOW_API_KEY:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="LLM API key not configured"
        )
    
    llm_client = LLMClient()
    analyzer = TicketAnalyzer(llm_client=llm_client)
    
    try:
        result = await analyzer.analyze(
            title=analysis_request.title,
            description=analysis_request.description
        )
    finally:
        await llm_client.close()
    
    return TextAnalysisResponse(
        success=result.success,
        sentiment_label=result.sentiment_label,
        sentiment_score=result.sentiment_score,
        category_label=result.category_label,
        category_confidence=result.category_confidence,
        ai_analysis=result.ai_analysis,
        error=result.error,
    )


@router.post("/tickets/{ticket_id}/analyze", response_model=TicketResponse)
async def analyze_ticket(
    request: Request,
    ticket_id: str,
    auto_save: bool = True,
    db: AsyncSession = Depends(get_db),
):
    if not settings.AI_ANALYSIS_ENABLED:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="AI analysis is disabled"
        )
    
    if not settings.SILICONFLOW_API_KEY:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="LLM API key not configured"
        )
    
    llm_client = LLMClient()
    analyzer = TicketAnalyzer(llm_client=llm_client)
    engine = AIAnalysisEngine(db=db, analyzer=analyzer)
    
    try:
        result = await engine.analyze_ticket(
            ticket_id=ticket_id,
            auto_save=auto_save,
        )
    finally:
        await llm_client.close()
    
    if not result.success:
        if "not found" in (result.error or "").lower():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=result.error
            )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=result.error
        )
    
    await db.commit()
    
    return result.ticket


@router.patch("/tickets/{ticket_id}/analysis", response_model=TicketResponse)
async def update_ticket_analysis(
    request: Request,
    ticket_id: str,
    analysis: AIAnalysisUpdate,
    db: AsyncSession = Depends(get_db),
):
    current_user: UserInfo = request.state.current_user
    
    engine = AIAnalysisEngine(db=db, enabled=True)
    
    update_kwargs = {
        "ticket_id": ticket_id,
        "actor_id": current_user.user_id,
        "reason": "Manual analysis update via API",
    }
    
    if analysis.sentiment_label is not None:
        update_kwargs["sentiment_label"] = analysis.sentiment_label
    if analysis.sentiment_score is not None:
        update_kwargs["sentiment_score"] = analysis.sentiment_score
    if analysis.category_label is not None:
        update_kwargs["category_label"] = analysis.category_label
    if analysis.category_confidence is not None:
        update_kwargs["category_confidence"] = analysis.category_confidence
    if analysis.ai_analysis is not None:
        update_kwargs["ai_analysis"] = analysis.ai_analysis
    
    result = await engine.manual_update_analysis(**update_kwargs)
    
    if not result.success:
        if "not found" in (result.error or "").lower():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=result.error
            )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=result.error
        )
    
    await db.commit()
    
    return result.ticket


@router.post("/tickets/batch-analyze", response_model=BatchAnalysisResponse)
async def batch_analyze_tickets(
    request: Request,
    batch_request: BatchAnalysisRequest,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
):
    if not settings.AI_ANALYSIS_ENABLED:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="AI analysis is disabled"
        )
    
    if not settings.SILICONFLOW_API_KEY:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="LLM API key not configured"
        )
    
    results = []
    success_count = 0
    failed_count = 0
    
    llm_client = LLMClient()
    analyzer = TicketAnalyzer(llm_client=llm_client)
    
    try:
        for ticket_id in batch_request.ticket_ids:
            engine = AIAnalysisEngine(db=db, analyzer=analyzer)
            
            result = await engine.analyze_ticket(
                ticket_id=ticket_id,
                auto_save=True,
            )
            
            if result.success:
                success_count += 1
                results.append(BatchAnalysisResult(
                    ticket_id=ticket_id,
                    success=True,
                    sentiment_label=result.analysis.sentiment_label if result.analysis else None,
                    sentiment_score=result.analysis.sentiment_score if result.analysis else None,
                    category_label=result.analysis.category_label if result.analysis else None,
                    category_confidence=result.analysis.category_confidence if result.analysis else None,
                ))
            else:
                failed_count += 1
                results.append(BatchAnalysisResult(
                    ticket_id=ticket_id,
                    success=False,
                    error=result.error,
                ))
    finally:
        await llm_client.close()
    
    await db.commit()
    
    return BatchAnalysisResponse(
        total=len(batch_request.ticket_ids),
        success_count=success_count,
        failed_count=failed_count,
        results=results,
    )


@router.get("/config")
async def get_ai_config(
    request: Request,
):
    return {
        "enabled": settings.AI_ANALYSIS_ENABLED,
        "model": settings.SILICONFLOW_MODEL,
        "timeout": settings.SILICONFLOW_TIMEOUT,
        "max_tokens": settings.SILICONFLOW_MAX_TOKENS,
        "temperature": settings.SILICONFLOW_TEMPERATURE,
        "retry_count": settings.AI_ANALYSIS_RETRY_COUNT,
        "api_configured": bool(settings.SILICONFLOW_API_KEY),
    }
