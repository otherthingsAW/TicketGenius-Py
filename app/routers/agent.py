from fastapi import APIRouter, Request, HTTPException, status, Query, Depends
from typing import List, Optional, Dict, Any
from datetime import datetime
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.future import select
from sqlalchemy import func

from ..database import get_db
from ..models.schemas import (
    TicketResponse, 
    TicketUpdate, 
    UserInfo,
    TicketTransitionResponse,
    AIAnalysisUpdate
)
from ..models.enums import TicketStatus, TicketPriority
from ..models.models import Ticket, TicketTransition
from ..services.state_machine import TicketStateMachine

router = APIRouter(tags=["Agent"])


async def get_agent_ticket(
    ticket_id: str,
    db: AsyncSession
) -> Ticket:
    result = await db.execute(
        select(Ticket).where(Ticket.id == ticket_id)
    )
    ticket = result.scalar_one_or_none()
    if not ticket:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Ticket not found"
        )
    return ticket


@router.get("/tickets", response_model=List[TicketResponse])
async def list_all_tickets(
    request: Request,
    status_filter: Optional[TicketStatus] = Query(None, alias="status"),
    priority_filter: Optional[TicketPriority] = Query(None, alias="priority"),
    assigned_to_me: bool = Query(False),
    customer_id: Optional[str] = None,
    db: AsyncSession = Depends(get_db)
):
    current_user: UserInfo = request.state.current_user
    
    query = select(Ticket)
    
    filters = []
    if status_filter:
        filters.append(Ticket.status == status_filter)
    if priority_filter:
        filters.append(Ticket.priority == priority_filter)
    if assigned_to_me:
        filters.append(Ticket.assigned_agent_id == current_user.user_id)
    if customer_id:
        filters.append(Ticket.customer_id == customer_id)
    
    if filters:
        query = query.where(*filters)
    
    query = query.order_by(Ticket.created_at.desc())
    
    result = await db.execute(query)
    tickets = result.scalars().all()
    
    return list(tickets)


@router.get("/tickets/{ticket_id}", response_model=TicketResponse)
async def get_ticket_detail(
    request: Request, 
    ticket_id: str,
    db: AsyncSession = Depends(get_db)
):
    ticket = await get_agent_ticket(ticket_id, db)
    return ticket


@router.get("/tickets/{ticket_id}/history", response_model=List[TicketTransitionResponse])
async def get_ticket_history(
    request: Request,
    ticket_id: str,
    db: AsyncSession = Depends(get_db)
):
    ticket = await get_agent_ticket(ticket_id, db)
    
    result = await db.execute(
        select(TicketTransition)
        .where(TicketTransition.ticket_id == ticket.id)
        .order_by(TicketTransition.created_at.asc())
    )
    transitions = result.scalars().all()
    
    return list(transitions)


@router.put("/tickets/{ticket_id}", response_model=TicketResponse)
async def update_ticket(
    request: Request, 
    ticket_id: str, 
    ticket_update: TicketUpdate,
    db: AsyncSession = Depends(get_db)
):
    current_user: UserInfo = request.state.current_user
    
    ticket = await get_agent_ticket(ticket_id, db)
    old_status = ticket.status
    
    update_data = ticket_update.model_dump(exclude_unset=True)
    
    if ticket_update.status and ticket_update.status != old_status:
        state_machine = TicketStateMachine(db)
        result = await state_machine.transition(
            ticket_id=ticket.id,
            new_status=ticket_update.status,
            actor_id=current_user.user_id,
            actor_role=current_user.role,
            reason="Status updated via PUT"
        )
        
        if not result.success:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=result.error
            )
        
        ticket = result.ticket
        update_data.pop('status', None)
    
    for key, value in update_data.items():
        setattr(ticket, key, value)
    
    await db.flush()
    await db.refresh(ticket)
    
    return ticket


@router.post("/tickets/{ticket_id}/assign")
async def assign_ticket(
    request: Request, 
    ticket_id: str,
    agent_id: Optional[str] = None,
    reason: Optional[str] = None,
    db: AsyncSession = Depends(get_db)
):
    current_user: UserInfo = request.state.current_user
    
    assigned_agent = agent_id if agent_id else current_user.user_id
    
    state_machine = TicketStateMachine(db)
    result = await state_machine.assign_agent(
        ticket_id=ticket_id,
        agent_id=assigned_agent,
        actor_id=current_user.user_id,
        actor_role=current_user.role,
        reason=reason
    )
    
    if not result.success:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=result.error
        )
    
    await db.flush()
    await db.refresh(result.ticket)
    
    return {
        "ticket_id": ticket_id,
        "assigned_to": assigned_agent,
        "status": result.ticket.status.value,
        "message": "Ticket assigned successfully"
    }


@router.post("/tickets/{ticket_id}/resolve", response_model=TicketResponse)
async def resolve_ticket(
    request: Request,
    ticket_id: str,
    reason: Optional[str] = None,
    db: AsyncSession = Depends(get_db)
):
    current_user: UserInfo = request.state.current_user
    
    state_machine = TicketStateMachine(db)
    result = await state_machine.resolve(
        ticket_id=ticket_id,
        actor_id=current_user.user_id,
        actor_role=current_user.role,
        reason=reason
    )
    
    if not result.success:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=result.error
        )
    
    await db.flush()
    await db.refresh(result.ticket)
    
    return result.ticket


@router.post("/tickets/{ticket_id}/close", response_model=TicketResponse)
async def close_ticket(
    request: Request,
    ticket_id: str,
    reason: Optional[str] = None,
    db: AsyncSession = Depends(get_db)
):
    current_user: UserInfo = request.state.current_user
    
    state_machine = TicketStateMachine(db)
    result = await state_machine.close(
        ticket_id=ticket_id,
        actor_id=current_user.user_id,
        actor_role=current_user.role,
        reason=reason
    )
    
    if not result.success:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=result.error
        )
    
    await db.flush()
    await db.refresh(result.ticket)
    
    return result.ticket


@router.post("/tickets/{ticket_id}/reopen", response_model=TicketResponse)
async def reopen_ticket(
    request: Request,
    ticket_id: str,
    reason: Optional[str] = None,
    db: AsyncSession = Depends(get_db)
):
    current_user: UserInfo = request.state.current_user
    
    state_machine = TicketStateMachine(db)
    result = await state_machine.reopen(
        ticket_id=ticket_id,
        actor_id=current_user.user_id,
        actor_role=current_user.role,
        reason=reason
    )
    
    if not result.success:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=result.error
        )
    
    await db.flush()
    await db.refresh(result.ticket)
    
    return result.ticket


@router.patch("/tickets/{ticket_id}/ai-analysis", response_model=TicketResponse)
async def update_ai_analysis(
    request: Request,
    ticket_id: str,
    analysis: AIAnalysisUpdate,
    db: AsyncSession = Depends(get_db)
):
    current_user: UserInfo = request.state.current_user
    
    ticket = await get_agent_ticket(ticket_id, db)
    
    update_data = analysis.model_dump(exclude_unset=True)
    
    for key, value in update_data.items():
        setattr(ticket, key, value)
    
    await db.flush()
    await db.refresh(ticket)
    
    return ticket


@router.get("/dashboard/stats")
async def get_dashboard_stats(
    request: Request,
    db: AsyncSession = Depends(get_db)
):
    current_user: UserInfo = request.state.current_user
    
    stats = {}
    
    total_result = await db.execute(select(func.count(Ticket.id)))
    stats["total_tickets"] = total_result.scalar() or 0
    
    status_query = select(Ticket.status, func.count(Ticket.id)).group_by(Ticket.status)
    status_result = await db.execute(status_query)
    status_rows = status_result.all()
    status_counts = {row[0].value if hasattr(row[0], 'value') else row[0]: row[1] for row in status_rows}
    
    stats["by_status"] = {
        "open": status_counts.get("open", 0),
        "in_progress": status_counts.get("in_progress", 0),
        "resolved": status_counts.get("resolved", 0),
        "closed": status_counts.get("closed", 0)
    }
    
    priority_query = select(Ticket.priority, func.count(Ticket.id)).group_by(Ticket.priority)
    priority_result = await db.execute(priority_query)
    priority_rows = priority_result.all()
    priority_counts = {row[0].value if hasattr(row[0], 'value') else row[0]: row[1] for row in priority_rows}
    
    stats["by_priority"] = {
        "low": priority_counts.get("low", 0),
        "medium": priority_counts.get("medium", 0),
        "high": priority_counts.get("high", 0),
        "urgent": priority_counts.get("urgent", 0)
    }
    
    assigned_query = select(func.count(Ticket.id)).where(
        Ticket.assigned_agent_id == current_user.user_id
    )
    assigned_result = await db.execute(assigned_query)
    stats["assigned_to_me"] = assigned_result.scalar() or 0
    
    return stats


@router.get("/health")
async def health_check():
    return {"status": "ok", "endpoint": "agent"}
