from fastapi import APIRouter, Request, HTTPException, status, Depends
from typing import List, Optional
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.future import select
from sqlalchemy import and_

from ..database import get_db
from ..models.schemas import (
    TicketCreate, 
    TicketResponse, 
    UserInfo,
    TicketTransitionResponse
)
from ..models.enums import TicketStatus, TicketPriority
from ..models.models import Ticket, TicketTransition
from ..services.state_machine import TicketStateMachine

router = APIRouter(tags=["Customer"])


async def get_customer_ticket(
    ticket_id: str,
    user_id: str,
    db: AsyncSession
) -> Ticket:
    result = await db.execute(
        select(Ticket).where(
            and_(
                Ticket.id == ticket_id,
                Ticket.customer_id == user_id
            )
        )
    )
    ticket = result.scalar_one_or_none()
    if not ticket:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Ticket not found or you don't have access to it"
        )
    return ticket


@router.post("/tickets", response_model=TicketResponse, status_code=status.HTTP_201_CREATED)
async def create_ticket(
    request: Request, 
    ticket: TicketCreate,
    db: AsyncSession = Depends(get_db)
):
    current_user: UserInfo = request.state.current_user
    
    new_ticket = Ticket(
        title=ticket.title,
        description=ticket.description,
        priority=ticket.priority,
        status=TicketStatus.OPEN,
        customer_id=current_user.user_id
    )
    
    db.add(new_ticket)
    await db.flush()
    await db.refresh(new_ticket)
    
    return new_ticket


@router.get("/tickets", response_model=List[TicketResponse])
async def list_my_tickets(
    request: Request,
    status_filter: Optional[TicketStatus] = None,
    priority_filter: Optional[TicketPriority] = None,
    db: AsyncSession = Depends(get_db)
):
    current_user: UserInfo = request.state.current_user
    
    query = select(Ticket).where(Ticket.customer_id == current_user.user_id)
    
    if status_filter:
        query = query.where(Ticket.status == status_filter)
    if priority_filter:
        query = query.where(Ticket.priority == priority_filter)
    
    query = query.order_by(Ticket.created_at.desc())
    
    result = await db.execute(query)
    tickets = result.scalars().all()
    
    return list(tickets)


@router.get("/tickets/{ticket_id}", response_model=TicketResponse)
async def get_ticket(
    request: Request, 
    ticket_id: str,
    db: AsyncSession = Depends(get_db)
):
    current_user: UserInfo = request.state.current_user
    ticket = await get_customer_ticket(ticket_id, current_user.user_id, db)
    return ticket


@router.get("/tickets/{ticket_id}/history", response_model=List[TicketTransitionResponse])
async def get_ticket_history(
    request: Request,
    ticket_id: str,
    db: AsyncSession = Depends(get_db)
):
    current_user: UserInfo = request.state.current_user
    
    ticket = await get_customer_ticket(ticket_id, current_user.user_id, db)
    
    result = await db.execute(
        select(TicketTransition)
        .where(TicketTransition.ticket_id == ticket.id)
        .order_by(TicketTransition.created_at.asc())
    )
    transitions = result.scalars().all()
    
    return list(transitions)


@router.post("/tickets/{ticket_id}/close", response_model=TicketResponse)
async def close_my_ticket(
    request: Request,
    ticket_id: str,
    reason: Optional[str] = None,
    db: AsyncSession = Depends(get_db)
):
    current_user: UserInfo = request.state.current_user
    
    ticket = await get_customer_ticket(ticket_id, current_user.user_id, db)
    
    state_machine = TicketStateMachine(db)
    result = await state_machine.close(
        ticket_id=ticket.id,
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


@router.get("/health")
async def health_check():
    return {"status": "ok", "endpoint": "customer"}
