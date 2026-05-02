from fastapi import APIRouter, Request, HTTPException, status
from typing import List
from datetime import datetime
from uuid import uuid4
from app.models.schemas import (
    TicketCreate, 
    TicketResponse, 
    TicketStatus,
    UserInfo
)

router = APIRouter(tags=["Customer"])

mock_tickets_db: dict = {}


@router.post("/tickets", response_model=TicketResponse, status_code=status.HTTP_201_CREATED)
async def create_ticket(request: Request, ticket: TicketCreate):
    current_user: UserInfo = request.state.current_user
    
    ticket_id = str(uuid4())
    now = datetime.utcnow()
    
    new_ticket = TicketResponse(
        id=ticket_id,
        title=ticket.title,
        description=ticket.description,
        status=TicketStatus.OPEN,
        priority=ticket.priority,
        customer_id=current_user.user_id,
        created_at=now,
        updated_at=now
    )
    
    mock_tickets_db[ticket_id] = new_ticket
    return new_ticket


@router.get("/tickets", response_model=List[TicketResponse])
async def list_my_tickets(request: Request):
    current_user: UserInfo = request.state.current_user
    
    user_tickets = [
        ticket for ticket in mock_tickets_db.values()
        if ticket.customer_id == current_user.user_id
    ]
    
    return user_tickets


@router.get("/tickets/{ticket_id}", response_model=TicketResponse)
async def get_ticket(request: Request, ticket_id: str):
    current_user: UserInfo = request.state.current_user
    
    ticket = mock_tickets_db.get(ticket_id)
    if not ticket:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Ticket not found"
        )
    
    if ticket.customer_id != current_user.user_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You can only access your own tickets"
        )
    
    return ticket


@router.get("/health")
async def health_check():
    return {"status": "ok", "endpoint": "customer"}
