from fastapi import APIRouter, Request, HTTPException, status, Query
from typing import List, Optional
from datetime import datetime
from app.models.schemas import (
    TicketResponse, 
    TicketUpdate, 
    TicketStatus,
    TicketPriority,
    UserInfo
)
from app.routers.customer import mock_tickets_db

router = APIRouter(tags=["Agent"])


@router.get("/tickets", response_model=List[TicketResponse])
async def list_all_tickets(
    request: Request,
    status_filter: Optional[TicketStatus] = Query(None, alias="status"),
    priority_filter: Optional[TicketPriority] = Query(None, alias="priority"),
    assigned_to_me: bool = Query(False)
):
    current_user: UserInfo = request.state.current_user
    
    filtered_tickets = list(mock_tickets_db.values())
    
    if status_filter:
        filtered_tickets = [t for t in filtered_tickets if t.status == status_filter]
    
    if priority_filter:
        filtered_tickets = [t for t in filtered_tickets if t.priority == priority_filter]
    
    if assigned_to_me:
        filtered_tickets = [t for t in filtered_tickets if t.assigned_agent_id == current_user.user_id]
    
    return filtered_tickets


@router.get("/tickets/{ticket_id}", response_model=TicketResponse)
async def get_ticket_detail(request: Request, ticket_id: str):
    ticket = mock_tickets_db.get(ticket_id)
    if not ticket:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Ticket not found"
        )
    
    return ticket


@router.put("/tickets/{ticket_id}", response_model=TicketResponse)
async def update_ticket(
    request: Request, 
    ticket_id: str, 
    ticket_update: TicketUpdate
):
    current_user: UserInfo = request.state.current_user
    
    ticket = mock_tickets_db.get(ticket_id)
    if not ticket:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Ticket not found"
        )
    
    update_data = ticket_update.model_dump(exclude_unset=True)
    update_data["updated_at"] = datetime.utcnow()
    
    for key, value in update_data.items():
        setattr(ticket, key, value)
    
    mock_tickets_db[ticket_id] = ticket
    return ticket


@router.post("/tickets/{ticket_id}/assign")
async def assign_ticket(
    request: Request, 
    ticket_id: str,
    agent_id: Optional[str] = None
):
    current_user: UserInfo = request.state.current_user
    
    ticket = mock_tickets_db.get(ticket_id)
    if not ticket:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Ticket not found"
        )
    
    assigned_agent = agent_id if agent_id else current_user.user_id
    ticket.assigned_agent_id = assigned_agent
    ticket.updated_at = datetime.utcnow()
    ticket.status = TicketStatus.IN_PROGRESS
    
    mock_tickets_db[ticket_id] = ticket
    
    return {
        "ticket_id": ticket_id,
        "assigned_to": assigned_agent,
        "status": ticket.status,
        "message": "Ticket assigned successfully"
    }


@router.get("/dashboard/stats")
async def get_dashboard_stats(request: Request):
    current_user: UserInfo = request.state.current_user
    
    all_tickets = list(mock_tickets_db.values())
    
    stats = {
        "total_tickets": len(all_tickets),
        "by_status": {
            "open": len([t for t in all_tickets if t.status == TicketStatus.OPEN]),
            "in_progress": len([t for t in all_tickets if t.status == TicketStatus.IN_PROGRESS]),
            "resolved": len([t for t in all_tickets if t.status == TicketStatus.RESOLVED]),
            "closed": len([t for t in all_tickets if t.status == TicketStatus.CLOSED])
        },
        "by_priority": {
            "low": len([t for t in all_tickets if t.priority == TicketPriority.LOW]),
            "medium": len([t for t in all_tickets if t.priority == TicketPriority.MEDIUM]),
            "high": len([t for t in all_tickets if t.priority == TicketPriority.HIGH]),
            "urgent": len([t for t in all_tickets if t.priority == TicketPriority.URGENT])
        },
        "assigned_to_me": len([t for t in all_tickets if t.assigned_agent_id == current_user.user_id])
    }
    
    return stats


@router.get("/health")
async def health_check():
    return {"status": "ok", "endpoint": "agent"}
