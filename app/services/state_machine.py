from typing import Dict, Set, Optional, Any, List
from dataclasses import dataclass
from datetime import datetime, timezone

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.future import select
from sqlalchemy.orm import selectinload

from ..models.models import Ticket, TicketTransition
from ..models.enums import TicketStatus, UserRole


STATE_TRANSITIONS: Dict[TicketStatus, Set[TicketStatus]] = {
    TicketStatus.OPEN: {TicketStatus.IN_PROGRESS},
    TicketStatus.IN_PROGRESS: {TicketStatus.IN_PROGRESS, TicketStatus.RESOLVED},
    TicketStatus.RESOLVED: {TicketStatus.CLOSED, TicketStatus.IN_PROGRESS},
    TicketStatus.CLOSED: set(),
}


ROLE_ALLOWED_TRANSITIONS: Dict[UserRole, Dict[TicketStatus, Set[TicketStatus]]] = {
    UserRole.CUSTOMER: {
        TicketStatus.RESOLVED: {TicketStatus.CLOSED},
    },
    UserRole.AGENT: {
        TicketStatus.OPEN: {TicketStatus.IN_PROGRESS},
        TicketStatus.IN_PROGRESS: {TicketStatus.IN_PROGRESS, TicketStatus.RESOLVED},
        TicketStatus.RESOLVED: {TicketStatus.CLOSED, TicketStatus.IN_PROGRESS},
    },
}


class StateTransitionError(Exception):
    def __init__(self, from_status: TicketStatus, to_status: TicketStatus, reason: str):
        self.from_status = from_status
        self.to_status = to_status
        self.reason = reason
        super().__init__(f"Cannot transition from {from_status.value} to {to_status.value}: {reason}")


def can_transition(from_status: TicketStatus, to_status: TicketStatus) -> bool:
    if from_status == to_status:
        return True
    allowed = STATE_TRANSITIONS.get(from_status, set())
    return to_status in allowed


def can_role_transition(
    role: UserRole,
    from_status: TicketStatus,
    to_status: TicketStatus
) -> bool:
    if from_status == to_status:
        return True
    
    role_transitions = ROLE_ALLOWED_TRANSITIONS.get(role, {})
    allowed_from = role_transitions.get(from_status, set())
    return to_status in allowed_from


@dataclass
class TransitionResult:
    success: bool
    ticket: Optional[Ticket] = None
    transition: Optional[TicketTransition] = None
    error: Optional[str] = None


class TicketStateMachine:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def get_ticket_with_transitions(self, ticket_id: str) -> Optional[Ticket]:
        result = await self.session.execute(
            select(Ticket)
            .options(selectinload(Ticket.transitions))
            .where(Ticket.id == ticket_id)
        )
        return result.scalar_one_or_none()

    async def _create_transition_record(
        self,
        ticket: Ticket,
        from_status: TicketStatus,
        to_status: TicketStatus,
        actor_id: str,
        actor_role: str,
        reason: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> TicketTransition:
        transition = TicketTransition(
            ticket_id=ticket.id,
            from_status=from_status,
            to_status=to_status,
            actor_id=actor_id,
            actor_role=actor_role,
            reason=reason,
            metadata_=metadata
        )
        self.session.add(transition)
        return transition

    async def _update_ticket_timestamps(
        self,
        ticket: Ticket,
        new_status: TicketStatus
    ):
        now = datetime.now(timezone.utc)
        ticket.updated_at = now
        
        if new_status == TicketStatus.RESOLVED:
            ticket.resolved_at = now
        elif new_status == TicketStatus.CLOSED:
            ticket.closed_at = now

    async def transition(
        self,
        ticket_id: str,
        new_status: TicketStatus,
        actor_id: str,
        actor_role: UserRole,
        reason: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> TransitionResult:
        ticket = await self.get_ticket_with_transitions(ticket_id)
        
        if not ticket:
            return TransitionResult(
                success=False,
                error=f"Ticket {ticket_id} not found"
            )

        old_status = ticket.status

        if old_status == new_status:
            return TransitionResult(
                success=True,
                ticket=ticket
            )

        if not can_transition(old_status, new_status):
            return TransitionResult(
                success=False,
                error=f"Invalid state transition: {old_status.value} -> {new_status.value}. "
                      f"Allowed from {old_status.value}: {[s.value for s in STATE_TRANSITIONS.get(old_status, [])]}"
            )

        if not can_role_transition(actor_role, old_status, new_status):
            return TransitionResult(
                success=False,
                error=f"Role {actor_role.value} is not allowed to transition "
                      f"from {old_status.value} to {new_status.value}"
            )

        ticket.status = new_status
        await self._update_ticket_timestamps(ticket, new_status)

        transition = await self._create_transition_record(
            ticket=ticket,
            from_status=old_status,
            to_status=new_status,
            actor_id=actor_id,
            actor_role=actor_role.value,
            reason=reason,
            metadata=metadata
        )

        await self.session.flush()

        return TransitionResult(
            success=True,
            ticket=ticket,
            transition=transition
        )

    async def assign_agent(
        self,
        ticket_id: str,
        agent_id: str,
        actor_id: str,
        actor_role: UserRole,
        reason: Optional[str] = None
    ) -> TransitionResult:
        if actor_role != UserRole.AGENT:
            return TransitionResult(
                success=False,
                error="Only agents can assign tickets"
            )

        ticket = await self.get_ticket_with_transitions(ticket_id)
        
        if not ticket:
            return TransitionResult(
                success=False,
                error=f"Ticket {ticket_id} not found"
            )

        old_status = ticket.status
        
        if old_status not in [TicketStatus.OPEN, TicketStatus.IN_PROGRESS]:
            return TransitionResult(
                success=False,
                error=f"Cannot assign ticket in {old_status.value} status"
            )

        ticket.assigned_agent_id = agent_id
        
        if old_status == TicketStatus.OPEN:
            return await self.transition(
                ticket_id=ticket_id,
                new_status=TicketStatus.IN_PROGRESS,
                actor_id=actor_id,
                actor_role=actor_role,
                reason=reason or f"Assigned to agent {agent_id}",
                metadata={"assigned_agent_id": agent_id}
            )
        
        await self.session.flush()
        return TransitionResult(success=True, ticket=ticket)

    async def resolve(
        self,
        ticket_id: str,
        actor_id: str,
        actor_role: UserRole,
        reason: Optional[str] = None
    ) -> TransitionResult:
        return await self.transition(
            ticket_id=ticket_id,
            new_status=TicketStatus.RESOLVED,
            actor_id=actor_id,
            actor_role=actor_role,
            reason=reason or "Ticket resolved"
        )

    async def close(
        self,
        ticket_id: str,
        actor_id: str,
        actor_role: UserRole,
        reason: Optional[str] = None
    ) -> TransitionResult:
        return await self.transition(
            ticket_id=ticket_id,
            new_status=TicketStatus.CLOSED,
            actor_id=actor_id,
            actor_role=actor_role,
            reason=reason or "Ticket closed"
        )

    async def reopen(
        self,
        ticket_id: str,
        actor_id: str,
        actor_role: UserRole,
        reason: Optional[str] = None
    ) -> TransitionResult:
        return await self.transition(
            ticket_id=ticket_id,
            new_status=TicketStatus.IN_PROGRESS,
            actor_id=actor_id,
            actor_role=actor_role,
            reason=reason or "Ticket reopened"
        )

    async def get_transition_history(self, ticket_id: str) -> List[TicketTransition]:
        ticket = await self.get_ticket_with_transitions(ticket_id)
        if not ticket:
            return []
        return ticket.transitions
