from fastapi import Request, HTTPException, status
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request as StarletteRequest
from jose import JWTError, jwt
from typing import Optional, Callable, Awaitable
from ..config import settings
from ..models.schemas import UserInfo
from ..models.enums import UserRole


class RoleBasedAccessMiddleware(BaseHTTPMiddleware):
    def __init__(self, app):
        super().__init__(app)
        self.c_end_prefix = settings.C_END_PREFIX
        self.b_end_prefix = settings.B_END_PREFIX
        self.ai_end_prefix = settings.AI_END_PREFIX

    async def dispatch(self, request: StarletteRequest, call_next: Callable[[StarletteRequest], Awaitable]):
        path = request.url.path
        
        if self._is_public_route(path):
            response = await call_next(request)
            return response
        
        if not self._is_api_route(path):
            response = await call_next(request)
            return response
        
        user_info = await self._get_current_user(request)
        
        if self._is_c_end_route(path):
            if user_info is None:
                return self._forbidden_response("Authentication required")
            if user_info.role not in [UserRole.CUSTOMER, UserRole.AGENT]:
                return self._forbidden_response("Insufficient permissions")
            
            request.state.current_user = user_info
            response = await call_next(request)
            return response
        
        if self._is_b_end_route(path):
            if user_info is None:
                return self._forbidden_response("Authentication required")
            if user_info.role != UserRole.AGENT:
                return self._forbidden_response("Agent access only")
            
            request.state.current_user = user_info
            response = await call_next(request)
            return response
        
        if self._is_ai_end_route(path):
            if user_info is None:
                return self._forbidden_response("Authentication required")
            if user_info.role != UserRole.AGENT:
                return self._forbidden_response("Agent access only for AI analysis")
            
            request.state.current_user = user_info
            response = await call_next(request)
            return response
        
        response = await call_next(request)
        return response

    def _is_public_route(self, path: str) -> bool:
        return path.endswith("/health") or path == "/" or path == "/docs" or path == "/health"

    def _is_api_route(self, path: str) -> bool:
        return path.startswith(self.c_end_prefix) or path.startswith(self.b_end_prefix) or path.startswith(self.ai_end_prefix)

    def _is_c_end_route(self, path: str) -> bool:
        return path.startswith(self.c_end_prefix)

    def _is_b_end_route(self, path: str) -> bool:
        return path.startswith(self.b_end_prefix)

    def _is_ai_end_route(self, path: str) -> bool:
        return path.startswith(self.ai_end_prefix)

    def _forbidden_response(self, detail: str) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_403_FORBIDDEN,
            content={"detail": detail, "error": "Forbidden"}
        )

    async def _get_current_user(self, request: StarletteRequest) -> Optional[UserInfo]:
        authorization: str = request.headers.get("Authorization")
        if not authorization:
            return None
        
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() != "bearer":
            return None
        
        try:
            payload = jwt.decode(token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM])
            user_id: str = payload.get("sub")
            role: str = payload.get("role")
            
            if user_id is None or role is None:
                return None
            
            try:
                user_role = UserRole(role)
            except ValueError:
                return None
            
            return UserInfo(
                user_id=user_id,
                role=user_role,
                email=payload.get("email"),
                name=payload.get("name")
            )
        except JWTError:
            return None


def create_test_token(user_id: str, role: UserRole, email: str = None, name: str = None) -> str:
    from datetime import datetime, timedelta
    from jose import jwt
    
    expire = datetime.utcnow() + timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)
    to_encode = {
        "sub": user_id,
        "role": role.value,
        "exp": expire,
        "email": email,
        "name": name
    }
    encoded_jwt = jwt.encode(to_encode, settings.SECRET_KEY, algorithm=settings.ALGORITHM)
    return encoded_jwt
