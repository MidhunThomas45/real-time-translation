from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, Depends, HTTPException, status
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.core.database import get_db
from app.core.security import create_access_token, get_current_user
from app.models.schemas import (
    AuthTokenResponse,
    UserLoginRequest,
    UserPublic,
    UserSignupRequest,
)
from app.repositories.user_repo import EmailAlreadyExistsError, UserRepository

router = APIRouter(prefix="/auth", tags=["Authentication & Users"])


@router.post("/signup", response_model=AuthTokenResponse, status_code=status.HTTP_201_CREATED)
async def signup(
    req: UserSignupRequest,
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> AuthTokenResponse:
    repo = UserRepository(db)
    try:
        user = await repo.create_user(
            username=req.username,
            email=req.email,
            password=req.password,
        )
    except EmailAlreadyExistsError:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )

    token, expires_in = create_access_token(user.id, user.email, user.username)
    return AuthTokenResponse(
        accessToken=token,
        tokenType="bearer",
        expiresIn=expires_in,
        user=user,
    )


@router.post("/login", response_model=AuthTokenResponse)
async def login(
    req: UserLoginRequest,
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> AuthTokenResponse:
    repo = UserRepository(db)
    user = await repo.authenticate(email=req.email, password=req.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )

    token, expires_in = create_access_token(user.id, user.email, user.username)
    return AuthTokenResponse(
        accessToken=token,
        tokenType="bearer",
        expiresIn=expires_in,
        user=user,
    )


@router.get("/me", response_model=UserPublic)
async def read_current_user(
    current_user: Dict[str, Any] = Depends(get_current_user),
) -> UserPublic:
    return UserPublic.model_validate(current_user)
