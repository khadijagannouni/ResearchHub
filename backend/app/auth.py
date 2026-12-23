"""ResearchHub authentication API."""

from datetime import datetime, timedelta, timezone
from uuid import UUID
import re

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Response,
    status
)

from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute

from fastapi.security import (
    HTTPBearer,
    HTTPAuthorizationCredentials
)

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr
)

from sqlalchemy import select, func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.app.db_session import get_db

from backend.app.models import (
    User,
    AuthSession
)

from backend.app.security import (
    DUMMY_PASSWORD_HASH,
    SESSION_DURATION_HOURS,
    generate_session_token,
    hash_password,
    hash_session_token,
    valid_password,
    verify_password
)


class AuthRoute(APIRoute):
    """Prevent validation responses from echoing credentials."""

    def get_route_handler(self):

        original_handler = super().get_route_handler()

        async def handler(request):

            try:
                return await original_handler(request)

            except RequestValidationError:

                return JSONResponse(
                    status_code=422,
                    content={
                        "detail": "Invalid authentication request"
                    },
                    headers={
                        "Cache-Control": "no-store"
                    }
                )

        return handler


router = APIRouter(
    prefix="/api/auth",
    tags=["Authentication"],
    route_class=AuthRoute
)

bearer_scheme = HTTPBearer(
    auto_error=False
)


class RegisterRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    email: str = Field(
        min_length=3,
        max_length=320
    )

    full_name: str = Field(
        min_length=1,
        max_length=200
    )

    password: SecretStr


class LoginRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    email: str = Field(
        min_length=3,
        max_length=320
    )

    password: SecretStr


class UserResponse(BaseModel):

    id: UUID
    email: str
    full_name: str
    created_at: datetime
    onboarding_completed: bool


class SessionResponse(BaseModel):

    access_token: str
    token_type: str = "bearer"
    expires_at: datetime
    user: UserResponse


def utc_now():

    return datetime.now(timezone.utc)


def normalize_email(email):

    email = email.strip().casefold()

    if (
        not email.isascii()
        or len(email) > 320
        or any(ord(c) < 32 or ord(c) == 127 for c in email)
        or not re.fullmatch(
            r"[^@\s]+@[^@\s]+\.[^@\s]+",
            email
        )
    ):

        raise HTTPException(
            status_code=422,
            detail="Invalid email address"
        )

    local, domain = email.split("@")

    if (
        len(local) > 64
        or local.startswith(".")
        or local.endswith(".")
        or ".." in local
        or ".." in domain
    ):

        raise HTTPException(
            status_code=422,
            detail="Invalid email address"
        )

    return email


def normalize_name(name):

    name = " ".join(name.split())

    if (
        not name
        or len(name) > 200
        or any(ord(c) < 32 or ord(c) == 127 for c in name)
    ):

        raise HTTPException(
            status_code=422,
            detail="Invalid full name"
        )

    return name


def serialize_user(user: User):

    return UserResponse(
        id=user.id,
        email=user.email,
        full_name=user.full_name,
        created_at=user.created_at,
        onboarding_completed=(
            user.onboarding_completed_at is not None
        )
    )


def create_session(db: Session, user: User):

    token = generate_session_token()

    expires_at = (
        utc_now()
        + timedelta(hours=SESSION_DURATION_HOURS)
    )

    session = AuthSession(
        token_hash=hash_session_token(token),
        user_id=user.id,
        expires_at=expires_at
    )

    db.add(session)

    return SessionResponse(
        access_token=token,
        expires_at=expires_at,
        user=serialize_user(user)
    )


def unauthorized():

    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired authentication credentials",
        headers={
            "WWW-Authenticate": "Bearer",
            "Cache-Control": "no-store"
        }
    )


def get_active_session(
    credentials: HTTPAuthorizationCredentials | None = Depends(
        bearer_scheme
    ),
    db: Session = Depends(get_db)
):

    if credentials is None:
        raise unauthorized()

    token = credentials.credentials

    if not re.fullmatch(
        r"[A-Za-z0-9_-]{43}",
        token
    ):

        raise unauthorized()

    session = db.scalar(
        select(AuthSession).where(
            AuthSession.token_hash == hash_session_token(token),
            AuthSession.revoked_at.is_(None),
            AuthSession.expires_at > func.now()
        )
    )

    if session is None:
        raise unauthorized()

    return session


def get_current_user(
    session: AuthSession = Depends(get_active_session),
    db: Session = Depends(get_db)
):

    user = db.get(
        User,
        session.user_id
    )

    if user is None:
        raise unauthorized()

    return user


@router.post(
    "/register",
    response_model=SessionResponse,
    status_code=status.HTTP_201_CREATED
)
def register(
    payload: RegisterRequest,
    response: Response,
    db: Session = Depends(get_db)
):

    email = normalize_email(payload.email)
    name = normalize_name(payload.full_name)

    password = payload.password.get_secret_value()

    if not valid_password(password):

        raise HTTPException(
            status_code=422,
            detail="Password must contain between 12 and 128 characters"
        )

    existing_user = db.scalar(
        select(User).where(
            User.email == email
        )
    )

    if existing_user is not None:

        raise HTTPException(
            status_code=409,
            detail="An account with this email already exists"
        )

    user = User(
        email=email,
        full_name=name,
        password_hash=hash_password(password)
    )

    try:

        db.add(user)
        db.flush()

        result = create_session(
            db,
            user
        )

        db.commit()

    except IntegrityError:

        db.rollback()

        raise HTTPException(
            status_code=409,
            detail="An account with this email already exists"
        ) from None

    response.headers["Cache-Control"] = "no-store"

    return result


@router.post(
    "/login",
    response_model=SessionResponse
)
def login(
    payload: LoginRequest,
    response: Response,
    db: Session = Depends(get_db)
):

    email = normalize_email(payload.email)

    user = db.scalar(
        select(User).where(
            User.email == email
        )
    )

    stored_hash = (
        user.password_hash
        if user is not None
        else DUMMY_PASSWORD_HASH
    )

    password_valid = verify_password(
        payload.password.get_secret_value(),
        stored_hash
    )

    if user is None or not password_valid:

        raise HTTPException(
            status_code=401,
            detail="Invalid email or password",
            headers={
                "WWW-Authenticate": "Bearer",
                "Cache-Control": "no-store"
            }
        )

    result = create_session(
        db,
        user
    )

    db.commit()

    response.headers["Cache-Control"] = "no-store"

    return result


@router.get(
    "/me",
    response_model=UserResponse
)
def get_me(
    response: Response,
    user: User = Depends(get_current_user)
):

    response.headers["Cache-Control"] = "no-store"

    return serialize_user(user)


@router.post(
    "/logout",
    status_code=status.HTTP_204_NO_CONTENT
)
def logout(
    session: AuthSession = Depends(get_active_session),
    db: Session = Depends(get_db)
):

    session.revoked_at = utc_now()

    db.commit()

    return Response(
        status_code=204,
        headers={
            "Cache-Control": "no-store"
        }
    )
