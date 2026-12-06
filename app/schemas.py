"""Pydantic request schemas shared by the API routes and background jobs."""

from __future__ import annotations

from typing import Annotated, Any, Optional, Union
from uuid import UUID

from pydantic import AfterValidator, BaseModel, ConfigDict, Field


def _validate_uuid_string(value: str) -> str:
    """Keep the JSON contract string-based while enforcing UUID identifiers."""
    try:
        return str(UUID(str(value)))
    except (TypeError, ValueError) as exc:
        raise ValueError("Идентификатор должен быть UUID.") from exc


UUIDString = Annotated[str, AfterValidator(_validate_uuid_string)]


class StreamerChannel(BaseModel):
    """External channel identity retained with the streamer card."""
    platform: str = Field(min_length=1, max_length=80)
    url: Optional[str] = Field(default=None, max_length=2000)
    external_id: Optional[str] = Field(default=None, max_length=200)


class StreamerCreate(BaseModel):
    display_name: str = Field(min_length=1, max_length=200)
    aliases: list[str] = Field(default_factory=list)
    channels: list[Union[StreamerChannel, str]] = Field(default_factory=list, max_length=50)
    description: str = ""


class StreamerUpdate(BaseModel):
    expected_revision: int = Field(..., ge=1, description="Ревизия карточки, которую клиент видел перед изменением.")
    display_name: Optional[str] = None
    aliases: Optional[list[str]] = None
    channels: Optional[list[Union[StreamerChannel, str]]] = Field(default=None, max_length=50)
    description: Optional[str] = None


class ProfileCategory(BaseModel):
    id: str = Field(min_length=1, max_length=100)
    description: str = ""
    examples: list[str] = Field(default_factory=list, max_length=50)


class ProfileCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    streamer_id: Optional[UUIDString] = None
    instructions: str = ""
    # Strings remain accepted for compatibility with the first UI version;
    # new clients can send objects with id/description/examples.
    categories: list[Union[ProfileCategory, str]] = Field(default_factory=list, max_length=100)
    language: str = "ru"
    topics: list[str] = Field(default_factory=list, max_length=100)
    entities: list[str] = Field(default_factory=list, max_length=100)
    term_dictionary: dict[str, list[str]] = Field(default_factory=dict)
    response_format: str = Field(default="summary", max_length=100)


class ProfileUpdate(BaseModel):
    expected_revision: int = Field(..., ge=1, description="Ревизия профиля, которую клиент видел перед изменением.")
    name: Optional[str] = None
    instructions: Optional[str] = None
    categories: Optional[list[Union[ProfileCategory, str]]] = Field(default=None, max_length=100)
    language: Optional[str] = None
    topics: Optional[list[str]] = Field(default=None, max_length=100)
    entities: Optional[list[str]] = Field(default=None, max_length=100)
    term_dictionary: Optional[dict[str, list[str]]] = None
    response_format: Optional[str] = Field(default=None, max_length=100)


class AnalysisCreate(BaseModel):
    asset_id: UUIDString
    profile_id: Optional[UUIDString] = None


class FeedbackCreate(BaseModel):
    target_type: str = Field(pattern="^(analysis|segment|event|answer)$")
    target_id: UUIDString
    action: str = Field(pattern="^(confirm|reject|correct)$")
    expected_revision: int = Field(..., ge=1, description="Ревизия результата, которую клиент видел перед изменением.")
    corrected_value: Optional[Any] = None
    comment: str = ""


class UserCreate(BaseModel):
    username: str = Field(min_length=3, max_length=100, pattern=r"^[A-Za-z0-9_.-]+$")
    password: str = Field(min_length=8, max_length=200)
    role: str = Field(default="member", pattern="^(admin|member)$")


class AccessUpdate(BaseModel):
    enabled: bool


class LoginCreate(BaseModel):
    username: str
    password: str


class PasswordChange(BaseModel):
    """Credentials used to rotate the current user's password."""

    current_password: str = Field(min_length=1, max_length=200)
    new_password: str = Field(min_length=12, max_length=200)


class PasswordChangeResponse(BaseModel):
    status: str


class OperationalLogEntry(BaseModel):
    """One safe structured event from the rotating operational journal."""

    model_config = ConfigDict(extra="allow")
    timestamp: str
    level: str
    logger: str
    event: str
    message: str


class AdminLogsResponse(BaseModel):
    items: list[OperationalLogEntry]
    log_file: str


class MediaTicketCreate(BaseModel):
    """Request a short-lived URL that can be used by a native media player.

    Browsers cannot attach a Bearer header to the follow-up Range requests
    made by ``<video>`` or ``<img>``.  The ticket is scoped to exactly one
    stored asset/frame and expires quickly; it is not a replacement for the
    user's API token.
    """

    asset_id: Optional[UUIDString] = None
    frame_id: Optional[UUIDString] = None
    ttl_seconds: int = Field(default=300, ge=30, le=900)


class KnowledgeCreate(BaseModel):
    text: str = Field(min_length=1, max_length=10000)
    kind: str = Field(default="user_note", pattern="^(user_fact|user_note)$")
    streamer_id: Optional[UUIDString] = None
    source: str = ""
    author_id: Optional[UUIDString] = None
    valid_from: Optional[str] = None
    valid_to: Optional[str] = None


class KnowledgeUpdate(BaseModel):
    expected_revision: int = Field(..., ge=1, description="Ревизия знания, которую клиент видел перед изменением.")
    text: Optional[str] = Field(default=None, min_length=1, max_length=10000)
    source: Optional[str] = None
    active: Optional[bool] = None
    author_id: Optional[UUIDString] = None
    valid_from: Optional[str] = None
    valid_to: Optional[str] = None


class QuestionScope(BaseModel):
    streamer_ids: list[UUIDString] = Field(default_factory=list, max_length=100)
    asset_ids: list[UUIDString] = Field(default_factory=list, max_length=100)
    recorded_from: Optional[str] = None
    recorded_to: Optional[str] = None


class QuestionCreate(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    mode: str = Field(default="knowledge", pattern="^(knowledge|general)$")
    conversation_id: Optional[UUIDString] = None
    streamer_ids: list[UUIDString] = Field(default_factory=list, max_length=100)
    asset_ids: list[UUIDString] = Field(
        default_factory=list,
        max_length=100,
        description="UUID выбранных видео. Нельзя передавать одновременно с image_asset_ids.",
    )
    scope: Optional[QuestionScope] = None
    profile_id: Optional[UUIDString] = None
    image_asset_ids: list[UUIDString] = Field(
        default_factory=list,
        max_length=20,
        description="UUID выбранных изображений. Нельзя передавать одновременно с asset_ids.",
    )


__all__ = [
    "AccessUpdate",
    "AdminLogsResponse",
    "AnalysisCreate",
    "FeedbackCreate",
    "KnowledgeCreate",
    "KnowledgeUpdate",
    "LoginCreate",
    "PasswordChange",
    "PasswordChangeResponse",
    "OperationalLogEntry",
    "ProfileCreate",
    "ProfileCategory",
    "ProfileUpdate",
    "QuestionCreate",
    "QuestionScope",
    "StreamerCreate",
    "StreamerChannel",
    "StreamerUpdate",
    "MediaTicketCreate",
    "UserCreate",
    "UUIDString",
]
