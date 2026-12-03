"""Pydantic request schemas shared by the API routes and background jobs."""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


class StreamerCreate(BaseModel):
    display_name: str = Field(min_length=1, max_length=200)
    aliases: list[str] = Field(default_factory=list)
    channels: list[str] = Field(default_factory=list)
    description: str = ""


class StreamerUpdate(BaseModel):
    expected_revision: Optional[int] = Field(default=None, ge=1)
    display_name: Optional[str] = None
    aliases: Optional[list[str]] = None
    channels: Optional[list[str]] = None
    description: Optional[str] = None


class ProfileCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    streamer_id: Optional[str] = None
    instructions: str = ""
    categories: list[str] = Field(default_factory=list)
    language: str = "ru"


class ProfileUpdate(BaseModel):
    expected_revision: Optional[int] = Field(default=None, ge=1)
    name: Optional[str] = None
    instructions: Optional[str] = None
    categories: Optional[list[str]] = None
    language: Optional[str] = None


class AnalysisCreate(BaseModel):
    asset_id: str
    profile_id: Optional[str] = None


class FeedbackCreate(BaseModel):
    target_type: str = Field(pattern="^(analysis|segment|event|answer)$")
    target_id: str
    action: str = Field(pattern="^(confirm|reject|correct)$")
    expected_revision: Optional[int] = Field(default=None, ge=1)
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


class KnowledgeCreate(BaseModel):
    text: str = Field(min_length=1, max_length=10000)
    kind: str = Field(default="user_note", pattern="^(user_fact|user_note)$")
    streamer_id: Optional[str] = None
    source: str = ""
    author_id: Optional[str] = None
    valid_from: Optional[str] = None
    valid_to: Optional[str] = None


class KnowledgeUpdate(BaseModel):
    expected_revision: Optional[int] = Field(default=None, ge=1)
    text: Optional[str] = Field(default=None, min_length=1, max_length=10000)
    source: Optional[str] = None
    active: Optional[bool] = None
    author_id: Optional[str] = None
    valid_from: Optional[str] = None
    valid_to: Optional[str] = None


class QuestionScope(BaseModel):
    streamer_ids: list[str] = Field(default_factory=list, max_length=100)
    asset_ids: list[str] = Field(default_factory=list, max_length=100)
    recorded_from: Optional[str] = None
    recorded_to: Optional[str] = None


class QuestionCreate(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    mode: str = Field(default="knowledge", pattern="^(knowledge|general)$")
    conversation_id: Optional[str] = None
    streamer_ids: list[str] = Field(default_factory=list, max_length=100)
    asset_ids: list[str] = Field(default_factory=list, max_length=100)
    scope: Optional[QuestionScope] = None
    profile_id: Optional[str] = None
    image_asset_ids: list[str] = Field(default_factory=list, max_length=20)


__all__ = [
    "AccessUpdate",
    "AnalysisCreate",
    "FeedbackCreate",
    "KnowledgeCreate",
    "KnowledgeUpdate",
    "LoginCreate",
    "ProfileCreate",
    "ProfileUpdate",
    "QuestionCreate",
    "QuestionScope",
    "StreamerCreate",
    "StreamerUpdate",
    "UserCreate",
]
