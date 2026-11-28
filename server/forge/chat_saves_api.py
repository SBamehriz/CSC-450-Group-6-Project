import json
from datetime import datetime
from pathlib import Path
from uuid import UUID

from fastapi import APIRouter
from pydantic import BaseModel, Field

from forge.config import ensure_data_dir

router = APIRouter(prefix="/chat/saves", tags=["chat"])


class SavedConversation(BaseModel):
    id: UUID
    title: str = Field(min_length=1, max_length=200)
    createdAt: datetime
    updatedAt: datetime
    chat: dict


def save_directory() -> Path:
    directory = ensure_data_dir() / "saved-chats"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


@router.post("")
def save_conversation(conversation: SavedConversation):
    destination = save_directory() / f"{conversation.id}.json"
    temporary = destination.with_suffix(".tmp")

    try:
        temporary.write_text(
            json.dumps(
                conversation.model_dump(mode="json"),
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)

    return {
        "saved": True,
        "id": str(conversation.id),
        "filename": destination.name,
    }
