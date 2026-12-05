# the openai shape at /v1, so benchmark runners and openai apps can ask forge models

import asyncio
import threading
import time
import uuid
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import Any, TypeVar

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session
from starlette.background import BackgroundTask

from forge import chat_api, measuring
from forge.chatformat import ROLES
from forge.db import get_engine, get_session
from forge.jobs import JobFailed
from forge.models import Checkpoint, Model, Run
from forge.schemas import ChatRequest
from forge.train.presets import tuned_with

router = APIRouter(prefix="/v1", include_in_schema=False)

# answer length when the client does not say, same as /api/chat
TOKENS = 256


class Message(BaseModel):
    role: str
    content: str | list[dict[str, Any]] | None = None


# tools send many more fields and nulls for unset ones; anything not named here is ignored
class Settings(BaseModel):
    model: str
    max_tokens: int | None = Field(default=None, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    seed: int | None = Field(default=None, ge=0, le=2**31 - 1)
    stream: bool | None = None
    stream_options: dict[str, Any] | None = None
    stop: str | list[str] | None = None


class ChatBody(Settings):
    messages: list[Message] = Field(min_length=1)


class TextBody(Settings):
    prompt: str | list[str]


class Refused(Exception):
    def __init__(self, status: int, message: str, code: str, kind: str = "invalid_request_error"):
        super().__init__(message)
        self.status, self.message, self.code, self.kind = status, message, code, kind

    def answer(self) -> JSONResponse:
        return JSONResponse(
            status_code=self.status, content=_error(self.message, self.kind, self.code)
        )


def _error(message: str, kind: str, code: str) -> dict:
    return {"error": {"message": message, "type": kind, "code": code}}


@dataclass
class Ask:
    name: str
    slot: chat_api.Slot
    ids: list[int]
    room: int
    settings: ChatRequest
    stops: list[str]
    stop: threading.Event = field(default_factory=threading.Event)
    made: dict = field(default_factory=dict)


Body = TypeVar("Body", bound=Settings)


async def _read(request: Request, shape: type[Body]) -> Body:
    try:
        return shape.model_validate(await request.json())
    except ValidationError as problem:
        first = problem.errors()[0]
        where = ".".join(str(part) for part in first["loc"])
        message = f"{where}: {first['msg']}" if where else first["msg"]
        raise Refused(400, message, "invalid_request") from problem
    except ValueError as problem:
        raise Refused(400, "The body is not valid JSON.", "invalid_json") from problem


def _not_ready(row: Model, trained: bool) -> str | None:
    if row.source == "hub" and not tuned_with(row.config):
        return None if row.artifact_uri else f"{row.name} has no files here. Import it again."
    return None if trained else f"{row.name} has not been trained yet, so it cannot answer."


def _find(asked: str) -> tuple[uuid.UUID, str]:
    with Session(get_engine()) as session:
        row = session.scalar(select(Model).where(Model.name == asked))
        if row is None:
            try:
                row = session.get(Model, uuid.UUID(asked))
            except ValueError:
                row = None
        if row is None:
            message = f"The model {asked!r} does not exist. GET /v1/models lists the ones here."
            raise Refused(404, message, "model_not_found")
        reason = _not_ready(row, measuring.pick_checkpoint(session, row.id) is not None)
        if reason:
            raise Refused(409, reason, "model_not_ready")
        return row.id, row.name


def _turns(messages: list[Message]) -> list[dict]:
    turns = []
    for message in messages:
        role = "system" if message.role == "developer" else message.role
        if role not in ROLES:
            text = f"The role {message.role!r} is not supported. Use system, user or assistant."
            raise Refused(400, text, "invalid_role")
        content = message.content or ""
        if isinstance(content, list):
            if any(part.get("type") != "text" for part in content):
                raise Refused(400, "Only text content is supported.", "invalid_content")
            content = "".join(str(part.get("text", "")) for part in content)
        turns.append({"role": role, "content": content})
    return turns


def _prepare(model_id: uuid.UUID, turns: list[dict] | None, prompt: str, most: int):
    slot = chat_api._slot(model_id)
    loaded = slot.loaded
    if turns is not None:
        return slot, *measuring.fit(loaded, turns, most)
    # a plain prompt is read as it is, no chat layout
    ids = loaded.tokenizer(prompt, add_special_tokens=False)["input_ids"]
    if not ids:
        raise Refused(400, "The prompt is empty.", "empty_prompt")
    room = min(most, loaded.window - len(ids))
    if room < 1:
        raise measuring.TooLong(
            f"The prompt is longer than {loaded.name} can read at once "
            f"({loaded.window:,} word pieces). Shorten it."
        )
    return slot, ids, room


async def _ask(body: Settings, turns: list[dict] | None, prompt: str = "") -> Ask:
    model_id, name = await asyncio.to_thread(_find, body.model)
    most = body.max_completion_tokens or body.max_tokens or TOKENS
    try:
        slot, ids, room = await asyncio.to_thread(_prepare, model_id, turns, prompt, most)
    except Refused:
        raise
    except measuring.TooLong as problem:
        raise Refused(400, str(problem), "context_length_exceeded") from problem
    except JobFailed as problem:
        raise Refused(409, str(problem), "model_not_ready") from problem
    except Exception as problem:
        message = chat_api._problem(problem)
        raise Refused(500, message, "server_error", "server_error") from problem
    # only its settings are read, the rest is already laid out in ids
    settings = ChatRequest.model_construct(
        temperature=1.0 if body.temperature is None else body.temperature,
        top_p=body.top_p or 1.0,
        seed=body.seed,
    )
    stops = [body.stop] if isinstance(body.stop, str) else body.stop or []
    return Ask(name, slot, ids, room, settings, [one for one in stops if one])


async def _words(ask: Ask) -> AsyncGenerator[str, None]:
    from transformers import TextIteratorStreamer

    streamer = TextIteratorStreamer(
        ask.slot.loaded.tokenizer, skip_prompt=True, skip_special_tokens=True
    )
    # a stop string can come split over two pieces, so its first letters wait a piece
    held = max((len(one) - 1 for one in ask.stops), default=0)
    said, sent = "", 0
    texts = chat_api.pieces(ask.slot, ask.settings, ask.ids, ask.room, streamer, ask.stop, ask.made)
    async with aclosing(texts):
        async for text in texts:
            if ask.made.get("cut"):
                continue
            said += text
            found = [at for at in (said.find(one) for one in ask.stops) if at >= 0]
            if found:
                said = said[: min(found)]
                ask.made["cut"] = True
                # the model stops after the word piece it is on
                ask.stop.set()
            end = len(said) if ask.made.get("cut") else len(said) - held
            if end > sent:
                yield said[sent:end]
                sent = end
    if len(said) > sent:
        yield said[sent:]


def _finish(ask: Ask) -> tuple[str, int]:
    new = ask.made.get("ids", [])
    ended = bool(new) and new[-1] in ask.slot.loaded.ends
    return ("stop" if ended or ask.made.get("cut") else "length"), len(new) - ended


def _usage(ask: Ask, count: int) -> dict:
    return {
        "prompt_tokens": len(ask.ids),
        "completion_tokens": count,
        "total_tokens": len(ask.ids) + count,
    }


def _choice(chat: bool, text: str, finish: str | None, stream: bool = False) -> dict:
    choice: dict[str, Any] = {"index": 0}
    if not chat:
        choice["text"] = text
    elif stream:
        choice["delta"] = {"content": text} if text else {}
    else:
        choice["message"] = {"role": "assistant", "content": text}
    return choice | {"logprobs": None, "finish_reason": finish}


async def _chunks(ask: Ask, chat: bool, head: dict, usage: bool) -> AsyncIterator[str]:
    def event(*choices: dict, **more: Any) -> str:
        return chat_api._event(head | {"choices": list(choices)} | more)

    if chat:
        yield event(_choice(chat, "", None, True) | {"delta": {"role": "assistant", "content": ""}})
    async with aclosing(_words(ask)) as words:
        async for text in words:
            yield event(_choice(chat, text, None, True))
    if "error" in ask.made:
        message = chat_api._problem(ask.made["error"])
        yield chat_api._event(_error(message, "server_error", "server_error"))
    else:
        finish, count = _finish(ask)
        yield event(_choice(chat, "", finish, True))
        if usage:
            yield event(usage=_usage(ask, count))
    yield "data: [DONE]\n\n"


async def _reply(ask: Ask, body: Settings, chat: bool) -> Response:
    kind = "chat.completion" if chat else "text_completion"
    head = {
        "id": f"{'chatcmpl' if chat else 'cmpl'}-{uuid.uuid4().hex}",
        "object": kind,
        "created": int(time.time()),
        "model": ask.name,
    }
    if body.stream:
        usage = bool((body.stream_options or {}).get("include_usage"))
        return StreamingResponse(
            _chunks(ask, chat, head | {"object": f"{kind}.chunk" if chat else kind}, usage),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache"},
            background=BackgroundTask(ask.stop.set),
        )
    text = "".join([piece async for piece in _words(ask)])
    if "error" in ask.made:
        message = chat_api._problem(ask.made["error"])
        return Refused(500, message, "server_error", "server_error").answer()
    finish, count = _finish(ask)
    return JSONResponse(
        head | {"choices": [_choice(chat, text, finish)], "usage": _usage(ask, count)}
    )


@router.get("/models")
def list_models(session: Session = Depends(get_session)) -> dict:
    trained = set(
        session.scalars(select(Run.model_id).join(Checkpoint, Checkpoint.run_id == Run.id))
    )
    rows = session.scalars(select(Model).order_by(Model.created_at))
    cards = [
        {
            "id": row.name,
            "object": "model",
            "created": int(row.created_at.timestamp()),
            "owned_by": "forge",
        }
        for row in rows
        if _not_ready(row, row.id in trained) is None
    ]
    return {"object": "list", "data": cards}


@router.post("/chat/completions")
async def chat_completions(request: Request) -> Response:
    try:
        body = await _read(request, ChatBody)
        ask = await _ask(body, _turns(body.messages))
    except Refused as problem:
        return problem.answer()
    return await _reply(ask, body, chat=True)


@router.post("/completions")
async def completions(request: Request) -> Response:
    try:
        body = await _read(request, TextBody)
        prompt = body.prompt
        if isinstance(prompt, list):
            if len(prompt) != 1:
                raise Refused(400, "Send one prompt at a time.", "too_many_prompts")
            prompt = prompt[0]
        ask = await _ask(body, None, prompt)
    except Refused as problem:
        return problem.answer()
    return await _reply(ask, body, chat=False)
