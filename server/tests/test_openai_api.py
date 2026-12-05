import json

import pytest
from fastapi.testclient import TestClient

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from test_chat import ask, no_card, text_of  # noqa: E402, F401
from tiny import make_forge_model  # noqa: E402

from forge import chat_api, measuring  # noqa: E402
from forge.chatformat import END_ID  # noqa: E402

QUESTION = "tell me about the river"


@pytest.fixture(autouse=True)
def on_the_processor(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def chat(client, model, content=QUESTION, **settings):
    body = {"model": model.name, "messages": [{"role": "user", "content": content}]}
    return client.post("/v1/chat/completions", json=body | settings)


def events(response) -> list[dict]:
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    lines = [line for line in response.text.split("\n\n") if line]
    assert all(line.startswith("data: ") for line in lines)
    assert lines[-1] == "data: [DONE]"
    return [json.loads(line.removeprefix("data: ")) for line in lines[:-1]]


def joined(chunks: list[dict]) -> str:
    return "".join(
        chunk["choices"][0]["delta"].get("content", "") for chunk in chunks if chunk["choices"]
    )


def test_only_models_that_can_answer_are_listed(client, db, make_model):
    trained, untrained = make_forge_model(db), make_model()
    listed = client.get("/v1/models").json()
    assert listed["object"] == "list"
    cards = {card["id"]: card for card in listed["data"]}
    assert untrained.name not in cards
    assert cards[trained.name]["object"] == "model"
    assert cards[trained.name]["owned_by"] == "forge"
    assert cards[trained.name]["created"] > 0


def test_a_whole_answer_has_usage_and_a_finish_reason(client, db):
    model = make_forge_model(db, always=200)
    answer = chat(client, model, temperature=0, max_tokens=8).json()
    assert answer["object"] == "chat.completion" and answer["model"] == model.name
    choice = answer["choices"][0]
    assert choice["message"]["role"] == "assistant" and choice["message"]["content"]
    assert choice["finish_reason"] == "length"
    loaded = chat_api._slots[model.id].loaded
    prompt = len(measuring.fit(loaded, [{"role": "user", "content": QUESTION}], 8)[0])
    assert answer["usage"] == {
        "prompt_tokens": prompt,
        "completion_tokens": 8,
        "total_tokens": prompt + 8,
    }
    # the model can be named by its id too
    ended = make_forge_model(db, always=END_ID)
    body = {"model": str(ended.id), "messages": [{"role": "user", "content": "hi"}]}
    answer = client.post("/v1/chat/completions", json=body | {"temperature": 0}).json()
    assert answer["model"] == ended.name
    choice = answer["choices"][0]
    assert choice["message"]["content"] == "" and choice["finish_reason"] == "stop"
    assert answer["usage"]["completion_tokens"] == 0


def test_it_answers_like_forge_chat_for_the_same_seed(client, db):
    model = make_forge_model(db)
    theirs = chat(client, model, seed=7, temperature=1.0, top_p=0.9, max_tokens=16).json()
    ours = text_of(ask(client, model, seed=7, temperature=1.0, top_p=0.9, max_new_tokens=16))
    assert theirs["choices"][0]["message"]["content"] == ours


def test_a_model_not_trained_for_chat_still_answers(client, db):
    model = make_forge_model(db, always=200, marks=False)
    turns = [{"role": "system", "content": "be kind"}, {"role": "user", "content": "hi"}]
    body = {"model": model.name, "messages": turns, "temperature": 0, "max_tokens": 4}
    answer = client.post("/v1/chat/completions", json=body).json()
    assert answer["choices"][0]["message"]["content"]
    assert answer["usage"]["completion_tokens"] == 4


def test_a_streamed_answer_joins_to_the_whole_one(client, db):
    model = make_forge_model(db)
    settings = {"seed": 7, "temperature": 1.0, "top_p": 0.9, "max_tokens": 16}
    whole = chat(client, model, **settings).json()
    chunks = events(
        chat(client, model, stream=True, stream_options={"include_usage": True}, **settings)
    )
    assert all(chunk["object"] == "chat.completion.chunk" for chunk in chunks)
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    assert len(chunks) > 3
    assert joined(chunks) == whole["choices"][0]["message"]["content"]
    assert chunks[-2]["choices"][0]["finish_reason"] == whole["choices"][0]["finish_reason"]
    assert chunks[-1]["choices"] == [] and chunks[-1]["usage"] == whole["usage"]


def test_a_stop_string_cuts_the_answer(client, db):
    model = make_forge_model(db)
    settings = {"seed": 7, "temperature": 1.0, "max_tokens": 16}
    full = chat(client, model, **settings).json()["choices"][0]["message"]["content"]
    assert len(full) > 4
    stop = full[len(full) // 2 : len(full) // 2 + 2]
    expected = full[: full.find(stop)]
    cut = chat(client, model, stop=stop, **settings).json()["choices"][0]
    assert cut["message"]["content"] == expected and cut["finish_reason"] == "stop"
    chunks = events(chat(client, model, stop=[stop, "never said"], stream=True, **settings))
    assert joined(chunks) == expected
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"


def test_plain_completions_read_the_prompt_as_it_is(client, db):
    model = make_forge_model(db, always=200)
    body = {"model": model.name, "prompt": "the river", "max_tokens": 5, "temperature": 0}
    answer = client.post("/v1/completions", json=body).json()
    assert answer["object"] == "text_completion"
    choice = answer["choices"][0]
    assert choice["text"] and choice["finish_reason"] == "length"
    tokenizer = chat_api._slots[model.id].loaded.tokenizer
    prompt = len(tokenizer("the river", add_special_tokens=False)["input_ids"])
    assert answer["usage"] == {
        "prompt_tokens": prompt,
        "completion_tokens": 5,
        "total_tokens": prompt + 5,
    }
    chunks = events(client.post("/v1/completions", json=body | {"stream": True}))
    assert all(chunk["object"] == "text_completion" for chunk in chunks)
    assert "".join(chunk["choices"][0]["text"] for chunk in chunks) == choice["text"]
    listed = client.post("/v1/completions", json=body | {"prompt": ["the river"]}).json()
    assert listed["choices"][0]["text"] == choice["text"]


def test_problems_come_back_in_the_openai_shape(client, db, make_model):
    def problem(response, status: int, code: str) -> str:
        assert response.status_code == status
        error = response.json()["error"]
        assert set(error) == {"message", "type", "code"} and error["code"] == code
        return error["message"]

    gone = type("M", (), {"name": "no-such-model"})
    assert "no-such-model" in problem(chat(client, gone), 404, "model_not_found")
    assert "not been trained" in problem(chat(client, make_model()), 409, "model_not_ready")
    model = make_forge_model(db)
    problem(chat(client, model, temperature=5), 400, "invalid_request")
    no_turns = client.post("/v1/chat/completions", json={"model": model.name})
    problem(no_turns, 400, "invalid_request")
    not_json = client.post(
        "/v1/chat/completions", content=b"{", headers={"content-type": "application/json"}
    )
    problem(not_json, 400, "invalid_json")
    tool = {"model": model.name, "messages": [{"role": "tool", "content": "42"}]}
    problem(client.post("/v1/chat/completions", json=tool), 400, "invalid_role")
    problem(chat(client, model, content="river " * 300), 400, "context_length_exceeded")
    long = {"model": model.name, "prompt": "river " * 300}
    problem(client.post("/v1/completions", json=long), 400, "context_length_exceeded")


def test_fields_it_does_not_know_are_ignored(client, db):
    model = make_forge_model(db, always=200)
    turn = {"role": "user", "content": [{"type": "text", "text": "hi"}], "name": "sam"}
    body = {
        "model": model.name,
        "messages": [{"role": "developer", "content": "be kind"}, turn],
        "max_completion_tokens": 3,
        "temperature": None,
        "top_p": None,
        "n": 1,
        "frequency_penalty": 0,
        "presence_penalty": 0,
        "logit_bias": {},
        "user": "benchmark",
        "tools": [],
        "response_format": {"type": "text"},
    }
    answer = client.post("/v1/chat/completions", json=body)
    assert answer.status_code == 200
    assert answer.json()["usage"]["completion_tokens"] == 3


def test_the_token_is_needed_when_one_is_set(db, monkeypatch):
    from forge.main import create_app

    monkeypatch.setenv("FORGE_TOKEN", "open-sesame")
    guarded = TestClient(create_app())
    assert guarded.get("/v1/models").status_code == 401
    wrong = guarded.get("/v1/models", headers={"Authorization": "Bearer nope"})
    assert wrong.status_code == 401
    right = guarded.get("/v1/models", headers={"Authorization": "Bearer open-sesame"})
    assert right.status_code == 200 and right.json()["object"] == "list"
