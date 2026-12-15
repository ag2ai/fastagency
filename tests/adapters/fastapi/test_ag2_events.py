import contextlib
import json
import threading
from types import SimpleNamespace
from typing import Any, Optional
from uuid import uuid4

import pytest
import uvicorn
import websockets
from fastapi import FastAPI
from fastapi.testclient import TestClient

from fastagency.adapters.fastapi import FastAPIAdapter, FastAPIProvider
from fastagency.adapters.fastapi.base import (
    _expects_response,
    _message_from_json,
    _message_to_json,
)
from fastagency.base import UI
from fastagency.messages import (
    IOMessage,
    MessageProcessorMixin,
    MessageType,
    TextInput,
)
from fastagency.runtimes.ag2 import Workflow
from fastagency.runtimes.ag2.ag2 import create_ag2_event

from ...conftest import Server, find_free_port


def _text_event(content: str, sender: str = "Student_Agent") -> Any:
    return create_ag2_event(
        type="text",
        content={"content": content, "sender": sender, "recipient": "Teacher_Agent"},
    )


def _run_response(*events: Any) -> Any:
    # stands in for the `RunResponse` returned by `ConversableAgent.run()`
    return SimpleNamespace(events=list(events), summary="done")


def _create_app(wf: Workflow) -> FastAPI:
    adapter = FastAPIAdapter(provider=wf)
    app = FastAPI()
    app.include_router(adapter.router)
    return app


def _start_workflow(client: TestClient, ws: Any, name: str) -> None:
    init = client.post(
        "/fastagency/initiate_workflow",
        json={
            "workflow_name": name,
            "workflow_uuid": "",
            "user_id": None,
            "params": {},
        },
    ).json()
    ws.send_text(json.dumps(init))


def _receive_until_completed(ws: Any) -> list[dict[str, Any]]:
    messages = []
    while True:
        message = json.loads(ws.receive_text())
        messages.append(message)
        if message["type"] == "workflow_completed":
            return messages


class TestFastAPIAdapterAG2Events:
    def test_ag2_text_event_is_forwarded(self) -> None:
        wf = Workflow()

        @wf.register(name="chat", description="AG2 chat")
        def chat(ui: UI, params: dict[str, Any]) -> str:
            return ui.process(_run_response(_text_event("history")))

        with (
            TestClient(_create_app(wf)) as client,
            client.websocket_connect("/fastagency/ws") as ws,
        ):
            _start_workflow(client, ws, "chat")
            messages = _receive_until_completed(ws)

        assert [m["type"] for m in messages] == [
            "workflow_started",
            "text",
            "workflow_completed",
        ]
        text = messages[1]["content"]
        assert text["content"] == "history"
        assert text["sender"] == "Student_Agent"
        assert text["recipient"] == "Teacher_Agent"
        assert messages[2]["content"]["result"] == "done"

    def test_ag2_input_request_is_answered_over_websocket(self) -> None:
        wf = Workflow()
        responses: list[str] = []

        @wf.register(name="ask", description="AG2 input request")
        def ask(ui: UI, params: dict[str, Any]) -> str:
            event = create_ag2_event(
                type="input_request",
                content={"prompt": "Your feedback?", "respond": responses.append},
            )
            ui.process(_run_response(event))
            return responses[0]

        with (
            TestClient(_create_app(wf)) as client,
            client.websocket_connect("/fastagency/ws") as ws,
        ):
            _start_workflow(client, ws, "ask")
            assert json.loads(ws.receive_text())["type"] == "workflow_started"

            request = json.loads(ws.receive_text())
            assert request["type"] == "input_request"
            assert request["content"]["prompt"] == "Your feedback?"
            assert "respond" not in request["content"]

            ws.send_text("looks good")
            completed = json.loads(ws.receive_text())

        assert responses == ["looks good"]
        assert completed["type"] == "workflow_completed"
        assert completed["content"]["result"] == "looks good"

    def test_fastagency_messages_still_work(self) -> None:
        wf = Workflow()

        @wf.register(name="io", description="FastAgency messages")
        def io(ui: UI, params: dict[str, Any]) -> str:
            name = ui.text_input(sender="Workflow", recipient="User", prompt="Name?")
            ui.text_message(sender="Workflow", recipient="User", body=f"Hi {name}")
            return str(name)

        with (
            TestClient(_create_app(wf)) as client,
            client.websocket_connect("/fastagency/ws") as ws,
        ):
            _start_workflow(client, ws, "io")
            assert json.loads(ws.receive_text())["type"] == "workflow_started"
            assert json.loads(ws.receive_text())["type"] == "text_input"
            ws.send_text("Ada")
            messages = _receive_until_completed(ws)

        assert [m["type"] for m in messages] == ["text_message", "workflow_completed"]
        assert messages[0]["content"]["body"] == "Hi Ada"
        assert messages[1]["content"]["result"] == "Ada"

    def test_ag2_events_reach_their_own_websocket(self) -> None:
        wf = Workflow()
        # both workflows are running in their own worker threads at the same time
        barrier = threading.Barrier(2, timeout=10)

        @wf.register(name="chat", description="AG2 chat")
        def chat(ui: UI, params: dict[str, Any]) -> str:
            barrier.wait()
            return ui.process(_run_response(_text_event(ui.workflow_uuid)))

        with (
            TestClient(_create_app(wf)) as client,
            client.websocket_connect("/fastagency/ws") as ws1,
            client.websocket_connect("/fastagency/ws") as ws2,
        ):
            _start_workflow(client, ws1, "chat")
            _start_workflow(client, ws2, "chat")
            messages1 = _receive_until_completed(ws1)
            messages2 = _receive_until_completed(ws2)

        for messages in (messages1, messages2):
            workflow_uuid = messages[0]["workflow_uuid"]
            texts = [m for m in messages if m["type"] == "text"]
            assert [t["content"]["content"] for t in texts] == [workflow_uuid]
        assert messages1[0]["workflow_uuid"] != messages2[0]["workflow_uuid"]


class TestMessageSerialization:
    def test_ag2_event_round_trip(self) -> None:
        event = _text_event("hello")

        restored: Any = _message_from_json(_message_to_json(event))

        assert not isinstance(restored, IOMessage)
        assert restored.type == "text"
        assert restored.content.content == "hello"
        assert restored.content.uuid == event.content.uuid
        assert not _expects_response(restored)

    def test_ag2_input_request_round_trip(self) -> None:
        event = create_ag2_event(
            type="input_request", content={"prompt": "Your feedback?", "respond": print}
        )

        restored: Any = _message_from_json(_message_to_json(event))

        assert restored.type == "input_request"
        assert restored.content.prompt == "Your feedback?"
        assert _expects_response(restored)
        # a client UI answering through `respond()` must not crash
        restored.content.respond("ok")

    def test_fastagency_message_round_trip(self) -> None:
        message = TextInput(workflow_uuid="abc", prompt="Name?")

        restored = _message_from_json(_message_to_json(message))

        assert isinstance(restored, TextInput)
        assert restored.prompt == "Name?"
        assert restored.workflow_uuid == "abc"
        assert _expects_response(restored)


class _RecordingUI(MessageProcessorMixin):
    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.received: list[Any] = []

    def visit_default(self, message: IOMessage) -> Optional[str]:
        self.received.append(message)
        return None

    def visit_input_request(self, message: Any) -> str:
        self.received.append(message)
        return self.answer


def test_fastapi_provider_receives_ag2_events() -> None:
    wf = Workflow()
    responses: list[str] = []

    @wf.register(name="chat", description="AG2 chat")
    def chat(ui: UI, params: dict[str, Any]) -> str:
        event = create_ag2_event(
            type="input_request",
            content={"prompt": "Your feedback?", "respond": responses.append},
        )
        ui.process(_run_response(_text_event("history"), event))
        return responses[0]

    host = "127.0.0.1"
    port = find_free_port()
    server = Server(config=uvicorn.Config(_create_app(wf), host=host, port=port))

    ui_base = _RecordingUI(answer="from the client")
    provider = FastAPIProvider(fastapi_url=f"http://{host}:{port}")

    def run() -> None:
        # the server closes the websocket once the workflow completes
        with contextlib.suppress(websockets.exceptions.ConnectionClosed):
            provider.run(name="chat", ui=UI(ui_base, uuid4().hex))  # type: ignore[arg-type]

    with server.run_in_thread():
        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        thread.join(timeout=30)
        assert not thread.is_alive()

    types = [m.type for m in ui_base.received]
    assert types == ["workflow_started", "text", "input_request", "workflow_completed"]
    assert ui_base.received[1].content.content == "history"
    assert responses == ["from the client"]
    assert ui_base.received[3].result == "from the client"


@pytest.mark.parametrize("message_type", ["text_input", "multiple_choice"])
def test_fastagency_asking_messages_expect_response(
    message_type: MessageType,
) -> None:
    message = IOMessage.create(
        type=message_type, workflow_uuid="abc", content={"prompt": "?"}
    )
    assert _expects_response(message)
