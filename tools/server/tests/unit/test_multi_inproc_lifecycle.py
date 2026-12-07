"""Lifecycle tests of the in-process multi-model server: disconnected clients, unload of a busy
model and models that fail to load. The helpers are shared with test_multi_inproc.py."""

import json
import os
import threading
import time

import pytest
import requests

from utils import *
import test_multi_inproc as base
from test_multi_inproc import MODEL_DEFAULT, _assert_health, _chat, _get_model_status, _inproc_server

server: ServerProcess

# the second model is the default model under another name, with the context shift enabled: a
# generation with ignore_eos only ends when it is cancelled (the infill model of the shared preset
# stops after 128 tokens, too fast to interrupt a request reliably)
MODEL_LONG = "inproc-story-long"
MAX_TOKENS = 200000


@pytest.fixture(autouse=True)
def create_server():
    global server
    preset = os.path.join(TMP_DIR, "inproc-models-long.ini")
    with open(preset, "w") as f:
        f.write(
            f"[{MODEL_DEFAULT}]\n"
            "hf-repo = ggml-org/test-model-stories260K\n"
            "\n"
            f"[{MODEL_LONG}]\n"
            "hf-repo = ggml-org/test-model-stories260K\n"
            "context-shift = true\n"
        )
    server = _inproc_server(models_preset=preset, model_alias=MODEL_DEFAULT)
    server.server_slots = True
    base.server = server # the shared helpers use the global of their module


def _start_stream(model: str):
    """Open a streaming chat request, return (response, line iterator) once the generation has
    started; the iterator must stay alive, closing it closes the connection"""
    url = f"http://{server.server_host}:{server.server_port}/chat/completions"
    response = requests.post(url, json={
        "model": model,
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": MAX_TOKENS,
        "ignore_eos": True,
        "stream": True,
    }, stream=True)
    assert response.status_code == 200, response.text
    lines = response.iter_lines()
    for line_bytes in lines:
        line = line_bytes.decode("utf-8")
        if line.startswith("data: ") and "[DONE]" not in line:
            json.loads(line[6:])
            return response, lines
    raise AssertionError("no chunk received")


def _is_processing(model: str) -> bool:
    res = server.make_request("GET", f"/slots?model={model}")
    assert res.status_code == 200
    return any(slot["is_processing"] for slot in res.body)


def _wait_slot_idle(model: str, timeout: float = 5.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not _is_processing(model):
            return True
        time.sleep(0.2)
    return False


def test_inproc_cancel_reaches_the_model():
    global server
    server.start()
    response, lines = _start_stream(MODEL_LONG)
    assert _is_processing(MODEL_LONG)
    # the client disconnects: the cancel task must reach the model of the request, not the default one
    response.close()
    del lines
    assert _wait_slot_idle(MODEL_LONG), "the slot of the disconnected client was not released"
    _assert_health({MODEL_DEFAULT: "loaded", MODEL_LONG: "loaded"})


def test_inproc_unload_busy_model():
    global server
    server.start()
    response, lines = _start_stream(MODEL_LONG)
    # the stream keeps the model pinned, it cannot be released under the request
    res = server.make_request("POST", "/models/unload", data={"model": MODEL_LONG})
    assert res.status_code == 400
    assert "busy" in res.body["error"]["message"]
    assert _get_model_status(MODEL_LONG) == "loaded"
    response.close()
    del lines
    assert _wait_slot_idle(MODEL_LONG)
    # the pin is released once the response is complete
    deadline = time.time() + 10
    while True:
        res = server.make_request("POST", "/models/unload", data={"model": MODEL_LONG})
        if res.status_code == 200 or time.time() > deadline:
            break
        assert res.status_code == 400 and "busy" in res.body["error"]["message"]
        time.sleep(0.2)
    assert res.status_code == 200
    _assert_health({MODEL_LONG: "unloaded"})


def test_inproc_model_load_failure():
    global server
    preset = os.path.join(TMP_DIR, "inproc-models-broken.ini")
    with open(preset, "w") as f:
        f.write(
            f"[{MODEL_DEFAULT}]\n"
            "hf-repo = ggml-org/test-model-stories260K\n"
            "\n"
            "[inproc-broken]\n"
            f"model = {os.path.join(TMP_DIR, 'does-not-exist.gguf')}\n"
        )
    server = _inproc_server(models_preset=preset, model_alias=MODEL_DEFAULT)
    server.start()
    _assert_health({MODEL_DEFAULT: "loaded", "inproc-broken": "unloaded"})
    # the failure is reported to the client (instead of waiting forever) and not retried in a loop
    for _ in range(2):
        res = server.make_request("GET", "/props?model=inproc-broken", timeout=30)
        assert res.status_code == 503
        assert "not available" in res.body["error"]["message"]
    assert _get_model_status("inproc-broken") == "failed"
    # the other models are not affected
    code, content, reported = _chat(MODEL_DEFAULT)
    assert code == 200


def test_inproc_cancel_parked_request():
    global server
    server.models_max = 1
    server.start()
    url = f"http://{server.server_host}:{server.server_port}/chat/completions"

    # a non-streaming request keeps the only loaded model busy: a stream publishes its tokens to the
    # result queue, which postpones the detection of the disconnection below until the stream is over
    def busy_request():
        try:
            requests.post(url, json={
                "model": MODEL_LONG,
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": MAX_TOKENS,
                "ignore_eos": True,
            }, timeout=8)
        except requests.exceptions.RequestException:
            pass
    busy = threading.Thread(target=busy_request, daemon=True)
    busy.start()
    deadline = time.time() + 30
    while not _is_processing(MODEL_LONG) and time.time() < deadline:
        time.sleep(0.1)
    assert _is_processing(MODEL_LONG)

    # the only loaded model is busy, the request for the other model waits for an eviction
    with pytest.raises(requests.exceptions.Timeout):
        requests.post(url, json={
            "model": MODEL_DEFAULT,
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 4,
        }, timeout=2)
    _assert_health({MODEL_DEFAULT: "unloaded", MODEL_LONG: "loaded"})
    # the server notices the disconnection and cancels the pending request (polled every second)
    time.sleep(3)

    # once the busy model is idle again, nothing is left to load for the disconnected client
    busy.join(timeout=30)
    time.sleep(3)
    _assert_health({MODEL_DEFAULT: "unloaded", MODEL_LONG: "loaded"})
