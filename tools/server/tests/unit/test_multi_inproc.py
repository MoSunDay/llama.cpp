"""Tests of the in-process multi-model server (--models-inproc).

Unlike the router mode, the models are loaded in the server process itself (one llama_context per
model) and the requests are dispatched to the model selected with the "model" field (POST) or the
"model" query parameter (GET), see the "Using multiple models" section of the server README.
"""

import glob
import os
import pytest
from utils import *

server: ServerProcess

MODEL_DEFAULT = INPROC_MODEL_NAMES[0]
MODEL_INFILL = INPROC_MODEL_NAMES[1]


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.inproc()


def _get_models() -> dict:
    res = server.make_request("GET", "/models")
    assert res.status_code == 200
    return {item["id"]: item for item in res.body["data"]}


def _get_model_status(model_id: str) -> str:
    models = _get_models()
    assert model_id in models, f"Model {model_id} not found in /models response"
    return models[model_id]["status"]["value"]


def _get_health() -> dict:
    res = server.make_request("GET", "/health")
    assert res.status_code == 200
    assert res.body["status"] == "ok"
    return res.body["models"]


def _assert_health(expected: dict) -> None:
    """Check the state of the given models (the cached models are also listed)"""
    health = _get_health()
    for model_id, state in expected.items():
        assert health[model_id] == state, f"Model {model_id} is '{health[model_id]}', expected '{state}'"


def _chat(model: str | None = None, stream: bool = False) -> tuple[int, str, str]:
    """Chat request, returns (status code, content, model reported by the response)"""
    data = {
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 8,
        "stream": stream,
    }
    if model is not None:
        data["model"] = model
    try:
        if stream:
            content = ""
            reported = ""
            for chunk in server.make_stream_request("POST", "/chat/completions", data=data):
                if chunk["choices"] and chunk["choices"][0]["finish_reason"] is None:
                    content += chunk["choices"][0]["delta"].get("content") or ""
                reported = chunk.get("model", reported)
            return 200, content, reported
        res = server.make_request("POST", "/chat/completions", data=data)
        if res.status_code != 200:
            return res.status_code, "", ""
        return 200, res.body["choices"][0]["message"]["content"], res.body["model"]
    except ServerError as e:
        return e.code, "", ""


def _inproc_server(**kwargs) -> ServerProcess:
    """An in-process server without the INI preset, the models come from the other arguments"""
    global server
    server = ServerProcess()
    server.offline = True
    server.model_file = None
    server.model_hf_repo = None
    server.model_hf_file = None
    server.models_inproc = True
    for key, value in kwargs.items():
        setattr(server, key, value)
    return server


#
# endpoints
#


def test_inproc_props():
    global server
    server.models_max = 3
    server.start()
    res = server.make_request("GET", "/props")
    assert res.status_code == 200
    assert res.body["role"] == "inproc"
    assert res.body["max_instances"] == 3
    assert res.body["models_autoload"] is True
    assert res.body["build_info"].startswith("b")
    # without a model name, the props of the default model are reported
    assert res.body["model_alias"] == MODEL_DEFAULT
    assert res.body["default_generation_settings"]["n_ctx"] > 0


def test_inproc_health_and_models():
    global server
    server.start()

    # the default model is loaded on startup, the others on demand
    health = _get_health()
    assert health[MODEL_DEFAULT] == "loaded"
    assert health[MODEL_INFILL] == "unloaded"

    res = server.make_request("GET", "/models")
    assert res.status_code == 200
    assert res.body["object"] == "list"
    models = {item["id"]: item for item in res.body["data"]}
    assert MODEL_DEFAULT in models
    assert MODEL_INFILL in models
    for model_id in (MODEL_DEFAULT, MODEL_INFILL):
        item = models[model_id]
        assert item["object"] == "model"
        assert item["owned_by"] == "llamacpp"
        assert model_id in item["aliases"]
        assert item["source"] == "preset"
        assert item["can_remove"] is False
        assert item["architecture"]["output_modalities"] == ["text"]
    assert models[MODEL_DEFAULT]["status"]["value"] == "loaded"
    assert models[MODEL_INFILL]["status"]["value"] == "unloaded"
    # the preset is reported without the names
    assert "hf-repo = ggml-org/test-model-stories260K-infill" in models[MODEL_INFILL]["status"]["preset"]
    # the per-model option is reported in its canonical form
    assert "kv-offload = false" in models[MODEL_INFILL]["status"]["preset"]
    assert "kv-offload = false" not in models[MODEL_DEFAULT]["status"]["preset"]
    assert "alias" not in models[MODEL_DEFAULT]["status"]["preset"]


def test_inproc_props_per_model():
    global server
    server.start()
    res = server.make_request("GET", f"/props?model={MODEL_INFILL}")
    assert res.status_code == 200
    assert res.body["model_alias"] == MODEL_INFILL
    assert res.body["default_generation_settings"]["n_ctx"] > 0
    # the model has been loaded on demand
    assert _get_model_status(MODEL_INFILL) == "loaded"


@pytest.mark.parametrize("stream", [False, True])
def test_inproc_chat_completion(stream: bool):
    global server
    server.start()

    # no model name: the default model answers
    code, content, reported = _chat(stream=stream)
    assert code == 200
    assert len(content) > 0
    assert reported == MODEL_DEFAULT
    assert _get_health()[MODEL_INFILL] == "unloaded"

    # the model is loaded on the first request
    code, content, reported = _chat(MODEL_INFILL, stream=stream)
    assert code == 200
    assert len(content) > 0
    assert reported == MODEL_INFILL
    _assert_health({MODEL_DEFAULT: "loaded", MODEL_INFILL: "loaded"})


def test_inproc_infill_and_slots():
    global server
    server.server_slots = True
    server.start()

    # POST endpoints that have no "model" field accept the query parameter
    res = server.make_request(
        "POST", f"/infill?model={MODEL_INFILL}",
        data={"input_prefix": "Once upon a time", "prompt": "there was a", "input_suffix": ".", "n_predict": 5},
    )
    assert res.status_code == 200
    assert len(res.body["content"]) > 0
    assert _get_model_status(MODEL_INFILL) == "loaded"

    # slots are exposed per model, slot ids are unique across the models
    for model_id, ids in ((MODEL_DEFAULT, [0, 1]), (MODEL_INFILL, [2, 3])):
        res = server.make_request("GET", f"/slots?model={model_id}")
        assert res.status_code == 200
        assert [slot["id"] for slot in res.body] == ids
        assert all(slot["model"] == model_id for slot in res.body)


def test_inproc_unknown_model():
    global server
    server.start()

    res = server.make_request("POST", "/chat/completions", data={
        "model": "non-existent",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 4,
    })
    assert res.status_code == 400
    assert "not found" in res.body["error"]["message"]

    res = server.make_request("GET", "/props?model=non-existent")
    assert res.status_code == 400
    assert "not found" in res.body["error"]["message"]

    res = server.make_request("POST", "/infill?model=non-existent", data={"input_prefix": "hello", "input_suffix": ""})
    assert res.status_code == 400


#
# model management
#


def test_inproc_load_unload():
    global server
    server.start()

    res = server.make_request("POST", "/models/load", data={"model": MODEL_INFILL})
    assert res.status_code == 200
    assert res.body["success"] is True
    assert _get_model_status(MODEL_INFILL) == "loaded"
    assert _get_model_status(MODEL_DEFAULT) == "loaded"

    # already loaded
    res = server.make_request("POST", "/models/load", data={"model": MODEL_INFILL})
    assert res.status_code == 400
    assert "already loaded" in res.body["error"]["message"]

    res = server.make_request("POST", "/models/load", data={"model": "non-existent"})
    assert res.status_code == 404

    res = server.make_request("POST", "/models/unload", data={"model": MODEL_INFILL})
    assert res.status_code == 200
    assert res.body["success"] is True
    assert _get_model_status(MODEL_INFILL) == "unloaded"
    assert _get_model_status(MODEL_DEFAULT) == "loaded"

    # not loaded
    res = server.make_request("POST", "/models/unload", data={"model": MODEL_INFILL})
    assert res.status_code == 400
    assert "not loaded" in res.body["error"]["message"]

    # like the router mode, an unknown model is reported as 404 by /models/load and 400 by /models/unload
    res = server.make_request("POST", "/models/unload", data={"model": "non-existent"})
    assert res.status_code == 400
    assert "not found" in res.body["error"]["message"]

    # an unloaded model is loaded again by the next request
    code, content, reported = _chat(MODEL_INFILL)
    assert code == 200
    assert reported == MODEL_INFILL
    assert _get_model_status(MODEL_INFILL) == "loaded"


def test_inproc_models_max_evicts_lru():
    global server
    server.models_max = 1
    server.start()
    _assert_health({MODEL_DEFAULT: "loaded", MODEL_INFILL: "unloaded"})

    # loading the second model evicts the least recently used one
    code, content, reported = _chat(MODEL_INFILL)
    assert code == 200
    assert reported == MODEL_INFILL
    _assert_health({MODEL_DEFAULT: "unloaded", MODEL_INFILL: "loaded"})

    # and the default model evicts it back
    code, content, reported = _chat()
    assert code == 200
    assert reported == MODEL_DEFAULT
    _assert_health({MODEL_DEFAULT: "loaded", MODEL_INFILL: "unloaded"})


def test_inproc_no_models_autoload():
    global server
    server.no_models_autoload = True
    server.start()

    code, content, reported = _chat(MODEL_INFILL)
    assert code == 400
    assert content == ""
    assert _get_model_status(MODEL_INFILL) == "unloaded"

    res = server.make_request("GET", f"/props?model={MODEL_INFILL}")
    assert res.status_code == 400
    assert "not loaded" in res.body["error"]["message"]

    # the query parameter enables the load for a single request
    res = server.make_request("GET", f"/props?model={MODEL_INFILL}&autoload=true")
    assert res.status_code == 200
    assert res.body["model_alias"] == MODEL_INFILL
    assert _get_model_status(MODEL_INFILL) == "loaded"

    code, content, reported = _chat(MODEL_INFILL)
    assert code == 200
    assert reported == MODEL_INFILL

    # an unloaded model is not loaded by a request either, only by /models/load
    res = server.make_request("POST", "/models/unload", data={"model": MODEL_INFILL})
    assert res.status_code == 200
    code, content, reported = _chat(MODEL_INFILL)
    assert code == 400
    res = server.make_request("POST", "/models/load", data={"model": MODEL_INFILL})
    assert res.status_code == 200
    code, content, reported = _chat(MODEL_INFILL)
    assert code == 200


def test_inproc_metrics():
    global server
    server.server_metrics = True
    server.start()

    code, content, reported = _chat(MODEL_INFILL)
    assert code == 200

    res = server.make_request("GET", "/metrics")
    assert res.status_code == 200
    # aggregate metrics of all the models, plus one series per model
    assert "llamacpp:prompt_tokens_total" in res.body
    assert 'llamacpp:model_loaded{model="' + MODEL_DEFAULT + '"} 1' in res.body
    assert 'llamacpp:model_loaded{model="' + MODEL_INFILL + '"} 1' in res.body
    assert 'llamacpp:model_prompt_tokens_total{model="' + MODEL_INFILL + '"}' in res.body
    assert 'llamacpp:model_prompt_tokens_total{model="' + MODEL_DEFAULT + '"}' in res.body


def test_inproc_models_dir():
    global server
    # the models are taken from a directory, the files point at the cached downloads
    models_dir = os.path.join(TMP_DIR, "inproc-models-dir")
    for model_id, cache_dir, pattern in (
        ("inproc-dir-story", "models--ggml-org--test-model-stories260K", "stories260K-f32.gguf"),
        ("inproc-dir-story-infill", "models--ggml-org--test-model-stories260K-infill", "*.gguf"),
    ):
        files = glob.glob(os.path.join(TMP_DIR, cache_dir, "snapshots", "*", pattern))
        if not files:
            pytest.skip(f"model file {pattern} not found in the cache")
        os.makedirs(os.path.join(models_dir, model_id), exist_ok=True)
        target = os.path.join(models_dir, model_id, "model.gguf")
        if os.path.lexists(target):
            os.remove(target)
        os.symlink(files[0], target)

    server = _inproc_server(models_dir=models_dir, model_alias="inproc-dir-story")
    server.start()

    _assert_health({"inproc-dir-story": "loaded", "inproc-dir-story-infill": "unloaded"})
    models = _get_models()
    assert models["inproc-dir-story"]["source"] == "models_dir"
    assert models["inproc-dir-story-infill"]["source"] == "models_dir"

    code, content, reported = _chat("inproc-dir-story-infill")
    assert code == 200
    assert reported == "inproc-dir-story-infill"
    assert _get_model_status("inproc-dir-story-infill") == "loaded"


def test_inproc_preset_global_section():
    global server
    # the [*] section applies to the models of the preset file (like in router mode),
    # a model section overrides it and the CLI args override both
    model_ctx = "inproc-story-ctx" # the same model, with its own context size
    preset = os.path.join(TMP_DIR, "inproc-models-global.ini")
    with open(preset, "w") as f:
        f.write(
            "[*]\n"
            "c = 1024\n"
            "hf-token = hf_secret\n"
            "api-key = api_secret\n"
            "\n"
            f"[{MODEL_DEFAULT}]\n"
            "hf-repo = ggml-org/test-model-stories260K\n"
            "\n"
            f"[{model_ctx}]\n"
            "hf-repo = ggml-org/test-model-stories260K\n"
            "c = 2048\n"
        )
    server = _inproc_server(models_preset=preset, model_alias=MODEL_DEFAULT)
    server.n_slots = 1
    server.start()

    # without --ctx-size, the context size comes from [*] or from the model section
    for model_id, n_ctx in ((MODEL_DEFAULT, 1024), (model_ctx, 2048)):
        res = server.make_request("GET", f"/props?model={model_id}")
        assert res.status_code == 200
        assert res.body["default_generation_settings"]["n_ctx"] == n_ctx

    # the credentials of the preset are not reported by /models
    for model_id in (MODEL_DEFAULT, model_ctx):
        preset_reported = _get_models()[model_id]["status"]["preset"]
        assert "hf_secret" not in preset_reported
        assert "api_secret" not in preset_reported

    # the command line overrides both
    server.stop()
    server = _inproc_server(models_preset=preset, model_alias=MODEL_DEFAULT, n_ctx=768)
    server.n_slots = 1
    server.start()
    for model_id in (MODEL_DEFAULT, model_ctx):
        res = server.make_request("GET", f"/props?model={model_id}")
        assert res.status_code == 200
        assert res.body["default_generation_settings"]["n_ctx"] == 768
