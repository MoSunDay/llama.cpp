// routes of the in-process multi-model server: requests are forwarded to the model groups and
// the model management endpoints are implemented on top of the registry, see server-model-routes.h

#include "server-model-routes.h"
#include "server-context-impl.h"
#include "server-common.h"

#include "log.h"

#include <ctime>

//
// helpers
//

static server_http_res_ptr make_error(const json & error_data) {
    auto res = std::make_unique<server_http_res>();
    res->status = json_value(error_data, "code", 500);
    res->data   = safe_json_to_str({{ "error", error_data }});
    return res;
}

static bool is_autoload(const common_params & params, const server_http_req & req) {
    std::string autoload = req.get_param("autoload");
    if (autoload.empty()) {
        return params.models_autoload;
    }
    return autoload == "true" || autoload == "1";
}

// keep a model alive while a request is in flight, the registry never evicts a pinned model
struct server_model_pin {
    server_model_registry * registry = nullptr;
    server_model_entry * entry = nullptr;

    server_model_pin() = default;
    server_model_pin(server_model_registry & registry, server_model_entry & entry)
            : registry(&registry), entry(&entry) {
        // seq_cst, the eviction must see this before it re-checks the counter, see server_model_registry::wake()
        entry.n_pinned.fetch_add(1, std::memory_order_seq_cst);
    }
    server_model_pin(const server_model_pin &) = delete;
    server_model_pin & operator=(const server_model_pin &) = delete;
    server_model_pin(server_model_pin && other) noexcept : registry(other.registry), entry(other.entry) {
        other.registry = nullptr;
        other.entry    = nullptr;
    }
    ~server_model_pin() {
        if (entry == nullptr) {
            return;
        }
        entry->n_pinned.fetch_sub(1, std::memory_order_seq_cst);
        // the model may have become evictable, pending requests may fit now
        registry->kick_loop();
    }
};

// response of a routed request, it owns the pin until the HTTP server is done with the response
// (streaming included); the pin must be declared first, so that the inner response is destroyed first
struct server_model_res : server_http_res {
    server_model_pin pin;
    server_http_res_ptr inner;

    server_model_res(server_model_pin && p, server_http_res_ptr res)
            : pin(std::move(p)), inner(std::move(res)) {
        status       = inner->status;
        data         = inner->data;
        content_type = inner->content_type;
        headers      = inner->headers;
        spipe        = inner->spipe;
        next         = inner->next;
    }

    void stop() override {
        inner->stop();
    }
};

//
// server_model_routes
//

server_model_routes::server_model_routes(const common_params & params, server_context & ctx_server)
        : params(params), registry(*ctx_server.get_registry()) {
    for (const auto & entry : registry.entries) {
        group_routes.push_back(std::make_unique<server_routes>(entry->params, *entry->group));
    }
    // the routes read the model metadata from the HTTP threads, publish it before the entry becomes LOADED
    registry.callback_loaded = [this](server_model_entry & entry) {
        group_routes[entry.index]->update_meta(*entry.group);
    };

    this->get_health = [this](const server_http_req &) {
        auto res = std::make_unique<server_http_res>();
        json models = json::object();
        for (const auto & entry : registry.entries) {
            models[entry->name] = server_model_state_to_str(entry->state.load());
        }
        res->data = safe_json_to_str({{ "status", "ok" }, { "models", models }});
        return res;
    };

    this->get_props = [this, routed = route(&server_routes::get_props, false)](const server_http_req & req) -> server_http_res_ptr {
        if (!req.get_param("model").empty()) {
            return routed(req);
        }

        // the default model, the props are available without loading it (the WebUI needs them to render the page)
        server_model_entry & entry = *registry.default_entry();
        json props;
        {
            server_model_pin pin(registry, entry);
            if (entry.is_loaded()) {
                props = json::parse(group_routes[0]->get_props(req)->data);
            } else {
                props = {
                    {"model_alias",                 "llama-server"},
                    {"model_path",                  "none"},
                    {"default_generation_settings", {{ "params", json{} }, { "n_ctx", 0 }}},
                    {"ui_settings",                 json::object()},
                    {"build_info",                  std::string(llama_build_info())},
                    {"cors_proxy_enabled",          this->params.ui_mcp_proxy},
                };
            }
        }
        props["role"]            = "inproc";
        props["max_instances"]   = this->params.models_max;
        props["models_autoload"] = this->params.models_autoload;

        auto res = std::make_unique<server_http_res>();
        res->data = safe_json_to_str(props);
        return res;
    };

    this->get_models = [this](const server_http_req &) {
        auto res = std::make_unique<server_http_res>();
        json models_json = json::array();
        std::time_t t = std::time(0);
        for (const auto & entry : registry.entries) {
            const server_model_state state = entry->state.load();
            json status = {
                {"value",  server_model_state_to_str(state)},
                {"preset", entry->preset_ini},
            };
            if (state == SERVER_MODEL_FAILED) {
                status["failed"] = true;
            }

            // pi coding agent multimodal compatibility
            json input_modalities = json::array({"text"});
            json model_info = {
                {"id",         entry->name},
                {"aliases",    entry->aliases},
                {"tags",       entry->tags},
                {"object",     "model"},    // for OAI-compat
                {"owned_by",   "llamacpp"}, // for OAI-compat
                {"created",    t},          // for OAI-compat
                {"status",     status},
                {"source",     entry->source},
                {"can_remove", false},
            };

            // merge with the info of the loaded model if available
            json loaded_info = loaded_model_info(*entry);
            if (!loaded_info.is_null()) {
                input_modalities = loaded_info["architecture"]["input_modalities"];
                for (auto it = loaded_info.begin(); it != loaded_info.end(); ++it) {
                    if (!model_info.contains(it.key())) {
                        model_info[it.key()] = it.value();
                    }
                }
            }
            model_info["architecture"] = {
                {"input_modalities",  input_modalities},
                {"output_modalities", json::array({"text"})},
            };
            models_json.push_back(model_info);
        }
        res->data = safe_json_to_str({
            {"data",   models_json},
            {"object", "list"},
        });
        return res;
    };

    this->post_models_load = [this](const server_http_req & req) {
        auto res = std::make_unique<server_http_res>();
        const json body = json::parse(req.body);
        const std::string name = json_value(body, "model", std::string());
        server_model_entry * entry = name.empty() ? registry.default_entry() : registry.find(name);
        if (entry == nullptr) {
            return make_error(format_error_response("model is not found", ERROR_TYPE_NOT_FOUND));
        }

        server_model_pin pin(registry, *entry);
        const server_model_state state = entry->state.load();
        if (state == SERVER_MODEL_LOADED || state == SERVER_MODEL_LOADING) {
            return make_error(format_error_response("model is already loaded", ERROR_TYPE_INVALID_REQUEST));
        }
        // a failed model is loaded again on explicit request
        if (!registry.ensure_ready(*entry, req.should_stop, true)) {
            const std::string msg = entry->state == SERVER_MODEL_FAILED
                ? string_format("failed to load model '%s', see the server logs", entry->name.c_str())
                : string_format("model '%s' is not available", entry->name.c_str());
            return make_error(format_error_response(msg, ERROR_TYPE_SERVER));
        }
        res->data = safe_json_to_str({{ "success", true }});
        return res;
    };

    this->post_models_unload = [this](const server_http_req & req) {
        auto res = std::make_unique<server_http_res>();
        const json body = json::parse(req.body);
        const std::string name = json_value(body, "model", std::string());
        server_model_entry * entry = name.empty() ? registry.default_entry() : registry.find(name);
        if (entry == nullptr) {
            // same as the router mode
            return make_error(format_error_response("model is not found", ERROR_TYPE_INVALID_REQUEST));
        }

        server_model_pin pin(registry, *entry);
        const server_model_state state = entry->state.load();
        if (state == SERVER_MODEL_UNLOADED || state == SERVER_MODEL_LOADING) {
            return make_error(format_error_response(
                state == SERVER_MODEL_UNLOADED ? "model is not loaded" : "model is loading",
                ERROR_TYPE_INVALID_REQUEST));
        }

        // like the router mode, in-flight requests are aborted when a model is unloaded
        registry.queue_tasks.wait_until_no_sleep();
        server_response_reader rd(registry.queue_tasks, registry.queue_results, 1, entry->index);
        {
            server_task task(SERVER_TASK_TYPE_MODEL_UNLOAD);
            task.id = rd.get_new_id();
            rd.post_task(std::move(task), true);
        }
        auto result = rd.next(req.should_stop);
        if (result == nullptr) {
            // connection was closed, the task is still processed
            return res;
        }
        if (result->is_error()) {
            return make_error(result->to_json());
        }
        if (!json_value(result->to_json(), "success", false)) {
            // a request is using the model outside of the queue (e.g. tokenizing its prompt)
            return make_error(format_error_response(string_format("model '%s' is busy", entry->name.c_str()),
                ERROR_TYPE_INVALID_REQUEST));
        }
        res->data = safe_json_to_str({{ "success", true }});
        return res;
    };
}

void server_model_routes::assign(server_routes & routes) {
    routes.get_health  = get_health;
    routes.get_props   = get_props;
    routes.get_models  = get_models;

    // note: get_metrics and post_props are not routed, they use the default routes (id_model = -1, all models)

    routes.get_slots          = route(&server_routes::get_slots, false);
    routes.post_slots         = route_slot(&server_routes::post_slots);
    routes.post_infill        = route(&server_routes::post_infill, true);
    routes.post_completions   = route(&server_routes::post_completions, true);
    routes.post_completions_oai = route(&server_routes::post_completions_oai, true);
    routes.post_chat_completions = route(&server_routes::post_chat_completions, true);
    routes.post_chat_completions_tok = route(&server_routes::post_chat_completions_tok, true);
    routes.post_control       = route(&server_routes::post_control, true);
    routes.post_responses_oai = route(&server_routes::post_responses_oai, true);
    routes.post_responses_tok_oai = route(&server_routes::post_responses_tok_oai, true);
    routes.post_transcriptions_oai = route(&server_routes::post_transcriptions_oai, true);
    routes.post_anthropic_messages = route(&server_routes::post_anthropic_messages, true);
    routes.post_anthropic_count_tokens = route(&server_routes::post_anthropic_count_tokens, true);
    routes.post_apply_template = route(&server_routes::post_apply_template, true);
    routes.post_tokenize       = route(&server_routes::post_tokenize, true);
    routes.post_detokenize     = route(&server_routes::post_detokenize, true);
    routes.post_embeddings     = route(&server_routes::post_embeddings, true);
    routes.post_embeddings_oai = route(&server_routes::post_embeddings_oai, true);
    routes.post_rerank         = route(&server_routes::post_rerank, true);
    routes.get_lora_adapters   = route(&server_routes::get_lora_adapters, false);
    routes.post_lora_adapters  = route(&server_routes::post_lora_adapters, true);
}

//
// server_model_routes: routing
//

server_model_entry * server_model_routes::resolve(const server_http_req & req, bool is_post, server_http_res_ptr & err) {
    std::string name;
    if (is_post) {
        // invalid bodies are reported by the handlers of the model group
        const json body = json::parse(req.body, nullptr, false);
        if (body.is_object()) {
            name = json_value(body, "model", std::string());
        }
    }
    // requests without a model name (e.g. /infill) can select it with the query parameter
    if (name.empty()) {
        name = req.get_param("model");
    }
    if (name.empty()) {
        return registry.default_entry();
    }
    server_model_entry * entry = registry.find(name);
    if (entry == nullptr) {
        err = make_error(format_error_response(string_format("model '%s' not found", name.c_str()), ERROR_TYPE_INVALID_REQUEST));
    }
    return entry;
}

server_http_context::handler_t server_model_routes::route(member_t member, bool is_post) {
    return [this, member, is_post](const server_http_req & req) -> server_http_res_ptr {
        server_http_res_ptr err;
        server_model_entry * entry = resolve(req, is_post, err);
        if (entry == nullptr) {
            return err;
        }

        // the pin must be taken before the state is read, see server_model_registry::wake()
        server_model_pin pin(registry, *entry);
        if (!is_autoload(params, req) && !entry->is_loaded() && entry->state != SERVER_MODEL_SLEEPING) {
            return make_error(format_error_response("model is not loaded", ERROR_TYPE_INVALID_REQUEST));
        }
        if (!registry.ensure_ready(*entry, req.should_stop)) {
            return make_error(format_error_response(string_format("model '%s' is not available, see the server logs",
                entry->name.c_str()), ERROR_TYPE_UNAVAILABLE));
        }
        server_http_res_ptr inner = (group_routes[entry->index].get()->*member)(req);
        return std::make_unique<server_model_res>(std::move(pin), std::move(inner));
    };
}

server_http_context::handler_t server_model_routes::route_slot(member_t member) {
    return [this, member](const server_http_req & req) -> server_http_res_ptr {
        int id_slot;
        try {
            id_slot = std::stoi(req.get_param("id_slot"));
        } catch (const std::exception &) {
            return make_error(format_error_response("Invalid slot ID", ERROR_TYPE_INVALID_REQUEST));
        }
        server_model_entry * entry = registry.by_slot(id_slot);
        if (entry == nullptr) {
            return make_error(format_error_response("Invalid slot ID", ERROR_TYPE_INVALID_REQUEST));
        }

        server_model_pin pin(registry, *entry);
        if (!is_autoload(params, req) && !entry->is_loaded() && entry->state != SERVER_MODEL_SLEEPING) {
            return make_error(format_error_response("model is not loaded", ERROR_TYPE_INVALID_REQUEST));
        }
        if (!registry.ensure_ready(*entry, req.should_stop)) {
            return make_error(format_error_response(string_format("model '%s' is not available, see the server logs",
                entry->name.c_str()), ERROR_TYPE_UNAVAILABLE));
        }
        server_http_res_ptr inner = (group_routes[entry->index].get()->*member)(req);
        return std::make_unique<server_model_res>(std::move(pin), std::move(inner));
    };
}

// info of a loaded model (same as what the single-model server reports in /v1/models), null if not loaded
json server_model_routes::loaded_model_info(server_model_entry & entry) {
    server_model_pin pin(registry, entry);
    if (!entry.is_loaded()) {
        return json();
    }
    const server_routes & routes = *group_routes[entry.index];
    const server_context_meta & meta = routes.get_meta();
    json input_modalities = json::array({"text"});
    if (meta.has_inp_image) {
        input_modalities.push_back("image");
    }
    if (meta.has_inp_audio) {
        input_modalities.push_back("audio");
    }
    json info = routes.get_model_info();
    info["architecture"] = {
        {"input_modalities",  input_modalities},
        {"output_modalities", json::array({"text"})},
    };
    return info;
}
