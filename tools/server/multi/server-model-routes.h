// request routing of the in-process multi-model server
//
// each request is forwarded to the model group selected with the "model" field of the POST body
// or the ?model= query parameter (GET), the same way the router mode does it

#pragma once

#include "server-context.h"
#include "server-model-registry.h"

#include <memory>

struct server_model_routes {
    // create one server_routes per model group (the first one is the default model)
    server_model_routes(const common_params & params, server_context & ctx_server);

    // replace the handlers of `routes` with the routed versions and the aggregate endpoints,
    // must be called before the HTTP server starts
    void assign(server_routes & routes);

    // aggregate / management endpoints
    server_http_context::handler_t get_health;
    server_http_context::handler_t get_props;
    server_http_context::handler_t get_models;
    server_http_context::handler_t post_models_load;
    server_http_context::handler_t post_models_unload;

private:
    using member_t = server_http_context::handler_t server_routes::*;

    server_http_context::handler_t route(member_t member, bool is_post);
    server_http_context::handler_t route_slot(member_t member);
    server_model_entry * resolve(const server_http_req & req, bool is_post, server_http_res_ptr & err);
    json loaded_model_info(server_model_entry & entry);

    const common_params & params;
    server_model_registry & registry;
    std::vector<std::unique_ptr<server_routes>> group_routes;
};
