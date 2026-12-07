// in-process multi-model support: registry of model groups
//
// each model group (server_context_impl) owns one llama_model + llama_context + slots,
// all groups are served by a single event loop (the shared server_queue) and decoded
// in round-robin order, see server-context.cpp

#pragma once

#include "server-context.h"
#include "server-task.h"

#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

enum server_model_state {
    SERVER_MODEL_UNLOADED, // never loaded, or evicted to make room for another model
    SERVER_MODEL_LOADING,  // being loaded on the main thread
    SERVER_MODEL_LOADED,   // ready to serve requests
    SERVER_MODEL_SLEEPING, // released by the global idle sleep, reloaded when the server wakes up
    SERVER_MODEL_FAILED,   // the last load attempt failed
};

std::string server_model_state_to_str(server_model_state state);

struct server_model_entry {
    std::unique_ptr<server_context_impl> group; // the model group (model, context, slots, ...)
    common_params params;                       // per-model params (CLI args + model preset)
    std::string name;                           // canonical model name
    std::set<std::string> aliases;              // alternative names, for request routing
    std::set<std::string> tags;                 // informational tags
    std::string source;                         // where the model definition comes from
    std::string preset_ini;                     // the model preset in INI format (for /models)
    bool load_on_startup = true;

    std::atomic<server_model_state> state { SERVER_MODEL_UNLOADED };
    std::string error;               // last error message (main thread only)
    int index = -1;                  // position in server_model_registry::entries, used as task id_model
    int slot_id_base = 0;            // first slot id, slot ids are unique across groups
    std::atomic<int> n_slots { 0 };

    int64_t last_used = 0;           // LRU clock value (main thread only)
    std::atomic<int> n_pinned { 0 }; // requests currently in flight on HTTP threads

    bool is_loaded() const { return state.load() == SERVER_MODEL_LOADED; }
    bool matches(const std::string & query) const;
    bool owns_slot(int id_slot) const { return id_slot >= slot_id_base && id_slot < slot_id_base + n_slots; }
};

struct server_model_registry {
    server_queue & queue_tasks;
    server_response & queue_results;
    const common_params base_params;
    server_state_callback_t callback_state = [](server_state, json) -> void {};

    // called on the main thread after a model group is loaded, before the entry becomes LOADED
    std::function<void(server_model_entry &)> callback_loaded;

    // the first entry is the default model; the list is immutable once init_models() returned
    std::vector<std::unique_ptr<server_model_entry>> entries;

    // set when tasks are waiting for a model to be evicted, see dispatch_task()
    std::atomic<bool> has_pending { false };
    // set when something changed (request done, slot released) that may unblock the pending tasks
    std::atomic<bool> retry_requested { false };

    server_model_registry(server_queue & queue_tasks, server_response & queue_results, const common_params & base_params);

    // create one group per preset, the default model is the one selected with --alias or -m
    // if it matches a preset, otherwise the first one; throws std::runtime_error on invalid configuration
    void init_models(common_params & params, const server_model_presets & presets);

    // load the models marked load_on_startup, bounded by models_max
    // returns false if the default model cannot be loaded (other failures are isolated per model)
    bool load_models();

    // queue callbacks, called on the main thread
    void dispatch_task(server_task && task);
    void update_slots();
    void handle_sleeping_state(bool sleeping);

    // load / evict models (main thread only)
    // wake() returns false if no model can be evicted to make room for the given one
    bool wake(server_model_entry & entry);
    // release the memory of the model, the group is resumed by the next wake()
    void sleep(server_model_entry & entry, server_model_state state);

    // request the model to be loaded and wait for it, called from HTTP threads
    // returns false if the model is not available (load failed or the client disconnected)
    // a model in FAILED state is only retried when retry_failed is set (explicit /models/load)
    bool ensure_ready(server_model_entry & entry, const std::function<bool()> & should_stop, bool retry_failed = false);

    // called from HTTP threads when a request is done, re-evaluates the pending tasks if any
    void kick_loop();

    // lookups, safe to call from HTTP threads
    server_model_entry * find(const std::string & name) const;
    server_model_entry * by_slot(int id_slot) const;
    server_model_entry * by_index(int id_model) const;
    server_model_entry * default_entry() const { return entries.empty() ? nullptr : entries.front().get(); }
    server_context_impl * default_group() const;
    int n_loaded() const;

private:
    size_t cursor = 0; // round-robin cursor for update_slots()
    int64_t tick = 0;  // LRU clock
    std::vector<server_task> pending_tasks; // tasks waiting for a model to be evicted

    void add_entries(const server_model_presets & presets);
    bool load_entry(server_model_entry & entry);
    bool unload_entry(server_model_entry & entry);
    server_model_entry * find_lru_victim(const server_model_entry & exclude, const std::set<int> & skipped);
    void retry_pending_tasks();
    void drop_pending_task(int id_target);
};
