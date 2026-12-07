#include "server-model-registry.h"
#include "server-context-impl.h"
#include "server-model-presets.h"
#include "server-common.h"

#include "log.h"

std::string server_model_state_to_str(server_model_state state) {
    switch (state) {
        case SERVER_MODEL_UNLOADED: return "unloaded";
        case SERVER_MODEL_LOADING:  return "loading";
        case SERVER_MODEL_LOADED:   return "loaded";
        case SERVER_MODEL_SLEEPING: return "sleeping";
        case SERVER_MODEL_FAILED:   return "failed";
    }
    return "unknown";
}

bool server_model_entry::matches(const std::string & query) const {
    return query == name || aliases.count(query) > 0;
}

server_model_registry::server_model_registry(server_queue & queue_tasks, server_response & queue_results, const common_params & base_params)
        : queue_tasks(queue_tasks), queue_results(queue_results), base_params(base_params) {}

//
// server_context: multi-model mode
//

void server_context::init_models(common_params & params, const server_model_presets & presets) {
    GGML_ASSERT(!registry && impl);
    impl.reset();
    registry = std::make_unique<server_model_registry>(queue_tasks, queue_results, params);
    registry->callback_state = callback_state;
    registry->init_models(params, presets);
}

bool server_context::load_models() {
    GGML_ASSERT(registry);
    return registry->load_models();
}

//
// registry: setup
//

void server_model_registry::add_entries(const server_model_presets & presets) {
    if (presets.presets.empty()) {
        throw std::runtime_error("no model found, use --models-dir or --models-preset to define the models");
    }

    std::map<std::string, std::string> alias_owner; // alias / name -> model name

    for (const auto & [name, preset] : presets.presets) {
        auto entry = std::make_unique<server_model_entry>();
        entry->name   = name;
        entry->source = presets.sources.count(name) ? presets.sources.at(name) : "preset";

        std::string err;
        if (!server_models_parse_params(presets, name, entry->params, err)) {
            throw std::runtime_error(string_format("model '%s': %s", name.c_str(), err.c_str()));
        }

        // requests select the model by name and the responses report the same name, unless the
        // preset defines its own --alias
        std::string value;
        if (!preset.get_option("LLAMA_ARG_ALIAS", value)) {
            entry->params.model_alias.clear();
            entry->params.model_alias.insert(name);
        }

        // the model name and the --alias option are the names the model can be requested with
        entry->aliases.insert(name);
        if (preset.get_option("LLAMA_ARG_ALIAS", value)) {
            for (auto & alias : string_split<std::string>(value, ',')) {
                alias = string_strip(alias);
                if (!alias.empty()) {
                    entry->aliases.insert(alias);
                }
            }
        }
        entry->tags = entry->params.model_tags;

        for (const auto & alias : entry->aliases) {
            if (alias_owner.count(alias)) {
                throw std::runtime_error(string_format("name '%s' of model '%s' conflicts with model '%s'",
                    alias.c_str(), name.c_str(), alias_owner[alias].c_str()));
            }
            alias_owner[alias] = name;
        }

        entry->load_on_startup = preset.get_option(COMMON_ARG_PRESET_LOAD_ON_STARTUP, value) && common_arg_utils::is_truthy(value);

        // for /models: the effective preset, without the names that are already reported separately
        // and without the credentials
        common_preset preset_copy = preset;
        preset_copy.unset_option("LLAMA_ARG_ALIAS");
        preset_copy.unset_option("LLAMA_ARG_TAGS");
        preset_copy.unset_option("HF_TOKEN");
        preset_copy.unset_option("LLAMA_API_KEY");
        entry->preset_ini = preset_copy.to_ini();

        entries.push_back(std::move(entry));
    }

    // the default model: the one selected with -m or --alias, otherwise the first one
    const std::string alias = base_params.model_alias.empty() ? "" : *base_params.model_alias.begin();
    auto is_default = [&](const server_model_entry & entry) {
        return entry.name == presets.default_name || (!alias.empty() && entry.matches(alias));
    };
    size_t idx_default = 0;
    for (size_t i = 0; i < entries.size(); i++) {
        if (is_default(*entries[i])) {
            idx_default = i;
            break;
        }
    }
    if (presets.model_requested && !is_default(*entries[idx_default])) {
        throw std::runtime_error(string_format("the model '%s' does not match any model preset",
            alias.empty() ? base_params.model.get_name().c_str() : alias.c_str()));
    }
    std::rotate(entries.begin(), entries.begin() + idx_default, entries.end());

    // slot ids are unique across all model groups
    int slot_id_base = 0;
    for (size_t i = 0; i < entries.size(); i++) {
        server_model_entry & entry = *entries[i];
        entry.index         = (int) i;
        entry.slot_id_base  = slot_id_base;
        entry.n_slots       = entry.params.n_parallel;
        slot_id_base       += entry.params.n_parallel;

        entry.group = std::make_unique<server_context_impl>(queue_tasks, queue_results, entry.index);
        entry.group->slot_id_base   = entry.slot_id_base;
        entry.group->callback_state = callback_state;
    }

    SRV_INF("multi-model server: %zu model(s) available, default model: '%s'\n", entries.size(), default_entry()->name.c_str());
    for (const auto & entry : entries) {
        SRV_INF("  - '%s' (source: %s%s)\n", entry->name.c_str(), entry->source.c_str(),
                entry->load_on_startup ? ", load on startup" : "");
    }
}

void server_model_registry::init_models(common_params & params, const server_model_presets & presets) {
    GGML_UNUSED(params);
    add_entries(presets);
}

bool server_model_registry::load_models() {
    std::vector<server_model_entry *> startup;
    for (auto & entry : entries) {
        if (entry->load_on_startup || entry.get() == default_entry()) {
            startup.push_back(entry.get());
        }
    }
    if (base_params.models_max > 0 && (int) startup.size() > base_params.models_max) {
        throw std::runtime_error(string_format(
            "number of models to load on startup (%zu) exceeds --models-max (%d)",
            startup.size(), base_params.models_max));
    }

    bool ok = true;
    for (auto * entry : startup) {
        const bool loaded = load_entry(*entry);
        if (!loaded && entry == default_entry()) {
            ok = false;
        }
    }
    return ok;
}

//
// registry: lookups
//

server_model_entry * server_model_registry::find(const std::string & name) const {
    for (const auto & entry : entries) {
        if (entry->matches(name)) {
            return entry.get();
        }
    }
    return nullptr;
}

server_model_entry * server_model_registry::by_slot(int id_slot) const {
    for (const auto & entry : entries) {
        if (entry->owns_slot(id_slot)) {
            return entry.get();
        }
    }
    return nullptr;
}

server_model_entry * server_model_registry::by_index(int id_model) const {
    if (id_model < 0 || (size_t) id_model >= entries.size()) {
        return nullptr;
    }
    return entries[id_model].get();
}

server_context_impl * server_model_registry::default_group() const {
    return entries.empty() ? nullptr : entries.front()->group.get();
}

int server_model_registry::n_loaded() const {
    int n = 0;
    for (const auto & entry : entries) {
        if (entry->is_loaded()) {
            n++;
        }
    }
    return n;
}

//
// registry: load / evict models (main thread only)
//

bool server_model_registry::load_entry(server_model_entry & entry) {
    entry.state = SERVER_MODEL_LOADING;
    SRV_INF("loading model '%s' (source: %s)\n", entry.name.c_str(), entry.source.c_str());

    bool ok = false;
    try {
        // resolve the model, downloading it if needed (same as the single-model server)
        auto handler = common_models_handler_init(entry.params, LLAMA_EXAMPLE_SERVER);
        if (common_models_handler_is_preset_repo(handler)) {
            throw std::runtime_error("HF repos containing a preset are not supported for in-process models");
        }
        common_models_handler_apply(handler, entry.params);

        entry.group->callback_state = callback_state;
        ok = entry.group->load_model(entry.params);
        if (ok) {
            entry.n_slots = entry.group->n_slots();
        }
    } catch (const std::exception & e) {
        entry.error = e.what();
    }

    if (ok) {
        // the routes read the model metadata from the HTTP threads, make it available before the model is LOADED
        if (callback_loaded) {
            callback_loaded(entry);
        }
        entry.state = SERVER_MODEL_LOADED;
        SRV_INF("model '%s' loaded\n", entry.name.c_str());
    } else {
        if (entry.error.empty()) {
            entry.error = "failed to load model, see the logs above";
        }
        entry.group->destroy();
        SRV_ERR("failed to load model '%s': %s\n", entry.name.c_str(), entry.error.c_str());
        entry.state = SERVER_MODEL_FAILED;
        retry_requested.store(true);
    }

    entry.last_used = ++tick;
    return ok;
}

// release the memory of the model, the group keeps its slots and is resumed (not re-created)
// by the next wake(); the state is set before the model is released, see wake()
void server_model_registry::sleep(server_model_entry & entry, server_model_state state) {
    SRV_INF("unloading model '%s'\n", entry.name.c_str());
    entry.state = state;
    entry.group->handle_sleeping_state(true);
}

// main thread only; like the router mode, in-flight requests are aborted when a model is unloaded,
// but a request that is using the model on its HTTP thread (not in the queue yet) keeps it loaded:
// the entry is claimed before the pin counter is re-checked, see wake(). Returns false when the
// model is busy and was not unloaded.
bool server_model_registry::unload_entry(server_model_entry & entry) {
    if (!entry.is_loaded()) {
        entry.state = SERVER_MODEL_UNLOADED;
        return true;
    }
    entry.state = SERVER_MODEL_UNLOADED;
    if (entry.n_pinned.load() > 1) { // the request asking for the unload holds one pin
        entry.state = SERVER_MODEL_LOADED;
        return false;
    }
    entry.group->abort_all_slots("the model is unloaded");
    sleep(entry, SERVER_MODEL_UNLOADED);
    return true;
}

server_model_entry * server_model_registry::find_lru_victim(const server_model_entry & exclude, const std::set<int> & skipped) {
    server_model_entry * victim = nullptr;
    for (auto & entry : entries) {
        if (!entry->is_loaded() || entry.get() == &exclude || skipped.count(entry->index)
                || entry->n_pinned.load() > 0 || entry->group->has_processing_slots()) {
            continue;
        }
        if (victim == nullptr || entry->last_used < victim->last_used) {
            victim = entry.get();
        }
    }
    return victim;
}

bool server_model_registry::wake(server_model_entry & entry) {
    // make room for the model, evicting the least recently used idle models if needed
    std::set<int> skipped;
    while (base_params.models_max > 0 && n_loaded() >= base_params.models_max) {
        server_model_entry * victim = find_lru_victim(entry, skipped);
        if (victim == nullptr) {
            return false;
        }
        // Dekker-style handshake with the HTTP threads: claim the victim, then re-check the pin counter
        // (an HTTP thread increments the counter before reading the state, so one of the two must see the other)
        victim->state = SERVER_MODEL_SLEEPING;
        if (victim->n_pinned.load() > 0) {
            victim->state = SERVER_MODEL_LOADED;
            skipped.insert(victim->index);
            continue;
        }
        // like the router mode, an evicted model is reported as unloaded (it can be resumed)
        sleep(*victim, SERVER_MODEL_UNLOADED);
    }

    // a group that has been put to sleep keeps its slots, it is resumed instead of re-created
    // (this also covers a SLEEPING entry that was unloaded in the meantime)
    if (!entry.group->is_sleeping()) {
        return load_entry(entry);
    }

    SRV_INF("resuming model '%s'\n", entry.name.c_str());
    entry.state = SERVER_MODEL_LOADING;
    bool ok = false;
    try {
        ok = entry.group->resume_model();
    } catch (const std::exception & e) {
        entry.error = e.what();
    }
    if (ok) {
        entry.state = SERVER_MODEL_LOADED;
    } else {
        if (entry.error.empty()) {
            entry.error = "failed to reload the model after sleeping";
        }
        entry.group->destroy();
        SRV_ERR("%s: %s\n", entry.name.c_str(), entry.error.c_str());
        entry.state = SERVER_MODEL_FAILED;
        retry_requested.store(true);
    }
    entry.last_used = ++tick;
    return entry.is_loaded();
}

void server_model_registry::handle_sleeping_state(bool sleeping) {
    if (!sleeping) {
        return; // the models are reloaded on demand, see wake()
    }
    for (auto & entry : entries) {
        if (!entry->is_loaded()) {
            continue;
        }
        // Dekker-style handshake with the HTTP threads, see wake(): a request that is pinning the
        // model keeps it loaded, it is put to sleep by the next idle period
        entry->state = SERVER_MODEL_SLEEPING;
        if (entry->n_pinned.load() > 0) {
            entry->state = SERVER_MODEL_LOADED;
            continue;
        }
        sleep(*entry, SERVER_MODEL_SLEEPING);
    }
}
