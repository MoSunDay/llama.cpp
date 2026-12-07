// event loop of the model registry: task dispatch, round-robin decoding and the
// HTTP-thread side of the lazy loading, see server-model-registry.h

#include "server-model-registry.h"
#include "server-context-impl.h"
#include "server-common.h"

#include "log.h"

#include <chrono>
#include <thread>

// how often HTTP threads poll the model state while waiting for a model to be loaded
static constexpr int MODEL_POLLING_SECONDS = 1;

//
// registry: event loop (main thread)
//

void server_model_registry::retry_pending_tasks() {
    retry_requested.store(false);
    if (pending_tasks.empty()) {
        return;
    }
    SRV_DBG("retrying %zu pending task(s)\n", pending_tasks.size());
    std::vector<server_task> tasks = std::move(pending_tasks);
    pending_tasks.clear();
    has_pending.store(false);
    // posted at the front of the queue, iterate in reverse to keep the original order
    for (auto it = tasks.rbegin(); it != tasks.rend(); ++it) {
        queue_tasks.post(std::move(*it), true);
    }
}

// the client of a task that is waiting for an eviction is gone: drop the task, otherwise the retry
// would load the model for a request that no longer exists
void server_model_registry::drop_pending_task(int id_target) {
    for (auto it = pending_tasks.begin(); it != pending_tasks.end(); ++it) {
        if (it->id == id_target) {
            pending_tasks.erase(it);
            break;
        }
    }
    has_pending.store(!pending_tasks.empty());
}

void server_model_registry::dispatch_task(server_task && task) {
    if (task.type == SERVER_TASK_TYPE_NEXT_RESPONSE) {
        return; // only used to keep the event loop running
    }

    if (task.type == SERVER_TASK_TYPE_MODEL_UNLOAD) {
        auto res = std::make_unique<server_task_result_control>();
        res->id = task.id;
        server_model_entry * entry = by_index(task.id_model);
        if (entry == nullptr) {
            res->success = false;
            res->message = "model is not found";
        } else if (!unload_entry(*entry)) {
            res->success = false;
            res->message = "model is busy";
        } else {
            res->success = true;
        }
        queue_results.send(std::move(res));
        return;
    }

    if (task.type == SERVER_TASK_TYPE_METRICS && task.id_model == -1) {
        // aggregate metrics over all model groups
        auto res = std::make_unique<server_task_result_metrics>();
        res->id = task.id;
        for (auto & entry : entries) {
            if (entry->is_loaded()) {
                server_task_result_metrics part;
                entry->group->metrics_collect(task, part);
                json data = part.to_json();
                data.erase("slots");
                data.erase("models");
                data["state"] = "loaded";
                res->models_data[entry->name] = std::move(data);
                res->accumulate(part);
            } else {
                res->models_data[entry->name] = { { "state", server_model_state_to_str(entry->state.load()) } };
            }
        }
        queue_results.send(std::move(res));
        return;
    }

    server_model_entry * entry = task.id_model == -1 ? default_entry() : by_index(task.id_model);
    if (entry == nullptr) {
        SRV_ERR("task id = %d, error: unknown model index %d\n", task.id, task.id_model);
        default_group()->send_error(task.id, "unknown model", ERROR_TYPE_INVALID_REQUEST);
        return;
    }

    if (!entry->is_loaded()) {
        if (task.type == SERVER_TASK_TYPE_CANCEL) {
            drop_pending_task(task.id_target); // it may be waiting for an eviction
            return; // nothing to cancel, do not load the model for this
        }
        if (!wake(*entry) && entry->state != SERVER_MODEL_FAILED) {
            // a failed model is reported to the client instead of being retried, see /models/load
            SRV_WRN("task id = %d: no model can be evicted to load '%s', waiting\n", task.id, entry->name.c_str());
            pending_tasks.push_back(std::move(task));
            has_pending.store(true);
            return;
        }
    }

    entry->last_used = ++tick;
    if (entry->is_loaded()) {
        entry->group->process_single_task(std::move(task));
    } else {
        entry->group->send_error(task.id, string_format("model '%s' is not available: %s",
            entry->name.c_str(), entry->error.c_str()), ERROR_TYPE_UNAVAILABLE);
    }
}

void server_model_registry::update_slots() {
    if (retry_requested.load()) {
        retry_pending_tasks();
    }

    // round-robin over the model groups that have work to do
    bool any = false;
    size_t first_served = 0;
    std::vector<bool> was_processing(entries.size(), false);
    for (size_t i = 0; i < entries.size(); i++) {
        const size_t idx = cursor;
        cursor = (cursor + 1) % entries.size();

        server_model_entry & entry = *entries[idx];
        was_processing[idx] = entry.is_loaded() && entry.group->has_processing_slots();
        if (!was_processing[idx]) {
            continue;
        }
        if (!any) {
            first_served = idx;
        }
        any = true;
        entry.group->update_slots(false);
    }

    if (any) {
        // keep the event loop running while at least one model has work to do
        server_task task(SERVER_TASK_TYPE_NEXT_RESPONSE);
        task.id = queue_tasks.get_new_id();
        queue_tasks.post(std::move(task));
        cursor = (first_served + 1) % entries.size();
    }

    // a slot may have been released above, pending tasks may fit now
    if (has_pending.load() && !retry_requested.load()) {
        for (size_t i = 0; i < entries.size(); i++) {
            if (was_processing[i] && !entries[i]->group->has_processing_slots()) {
                retry_requested.store(true);
                break;
            }
        }
        if (retry_requested.load()) {
            retry_pending_tasks();
        }
    }
}

//
// registry: HTTP threads
//

void server_model_registry::kick_loop() {
    // the event loop may be idle while tasks are pending: wake it up to re-evaluate them
    if (has_pending.load() && !retry_requested.exchange(true)) {
        server_task task(SERVER_TASK_TYPE_NEXT_RESPONSE);
        task.id = queue_tasks.get_new_id();
        queue_tasks.post(std::move(task));
    }
}

bool server_model_registry::ensure_ready(server_model_entry & entry, const std::function<bool()> & should_stop, bool retry_failed) {
    while (true) {
        switch (entry.state.load()) {
            case SERVER_MODEL_LOADED:  return true;
            case SERVER_MODEL_FAILED:
                if (!retry_failed) {
                    return false; // the load failure is reported once, retry with /models/load
                }
                break;
            case SERVER_MODEL_LOADING:
                if (should_stop()) {
                    return false;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
                continue;
            default:
                break;
        }
        if (should_stop()) {
            return false;
        }

        // ask the main thread to load the model, the (high-priority) task is answered once the model is ready
        queue_tasks.wait_until_no_sleep();
        server_response_reader rd(queue_tasks, queue_results, MODEL_POLLING_SECONDS, entry.index);
        server_task task(SERVER_TASK_TYPE_METRICS);
        task.id       = rd.get_new_id();
        task.id_model = entry.index;
        rd.post_task(std::move(task), true);

        auto result = rd.next(should_stop);
        if (result == nullptr || result->is_error()) {
            return false;
        }
    }
}
