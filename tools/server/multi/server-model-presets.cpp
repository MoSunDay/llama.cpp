#include "server-model-presets.h"
#include "server-common.h"

#include "log.h"

// args that are handled by the in-process multi-model server itself and must not be forwarded to the model groups
static void unset_server_args(common_preset & preset, bool unset_model_args) {
    preset.unset_option("LLAMA_ARG_SSL_KEY_FILE");
    preset.unset_option("LLAMA_ARG_SSL_CERT_FILE");
    preset.unset_option("LLAMA_API_KEY");
    preset.unset_option("LLAMA_ARG_HOST");
    preset.unset_option("LLAMA_ARG_PORT");
    preset.unset_option("LLAMA_ARG_MODELS_DIR");
    preset.unset_option("LLAMA_ARG_MODELS_MAX");
    preset.unset_option("LLAMA_ARG_MODELS_PRESET");
    preset.unset_option("LLAMA_ARG_MODELS_AUTOLOAD");
    preset.unset_option("LLAMA_ARG_MODELS_INPROC");
    if (unset_model_args) {
        preset.unset_option("LLAMA_ARG_MODEL");
        preset.unset_option("LLAMA_ARG_MMPROJ");
        preset.unset_option("LLAMA_ARG_ALIAS");
        preset.unset_option("LLAMA_ARG_HF_REPO");
    }
}

// args that make the process exit, they must not come from a preset
static void unset_exit_args(common_preset & preset) {
    for (auto it = preset.options.begin(); it != preset.options.end(); ) {
        const std::string & arg = it->first.args.back();
        if (arg == "--help" || arg == "--version" || arg == "--cache-list" || arg == "--list-devices" || arg == "--completion-bash") {
            it = preset.options.erase(it);
        } else {
            ++it;
        }
    }
}

// the model selected with --alias or -m, if it is one of the presets
static std::string find_default_name(const common_params & params, const common_presets & presets) {
    std::string alias = params.model_alias.empty() ? params.model.get_name() : *params.model_alias.begin();
    if (!alias.empty() && presets.find(alias) != presets.end()) {
        return alias;
    }
    for (const auto & [name, preset] : presets) {
        std::string value;
        if (!params.model.path.empty() && preset.get_option("LLAMA_ARG_MODEL", value) && value == params.model.path) {
            return name;
        }
        if (!params.model.hf_repo.empty() && preset.get_option("LLAMA_ARG_HF_REPO", value) && value == params.model.hf_repo) {
            return name;
        }
    }
    return "";
}

server_model_presets server_models_load_presets(const common_params & params, int argc, char ** argv) {
    common_preset_context ctx_preset(LLAMA_EXAMPLE_SERVER);
    server_model_presets out;

    // the CLI args are applied on top of every model preset so that
    // e.g. `llama-server --models-dir X --temp 0` is honoured by all model groups
    out.base_preset = ctx_preset.load_from_args(argc, argv);
    unset_server_args(out.base_preset, true);

    common_presets local_models;
    common_presets cached_models;
    if (!params.models_dir.empty()) {
        local_models = ctx_preset.load_from_models_dir(params.models_dir);
        SRV_INF("loaded %zu model presets from --models-dir\n", local_models.size());
    }
    cached_models = ctx_preset.load_from_cache();

    // the [*] section of the preset file is the global preset
    common_preset global;
    common_presets custom_models;
    if (!params.models_preset.empty()) {
        custom_models = ctx_preset.load_from_ini(params.models_preset, global);
        SRV_INF("loaded %zu model presets from --models-preset\n", custom_models.size());
    }
    local_models  = ctx_preset.cascade(global, local_models);
    cached_models = ctx_preset.cascade(global, cached_models);
    custom_models = ctx_preset.cascade(global, custom_models);

    // note: if a model exists in multiple sources, the priority is preset > models_dir > cache
    auto add = [&](const common_presets & list, const char * source) {
        for (const auto & [name, preset] : list) {
            auto it = out.presets.find(name);
            if (it == out.presets.end()) {
                out.presets[name] = preset;
            } else {
                it->second.merge(preset);
            }
            out.sources[name] = source;
        }
    };
    add(cached_models, "cache");
    add(local_models, "models_dir");
    add(custom_models, "preset");

    for (const auto & [name, preset] : out.presets) {
        SRV_DBG("model preset '%s' (source: %s)\n", name.c_str(), out.sources[name].c_str());
    }

    out.model_requested = !params.model.path.empty() || !params.model.hf_repo.empty() || !params.model_alias.empty();
    out.default_name = find_default_name(params, out.presets);

    return out;
}

bool server_models_parse_params(const server_model_presets & all, const std::string & name, common_params & params, std::string & err) {
    const auto it = all.presets.find(name);
    if (it == all.presets.end()) {
        err = "model preset not found";
        return false;
    }

    common_preset merged = it->second;
    merged.merge(all.base_preset);
    unset_exit_args(merged);

    std::vector<std::string> args = merged.to_args("llama-server");
    std::vector<char *> argv;
    for (auto & arg : args) {
        argv.push_back(arg.data());
    }
    argv.push_back(nullptr);

    try {
        if (!common_params_parse((int) args.size(), argv.data(), params, LLAMA_EXAMPLE_SERVER)) {
            err = string_format("invalid arguments in model preset '%s'", name.c_str());
            return false;
        }
    } catch (const std::exception & e) {
        err = e.what();
        return false;
    }

    server_params_adjust(params);
    return true;
}
