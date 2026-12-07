// model presets of the in-process multi-model server
//
// the presets are enumerated the same way as in router mode (see server-models.cpp):
// models from --models-dir and from the cached HF downloads, the sections of --models-preset
// (its [*] section is the global preset), then the CLI args are applied on top of every preset

#pragma once

#include "common.h"
#include "preset.h"

#include <map>
#include <string>

struct server_model_presets {
    common_presets presets;                     // name -> preset (model section merged with the [*] section)
    std::map<std::string, std::string> sources; // name -> source ("models_dir", "preset", "cache")
    common_preset base_preset;                  // the CLI args, with the server-level args removed

    // a model is selected with -m / --hf-repo / --alias (it must match one of the presets)
    bool model_requested = false;

    // name of the model selected with -m if it matches a preset, empty otherwise
    // (an --alias match is resolved later, once the aliases of the presets are known)
    std::string default_name;
};

// enumerate the model presets, throws std::runtime_error on error
server_model_presets server_models_load_presets(const common_params & params, int argc, char ** argv);

// parse the per-model params: the model preset is merged with the CLI args, converted back to
// CLI arguments and parsed again (same as what the router mode passes to the child processes)
// returns false and sets err if the preset is not valid
bool server_models_parse_params(const server_model_presets & all, const std::string & name, common_params & params, std::string & err);
