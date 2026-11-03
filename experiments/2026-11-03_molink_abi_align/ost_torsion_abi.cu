/*
 * ost_torsion_abi.cu — the MOLINK ABI 0.1 layer (molink/sdk/include/molink/abi.h) around the torsion-umbrella
 * compute core (../2026-11-02_molink_abi_torsion/torsion_umbrella.cu, ost_torsion_umbrella_enqueue), aligned with
 * MOLINK's generic loader MOLINKForce("abi.module") (molink/docs/ABI_MODULE_LOADER_DESIGN.md §2.3, §2.4, §3).
 * openmm-ES side, experiment, 2026-11-03 (user: "可以"). The 2026-11-02 layer stays untouched next to the core.
 *
 * Create JSON (§2.4, assembled by the runtime; keys read here, the rest ignored):
 *   "molink_abi_module": 1           format version of this JSON; anything else is refused
 *   "n_atoms": N                     torsion atoms are range-checked at create; 'positions' must hold exactly N atoms
 *   "globals": ["kappa_phi", ...]    the Context parameter names in buffer order: 2 n_cv slots [kappa_0.., at_0..]
 *   "per_particle": []               must be empty or absent (this module has no per-particle parameters)
 *   "config": {"torsions": [[a, b, c, d], ...]}   the instance configuration (setModuleConfig), 1..16 torsions
 * Buffers (standard table §2.3; rule B1: bound before every enqueue, consumed by it, never cached):
 *   positions  read   device  float[3N]       nm, system order, unwrapped
 *   forces     write  device  float[3N]       kJ/mol/nm, all 3N written every call (zero outside the CV atoms)
 *   energy     write  device  double[1]      kJ/mol
 *   globals    read   host    double[2 n_cv] read at enqueue and passed to the kernel by value (no copy to the device)
 *   cv_values  write  device  double[n_cv]   optional, not in the standard table (the runtime never sends it)
 *   box, particle_params, anything else: ignored
 * A failed create has no module to carry last_error, so its reason is kept per thread and exported as molink's optional
 * molink_module_create_error() (NULL when the last create succeeded; design §2.5) and as ost_torsion_create_error()
 * ("" instead of NULL; the name used before molink fixed the convention).
 * Everything is enqueued on the caller's stream (wait events honoured); enqueue never synchronizes the host.
 * A CUDA graph that captures enqueue freezes the globals at capture time (manifest: cuda_graph_invalidation).
 */
#include "molink/abi.h"

#include <cuda_runtime.h>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

extern "C" int ost_torsion_umbrella_enqueue(const float* pos, int n_atoms, const int* atoms_host, int n_cv,
                                            const double* globals_host, float* forces, double* energy,
                                            double* cv_out, void* stream);

namespace {

const char* kSlotPositions = "positions";
const char* kSlotForces = "forces";
const char* kSlotEnergy = "energy";
const char* kSlotGlobals = "globals";
const char* kSlotCV = "cv_values";
const int kMaxCV = 16;   // = OST_MAX_CV in torsion_umbrella.cu
const long kFormat = 1;  // "molink_abi_module"

thread_local std::string g_create_error;

struct Slot {
    void* ptr = nullptr;
    size_t nbytes = 0;
};

struct TorsionModule {
    std::mutex mu;
    int n_atoms = 0;
    std::vector<int> atoms;               // 4 n_cv system indices
    std::vector<std::string> global_names;
    std::string describe_json;
    std::string last_error;
    bool bound = false;
    Slot pos, forces, energy, globals, cv;
};

TorsionModule* as_state(const molink_module* m) {
    return reinterpret_cast<TorsionModule*>(const_cast<molink_module*>(m));
}

size_t skip_space(const std::string& s, size_t p) {
    while (p < s.size() && std::isspace(static_cast<unsigned char>(s[p]))) ++p;
    return p;
}

// Position just after the ':' of the member "key" (a quoted key followed by ':'), or npos.
size_t find_key(const std::string& s, const char* key) {
    const std::string k = std::string("\"") + key + "\"";
    for (size_t p = s.find(k); p != std::string::npos; p = s.find(k, p + 1)) {
        const size_t q = skip_space(s, p + k.size());
        if (q < s.size() && s[q] == ':') return q + 1;
    }
    return std::string::npos;
}

// The bracketed ('[' ... ']') or braced ('{' ... '}') value starting at p, nested and quoted text respected, or "".
std::string enclosed(const std::string& s, size_t p, char open, char close) {
    p = skip_space(s, p);
    if (p >= s.size() || s[p] != open) return "";
    int depth = 0;
    bool in_string = false;
    for (size_t q = p; q < s.size(); ++q) {
        const char c = s[q];
        if (in_string) {
            if (c == '\\') ++q;
            else if (c == '"') in_string = false;
        } else if (c == '"') {
            in_string = true;
        } else if (c == open) {
            ++depth;
        } else if (c == close && --depth == 0) {
            return s.substr(p, q - p + 1);
        }
    }
    return "";
}

// Integer value of the member "key", or false.
bool integer_member(const std::string& s, const char* key, long& v) {
    const size_t p = find_key(s, key);
    if (p == std::string::npos) return false;
    const size_t q = skip_space(s, p);
    char* end = nullptr;
    v = std::strtol(s.c_str() + q, &end, 10);
    return end != s.c_str() + q;
}

// The quoted names in a bracketed list.
std::string string_list(const std::string& list, std::vector<std::string>& names) {
    for (size_t i = 0; i < list.size(); ++i) {
        if (list[i] != '"') continue;
        const size_t e = list.find('"', i + 1);
        if (e == std::string::npos) return "unterminated name";
        names.push_back(list.substr(i + 1, e - i - 1));
        i = e;
    }
    return "";
}

// Reads the §2.4 create JSON; returns "" on success, else the reason.
std::string parse_create(const std::string& json, int& n_atoms, std::vector<int>& atoms,
                         std::vector<std::string>& names) {
    // "config" is the user's object: take it out first so its contents cannot shadow the runtime's top-level keys.
    size_t p = find_key(json, "config");
    if (p == std::string::npos) return "create JSON has no \"config\" (setModuleConfig)";
    const std::string config = enclosed(json, p, '{', '}');
    if (config.empty()) return "\"config\" is not a JSON object";
    std::string top = json;
    top.replace(json.find(config, p), config.size(), "{}");

    long v = 0;
    if (!integer_member(top, "molink_abi_module", v) || v != kFormat)
        return "\"molink_abi_module\" must be " + std::to_string(kFormat) + " (create JSON format, design §2.4)";
    if (!integer_member(top, "n_atoms", v) || v < 1) return "create JSON needs \"n_atoms\" >= 1";
    n_atoms = static_cast<int>(v);

    p = find_key(config, "torsions");
    if (p == std::string::npos) return "config has no \"torsions\"";
    const std::string t = enclosed(config, p, '[', ']');
    if (t.empty()) return "config \"torsions\" is not a list";
    for (size_t i = 0; i < t.size();) {
        if (std::isdigit(static_cast<unsigned char>(t[i])) || t[i] == '-') {
            char* end = nullptr;
            const long a = std::strtol(t.c_str() + i, &end, 10);
            if (a < 0) return "config \"torsions\" holds a negative atom index";
            if (a >= n_atoms)
                return "torsion atom " + std::to_string(a) + " >= n_atoms " + std::to_string(n_atoms);
            atoms.push_back(static_cast<int>(a));
            i = static_cast<size_t>(end - t.c_str());
        } else if (std::isalpha(static_cast<unsigned char>(t[i])) || t[i] == '.' || t[i] == '"') {
            return "config \"torsions\" must hold integers only";
        } else {
            ++i;
        }
    }
    if (atoms.empty() || atoms.size() % 4 != 0 || static_cast<int>(atoms.size() / 4) > kMaxCV)
        return "config \"torsions\" must hold 1.." + std::to_string(kMaxCV) + " groups of 4 atom indices";

    p = find_key(top, "globals");
    if (p == std::string::npos) return "create JSON has no \"globals\"";
    const std::string g = enclosed(top, p, '[', ']');
    if (g.empty()) return "\"globals\" is not a list";
    std::string problem = string_list(g, names);
    if (!problem.empty()) return "\"globals\": " + problem;
    if (names.size() != 2 * (atoms.size() / 4))
        return "\"globals\" must name 2 parameters per torsion (kappa_0.., at_0..): " +
               std::to_string(2 * (atoms.size() / 4)) + " expected, got " + std::to_string(names.size());

    p = find_key(top, "per_particle");
    if (p != std::string::npos) {
        std::vector<std::string> pp;
        const std::string l = enclosed(top, p, '[', ']');
        if (l.empty()) return "\"per_particle\" is not a list";
        string_list(l, pp);
        if (!pp.empty()) return "this module takes no per-particle parameters, got " + std::to_string(pp.size());
    }
    return "";
}

void clear_binding(TorsionModule* s) {
    s->bound = false;
    s->pos = s->forces = s->energy = s->globals = s->cv = Slot{};
}

const char* slot_problem(const molink_buffer_slot& slot, molink_location loc, bool need_read, bool need_write) {
    if (slot.location != loc) return loc == MOLINK_LOC_HOST ? "must be host memory" : "must be device memory";
    if (slot.ptr == nullptr) return "has a null pointer";
    const bool can_read = slot.access == MOLINK_ACCESS_READ || slot.access == MOLINK_ACCESS_READWRITE;
    const bool can_write = slot.access == MOLINK_ACCESS_WRITE || slot.access == MOLINK_ACCESS_READWRITE;
    if (need_read && !can_read) return "is not readable";
    if (need_write && !can_write) return "is not writable";
    return nullptr;
}

} // namespace

extern "C" {

const char* ost_torsion_create_error(void) {
    return g_create_error.c_str();
}

// molink's optional symbol (ABI_MODULE_LOADER_DESIGN.md §2.5): the reason of this thread's last failed create, or NULL.
const char* molink_module_create_error(void) {
    return g_create_error.empty() ? nullptr : g_create_error.c_str();
}

molink_status molink_module_create(const molink_manifest_desc* desc, molink_module** out) {
    g_create_error.clear();
    if (!desc || !out || !desc->manifest_json) {
        g_create_error = "null argument";
        return MOLINK_ERR_INVALID_ARG;
    }
    if (desc->abi_version != MOLINK_ABI_VERSION) {
        g_create_error = "ABI version mismatch";
        return MOLINK_ERR_INVALID_ARG;
    }
    if (desc->variant_id && std::strcmp(desc->variant_id, "native_cuda") != 0) {
        g_create_error = std::string("only variant 'native_cuda' is built, not '") + desc->variant_id + "'";
        return MOLINK_ERR_UNSUPPORTED;
    }
    auto* s = new TorsionModule();
    const std::string json(desc->manifest_json, desc->manifest_len ? desc->manifest_len : std::strlen(desc->manifest_json));
    const std::string problem = parse_create(json, s->n_atoms, s->atoms, s->global_names);
    if (!problem.empty()) {
        g_create_error = problem;
        delete s;
        return MOLINK_ERR_INVALID_ARG;
    }
    std::string g;
    for (size_t i = 0; i < s->global_names.size(); ++i) g += (i ? ",\"" : "\"") + s->global_names[i] + "\"";
    s->describe_json = "{\"name\":\"ost_torsion_umbrella\",\"version\":\"0.2.0\",\"variant\":\"native_cuda\","
                       "\"abi\":\"0.1\",\"n_atoms\":" + std::to_string(s->n_atoms) + ",\"n_cv\":" +
                       std::to_string(s->atoms.size() / 4) + ",\"globals\":[" + g + "]}";
    *out = reinterpret_cast<molink_module*>(s);
    return MOLINK_OK;
}

molink_status molink_module_destroy(molink_module* m) {
    auto* s = as_state(m);
    if (!s) return MOLINK_ERR_INVALID_ARG;
    delete s;                            // no module-owned device memory
    return MOLINK_OK;
}

const char* molink_module_describe(const molink_module* m) {
    return m ? as_state(m)->describe_json.c_str() : "";
}

molink_status molink_module_bind_buffers(molink_module* m, const molink_buffer_map* map) {
    auto* s = as_state(m);
    if (!s) return MOLINK_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(s->mu);
    clear_binding(s);                    // a failed bind leaves no usable binding
    if (!map || (!map->slots && map->n_slots > 0)) {
        s->last_error = "buffer map is null";
        return MOLINK_ERR_INVALID_ARG;
    }
    const size_t n_cv = s->atoms.size() / 4;
    for (size_t i = 0; i < map->n_slots; ++i) {
        const auto& slot = map->slots[i];
        if (!slot.name) {
            s->last_error = "buffer slot without a name";
            return MOLINK_ERR_INVALID_ARG;
        }
        const std::string name(slot.name);
        Slot* view = nullptr;
        const char* problem = nullptr;
        if (name == kSlotPositions) {
            view = &s->pos;
            problem = slot_problem(slot, MOLINK_LOC_DEVICE, true, false);
        } else if (name == kSlotForces) {
            view = &s->forces;
            problem = slot_problem(slot, MOLINK_LOC_DEVICE, false, true);
        } else if (name == kSlotEnergy) {
            view = &s->energy;
            problem = slot_problem(slot, MOLINK_LOC_DEVICE, false, true);
        } else if (name == kSlotGlobals) {
            view = &s->globals;
            problem = slot_problem(slot, MOLINK_LOC_HOST, true, false);
        } else if (name == kSlotCV) {
            view = &s->cv;
            problem = slot_problem(slot, MOLINK_LOC_DEVICE, false, true);
        } else {
            continue;                    // box, particle_params, ...: not used here
        }
        if (problem) {
            s->last_error = "buffer slot '" + name + "' " + problem;
            clear_binding(s);
            return MOLINK_ERR_INVALID_ARG;
        }
        view->ptr = slot.ptr;
        view->nbytes = slot.nbytes;
    }
    if (!s->pos.ptr || !s->forces.ptr || !s->energy.ptr || !s->globals.ptr) {
        s->last_error = "buffer map incomplete: positions, forces, energy and globals are required";
        clear_binding(s);
        return MOLINK_ERR_INVALID_ARG;
    }
    const size_t xyz = 3 * sizeof(float) * static_cast<size_t>(s->n_atoms);
    std::string bad;
    if (s->pos.nbytes != xyz)
        bad = "'positions' nbytes " + std::to_string(s->pos.nbytes) + " != 3 * sizeof(float) * n_atoms = " +
              std::to_string(xyz);
    else if (s->forces.nbytes != xyz) bad = "'forces' nbytes " + std::to_string(s->forces.nbytes) + " != positions";
    else if (s->energy.nbytes != sizeof(double)) bad = "'energy' nbytes must be sizeof(double)";
    else if (s->globals.nbytes != 2 * n_cv * sizeof(double))
        bad = "'globals' nbytes " + std::to_string(s->globals.nbytes) + " != 2 * n_cv * sizeof(double) = " +
              std::to_string(2 * n_cv * sizeof(double));
    else if (s->cv.ptr && s->cv.nbytes != n_cv * sizeof(double)) bad = "'cv_values' nbytes must be n_cv * sizeof(double)";
    if (!bad.empty()) {
        s->last_error = "buffer slot " + bad;
        clear_binding(s);
        return MOLINK_ERR_INVALID_ARG;
    }
    s->bound = true;
    s->last_error.clear();
    return MOLINK_OK;
}

molink_status molink_module_select_variant(molink_module* m, const char* variant_id) {
    auto* s = as_state(m);
    if (!s || !variant_id) return MOLINK_ERR_INVALID_ARG;
    if (std::strcmp(variant_id, "native_cuda") != 0) {
        s->last_error = "only variant 'native_cuda' is built";
        return MOLINK_ERR_UNSUPPORTED;
    }
    return MOLINK_OK;
}

molink_status molink_module_enqueue(molink_module* m, molink_stream stream, const molink_event* wait, size_t n_wait,
                                    molink_event* signal) {
    auto* s = as_state(m);
    if (!s) return MOLINK_ERR_INVALID_ARG;
    (void)signal;                        // abi.h: the runtime records `signal` after the call
    std::lock_guard<std::mutex> lk(s->mu);
    if (!s->bound) {
        s->last_error = "no active binding: call bind_buffers before every enqueue (rule B1)";
        return MOLINK_ERR_CONTRACT;
    }
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    molink_status status = MOLINK_OK;
    if (n_wait > 0 && !wait) {
        s->last_error = "wait list is null";
        status = MOLINK_ERR_INVALID_ARG;
    }
    for (size_t i = 0; status == MOLINK_OK && i < n_wait; ++i) {
        const cudaError_t err = cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(wait[i]), 0);
        if (err != cudaSuccess) {
            s->last_error = std::string("cudaStreamWaitEvent: ") + cudaGetErrorString(err);
            status = MOLINK_ERR_DEVICE;
        }
    }
    if (status == MOLINK_OK) {
        const int rc = ost_torsion_umbrella_enqueue(static_cast<const float*>(s->pos.ptr), s->n_atoms, s->atoms.data(),
                                                    static_cast<int>(s->atoms.size() / 4),
                                                    static_cast<const double*>(s->globals.ptr),
                                                    static_cast<float*>(s->forces.ptr), static_cast<double*>(s->energy.ptr),
                                                    static_cast<double*>(s->cv.ptr), cs);
        if (rc != 0) {
            s->last_error = rc < 0 ? "invalid arguments to the compute core"
                                   : std::string("CUDA: ") + cudaGetErrorString(static_cast<cudaError_t>(rc));
            status = rc < 0 ? MOLINK_ERR_INVALID_ARG : MOLINK_ERR_DEVICE;
        }
    }
    clear_binding(s);                    // rule B1: consumed whether or not the call succeeded
    return status;
}

molink_status molink_module_validate(molink_module* m, const molink_reference* ref, molink_report** out) {
    (void)m; (void)ref; (void)out;
    return MOLINK_ERR_UNSUPPORTED;       // as Tool S; parity is checked outside (abi_smoke.py, e2e_openmm.py)
}

molink_status molink_report_free(molink_report* r) {
    (void)r;
    return MOLINK_OK;
}

const char* molink_module_last_error(const molink_module* m) {
    return m ? as_state(m)->last_error.c_str() : "null module";
}

} // extern "C"
