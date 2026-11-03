/*
 * ost_torsion_abi.cu — the MOLINK ABI 0.1 layer (molink/sdk/include/molink/abi.h) around the torsion-umbrella
 * compute core (torsion_umbrella.cu, ost_torsion_umbrella_enqueue). openmm-ES side, experiment, 2026-11-02
 * (user: "abi.h 外层 写一些").
 *
 * PROVISIONAL: MOLINK's generic manifest-driven C-ABI loader is not designed yet (molink-ab 2026-11-02), so the buffer
 * names and the two manifest keys below are this module's own choice, kept in one place (kSlot* and parse_config)
 * to be aligned with the loader later. Structure and checks follow molink's Tool S example (tool_s_cuda.cu).
 *
 * Buffers (rule B1: bound before every enqueue, consumed by it, never cached):
 *   positions  read   device  float[3N]       nm, system order, unwrapped (as MOLINK's C-ABI backend gathers them)
 *   forces     write  device  float[3N]       kJ/mol/nm, overwritten (zero outside the CV atoms)
 *   energy     write  device  double[1]      kJ/mol
 *   globals    read   host    double[2 n_cv] [kappa_0 .. kappa_{n-1}, at_0 .. at_{n-1}] (kJ/mol/rad^2, rad), read at
 *                                            enqueue and passed to the kernel by value (MERGE_KOKKOS_PLAN.md §3.8)
 *   cv_values  write  device  double[n_cv]   optional: the torsion values (rad)
 * Manifest JSON keys read by create (the rest is the runtime's business):
 *   "torsions": [[a, b, c, d], ...]  system atom indices, 1..16 torsions
 *   "globals":  ["kappa_phi", ...]   2 n_cv slot names, only counted and echoed by describe (order = buffer order)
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

struct Slot {
    void* ptr = nullptr;
    size_t nbytes = 0;
};

struct TorsionModule {
    std::mutex mu;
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

// Position just after the value start of "key" in a JSON text, or npos.
size_t find_key(const std::string& s, const char* key) {
    const std::string k = std::string("\"") + key + "\"";
    size_t p = s.find(k);
    if (p == std::string::npos) return p;
    p = s.find(':', p + k.size());
    return p == std::string::npos ? p : p + 1;
}

// The bracketed value starting at p (nested brackets allowed), or "" if malformed.
std::string bracketed(const std::string& s, size_t p) {
    while (p < s.size() && std::isspace(static_cast<unsigned char>(s[p]))) ++p;
    if (p >= s.size() || s[p] != '[') return "";
    int depth = 0;
    for (size_t q = p; q < s.size(); ++q) {
        if (s[q] == '[') ++depth;
        if (s[q] == ']' && --depth == 0) return s.substr(p, q - p + 1);
    }
    return "";
}

// Reads "torsions" and "globals"; returns "" on success, else the reason.
std::string parse_config(const std::string& json, std::vector<int>& atoms, std::vector<std::string>& names) {
    size_t p = find_key(json, "torsions");
    if (p == std::string::npos) return "manifest has no \"torsions\"";
    const std::string t = bracketed(json, p);
    if (t.empty()) return "\"torsions\" is not a bracketed list";
    for (size_t i = 0; i < t.size();) {
        if (std::isdigit(static_cast<unsigned char>(t[i])) || t[i] == '-') {
            char* end = nullptr;
            const long v = std::strtol(t.c_str() + i, &end, 10);
            if (v < 0) return "\"torsions\" holds a negative atom index";
            atoms.push_back(static_cast<int>(v));
            i = static_cast<size_t>(end - t.c_str());
        } else if (std::isalpha(static_cast<unsigned char>(t[i])) || t[i] == '.' || t[i] == '"') {
            return "\"torsions\" must hold integers only";
        } else {
            ++i;
        }
    }
    if (atoms.empty() || atoms.size() % 4 != 0 || static_cast<int>(atoms.size() / 4) > kMaxCV)
        return "\"torsions\" must hold 1.." + std::to_string(kMaxCV) + " groups of 4 atom indices";
    p = find_key(json, "globals");
    if (p == std::string::npos) return "manifest has no \"globals\"";
    const std::string g = bracketed(json, p);
    if (g.empty()) return "\"globals\" is not a bracketed list";
    for (size_t i = 0; i < g.size(); ++i) {
        if (g[i] != '"') continue;
        const size_t e = g.find('"', i + 1);
        if (e == std::string::npos) return "\"globals\" has an unterminated name";
        names.push_back(g.substr(i + 1, e - i - 1));
        i = e;
    }
    if (names.size() != 2 * (atoms.size() / 4))
        return "\"globals\" must name 2 slots per torsion (kappa_0.., at_0..), got " + std::to_string(names.size());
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

molink_status molink_module_create(const molink_manifest_desc* desc, molink_module** out) {
    if (!desc || !out || desc->abi_version != MOLINK_ABI_VERSION || !desc->manifest_json) return MOLINK_ERR_INVALID_ARG;
    if (desc->variant_id && std::strcmp(desc->variant_id, "native_cuda") != 0) return MOLINK_ERR_UNSUPPORTED;
    auto* s = new TorsionModule();
    const std::string json(desc->manifest_json, desc->manifest_len ? desc->manifest_len : std::strlen(desc->manifest_json));
    const std::string problem = parse_config(json, s->atoms, s->global_names);
    if (!problem.empty()) {
        delete s;
        return MOLINK_ERR_INVALID_ARG;   // no module to carry last_error yet
    }
    std::string g;
    for (size_t i = 0; i < s->global_names.size(); ++i) g += (i ? ",\"" : "\"") + s->global_names[i] + "\"";
    s->describe_json = "{\"name\":\"ost_torsion_umbrella\",\"variant\":\"native_cuda\",\"abi\":\"0.1\",\"n_cv\":" +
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
            continue;                    // other buffers the runtime binds (box, ...) are not used here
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
    if (s->pos.nbytes == 0 || s->pos.nbytes % (3 * sizeof(float)) != 0) {
        s->last_error = "buffer slot 'positions' nbytes must be a positive multiple of 3 * sizeof(float)";
        clear_binding(s);
        return MOLINK_ERR_INVALID_ARG;
    }
    const size_t n_atoms = s->pos.nbytes / (3 * sizeof(float));
    std::string bad;
    if (s->forces.nbytes != s->pos.nbytes) bad = "'forces' nbytes " + std::to_string(s->forces.nbytes) + " != positions";
    else if (s->energy.nbytes != sizeof(double)) bad = "'energy' nbytes must be sizeof(double)";
    else if (s->globals.nbytes != 2 * n_cv * sizeof(double))
        bad = "'globals' nbytes " + std::to_string(s->globals.nbytes) + " != 2 * n_cv * sizeof(double) = " +
              std::to_string(2 * n_cv * sizeof(double));
    else if (s->cv.ptr && s->cv.nbytes != n_cv * sizeof(double)) bad = "'cv_values' nbytes must be n_cv * sizeof(double)";
    for (int a : s->atoms)
        if (bad.empty() && static_cast<size_t>(a) >= n_atoms)
            bad = "torsion atom " + std::to_string(a) + " >= " + std::to_string(n_atoms) + " atoms in 'positions'";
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
        const int n_atoms = static_cast<int>(s->pos.nbytes / (3 * sizeof(float)));
        const int rc = ost_torsion_umbrella_enqueue(static_cast<const float*>(s->pos.ptr), n_atoms, s->atoms.data(),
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
    return MOLINK_ERR_UNSUPPORTED;       // as Tool S; parity is checked outside (abi_smoke.py, parity.py)
}

molink_status molink_report_free(molink_report* r) {
    (void)r;
    return MOLINK_OK;
}

const char* molink_module_last_error(const molink_module* m) {
    return m ? as_state(m)->last_error.c_str() : "null module";
}

} // extern "C"
