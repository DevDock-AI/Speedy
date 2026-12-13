// The one-engine `strata` (engines/one): one executable holding every engine of this commit - the Qwen3.8-Flash-Next
// build (flash_next, also the qwen35moe family), the Qwen4-35B-A3B build (qwen4_35b), Inkling 2 Mini (inkling) and
// DeepSeek-V4.1-Flash (dsv41) and GLM-5.3-Flash (glm53, Project Maya's GLM engine: engines/glm53) -
// each linked in as a part compiled exactly like its own executable (cmake/one_engine_part.cmake).  This main only
// chooses the part, from the model file's header (include/strata/program/engine_pick.hpp), before any engine state or
// GPU call exists, and hands it the unchanged command line.
//
//   strata-inkling ...          (a link or copy named strata-inkling*) -> inkling, as the serve layer expects
//   --engine NAME / STRATA_ENGINE=NAME  -> that part (flash_next | qwen4_35b | inkling | dsv41 | glm53); --engine is removed from argv
//   --engines                   -> lists the parts and exits
//   --which-engine              -> prints the part the command line would run (and the header it read) and exits
//   --glm-pack DIR              -> glm53 (only the GLM engine has that flag)
//   otherwise                   -> the part for the --native / --model file (else a DeepSeek-V4.1 --pack directory); no model -> flash_next (the default
//                                  engine, as the plain `strata` was: --help, --version, --families stay its own)
#include "strata/program/engine_pick.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

extern "C" int strata_entry_flash_next(int argc, char** argv);
extern "C" int strata_entry_qwen4_35b(int argc, char** argv);
extern "C" int strata_entry_inkling(int argc, char** argv);
extern "C" int strata_entry_dsv41(int argc, char** argv);
extern "C" int strata_entry_glm53(int argc, char** argv);

// The glm53 part's static initializers (engines/one: final_link.py --lazy-init) are not in .init_array: they run here,
// only when glm53 is picked, so no other engine's process registers its CUDA modules (which CUDA_MODULE_LOADING=EAGER,
// set by the Qwen parts, would load into every GPU context) or runs its static objects.  The linker gives the bounds.
using StrataInitFn = void (*)(int, char**, char**);
extern "C" StrataInitFn __start_strata_lazy_init_glm53[] __attribute__((weak, visibility("hidden")));
extern "C" StrataInitFn __stop_strata_lazy_init_glm53[] __attribute__((weak, visibility("hidden")));
extern "C" char** environ;
static void run_lazy_init_glm53(int argc, char** argv) {
    for (StrataInitFn* f = __start_strata_lazy_init_glm53; f && f != __stop_strata_lazy_init_glm53; ++f)
        if (*f) (*f)(argc, argv, environ);
}

#ifndef STRATA_ONE_REVISION
#define STRATA_ONE_REVISION "unknown"
#endif

using strata::program::EnginePart;

static std::string base_name(const char* p) {
    std::string s = p ? p : "";
    const size_t k = s.find_last_of("/\\");
    return k == std::string::npos ? s : s.substr(k + 1);
}

int main(int argc, char** argv) {
    std::vector<char*> args(argv, argv + argc);
    bool forced = false, which = false;
    EnginePart part = EnginePart::FlashNext;
    std::string why = "default engine (no model on the command line)";
    if (base_name(argv[0]).rfind("strata-inkling", 0) == 0) { part = EnginePart::Inkling; forced = true; why = "program name"; }
    if (const char* e = std::getenv("STRATA_ENGINE"); e && *e && !forced) {
        if (!strata::program::engine_part_from_name(e, part)) {
            std::fprintf(stderr, "STRATA_ENGINE=%s: not an engine of this build (flash_next, qwen4_35b, inkling, dsv41, glm53)\n", e);
            return 2;
        }
        forced = true;
        why = "STRATA_ENGINE";
    }
    for (size_t i = 1; i < args.size();) {
        if (std::strcmp(args[i], "--engines") == 0) {
            std::printf("strata (one engine, %s): flash_next (Qwen3.8-Flash-Next shape, also qwen35moe), qwen4_35b (Qwen4-35B-A3B), "
                        "inkling (Inkling 2 Mini), dsv41 (DeepSeek-V4.1-Flash), glm53 (GLM-5.3-Flash)\n", STRATA_ONE_REVISION);
            return 0;
        }
        if (std::strcmp(args[i], "--which-engine") == 0) { which = true; args.erase(args.begin() + (long) i); continue; }
        if (std::strcmp(args[i], "--engine") == 0) {
            if (i + 1 >= args.size() || !strata::program::engine_part_from_name(args[i + 1], part)) {
                std::fprintf(stderr, "--engine needs one of flash_next, qwen4_35b, inkling, dsv41, glm53\n");
                return 2;
            }
            forced = true;
            why = "--engine";
            args.erase(args.begin() + (long) i, args.begin() + (long) i + 2);
            continue;
        }
        ++i;
    }
    strata::program::ModelHeader h;
    if (!forced) {
        bool found = false;
        // --glm-pack DIR: only the GLM engine (glm53) has this flag, so it decides before any model file
        for (size_t i = 1; i < args.size(); ++i) {
            if (std::strcmp(args[i], "--glm-pack") != 0) continue;
            part = EnginePart::Glm53;
            why = "--glm-pack";
            found = true;
            break;
        }
        for (size_t i = 1; !found && i + 1 < args.size(); ++i) {
            if (std::strcmp(args[i], "--native") != 0 && std::strcmp(args[i], "--model") != 0) continue;
            h = strata::program::read_model_header(args[i + 1]);
            part = strata::program::pick_engine_part(h);
            why = std::string("model header of ") + args[i + 1];
            found = true;
            break;
        }
        // no model file: a --pack directory decides only when it is a DeepSeek-V4.1 pack (ds4.txt); the Qwen engines'
        // own --pack (beside --native) never gets here, and any other pack keeps the default engine
        for (size_t i = 1; !found && i + 1 < args.size(); ++i) {
            if (std::strcmp(args[i], "--pack") != 0) continue;
            const strata::program::ModelHeader ph = strata::program::read_model_header(args[i + 1]);
            if (ph.kind != strata::program::ModelFileKind::Ds4Pack) continue;
            h = ph;
            part = strata::program::pick_engine_part(h);
            why = std::string("DeepSeek-V4.1 pack ") + args[i + 1];
            found = true;
        }
    }
    if (which) {
        std::printf("%s\t(%s; kind=%d arch=%s n_embd=%lld n_expert=%lld n_layers=%lld)\n", strata::program::engine_part_name(part),
                    why.c_str(), (int) h.kind, h.arch.c_str(), (long long) h.n_embd, (long long) h.n_expert, (long long) h.n_layers);
        return 0;
    }
    if (const char* v = std::getenv("STRATA_ONE_VERBOSE"); v && *v == '1')
        std::fprintf(stderr, "[strata] engine %s (%s)\n", strata::program::engine_part_name(part), why.c_str());
    args.push_back(nullptr);
    const int n = (int) args.size() - 1;
    switch (part) {
    case EnginePart::Qwen4_35B: return strata_entry_qwen4_35b(n, args.data());
    case EnginePart::Inkling: return strata_entry_inkling(n, args.data());
    case EnginePart::Dsv41: return strata_entry_dsv41(n, args.data());
    case EnginePart::Glm53: run_lazy_init_glm53(n, args.data()); return strata_entry_glm53(n, args.data());
    default: return strata_entry_flash_next(n, args.data());
    }
}
