// The one-engine `speedy` (engines/one): one executable holding every engine of this commit - the Qwen3.8-Flash-Next
// build (flash_next, also the qwen35moe family), the Qwen4-35B-A3B build (qwen4_35b), Inkling 2 Mini (inkling) and
// DeepSeek-V4.1-Flash (dsv41) and GLM-5.3-Flash (glm53, Project Maya's GLM engine: engines/glm53) and Mistral 5 Nano (mistral5: engines/mistral5) -
// each linked in as a part compiled exactly like its own executable (cmake/one_engine_part.cmake).  This main only
// chooses the part, from the model file's header (src/fastcore/include/speedy/fastcore/engine_pick.hpp), before any engine state or
// GPU call exists, and hands it the unchanged command line.
//
//   speedy-inkling ...          (a link or copy named speedy-inkling*) -> inkling, as the serve layer expects
//   --engine NAME / SPEEDY_ENGINE=NAME  -> that part (flash_next | qwen4_35b | inkling | dsv41 | glm53 | mistral5 | mistral5_nc | muse | fastcore); --engine is removed from argv
//   --engines                   -> lists the parts and exits
//   --plan, --pc-info           -> what a new engine would do on this PC (plan_answer below)
//   --which-engine              -> prints the part the command line would run (and the header it read) and exits
//   --glm-pack DIR              -> glm53 (only the GLM engine has that flag)
//   otherwise                   -> the part for the --native / --model file (else a DeepSeek-V4.1 --pack directory); no model -> flash_next (the default
//                                  engine, as the plain `speedy` was: --help, --version, --families stay its own)
#include "speedy/fastcore/pick_model.hpp"
#include "speedy/fastcore/engine_pick.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

extern "C" int speedy_entry_flash_next(int argc, char** argv);
extern "C" int speedy_entry_qwen4_35b(int argc, char** argv);
extern "C" int speedy_entry_inkling(int argc, char** argv);
extern "C" int speedy_entry_dsv41(int argc, char** argv);
extern "C" int speedy_entry_glm53(int argc, char** argv);
extern "C" int speedy_entry_mistral5(int argc, char** argv);
#ifndef SPEEDY_ONE_NO_NEW_PARTS
extern "C" int speedy_entry_mistral5_fast(int argc, char** argv);   // two cards; starts the program again with SPEEDY_ENGINE=mistral5_nc where it cannot run
extern "C" int speedy_entry_muse(int argc, char** argv);   // Muse Glimmer 1.5 on two cards: only when named
extern "C" int speedy_entry_fastcore(int argc, char** argv);   // the fast core (src/fastcore), a part per model: only when named
extern "C" int speedy_entry_fastcore_flash_next(int argc, char** argv);
#endif

// Every part's static initializers (engines/one: final_link.py --lazy-init) are not in .init_array: they run here, for the
// picked part alone.  So no process registers another engine's CUDA modules (which CUDA_MODULE_LOADING=EAGER, set by the
// engines, would load into every GPU context: 0.2 GB a card) or runs its static objects.  The linker gives the bounds.
using SpeedyInitFn = void (*)(int, char**, char**);
#define SPEEDY_LAZY_PART(p)                                                                                   \
    extern "C" SpeedyInitFn __start_speedy_lazy_init_##p[] __attribute__((weak, visibility("hidden")));       \
    extern "C" SpeedyInitFn __stop_speedy_lazy_init_##p[] __attribute__((weak, visibility("hidden")));
SPEEDY_LAZY_PART(flash_next)
SPEEDY_LAZY_PART(qwen4_35b)
SPEEDY_LAZY_PART(inkling)
SPEEDY_LAZY_PART(dsv41)
SPEEDY_LAZY_PART(glm53)
SPEEDY_LAZY_PART(mistral5)
#ifndef SPEEDY_ONE_NO_NEW_PARTS
SPEEDY_LAZY_PART(mistral5_fast)
SPEEDY_LAZY_PART(muse)
SPEEDY_LAZY_PART(fastcore)
SPEEDY_LAZY_PART(fastcore_flash_next)
#endif
extern "C" char** environ;
static void run_lazy_init(SpeedyInitFn* f, SpeedyInitFn* end, int argc, char** argv) {
    for (; f && f != end; ++f)
        if (*f) (*f)(argc, argv, environ);
}

#define SPEEDY_RUN_PART(p, n, v) (run_lazy_init(__start_speedy_lazy_init_##p, __stop_speedy_lazy_init_##p, n, v), speedy_entry_##p(n, v))

#ifndef SPEEDY_ONE_REVISION
#define SPEEDY_ONE_REVISION "unknown"
#endif

#include "speedy/fastcore/oldnames.hpp"

using speedy::program::EnginePart;

static std::string base_name(const char* p) {
    std::string s = p ? p : "";
    const size_t k = s.find_last_of("/\\");
    return k == std::string::npos ? s : s.substr(k + 1);
}

// `speedy --plan [--json] [--family NAME | --model FILE]`: what a new engine would do on this PC, or on the one of --pc FILE, without a card in use. The part answers
// (src/fastcore/unit/plan_line.hpp has the options); this only finds it. `speedy --pc-info`: the PC as the engines see it.
static bool plan_asked(const std::vector<char*>& args) {
    for (size_t i = 1; i < args.size(); ++i) if (!std::strcmp(args[i], "--plan") || !std::strcmp(args[i], "--pc-info")) return true;
    return false;
}
static int plan_answer(std::vector<char*> args) {
#ifdef SPEEDY_ONE_NO_NEW_PARTS
    (void) args;
    std::fprintf(stderr, "speedy: the new engines need RTX 30 cards or newer; this is the program for RTX 20, which is built without them and has no --plan\n");
    return 2;
#else
    std::string family;
    for (size_t i = 1; i + 1 < args.size(); ++i) {
        if (!std::strcmp(args[i], "--family") || !std::strcmp(args[i], "--engine")) {
            family = args[i + 1];
            args.erase(args.begin() + (long) i, args.begin() + (long) i + 2), --i;
        } else if (family.empty() && (!std::strcmp(args[i], "--model") || !std::strcmp(args[i], "--native"))) {
            const speedy::program::ModelHeader h = speedy::program::read_model_header(args[i + 1]);
            const EnginePart p = speedy::program::pick_engine_part(h);
            if (h.kind == speedy::program::ModelFileKind::Unknown && std::string(args[i + 1]).find("muse") != std::string::npos) family = "muse";      // (a folder)
            else if (h.kind == speedy::program::ModelFileKind::Unknown) { std::fprintf(stderr, "--plan: %s is not a model file it knows; name the family: --family qwen4, qwen38, mistral5 or muse\n", args[i + 1]); return 2; }
            else family = speedy::program::engine_part_name(p);
        }
    }
    EnginePart part = EnginePart::Qwen4_35B;
    if (!family.empty() && family != "fastcore" && !speedy::program::engine_part_from_name(family, part)) part = EnginePart::Inkling;
    args.push_back(nullptr);
    const int n = (int) args.size() - 1;
    switch (part) {
    case EnginePart::Qwen4_35B: return SPEEDY_RUN_PART(fastcore, n, args.data());
    case EnginePart::FlashNext: return SPEEDY_RUN_PART(fastcore_flash_next, n, args.data());
    case EnginePart::Mistral5: return SPEEDY_RUN_PART(mistral5_fast, n, args.data());
    case EnginePart::Muse: return SPEEDY_RUN_PART(muse, n, args.data());
    default: std::fprintf(stderr, "--plan answers for the families qwen4, qwen38, mistral5 and muse, not for %s\n", family.c_str()); return 2;
    }
#endif
}

int main(int argc, char** argv) {
    speedy_adopt_old_names();
    std::vector<char*> args(argv, argv + argc);
    if (plan_asked(args)) return plan_answer(std::move(args));
    bool forced = false, which = false;
    EnginePart part = EnginePart::FlashNext;
    std::string why = "default engine (no model on the command line)";
    if (speedy::platform::new_program_name(base_name(argv[0])).rfind("speedy-inkling", 0) == 0) { part = EnginePart::Inkling; forced = true; why = "program name"; }
    const char* env = std::getenv("SPEEDY_ENGINE");
    const bool again = env && std::strcmp(env, "mistral5_nc") == 0;   // (the fast Mistral part started the program again: its choice, whatever the line says)
    if (const char* e = env; e && *e && !forced) {
        if (!speedy::program::engine_part_from_name(e, part)) {
            std::fprintf(stderr, "SPEEDY_ENGINE=%s: not an engine of this build (flash_next, qwen4_35b, inkling, dsv41, glm53, mistral5, mistral5_nc, muse, fastcore)\n", e);
            return 2;
        }
        forced = true;
        why = "SPEEDY_ENGINE";
    }
    for (size_t i = 1; i < args.size();) {
        if (std::strcmp(args[i], "--engines") == 0) {
            std::printf("speedy (one engine, %s): flash_next (Qwen3.8-Flash-Next shape, also qwen35moe), qwen4_35b (Qwen4-35B-A3B), "
                        "inkling (Inkling 2 Mini), dsv41 (DeepSeek-V4.1-Flash), glm53 (GLM-5.3-Flash), mistral5 (Mistral 5 Nano: a fast engine on two cards, else mistral5_nc)"
#ifndef SPEEDY_ONE_NO_NEW_PARTS
                        ", muse (Muse Glimmer 1.5 on two cards, experimental: only with --engine muse), fastcore (a faster core for Qwen4-35B-A3B and Qwen3.8-Flash-Next, experimental: only with --engine fastcore)"
#endif
                        "\n", SPEEDY_ONE_REVISION);
            std::printf("parts:");   // what is really linked in (the release checks these names)
#define SPEEDY_PART_THERE(p) if (__start_speedy_lazy_init_##p) std::printf(" " #p);
            SPEEDY_PART_THERE(flash_next) SPEEDY_PART_THERE(qwen4_35b) SPEEDY_PART_THERE(inkling) SPEEDY_PART_THERE(dsv41)
            SPEEDY_PART_THERE(glm53) SPEEDY_PART_THERE(mistral5)
#ifndef SPEEDY_ONE_NO_NEW_PARTS
            SPEEDY_PART_THERE(mistral5_fast) SPEEDY_PART_THERE(muse) SPEEDY_PART_THERE(fastcore) SPEEDY_PART_THERE(fastcore_flash_next)
#endif
            std::printf("\n");
#ifndef SPEEDY_ONE_NO_NEW_PARTS
            std::printf("plan: qwen4 qwen38 mistral5 muse\n");      // the families --plan --json answers for (tools/engine_pick.py looks for this line)
#endif
            return 0;
        }
        if (std::strcmp(args[i], "--which-engine") == 0) { which = true; args.erase(args.begin() + (long) i); continue; }
        if (std::strcmp(args[i], "--engine") == 0) {
            if (i + 1 >= args.size() || !speedy::program::engine_part_from_name(args[i + 1], part)) {
                std::fprintf(stderr, "--engine needs one of flash_next, qwen4_35b, inkling, dsv41, glm53, mistral5, mistral5_nc, muse, fastcore\n");
                return 2;
            }
            if (again) part = EnginePart::Mistral5Nc;
            forced = true;
            why = "--engine";
            args.erase(args.begin() + (long) i, args.begin() + (long) i + 2);
            continue;
        }
        ++i;
    }
    speedy::program::ModelHeader h;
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
            h = speedy::program::read_model_header(args[i + 1]);
            part = speedy::program::pick_engine_part(h);
            why = std::string("model header of ") + args[i + 1];
            found = true;
            break;
        }
        // no model file: a --pack directory decides only when it is a DeepSeek-V4.1 pack (ds4.txt); the Qwen engines'
        // own --pack (beside --native) never gets here, and any other pack keeps the default engine
        for (size_t i = 1; !found && i + 1 < args.size(); ++i) {
            if (std::strcmp(args[i], "--pack") != 0) continue;
            const speedy::program::ModelHeader ph = speedy::program::read_model_header(args[i + 1]);
            if (ph.kind != speedy::program::ModelFileKind::Ds4Pack) continue;
            h = ph;
            part = speedy::program::pick_engine_part(h);
            why = std::string("DeepSeek-V4.1 pack ") + args[i + 1];
            found = true;
        }
    }
    if (which) {
        std::printf("%s\t(%s; kind=%d arch=%s n_embd=%lld n_expert=%lld n_layers=%lld)\n", speedy::program::engine_part_name(part),
                    why.c_str(), (int) h.kind, h.arch.c_str(), (long long) h.n_embd, (long long) h.n_expert, (long long) h.n_layers);
        return 0;
    }
    if (const char* v = std::getenv("SPEEDY_ONE_VERBOSE"); v && *v == '1')
        std::fprintf(stderr, "[speedy] engine %s (%s)\n", speedy::program::engine_part_name(part), why.c_str());
    args.push_back(nullptr);
    const int n = (int) args.size() - 1;
    switch (part) {
    case EnginePart::Qwen4_35B: return SPEEDY_RUN_PART(qwen4_35b, n, args.data());
    case EnginePart::Inkling: return SPEEDY_RUN_PART(inkling, n, args.data());
    case EnginePart::Dsv41: return SPEEDY_RUN_PART(dsv41, n, args.data());
    case EnginePart::Glm53: return SPEEDY_RUN_PART(glm53, n, args.data());
#ifdef SPEEDY_ONE_NO_NEW_PARTS
    case EnginePart::Muse:
    case EnginePart::Fastcore:
        std::fprintf(stderr, "speedy: the %s engine needs RTX 30 cards or newer; this is the program for RTX 20, which is built without it\n",
                     speedy::program::engine_part_name(part));
        return 2;
    case EnginePart::Mistral5:
#else
    case EnginePart::Muse: return SPEEDY_RUN_PART(muse, n, args.data());
    case EnginePart::Fastcore:
        if (!std::strcmp(speedy::fastcore::model_asked_for(n, args.data()).name, speedy::fastcore::shape::Qwen38_FlashNext::kName))
            return SPEEDY_RUN_PART(fastcore_flash_next, n, args.data());
        return SPEEDY_RUN_PART(fastcore, n, args.data());
    case EnginePart::Mistral5: {
        bool serve = false;
        for (const char* a : args) serve = serve || (a && std::strcmp(a, "--serve") == 0);
        if (serve) return SPEEDY_RUN_PART(mistral5_fast, n, args.data());
    } [[fallthrough]];
#endif
    case EnginePart::Mistral5Nc: return SPEEDY_RUN_PART(mistral5, n, args.data());
    default: return SPEEDY_RUN_PART(flash_next, n, args.data());
    }
}
