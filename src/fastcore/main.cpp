// src/fastcore/main.cpp - the fast core's part of the one engine: --serve = Speedy's engine protocol, else a plain run
// (--ids / --gen: prompt, steps, times; SPEEDY_FC_TF: every position's log-probabilities).
#include <cstring>
#include "speedy/fastcore/os.hpp"
#include "plan_answer.hpp"
#ifndef SPEEDY_ENTRY
#define SPEEDY_ENTRY main
#else
extern "C" int SPEEDY_ENTRY(int argc, char** argv);
#endif
int serve_main(int argc, char** argv);
int run_main(int argc, char** argv);
int SPEEDY_ENTRY(int argc, char** argv) {
    fc_os::process_begin();
    if (plan_line::asked(argc, argv)) return plan_line::answer(argc, argv, qwen_plan::answer);
    for (int i = 1; i < argc; ++i) if (std::strcmp(argv[i], "--serve") == 0) return serve_main(argc, argv);
    return run_main(argc, argv);
}
