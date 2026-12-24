// speedy-fastcore with every model: one copy of the core per model, and this, which starts the right one.
#include <cstdio>
#include <cstring>

#include "speedy/fastcore/pick_model.hpp"
#include "speedy/platform/oldnames.hpp"

// A copy's static objects and kernel registrations run only when it is picked: kernels of the other model would be loaded
// onto the cards too (final_link.py --lazy-init; the linker gives the bounds)
using Init = void (*)(int, char**, char**);
extern "C" char** environ;
#define COPY(tag)                                                                                 \
    extern "C" int speedy_entry_##tag(int argc, char** argv);                                     \
    extern "C" Init __start_speedy_lazy_init_##tag[] __attribute__((weak, visibility("hidden"))); \
    extern "C" Init __stop_speedy_lazy_init_##tag[] __attribute__((weak, visibility("hidden")));  \
    static int start_##tag(int argc, char** argv) {                                               \
        for (Init* f = __start_speedy_lazy_init_##tag; f && f != __stop_speedy_lazy_init_##tag; ++f) \
            if (*f) (*f)(argc, argv, environ);                                                    \
        return speedy_entry_##tag(argc, argv);                                                    \
    }
COPY(fastcore)
COPY(fastcore_flash_next)

int main(int argc, char** argv) {
    speedy_adopt_old_names();
    namespace shape = speedy::fastcore::shape;
    const shape::ModelShape& m = speedy::fastcore::model_asked_for(argc, argv);
    if (!std::strcmp(m.name, shape::Qwen38_FlashNext::kName)) return start_fastcore_flash_next(argc, argv);
    return start_fastcore(argc, argv);
}
