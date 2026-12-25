#pragma once
// The switches of the fast core, read once from the environment.
//
// Every area lists its own in options_<area>.def, one line each:
//   OPT(type, name, "SPEEDY_FC_NAME", default, "what it does")   options().name is the value
//   OPT_AUTO(type, name, "SPEEDY_FC_NAME", "what it does")       the default depends on the computer:
//                                                               options().name.or_(default), options().name.set
// type: int, long long, double or Text (a string, null when it is not set).
// A switch that is taken away moves to options_retired.def.
// A value that is no number warns once and counts as the default, but .set stays true: somebody did ask for something.
//
// The first options() call reads everything, so it must come after the program has handled its arguments: some of them set
// switches. A switch that only a test or a measurement used does not belong here.
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <type_traits>

#include "speedy/fastcore/env.h"

namespace speedy::fastcore {

using Text = const char*;

template <class T>
struct Auto {
    bool set = false;    // the user gave something
    bool valid = false;  // and it could be read
    T value{};
    T or_(T otherwise) const { return valid ? value : otherwise; }
};

namespace option_reader {
template <class T>
T read(const char* name, T otherwise) {
    if constexpr (std::is_same_v<T, int>) return env_int(name, otherwise);
    else if constexpr (std::is_same_v<T, long long>) return env_ll(name, otherwise);
    else if constexpr (std::is_same_v<T, double>) return env_double(name, otherwise);
    else {
        static_assert(std::is_same_v<T, Text>, "an option is an int, long long, double or Text");
        const char* v = env_str(name);
        return v ? (new std::string(v))->c_str() : otherwise;  // a copy that lives as long as the program: setenv may move the original
    }
}
template <class T>
Auto<T> read_auto(const char* name) {
    Auto<T> a;
    a.set = env_set(name);
    if (!a.set) return a;
    if constexpr (std::is_same_v<T, Text>) {
        a.value = read<Text>(name, nullptr);
        a.valid = true;
    } else {  // valid when two different defaults give the same answer
        a.value = read<T>(name, T(0));
        a.valid = a.value != T(0) || read<T>(name, T(1)) == T(0);
    }
    return a;
}
}  // namespace option_reader

struct Options {
#define OPT(type, name, variable, otherwise, text) type name = option_reader::read<type>(variable, otherwise);
#define OPT_AUTO(type, name, variable, text) Auto<type> name = option_reader::read_auto<type>(variable);
#include "speedy/fastcore/options_core.def"
#include "speedy/fastcore/options_draft.def"
#include "speedy/fastcore/options_memory.def"
#include "speedy/fastcore/options_prompt.def"
#include "speedy/fastcore/options_session.def"
#undef OPT
#undef OPT_AUTO
};

inline const Options& options() {
    static const Options o = [] {
#define RETIRED(variable, now) \
    if (env_set(variable)) std::fprintf(stderr, "[fastcore] %s is no longer used: %s\n", variable, now);
#include "speedy/fastcore/options_retired.def"
#undef RETIRED
        return Options{};
    }();
    return o;
}

}  // namespace speedy::fastcore
