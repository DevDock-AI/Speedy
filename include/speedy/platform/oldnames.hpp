// include/speedy/platform/oldnames.hpp - settings made under the earlier name of the program keep working.
//
// Until 0.8 every environment variable started with the earlier name's prefix.  The program reads SPEEDY_* only; a main
// file includes this header and each old-prefix variable that is set becomes SPEEDY_<same rest> before anything reads
// the environment (when both are set, SPEEDY_ wins).  GCC / Clang: a constructor that runs before every other static
// initialiser of the executable; MSVC: before main's first line (speedy_adopt_old_names()), which is where the Python
// side has already done the same for an engine started by the server.
// The old word is never written in one piece here, so tools/dev/rename.py leaves this file alone.
#pragma once

#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <stdlib.h>
#else
extern char** environ;
#endif

namespace speedy::platform {

// "S" "T" "R" "A" "T" "A" "_" : the earlier prefix.
inline const char* old_env_prefix() { return "STR" "ATA_"; }
// the earlier program name, for a link or copy that still carries it ("<old>-inkling", a process list)
inline const char* old_program_name() { return "str" "ata"; }

inline int adopt_old_env() {
    const char* old = old_env_prefix();
    const size_t n = std::strlen(old);
    std::vector<std::string> names;
#if defined(_WIN32)
    char** e = _environ;
#else
    char** e = environ;
#endif
    for (; e && *e; ++e)
        if (std::strncmp(*e, old, n) == 0)
            if (const char* eq = std::strchr(*e, '=')) names.emplace_back(*e, static_cast<size_t>(eq - *e));
    int took = 0;
    for (const std::string& k : names) {               // (after the walk: setting a variable may move the table)
        const std::string to = "SPEEDY_" + k.substr(n);
        const char* v = std::getenv(k.c_str());
        if (!v || std::getenv(to.c_str())) continue;
#if defined(_WIN32)
        _putenv_s(to.c_str(), v);
#else
        setenv(to.c_str(), v, 0);
#endif
        ++took;
    }
    return took;
}

// A program file name that starts with the earlier name reads as the new one ("<old>-inkling" -> "speedy-inkling").
inline std::string new_program_name(const std::string& base) {
    const std::string old = old_program_name();
    return base.compare(0, old.size(), old) == 0 ? "speedy" + base.substr(old.size()) : base;
}

}  // namespace speedy::platform

#if defined(__GNUC__) || defined(__clang__)
namespace { __attribute__((constructor(101), used)) void speedy_adopt_old_names_early() { speedy::platform::adopt_old_env(); } }
#endif
// main's first statement on every platform (a second run finds nothing left to do)
inline void speedy_adopt_old_names() { speedy::platform::adopt_old_env(); }
