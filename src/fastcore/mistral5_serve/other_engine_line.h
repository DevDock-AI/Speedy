// The start line without the options that only the fast engine has: the other one stops at a word it does not know
#pragma once
#include <cstring>
#include <vector>
namespace m5 {
inline std::vector<char*> other_engine_line(char** argv) {
    static const char* const fast[] = {"--batch", "--chat-context", "--fast-drafts", "--fast-lookup", "--conversation-ram-gb", "--conversation-disk", "--conversation-disk-gb", "--conversation-disk-free-gb"};
    std::vector<char*> v;
    for (; *argv; ++argv) {
        bool drop = false;
        for (const char* f : fast) drop |= !std::strcmp(*argv, f);
        if (!drop) v.push_back(*argv);
        else if (argv[1] && std::strncmp(argv[1], "--", 2)) ++argv;      // and its value
    }
    v.push_back(nullptr);
    return v;
}
}  // namespace m5
