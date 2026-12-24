// The line that the other Mistral engine is started with (src/fastcore/mistral5_serve/other_engine_line.h)
#include <cstdio>
#include <string>
#include "../../src/fastcore/mistral5_serve/other_engine_line.h"
int main() {
    const char* in[] = {"speedy", "--serve", "--batch", "4", "--native", "m.gguf", "--chat-context", "131072", "--mtp-depth", "2", "--conversation-ram-gb", "40", nullptr};
    std::string s;
    for (char* a : m5::other_engine_line(const_cast<char**>(in))) if (a) s += std::string(a) + " ";
    const bool ok = s == "speedy --serve --native m.gguf --mtp-depth 2 ";
    std::printf("%s: %s\n", ok ? "PASS" : "FAIL", s.c_str());
    return !ok;
}
