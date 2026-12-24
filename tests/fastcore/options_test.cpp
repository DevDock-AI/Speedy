// The option table reads every kind of switch like env.h does, once.
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "speedy/fastcore/options.hpp"

using namespace speedy::fastcore;
static int bad = 0;
#define EXPECT(x) ((x) ? void() : (void)(printf("line %d: %s\n", __LINE__, #x), bad++))

int main() {
    using option_reader::read;
    using option_reader::read_auto;
    const char* n = "SPEEDY_FC_OPTIONS_TEST";
    const auto is = [&](const char* v) { v ? setenv(n, v, 1) : unsetenv(n); };
    for (const char* v : {(const char*)nullptr, "", "  ", "0", "1", "-3", " 7 ", "x", "8x", "2147483648", "0.5"}) {
        is(v);
        EXPECT(read<int>(n, 5) == env_int(n, 5));
        EXPECT(read<long long>(n, 5) == env_ll(n, 5));
        EXPECT(read<double>(n, 5.5) == env_double(n, 5.5));
        for (int d : {0, 1, 5}) {
            EXPECT(read_auto<int>(n).or_(d) == env_int(n, d));
            EXPECT(read_auto<long long>(n).or_(d) == env_ll(n, d));
            EXPECT(read_auto<double>(n).or_(d) == env_double(n, d));
        }
        EXPECT(read_auto<int>(n).set == env_set(n));
    }
    is("abc");
    const Text t = read<Text>(n, nullptr);
    is("something longer than before");
    EXPECT(t && !strcmp(t, "abc"));
    is(nullptr);
    EXPECT(!read<Text>(n, nullptr) && !read_auto<Text>(n).set);

    setenv("SPEEDY_FC_PFB_BIG", "4096", 1);
    EXPECT(options().biggest_prompt_batch.or_(8192) == 4096);
    setenv("SPEEDY_FC_PFB_BIG", "1", 1);
    EXPECT(options().biggest_prompt_batch.or_(8192) == 4096);  // read once
    puts(bad ? "FAILED" : "ok");
    return bad != 0;
}
