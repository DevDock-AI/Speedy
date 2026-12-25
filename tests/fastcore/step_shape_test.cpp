// Two different steps never share a recorded graph.
#include <cstdio>
#include <set>

#include "speedy/fastcore/step_shape.hpp"

using speedy::fastcore::StepShape;

int main() {
    std::set<long long> keys;
    long long n = 0;
    for (const auto kind : {StepShape::kPlain, StepShape::kDraft, StepShape::kSpeculative})
        for (const auto who : {StepShape::kLayer, StepShape::kLayerBesideBlock, StepShape::kBlock})
            for (int verify = 0; verify <= 32; verify++)
                for (int drafts = -1; drafts <= 32; drafts++)
                    for (int flags = 0; flags < 128; flags++) {
                        StepShape s;
                        s.kind = kind;
                        s.drafter = who;
                        s.verify = verify;
                        s.drafts = drafts;
                        s.lookup = flags & 1;
                        s.sampled = flags & 2;
                        s.rules = flags & 4;
                        s.select = flags & 8;
                        s.confidence = flags & 16;
                        s.chained = flags & 32;
                        s.host = flags & 64;
                        keys.insert(s.key());
                        n++;
                    }
    if ((long long)keys.size() != n) {
        printf("%lld steps, %zu keys\n", n, keys.size());
        return 1;
    }
    printf("step_shape_test: %lld steps, all different\n", n);
}
