// Peer access between two cards is used only after data has gone through it both ways: the driver's yes is no proof (some boards, IOMMU settings and patched drivers lose or misplace
// writes without an error). The order of the check, without CUDA (tests/fastcore/link_check_test.cpp); the cards' side: link_check.cu
#pragma once

namespace speedy::fastcore {

// put(on, of, salt): card `on` writes the pattern into the memory of card `of`; copy(from, to): the copy engine moves it; look(on, of, salt): card `on` reads the memory of card `of`
// and finds exactly the pattern. Each false on any error
template <class Cards>
bool link_carries(Cards& c) {
    for (int a = 0; a < 2; a++) {
        const int b = 1 - a;
        const unsigned salt = 0x1234567u * (unsigned) (a + 1);
        if (!c.put(a, b, salt) || !c.look(b, b, salt) || !c.look(a, b, salt)) return false;
        if (!c.put(a, a, salt + 1) || !c.copy(a, b) || !c.look(b, b, salt + 1)) return false;
    }
    return true;
}

// Can the two cards use each other's memory? Asks the driver, enables the access and checks it with data, once per pair (later calls: the same answer). One line in the log if the
// driver says yes and the data says no. SPEEDY_FC_LINK_BAD=1: the check fails (test of the way through host memory). Keeps the caller's current card
bool peer_link_ok(int a, int b);

}  // namespace speedy::fastcore
