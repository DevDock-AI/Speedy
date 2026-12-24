// The picture encoder of Muse: 50 layers on one card. Its weights stay in host memory and cross the bus for every picture; nothing of it is on the card between two pictures.
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>
namespace muse {
struct Vision {
    double seconds = 0;                        // of the last picture
    size_t most_bytes = 0, least_free = 0;     // on the card: taken for the last picture; what was still free then
    std::function<void(const char*, const float*, int, int)> look;      // tests: name, rows x width of "embedded", "layer0" ... (these in the order of the windows), "tower", "rows"
    virtual ~Vision() = default;
    // w, h: multiples of 28. -> one row of 6,656 fp16 numbers for 28 x 28 pixels. Throws std::runtime_error; what was taken on the card is given back
    virtual void encode(const uint8_t* rgb, int w, int h, std::vector<uint16_t>& rows) = 0;
};
std::unique_ptr<Vision> open_vision(const std::string& model, int device);
}  // namespace muse
