// Mistral 5 Nano behind the server: what the start line sets for engine_api.cpp, and the picture reader's functions.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

struct M5Setup {
    std::string mtp_model, mmproj;
    int drafts = 5;            // most drafts of a step
    bool lookup = true;        // copies of earlier text as drafts too
    int seats = 1;             // replies at once
    int chat = 0;              // the longest one chat may get, 0: the whole context
    int eos = 2;
    double archive_gb = -1;    // host memory for conversations that wait; -1: from what is free
};
extern M5Setup g_m5;

// vision.cu
bool m5_vision_open(const std::string& mmproj, int width, std::string& err);
int m5_vision_tokens(int w, int h);
bool m5_vision_encode(const uint8_t* rgb, int w, int h, std::vector<uint16_t>& rows, int& n, std::string& err);
