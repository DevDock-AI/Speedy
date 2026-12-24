// What the start line sets for engine_api.cpp.
#pragma once
#include <cstdint>
#include <string>
#include <vector>
struct MuseSetup {
    std::string drafter;
    std::string model;         // set by fc_create, for the picture encoder: the folder, the first card
    int card = 0;
    int seats = 8, chat = 200000, drafts = 15;    // drafts of a seat at most: draft_rule.h chooses
    int kv_b = -1;             // K/V heads on the second card: 1 is faster everywhere; -1: 1 if it has the room, else 0
    long long pool = 800000;
    bool trees = false, repeats = false;        // several ways instead of one line of drafts, where they bring more (../muse/tree.h)
    double ram_gb = -1;        // host memory for waiting chats; -1: from what is free
};
extern MuseSetup g_muse;
// RGB of a size that is a multiple of 28 -> one row of 6,656 fp16 numbers per 28 x 28 pixels, as the text model reads them (../muse/vision.h). false: err says why
bool muse_vision(const uint8_t* rgb, int w, int h, std::vector<uint16_t>& rows, std::string& err);
