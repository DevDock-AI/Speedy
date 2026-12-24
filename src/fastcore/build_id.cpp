#ifndef FC_BUILD_ID
#define FC_BUILD_ID "speedy"
#endif
extern "C" const char* fc_internal_build_id() { return FC_BUILD_ID; }
