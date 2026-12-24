#pragma once
// The model from a GGUF file instead of a folder of safetensors: the same tensor names, so the loader does not change.
// Dense tensors are made (BF16) when they are first read and freed with their layer; experts and the n-gram table stay
// in the mapped file: the experts as raw blocks "<layer>mlp.experts.gguf_{gate,up,down}" (dtype Q4_K / Q5_K / Q6_K / Q5_1 / Q8_0 / Q2_0,
// requantized on the card, weights_gguf.cuh), the table as the rows it has (NG_IQ4NL).
#include <string>

#include "speedy/fastcore/safetensors.h"

bool is_gguf(const std::string& model);                      // the model path names a .gguf file (any shard of it)
void open_gguf(SafeTensors& st, const std::string& path);    // the trunk
void open_gguf_mtp(SafeTensors& mst, const std::string& path);  // its MTP block; throws if the file has none
void open_mtp_pack(SafeTensors& mst, const std::string& dir);   // a draft block kept beside the model (SPEEDY_FC_MTP=dir)
// the trunk of `model`: a .gguf, or every *.safetensors of the folder but mtp*; false: the folder cannot be read
bool open_model(SafeTensors& st, const std::string& model, const char* tag);
void open_model_mtp(SafeTensors& mst, const std::string& model);
// a small file beside the weights (expert_prior.bin, token_rank.bin ..): <model>/name; for a GGUF SPEEDY_FC_AUX/name, else
// the GGUF's folder
std::string model_aux(const std::string& model, const std::string& name);
