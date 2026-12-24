// Copyright (c) 2026 Jesús Gulfo. MIT License.
// schema.hpp - GBNF text built from a JSON schema.
//
// json_schema_to_gbnf is llama.cpp's json-schema-to-grammar: the same schema keywords and the same grammar text (type,
// enum, const, properties/required/additionalProperties, items/prefixItems, minItems/maxItems, minLength/maxLength,
// integer minimum/maximum, pattern, format, anyOf/oneOf/allOf, local $ref). What llama.cpp ignores is ignored here
// too: uniqueItems, number bounds, a pattern that is not anchored or has no grammar form (any string is accepted);
// what it refuses (a $ref outside the document) is refused.
#pragma once

#include <string>

#include "speedy/grammar/grammar.hpp"

namespace speedy::grammar {

/// GBNF with a `root` rule for the schema (JSON text). Empty with `err` set on bad JSON or an unresolvable $ref.
/// `listed_order`: an object's keys come in the schema's order, the optional ones in their place (llama.cpp's text puts
/// the required keys first, which is not the order a model that read the schema writes them in).
std::string json_schema_to_gbnf(const std::string& schema_json, std::string& err, bool listed_order = false);

}  // namespace speedy::grammar
