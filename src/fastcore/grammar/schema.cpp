// Copyright (c) 2026 Jesús Gulfo. MIT License.
// schema.cpp - see schema.hpp. The conversion is a port of llama.cpp's json-schema-to-grammar (json_schema.cpp,
// schema_convert*.cpp).
#include "speedy/grammar/schema.hpp"

#include <stdexcept>

#include "schema_internal.hpp"

namespace speedy::grammar {

static void keep_order(SchemaNode* n) {
    if (!n) return;
    if (n->kind == SchemaNode::Object || n->kind == SchemaNode::AllOf) n->keys_in_order = true;
    for (auto& p : n->properties) keep_order(p.schema.get());
    for (auto& c : n->children) keep_order(c.get());
    keep_order(n->items.get());
    keep_order(n->additional_properties.get());
}

std::string json_schema_to_gbnf(const std::string& schema_json, std::string& err, bool listed_order) {
    JsonValue schema;
    if (!JsonReader::parse(schema_json, schema, err)) return "";
    try {
        SchemaDocument doc = build_schema_document(schema);
        if (listed_order) {
            keep_order(doc.root.get());
            for (auto& r : doc.refs) keep_order(r.second.get());
        }
        return schema_document_to_gbnf(doc);
    } catch (const std::invalid_argument& e) {
        err = std::string("schema: ") + e.what();
    } catch (const std::runtime_error& e) {
        err = std::string("schema: JSON schema conversion failed:\n") + e.what();
    }
    return "";
}

}  // namespace speedy::grammar
