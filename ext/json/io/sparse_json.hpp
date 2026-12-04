/// @file sparse_json.hpp
/// @brief Decode a sparse matrix from the benchmark JSON format.
#pragma once

#include "core/types.hpp"
#include <stdexcept>
#include <string>
#include "io/json.hpp"
#include "linear/sparse/sparse.hpp"

namespace num::io {

[[nodiscard]] inline spmat sparse_matrix(const json &value) {
    if (!value.is_object()) {
        throw std::invalid_argument("sparse matrix JSON must be an object");
    }
    if (!value.contains("shape") || !value.contains("values")) {
        throw std::invalid_argument("sparse matrix JSON missing required fields");
    }
    const auto shape = value["shape"].get<array<idx>>();
    if (shape.size() != 2) {
        throw std::invalid_argument("sparse matrix shape must have two entries");
    }
    const auto values = value["values"].get<array<real>>();
    const std::string storage = value.value("format", "csc");

    if (storage == "csr") {
        if (!value.contains("col_indices") || !value.contains("row_ptrs")) {
            throw std::invalid_argument("csr sparse matrix JSON missing col_indices or row_ptrs");
        }
        const auto columns = value["col_indices"].get<array<idx>>();
        const auto pointers = value["row_ptrs"].get<array<idx>>();
        if (pointers.size() != shape[0] + 1 || pointers.back() != values.size() ||
            columns.size() != values.size()) {
            throw std::invalid_argument("invalid sparse matrix csr arrays");
        }
        return spmat(shape[0], shape[1], values, columns, pointers);
    }
    if (storage != "csc") {
        throw std::invalid_argument("sparse matrix format must be 'csr' or 'csc'");
    }
    if (!value.contains("row_indices") || !value.contains("col_ptrs")) {
        throw std::invalid_argument("CSC sparse matrix JSON missing row_indices or col_ptrs");
    }
    const auto rows = value["row_indices"].get<array<idx>>();
    const auto pointers = value["col_ptrs"].get<array<idx>>();
    if (pointers.empty() || pointers.back() > values.size() || pointers.back() > rows.size()) {
        throw std::invalid_argument("invalid sparse matrix CSC pointers");
    }
    return spmat::from_csc(shape[0], shape[1], values, rows, pointers);
}

} // namespace num::io
