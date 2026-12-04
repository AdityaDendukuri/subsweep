#include "subsweep/klu.hpp"
#include <klu.h>
#include <limits>
#include <stdexcept>

namespace subsweep {

using num::array;
using num::cplx;
using num::idx;
using num::mat;
using num::real;
using num::spmat;
using num::vec;

namespace detail {

struct klu_pattern {
    idx size = 0;
    array<int> columns, rows, diagonal;
    array<real> values;
    klu_symbolic *symbolic = nullptr;

    ~klu_pattern() {
        if (symbolic) {
            klu_common common;
            klu_defaults(&common);
            klu_free_symbolic(&symbolic, &common);
        }
    }
};

static std::shared_ptr<const klu_pattern> analyze(const spmat &matrix, bool shifted) {
    constexpr auto limit = std::numeric_limits<int>::max();
    if (!matrix.n_rows() || matrix.n_rows() != matrix.n_cols())
        throw std::invalid_argument("KLU requires a nonempty square matrix");
    if (matrix.n_rows() > limit || matrix.nnz() > limit)
        throw std::overflow_error("KLU int32 interface overflow");

    auto pattern = std::make_shared<klu_pattern>();
    pattern->size = matrix.n_rows();
    const auto csc = num::transpose(matrix);
    pattern->columns.assign(csc.row_ptr(), csc.row_ptr() + csc.n_rows() + 1);
    pattern->rows.assign(csc.col_idx(), csc.col_idx() + csc.nnz());
    pattern->values.assign(csc.values(), csc.values() + csc.nnz());
    if (shifted) {
        pattern->diagonal.assign(pattern->size, -1);
        for (idx j = 0; j < pattern->size; ++j) {
            for (int p = pattern->columns[j]; p < pattern->columns[j + 1]; ++p) {
                if (pattern->rows[p] == static_cast<int>(j))
                    pattern->diagonal[j] = p;
            }
            if (pattern->diagonal[j] < 0)
                throw std::invalid_argument("KLU resolvent requires an explicit diagonal");
        }
    }
    klu_common common;
    klu_defaults(&common);
    pattern->symbolic = klu_analyze(static_cast<int>(pattern->size), pattern->columns.data(),
                                    pattern->rows.data(), &common);
    if (!pattern->symbolic)
        throw std::runtime_error("KLU symbolic analysis failed");
    return pattern;
}

struct klu_numeric {
    std::shared_ptr<const klu_pattern> pattern;
    klu_numeric(std::shared_ptr<const klu_pattern> analysis, std::optional<cplx> s)
        : pattern(std::move(analysis)), complex(s.has_value()) {
        klu_defaults(&common);
        // KLU reads the symbolic data and CSC pattern. Numeric factors and workspaces
        // are local to each node, so contour nodes can be factored concurrently.
        auto *columns = const_cast<int *>(pattern->columns.data());
        auto *rows = const_cast<int *>(pattern->rows.data());
        if (s) {
            array<cplx> values(pattern->values.size());
            for (idx p = 0; p < values.size(); ++p)
                values[p] = -pattern->values[p];
            for (idx j = 0; j < pattern->size; ++j)
                values[pattern->diagonal[j]] += *s;
            numeric = klu_z_factor(columns, rows, reinterpret_cast<double *>(values.data()),
                                   pattern->symbolic, &common);
        } else {
            numeric = klu_factor(columns, rows, const_cast<real *>(pattern->values.data()),
                                 pattern->symbolic, &common);
        }
        if (!numeric)
            throw std::runtime_error("KLU numeric factorization failed");
    }

    ~klu_numeric() {
        if (complex)
            klu_z_free_numeric(&numeric, &common);
        else
            klu_free_numeric(&numeric, &common);
    }

    void apply(real *rhs, idx nrhs, bool transpose = false) const {
        if (!nrhs)
            return;
        if (nrhs > std::numeric_limits<int>::max())
            throw std::overflow_error("KLU right-hand side count overflow");
        const int n = static_cast<int>(pattern->size);
        const int count = static_cast<int>(nrhs);
        const auto routine = complex ? klu_z_solve : transpose ? klu_tsolve : klu_solve;
        if (!routine(pattern->symbolic, numeric, n, count, rhs, &common))
            throw std::runtime_error("KLU solve failed");
    }

  private:
    bool complex;
    mutable klu_common common{};
    ::klu_numeric *numeric = nullptr;
};

template <class T>
static void apply(const klu_numeric &F, const vec<T> &b, vec<T> &x, bool transpose = false) {
    if (b.size() != F.pattern->size)
        throw std::invalid_argument("KLU solve dimension mismatch");
    if (&x != &b)
        x = b;
    F.apply(reinterpret_cast<real *>(x.data()), 1, transpose);
}

static void apply(const klu_numeric &F, const mat<real> &b, mat<real> &x, bool transpose) {
    if (b.rows() != F.pattern->size)
        throw std::invalid_argument("KLU solve dimension mismatch");
    array<real> columns(b.size());
    for (idx j = 0; j < b.cols(); ++j)
        for (idx i = 0; i < b.rows(); ++i)
            columns[j * b.rows() + i] = b(i, j);
    F.apply(columns.data(), b.cols(), transpose);
    x = mat<real>(b.rows(), b.cols());
    for (idx j = 0; j < x.cols(); ++j)
        for (idx i = 0; i < x.rows(); ++i)
            x(i, j) = columns[j * x.rows() + i];
}

} // namespace detail

sparse_lu::sparse_lu(const spmat &matrix)
    : factor_(std::make_unique<detail::klu_numeric>(detail::analyze(matrix, false), std::nullopt)) {}
sparse_lu::~sparse_lu() = default;
sparse_lu::sparse_lu(sparse_lu &&) noexcept = default;
sparse_lu &sparse_lu::operator=(sparse_lu &&) noexcept = default;
idx sparse_lu::size() const noexcept { return factor_ ? factor_->pattern->size : 0; }

void solve(const sparse_lu &F, const vec<real> &b, vec<real> &x) {
    detail::apply(*F.factor_, b, x);
}
void solve(const sparse_lu &F, const mat<real> &b, mat<real> &x) {
    detail::apply(*F.factor_, b, x, false);
}
void solve_transpose(const sparse_lu &F, const vec<real> &b, vec<real> &x) {
    detail::apply(*F.factor_, b, x, true);
}
void solve_transpose(const sparse_lu &F, const mat<real> &b, mat<real> &x) {
    detail::apply(*F.factor_, b, x, true);
}

sparse_shifted_lu::sparse_shifted_lu(std::shared_ptr<const detail::klu_pattern> pattern, cplx s)
    : factor_(std::make_unique<detail::klu_numeric>(std::move(pattern), s)) {}
sparse_shifted_lu::~sparse_shifted_lu() = default;
sparse_shifted_lu::sparse_shifted_lu(sparse_shifted_lu &&) noexcept = default;
sparse_shifted_lu &sparse_shifted_lu::operator=(sparse_shifted_lu &&) noexcept = default;

void solve(const sparse_shifted_lu &F, const vec<cplx> &b, vec<cplx> &x) {
    detail::apply(*F.factor_, b, x);
}

resolvent::resolvent(const spmat &A, resolvent_options options) {
    if (A.n_rows() <= options.dense_limit)
        dense_.emplace(A);
    else
        sparse_ = detail::analyze(A, true);
}

shifted_lu resolvent::factor(cplx s) const {
    if (dense_)
        return num::shift(*dense_, s);
    return sparse_shifted_lu(sparse_, s);
}

} // namespace subsweep
