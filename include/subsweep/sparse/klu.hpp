#pragma once

#include "linear/solvers/hessenberg_resolvent.hpp"
#include <memory>
#include <optional>
#include <variant>

namespace subsweep {

namespace detail {
struct klu_pattern;
struct klu_numeric;
} // namespace detail

class sparse_lu {
  public:
    explicit sparse_lu(const num::spmat &matrix);
    ~sparse_lu();
    sparse_lu(sparse_lu &&) noexcept;
    sparse_lu &operator=(sparse_lu &&) noexcept;

    [[nodiscard]] num::idx size() const noexcept;

    friend void solve(const sparse_lu &, const num::vec<num::real> &, num::vec<num::real> &);
    friend void solve(const sparse_lu &, const num::mat<num::real> &, num::mat<num::real> &);
    friend void solve_transpose(const sparse_lu &, const num::vec<num::real> &, num::vec<num::real> &);
    friend void solve_transpose(const sparse_lu &, const num::mat<num::real> &, num::mat<num::real> &);

  private:
    std::unique_ptr<detail::klu_numeric> factor_;
};

struct resolvent_options {
    num::idx dense_limit = 128;
};

class resolvent;

class sparse_shifted_lu {
  public:
    ~sparse_shifted_lu();
    sparse_shifted_lu(sparse_shifted_lu &&) noexcept;
    sparse_shifted_lu &operator=(sparse_shifted_lu &&) noexcept;

    friend void solve(const sparse_shifted_lu &, const num::vec<num::cplx> &,
                      num::vec<num::cplx> &);

  private:
    friend class resolvent;
    sparse_shifted_lu(std::shared_ptr<const detail::klu_pattern> pattern, num::cplx s);
    std::unique_ptr<detail::klu_numeric> factor_;
};

using shifted_lu = std::variant<num::hessenberg_shifted_lu, sparse_shifted_lu>;

class resolvent {
  public:
    // Factor sI + A at each node, sharing one analysis of A's sparse pattern.
    explicit resolvent(const num::spmat &A, resolvent_options options = {});
    [[nodiscard]] shifted_lu factor(num::cplx s) const;

  private:
    std::optional<num::hessenberg_resolvent> dense_;
    std::shared_ptr<const detail::klu_pattern> sparse_;
};

inline void solve(const shifted_lu &F, const num::vec<num::cplx> &b, num::vec<num::cplx> &x) {
    std::visit([&](const auto &factor) { solve(factor, b, x); }, F);
}

} // namespace subsweep
