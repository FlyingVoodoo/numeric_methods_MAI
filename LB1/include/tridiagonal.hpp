#pragma once

#include "matrix.hpp"
#include <cmath>
#include <concepts>
#include <stdexcept>
#include <vector>

namespace numerical {
template <std::floating_point T> class Tridiagonal {
private:
  std::vector<T> lower, diagonal, upper;

public:
  Tridiagonal(const std::vector<T> &a, const std::vector<T> &b,
              const std::vector<T> &c, T eps = 1e-12)
      : lower(a), diagonal(b), upper(c) {
    size_t n = diagonal.size();
    if (n == 0 || lower.size() != n - 1 || upper.size() != n - 1)
      throw std::invalid_argument("Invalid tridiagonal dimensions");
    for (size_t i = 0; i < n; ++i) {
      if (std::abs(diagonal[i]) <= eps)
        throw std::runtime_error("Zero or nearly zero pivot in forward sweep");
      if (i + 1 < n) {
        lower[i] /= diagonal[i];
        diagonal[i + 1] -= lower[i] * upper[i];
      }
    }
  }

  Matrix<T> solve(const Matrix<T> &b) const {
    size_t n = diagonal.size();
    if (b.rows() != n)
      throw std::invalid_argument("RHS row count mismatch");
    Matrix<T> x = b;
    for (size_t col = 0; col < b.cols(); ++col) {
      for (size_t i = 1; i < n; ++i)
        x(i, col) -= lower[i - 1] * x(i - 1, col);
      x(n - 1, col) /= diagonal[n - 1];
      for (size_t i = n - 1; i-- > 0;)
        x(i, col) = (x(i, col) - upper[i] * x(i + 1, col)) / diagonal[i];
    }
    return x;
  }
};
} // namespace numerical
