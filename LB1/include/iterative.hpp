#pragma once

#include "matrix.hpp"
#include <algorithm>
#include <cmath>
#include <concepts>
#include <limits>
#include <stdexcept>
#include <utility>

namespace numerical {
template <std::floating_point T> class Iterative {
private:
  Matrix<T> a;
  T margin = std::numeric_limits<T>::max();

  std::pair<Matrix<T>, size_t> solve(const Matrix<T> &b, T eps,
                                     size_t max_iterations, bool seidel) const {
    size_t n = a.rows();
    if (b.rows() != n || b.cols() != 1)
      throw std::invalid_argument("Expected one RHS column");
    if (!(eps > 0) || !std::isfinite(eps))
      throw std::invalid_argument("Tolerance must be finite and positive");

    T threshold = margin > 0 ? eps * std::min(T{1}, margin) : eps;
    Matrix<T> x(n, 1);
    for (size_t step = 0; ; ++step) {
      T residual = 0;
      for (size_t i = 0; i < n; ++i) {
        T value = -b(i, 0);
        for (size_t j = 0; j < n; ++j)
          value += a(i, j) * x(j, 0);
        if (!std::isfinite(value))
          throw std::runtime_error("Iteration diverged");
        residual = std::max(residual, std::abs(value));
      }
      if (residual <= threshold)
        return {x, step};
      if (step == max_iterations)
        throw std::runtime_error("Iteration limit exceeded");

      Matrix<T> next = x;
      for (size_t i = 0; i < n; ++i) {
        T sum = b(i, 0);
        for (size_t j = 0; j < i; ++j)
          sum -= a(i, j) * (seidel ? next(j, 0) : x(j, 0));
        for (size_t j = i + 1; j < n; ++j)
          sum -= a(i, j) * x(j, 0);
        next(i, 0) = sum / a(i, i);
      }
      x = std::move(next);
    }
  }

public:
  explicit Iterative(const Matrix<T> &matrix) : a(matrix) {
    if (a.rows() == 0 || a.rows() != a.cols())
      throw std::invalid_argument("Iteration requires a nonempty square matrix");
    for (size_t i = 0; i < a.rows(); ++i) {
      if (a(i, i) == 0)
        throw std::invalid_argument("Zero diagonal element");
      T row_margin = std::abs(a(i, i));
      for (size_t j = 0; j < a.cols(); ++j)
        if (i != j)
          row_margin -= std::abs(a(i, j));
      margin = std::min(margin, row_margin);
    }
  }

  std::pair<Matrix<T>, size_t> jacobi(const Matrix<T> &b, T eps,
                                      size_t max_iterations = 100000) const {
    return solve(b, eps, max_iterations, false);
  }

  std::pair<Matrix<T>, size_t> seidel(const Matrix<T> &b, T eps,
                                      size_t max_iterations = 100000) const {
    return solve(b, eps, max_iterations, true);
  }
};
} // namespace numerical
