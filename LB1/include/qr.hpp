#pragma once

#include "matrix.hpp"
#include <algorithm>
#include <cmath>
#include <complex>
#include <concepts>
#include <stdexcept>
#include <utility>
#include <vector>

namespace numerical {
template <std::floating_point T> class QR {
private:
  Matrix<T> q, r;

  static std::vector<T> reflector(const Matrix<T> &a, size_t row, size_t col) {
    std::vector<T> v(a.rows() - row);
    T scale = 0;
    for (size_t i = 0; i < v.size(); ++i) {
      v[i] = a(row + i, col);
      scale = std::max(scale, std::abs(v[i]));
    }
    if (scale == 0)
      return v;
    T norm = 0;
    for (T &value : v) {
      value /= scale;
      norm = std::hypot(norm, value);
    }
    v[0] += std::copysign(norm, v[0]);
    T length = std::sqrt(2 * norm * std::abs(v[0]));
    for (T &value : v)
      value /= length;
    return v;
  }

  static void apply_left(Matrix<T> &a, const std::vector<T> &v, size_t row,
                         size_t first_col) {
    for (size_t j = first_col; j < a.cols(); ++j) {
      T dot = 0;
      for (size_t k = 0; k < v.size(); ++k)
        dot += v[k] * a(row + k, j);
      for (size_t k = 0; k < v.size(); ++k)
        a(row + k, j) -= 2 * v[k] * dot;
    }
  }

  static void apply_right(Matrix<T> &a, const std::vector<T> &v, size_t col) {
    for (size_t i = 0; i < a.rows(); ++i) {
      T dot = 0;
      for (size_t k = 0; k < v.size(); ++k)
        dot += a(i, col + k) * v[k];
      for (size_t k = 0; k < v.size(); ++k)
        a(i, col + k) -= 2 * dot * v[k];
    }
  }

  static std::pair<std::complex<T>, std::complex<T>>
  roots(T a, T b, T c, T d) {
    T scale = std::max({std::abs(a), std::abs(b), std::abs(c), std::abs(d)});
    if (scale == 0)
      return {0, 0};
    a /= scale;
    b /= scale;
    c /= scale;
    d /= scale;
    T center = (a + d) / 2, delta = (a - d) / 2;
    T disc = delta * delta + b * c;
    if (disc < 0) {
      std::complex<T> root(center * scale, std::sqrt(-disc) * scale);
      return {root, std::conj(root)};
    }
    T root = center + std::copysign(std::sqrt(disc), center);
    T other = root == 0 ? 0 : std::fma(a, d, -b * c) / root;
    return {root * scale, other * scale};
  }

public:
  explicit QR(const Matrix<T> &a) : q(a.rows(), a.rows()), r(a) {
    if (a.rows() == 0 || a.cols() == 0)
      throw std::invalid_argument("QR requires a nonempty matrix");
    for (size_t i = 0; i < q.rows(); ++i)
      q(i, i) = 1;
    for (size_t k = 0; k < std::min(a.rows(), a.cols()); ++k) {
      auto v = reflector(r, k, k);
      apply_left(r, v, k, k);
      apply_right(q, v, k);
      for (size_t i = k + 1; i < r.rows(); ++i)
        r(i, k) = 0;
    }
  }

  const Matrix<T> &orthogonal() const { return q; }
  const Matrix<T> &upper() const { return r; }

  static std::vector<std::complex<T>> eigenvalues(const Matrix<T> &a, T eps,
                                                   size_t max_iterations = 100000) {
    size_t n = a.rows();
    if (n == 0 || n != a.cols())
      throw std::invalid_argument("Eigenvalues require a nonempty square matrix");
    if (!(eps > 0) || !std::isfinite(eps))
      throw std::invalid_argument("Tolerance must be finite and positive");

    Matrix<T> h = a;
    for (size_t k = 0; k + 2 < n; ++k) {
      auto v = reflector(h, k + 1, k);
      apply_left(h, v, k + 1, k);
      apply_right(h, v, k + 1);
      for (size_t i = k + 2; i < n; ++i)
        h(i, k) = 0;
    }

    std::vector<std::complex<T>> values(n);
    size_t end = n, steps = 0, block_steps = 0;
    while (end > 0) {
      size_t start = end - 1;
      while (start > 0) {
        T sub = std::abs(h(start, start - 1));
        T super = std::abs(h(start - 1, start));
        T gap = std::abs(h(start, start) - h(start - 1, start - 1));
        // A small subdiagonal can still couple two rows if its opposite
        // entry is large. Compare their product without multiplying them.
        if (sub == 0 || (sub <= eps && std::sqrt(sub) * std::sqrt(super) <=
                                       std::sqrt(eps) * std::sqrt(std::max(eps, gap))))
          break;
        --start;
      }
      size_t m = end - start;
      if (m <= 2) {
        if (m == 1) {
          values[start] = h(start, start);
        } else {
          auto [x, y] = roots(h(start, start), h(start, start + 1),
                              h(start + 1, start), h(start + 1, start + 1));
          values[start] = x;
          values[start + 1] = y;
        }
        end = start;
        block_steps = 0;
        continue;
      }
      if (steps++ == max_iterations)
        throw std::runtime_error("QR iteration limit exceeded");

      Matrix<T> block(m, m);
      T scale = 0;
      for (size_t i = 0; i < m; ++i)
        for (size_t j = 0; j < m; ++j) {
          block(i, j) = h(start + i, start + j);
          scale = std::max(scale, std::abs(block(i, j)));
        }
      block /= scale;
      T d = block(m - 1, m - 1);
      auto [x, y] = roots(block(m - 2, m - 2), block(m - 2, m - 1),
                          block(m - 1, m - 2), d);
      Matrix<T> shifted = block;
      if (++block_steps % 20 == 0 || x.imag() == 0) {
        T shift = (std::abs(x - d) < std::abs(y - d) ? x : y).real();
        if (block_steps % 20 == 0)
          shift = d + std::abs(block(m - 1, m - 2));
        for (size_t i = 0; i < m; ++i)
          shifted(i, i) -= shift;
      } else {
        shifted = block * block - block * (2 * x.real());
        for (size_t i = 0; i < m; ++i)
          shifted(i, i) += std::norm(x);
      }
      QR factor(shifted);
      Matrix<T> product = block * factor.q;
      for (size_t i = 0; i < m; ++i)
        for (size_t j = i > 0 ? i - 1 : 0; j < m; ++j) {
          T sum = 0;
          for (size_t k = 0; k < m; ++k)
            sum += factor.q(k, i) * product(k, j);
          h(start + i, start + j) = sum * scale;
        }
    }
    return values;
  }
};
} // namespace numerical
