#pragma once

#include "matrix.hpp"
#include <cmath>
#include <concepts>
#include <stdexcept>
#include <vector>

namespace numerical {
template <std::floating_point T> class Rotation {
private:
  Matrix<T> values, vectors;
  std::vector<T> errors;

public:
  Rotation(const Matrix<T> &a, T eps, size_t max_iterations = 100000)
      : values(a.rows(), 1), vectors(a.rows(), a.cols()) {
    size_t n = a.rows();
    if (n == 0 || n != a.cols())
      throw std::invalid_argument("Rotation requires a nonempty square matrix");
    if (!(eps > 0) || !std::isfinite(eps))
      throw std::invalid_argument("Tolerance must be finite and positive");
    Matrix<T> d = a;
    for (size_t i = 0; i < n; ++i) {
      vectors(i, i) = 1;
      for (size_t j = 0; j < i; ++j)
        if (a(i, j) != a(j, i))
          throw std::invalid_argument("Rotation requires a symmetric matrix");
    }

    for (size_t step = 0; ; ++step) {
      size_t p = 0, q = 0;
      T largest = 0, norm = 0;
      for (size_t i = 0; i < n; ++i) {
        for (size_t j = i + 1; j < n; ++j) {
          norm = std::hypot(norm, d(i, j));
          if (std::abs(d(i, j)) > largest) {
            largest = std::abs(d(i, j));
            p = i;
            q = j;
          }
        }
      }
      errors.push_back(std::sqrt(T{2}) * norm);
      if (errors.back() <= eps)
        break;
      if (step == max_iterations)
        throw std::runtime_error("Rotation iteration limit exceeded");

      T angle = std::atan2(d(p, q), d(q, q) / 2 - d(p, p) / 2) / 2;
      T c = std::cos(angle), s = std::sin(angle);
      T pp = d(p, p), qq = d(q, q), pq = d(p, q);
      d(p, p) = c * c * pp - 2 * c * s * pq + s * s * qq;
      d(q, q) = s * s * pp + 2 * c * s * pq + c * c * qq;
      d(p, q) = d(q, p) = 0;
      for (size_t i = 0; i < n; ++i) {
        if (i != p && i != q) {
          T ip = d(i, p), iq = d(i, q);
          d(i, p) = d(p, i) = c * ip - s * iq;
          d(i, q) = d(q, i) = s * ip + c * iq;
        }
        T vp = vectors(i, p), vq = vectors(i, q);
        vectors(i, p) = c * vp - s * vq;
        vectors(i, q) = s * vp + c * vq;
      }
    }
    for (size_t i = 0; i < n; ++i)
      values(i, 0) = d(i, i);
  }

  const Matrix<T> &eigenvalues() const { return values; }
  const Matrix<T> &eigenvectors() const { return vectors; }
  const std::vector<T> &error_history() const { return errors; }
};
} // namespace numerical
