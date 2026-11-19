#include <iostream>
#include <fstream>
#include <iomanip>
#include <cmath>
#include <vector>
#include <stdexcept>
#include <string>

#include "include/iterative.hpp"
#include "include/lu.hpp"
#include "include/matrix.hpp"
#include "include/qr.hpp"
#include "include/rotation.hpp"
#include "include/tridiagonal.hpp"

template <typename T> void print_matrix(const numerical::Matrix<T>& A) {
  for (size_t i = 0; i < A.rows(); ++i) {
    for (size_t j = 0; j < A.cols(); ++j) {
      std::cout << std::setw(15) << A(i, j) << ' ';
    }
    std::cout << '\n';
  }
}

std::ifstream open_input(const std::string& filename) {
  std::ifstream file(filename);
  if (!file) throw std::runtime_error("Cannot open file: " + filename);
  return file;
}

size_t read_size(std::istream& input) {
  int n;
  if (!(input >> n) || n <= 0)
    throw std::runtime_error("Expected a positive matrix dimension");
  return static_cast<size_t>(n);
}

double read_value(std::istream& input) {
  double value;
  if (!(input >> value) || !std::isfinite(value))
    throw std::runtime_error("Expected a finite number in input");
  return value;
}

numerical::Matrix<double> read_matrix(std::istream& input) {
  size_t n = read_size(input);
  if (read_size(input) != n)
    throw std::invalid_argument("Expected a square matrix");
  numerical::Matrix<double> a(n, n);
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j)
      a(i, j) = read_value(input);
  return a;
}

numerical::Matrix<double> read_rhs(std::istream& input, size_t n) {
  numerical::Matrix<double> b(n, 1);
  for (size_t i = 0; i < n; ++i)
    b(i, 0) = read_value(input);
  return b;
}

std::vector<double> read_diagonal(std::istream& input, size_t n) {
  std::vector<double> diagonal(n);
  for (double& value : diagonal)
    value = read_value(input);
  return diagonal;
}

void run(const std::string& name, auto&& func) {
  std::cout << "\n========== " << name << " ==========\n";
  try {
    func();
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << '\n';
  }
}

auto main() -> signed {
  std::cout << std::fixed << std::setprecision(10);

  run("LU decomposition", [] {
    auto input = open_input("data/lu.txt");
    auto A = read_matrix(input);
    auto b = read_rhs(input, A.rows());
    numerical::LU<double> lu(A);
    numerical::Matrix<double> x = lu.solve(b);
    std::cout << "Solution:\n";
    print_matrix(x);
    std::cout << "\nDeterminant: " << lu.determinant() << '\n';
    std::cout << "\nInverse matrix:\n";
    print_matrix(lu.inverse());
  });

  run("Tridiagonal sweep", [] {
    auto input = open_input("data/tridiagonal.txt");
    size_t n = read_size(input);
    auto lower = read_diagonal(input, n - 1);
    auto diagonal = read_diagonal(input, n);
    auto upper = read_diagonal(input, n - 1);
    numerical::Tridiagonal<double> sweep(lower, diagonal, upper);
    std::cout << "Solution:\n";
    print_matrix(sweep.solve(read_rhs(input, n)));
  });

  run("Simple iteration and Gauss-Seidel", [] {
    auto input = open_input("data/iterative.txt");
    auto A = read_matrix(input);
    auto b = read_rhs(input, A.rows());
    double eps = read_value(input);
    numerical::Iterative<double> method(A);
    auto [x, jacobi_steps] = method.jacobi(b, eps);
    auto [y, seidel_steps] = method.seidel(b, eps);
    std::cout << "Tolerance: " << eps << "\nJacobi iterations: " << jacobi_steps << '\n';
    print_matrix(x);
    std::cout << "Gauss-Seidel iterations: " << seidel_steps << '\n';
    print_matrix(y);
  });

  run("Jacobi rotations", [] {
    auto input = open_input("data/rotation.txt");
    auto A = read_matrix(input);
    numerical::Rotation<double> rotation(A, read_value(input));
    std::cout << "Eigenvalues:\n";
    print_matrix(rotation.eigenvalues());
    std::cout << "Eigenvectors (columns in eigenvalue order):\n";
    print_matrix(rotation.eigenvectors());
    std::cout << "Rotations    Off-diagonal Frobenius norm\n";
    const auto& errors = rotation.error_history();
    for (size_t i = 0; i < errors.size(); ++i)
      std::cout << std::setw(9) << i << "    " << std::scientific << errors[i] << '\n';
    std::cout << std::fixed;
  });

  run("QR decomposition and eigenvalues", [] {
    auto input = open_input("data/qr.txt");
    auto A = read_matrix(input);
    double eps = read_value(input);
    numerical::QR<double> qr(A);
    std::cout << "Q:\n";
    print_matrix(qr.orthogonal());
    std::cout << "R:\n";
    print_matrix(qr.upper());
    std::cout << "Eigenvalues (real, imaginary):\n";
    for (auto value : numerical::QR<double>::eigenvalues(A, eps))
      std::cout << value << '\n';
  });

  return 0;
}
