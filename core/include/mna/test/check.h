#ifndef MNA_TEST_CHECK_H_
#define MNA_TEST_CHECK_H_

#include <cmath>
#include <functional>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace mna::test {

struct TestCase {
  std::string name;
  std::function<void()> fn;
};

inline std::vector<TestCase>& Registry() {
  static std::vector<TestCase> cases;
  return cases;
}

struct Registrar {
  Registrar(const char* name, std::function<void()> fn) {
    Registry().push_back(TestCase{name, std::move(fn)});
  }
};

inline void Fail(const char* expr, const char* file, int line,
                 const std::string& extra = {}) {
  std::ostringstream oss;
  oss << file << ":" << line << ": assertion failed: " << expr;
  if (!extra.empty()) {
    oss << " (" << extra << ")";
  }
  throw std::runtime_error(oss.str());
}

inline int RunAll() {
  int passed = 0;
  int failed = 0;
  for (const auto& tc : Registry()) {
    try {
      tc.fn();
      std::cout << "[PASS] " << tc.name << "\n";
      ++passed;
    } catch (const std::exception& e) {
      std::cout << "[FAIL] " << tc.name << " -> " << e.what() << "\n";
      ++failed;
    } catch (...) {
      std::cout << "[FAIL] " << tc.name << " -> unknown exception\n";
      ++failed;
    }
  }
  std::cout << "Summary: " << passed << " passed, " << failed << " failed\n";
  return failed == 0 ? 0 : 1;
}

}  // namespace mna::test

#define MNA_TEST(name)                                                         \
  static void mna_test_fn_##name();                                            \
  static ::mna::test::Registrar mna_test_reg_##name(#name,                     \
                                                    &mna_test_fn_##name);      \
  static void mna_test_fn_##name()

#define MNA_EXPECT_TRUE(cond)                                                  \
  do {                                                                         \
    if (!(cond)) {                                                             \
      ::mna::test::Fail(#cond, __FILE__, __LINE__);                            \
    }                                                                          \
  } while (0)

#define MNA_EXPECT_EQ(a, b)                                                    \
  do {                                                                         \
    const auto mna_a_ = (a);                                                   \
    const auto mna_b_ = (b);                                                   \
    if (!(mna_a_ == mna_b_)) {                                                 \
      std::ostringstream mna_oss_;                                             \
      mna_oss_ << "got " << mna_a_ << ", expected " << mna_b_;                 \
      ::mna::test::Fail(#a " == " #b, __FILE__, __LINE__, mna_oss_.str());     \
    }                                                                          \
  } while (0)

#define MNA_EXPECT_NEAR(a, b, tol)                                             \
  do {                                                                         \
    const double mna_a_ = static_cast<double>(a);                              \
    const double mna_b_ = static_cast<double>(b);                              \
    const double mna_t_ = static_cast<double>(tol);                            \
    if (!std::isfinite(mna_a_) || !std::isfinite(mna_b_) ||                    \
        std::abs(mna_a_ - mna_b_) > mna_t_) {                                  \
      std::ostringstream mna_oss_;                                             \
      mna_oss_ << "got " << mna_a_ << ", expected " << mna_b_ << " (+/- "      \
               << mna_t_ << ")";                                               \
      ::mna::test::Fail(#a " ~= " #b, __FILE__, __LINE__, mna_oss_.str());     \
    }                                                                          \
  } while (0)

#define MNA_MAIN() \
  int main() { return ::mna::test::RunAll(); }

#endif  // MNA_TEST_CHECK_H_
