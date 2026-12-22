#ifndef OVT_TEST_CHECK_H_
#define OVT_TEST_CHECK_H_

#include <cmath>
#include <functional>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace overtone::test {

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

}  // namespace overtone::test

#define OVT_TEST(name)                                                         \
  static void ovt_test_fn_##name();                                            \
  static ::overtone::test::Registrar ovt_test_reg_##name(#name,                     \
                                                    &ovt_test_fn_##name);      \
  static void ovt_test_fn_##name()

#define OVT_EXPECT_TRUE(cond)                                                  \
  do {                                                                         \
    if (!(cond)) {                                                             \
      ::overtone::test::Fail(#cond, __FILE__, __LINE__);                            \
    }                                                                          \
  } while (0)

#define OVT_EXPECT_EQ(a, b)                                                    \
  do {                                                                         \
    const auto ovt_a_ = (a);                                                   \
    const auto ovt_b_ = (b);                                                   \
    if (!(ovt_a_ == ovt_b_)) {                                                 \
      std::ostringstream ovt_oss_;                                             \
      ovt_oss_ << "got " << ovt_a_ << ", expected " << ovt_b_;                 \
      ::overtone::test::Fail(#a " == " #b, __FILE__, __LINE__, ovt_oss_.str());     \
    }                                                                          \
  } while (0)

#define OVT_EXPECT_NEAR(a, b, tol)                                             \
  do {                                                                         \
    const double ovt_a_ = static_cast<double>(a);                              \
    const double ovt_b_ = static_cast<double>(b);                              \
    const double ovt_t_ = static_cast<double>(tol);                            \
    if (!std::isfinite(ovt_a_) || !std::isfinite(ovt_b_) ||                    \
        std::abs(ovt_a_ - ovt_b_) > ovt_t_) {                                  \
      std::ostringstream ovt_oss_;                                             \
      ovt_oss_ << "got " << ovt_a_ << ", expected " << ovt_b_ << " (+/- "      \
               << ovt_t_ << ")";                                               \
      ::overtone::test::Fail(#a " ~= " #b, __FILE__, __LINE__, ovt_oss_.str());     \
    }                                                                          \
  } while (0)

#define OVT_MAIN() \
  int main() { return ::overtone::test::RunAll(); }

#endif  // OVT_TEST_CHECK_H_
