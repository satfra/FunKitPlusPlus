#pragma once

#include <cassert>
#include <cstdint>
#include <exception>

namespace FunKit
{
  /**
   * @brief Carries an exception out of an OpenMP region.
   *
   * An exception that leaves an OpenMP region ends the program. So every loop body or task of the region goes through
   * run, and the thread that started the region calls rethrow after it.
   */
  class ParallelGuard
  {
  public:
    ParallelGuard() = default;
    ParallelGuard(const ParallelGuard &) = delete;
    ParallelGuard &operator=(const ParallelGuard &) = delete;
    ~ParallelGuard()
    {
      assert((!error_ || rethrown_) && "a ParallelGuard kept an exception, but rethrow was not called");
    }

    /// @brief Calls `body` and keeps the exception it throws, unless there is one already.
    template <typename Body> void run(Body &&body) noexcept
    {
      try {
        body();
      } catch (...) {
#pragma omp critical(funkit_parallel_errors)
        if (!error_) {
          error_ = std::current_exception();
          rethrown_ = false;
        }
      }
    }

    /// @brief Throws the exception that was kept, if any.
    void rethrow()
    {
      rethrown_ = true;
      if (error_) std::rethrow_exception(error_);
    }

  private:
    std::exception_ptr error_;
    bool rethrown_ = false;
  };

  /**
   * @brief Calls body(i) for all i from 0 to n - 1, in any order and spread over the OpenMP threads.
   * @param n the number of calls
   * @param chunk how many consecutive calls a thread takes at a time
   * @param parallel if false, the calling thread does everything, in order
   * @param body the loop body; calls with different i must not depend on each other
   * @throws whatever body throws; if several calls throw, one of the exceptions
   */
  template <typename Body> void parallel_for(std::int64_t n, int chunk, bool parallel, Body &&body)
  {
    ParallelGuard guard;
#pragma omp parallel for schedule(dynamic, chunk) if (parallel)
    for (std::int64_t i = 0; i < n; ++i)
      guard.run([&] { body(i); });
    guard.rethrow();
  }
} // namespace FunKit
