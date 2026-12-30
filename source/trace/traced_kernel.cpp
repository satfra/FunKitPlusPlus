#include "trace/traced_kernel.hpp"

#include <algorithm>

#include "exceptions.hpp"

namespace FunKit
{
  namespace
  {
    using Complex = std::complex<double>;

    template <class T> const T &at(const std::vector<T> &values, PosIdx position)
    {
      if (position >= values.size())
        loud_throw("A traced kernel refers to position " + std::to_string(position) + " of " +
                   std::to_string(values.size()) + ".");
      return values[position];
    }

    std::vector<Complex> results_of(const std::vector<Operation> &operations, const std::vector<double> &constants,
                                    const std::vector<Complex> &inputs)
    {
      std::vector<Complex> results;
      results.reserve(operations.size());
      for (const auto &[kind, a, b, c] : operations) {
        // at() rejects results that are not there yet
        switch (kind) {
        case Operation::Kind::Constant:
          results.emplace_back(at(constants, a));
          break;
        case Operation::Kind::Input:
          results.push_back(at(inputs, a));
          break;
        case Operation::Kind::Add:
          results.push_back(at(results, a) + at(results, b));
          break;
        case Operation::Kind::Subtract:
          results.push_back(at(results, a) - at(results, b));
          break;
        case Operation::Kind::Multiply:
          results.push_back(at(results, a) * at(results, b));
          break;
        case Operation::Kind::MultiplyAdd:
          results.push_back(at(results, a) * at(results, b) + at(results, c));
          break;
        case Operation::Kind::Negate:
          results.push_back(-at(results, a));
          break;
        }
      }
      return results;
    }

    Complex value_of(const TraceResult &trace, const std::vector<Complex> &inputs)
    {
      const std::vector<Complex> results = results_of(trace.operations, trace.constants, inputs);
      Complex value = 0;
      if (trace.real) value += at(results, *trace.real);
      if (trace.imaginary) value += Complex(0, 1) * at(results, *trace.imaginary);
      return value;
    }

    // `external` is 1 if there is no such length
    Complex value_of(const TraceFromTable &trace, const std::vector<Complex> &inputs, Complex loop, Complex external)
    {
      const std::vector<Complex> results = results_of(trace.operations, trace.constants, inputs);
      Complex value = 0;
      for (const TraceFromTable::Part &part : trace.parts) {
        Complex sum = 0;
        for (std::size_t i = 0; i < part.coefficients.size(); ++i) {
          const int power = part.lowest + static_cast<int>(i);
          if (const auto &coefficient = part.coefficients[i])
            sum += at(results, *coefficient) * std::pow(loop, power) * std::pow(external, part.degree - power);
        }
        for (const PosIdx factor : part.factors)
          sum *= at(inputs, factor);
        for (const auto &[input, power] : part.inverses)
          sum *= std::pow(at(inputs, input), power);
        value += part.imaginary ? Complex(0, 1) * sum : sum;
      }
      return value;
    }

    // Whether the trace is computed without its table, see TraceFromTable::limited_inverses
    bool beyond_limit(const TraceFromTable &trace, const std::vector<Complex> &inputs, Complex loop)
    {
      return std::ranges::any_of(trace.limited_inverses, [&](PosIdx inverse) {
        return std::abs(at(inputs, inverse) * loop * loop) > trace.limit;
      });
    }
  } // namespace

  std::vector<Complex> evaluate(const TracedKernel &kernel, const EvaluationPoint &point, bool with_tables)
  {
    ScalarEvaluator scalar(kernel.scalars, point);
    std::vector<Complex> inputs, traces, outputs;
    for (const ScalarId input : kernel.inputs)
      inputs.push_back(scalar(input));
    for (std::size_t t = 0; t < kernel.traces.size(); ++t) {
      const bool has_table = with_tables && t < kernel.tables.size() && kernel.tables[t];
      if (has_table && !kernel.lengths) loud_throw("A traced kernel has tables, but no lengths.");
      if (has_table && !beyond_limit(*kernel.tables[t], inputs, scalar(kernel.lengths->loop))) {
        const Complex external = kernel.lengths->external ? scalar(*kernel.lengths->external) : 1;
        traces.push_back(value_of(*kernel.tables[t], inputs, scalar(kernel.lengths->loop), external));
      } else {
        traces.push_back(value_of(kernel.traces[t], inputs));
      }
    }
    for (const KernelOutput &output : kernel.outputs) {
      Complex sum = 0;
      for (const auto &[coefficient, trace, real_part] : output.terms) {
        const Complex value = scalar(coefficient) * at(traces, trace);
        sum += real_part ? value.real() : value;
      }
      outputs.push_back(sum);
    }
    return outputs;
  }
} // namespace FunKit
