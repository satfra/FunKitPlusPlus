#include "trace/scalar_value.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>

#include "exceptions.hpp"
#include "tensor/momentum.hpp"

namespace FunKit
{
  namespace
  {
    using Complex = std::complex<double>;

    double to_double(const Rational &r) { return static_cast<double>(r.num()) / static_cast<double>(r.den()); }

    // Integer powers by multiplication, so that real numbers stay real
    Complex power(Complex base, const Rational &exponent)
    {
      if (!exponent.is_integer()) return std::pow(base, to_double(exponent));
      Complex result = 1;
      for (std::int64_t n = std::abs(exponent.num()); n > 0; n /= 2) {
        if (n % 2 == 1) result *= base;
        base *= base;
      }
      return exponent.num() < 0 ? 1. / result : result;
    }

    using BuiltinFunction = Complex (*)(const Complex &);
    const std::map<std::string, BuiltinFunction> builtins{{"Sqrt", &std::sqrt<double>}, {"Exp", &std::exp<double>},
                                                          {"Log", &std::log<double>},   {"Sin", &std::sin<double>},
                                                          {"Cos", &std::cos<double>},   {"Tan", &std::tan<double>}};
  } // namespace

  Complex ScalarEvaluator::operator()(ScalarId scalar)
  {
    if (const auto it = known_.find(scalar); it != known_.end()) return it->second;
    const Complex value = compute(scalar);
    known_.emplace(scalar, value);
    return value;
  }

  Complex ScalarEvaluator::compute(ScalarId scalar)
  {
    const ScalarNode node = pool_.node(scalar);
    switch (node.kind) {
    case ScalarKind::Number:
      return to_double(node.number);
    case ScalarKind::Imag:
      return {0, 1};
    case ScalarKind::Symbol: {
      const std::string &name = pool_.name(node);
      if (const auto it = point_.symbols.find(name); it != point_.symbols.end()) return it->second;
      if (name == "Pi") return std::numbers::pi;
      throw InputError("The symbol '" + name + "' has no value.");
    }
    case ScalarKind::Call:
      return call(node);
    case ScalarKind::Add: {
      Complex sum = to_double(node.number);
      for (std::size_t i = 0; i < node.args.size(); ++i)
        sum += to_double(node.weights[i]) * (*this)(node.args[i]);
      return sum;
    }
    case ScalarKind::Mul: {
      Complex product = to_double(node.number);
      for (std::size_t i = 0; i < node.args.size(); ++i)
        product *= power((*this)(node.args[i]), node.weights[i]);
      return product;
    }
    case ScalarKind::Pow:
      return std::pow((*this)(node.args[0]), (*this)(node.args[1]));
    }
    loud_throw("Unknown kind of scalar.");
  }

  Complex ScalarEvaluator::call(const ScalarNode &node)
  {
    const std::string &name = pool_.name(node);
    if (std::ranges::find(scalar_product_heads, name) != scalar_product_heads.end()) {
      const std::vector<double> a = momentum(node.args[0]), b = momentum(node.args[1]);
      if (a.size() != b.size()) loud_throw("The momenta in " + name + " differ in dimension.");
      double sum = 0;
      for (std::size_t i = name == "sps" ? 1 : 0; i < a.size(); ++i)
        sum += a[i] * b[i];
      return sum;
    }

    if (name == "vec") {
      const std::vector<double> p = momentum(node.args[0]);
      const Rational component = pool_.node(node.args[1]).number;
      if (!component.is_integer() || component.num() < 0 || static_cast<std::size_t>(component.num()) >= p.size())
        loud_throw("'" + pool_.to_text(node.args[0]) + "' has no component " + component.to_string() + ".");
      return p[static_cast<std::size_t>(component.num())];
    }

    if (const auto it = point_.functions.find(name); it != point_.functions.end()) {
      std::vector<double> arguments;
      for (const ScalarId argument : node.args) {
        const Complex value = (*this)(argument);
        if (value.imag() != 0) loud_throw("The function '" + name + "' has a complex argument.");
        arguments.push_back(value.real());
      }
      return it->second(arguments);
    }
    if (name == "ArcTan") {
      const Complex x = (*this)(node.args[0]), y = (*this)(node.args[1]);
      if (x.imag() != 0 || y.imag() != 0) loud_throw("ArcTan has a complex argument.");
      return std::atan2(y.real(), x.real());
    }
    if (node.args.size() == 1) {
      if (name == "Abs") return std::abs((*this)(node.args[0]));
      if (const auto it = builtins.find(name); it != builtins.end()) return it->second((*this)(node.args[0]));
    }
    throw InputError("The function '" + name + "' has no value.");
  }

  std::vector<double> ScalarEvaluator::momentum(ScalarId argument) const
  {
    std::vector<std::string> names;
    for (const auto &[name, components] : point_.momenta)
      names.push_back(name);
    Momentum p;
    try {
      p = momentum_from(pool_, argument, names);
    } catch (const std::runtime_error &) {
      throw InputError("A momentum in '" + pool_.to_text(argument) + "' has no value.");
    }
    std::vector<double> sum;
    for (std::size_t i = 0; i < names.size(); ++i) {
      if (p.coefficients[i].is_zero()) continue;
      const std::vector<double> &components = point_.momenta.at(names[i]);
      if (sum.empty()) sum.resize(components.size(), 0);
      if (sum.size() != components.size()) loud_throw("The momenta differ in dimension.");
      for (std::size_t mu = 0; mu < sum.size(); ++mu)
        sum[mu] += to_double(p.coefficients[i]) * components[mu];
    }
    return sum;
  }
} // namespace FunKit
