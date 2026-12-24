#include "trace/group_factors.hpp"

#include <map>
#include <string>
#include <string_view>
#include <utility>

#include "exceptions.hpp"
#include "form_output.hpp"
#include "theory/theory.hpp"

namespace FunKit
{
  namespace
  {
    // The product of a group's tensors in FORM. The indices are numbered as they appear, so that products that differ
    // only in the names of their indices are the same text.
    std::string form_product(const TensorTerm &term, const Group &group)
    {
      std::map<LabelId, std::string> names;
      std::string product;
      for (const TensorFactor &factor : term.factors) {
        const std::string &head = factor.head->name;
        product += (product.empty() ? "" : "*") + (head == "delta" ? "d_" : head == "eps" ? "e_" : head) + "(";
        for (std::size_t slot = 0; slot < factor.arguments.size(); ++slot) {
          const IndexKey &type = factor.head->forms[factor.form].slots[slot].index;
          const std::string &representation = group.representations[type.representation].name;
          if (representation != "fund" && representation != "adj")
            loud_throw("There are no FORM indices for the representation '" + representation + "'.");
          if (slot > 0) product += ",";
          if (const auto *component = std::get_if<Component>(&factor.arguments[slot])) {
            if (representation == "adj")
              throw InputError("The tensor '" + head + "' of group '" + group.name +
                               "' has a component of the adjoint representation, which a kernel cannot have.");
            product += std::to_string(component->value);
          } else {
            const auto label = std::get<LabelId>(factor.arguments[slot]);
            const std::string name = (representation == "adj" ? "a" : "i") + std::to_string(names.size() + 1);
            product += names.emplace(label, name).first->second;
          }
        }
        product += ")";
      }
      return product;
    }

    std::string form_program(const std::string &reduction, const std::vector<std::string> &products)
    {
      std::string program = "#-\n"
                            "Off statistics;\n"
                            "Symbols N,NA,I;\n"
                            "Dimension N;\n"
                            "AutoDeclare Indices i,j;\n"
                            "AutoDeclare Indices a = NA;\n"
                            "CFunctions T,f,d,J;\n";
      for (std::size_t n = 0; n < products.size(); ++n)
        program += "Local F" + std::to_string(n + 1) + " = " + products[n] + ";\n";
      program += ".sort\n" + reduction + "#do n = 1," + std::to_string(products.size()) +
                 "\n#write <result> \"%E;\", F`n'\n#enddo\n";
      return program;
    }

    std::vector<std::string_view> split(std::string_view text, char separator)
    {
      std::vector<std::string_view> parts;
      for (std::size_t end; (end = text.find(separator)) != std::string_view::npos; text.remove_prefix(end + 1))
        parts.push_back(text.substr(0, end));
      return parts;
    }
  } // namespace

  std::vector<ScalarId> group_factors(std::span<const ClosedTerm> terms, const Theory &theory, const FormRunner &form,
                                      ScalarPool &pool)
  {
    // Per group: the distinct products, and per term the position of its product, if it has one
    struct Products {
      std::vector<std::string> texts;
      std::map<std::string, std::size_t> positions;
      std::vector<std::pair<std::size_t, std::size_t>> uses; // term, position
    };
    std::vector<FormProgram> programs;
    std::vector<std::pair<GroupId, Products>> used;
    for (GroupId id = 0; id < theory.groups.size(); ++id) {
      const Group &group = theory.groups[id];
      Products products;
      for (std::size_t t = 0; t < terms.size(); ++t) {
        if (terms[t].groups[id].factors.empty()) continue;
        const std::string text = form_product(terms[t].groups[id], group);
        const auto [it, added] = products.positions.emplace(text, products.texts.size());
        if (added) products.texts.push_back(text);
        products.uses.emplace_back(t, it->second);
      }
      if (products.texts.empty()) continue;
      const std::string reduction = group.algebra->form_reduction(group);
      if (reduction.empty())
        throw InputError("The algebra '" + std::string(group.algebra->kind()) + "' of group '" + group.name +
                         "' cannot reduce group factors with FORM.");
      programs.push_back({"the group factors of '" + group.name + "'", form_program(reduction, products.texts)});
      used.emplace_back(id, std::move(products));
    }

    const std::vector<std::string> results = form.run(programs);
    std::vector<ScalarId> factors(terms.size(), pool.number(1));
    for (std::size_t n = 0; n < used.size(); ++n) {
      const auto &[id, products] = used[n];
      const std::map<std::string, ScalarId> symbols{{"N", theory.groups[id].rank}, {"I", pool.imag()}};
      std::vector<ScalarId> values;
      for (const std::string_view text : split(results[n], ';'))
        values.push_back(read_form_polynomial(
            text,
            [&](const std::string &name) {
              const auto symbol = symbols.find(name);
              if (symbol == symbols.end())
                loud_throw("FORM did not reduce a group factor to a number; '" + name + "' is left.");
              return symbol->second;
            },
            pool));
      if (values.size() != products.texts.size()) loud_throw("FORM returned another number of group factors.");
      for (const auto &[term, position] : products.uses)
        factors[term] = pool.mul(factors[term], values[position]);
    }
    return factors;
  }
} // namespace FunKit
