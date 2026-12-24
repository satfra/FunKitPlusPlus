#include "io.hpp"

#include <algorithm>
#include <cstdlib>
#include <format>
#include <map>
#include <string>
#include <utility>

#include "exceptions.hpp"
#include "parse.hpp"
#include "text.hpp"

namespace FunKit
{
  namespace
  {
    using LegNames = std::map<Idx, std::string>;

    void append_object(const Setup &setup, const Object &object, const LegNames &names, std::string &os)
    {
      const auto sidx_text = [&](Idx sidx) {
        const auto name = names.find(std::abs(sidx));
        return name == names.end() ? sidx_to_string(sidx) : (sidx < 0 ? "-" : "") + name->second;
      };
      os += setup.idx_to_type(object.type) + "[{" +
            join(object.legs, ",", [&](const LegT &leg) { return setup.idx_to_field(leg.first); }) + "},{" +
            join(object.legs, ",", [&](const LegT &leg) { return sidx_text(leg.second); }) + "}]";
    }

    // Names for all superindices of the term if the open ones have names: the others are a, b, ... in the order they
    // appear, but for the names that are taken
    LegNames with_closed(const LegNames &open, const FTerm &term)
    {
      LegNames names = open;
      if (open.empty()) return names;
      const auto is_taken = [&](const std::string &text) {
        return std::ranges::any_of(open, [&](const auto &leg) { return leg.second == text; });
      };
      Idx letter = 0;
      for (const Object &object : term)
        for (const LegT &leg : object.legs) {
          const auto [name, is_new] = names.try_emplace(std::abs(leg.second));
          if (!is_new) continue;
          do
            name->second = sidx_to_string(++letter);
          while (is_taken(name->second));
        }
      return names;
    }
  } // namespace

  void print(const Setup &setup, const Object &object, std::string &os) { append_object(setup, object, {}, os); }
  void print(const Setup &setup, const Object &object, std::ostream &os)
  {
    std::string os_str;
    print(setup, object, os_str);
    os << os_str;
  }

  namespace
  {
    // Writes `text`, then the terms, each appended by `append(term, coefficient, text)`, with commas between them. The
    // text goes to `os` whenever it gets long, so that a large equation is never in memory as text.
    template <typename Coefficient, typename Append>
    void write_terms(const FEq &feq, const Coefficient &coefficient, std::string text, const Append &append,
                     std::ostream &os)
    {
      for (std::size_t t = 0; t < feq.size(); ++t) {
        if (t > 0) text += ",";
        append(feq[t], coefficient(t), text);
        if (text.size() > 8e6) {
          os << text;
          text.clear();
        }
      }
      os << text;
    }

    // The coefficient of a term times its symbolic factor
    auto full_coefficients(const EquationResult &result)
    {
      return [&](std::size_t t) { return product_text(result.terms[t].value, result.factors[t], result.pool); };
    }

    void append_term(const Setup &setup, const FTerm &term, const std::string &coefficient, const LegNames &open,
                     std::string &os)
    {
      const LegNames names = with_closed(open, term);
      os += "FTerm[" + coefficient;
      for (const auto &obj : term) {
        os += ",";
        append_object(setup, obj, names, os);
      }
      os += "]";
    }

    template <typename Coefficient>
    void write_equation(const Setup &setup, const FEq &feq, const Coefficient &coefficient, const LegNames &names,
                        std::ostream &os)
    {
      write_terms(
          feq, coefficient, "FEq[",
          [&](const FTerm &term, const std::string &value, std::string &text) {
            text += "\n  ";
            append_term(setup, term, value, names, text);
          },
          os);
      os << "\n ]";
    }
  } // namespace

  void print(const Setup &setup, const FTerm &term, std::string &os)
  {
    append_term(setup, term, term.value.to_string(), {}, os);
  }
  void print(const Setup &setup, const FTerm &term, std::ostream &os)
  {
    std::string os_str;
    print(setup, term, os_str);
    os << os_str;
  }

  void print(const Setup &setup, const FEq &feq, std::string &os)
  {
    os += "FEq[";
    for (const auto &term : feq) {
      os += "\n  ";
      print(setup, term, os);
      if (&term != &feq.back()) os += ",";
    }
    os += "\n ]";
  }
  void print(const Setup &setup, const FEq &feq, std::ostream &os)
  {
    write_equation(setup, feq, [&](std::size_t t) { return feq[t].value.to_string(); }, {}, os);
  }
  void print(const Setup &setup, const EquationResult &result, std::ostream &os)
  {
    write_equation(setup, result.terms, full_coefficients(result), result.spec->leg_names, os);
  }

  namespace
  {
    // Minimal JSON string escaping (quote, backslash, control characters);
    // field/type names are plain identifiers, but the input file is a user path
    std::string escape_json(const std::string &s)
    {
      std::string out;
      out.reserve(s.size());
      for (const char c : s) {
        switch (c) {
        case '"':
          out += "\\\"";
          break;
        case '\\':
          out += "\\\\";
          break;
        case '\n':
          out += "\\n";
          break;
        case '\t':
          out += "\\t";
          break;
        case '\r':
          out += "\\r";
          break;
        default:
          if (static_cast<unsigned char>(c) < 0x20)
            std::format_to(std::back_inserter(out), "\\u{:04x}", static_cast<unsigned>(c));
          else
            out += c;
        }
      }
      return out;
    }

    void append_json_header(const Input &input, const LegNames &names, std::string &os)
    {
      os += "{\n \"funkit_output_version\": 2,\n";
      os += " \"input_file\": \"" + escape_json(input.file) + "\",\n";
      std::format_to(std::back_inserter(os),
                     " \"stages\": {{\"derivatives\": true, \"truncate\": {}, \"simplify\": {}}},\n",
                     input.options.truncate, input.options.simplify);
      if (!names.empty())
        os +=
            " \"legs\": {" +
            join(names, ", ", [](const auto &leg) { return "\"" + leg.second + "\": " + std::to_string(leg.first); }) +
            "},\n";
      os += " \"equation\": [";
    }

    void append_json_term(const Setup &setup, const FTerm &term, const std::string &coefficient, std::string &os)
    {
      // Exact: an integer is a JSON number, all else a string such as "-1/2" or "g^2/2"
      const bool is_integer =
          coefficient.find_first_not_of("0123456789", coefficient.starts_with('-')) == std::string::npos;
      const std::string quote = is_integer ? "" : "\"";
      os += "\n  [{\"prefactor\": " + quote + coefficient + quote + "}";
      for (const auto &obj : term) {
        os += ",\n   {\"type\": \"" + setup.idx_to_type(obj.type) + "\", \"legs\": [";
        for (const auto &leg : obj.legs) {
          std::format_to(std::back_inserter(os), "[\"{}\",{}]", setup.idx_to_field(leg.first), leg.second);
          if (&leg != &obj.legs.back()) os += ",";
        }
        os += "]}";
      }
      os += "]";
    }
  } // namespace

  void print_json(const Input &input, const EquationResult &result, std::ostream &os)
  {
    std::string header;
    append_json_header(input, result.spec->leg_names, header);
    write_terms(
        result.terms, full_coefficients(result), std::move(header),
        [&](const FTerm &term, const std::string &coefficient, std::string &text) {
          append_json_term(input.setup, term, coefficient, text);
        },
        os);
    os << "\n ]\n}\n";
  }

  void print(const Setup &setup, std::ostream &os)
  {
    // One entry per line, aligned
    const std::string next_line = ",\n" + std::string(19, ' ');

    KeyT type = predef_correlation_functions;
    os << "Setup:\n  objects:        [" << join(setup.objects, next_line, [&](const std::string &name) {
      const std::string text = name + " (cf:" + std::to_string(int(setup.is_correlation_function(type))) +
                               " of:" + std::to_string(int(setup.is_ordered_object(type))) +
                               " io:" + std::to_string(int(setup.is_indexed_object(type))) + ")";
      ++type;
      return text;
    });

    // phi[p,{indices}] for a single field, [psibar,{indices},psi,{indices}] for a pair
    const auto fields_text = [](const std::pair<Field, Field> &fields) {
      const auto indices = [](const Field &field) {
        return field.indices.empty() ? "" : ",{" + join(field.indices, ",") + "}";
      };
      const auto &[first, second] = fields;
      if (second.name.empty()) return first.name + "[p" + indices(first) + "]";
      return "[" + first.name + indices(first) + "," + second.name + indices(second) + "]";
    };
    os << "]\n  commuting:      [" << join(setup.commuting_fields, next_line, fields_text);
    os << "]\n  grassmann:      [" << join(setup.grassmann_fields, next_line, fields_text) << "]";

    const auto &table = setup.truncation.m_truncation_table; // the rules of Field, then of each object type
    if (table.empty()) return;
    const auto names = [&](const std::vector<FieldIdx> &rule) {
      return join(rule, ",", [&](FieldIdx field) { return setup.idx_to_field(field); });
    };
    // For a type that is not limited to some fields
    const auto summary = [](const std::vector<std::vector<FieldIdx>> &rules) -> std::string {
      return rules.empty() ? "all" : rules.front().empty() ? "none" : "";
    };
    const std::string field_summary = summary(table[0]);
    os << "\n  Truncation:\n    Field:        " << (field_summary.empty() ? join(table[0], ",", names) : field_summary);
    for (KeyT t = 0; t + 1 < std::ssize(table); ++t) {
      const std::string name = setup.idx_to_type(t);
      os << "\n    " << name << ": " << std::string(name.size() < 12 ? 12 - name.size() : 0, ' ');
      if (const std::string text = summary(table[t + 1]); !text.empty()) {
        os << text;
        continue;
      }
      std::size_t width = 0; // of the current line
      for (const auto &rule : table[t + 1]) {
        const std::string text = "[" + names(rule) + "]" + (&rule != &table[t + 1].back() ? "," : "");
        os << text;
        width += text.size();
        if (width > 80) {
          os << "\n               ";
          width = 0;
        }
      }
    }
  }

  void print(const Symmetries &symmetries, std::ostream &os)
  {
    if (symmetries.empty()) return;
    os << "Symmetries:\n";
    for (const Symmetry &symmetry : symmetries.m_symmetries) {
      os << "  ";
      for (const std::vector<Idx> &cycle : symmetry.cycles)
        os << "(" << join_numbers(cycle, " ") << ")";
      os << " -> " << (!symmetry.factor ? "sign of the fields" : *symmetry.factor < 0 ? "-1" : "+1") << "\n";
    }
    for (const std::vector<Idx> &exchange : symmetries.m_exchanges)
      os << "  exchange " << join_numbers(exchange, ", ") << "\n";
  }
} // namespace FunKit
