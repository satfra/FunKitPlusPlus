#include <algorithm>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "readers.hpp"

#include "../text.hpp"
#include "data_dir.hpp"
#include "toml11/toml.hpp"

namespace FunKit::input
{
  namespace fs = std::filesystem;

  namespace
  {
    using toml_value = toml::basic_value<toml::ordered_type_config>;

    json toml_to_json(const toml_value &value)
    {
      switch (value.type()) {
      case toml::value_t::boolean:
        return value.as_boolean();
      case toml::value_t::integer:
        return value.as_integer();
      case toml::value_t::floating:
        return value.as_floating();
      case toml::value_t::string:
        return value.as_string();
      case toml::value_t::array: {
        json array = json::array();
        for (const auto &element : value.as_array())
          array.push_back(toml_to_json(element));
        return array;
      }
      case toml::value_t::table: {
        json table = json::object();
        for (const auto &[key, element] : value.as_table())
          table[key] = toml_to_json(element);
        return table;
      }
      default:
        throw InputError("Unsupported TOML value (dates and times are not valid input): " + toml::format(value));
      }
    }

    // The entry at this path of keys, or null
    const json *find_entry(const json &tree, const std::vector<std::string> &path)
    {
      const json *entry = &tree;
      for (const std::string &key : path) {
        if (!entry->is_object() || !entry->contains(key)) return nullptr;
        entry = &entry->at(key);
      }
      return entry;
    }

    // Removes the first table with this name from the list `tree` has at `key`, also a kernel from the equations.
    // Returns whether there is one.
    bool remove_named(json &tree, const std::string &key, const json &name)
    {
      if (!tree.is_object()) return false;
      if (tree.contains(key) && tree.at(key).is_array()) {
        json &list = tree.at(key);
        const auto at = std::ranges::find_if(list, [&](const json &other) {
          return other.is_object() && other.contains("name") && other.at("name") == name;
        });
        if (at != list.end()) {
          list.erase(at);
          return true;
        }
      }
      return key == "kernel" && tree.contains("equation") && tree.at("equation").is_array() &&
             std::ranges::any_of(tree.at("equation"),
                                 [&](json &equation) { return remove_named(equation, key, name); });
    }

    // Removes this entry of a tree that has it
    void erase_entry(json &tree, const std::vector<std::string> &path)
    {
      json *table = &tree;
      for (std::size_t i = 0; i + 1 < path.size(); ++i)
        table = &table->at(path[i]);
      table->erase(path.back());
    }

    // Reads the files of an input into InputFiles
    class IncludeReader
    {
    public:
      InputFiles read(const std::string &filename)
      {
        add(filename, "");
        return std::move(result_);
      }

    private:
      using Positions = std::set<std::size_t>; // of files in InputFiles::files

      InputFiles result_;
      std::map<fs::path, Positions> known_;  // every file read, with those it includes, also through others
      std::vector<fs::path> chain_;          // the file being read and the files that include it
      std::vector<std::string> chain_names_; // parallel, as written, for messages

      // Returns the positions of the file and of those it includes
      Positions add(const std::string &name, const std::string &includer)
      {
        const fs::path path = fs::weakly_canonical(name);
        if (const auto it = std::ranges::find(chain_, path); it != chain_.end()) {
          std::string cycle;
          for (auto k = static_cast<std::size_t>(it - chain_.begin()); k < chain_.size(); ++k)
            cycle += chain_names_[k] + " -> ";
          throw InputError("The includes form a cycle: " + cycle + name + ".");
        }
        if (const auto it = known_.find(path); it != known_.end()) return it->second;

        json tree =
            includer.empty() ? read_tree(name) : prefixed("In " + includer + ": ", [&] { return read_tree(name); });
        expect_object(tree, "The input " + name);

        Positions included;
        chain_.push_back(path);
        chain_names_.push_back(name);
        if (tree.contains("include")) {
          const json &list = tree.at("include");
          const std::string expected =
              "In " + name + ": 'include' must be a list of file names, got " + describe(list) + ".";
          if (!list.is_array()) throw InputError(expected);
          for (const json &entry : list) {
            if (!entry.is_string()) throw InputError(expected);
            included.merge(add(from_file(name, entry.get<std::string>()).string(), name));
          }
          tree.erase("include");
        }
        chain_.pop_back();
        chain_names_.pop_back();

        // search_roots() resolves search paths relative to the including file: those of an included file are made
        // absolute
        if (!includer.empty() && tree.contains("search_paths") && tree.at("search_paths").is_array())
          for (json &entry : tree.at("search_paths"))
            if (entry.is_string()) entry = fs::absolute(from_file(name, entry.get<std::string>())).string();

        remove_replaced(tree, included);
        std::vector<std::string> root;
        merge(result_.merged, tree, root, name, included);
        included.insert(result_.files.size());
        result_.files.push_back({name, std::move(tree)});
        known_.emplace(path, included);
        return included;
      }

      // Removes the equations and kernels of the files at `included` whose names this one gives too
      void remove_replaced(const json &tree, const Positions &included)
      {
        for (const std::string key : {"equation", "kernel"}) {
          if (!tree.contains(key) || !tree.at(key).is_array()) continue;
          for (const json &entry : tree.at(key)) {
            if (!entry.is_object() || !entry.contains("name")) continue;
            for (const std::size_t i : included)
              if (remove_named(result_.files[i].entries, key, entry.at("name")))
                remove_named(result_.merged, key, entry.at("name"));
          }
        }
      }

      // Whether the table at `path` is replaced as a whole: [frame.name], whose lists belong together
      static bool is_definition(const std::vector<std::string> &path)
      {
        return path.size() == 2 && path.front() == "frame";
      }

      static std::string kind(const json &value)
      {
        return value.is_object() ? "a table" : value.is_array() ? "a list" : "a value";
      }

      // Merges `from`, the table at `path` in the file `name`, into the entries of the files before it. It replaces the
      // values of the files at `included`, and their frames of the same name
      void merge(json &into, const json &from, std::vector<std::string> &path, const std::string &name,
                 const Positions &included)
      {
        for (const auto &[key, value] : from.items()) {
          if (!into.contains(key)) {
            into[key] = value;
            continue;
          }
          json &existing = into.at(key);
          path.push_back(key);
          if (existing.is_object() && value.is_object() && !is_definition(path)) {
            merge(existing, value, path, name, included);
          } else if (existing.is_array() && value.is_array()) {
            existing.insert(existing.end(), value.begin(), value.end());
          } else {
            for (std::size_t i = 0; i < result_.files.size(); ++i) {
              InputFiles::File &file = result_.files[i];
              if (!find_entry(file.entries, path)) continue;
              if (!included.contains(i)) {
                const std::string entry = "'" + join(path, ".") + "' is ";
                if (kind(existing) == kind(value))
                  throw InputError(entry + "given twice, in " + file.name + " and in " + name + ".");
                throw InputError(entry + kind(existing) + " in " + file.name + ", but " + kind(value) + " in " + name +
                                 ".");
              }
              erase_entry(file.entries, path);
            }
            existing = value;
          }
          path.pop_back();
        }
      }
    };
  } // namespace

  std::vector<std::string> InputFiles::giving(const std::vector<std::string> &path) const
  {
    std::vector<std::string> names;
    for (const File &file : files)
      if (find_entry(file.entries, path)) names.push_back(file.name);
    return names;
  }

  std::string InputFiles::where(const std::vector<std::string> &keys) const
  {
    std::vector<std::string> names;
    for (const File &file : files)
      if (std::ranges::any_of(keys, [&](const std::string &key) { return file.entries.contains(key); }))
        names.push_back(file.name);
    if (names.empty() || names.front() == files.back().name) return "";
    return "In " + join(names, " or ") + ": ";
  }

  std::string InputFiles::where_in(const File &file) const
  {
    return &file == &files.back() ? "" : "In " + file.name + ": ";
  }

  json read_tree(const std::string &filename)
  {
    // Binary: toml11 sizes its buffer by tellg, which text mode undercounts on Windows (CRLF -> LF)
    std::ifstream file(filename, std::ios::binary);
    if (!file) throw InputError("Cannot open input file '" + filename + "'.");
    try {
      if (filename.ends_with(".json")) return json::parse(file);
      if (filename.ends_with(".toml")) return toml_to_json(toml::parse<toml::ordered_type_config>(file, filename));
    } catch (const json::exception &error) {
      throw InputError("'" + filename + "' is not valid JSON: " + error.what());
    } catch (const toml::exception &error) {
      throw InputError("'" + filename + "' is not valid TOML:\n" + error.what());
    }
    throw InputError("Unsupported file format of '" + filename + "'. Please use .json or .toml files.");
  }

  fs::path from_file(const std::string &filename, const std::string &path)
  {
    return (fs::path(filename).parent_path() / path).lexically_normal();
  }

  InputFiles read_files(const std::string &filename) { return IncludeReader().read(filename); }

  std::vector<fs::path> search_roots(const json &data, const std::string &filename)
  {
    std::vector<fs::path> roots;
    if (data.contains("search_paths"))
      for (const json &entry : expect_array(data.at("search_paths"), "'search_paths'"))
        roots.push_back(from_file(filename, as_string(entry, "Each entry of 'search_paths'")));
    roots.push_back(fs::path(filename).parent_path());
    roots.push_back(data_dir());
    return roots;
  }

  fs::path find_file(const std::string &name, const std::string &kind, const std::string &directory,
                     const std::vector<fs::path> &roots)
  {
    std::string searched;
    for (const fs::path &root : roots) {
      searched += (searched.empty() ? "" : ", ") + (root / directory).string();
      for (const char *extension : {".toml", ".json"}) {
        const fs::path path = root / directory / (name + extension);
        if (fs::is_regular_file(path)) return path;
      }
    }
    throw InputError("there is no " + kind + " '" + name + "': the input has no [" + kind + "." + name +
                     "], and there is no " + name + ".toml or " + name + ".json in " + searched + ".");
  }
} // namespace FunKit::input
