#include "application/source_ast.hpp"

#include <stdexcept>
#include <unordered_map>

namespace proofline::bindings::source {
namespace py = pybind11;
using namespace proofline::semantics;
using namespace proofline::semantics::python;

namespace {

struct Layout {
    std::string kind;
    std::vector<std::pair<py::object, std::string>> fields;
    Node* token{};
};

// Use the parser's public ASDL field order. The nodes built by ast.parse
// own their attributes in __dict__; no Python node escapes this import.
class Import {
public:
    Import(const SourceMap& map, std::size_t id, std::string_view text, Detail detail)
        : map_(map),
          id_(id),
          text_(text),
          detail_(detail) {}

    SyntaxTree
    run(py::handle root) {
        visit(root);
        if (tree_.root().kind != "Module")
            throw std::invalid_argument(map_.path + ": expected an ast.Module");
        return std::move(tree_);
    }

private:
    const SourceMap& map_;
    std::size_t id_;
    std::string_view text_;
    Detail detail_;
    SyntaxTree tree_;
    std::unordered_map<PyTypeObject*, Layout> layouts_;
    const py::str line_{"lineno"}, column_{"col_offset"}, end_line_{"end_lineno"},
        end_column_{"end_col_offset"};

    Layout&
    layout(py::handle item) {
        PyTypeObject* key = Py_TYPE(item.ptr());
        const auto [it, fresh] = layouts_.try_emplace(key);
        if (fresh) {
            const py::handle type(reinterpret_cast<PyObject*>(key));
            Layout& result = it->second;
            result.kind = type.attr("__name__").cast<std::string>();
            for (const py::handle key : type.attr("_fields").cast<py::tuple>()) {
                std::string name = py::cast<std::string>(key);
                if (detail_ == Detail::Bodies || declaration_field(result.kind, name))
                    result.fields.emplace_back(
                        py::reinterpret_borrow<py::object>(key),
                        std::move(name)
                    );
            }
        }
        return it->second;
    }

    // The parser reports line/column in decoded UTF-8 bytes. Missing
    // positions on e.g. Load, operator tokens, arguments and comprehensions
    // are distinct from position zero. Give the Module the entire file.
    SourceSpan
    span(PyObject* dict, const std::string& kind) const {
        if (kind == "Module")
            return {id_, 0, text_.size()};
        const auto integer = [dict](const py::str& key) -> std::size_t {
            PyObject* value = PyDict_GetItemWithError(dict, key.ptr());
            return value && PyLong_Check(value) ? PyLong_AsSize_t(value) : 0;
        };
        const std::size_t line = integer(line_);
        if (!line)
            return {};
        const std::size_t last = integer(end_line_);
        const auto begin = map_.offset({line, integer(column_)});
        const auto end = last ? map_.offset({last, integer(end_column_)}) : begin;
        return {id_, begin, end};
    }

    std::size_t
    prefix(const Node& node) const {
        const Node* decorator = node.first("decorator_list");
        if (!decorator || !decorator->location.known())
            return 0;
        // Parenthesized and multiline decorators can start on a different
        // line from their first AST token. Include the actual '@' token.
        auto line = map_.position(decorator->location.begin).line;
        while (line) {
            std::size_t i = map_.lines[--line];
            while (i < text_.size() && (text_[i] == ' ' || text_[i] == '\t' || text_[i] == '\f'))
                ++i;
            if (i < node.location.begin && text_[i] == '@')
                return node.location.begin - i;
        }
        return 0;
    }

    Node*
    visit(py::handle item) {
        Layout& spec = layout(item);
        if (spec.token)
            return spec.token;
        const py::dict attributes = item.attr("__dict__").cast<py::dict>();
        Node& node = tree_.add(spec.kind, span(attributes.ptr(), spec.kind));
        if (spec.fields.empty() && !node.location.known())
            spec.token = &node;
        node.fields.reserve(spec.fields.size() + (spec.kind == "Constant"));
        for (const auto& [key, name] : spec.fields) {
            PyObject* raw = PyDict_GetItemWithError(attributes.ptr(), key.ptr());
            if (!raw) {
                if (PyErr_Occurred())
                    throw py::error_already_set();
                continue;
            }
            const py::handle value(raw);
            const bool literal = spec.kind == "Constant" && name == "value";
            if (!literal && (value.is_none() || (PyList_Check(raw) && PyList_GET_SIZE(raw) == 0)))
                continue;
            Field& field = node.fields.emplace_back();
            field.name = name;
            if (literal) {
                // Escaped lone surrogates are valid inside a Python string
                // literal. The original source span always preserves spelling.
                if (PyUnicode_Check(raw)) {
                    const py::bytes bytes = value.attr("encode")("utf-8", "backslashreplace");
                    field.value = bytes.cast<std::string>();
                } else {
                    field.value = py::repr(value).cast<std::string>();
                }
                node.fields.push_back({"value_type", Py_TYPE(raw)->tp_name});
            } else if (PyList_Check(raw)) {
                const py::list list = py::reinterpret_borrow<py::list>(value);
                if (name == "names" && (spec.kind == "Global" || spec.kind == "Nonlocal")) {
                    auto& names = field.value.emplace<Field::Names>();
                    for (py::handle child : list)
                        names.push_back(py::cast<std::string>(child));
                } else if (list.size() == 1) {
                    field.value = list[0].is_none() ? nullptr : visit(list[0]);
                } else {
                    auto& nodes = field.value.emplace<Field::Children>();
                    nodes.reserve(list.size());
                    for (py::handle child : list)
                        nodes.push_back(child.is_none() ? nullptr : visit(child));
                }
            } else if (PyUnicode_Check(raw) || PyLong_Check(raw)) {
                field.value = py::str(value).cast<std::string>();
            } else {
                field.value = visit(value);
            }
        }
        node.decorator_prefix = prefix(node);
        return &node;
    }
};

} // namespace

SyntaxTree
import_tree(
    py::handle tree,
    const SourceMap& file,
    std::size_t id,
    std::string_view text,
    Detail detail
) {
    return Import(file, id, text, detail).run(tree);
}

} // namespace proofline::bindings::source
