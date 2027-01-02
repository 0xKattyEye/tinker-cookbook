"""Equivalence, edge-case, and regression tests for logtree HTML/JSON/table rendering."""

from __future__ import annotations

import pandas as pd

from tinker_cookbook.utils import logtree
from tinker_cookbook.utils.logtree import Node, Trace


def test_body_html_unwrapped_preserves_literal_body_substrings() -> None:
    """wrap_body=False must not drop logged content lines containing '<body' or '</body>'."""
    trace = Trace("HTML Snippet Test", None, False)
    trace.root.children.append(Node("h1", {"class": "lt-title"}, ["Snippet"]))
    trace.root.children.append(Node("div", {}, ["<div>\n<body>inner</body>\n</div>\n"]))
    trace.root.children.append(Node("p", {"class": "lt-p"}, ["Closing tag </body> inside text"]))

    unwrapped = trace.body_html(wrap_body=False)
    assert "<body>inner</body>" in unwrapped
    assert "Closing tag </body> inside text" in unwrapped
    assert not unwrapped.startswith('<body class="lt-root">')
    assert not unwrapped.endswith("</body>\n")


def test_body_html_wrapped_vs_unwrapped_equivalence() -> None:
    trace = Trace("Report", None, False)
    trace.root.children.append(Node("h1", {"class": "lt-title"}, ["Report"]))
    sec = Node("section", {"class": "lt-section"})
    sec.children.append(Node("h2", {"class": "lt-h2"}, ["Section"]))
    sec.children.append(Node("p", {"class": "lt-p"}, ["a", "b"]))
    trace.root.children.append(sec)

    wrapped = trace.body_html(wrap_body=True)
    unwrapped = trace.body_html(wrap_body=False)
    assert wrapped == f'<body class="lt-root">\n{unwrapped}</body>\n'

    empty_trace = Trace("Empty", None, False)
    assert empty_trace.body_html(wrap_body=False) == ""
    assert empty_trace.body_html(wrap_body=True) == '<body class="lt-root"></body>\n'


def test_node_to_html_edge_cases() -> None:
    # Empty node
    assert Node("br").to_html() == "<br></br>\n"

    # Single text node
    assert Node("p", {"class": "lt-p"}, ["hello"]).to_html() == '<p class="lt-p">hello</p>\n'

    # Multiple text children (including HTML-like substrings and NUL byte)
    n_multi = Node("p", {}, ["part1", "\x00", "part2"])
    assert n_multi.to_html() == "<p>part1\x00part2</p>\n"

    # Attribute escaping
    n_attr = Node("div", {"data-val": 'a "quoted" & <tag>'}, ["x"])
    assert n_attr.to_html() == '<div data-val="a &quot;quoted&quot; &amp; &lt;tag&gt;">x</div>\n'

    # Deep indentation beyond cache size (>= 32)
    deep = Node("span", {}, ["leaf"]).to_html(indent=40)
    assert deep == ("  " * 40) + "<span>leaf</span>\n"

    # Mixed string and Node children
    mixed = Node("div", {}, ["prefix\n", Node("span", {}, ["mid"]), "suffix\n"])
    assert mixed.to_html() == "<div>\nprefix\n  <span>mid</span>\nsuffix\n</div>\n"


def test_node_to_dict_isolation_and_data_omission() -> None:
    node = Node("div", {"class": "box"}, ["raw html", Node("span", {}, ["text"])])
    d = node.to_dict()
    assert d == {
        "tag": "div",
        "attrs": {"class": "box"},
        "children": ["raw html", {"tag": "span", "attrs": {}, "children": ["text"]}],
    }
    d["attrs"]["class"] = "mutated"
    assert node.attrs["class"] == "box"

    node_with_data = Node("div", {}, ["<table>raw</table>"], data={"rows": 3})
    assert node_with_data.to_dict() == {
        "tag": "div",
        "attrs": {},
        "children": [],
        "data": {"rows": 3},
    }


def test_dataframe_table_matches_list_of_dicts_exactly() -> None:
    df = pd.DataFrame(
        {
            "name": ["Alice & Bob", "Charlie <x>", ""],
            "score": [95, 87, 0],
            "ratio": [0.5, 1.25, 0.0],
        }
    )

    with logtree.init_trace("Trace", path=None) as t_df:
        logtree.table(df, caption="Scores & Stats")

    with logtree.init_trace("Trace", path=None) as t_dicts:
        logtree.table(df.to_dict("records"), caption="Scores & Stats")

    assert t_df.to_dict()["root"] == t_dicts.to_dict()["root"]
    assert t_df.body_html(wrap_body=True) == t_dicts.body_html(wrap_body=True)

    # Empty DataFrame emits nothing (matching df.to_dict("records") == [])
    empty_df = pd.DataFrame(columns=["a", "b"])
    with logtree.init_trace("Empty", path=None) as t_empty:
        logtree.table(empty_df, caption="Should not appear")
    assert "<table" not in t_empty.body_html()
    assert "Should not appear" not in t_empty.body_html()

    # Non-string column names
    int_col_df = pd.DataFrame([[1, 2], [3, 4]])
    with logtree.init_trace("IntCols", path=None) as t_int:
        logtree.table(int_col_df)
    assert "<th>0</th>" in t_int.body_html()
    assert "<td>4</td>" in t_int.body_html()


def test_list_of_dicts_missing_keys_and_empty_strings() -> None:
    rows = [
        {"a": "", "b": 1},
        {"a": "ok"},  # missing "b"
    ]
    with logtree.init_trace("ListDicts", path=None) as trace:
        logtree.table(rows)
    html = trace.body_html()
    assert "      <tr>\n        <td></td>\n        <td>1</td>\n      </tr>" in html
    assert "      <tr>\n        <td>ok</td>\n        <td></td>\n      </tr>" in html
