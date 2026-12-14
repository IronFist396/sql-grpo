from sql_grpo.compare import order_matters, results_match


def test_unordered_multiset():
    assert results_match([(1,), (2,)], [(2,), (1,)], order_matters=False)
    assert not results_match([(1,), (1,)], [(1,), (2,)], order_matters=False)


def test_duplicates_count():
    assert not results_match([(1,), (1,), (2,)], [(1,), (2,), (2,)], order_matters=False)
    assert not results_match([(1,)], [(1,), (1,)], order_matters=False)


def test_ordered():
    assert results_match([(1,), (2,)], [(1,), (2,)], order_matters=True)
    assert not results_match([(2,), (1,)], [(1,), (2,)], order_matters=True)


def test_float_rounding_and_int_float_equality():
    assert results_match([(1.00001,)], [(1.0,)], order_matters=False)
    assert results_match([(3,)], [(3.0,)], order_matters=False)
    assert not results_match([(1.001,)], [(1.0,)], order_matters=False)


def test_strings_stripped_none_kept():
    assert results_match([(" a ", None)], [("a", None)], order_matters=False)
    assert not results_match([(None,)], [("",)], order_matters=False)


def test_empty_vs_empty():
    assert results_match([], [], order_matters=False)
    assert not results_match([], [(1,)], order_matters=False)


def test_swapped_columns_match():
    gold = [("Alice", 30), ("Bob", 25)]
    pred = [(25, "Bob"), (30, "Alice")]
    assert results_match(pred, gold, order_matters=False)
    assert results_match([(30, "Alice"), (25, "Bob")], gold, order_matters=True)


def test_swapped_columns_must_keep_row_pairing():
    gold = [("a", 1), ("b", 2)]
    pred = [(2, "a"), (1, "b")]  # same column multisets, wrong pairing
    assert not results_match(pred, gold, order_matters=False)


def test_extra_or_missing_column_mismatch():
    assert not results_match([("Alice", 30)], [("Alice",)], order_matters=False)
    assert not results_match([("Alice",)], [("Alice", 30)], order_matters=False)


def test_same_valued_columns():
    assert results_match([(1, 1), (2, 2)], [(1, 1), (2, 2)], order_matters=False)


def test_order_matters_detection():
    assert order_matters("SELECT a FROM t ORDER  BY a")
    assert order_matters("select a from t order\nby a desc")
    assert not order_matters("SELECT border_by FROM t")
