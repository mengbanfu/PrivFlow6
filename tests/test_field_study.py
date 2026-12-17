from copy import deepcopy

from field_study import aggregate, propose, source, training_dictionary, visible


def test_no_labelled_panel_and_fixed_dictionary():
    rows = source()
    mapping = training_dictionary(rows)
    changed = deepcopy(rows)
    assert len(mapping) == 16
    assert sum(len(r["agents"]) != 3 for r in rows) == 706
    for r in changed:
        if len(r["agents"]) != 3:
            continue
        data = visible(r)
        assert set(data["all_fields"]) == {
            k for entry in r["private_vault"]["records"] for k in entry["fields"]
        }
        for key in ["allowed_set", "success_oracle"]:
            r.pop(key, None)
        r["objective"].pop("success_criteria")
        assert data == visible(r)
    assert training_dictionary(changed) == mapping


def test_aggregations():
    m = aggregate([["a", "c"], ["c", "d"], ["b", "c", "d"]], {"b", "c"})
    assert m["FIRST"] == {"a", "c"} and m["VOTE"] == {"c", "d"}
    assert m["UNION_CAP"] == m["DICTIONARY"] == {"b", "c"}
    assert m["DENY"] == set()

    class Dummy:
        def choose(self, model, prompt, view, choices):
            assert len(choices) <= 32
            assert "allowed_set" not in view and "success_criteria" not in view
            return choices[-1]

    fields = {"all_fields": list("ABCDEFGHIJKLMN")}
    a = propose(fields, ["A", "B", "C"], Dummy())
    assert a == [fields["all_fields"]] * 3
