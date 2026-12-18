"""数据切分与 LLM-as-Judge 汇总统计。"""

import json

import pytest

import llm_judge
import split_dataset


def _row(i):
    return {
        "id": f"id{i}",
        "conversations": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": f"问题{i}"},
            {"role": "assistant", "content": "<tool_call>{}</tool_call>"},
            {"role": "tool", "content": "结果"},
            {"role": "assistant", "content": "<answer>答</answer>"},
        ],
    }


def test_to_prompt_only_keeps_system_and_first_user():
    out = split_dataset.to_prompt_only(_row(1))
    assert out == {
        "id": "id1",
        "conversations": [{"role": "system", "content": "sys"}, {"role": "user", "content": "问题1"}],
    }


def test_random_split_is_disjoint_and_deterministic():
    pool = [_row(i) for i in range(20)]
    a = split_dataset.random_split(pool, [_row(100)], rl_size=5, val_size=3, seed=7)
    b = split_dataset.random_split(pool, [_row(100)], rl_size=5, val_size=3, seed=7)
    ids = {k: [r["id"] for r in v] for k, v in a.items()}
    assert ids == {k: [r["id"] for r in v] for k, v in b.items()}
    assert (len(ids["rl"]), len(ids["sft_val"]), len(ids["sft_train"])) == (5, 3, 12)
    assert not set(ids["rl"]) & set(ids["sft_train"]) & set(ids["sft_val"])
    assert len(set(ids["rl"]) | set(ids["sft_val"]) | set(ids["sft_train"])) == 20


def test_random_split_rejects_oversized_request():
    with pytest.raises(ValueError):
        split_dataset.random_split([_row(0)], [], rl_size=1, val_size=1, seed=0)


def test_index_by_id_rejects_duplicates():
    with pytest.raises(ValueError):
        split_dataset.index_by_id([_row(1), _row(1)], "x")


def test_reuse_split_follows_reference_ids(tmp_path):
    for split, filename in split_dataset.SPLIT_FILES.items():
        ids = ["id100"] if split == "test_final" else (["id2", "id1", "missing"] if split == "rl" else [])
        (tmp_path / filename).write_text("".join(json.dumps({"id": i}) + "\n" for i in ids))
    train = split_dataset.index_by_id([_row(1), _row(2)], "train")
    test = split_dataset.index_by_id([_row(100)], "test")
    splits, missing = split_dataset.reuse_split(train, test, tmp_path)
    assert [r["id"] for r in splits["rl"]] == ["id2", "id1"]
    assert missing["rl"] == ["missing"]
    assert [r["id"] for r in splits["test_final"]] == ["id100"]


def test_summarize_scores():
    results = [{"prediction": 8, "reference": 6}, {"prediction": 7, "reference": 7}, {"prediction": 5, "reference": 6}]
    s = llm_judge.summarize_scores(results, n_bootstrap=200)
    assert s["judged_samples"] == 3
    assert (s["win"], s["tie"], s["loss"]) == (1, 1, 1)
    assert s["delta"] == pytest.approx(1 / 3, abs=1e-4)
    lo, hi = s["delta_ci95"]
    assert lo <= s["delta"] <= hi
    assert llm_judge.summarize_scores([]) == {"judged_samples": 0}
