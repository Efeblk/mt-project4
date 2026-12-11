from __future__ import annotations

from mtbench.config import load_pair_config
from mtbench.data import build_bidirectional_items, sample_shared_judge_ids, verify_zero_overlap
from mtbench.schemas import ParallelItem


def test_bidirectional_items_and_shared_sampling() -> None:
    pair = load_pair_config("configs/pair_tr_ka.yaml")
    rows = [
        {
            "id": i,
            "cluster_id": f"art_{i // 3}",
            "domain": "news" if i % 2 == 0 else "wiki",
            "topic": "t",
            "url": f"https://example.org/{i // 3}",
            "text_a": f"Türkçe cümle numara {i}",
            "text_b": f"ქართული წინადადება ნომერი {i}",
            "text_en": f"English sentence number {i}",
        }
        for i in range(20)
    ]
    by_dir = build_bidirectional_items(pair, rows, "test")
    assert set(by_dir.keys()) == {"tr-ka", "ka-tr"}
    assert [it.item_id for it in by_dir["tr-ka"]] == [it.item_id for it in by_dir["ka-tr"]]
    assert by_dir["tr-ka"][0].source == by_dir["ka-tr"][0].reference

    sample1 = sample_shared_judge_ids(by_dir["tr-ka"], sample_size=10, seed=42)
    sample2 = sample_shared_judge_ids(by_dir["tr-ka"], sample_size=10, seed=42)
    assert len(sample1) == 10
    assert sample1 == sample2


def test_zero_overlap_verifier_catches_leakage() -> None:
    test_items = [
        ParallelItem(
            item_id="t1", split="test", cluster_id="c1", source_lang="tr_TR", target_lang="ka_GE",
            source="O bugün eve erken geldi.", reference="ის დღეს სახლში ადრე მოვიდა."
        )
    ]
    clean_train = [
        ParallelItem(
            item_id="tr1", split="train", cluster_id="c2", source_lang="tr_TR", target_lang="ka_GE",
            source="Yarın hava güneşli olacak.", reference="ხვალ მზიანი ამინდი იქნება."
        )
    ]
    leaked_train = [
        ParallelItem(
            item_id="tr2", split="train", cluster_id="c3", source_lang="ka_GE", target_lang="tr_TR",
            source="ის დღეს სახლში ადრე მოვიდა!", reference="Başka bir çeviri."  # Punctuation-normalized match on reversed side!
        )
    ]
    assert verify_zero_overlap(clean_train, [], test_items)["passed"] is True
    assert verify_zero_overlap(leaked_train, [], test_items)["passed"] is False
