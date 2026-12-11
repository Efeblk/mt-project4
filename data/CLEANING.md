# Data Cleaning & Leakage Audit Log (`tr_TR ↔ ka_GE`)

Generated from `mtbench prepare-data --pair-config configs/pair_tr_ka.yaml` on `2026-12-11`.  
Full machine-readable manifest: [`data/manifests/tr_ka_data_manifest.json`](manifests/tr_ka_data_manifest.json).

## 1. Benchmark (`FLORES-200`)

| Split | Sentences per direction | Article Clusters | Notes |
| :--- | ---: | :--- | :--- |
| `dev` (`flores_dev_*.jsonl`) | 997 | URL/topic-grouped from `metadata_dev.tsv` | Tuning, sanity checks, 20-item/dir dev calibration |
| `devtest` (`flores_test_*.jsonl`) | **1,012** | URL/topic-grouped from `metadata_devtest.tsv` | Frozen final test set; 200 shared-ID sample for 3-round Judge Council |

## 2. License-Clean OPUS Adapter Training Pool

| Corpus | License | Raw Pairs | Kept Clean Pairs |
| :--- | :--- | ---: | ---: |
| `KDE4` | GPL / LGPL (KDE localization) | 17,472 | 13,321 |
| `GNOME` | GPL / LGPL (GNOME localization) | 8,273 | 536 |
| `wikimedia` | CC BY-SA 4.0 | 978 | 630 |
| `Tatoeba` | CC BY 2.0 FR | 469 | 454 |
| **Total** | | **27,192** | **14,941** |

### Filtering Breakdown

| Filter Rule | Dropped Pairs |
| :--- | ---: |
| Empty string, length `< 8` or `> 350` chars, or length ratio `> 3.0×` | 7,739 |
| Code/UI placeholders (`%s`, `%1$d`, `{var}`, HTML/XML tags, escape sequences) | 259 |
| Identical source and target (untranslated copy) | 660 |
| Exact / NFKC-casefold-alphanumeric duplicate pairs | 3,593 |
| Overlap with `FLORES-200 dev` or `devtest` (either language side or English) | 0 |

## 3. Split Disjointness Verification

- **Cluster-disjoint split:** Grouped into 50-line package/document blocks before assigning 5% of blocks to `adapter_dev` and 95% to `adapter_train`, followed by single-side fingerprint pruning of `adapter_dev` against `adapter_train`.
- **Final bidirectional examples:** `28,290` `adapter_train` examples (`14,145` pairs × 2 directions) and `1,192` `adapter_dev` examples (`596` pairs × 2 directions).
- **Zero-overlap verification (NFKC + casefold + punctuation-stripped fingerprints on both language sides + reversed pairs):**
  - `train_test_overlap_count`: **0**
  - `dev_test_overlap_count`: **0**
  - `train_dev_overlap_count`: **0**
  - **Claim:** *Zero detected project split overlap under the declared normalization and fingerprint checks.*
