# Henderson et al. (2026), Table 4: replication with the history-leak bug fixed

Paper: Henderson, Omoomi, Varadarajan, Lahnala, Welch. *Examining the Utility of Self-disclosure Types for Modeling Annotators of Social Norms.* Findings of EACL 2026. https://aclanthology.org/2026.findings-eacl.8/

Code: the authors' own scripts in `/nfs/u42/alshomam/self-disclosures`. They were run unchanged apart from the bug fix and the environment fixes listed below.

## Summary

- **Their headline number reproduces only with the bug.** We ran their code with their released "similar 5 comments" embeddings. It gives 62.2 macro-F1, against the 62.6 they report.
- **With the bug fixed, the same setting drops to 58.0.** That is level with 5 random comments (57.6).
- **No sampling strategy clearly wins after the fix.** All 24 cells of Table 4 fall between 53.6 and 60.1 F1.
- **"A few similar comments are enough" no longer holds.** This was the paper's main claim about Table 4. It rests on the user embedding containing the very verdict being predicted.

## The bug

[`src/verdict_embeddings.py`](/nfs/u42/alshomam/self-disclosures/src/verdict_embeddings.py) builds each verdict's user embedding. It takes the top-k of the author's history comments most similar to the target post. Before ranking, it is meant to drop the author's comments on the target post (line 212 for comments, line 209 for sentences):

```python
author_items = [... in author_to_comments[author] if parent_id != post_id]
```

The two IDs are written in different formats, so the filter never drops anything:

- **`parent_id`** comes from the raw Reddit history. It carries a type prefix, for example `t3_a1311q`.
- **`post_id`** comes from `social_norms_clean.csv`. It is the bare ID, for example `a1311q`.

So the target verdict stays in its own author's candidate pool. Because it is a comment about the target post, it usually ranks as the most similar. It also states its own label ("Uh absolutely NTA…").

Example: verdict `eamexog` by `xormun` on post `a1311q` also appears in `amit_2018-11.json` with `parent_id = t3_a1311q`.

How big the leak is:

- In a replay over the test verdicts, the target comment ranked first in 44.6% of cases and was in the top 5 in 64.2%.
- Regenerating the k=5 embeddings with the fix changes 64.4% of them. The other 35.6% are byte-identical to the authors' released file. This confirms their pipeline reproduces exactly here, apart from the fix.

**The fix:** `parent_id.removeprefix('t3_') != post_id`, on both lines.

**Leftover leak:** the fix drops the target verdict itself, which is a top-level `t3_` comment. The author's replies further down the same post's thread are `t1_` comments, whose `parent_id` names a comment rather than the post. Those can still get into the history. About 43% of history comments are `t1_` replies (measured on one month of history). Filtering them would need `link_id`, which their precomputed embedding keys don't store.

**The random rows are not affected by this bug.** They come from `users_sbert_embeddings_random.py`, which builds one vector per author, not per verdict. They were run with the authors' original embeddings. That script also samples from the author's whole history, dataset verdicts included, so it can contain dataset verdicts, but that is a separate design choice and was left unchanged.

## Setup

- **Scripts:** `ft_bert_no_verdicts_topk.py` for the similar rows and `ft_bert_no_verdicts.py` for the random rows, with the flags from their `scripts/all_tests_5x.sh` ("TABLE 4 TESTS").
- **Model and training:**
  - all-distilroberta-v1 post encoder, fine-tuned.
  - The user embedding goes in through its own linear layer.
  - Focal loss, AdamW at lr 1e-5, batch 32, 10 epochs.
  - The checkpoint with the best validation weighted F1 is kept, and test macro-F1 is reported.
- **Split:** their situation split files (`data\splits\{train,val,test}_sit.txt`). That gives 143,416 train, 24,056 validation and 41,920 test verdicts.
- **Runs:** 5 per cell, as in the paper. Their code fixes `SEED = 1234` for every run, so the 5 runs differ only through GPU nondeterminism.
- **Hardware:** the earlier cells ran on L40S GPUs. The last 60 runs, k = 20 to 30 for all four rows, ran on 2× RTX 4090.

Changes needed to get their code running (each changed file has a `.orig` backup):

- **Bug fix:** `src/verdict_embeddings.py`, as described above.
- **Model path:** `src/ft_bert_no_verdicts.py` loaded the model from a path on their cluster. It now points at our local copy of the same snapshot (`842eaed4…`).
- **Library compatibility:** `src/utils/utils.py`, `get_samples_per_class`. Our newer `datasets` 5.x returns a column object instead of a tensor, so the labels are converted before `bincount`.
- **Packages:** `sentence-transformers`, `nltk`, `emoji`, `torch-geometric` and `evaluate` were added to the big-5 venv. Nothing else in it was changed.
- **Data:**
  - `data/` symlinks to `narval_data/data/`.
  - Training runs read from `data_train/`, because their trainer rewrites `social_chemistry_clean_with_fulltexts.csv` at startup.

## Results

Each cell is our mean over 5 runs, with the paper's value in brackets. The similar rows use the fixed code; the random rows are unaffected by the bug.

### Macro-F1 (mean ± std)

| Row | k=5 | k=10 | k=15 | k=20 | k=25 | k=30 |
|---|---|---|---|---|---|---|
| Random comments | 57.6 ± 0.3 (58.1) | 58.1 ± 0.2 (58.7) | 58.2 ± 0.5 (57.5) | 55.8 ± 2.3 (59.1) | 56.5 ± 0.3 (58.4) | 56.4 ± 0.3 (58.7) |
| Random sentences | 57.8 ± 0.3 (57.8) | 57.7 ± 0.2 (57.5) | 56.7 ± 0.1 (58.9) | 53.6 ± 0.2 (58.1) | 56.5 ± 3.9 (58.1) | 59.2 ± 2.4 (57.7) |
| Similar comments, fixed | 58.0 ± 0.8 (62.6) | 60.1 ± 0.2 (60.1) | 58.6 ± 0.7 (60.9) | 57.0 ± 1.1 (60.0) | 57.0 ± 0.8 (58.5) | 57.9 ± 1.0 (59.2) |
| Similar sentences, fixed | 58.2 ± 0.2 (57.4) | 58.4 ± 1.5 (57.8) | 58.8 ± 1.2 (58.2) | 59.5 ± 0.3 (57.4) | 59.0 ± 2.4 (57.8) | 57.6 ± 1.9 (57.0) |
| *Similar comments, bug kept* | *62.2 ± 0.2 (62.6)* | | | | | |

### Accuracy (mean)

| Row | k=5 | k=10 | k=15 | k=20 | k=25 | k=30 |
|---|---|---|---|---|---|---|
| Random comments | 71.4 (67.1) | 72.4 (67.7) | 70.4 (68.6) | 70.9 (68.6) | 71.2 (67.3) | 71.1 (68.3) |
| Random sentences | 71.4 (67.1) | 71.4 (66.3) | 70.8 (68.0) | 70.8 (67.4) | 70.6 (67.2) | 69.2 (67.2) |
| Similar comments, fixed | 68.5 (71.4) | 68.4 (69.7) | 68.9 (70.5) | 69.9 (69.2) | 70.3 (67.9) | 70.9 (68.8) |
| Similar sentences, fixed | 68.1 (67.4) | 68.5 (67.4) | 68.6 (67.8) | 69.6 (67.7) | 70.2 (68.5) | 69.7 (68.6) |
| *Similar comments, bug kept* | *69.8 (71.4)* | | | | | |

## Findings

1. **The bug explains the paper's best result.**
   - With their embeddings as released, we get 62.2 F1 against their 62.6, so the setup reproduces.
   - Fixing the comparison drops it to 58.0, a loss of 4.2 points.
   - The paper reports similar 5 comments beating random 5 comments with p < 0.0002 (permutation test). After the fix the gap is 0.4 F1. We haven't re-run the significance test.
2. **After the fix, similar comments falls below the paper at every k except k=10, which matches exactly (60.1).** At other k values it is 1.3 to 4.6 points lower.
3. **Similar sentences is the same as the paper or slightly higher after the fix (+0.6 to +2.1).**
   - It leaked less in the first place. The target verdict is split into sentences, and only some of those reach the top k.
   - So the fix changes this row less.
4. **Similar is barely ahead of random on F1.**
   - Similar comments beats random comments at every k, by 0.4 to 2.0 points.
   - Similar sentences beats random sentences by 0.4 to 5.9 points, except at k=30, where random is 1.6 points ahead.
   - The largest gaps sit on cells where random is unusually low or very noisy.
   - All 24 cells fall in a narrow band (53.6 to 60.1).
5. **Random reproduces well for k ≤ 15, but less well for k ≥ 20.**
   - For k = 5 to 15, it is within 0.7 F1 of the paper, except random sentences at k=15 (−2.2).
   - For k = 20 to 30, random comments is 1.9 to 3.3 points lower. Random sentences is 4.5 lower at k=20 and 1.5 higher at k=30.
   - Several of those cells vary a lot between runs (std 2.3 to 3.9), so they are noisy.
6. **Accuracy and F1 disagree.**
   - For k = 5 to 15, random is 1.5 to 4.0 points more accurate than similar, while matching or trailing it on F1.
   - For k = 20 to 30, the accuracy gap closes (−0.5 to +1.2).
   - Our random accuracies are also 2 to 5 points above the paper's.
   - This suggests the random-history models lean more towards the majority class, NTA (about 70% of verdicts).
   - The paper's accuracy ordering is the reverse at k=5.

## Caveats

- The leftover `t1_` leak means even the fixed similar rows can still include some of the author's own replies in the target thread. The fixed numbers are therefore an upper bound on a leak-free version.
- The 5 runs per cell share one seed, so the standard deviations show only GPU nondeterminism. They understate the real variance between seeds.
- The k = 20 to 30 cells ran on different GPUs (RTX 4090) than the earlier cells (L40S).
- We did not re-run the paper's permutation test.

## Files

- **Per-run logs:** test metrics are the last `'macro'` line of each log. They are in `/nfs/u42/alshomam/self-disclosures/logs/fixed/<row>_<k>_<comments|sentences>_<run>.log`.
- **Bug-kept control runs:** `logs/fixed/orig_similar_5_comments_<run>.log`, in the same folder.
- **Fixed verdict embeddings:** `/nfs/u42/alshomam/self-disclosures/data/final_embeddings_fixed/verdict_embeddings_{postlevel,sentlevel}_{5..30}.pkl`.
- **Embedding generation logs:** `logs/fixed/verdict_emb_*.log`, with time and peak memory.
