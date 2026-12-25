# Cascaded MT–LLM Chatbot for Tegalan — benchmark, evaluation data and code

This repository accompanies the article *A Cascaded Machine Translation–Large Language
Model Architecture for Multilingual Chatbot Interaction in the Under-Resourced Tegalan
Language* (submitted to **Information Processing & Management**).

It contains everything needed to verify the results reported in the article: the
evaluation benchmark, the per-case metric values behind every table and figure, the
expert ratings, and the code that produced them.

## What is here

| Path | Contents |
|---|---|
| `data/benchmark_25cases.csv` | The 25-case evaluation benchmark: context, question and reference answer in both Tegalan and Indonesian, with domain labels |
| `results/per_case_metrics.csv` | Per-case RAGAS Faithfulness, ROUGE-L (Tegalan) and ROUGE-L (Indonesian) for every configuration — the source of Tables 2–4 |
| `results/T2_automatic_metrics.csv` | Configuration-level automatic metrics with bootstrap confidence intervals (Table 2) |
| `results/T3_significance_tests.csv` | Paired permutation tests with Holm correction, by comparison family (Table 5) |
| `results/T4_human_scores.csv` | Mean expert rating per configuration (Table 3) |
| `results/T4_human_scores_per_rater.csv` | Ratings separated by rater, for the severity analysis in Section 4.6 |
| `results/T6_rerun_decoding.csv` | Re-execution of the return-translation step under four decoding settings (Table 4) |
| `results/T7_library_version_test.csv` | Library-version test on the 40 affected sentences (Section 4.4) |
| `results/T8_partial_correlations.csv` | Partial Spearman correlations with answer length as covariate (Section 4.6) |
| `code/Cascade_MT_LLM_Tegalan.ipynb` | The full pipeline: MT fine-tuning, LLM answering, back-translation, metric computation |
| `code/nilai_human.py` | Aggregates the expert rating sheets and computes quadratically weighted kappa |
| `code/cek_awal.py` | Environment and dependency check before a run |
| `code/jalankan.sh` | Batch runner for all configurations |
| `code/rahasia.env.contoh` | Template for the API/model tokens the pipeline needs (no secrets are stored in this repository) |
| `analysis/` | Standalone scripts for the re-run, the library-version test and the partial-correlation analysis |

## What is NOT here, and why

The **Tegalan–Indonesian parallel training corpus (22,539 sentence pairs) is not
included**. It is protected by registered copyright held by the authors' institution
and is subject to the terms of the Kemdiktisaintek research grant under which it was
built. It is available to researchers on reasonable request to the corresponding
author under a data use agreement.

The **fine-tuned model weights are not included** either, for the same reason: they are
derived directly from that corpus.

Everything required to check the article's claims about *evaluation* — the benchmark,
every per-case metric value, the expert ratings and the analysis code — is included.
Re-training the MT module from scratch requires the corpus and therefore requires the
request above.

## Reproducing the analyses

The analysis scripts expect to be run from the repository root and read from
`data/` and `results/`:

```bash
pip install pandas scipy numpy
python analysis/analisis_r2r3.py        # partial correlations and rater severity
```

Re-running the pipeline itself (`code/`) additionally needs a GPU, the model weights
named in the notebook, and the tokens listed in `code/rahasia.env.contoh`.

A note on reproducibility, reported in Section 4.4 of the article: the original run did
not record its library versions, device or numerical precision. Re-executing the
return-translation step with the same model, segmentation and beam width produced
substantially less repetitive degeneration than the original run (1.5% against 21.5%).
Anyone re-running this pipeline should pin and record those three things.

## Citation

If you use the benchmark or the evaluation data, please cite the article. Machine-readable
metadata is in `CITATION.cff`.

## Licence

- Code (`code/`, `analysis/`): MIT Licence — see `LICENSE`.
- Data (`data/`, `results/`): Creative Commons Attribution 4.0 International
  (CC BY 4.0) — see `LICENSE-data`.

## Funding

This work was funded by the Ministry of Higher Education, Science, and Technology
(Kemdiktisaintek) of the Republic of Indonesia under the Fundamental Research –
Regular scheme.
