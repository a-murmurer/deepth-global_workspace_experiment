# deepth — Broadcast Source Experiment on DeepSeek-R1-Distill-Qwen-1.5B

Broadcast source experimental suite for mechanistic interpretability on DeepSeek-R1-Distill-Qwen-1.5B (28 layers, 1536 hidden dims).

## Research Question

Can we inject information from one layer's residual stream into downstream layers?
- **Simple broadcast**: `h_t ← h_t + α · h_s` (blind, all 1536 dims)
- **SVD-weighted broadcast**: `h_t ← h_t + α · V_k V_k^T · h_s` (constrained to top-k right singular directions of J_l)

## Key Findings

1. **Safe zone**: L8-L13 are the only layers where broadcast doesn't collapse accuracy. Optimal single source: **L12**.
2. **SVD-k4**: 6/7 layers outperform simple broadcast; L7 goes from -2086 (disaster) to +283 (actual improvement).
3. **Dual source (L12+L13)**: Near-linear additivity of signals. Rank improvement ≈ sum of individual sources.
4. **Information ceiling**: 3+ sources collapse accuracy to 0%. Residual stream can't tolerate >2 concurrent broadcasts.
5. **α=0.05**: Critical threshold — going beyond damages accuracy.

## Project Structure

```
deepth/
├── README.md
├── deepth.py                    # Core: HookedModel + VJPJacobianLens
├── broadcast_search.py          # Single source broadcast (L3-L24, 18 layers)
├── dual_source_broadcast_v2.py  # Dual source experiments (ablation, α-scan, k-scan)
├── quad_source_broadcast.py     # Quad source (L10-L13 joint broadcast)
├── dual_supplement.py           # Lightweight supplement experiments (5 texts)
├── validate_svd_weighted_broadcast.py  # SVD-weighted broadcast core
├── validate_vjp_vs_broadcast.py # VJP norm vs broadcast effect correlation
├── evaluate_intervention.py     # Intervention evaluation framework
├── intervene.py                 # Hook-based activation intervention v2
├── gen_full_report.py           # Auto-generate report (markdown + docx)
├── gen_report_docx.py           # Legacy report generator
├── plot_broadcast_results.py    # 4-panel summary plots
├── plot_combined_profile.py     # Combined profile plot
├── test_texts.txt               # 20 Chinese factual prompts
├── outputs/                     # Experiment results + generated figures
│   ├── *.json                   # Experimental data
│   ├── *.png                    # Summary figures
│   ├── BROADCAST_SOURCE_REPORT_v2.md   # Full report (markdown)
│   └── BROADCAST_SOURCE_REPORT_v2.docx # Full report (Word, embedded figures)
└── rubbish/                     # Deprecated/archived scripts and old outputs
```

## Requirements

- Python 3.10+
- PyTorch
- transformers (HuggingFace)
- matplotlib, scipy, python-docx
- Noto Sans CJK font (for Chinese text in plots)

## Quick Start

```bash
# 1. Compute VJP Jacobian lens (16 directions, ~3-5 min on CPU)
python deepth.py

# 2. Run single source broadcast search (L3-L24)
python broadcast_search.py

# 3. SVD-weighted broadcast comparison
python validate_svd_weighted_broadcast.py

# 4. Dual source experiments
python dual_source_broadcast_v2.py
python dual_supplement.py

# 5. Quad source exploration
python quad_source_broadcast.py

# 6. Generate report
python gen_full_report.py
```

## Citation

If you use this code for your research, please cite:
- [Anthropic 2026 — Global Workspace](https://transformer-circuits.pub/2026/workspace/index.html)
- [Lindsey et al. — Verbalizable Representations Form a Global Workspace](https://transformer-circuits.pub/2026/workspace/index.html)
