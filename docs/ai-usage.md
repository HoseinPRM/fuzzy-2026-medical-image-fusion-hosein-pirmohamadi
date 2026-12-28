# AI-Assisted Work Disclosure

In accordance with Section 20 of the course project guidelines, this file transparently documents where AI tools assisted during development, analysis, and documentation. **The student remains solely responsible for understanding, executing, verifying, and defending every line of code, mathematical claim, experimental result, and written sentence in this repository.**

---

## Tool 1: Large Language Model Assistant (e.g., Gemini / Coding Assistant)
- **Purpose:** Concept tutoring from first principles, code refactoring/debugging assistance, drafting modular Python script templates, generating plotting layout adjustments, and improving clarity/readability of documentation and technical prose.
- **What was generated / assisted:**
  - Assisted in structuring resumable multiprocessing/checkpointing boilerplate (`export_cccid_aif.py`, `stage5_classify_classical.py`, `stage5b_colab.py`, `stage5b_dl_cccid.py`).
  - Assisted in refining publication Matplotlib styling (`stage6_paper_assets.py`, `update_fig2a_fig4.py`) and formatting plain-language documentation drafts (`README.md`, `docs/methodology.md`, `docs/final_report.md`, `data/README.md`, `results/README.md`).
  - Helped explain statistical concepts (e.g., `MAD` scaling constant `0.6745`, quantization floor $1/\sqrt{12}$, `Holm–Bonferroni`, slide-cluster bootstrap) and review `LBP` noise behavior.
- **What was modified, executed, and verified by the student:**
  - Selected datasets (`CCCID`, `Lytro`), problem formulation, experimental splits (`dev`/`test85`, `5-fold StratifiedGroupKFold` on `slide_prefix`), and research questions.
  - Executed all experiments locally and on Google Colab GPU, verified bit-exact checksums (`--selftest`), audited PNG integrity and slide-level split separation (`stage5_full_stats.py`), and cross-checked every reported metric directly against generated CSV tables.
  - Reviewed, edited, cleaned hard-coded local paths, and tested repository scripts and documentation files; independently studied and verified the underlying math and algorithmic steps.

## Tool 2: Literature Discovery Assistants (e.g., Perplexity / Google Scholar)
- **Purpose:** Identifying relevant peer-reviewed papers and public multi-focus datasets (`CCCID`, `FBHFM`, `IFS`, `MFusionJ`, `Lytro`).
- **What was generated:** Candidate paper lists and high-level reading summaries.
- **What was modified or verified by the student:** Read primary sources, verified bibliographic entries/DOIs recorded in [REFERENCES.md](../REFERENCES.md), and implemented comparison baselines from scratch.

*(Update tool names/versions if needed to match any additional tools you personally used.)*
