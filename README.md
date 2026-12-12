# Web & Data Science Project, Politecnico di Milano (A.Y. 2026/27)
# CHESS BLUNDERS & LLMs - Human Blunder Analysis & LLM Chess Reasoning Benchmark
An end-to-end data engineering and evaluation pipeline built on Lichess rated games to analyze human mistake patterns across skill levels and to benchmark Large Language Models (LLMs) on zero-shot chess move selection from raw FEN strings.

---

## Research Questions
1. **Human Error Dynamics:** How do blunder rates (```Centipawn Loss > 200```) and the timing of the first critical mistake vary across player Elo brackets (`Beginner` to `Master`) and game phases (`Opening`, `Middlegame`, `Endgame`)?
2. **LLM Spatial & Tactical Reasoning:** Can zero-shot LLMs — comparing a frontier cloud model (`gemini-3.5-flash-lite`) against a quantized open-weights model (`Qwen/Qwen2.5-7B-Instruct`) — parse raw FEN states to output legal moves, match Stockfish's top choice, and avoid human "game-flipping" blunders?

---

## Repository Structure

```text
├── README.md                            # Project overview, setup, and reproduction guide
├── requirements.txt                     # Python dependencies
├── notebooks/
│   ├── 1_EDA_and_Benchmark_Creation.ipynb  # Streaming PGN filtering, Parquet ETL, EDA, and benchmark sampling
│   └── 2_LLM_Evaluation_and_Results.ipynb  # Cloud & local LLM inference, Stockfish scoring, and visualization
├── data/
│   ├── llm_benchmark_positions.csv      # Stratified 500-position evaluation benchmark (250 Traps, 250 Standard)
│   ├── results_gemini_flash_lite.csv    # Evaluation outputs & Stockfish metrics for Gemini 3.5 Flash-Lite
│   └── results_local_qwen.csv           # Evaluation outputs & Stockfish metrics for Qwen2.5-7B-Instruct
├── latex/
│   ├── ai_use_and_error_analysis.tex    # AI disclosure, verification protocol, and error analysis
│   └── technical_report.tex             # Project report: data sources, methods, results, evaluation, and limitations
├── deliverables/                        
|   ├── ai_use_and_error_analysis.pdf    # AI disclosure PDF
|   ├── technical_report.pdf             # Project report PDF
|   └── presentation.pdf                 # Presentation slides PDF
└── figures/                             # High-resolution (300 DPI) plots exported from the notebooks
```

---

## Dataset Acquisition & Reproduction Guide

### 1. Obtaining the Raw Lichess Data
Because the raw compressed Lichess database exceeds GitHub's file size limits, it is excluded from this repository. To reproduce **Part 1** from scratch:
1. Visit the official [Lichess Open Database](https://database.lichess.org/).
2. Download a monthly standard rated PGN archive (e.g., `lichess_db_standard_rated_YYYY-MM.pgn.zst`).
3. Place the `.pgn.zst` file in your working directory (or Google Drive folder) and update `RAW_ZST_PATH` in `notebooks/1_EDA_and_Benchmark_Creation.ipynb`.

*Note: If you wish to skip the raw PGN parsing step and reproduce **Part 2** directly, the resulting 500-position benchmark is already provided in `data/llm_benchmark_positions.csv`.*

### 2. Environment Setup
Install the required Python packages and the Stockfish binary (used as an objective evaluation oracle at depth 15):

```bash
pip install -r requirements.txt
# On Ubuntu / Debian / Google Colab:
sudo apt-get update && sudo apt-get install -y stockfish
```

### 3. Running the Pipeline
1. **Notebook 1 (`1_EDA_and_Benchmark_Creation.ipynb`):**
   - Streams the `.pgn.zst` archive without loading it fully into RAM, keeping rated games with `TimeControl >= 300s` (5+ minutes) and embedded Stockfish evaluations (`[%eval ...]`).
   - Parses moves into a columnar Parquet dataset (`chess_moves_dataset.parquet`), computing player skill brackets, game phases, and Centipawn Loss (CPL) capped at `± 1000 cp`.
   - Generates EDA visualizations and samples the stratified 500-position benchmark (`50 Traps + 50 Standard/Accurate moves` per Elo bracket).
2. **Notebook 2 (`2_LLM_Evaluation_and_Results.ipynb`):**
   - Set your Gemini API key in Google Colab Secrets under the name `GEMINI_API_KEY` (or as an environment variable).
   - Evaluates `gemini-3.5-flash-lite` (paced at 4.2s/request with incremental checkpointing) and `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4 quantization via `bitsandbytes`).
   - Validates move legality via `python-chess`, computes Stockfish CPL, performs non-parametric significance tests, and exports all presentation charts to `figures/`.

---

## Key Findings Summary

| Metric | Cloud LLM (`gemini-3.5-flash-lite`) | Local LLM (`Qwen2.5-7B-Instruct`) |
| :--- | :---: | :---: |
| **Legal Move Rate (%)** | **81.0%** | 13.4% |
| **Stockfish Top-1 Exact Match (%)** | **28.2%** | 0.6% |
| **Trap Avoidance Rate (%)** | **50.0%** | 4.0% |
| **Standard Position Accuracy (%)** | **63.2%** | 9.2% |
| **Overall Failure Rate (Blunder or Illegal)** | **43.4%** | 93.4% |

- **Human vs. LLM on Critical Traps:** On game-flipping trap positions where even human Masters averaged **544 cp** loss, `gemini-3.5-flash-lite` avoided the blunder 50.0% of the time (mean legal CPL of **223 cp** on Master traps, `p = 8.16 * 10⁻⁶`, Wilcoxon signed-rank test).
- **Scale & Spatial Parsing Gap:** The 7B local model struggled heavily with zero-shot FEN spatial reconstruction (**86.6%** illegal moves), whereas the cloud model maintained **81.0%** legality and approximated intermediate human accuracy (~1300–1500 Elo) when reweighted by true population frequencies.
---

## Author
- [Federico Fasola](mailto:federico.fasola@mail.polimi.it)
