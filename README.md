# Fitts' Law Testing Suite

A Python desktop application for HCI research that measures human pointing performance using Fitts' Law (Shannon formulation, MacKenzie 1992). Built with Tkinter and SQLite3 — no external dependencies required to run the experiment.

---

## Requirements

- **Python 3.8+**
- No external packages needed for the experiment GUI
- `numpy` and `matplotlib` required only for the `--analyze` mode:

```bash
pip install numpy matplotlib
```

---

## Running the Experiment

```bash
python fitts_law_app.py
```

**What happens:**

1. A near-fullscreen window opens (92% of your screen, locked size)
2. Complete the **informed consent form** and **participant demographics** (age must be ≥ 18)
3. Read the on-screen instructions, then click **Begin Experiment**
4. For each trial:
   - A small **black square** appears at the screen centre — click it precisely to start the trial
   - A **red sphere** instantly appears somewhere on screen — click it as fast and accurately as you can
   - A hit plays a short click sound; a miss is silent
5. After every 32 trials, a **rest screen** shows your block stats (error rate, average time)
6. 10 blocks × 32 trials = **320 trials total** (~15–20 minutes)
7. A **summary screen** appears at the end

> **Tip:** You must click *exactly* on the black square (within its 10×10 px bounds) to begin each trial — near misses are ignored.

---

## Exporting Data to CSV

```bash
python fitts_law_app.py --export
```

Writes three files to the current directory:

| File | Contents |
|------|----------|
| `participants.csv` | One row per participant — demographics, consent, completion status |
| `trials.csv` | One row per trial — timing, coordinates, path length, hit/miss, ID |
| `summary_by_condition.csv` | Aggregated per (participant × W × A × direction) with effective width (We) and IDe |

---

## Running Statistical Analysis

```bash
python fitts_law_app.py --analyze
```

Requires `numpy` and `matplotlib`. Only processes **completed** participants (all 10 blocks finished).

**Console output includes:**
- Nominal ID regression: `MT = a + b × ID`, R², Pearson r, throughput IP = 1/b
- Effective ID regression: `MT = a + b × IDe` (We-adjusted)
- Grand mean MT, SD, min, max across all trials
- Overall error rate
- Mean MT and error rate per participant
- Mean MT by direction (left vs right)
- Mean MT by block number (learning curve)

**Saved plots:**
- `fitts_law_regression_nominal.png` — scatter + regression line, nominal ID
- `fitts_law_regression_effective.png` — scatter + regression line, We-adjusted IDe

---

## Database

**File:** `fitts_law_experiment.db` (SQLite3, created in the working directory on first run)

- Never overwritten — accumulates data from all participants across sessions
- Each trial is committed immediately for crash safety

**Schema:**

```
participants
  participant_id, age, gender, handedness, has_disability,
  disability_description, computer_usage, consent_given,
  consent_timestamp, created_at, completed, completed_at

trials
  trial_id, participant_id, block_number, trial_number_in_block,
  target_diameter (W), target_distance (A), direction,
  angle_degrees, target_center_x, target_center_y,
  index_of_difficulty, movement_time_ms,
  actual_distance_travelled, click_x, click_y,
  is_error, timestamp
```

You can inspect the database directly with any SQLite browser (e.g. [DB Browser for SQLite](https://sqlitebrowser.org)).

---

## Experiment Design

| Variable | Levels |
|----------|--------|
| Target diameter W | 30, 50, 80, 120 px |
| Target distance A | 100, 250, 400, 600 px |
| Direction | left, right |
| Blocks | 10 |
| Trials/block | 32 (all combinations, independently shuffled) |
| **Total trials** | **320 per participant** |

Targets are placed at a random angle within the correct half of the screen (not just horizontal), so the same (W, A, direction) task lands at a different position in each block.

**ID range:** 0.87 – 4.39 bits (Shannon formulation: `ID = log₂(A/W + 1)`)

---

## File Structure

```
fitts_law_app.py          ← entire application (single file)
fitts_law_experiment.db   ← created on first run
participants.csv          ← created by --export
trials.csv                ← created by --export
summary_by_condition.csv  ← created by --export
fitts_law_regression_nominal.png    ← created by --analyze
fitts_law_regression_effective.png  ← created by --analyze
```

---

## Technical Notes

- **Timing:** `time.perf_counter()` for sub-millisecond resolution
- **Cursor path:** sum of Euclidean segments between every `<Motion>` event — not straight-line distance
- **Effective width We:** `4.133 × SD` of click offsets projected onto the approach axis `(cos θ, −sin θ)` — accounts for random target angles
- **Dual RNG:** task order is seeded (`participant_id × 100 + block_number`) for reproducibility; target angles use an independent unseeded RNG so positions vary naturally across blocks
- **Dependencies (GUI):** stdlib only — `tkinter`, `sqlite3`, `math`, `random`, `time`, `statistics`, `csv`, `argparse`, `datetime`, `threading`, `io`, `struct`, `subprocess`, `tempfile`, `os`, `platform`
