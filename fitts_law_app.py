#!/usr/bin/env python3
"""
Fitts' Law Testing Suite

A complete psychomotor testing application for HCI research implementing
Fitts' Law with the Shannon formulation (MacKenzie, 1992). Measures pointing
performance across 320 trials per participant using a within-subjects design.

Usage:
    python fitts_law_app.py           # Run experiment GUI
    python fitts_law_app.py --export  # Export data to CSV files
    python fitts_law_app.py --analyze # Run statistical analysis (requires numpy, matplotlib)
"""

from __future__ import annotations

import argparse
import csv
import datetime
import io
import math
import os
import platform
import random
import sqlite3
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Dict, List, Optional, Tuple


# =============================================================================
# CONSTANTS — all magic numbers are defined here
# =============================================================================

# Target parameters
DIAMETERS: List[int] = [30, 50, 80, 120]        # W in pixels
DISTANCES: List[int] = [100, 250, 400, 600]      # A in pixels
DIRECTIONS: List[str] = ['left', 'right']
NUM_BLOCKS: int = 10
TASKS_PER_BLOCK: int = 32                         # 4 × 4 × 2

# Angle ranges (degrees) — targets never appear on vertical center axis
RIGHT_ANGLE_MIN: float = -89.0   # degrees (exclusive of ±90)
RIGHT_ANGLE_MAX: float = 89.0
LEFT_ANGLE_MIN: float = 91.0
LEFT_ANGLE_MAX: float = 269.0

# Start square parameters
START_SQUARE_SIZE: int = 10          # 10×10 pixels
START_SQUARE_COLOR: str = '#000000'  # black

# Visual parameters
BG_COLOR: str = '#FFFFFF'
SPHERE_OUTER_COLOR: str = '#880000'  # dark red at sphere edge
SPHERE_INNER_COLOR: str = '#FF5555'  # bright red near sphere center
SPHERE_BASE_COLOR: str = '#CC0000'   # nominal base reference (unused in gradient)
SPHERE_HIGHLIGHT_COLOR: str = '#FF6666'  # light red/pink for 3D highlight constant
CANVAS_MARGIN: int = 20              # minimum pixels from target edge to screen edge
SCREEN_FRACTION: float = 0.92        # fraction of screen to use for window

# Timing
FEEDBACK_DURATION: int = 0           # no flash delay between trials

# Database
DB_FILENAME: str = 'fitts_law_experiment.db'

# Sound parameters
SOUND_FREQUENCY: int = 900           # Hz — fundamental frequency of click tone
SOUND_DURATION: float = 0.055        # seconds
SOUND_SAMPLE_RATE: int = 44100       # samples per second

# Sphere rendering
SPHERE_RENDER_STEPS: int = 50        # concentric circles for gradient (capped)
SPHERE_LIGHT_OFFSET: float = 0.22    # fraction of radius for light-source offset
SPHERE_SPEC_SIZE: float = 0.22       # specular highlight radius as fraction of sphere radius

# Minimum canvas dimension (pixels) for a sanity check at startup
# Largest target: distance=600, radius=60, margin=20 → need 680px from center → 1360 total
MIN_CANVAS_DIM: int = 800            # warn if below this (soft warning, not hard block)


# =============================================================================
# SOUND UTILITIES
# =============================================================================

def _generate_click_wav() -> bytes:
    """Generate a short click/pop sound as WAV bytes entirely in memory.

    Produces a decaying sine wave with a second harmonic to create a
    satisfying 'click' quality. Pre-generated at import time so there
    is zero latency on first hit.

    Returns:
        WAV-formatted audio data as a bytes object.
    """
    num_samples = int(SOUND_SAMPLE_RATE * SOUND_DURATION)
    samples: List[int] = []
    for i in range(num_samples):
        t = i / SOUND_SAMPLE_RATE
        # Exponential decay envelope — fast attack, quick decay
        envelope = math.exp(-t * 50.0)
        # Fundamental + second harmonic for richer timbre
        wave = (
            envelope * math.sin(2.0 * math.pi * SOUND_FREQUENCY * t)
            + 0.4 * envelope * math.sin(4.0 * math.pi * SOUND_FREQUENCY * t)
        )
        # Clamp and quantise to 16-bit signed integer
        samples.append(int(max(-1.0, min(1.0, wave)) * 32767))

    buf = io.BytesIO()
    import wave as _wave_module
    with _wave_module.open(buf, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SOUND_SAMPLE_RATE)
        wf.writeframes(struct.pack(f'<{num_samples}h', *samples))
    return buf.getvalue()


# Pre-generate click sound once at module load — eliminates first-hit latency
_CLICK_WAV_DATA: bytes = _generate_click_wav()


def _play_wav_worker(wav_data: bytes) -> None:
    """Play WAV bytes in a background thread using the platform audio system.

    Writes data to a temporary file and plays it via the OS audio CLI tool.
    Errors are silently swallowed to ensure sound never blocks the experiment.

    Args:
        wav_data: WAV-formatted audio bytes to play.
    """
    system = platform.system()
    try:
        if system == 'Windows':
            import winsound  # type: ignore[import]
            winsound.PlaySound(wav_data, winsound.SND_MEMORY)
        else:
            # Write to a temp file; macOS uses afplay, Linux uses aplay
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
                tmp.write(wav_data)
                tmp_path = tmp.name
            try:
                player = 'afplay' if system == 'Darwin' else 'aplay'
                subprocess.run(
                    [player, tmp_path],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            finally:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
    except Exception:
        # Sound is non-critical; never let audio errors crash the experiment
        pass


def play_hit_sound() -> None:
    """Dispatch the hit-feedback click sound on a daemon thread.

    Non-blocking — returns immediately. The sound plays asynchronously and
    cannot affect timing measurements in the main thread.
    """
    thread = threading.Thread(
        target=_play_wav_worker,
        args=(_CLICK_WAV_DATA,),
        daemon=True,
    )
    thread.start()


# =============================================================================
# DATABASE
# =============================================================================

class Database:
    """Manages all SQLite3 operations for the Fitts' Law experiment.

    Uses parameterized queries exclusively (never string concatenation) to
    prevent SQL injection. The database file persists between runs and
    accumulates data from all participants — it is never overwritten.
    """

    def __init__(self, db_path: str = DB_FILENAME) -> None:
        """Open (or create) the database and initialise the schema.

        Args:
            db_path: Path to the SQLite database file. Created if absent.
        """
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        # Enable WAL mode for safer concurrent access
        self.conn.execute('PRAGMA journal_mode=WAL')
        self._create_tables()

    def _create_tables(self) -> None:
        """Create participants and trials tables if they do not already exist.

        Safe to call on an existing database — uses CREATE TABLE IF NOT EXISTS.
        Adds errors_in_trial to existing databases via ALTER TABLE migration.
        """
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS participants (
                participant_id          INTEGER PRIMARY KEY AUTOINCREMENT,
                age                     INTEGER  NOT NULL,
                gender                  TEXT     NOT NULL,
                handedness              TEXT     NOT NULL,
                has_disability          INTEGER  NOT NULL,
                disability_description  TEXT,
                computer_usage          TEXT     NOT NULL,
                consent_given           INTEGER  NOT NULL,
                consent_timestamp       TEXT     NOT NULL,
                created_at              TEXT     NOT NULL,
                completed               INTEGER  DEFAULT 0,
                completed_at            TEXT
            );

            CREATE TABLE IF NOT EXISTS trials (
                trial_id                  INTEGER PRIMARY KEY AUTOINCREMENT,
                participant_id            INTEGER NOT NULL,
                block_number              INTEGER NOT NULL,
                trial_number_in_block     INTEGER NOT NULL,
                target_diameter           REAL    NOT NULL,
                target_distance           REAL    NOT NULL,
                direction                 TEXT    NOT NULL,
                angle_degrees             REAL    NOT NULL,
                target_center_x           REAL    NOT NULL,
                target_center_y           REAL    NOT NULL,
                index_of_difficulty       REAL    NOT NULL,
                movement_time_ms          REAL    NOT NULL,
                actual_distance_travelled REAL    NOT NULL,
                click_x                   REAL    NOT NULL,
                click_y                   REAL    NOT NULL,
                is_error                  INTEGER NOT NULL,
                errors_in_trial           INTEGER NOT NULL DEFAULT 0,
                timestamp                 TEXT    NOT NULL,
                FOREIGN KEY (participant_id) REFERENCES participants(participant_id)
            );
        """)
        self.conn.commit()

        # Migrate existing databases that predate the errors_in_trial column.
        # ALTER TABLE ADD COLUMN is a no-op if the column already exists when
        # caught via OperationalError — safe to run on every startup.
        try:
            self.conn.execute(
                "ALTER TABLE trials ADD COLUMN errors_in_trial INTEGER NOT NULL DEFAULT 0"
            )
            self.conn.commit()
        except sqlite3.OperationalError:
            pass  # Column already present — nothing to do

    # ------------------------------------------------------------------
    # Write operations
    # ------------------------------------------------------------------

    def insert_participant(
        self,
        age: int,
        gender: str,
        handedness: str,
        has_disability: int,
        disability_description: Optional[str],
        computer_usage: str,
        consent_given: int,
        consent_timestamp: str,
        created_at: str,
    ) -> int:
        """Insert a new participant record and return the auto-assigned ID.

        Args:
            age: Participant age (validated >= 18 before this call).
            gender: 'Male' or 'Female'.
            handedness: 'Left', 'Right', or 'Ambidextrous'.
            has_disability: 0 = No, 1 = Yes.
            disability_description: Optional free-text description.
            computer_usage: One of the predefined usage-level strings.
            consent_given: 1 (must be 1 to reach this call).
            consent_timestamp: ISO 8601 datetime string.
            created_at: ISO 8601 datetime string.

        Returns:
            Integer participant_id assigned by AUTOINCREMENT.
        """
        cursor = self.conn.execute(
            """
            INSERT INTO participants
                (age, gender, handedness, has_disability, disability_description,
                 computer_usage, consent_given, consent_timestamp, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (age, gender, handedness, has_disability, disability_description,
             computer_usage, consent_given, consent_timestamp, created_at),
        )
        self.conn.commit()
        return cursor.lastrowid  # type: ignore[return-value]

    def insert_trial(
        self,
        participant_id: int,
        block_number: int,
        trial_number_in_block: int,
        target_diameter: float,
        target_distance: float,
        direction: str,
        angle_degrees: float,
        target_center_x: float,
        target_center_y: float,
        index_of_difficulty: float,
        movement_time_ms: float,
        actual_distance_travelled: float,
        click_x: float,
        click_y: float,
        is_error: int,
        errors_in_trial: int,
        timestamp: str,
    ) -> None:
        """Insert one completed trial record and commit immediately.

        Committing after each trial protects data against mid-experiment
        crashes or voluntary termination.

        Args:
            participant_id: FK reference to the participants table.
            block_number: Block number 1–10.
            trial_number_in_block: Trial position within the block, 1–32.
            target_diameter: W in pixels.
            target_distance: A in pixels.
            direction: 'left' or 'right'.
            angle_degrees: Angle used to place the target (0 = right, 90 = up).
            target_center_x: Pixel x-coordinate of target centre.
            target_center_y: Pixel y-coordinate of target centre.
            index_of_difficulty: log2(A/W + 1) — Shannon formulation.
            movement_time_ms: Elapsed time from target appearance to final hit (ms).
            actual_distance_travelled: Summed Euclidean cursor path (pixels).
            click_x: X-coordinate of the successful hit click.
            click_y: Y-coordinate of the successful hit click.
            is_error: 1 if any misses occurred before the hit, 0 if first-click hit.
            errors_in_trial: Count of miss clicks before the final successful hit.
            timestamp: ISO 8601 datetime of trial completion.
        """
        self.conn.execute(
            """
            INSERT INTO trials
                (participant_id, block_number, trial_number_in_block,
                 target_diameter, target_distance, direction, angle_degrees,
                 target_center_x, target_center_y, index_of_difficulty,
                 movement_time_ms, actual_distance_travelled,
                 click_x, click_y, is_error, errors_in_trial, timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (participant_id, block_number, trial_number_in_block,
             target_diameter, target_distance, direction, angle_degrees,
             target_center_x, target_center_y, index_of_difficulty,
             movement_time_ms, actual_distance_travelled,
             click_x, click_y, is_error, errors_in_trial, timestamp),
        )
        self.conn.commit()

    def mark_participant_completed(self, participant_id: int, completed_at: str) -> None:
        """Set completed=1 on a participant record after all blocks finish.

        Args:
            participant_id: The participant to update.
            completed_at: ISO 8601 datetime string of experiment completion.
        """
        self.conn.execute(
            "UPDATE participants SET completed = 1, completed_at = ? WHERE participant_id = ?",
            (completed_at, participant_id),
        )
        self.conn.commit()

    # ------------------------------------------------------------------
    # Read operations
    # ------------------------------------------------------------------

    def get_all_participants(self) -> List[sqlite3.Row]:
        """Return all participant rows ordered by participant_id."""
        return self.conn.execute(
            "SELECT * FROM participants ORDER BY participant_id"
        ).fetchall()

    def get_all_trials(self) -> List[sqlite3.Row]:
        """Return all trial rows ordered by participant, block, trial."""
        return self.conn.execute(
            "SELECT * FROM trials ORDER BY participant_id, block_number, trial_number_in_block"
        ).fetchall()

    def get_completed_participant_ids(self) -> List[int]:
        """Return IDs of participants who completed all 10 blocks.

        Returns:
            List of integer participant_ids where completed == 1.
        """
        rows = self.conn.execute(
            "SELECT participant_id FROM participants WHERE completed = 1 ORDER BY participant_id"
        ).fetchall()
        return [row[0] for row in rows]

    def get_trials_for_participants(self, participant_ids: List[int]) -> List[sqlite3.Row]:
        """Return all trial rows for the given participant IDs.

        Args:
            participant_ids: List of participant_id integers to include.

        Returns:
            List of trial Row objects, or empty list if no IDs provided.
        """
        if not participant_ids:
            return []
        placeholders = ','.join('?' * len(participant_ids))
        return self.conn.execute(
            f"SELECT * FROM trials WHERE participant_id IN ({placeholders})"
            " ORDER BY participant_id, block_number, trial_number_in_block",
            participant_ids,
        ).fetchall()

    def get_block_stats(self, participant_id: int, block_number: int) -> Dict:
        """Compute summary statistics for a completed block.

        error_count is the TOTAL number of miss clicks across all trials
        (sum of errors_in_trial), not merely the count of imperfect trials.

        Args:
            participant_id: The participant.
            block_number: The block that just finished (1–10).

        Returns:
            Dict with keys: trial_count, error_count, error_rate, avg_mt_ms.
        """
        row = self.conn.execute(
            """
            SELECT COUNT(*)                  AS n,
                   SUM(errors_in_trial)      AS total_misses,
                   AVG(movement_time_ms)     AS avg_mt
            FROM trials
            WHERE participant_id = ? AND block_number = ?
            """,
            (participant_id, block_number),
        ).fetchone()
        n           = row['n'] or 0
        total_miss  = int(row['total_misses'] or 0)
        avg_mt      = float(row['avg_mt'] or 0.0)
        # error_rate expressed as average misses per trial
        return {
            'trial_count': n,
            'error_count': total_miss,
            'error_rate':  total_miss / n if n > 0 else 0.0,
            'avg_mt_ms':   avg_mt,
        }

    def get_overall_stats(self, participant_id: int) -> Dict:
        """Compute experiment-wide statistics for a completed participant.

        Args:
            participant_id: The participant whose data to summarise.

        Returns:
            Dict with keys: total_trials, error_count, error_rate, avg_mt_ms,
            best_block, best_mt, worst_block, worst_mt.
        """
        row = self.conn.execute(
            """
            SELECT COUNT(*)              AS n,
                   SUM(errors_in_trial)  AS errors,
                   AVG(movement_time_ms) AS avg_mt
            FROM trials WHERE participant_id = ?
            """,
            (participant_id,),
        ).fetchone()
        n = row['n'] or 0
        errors = int(row['errors'] or 0)
        avg_mt = float(row['avg_mt'] or 0.0)

        block_rows = self.conn.execute(
            """
            SELECT block_number, AVG(movement_time_ms) AS avg_mt
            FROM trials WHERE participant_id = ?
            GROUP BY block_number
            ORDER BY avg_mt
            """,
            (participant_id,),
        ).fetchall()

        best_block = int(block_rows[0]['block_number']) if block_rows else None
        best_mt = float(block_rows[0]['avg_mt']) if block_rows else None
        worst_block = int(block_rows[-1]['block_number']) if block_rows else None
        worst_mt = float(block_rows[-1]['avg_mt']) if block_rows else None

        return {
            'total_trials': n,
            'error_count': errors,
            'error_rate': errors / n if n > 0 else 0.0,
            'avg_mt_ms': avg_mt,
            'best_block': best_block,
            'best_mt': best_mt,
            'worst_block': worst_block,
            'worst_mt': worst_mt,
        }

    def close(self) -> None:
        """Commit any pending transactions and close the connection."""
        try:
            self.conn.commit()
            self.conn.close()
        except Exception:
            pass


# =============================================================================
# EXPERIMENT CONFIGURATION
# =============================================================================

class ExperimentConfig:
    """Stores experiment parameters and generates per-block task schedules.

    Maintains two separate RNG instances to satisfy the dual-RNG requirement:
    - _task_rng  : seeded deterministically for reproducible task ORDER
    - _angle_rng : unseeded (system entropy) for truly random target ANGLES
    """

    def __init__(self) -> None:
        """Build the 32-task combination list and initialise both RNGs."""
        self._task_rng: random.Random = random.Random()
        # Unseeded — uses system entropy so angles vary naturally across blocks
        self._angle_rng: random.Random = random.Random()
        self.all_tasks: List[Tuple[int, int, str]] = self._build_task_list()

    def _build_task_list(self) -> List[Tuple[int, int, str]]:
        """Build the complete set of 32 unique (diameter, distance, direction) tasks.

        Returns:
            List of (diameter, distance, direction) tuples — 4 × 4 × 2 = 32.
        """
        tasks: List[Tuple[int, int, str]] = []
        for diameter in DIAMETERS:
            for distance in DISTANCES:
                for direction in DIRECTIONS:
                    tasks.append((diameter, distance, direction))
        return tasks

    def generate_shuffled_block(
        self, participant_id: int, block_number: int
    ) -> List[Tuple[int, int, str]]:
        """Return a reproducibly shuffled copy of the 32-task list for one block.

        Seeds the task RNG with (participant_id × 100 + block_number) so the
        task ORDER within any block can be reproduced from the seed alone.

        Args:
            participant_id: Used in the seed formula.
            block_number:   Block index 1–10, used in the seed formula.

        Returns:
            Shuffled list of 32 (diameter, distance, direction) tuples.
        """
        seed = participant_id * 100 + block_number
        self._task_rng.seed(seed)
        task_list = list(self.all_tasks)
        self._task_rng.shuffle(task_list)
        return task_list

    def generate_angle(self, direction: str) -> float:
        """Draw a random target-placement angle for the given half of the screen.

        Uses the unseeded _angle_rng so that the same (diameter, distance,
        direction) task lands at genuinely different positions each block.

        Args:
            direction: 'right' → uniform in [RIGHT_ANGLE_MIN, RIGHT_ANGLE_MAX];
                       'left'  → uniform in [LEFT_ANGLE_MIN,  LEFT_ANGLE_MAX].

        Returns:
            Angle in degrees. 0° = straight right, 90° = straight up.
        """
        if direction == 'right':
            return self._angle_rng.uniform(RIGHT_ANGLE_MIN, RIGHT_ANGLE_MAX)
        return self._angle_rng.uniform(LEFT_ANGLE_MIN, LEFT_ANGLE_MAX)

    @staticmethod
    def compute_target_position(
        center_x: float,
        center_y: float,
        distance: float,
        angle_degrees: float,
    ) -> Tuple[float, float]:
        """Convert polar (distance, angle) to Cartesian pixel coordinates.

        Screen y-axis is inverted (y increases downward), so the sine term
        is subtracted to make positive angles point upward visually.

        Args:
            center_x: Canvas centre x-coordinate (origin of the polar system).
            center_y: Canvas centre y-coordinate.
            distance: Distance from centre to target centre (A in pixels).
            angle_degrees: Angle in degrees (0 = right, 90 = up, 180 = left).

        Returns:
            (target_x, target_y) pixel coordinates of the target centre.
        """
        angle_rad = math.radians(angle_degrees)
        target_x = center_x + distance * math.cos(angle_rad)
        target_y = center_y - distance * math.sin(angle_rad)  # invert y-axis
        return target_x, target_y

    @staticmethod
    def is_target_in_bounds(
        target_x: float,
        target_y: float,
        radius: float,
        canvas_width: int,
        canvas_height: int,
    ) -> bool:
        """Check that the full target circle fits inside the canvas with margin.

        Args:
            target_x:      Target centre x.
            target_y:      Target centre y.
            radius:        Target radius (W / 2).
            canvas_width:  Canvas width in pixels.
            canvas_height: Canvas height in pixels.

        Returns:
            True if the target circle (edge + CANVAS_MARGIN) stays within bounds.
        """
        margin = CANVAS_MARGIN + radius
        return (
            margin <= target_x <= canvas_width - margin
            and margin <= target_y <= canvas_height - margin
        )

    @staticmethod
    def shannon_id(distance: float, diameter: float) -> float:
        """Compute the Index of Difficulty (Shannon formulation, MacKenzie 1992).

        ID = log2(A/W + 1)

        This formulation always yields a positive ID and exactly mirrors
        Shannon's channel-capacity theorem — unlike Fitts' or Welford's forms.

        Args:
            distance: Amplitude A in pixels.
            diameter: Target width W in pixels.

        Returns:
            Index of Difficulty in bits.
        """
        return math.log2(distance / diameter + 1.0)


# =============================================================================
# 3D SPHERE RENDERING
# =============================================================================

def draw_3d_sphere(canvas: tk.Canvas, cx: float, cy: float, radius: int) -> None:
    """Paint a convincing 3D sphere illusion using concentric filled ovals.

    Achieves the glossy-ball look by:
    1. Drawing concentric circles from outermost (dark red) to innermost
       (bright red), with each ring's centre offset progressively toward
       the upper-left to simulate a light source from that direction.
    2. Adding two specular highlight ovals in the upper-left quadrant.

    No outline/stroke is drawn on any oval.

    Args:
        canvas: Tkinter Canvas widget to draw on.
        cx:     Sphere centre x-coordinate.
        cy:     Sphere centre y-coordinate.
        radius: Sphere radius in pixels (W / 2).
    """
    steps = min(radius, SPHERE_RENDER_STEPS)

    # Colour ramp endpoints
    outer_r, outer_g, outer_b = 0x88, 0x00, 0x00   # dark red at edge
    inner_r, inner_g, inner_b = 0xFF, 0x55, 0x55   # bright red at centre

    for i in range(steps, 0, -1):
        t = i / steps  # 1.0 at outermost ring, approaches 0 at centre

        # Linearly interpolate colour from outer (dark) to inner (bright)
        r_val = int(outer_r + (inner_r - outer_r) * (1.0 - t))
        g_val = int(outer_g + (inner_g - outer_g) * (1.0 - t))
        b_val = int(outer_b + (inner_b - outer_b) * (1.0 - t))
        color = f'#{r_val:02x}{g_val:02x}{b_val:02x}'

        ring_radius = int(radius * t)
        if ring_radius <= 0:
            continue

        # Shift the centre of inner rings toward upper-left (light-source effect)
        # Offset grows as t decreases (towards centre), max = SPHERE_LIGHT_OFFSET * radius
        offset = radius * SPHERE_LIGHT_OFFSET * (1.0 - t)
        ox = cx - offset
        oy = cy - offset

        canvas.create_oval(
            ox - ring_radius, oy - ring_radius,
            ox + ring_radius, oy + ring_radius,
            fill=color,
            outline='',
        )

    # Primary specular highlight — soft pink oval in upper-left quadrant
    hl_r = max(2, int(radius * SPHERE_SPEC_SIZE))
    hl_x = cx - radius * 0.30
    hl_y = cy - radius * 0.30
    canvas.create_oval(
        hl_x - hl_r, hl_y - hl_r,
        hl_x + hl_r, hl_y + hl_r,
        fill='#FFB0B0',
        outline='',
    )
    # Secondary specular highlight — smaller, brighter, near the peak
    hl_r2 = max(1, int(radius * 0.12))
    canvas.create_oval(
        hl_x - hl_r2, hl_y - hl_r2,
        hl_x + hl_r2, hl_y + hl_r2,
        fill='#FFEEEE',
        outline='',
    )


# =============================================================================
# TRIAL SCREEN — state machine
# =============================================================================

# Trial state constants
_STATE_WAITING: str = 'WAITING_FOR_START_CLICK'
_STATE_TARGET: str = 'TARGET_SHOWN'
_STATE_COMPLETE: str = 'TRIAL_COMPLETE'


class TrialScreen(tk.Frame):
    """Core trial-execution screen implementing the Fitts' Law state machine.

    State transitions:
        WAITING_FOR_START_CLICK
            → (click inside start square)
        TARGET_SHOWN
            → (click anywhere on canvas)
        TRIAL_COMPLETE
            → (loop: next WAITING_FOR_START_CLICK, or BlockRestScreen / CompletionScreen)

    The canvas is kept completely clean during both active states — only the
    start square or the target sphere is ever visible, never both, and never
    any HUD text.
    """

    def __init__(
        self,
        parent: tk.Widget,
        app: 'FittsLawApp',
        block_number: int,
    ) -> None:
        """Initialise the trial screen and generate the block's task list.

        Args:
            parent:       Parent Tkinter widget (root window).
            app:          The main application object for callbacks.
            block_number: Current block index (1–10).
        """
        super().__init__(parent)
        self.app = app
        self.block_number = block_number

        # Generate this block's shuffled task order (seeded RNG for reproducibility)
        self.task_list: List[Tuple[int, int, str]] = app.config.generate_shuffled_block(
            app.participant_id, block_number
        )
        self.trial_index: int = 0  # 0-based index within the block

        # Canvas geometry — will be set correctly via <Configure>
        self.canvas_width: int = 1
        self.canvas_height: int = 1
        self.center_x: float = 0.0
        self.center_y: float = 0.0

        # Per-trial state variables
        self.state: str = _STATE_WAITING
        self.current_task: Optional[Tuple[int, int, str]] = None
        self.current_angle: float = 0.0
        self.target_cx: float = 0.0
        self.target_cy: float = 0.0
        self.start_time: float = 0.0
        self.cursor_path: List[Tuple[float, float]] = []
        # Number of miss clicks on the current target before the hit
        self.miss_count: int = 0

        # Create the full-frame canvas
        self.canvas = tk.Canvas(
            self,
            bg=BG_COLOR,
            highlightthickness=0,
            cursor='crosshair',
        )
        self.canvas.pack(fill='both', expand=True)

        # Track canvas geometry updates (fires once on first render, and on resize)
        self.canvas.bind('<Configure>', self._on_canvas_configure)

        # Flag to prevent _on_canvas_configure from starting multiple trials
        self._trial_started: bool = False

    # ------------------------------------------------------------------
    # Canvas geometry
    # ------------------------------------------------------------------

    def _on_canvas_configure(self, event: tk.Event) -> None:  # type: ignore[type-arg]
        """Update centre coordinates whenever canvas geometry changes.

        Also starts the first trial once the canvas has been sized. This
        ensures we never draw to a 1×1 uninitialised canvas.

        Args:
            event: Tkinter Configure event carrying width and height.
        """
        self.canvas_width = event.width
        self.canvas_height = event.height
        self.center_x = event.width / 2.0
        self.center_y = event.height / 2.0

        if not self._trial_started and event.width > 10 and event.height > 10:
            self._trial_started = True
            self._show_start_square()

    # ------------------------------------------------------------------
    # State: WAITING_FOR_START_CLICK
    # ------------------------------------------------------------------

    def _show_start_square(self) -> None:
        """Transition to WAITING_FOR_START_CLICK: clear canvas, draw start square."""
        self.state = _STATE_WAITING
        self.canvas.delete('all')

        # Unbind motion — not needed while waiting for start square
        self.canvas.unbind('<Motion>')

        # Draw the 10×10 px black square, precisely centred on the canvas centre
        half = START_SQUARE_SIZE / 2
        self.canvas.create_rectangle(
            self.center_x - half,
            self.center_y - half,
            self.center_x + half,
            self.center_y + half,
            fill=START_SQUARE_COLOR,
            outline='',
        )

        # Bind click handler for this state
        self.canvas.bind('<Button-1>', self._on_start_click)

    def _on_start_click(self, event: tk.Event) -> None:  # type: ignore[type-arg]
        """Handle a click while in WAITING_FOR_START_CLICK state.

        Enforces strict 10×10 pixel bounds — no tolerance, no radius buffer.
        Clicks outside the square are silently ignored.

        Args:
            event: Tkinter mouse-click event with .x and .y coordinates.
        """
        if self.state != _STATE_WAITING:
            return

        half = START_SQUARE_SIZE / 2
        # Strict bounds check: click must land inside the square
        if (
            self.center_x - half <= event.x <= self.center_x + half
            and self.center_y - half <= event.y <= self.center_y + half
        ):
            self._show_target()

    # ------------------------------------------------------------------
    # State: TARGET_SHOWN
    # ------------------------------------------------------------------

    def _show_target(self) -> None:
        """Transition to TARGET_SHOWN: draw sphere and start timing."""
        self.state = _STATE_TARGET

        # Retrieve task parameters for this trial
        self.current_task = self.task_list[self.trial_index]
        diameter, distance, direction = self.current_task
        radius = diameter / 2

        # Generate a valid target position (with boundary retry loop)
        tx, ty, angle = self._find_valid_target_position(distance, radius, direction)
        self.target_cx = tx
        self.target_cy = ty
        self.current_angle = angle

        # Clear canvas and draw sphere — do this atomically before starting timer
        self.canvas.delete('all')
        draw_3d_sphere(self.canvas, tx, ty, int(radius))

        # Force canvas to render before we record the timer start.
        # update_idletasks() flushes pending draw operations without entering
        # the full event loop, minimising timing contamination.
        self.canvas.update_idletasks()

        # --- TIMER START ---
        self.start_time = time.perf_counter()

        # Reset per-trial accumulators
        self.cursor_path = []
        self.miss_count = 0  # counts clicks that land outside the sphere

        # Bind motion tracking and target click
        self.canvas.bind('<Motion>', self._on_motion)
        self.canvas.bind('<Button-1>', self._on_target_click)

    def _find_valid_target_position(
        self, distance: float, radius: float, direction: str
    ) -> Tuple[float, float, float]:
        """Find an angle that places the target circle fully within the canvas.

        Tries up to 100 uniformly-random angles in the correct half-plane.
        If no valid angle is found, clamps the target to the nearest valid
        position along the last generated angle — maintains general direction.

        Args:
            distance:  Target distance from canvas centre (A in pixels).
            radius:    Target radius (W / 2).
            direction: 'left' or 'right'.

        Returns:
            (target_x, target_y, angle_degrees) tuple.
        """
        last_angle = self.app.config.generate_angle(direction)
        for _ in range(99):  # up to 100 total attempts (1 already drawn above)
            tx, ty = ExperimentConfig.compute_target_position(
                self.center_x, self.center_y, distance, last_angle
            )
            if ExperimentConfig.is_target_in_bounds(
                tx, ty, radius, self.canvas_width, self.canvas_height
            ):
                return tx, ty, last_angle
            last_angle = self.app.config.generate_angle(direction)

        # Final check on last_angle
        tx, ty = ExperimentConfig.compute_target_position(
            self.center_x, self.center_y, distance, last_angle
        )
        if ExperimentConfig.is_target_in_bounds(
            tx, ty, radius, self.canvas_width, self.canvas_height
        ):
            return tx, ty, last_angle

        # Fallback: clamp to nearest valid position, preserve angle
        margin = CANVAS_MARGIN + radius
        tx_clamped = max(margin, min(self.canvas_width - margin, tx))
        ty_clamped = max(margin, min(self.canvas_height - margin, ty))
        return tx_clamped, ty_clamped, last_angle

    def _on_motion(self, event: tk.Event) -> None:  # type: ignore[type-arg]
        """Record each cursor position for path-length calculation.

        Args:
            event: Tkinter Motion event with .x and .y coordinates.
        """
        if self.state == _STATE_TARGET:
            self.cursor_path.append((float(event.x), float(event.y)))

    # ------------------------------------------------------------------
    # State: TRIAL_COMPLETE
    # ------------------------------------------------------------------

    def _on_target_click(self, event: tk.Event) -> None:  # type: ignore[type-arg]
        """Handle a click during TARGET_SHOWN.

        Behaviour:
        - MISS (click outside sphere): increment miss_count, keep sphere
          visible, keep timer and path tracking running. The trial does NOT
          end; the participant must keep trying until they hit.
        - HIT (click inside sphere): stop timer, compute all measures,
          write to database, advance to next trial.

        is_error is saved as 1 if any misses occurred (miss_count > 0),
        0 for a first-click hit. errors_in_trial records the exact count.

        Args:
            event: Tkinter mouse-click event with .x and .y coordinates.
        """
        if self.state != _STATE_TARGET:
            return

        # ── Classify the click ───────────────────────────────────────────
        diameter, distance, direction = self.current_task  # type: ignore[misc]
        radius = diameter / 2.0
        dx_click = float(event.x) - self.target_cx
        dy_click = float(event.y) - self.target_cy
        is_hit = (dx_click * dx_click + dy_click * dy_click) <= radius * radius

        if not is_hit:
            # ── MISS: count it, keep the trial going ─────────────────────
            self.miss_count += 1
            # Sphere stays on screen; bindings remain active — nothing else to do.
            return

        # ── HIT: stop timer, compute measures, save, advance ─────────────

        # --- TIMER STOP (must be first line after the miss guard) ---
        end_time = time.perf_counter()

        # Prevent any further clicks being processed for this trial
        self.canvas.unbind('<Button-1>')
        self.canvas.unbind('<Motion>')
        self.state = _STATE_COMPLETE

        # Play hit sound (async, non-blocking)
        play_hit_sound()

        # ── Dependent variable computation ───────────────────────────────

        # Movement time: from target appearance to the successful hit click
        movement_time_ms = (end_time - self.start_time) * 1000.0

        # Actual path length: sum of Euclidean segments across all Motion events
        # (includes any path taken during miss attempts)
        actual_distance_travelled = 0.0
        path = self.cursor_path
        for i in range(1, len(path)):
            dx = path[i][0] - path[i - 1][0]
            dy = path[i][1] - path[i - 1][1]
            actual_distance_travelled += math.sqrt(dx * dx + dy * dy)

        # is_error: 1 if any misses occurred before this hit, else 0
        is_error = 1 if self.miss_count > 0 else 0

        # Shannon formulation: ID = log2(A/W + 1)
        index_of_difficulty = ExperimentConfig.shannon_id(distance, diameter)

        # ── Database write (immediate commit) ────────────────────────────
        self.app.db.insert_trial(
            participant_id=self.app.participant_id,
            block_number=self.block_number,
            trial_number_in_block=self.trial_index + 1,
            target_diameter=float(diameter),
            target_distance=float(distance),
            direction=direction,
            angle_degrees=self.current_angle,
            target_center_x=self.target_cx,
            target_center_y=self.target_cy,
            index_of_difficulty=index_of_difficulty,
            movement_time_ms=movement_time_ms,
            actual_distance_travelled=actual_distance_travelled,
            click_x=float(event.x),
            click_y=float(event.y),
            is_error=is_error,
            errors_in_trial=self.miss_count,
            timestamp=datetime.datetime.now().isoformat(),
        )

        # Advance trial counter and reset accumulators for the next trial
        self.trial_index += 1
        self.cursor_path = []
        self.miss_count = 0

        # ── State transition ─────────────────────────────────────────────
        if self.trial_index >= TASKS_PER_BLOCK:
            # Block complete — retrieve stats then hand off
            stats = self.app.db.get_block_stats(self.app.participant_id, self.block_number)
            if self.block_number >= NUM_BLOCKS:
                self.app.show_completion()
            else:
                self.app.show_block_rest(self.block_number, stats)
        else:
            # No feedback flash — proceed immediately to next trial
            self._show_start_square()


# =============================================================================
# DESIGN TOKENS — shared across all non-trial screens
# =============================================================================

# Color palette: light "clean research" aesthetic
_C_BG       = '#F7F6F3'   # warm off-white background
_C_PANEL    = '#FFFFFF'   # pure white panel / card
_C_SURFACE  = '#FFFFFF'   # white input surface
_C_BORDER   = '#9CA3AF'   # medium-gray border / divider
_C_ACCENT   = '#818CF8'   # soft indigo — primary accent
_C_ACCENT_H = '#A5B4FC'   # indigo hover
_C_ACCENT_D = '#6366F1'   # indigo pressed / deeper
_C_TEXT     = '#111111'   # near-black primary text
_C_DIM      = '#6B7280'   # gray secondary / muted text
_C_GREEN    = '#16A34A'   # positive / success
_C_RED      = '#DC2626'   # negative / error
_C_AMBER    = '#D97706'   # warning / in-progress

# Font families — Courier New gives the typewriter aesthetic; falls back to
# Courier on older systems.
_F_HEAD  = ('Courier New', 32, 'bold')
_F_TITLE = ('Courier New', 20, 'bold')
_F_SUB   = ('Courier New', 13, 'bold')
_F_BODY  = ('Courier New', 12)
_F_SMALL = ('Courier New', 10)
_F_LABEL = ('Courier New', 11)
_F_MONO  = ('Courier New', 12)


def _setup_light_ttk() -> None:
    """Apply a light theme to all ttk.Combobox widgets via a named style.

    Call once before creating any WelcomeScreen. The 'Light.TCombobox' style
    is registered globally on the ttk Style singleton.
    """
    s = ttk.Style()
    try:
        s.theme_use('clam')   # 'clam' exposes the most style hooks on all OS
    except tk.TclError:
        pass
    s.configure(
        'Light.TCombobox',
        fieldbackground=_C_SURFACE,
        background=_C_SURFACE,
        foreground=_C_TEXT,
        bordercolor=_C_BORDER,
        lightcolor=_C_BORDER,
        darkcolor=_C_BORDER,
        arrowcolor=_C_ACCENT,
        selectbackground=_C_ACCENT,
        selectforeground='#FFFFFF',
        relief='flat',
        padding=(10, 7),
    )
    s.map(
        'Light.TCombobox',
        fieldbackground=[('readonly', _C_SURFACE), ('disabled', _C_BG)],
        foreground=[('readonly', _C_TEXT)],
        bordercolor=[('focus', _C_ACCENT), ('!focus', _C_BORDER)],
        background=[('readonly', _C_SURFACE)],
    )


_C_BTN      = '#1F2937'   # dark charcoal — default button background
_C_BTN_H    = '#374151'   # button hover


def _accent_button(
    parent: tk.Widget,
    text: str,
    command: object,
    width: int = 0,
    color: str = _C_BTN,
    hover_color: str = _C_BTN_H,
) -> tk.Label:
    """Create a flat, dark button using a Label for reliable colour on macOS.

    Args:
        parent:      Parent widget.
        text:        Button label.
        command:     Callback on click.
        width:       Optional fixed width in characters.
        color:       Default background colour.
        hover_color: Background colour on mouse-over.

    Returns:
        Configured tk.Label acting as a button (not yet packed/placed).
    """
    btn = tk.Label(
        parent,
        text=text,
        font=('Courier New', 13, 'bold'),
        bg=color,
        fg='#FFFFFF',
        padx=28,
        pady=13,
        cursor='hand2',
    )
    if width:
        btn.config(width=width)
    btn.bind('<Enter>', lambda _e: btn.config(bg=hover_color))
    btn.bind('<Leave>', lambda _e: btn.config(bg=color))
    btn.bind('<Button-1>', lambda _e: command())
    return btn


def _light_entry(parent: tk.Widget, textvariable: tk.StringVar, width: int = 12) -> tk.Entry:
    """Create a light-themed tk.Entry with a visible border and focus highlight.

    Args:
        parent:       Parent widget.
        textvariable: Linked StringVar.
        width:        Width in characters.

    Returns:
        Configured tk.Entry widget.
    """
    e = tk.Entry(
        parent,
        textvariable=textvariable,
        width=width,
        font=_F_BODY,
        bg=_C_SURFACE,
        fg=_C_TEXT,
        insertbackground=_C_ACCENT,
        relief='flat',
        bd=0,
        highlightthickness=1,
        highlightbackground=_C_BORDER,
        highlightcolor=_C_ACCENT,
    )
    return e


def _light_combo(parent: tk.Widget, textvariable: tk.StringVar,
                 values: List[str], width: int = 22) -> ttk.Combobox:
    """Create a light-themed read-only ttk.Combobox.

    Args:
        parent:       Parent widget.
        textvariable: Linked StringVar.
        values:       Dropdown options.
        width:        Width in characters.

    Returns:
        Configured ttk.Combobox widget.
    """
    cb = ttk.Combobox(
        parent,
        textvariable=textvariable,
        values=values,
        state='readonly',
        width=width,
        font=_F_BODY,
        style='Light.TCombobox',
    )
    return cb


def _divider(parent: tk.Widget) -> tk.Frame:
    """Return a 1-px horizontal divider frame.

    Args:
        parent: Parent widget.

    Returns:
        1-pixel-high Frame in the border colour.
    """
    return tk.Frame(parent, bg=_C_BORDER, height=1)


# =============================================================================
# WELCOME SCREEN
# =============================================================================

CONSENT_TEXT = """\
INFORMED CONSENT

Purpose:
This study measures human pointing performance to test Fitts' Law, a model of \
human movement in human-computer interaction.

Procedure:
You will be asked to click on circular targets that appear on screen as quickly \
and accurately as possible. The experiment consists of 320 trials organized in \
10 blocks of 32 trials each.

Duration:
The experiment takes approximately 15-20 minutes to complete.

Voluntary Participation:
Your participation is entirely voluntary. You may withdraw at any time by \
closing the application. If you withdraw, your partial data will be discarded.

Anonymity:
Your data is anonymous. You will be assigned a random participant ID. No \
personally identifying information beyond basic demographics is collected.

Risks:
There are no known risks. You may experience mild hand/wrist fatigue from \
repeated clicking.

Contact:
If you have questions about this study, please contact the research team.

Eligibility:
You must be 18 years or older to participate.
"""


class WelcomeScreen(tk.Frame):
    """Informed-consent and demographics form shown at application launch.

    Two-column layout: left branding panel + right scrollable form panel.
    Light 'clean research' aesthetic. All form logic is unchanged.
    """

    def __init__(self, parent: tk.Widget, app: 'FittsLawApp') -> None:
        """Build the welcome screen UI.

        Args:
            parent: Parent Tkinter widget.
            app:    Main application reference for database access and navigation.
        """
        super().__init__(parent, bg=_C_BG)
        self.app = app
        _setup_light_ttk()
        self._build_ui()

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        """Construct the two-column layout and all sub-widgets."""
        self.columnconfigure(0, weight=2, minsize=340)
        self.columnconfigure(1, weight=3, minsize=500)
        self.rowconfigure(0, weight=1)

        self._build_left_panel()
        self._build_right_panel()

    def _build_left_panel(self) -> None:
        """Build the left branding panel: logo mark, title, and stat chips."""
        panel = tk.Frame(self, bg=_C_PANEL)
        panel.grid(row=0, column=0, sticky='nsew')

        # 1-px right border acting as a panel separator
        sep = tk.Frame(self, bg=_C_BORDER, width=1)
        sep.grid(row=0, column=0, sticky='nse')

        inner = tk.Frame(panel, bg=_C_PANEL)
        inner.place(relx=0.5, rely=0.46, anchor='center')

        # ── Title typography ──────────────────────────────────────────────
        tk.Label(inner, text="FITTS'", font=('Courier New', 40, 'bold'),
                 bg=_C_PANEL, fg=_C_TEXT).pack(anchor='w')
        tk.Label(inner, text='LAW', font=('Courier New', 40, 'bold'),
                 bg=_C_PANEL, fg=_C_ACCENT).pack(anchor='w')
        tk.Label(inner, text='POINTING  EXPERIMENT',
                 font=('Courier New', 9), bg=_C_PANEL, fg=_C_DIM).pack(
                     anchor='w', pady=(6, 0))

    def _build_right_panel(self) -> None:
        """Build the right panel: scrollable consent text + demographics form."""
        panel = tk.Frame(self, bg=_C_BG)
        panel.grid(row=0, column=1, sticky='nsew')

        # ── Use a Canvas to make the entire right column scrollable ───────
        canvas = tk.Canvas(panel, bg=_C_BG, highlightthickness=0,
                           bd=0, yscrollincrement=1)
        vsb = tk.Scrollbar(panel, orient='vertical', command=canvas.yview,
                           bg=_C_BG, troughcolor=_C_BG,
                           activebackground=_C_ACCENT)
        canvas.configure(yscrollcommand=vsb.set)
        vsb.pack(side='right', fill='y')
        canvas.pack(side='left', fill='both', expand=True)

        # Inner frame inside the canvas
        inner = tk.Frame(canvas, bg=_C_BG)
        win_id = canvas.create_window((0, 0), window=inner, anchor='nw')

        def _on_frame_configure(_e: object) -> None:
            canvas.configure(scrollregion=canvas.bbox('all'))

        def _on_canvas_configure(e: tk.Event) -> None:  # type: ignore[type-arg]
            canvas.itemconfig(win_id, width=e.width)

        inner.bind('<Configure>', _on_frame_configure)
        canvas.bind('<Configure>', _on_canvas_configure)

        # Mousewheel scrolling
        def _on_mousewheel(e: tk.Event) -> None:  # type: ignore[type-arg]
            canvas.yview_scroll(int(-1 * (e.delta / 120)), 'units')

        canvas.bind_all('<MouseWheel>', _on_mousewheel)

        # ── Content inside the scrollable frame ───────────────────────────
        content = tk.Frame(inner, bg=_C_BG, padx=52)
        content.pack(fill='x', expand=True, pady=40)

        # Section heading helper
        def _section(text: str) -> None:
            tk.Label(content, text=text, font=_F_SUB, bg=_C_BG,
                     fg=_C_TEXT).pack(anchor='w', pady=(24, 8))
            _divider(content).pack(fill='x', pady=(0, 16))

        # ── Consent block ─────────────────────────────────────────────────
        _section('INFORMED CONSENT')

        consent_frame = tk.Frame(content, bg=_C_PANEL, padx=20, pady=14,
                                 highlightthickness=1,
                                 highlightbackground=_C_BORDER)
        consent_frame.pack(fill='x')

        consent_sb = tk.Scrollbar(consent_frame, bg=_C_BG,
                                  troughcolor=_C_BG,
                                  activebackground=_C_ACCENT)
        consent_sb.pack(side='right', fill='y')

        consent_box = tk.Text(
            consent_frame,
            height=8,
            wrap='word',
            font=('Courier New', 11),
            bg=_C_PANEL,
            fg=_C_TEXT,
            insertbackground=_C_ACCENT,
            relief='flat',
            bd=0,
            padx=4,
            pady=4,
            yscrollcommand=consent_sb.set,
            state='normal',
        )
        consent_box.pack(fill='x', side='left', expand=True)
        consent_sb.config(command=consent_box.yview)
        consent_box.insert('1.0', CONSENT_TEXT)
        consent_box.config(state='disabled')

        # ── Consent checkbox ──────────────────────────────────────────────
        self.consent_var = tk.BooleanVar(value=False)
        consent_check_frame = tk.Frame(content, bg=_C_BG)
        consent_check_frame.pack(fill='x', pady=(12, 0))
        consent_cb = tk.Checkbutton(
            consent_check_frame,
            text='I have read and understood the informed consent above.',
            variable=self.consent_var,
            font=_F_BODY,
            bg=_C_BG,
            fg=_C_TEXT,
            activebackground=_C_BG,
            activeforeground=_C_TEXT,
            selectcolor=_C_PANEL,
            relief='flat',
            bd=0,
            cursor='hand2',
        )
        consent_cb.pack(anchor='w')

        # ── Demographics form ─────────────────────────────────────────────
        _section('PARTICIPANT INFORMATION')

        def _field_row(label_text: str) -> tk.Frame:
            """Single label + input row with consistent spacing."""
            wrap = tk.Frame(content, bg=_C_BG)
            wrap.pack(fill='x', pady=6)
            tk.Label(wrap, text=label_text, font=_F_LABEL, bg=_C_BG,
                     fg=_C_TEXT, width=20, anchor='w').pack(side='left')
            return wrap

        # Age
        age_wrap = _field_row('Age')
        self.age_var = tk.StringVar()
        _light_entry(age_wrap, self.age_var, width=10).pack(side='left')

        # Gender
        gender_wrap = _field_row('Gender')
        self.gender_var = tk.StringVar()
        _light_combo(gender_wrap, self.gender_var, ['Male', 'Female']).pack(side='left')

        # Handedness
        hand_wrap = _field_row('Handedness')
        self.handedness_var = tk.StringVar()
        _light_combo(hand_wrap, self.handedness_var,
                     ['Left', 'Right', 'Ambidextrous']).pack(side='left')

        # Disability (Yes/No only — no description field)
        disability_wrap = _field_row('Disability')
        self.disability_var = tk.StringVar()
        _light_combo(disability_wrap, self.disability_var, ['No', 'Yes']).pack(side='left')

        # Computer usage
        usage_wrap = _field_row('Daily Computer Use')
        self.usage_var = tk.StringVar()
        _light_combo(usage_wrap, self.usage_var,
                     ['0-2 hours/day', '2-4 hours/day',
                      '4-8 hours/day', '8+ hours/day'],
                     width=24).pack(side='left')

        # ── Submit button ─────────────────────────────────────────────────
        tk.Frame(content, bg=_C_BG, height=8).pack()
        _divider(content).pack(fill='x', pady=(0, 24))

        btn = _accent_button(content, 'I Agree and Begin  →', self._on_begin)
        btn.pack(anchor='w')

        tk.Label(content, text='All fields are required to proceed.',
                 font=_F_SMALL, bg=_C_BG, fg=_C_DIM).pack(
                     anchor='w', pady=(8, 0))

    # ------------------------------------------------------------------
    # Event handlers
    # ------------------------------------------------------------------

    def _on_begin(self) -> None:
        """Validate form, persist the participant record, advance to instructions."""
        if not self.consent_var.get():
            messagebox.showerror(
                'Consent required',
                'Please read and check the informed consent box to continue.',
            )
            return
        age_text = self.age_var.get().strip()
        if not age_text:
            messagebox.showerror('Missing field', 'Please enter your age.')
            return
        try:
            age = int(age_text)
        except ValueError:
            messagebox.showerror('Invalid age', 'Age must be a whole number.')
            return
        if age < 18:
            messagebox.showerror(
                'Age requirement',
                'You must be 18 years or older to participate in this study.',
            )
            return
        if not self.gender_var.get():
            messagebox.showerror('Missing field', 'Please select your gender.')
            return
        if not self.handedness_var.get():
            messagebox.showerror('Missing field', 'Please select your handedness.')
            return
        if not self.disability_var.get():
            messagebox.showerror('Missing field', 'Please answer the disability question.')
            return
        if not self.usage_var.get():
            messagebox.showerror('Missing field', 'Please select your daily computer usage.')
            return

        has_disability = 1 if self.disability_var.get() == 'Yes' else 0

        now = datetime.datetime.now().isoformat()
        participant_id = self.app.db.insert_participant(
            age=age,
            gender=self.gender_var.get(),
            handedness=self.handedness_var.get(),
            has_disability=has_disability,
            disability_description=None,
            computer_usage=self.usage_var.get(),
            consent_given=1,
            consent_timestamp=now,
            created_at=now,
        )
        self.app.show_instructions(participant_id)


# =============================================================================
# INSTRUCTION SCREEN
# =============================================================================

class InstructionScreen(tk.Frame):
    """Task-explanation screen shown between consent and the first block.

    Light-themed centred layout with numbered steps and a prominent begin button.
    """

    def __init__(self, parent: tk.Widget, app: 'FittsLawApp') -> None:
        """Build the instruction screen.

        Args:
            parent: Parent Tkinter widget.
            app:    Main application reference.
        """
        super().__init__(parent, bg=_C_BG)
        self.app = app
        self._build_ui()

    def _build_ui(self) -> None:
        """Lay out instruction content centred on screen."""
        outer = tk.Frame(self, bg=_C_BG)
        outer.place(relx=0.5, rely=0.5, anchor='center')

        # Card container
        card = tk.Frame(outer, bg=_C_PANEL, padx=60, pady=48,
                        highlightthickness=1, highlightbackground=_C_BORDER)
        card.pack()

        # Title
        tk.Label(card, text='HOW TO PLAY',
                 font=('Courier New', 10), bg=_C_PANEL, fg=_C_DIM).pack(anchor='w')
        tk.Label(card, text="Fitts' Law Experiment",
                 font=('Courier New', 28, 'bold'), bg=_C_PANEL, fg=_C_TEXT).pack(
                     anchor='w', pady=(4, 24))

        _divider(card).pack(fill='x', pady=(0, 28))

        # Step helper
        steps = [
            '01', 'Click the black square',
            'A 10×10 px square appears at the screen centre — click it precisely to start the trial.',
            '02', 'Click the red sphere',
            'A sphere appears instantly at a random position. Click it as fast and accurately as you can.',
            '03', 'Misses are okay',
            'If you miss the sphere the trial continues — click until you hit it.',
            '04', '10 blocks of 32 trials',
            'You will complete 320 trials total with optional rest breaks between blocks.',
        ]
        for num, headline, detail in zip(steps[0::3], steps[1::3], steps[2::3]):
            row = tk.Frame(card, bg=_C_PANEL)
            row.pack(fill='x', pady=8)

            # Number badge
            badge = tk.Frame(row, bg=_C_BTN, width=42, height=42)
            badge.pack(side='left', padx=(0, 18))
            badge.pack_propagate(False)
            tk.Label(badge, text=num, font=('Courier New', 12, 'bold'),
                     bg=_C_BTN, fg='#FFFFFF').place(relx=0.5, rely=0.5, anchor='center')

            # Text
            txt = tk.Frame(row, bg=_C_PANEL)
            txt.pack(side='left', fill='x', expand=True)
            tk.Label(txt, text=headline, font=('Courier New', 13, 'bold'),
                     bg=_C_PANEL, fg=_C_TEXT, anchor='w').pack(anchor='w')
            tk.Label(txt, text=detail, font=('Courier New', 11),
                     bg=_C_PANEL, fg=_C_DIM, anchor='w',
                     wraplength=460, justify='left').pack(anchor='w')

        _divider(card).pack(fill='x', pady=(28, 24))

        # Emphasis line
        tk.Label(card, text='Be BOTH fast AND accurate.',
                 font=('Courier New', 14, 'bold'), bg=_C_PANEL,
                 fg=_C_ACCENT).pack(anchor='w', pady=(0, 24))

        btn = _accent_button(card, 'Begin Experiment  →',
                             lambda: self.app.show_trial(block_number=1))
        btn.pack(anchor='w')


# =============================================================================
# BLOCK REST SCREEN
# =============================================================================

class BlockRestScreen(tk.Frame):
    """Inter-block rest screen showing block statistics and continue button.

    Light-themed layout with two prominent stat cards and a progress indicator.
    No mandatory wait — participant can continue immediately.
    """

    def __init__(
        self,
        parent: tk.Widget,
        app: 'FittsLawApp',
        completed_block: int,
        stats: Dict,
    ) -> None:
        """Build the rest screen.

        Args:
            parent:          Parent Tkinter widget.
            app:             Main application reference.
            completed_block: Block number that just finished (1–9).
            stats:           Dict from Database.get_block_stats().
        """
        super().__init__(parent, bg=_C_BG)
        self.app = app
        self.completed_block = completed_block
        self.stats = stats
        self._build_ui()

    def _build_ui(self) -> None:
        """Lay out progress info, stat cards, and continue button."""
        outer = tk.Frame(self, bg=_C_BG)
        outer.place(relx=0.5, rely=0.5, anchor='center')

        next_block = self.completed_block + 1

        # ── Header ───────────────────────────────────────────────────────
        tk.Label(outer, text='BLOCK COMPLETE',
                 font=('Courier New', 11), bg=_C_BG, fg=_C_DIM).pack(anchor='w')
        tk.Label(outer,
                 text=f'Block {self.completed_block}  /  {NUM_BLOCKS}',
                 font=('Courier New', 42, 'bold'), bg=_C_BG, fg=_C_TEXT).pack(
                     anchor='w', pady=(2, 20))

        # Progress bar (block dots)
        dots = tk.Frame(outer, bg=_C_BG)
        dots.pack(anchor='w', pady=(0, 28))
        for i in range(1, NUM_BLOCKS + 1):
            color = _C_ACCENT if i <= self.completed_block else _C_BORDER
            tk.Frame(dots, bg=color, width=28, height=6).pack(
                side='left', padx=2)

        _divider(outer).pack(fill='x', pady=(0, 28))

        # ── Stat cards ────────────────────────────────────────────────────
        errors = self.stats['error_count']
        total  = self.stats['trial_count']
        error_pct = self.stats['error_rate'] * 100.0
        avg_mt = self.stats['avg_mt_ms']

        cards_row = tk.Frame(outer, bg=_C_BG)
        cards_row.pack(anchor='w')

        def _stat_card(parent: tk.Widget, value: str, unit: str,
                       label: str, color: str) -> None:
            """Render a single stat card."""
            card = tk.Frame(parent, bg=_C_PANEL, padx=28, pady=20, width=180,
                            highlightthickness=1, highlightbackground=_C_BORDER)
            card.pack(side='left', padx=(0, 12))
            card.pack_propagate(False)
            row = tk.Frame(card, bg=_C_PANEL)
            row.pack(anchor='w')
            tk.Label(row, text=value, font=('Courier New', 30, 'bold'),
                     bg=_C_PANEL, fg=color).pack(side='left')
            tk.Label(row, text=f' {unit}', font=('Courier New', 14),
                     bg=_C_PANEL, fg=_C_DIM).pack(side='left', pady=4)
            tk.Label(card, text=label, font=('Courier New', 11),
                     bg=_C_PANEL, fg=_C_DIM).pack(anchor='w', pady=(4, 0))

        accuracy = 100.0 - error_pct
        acc_color = _C_GREEN if accuracy >= 90 else (_C_AMBER if accuracy >= 75 else _C_RED)
        mt_color  = _C_GREEN if avg_mt <= 500 else (_C_AMBER if avg_mt <= 800 else _C_RED)

        _stat_card(cards_row, f'{accuracy:.0f}', '%',  'Accuracy',       acc_color)
        _stat_card(cards_row, f'{avg_mt:.0f}',   'ms', 'Avg move time',  mt_color)
        _stat_card(cards_row, f'{errors}',       'misses', 'Total miss clicks', _C_DIM)

        # ── Rest note + continue ──────────────────────────────────────────
        _divider(outer).pack(fill='x', pady=(28, 20))

        tk.Label(outer, text='Take a moment to rest if you need to.',
                 font=('Courier New', 13, 'italic'), bg=_C_BG, fg=_C_DIM).pack(
                     anchor='w', pady=(0, 20))

        if next_block == NUM_BLOCKS:
            btn_text = 'Continue to Final Block  →'
        else:
            btn_text = f'Continue to Block {next_block}  →'

        _accent_button(outer, btn_text,
                       lambda: self.app.show_trial(next_block)).pack(anchor='w')


# =============================================================================
# COMPLETION SCREEN
# =============================================================================

class CompletionScreen(tk.Frame):
    """End-of-experiment summary screen.

    Light-themed layout with prominent headline, five stat cards, and a
    close button. Marks the participant as completed in the database.
    """

    def __init__(
        self,
        parent: tk.Widget,
        app: 'FittsLawApp',
        stats: Dict,
        elapsed_seconds: float,
    ) -> None:
        """Build the completion screen.

        Args:
            parent:          Parent Tkinter widget.
            app:             Main application reference.
            stats:           Dict from Database.get_overall_stats().
            elapsed_seconds: Wall-clock seconds from experiment start to finish.
        """
        super().__init__(parent, bg=_C_BG)
        self.app = app
        self.stats = stats
        self.elapsed = elapsed_seconds
        self._build_ui()

    def _build_ui(self) -> None:
        """Lay out summary statistics and close button."""
        outer = tk.Frame(self, bg=_C_BG)
        outer.place(relx=0.5, rely=0.5, anchor='center')

        elapsed_min = int(self.elapsed // 60)
        elapsed_sec = int(self.elapsed % 60)

        # ── Headline ─────────────────────────────────────────────────────
        tk.Label(outer, text='EXPERIMENT COMPLETE',
                 font=('Courier New', 11), bg=_C_BG, fg=_C_GREEN).pack(anchor='w')
        tk.Label(outer, text='Thank You.',
                 font=('Courier New', 48, 'bold'), bg=_C_BG, fg=_C_TEXT).pack(
                     anchor='w', pady=(2, 24))

        _divider(outer).pack(fill='x', pady=(0, 24))

        # ── Summary stat cards ────────────────────────────────────────────
        grid = tk.Frame(outer, bg=_C_BG)
        grid.pack(anchor='w')

        def _stat_card(parent: tk.Widget, value: str, label: str,
                       color: str, col: int, row_num: int) -> None:
            """Place a stat card in the grid at (row_num, col)."""
            card = tk.Frame(parent, bg=_C_PANEL, padx=24, pady=18, width=200, height=90,
                            highlightthickness=1, highlightbackground=_C_BORDER)
            card.grid(row=row_num, column=col, padx=(0, 10), pady=(0, 10), sticky='nsew')
            card.pack_propagate(False)
            tk.Label(card, text=value, font=('Courier New', 22, 'bold'),
                     bg=_C_PANEL, fg=color).pack(anchor='w')
            tk.Label(card, text=label, font=('Courier New', 11),
                     bg=_C_PANEL, fg=_C_DIM).pack(anchor='w', pady=(2, 0))

        error_color = _C_GREEN if self.stats['error_rate'] < 0.1 else _C_AMBER

        _stat_card(grid, f'{elapsed_min}m {elapsed_sec}s', 'Total time',
                   _C_TEXT, 0, 0)
        _stat_card(grid, f'{self.stats["avg_mt_ms"]:.0f} ms', 'Avg move time',
                   _C_ACCENT, 1, 0)
        _stat_card(grid, f'{self.stats["error_rate"]*100:.1f}%', 'Error rate',
                   error_color, 2, 0)
        _stat_card(grid, f'Block {self.stats["best_block"]}',
                   f'Best  ({self.stats["best_mt"]:.0f} ms avg)',
                   _C_GREEN, 0, 1)
        _stat_card(grid, f'Block {self.stats["worst_block"]}',
                   f'Worst  ({self.stats["worst_mt"]:.0f} ms avg)',
                   _C_RED, 1, 1)

        _divider(outer).pack(fill='x', pady=(14, 20))

        tk.Label(outer,
                 text='Your data has been saved. Thank you for your participation.',
                 font=('Courier New', 12, 'italic'), bg=_C_BG, fg=_C_DIM).pack(
                     anchor='w', pady=(0, 20))

        _accent_button(outer, 'Close', self._on_close,
                       color=_C_RED, hover_color='#C41E1E').pack(anchor='w')

    def _on_close(self) -> None:
        """Close the database connection and destroy the root window."""
        self.app.db.close()
        self.app.root.destroy()


# =============================================================================
# MAIN APPLICATION
# =============================================================================

class FittsLawApp:
    """Root application class managing window creation and screen transitions.

    Owns the Tkinter root window, the Database instance, and the
    ExperimentConfig. Orchestrates screen flow by clearing the window and
    packing new screen frames.
    """

    def __init__(self) -> None:
        """Create the root window, validate screen size, and show welcome screen."""
        self.root = tk.Tk()
        self.root.title("Fitts' Law Pointing Experiment")

        # ── Maximise window — platform-specific approach ──────────────────
        # On macOS, winfo_screenwidth() can return stale values before the
        # window is mapped; using the native fullscreen/zoom attribute is
        # more reliable and satisfies the "near-fullscreen" requirement.
        _sys = platform.system()
        if _sys == 'Darwin':
            # Native macOS fullscreen (green zoom button behaviour)
            self.root.attributes('-fullscreen', True)
            # Allow Escape to exit fullscreen if needed during development
            self.root.bind('<Escape>', lambda e: self.root.attributes('-fullscreen', False))
        elif _sys == 'Windows':
            self.root.state('zoomed')
        else:
            # Linux / other: try zoomed, fall back to explicit geometry
            try:
                self.root.attributes('-zoomed', True)
            except tk.TclError:
                self.root.attributes('-fullscreen', True)

        # Force Tk to process the geometry change so winfo_width/height are
        # accurate by the time TrialScreen reads them via <Configure>.
        self.root.update_idletasks()
        self.root.resizable(False, False)

        # ── Screen-size soft warning ──────────────────────────────────────
        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        # Largest target needs 600 + 60 + 20 = 680 px from centre → 1360 total
        if screen_w < MIN_CANVAS_DIM or screen_h < MIN_CANVAS_DIM:
            messagebox.showwarning(
                'Screen size warning',
                f'Your screen ({screen_w}×{screen_h}) may be too small for some '
                'conditions (e.g. distance=600, diameter=30). Target positions will '
                'be clamped to screen edges when needed. The experiment will still '
                'run correctly.',
            )

        # ── Core objects ──────────────────────────────────────────────────
        self.db = Database()
        self.config = ExperimentConfig()
        self.participant_id: Optional[int] = None
        self._experiment_start_time: float = 0.0

        # Graceful close handler
        self.root.protocol('WM_DELETE_WINDOW', self._on_window_close)

        self.show_welcome()

    # ------------------------------------------------------------------
    # Screen navigation
    # ------------------------------------------------------------------

    def _clear(self) -> None:
        """Destroy all child widgets of the root window."""
        for widget in self.root.winfo_children():
            widget.destroy()

    def show_welcome(self) -> None:
        """Replace current screen with the WelcomeScreen."""
        self._clear()
        WelcomeScreen(self.root, self).pack(fill='both', expand=True)

    def show_instructions(self, participant_id: int) -> None:
        """Replace current screen with InstructionScreen; record experiment start time.

        Args:
            participant_id: Freshly inserted participant ID from the database.
        """
        self.participant_id = participant_id
        self._experiment_start_time = time.perf_counter()
        self._clear()
        InstructionScreen(self.root, self).pack(fill='both', expand=True)

    def show_trial(self, block_number: int) -> None:
        """Replace current screen with a new TrialScreen for the given block.

        Args:
            block_number: Block index 1–10.
        """
        self._clear()
        TrialScreen(self.root, self, block_number).pack(fill='both', expand=True)

    def show_block_rest(self, completed_block: int, stats: Dict) -> None:
        """Replace current screen with the BlockRestScreen.

        Args:
            completed_block: Index of the block that just finished.
            stats:           Stats dict from Database.get_block_stats().
        """
        self._clear()
        BlockRestScreen(self.root, self, completed_block, stats).pack(fill='both', expand=True)

    def show_completion(self) -> None:
        """Mark participant complete, retrieve stats, show CompletionScreen."""
        elapsed = time.perf_counter() - self._experiment_start_time
        completed_at = datetime.datetime.now().isoformat()
        self.db.mark_participant_completed(self.participant_id, completed_at)  # type: ignore[arg-type]
        overall_stats = self.db.get_overall_stats(self.participant_id)  # type: ignore[arg-type]
        self._clear()
        CompletionScreen(self.root, self, overall_stats, elapsed).pack(fill='both', expand=True)

    # ------------------------------------------------------------------
    # Window close
    # ------------------------------------------------------------------

    def _on_window_close(self) -> None:
        """Handle user-initiated window closure at any point in the experiment.

        Commits pending database transactions and closes the connection before
        destroying the window. Partial data remains in the database but the
        participant is NOT marked as completed.
        """
        self.db.close()
        self.root.destroy()

    def run(self) -> None:
        """Enter the Tkinter main event loop."""
        self.root.mainloop()


# =============================================================================
# EXPORT UTILITY  (python fitts_law_app.py --export)
# =============================================================================

def _project_onto_axis(
    click_x: float,
    click_y: float,
    target_x: float,
    target_y: float,
    angle_deg: float,
) -> float:
    """Project a click offset onto the approach axis (screen-centre → target).

    The approach unit vector is (cos θ, –sin θ) in screen coordinates
    (y-axis inverted). The click offset is measured from the target centre.

    Args:
        click_x:  Click x-coordinate.
        click_y:  Click y-coordinate.
        target_x: Target centre x.
        target_y: Target centre y.
        angle_deg: Angle used to place the target (degrees).

    Returns:
        Scalar projection of the click offset onto the approach axis.
    """
    angle_rad = math.radians(angle_deg)
    unit_x = math.cos(angle_rad)
    unit_y = -math.sin(angle_rad)  # invert because screen y is flipped
    offset_x = click_x - target_x
    offset_y = click_y - target_y
    return offset_x * unit_x + offset_y * unit_y


def export_data() -> None:
    """Export all experiment data from SQLite to three CSV files.

    Files written:
    - participants.csv       : one row per participant
    - trials.csv             : one row per trial (all 320 × n_participants)
    - summary_by_condition.csv : aggregated stats per (participant, W, A, direction)
    """
    db = Database()

    # ── participants.csv ──────────────────────────────────────────────────
    participants = db.get_all_participants()
    p_file = 'participants.csv'
    if participants:
        with open(p_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(list(participants[0].keys()))
            for row in participants:
                writer.writerow(list(row))
        print(f'Exported {len(participants)} participant(s) → {p_file}')
    else:
        print('No participant data found.')

    # ── trials.csv ───────────────────────────────────────────────────────
    trials = db.get_all_trials()
    t_file = 'trials.csv'
    if trials:
        with open(t_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(list(trials[0].keys()))
            for row in trials:
                writer.writerow(list(row))
        print(f'Exported {len(trials)} trial(s) → {t_file}')
    else:
        print('No trial data found.')

    # ── summary_by_condition.csv ─────────────────────────────────────────
    # Group trials by (participant_id, target_diameter, target_distance, direction)
    groups: Dict[Tuple, List] = {}
    for row in trials:
        key = (
            int(row['participant_id']),
            float(row['target_diameter']),
            float(row['target_distance']),
            str(row['direction']),
        )
        groups.setdefault(key, []).append(row)

    summary_rows: List[Dict] = []
    for (pid, diameter, distance, direction), group_rows in sorted(groups.items()):
        mts    = [float(r['movement_time_ms'])     for r in group_rows]
        dists  = [float(r['actual_distance_travelled']) for r in group_rows]
        errors = [int(r['errors_in_trial'])         for r in group_rows]  # total miss clicks
        n = len(mts)

        nominal_id = ExperimentConfig.shannon_id(distance, diameter)

        # Effective width: project click coords onto approach axis, compute SD
        projections = [
            _project_onto_axis(
                float(r['click_x']),
                float(r['click_y']),
                float(r['target_center_x']),
                float(r['target_center_y']),
                float(r['angle_degrees']),
            )
            for r in group_rows
        ]

        we: Optional[float] = None
        ide: Optional[float] = None
        if len(projections) >= 2:
            sd_proj = statistics.stdev(projections)
            if sd_proj > 0:
                we = 4.133 * sd_proj
                ide = ExperimentConfig.shannon_id(distance, we)

        summary_rows.append({
            'participant_id': pid,
            'target_diameter': diameter,
            'target_distance': distance,
            'direction': direction,
            'index_of_difficulty': round(nominal_id, 4),
            'mean_movement_time_ms': round(statistics.mean(mts), 3),
            'median_movement_time_ms': round(statistics.median(mts), 3),
            'sd_movement_time_ms': round(statistics.stdev(mts), 3) if n >= 2 else None,
            'mean_distance_travelled': round(statistics.mean(dists), 3),
            'total_misses': sum(errors),
            'error_rate': round(sum(errors) / n, 4),  # avg misses per trial
            'n_trials': n,
            'effective_width_we': round(we, 4) if we is not None else None,
            'effective_id': round(ide, 4) if ide is not None else None,
        })

    s_file = 'summary_by_condition.csv'
    if summary_rows:
        with open(s_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f'Exported {len(summary_rows)} condition summary rows → {s_file}')
    else:
        print('No condition summary data to export.')

    db.close()


# =============================================================================
# ANALYSIS SCRIPT  (python fitts_law_app.py --analyze)
# =============================================================================

def run_analysis() -> None:
    """Run statistical analysis on completed-participant data.

    Requires numpy and matplotlib. Prints descriptive statistics to the
    console and saves two regression plots as PNG files.
    """
    try:
        import numpy as np
        import matplotlib.pyplot as plt
        import matplotlib.ticker as mticker
    except ImportError:
        print('Analysis requires numpy and matplotlib.')
        print('Install with:  pip install numpy matplotlib')
        sys.exit(1)

    db = Database()
    completed_ids = db.get_completed_participant_ids()

    if not completed_ids:
        print('No completed participants found in the database.')
        db.close()
        return

    print(f'\nCompleted participants included: {len(completed_ids)}'
          f'  (IDs: {completed_ids})\n')

    all_trials = db.get_trials_for_participants(completed_ids)
    if not all_trials:
        print('No trial data found for completed participants.')
        db.close()
        return

    # ── Convert to numpy-friendly structures ─────────────────────────────
    pids     = np.array([r['participant_id']    for r in all_trials], dtype=float)
    diams    = np.array([r['target_diameter']   for r in all_trials], dtype=float)
    dists    = np.array([r['target_distance']   for r in all_trials], dtype=float)
    dirs_arr = np.array([r['direction']         for r in all_trials], dtype=str)
    blocks   = np.array([r['block_number']      for r in all_trials], dtype=int)
    ids_arr  = np.array([r['index_of_difficulty'] for r in all_trials], dtype=float)
    mts      = np.array([r['movement_time_ms']  for r in all_trials], dtype=float)
    errs     = np.array([r['is_error']          for r in all_trials], dtype=int)
    click_xs = np.array([r['click_x']           for r in all_trials], dtype=float)
    click_ys = np.array([r['click_y']           for r in all_trials], dtype=float)
    tgt_xs   = np.array([r['target_center_x']   for r in all_trials], dtype=float)
    tgt_ys   = np.array([r['target_center_y']   for r in all_trials], dtype=float)
    ang_degs = np.array([r['angle_degrees']      for r in all_trials], dtype=float)

    # ── Helper: linear regression ─────────────────────────────────────────
    def linear_regression(x: 'np.ndarray', y: 'np.ndarray') -> Tuple:
        """Compute least-squares linear fit and goodness-of-fit statistics.

        Args:
            x: Independent variable array.
            y: Dependent variable array.

        Returns:
            Tuple of (slope b, intercept a, r_squared, r_pearson).
        """
        n_pts = len(x)
        mean_x, mean_y = np.mean(x), np.mean(y)
        ss_xx = np.sum((x - mean_x) ** 2)
        ss_yy = np.sum((y - mean_y) ** 2)
        ss_xy = np.sum((x - mean_x) * (y - mean_y))
        b = ss_xy / ss_xx
        a = mean_y - b * mean_x
        y_pred = a + b * x
        ss_res = np.sum((y - y_pred) ** 2)
        r_sq = 1.0 - ss_res / ss_yy if ss_yy > 0 else 0.0
        r_val = ss_xy / math.sqrt(ss_xx * ss_yy) if ss_xx > 0 and ss_yy > 0 else 0.0
        return b, a, r_sq, r_val

    # ── Helper: scatter + regression plot ────────────────────────────────
    def make_regression_plot(
        x_vals: 'np.ndarray',
        y_vals: 'np.ndarray',
        b: float,
        a: float,
        r_sq: float,
        x_label: str,
        title: str,
        filename: str,
        point_labels: Optional[List[str]] = None,
    ) -> None:
        """Save a scatter plot with regression line as a PNG.

        Args:
            x_vals:       Array of x (ID) values for each condition.
            y_vals:       Array of y (mean MT) values for each condition.
            b:            Regression slope.
            a:            Regression intercept.
            r_sq:         R-squared value.
            x_label:      X-axis label string.
            title:        Plot title.
            filename:     Output PNG filename.
            point_labels: Optional list of strings for data-point annotations.
        """
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter(x_vals, y_vals, color='#C62828', zorder=5, s=60, label='Conditions')

        if point_labels:
            for xi, yi, lbl in zip(x_vals, y_vals, point_labels):
                ax.annotate(lbl, (xi, yi), textcoords='offset points',
                            xytext=(5, 4), fontsize=8, color='#555')

        x_line = np.linspace(x_vals.min() - 0.2, x_vals.max() + 0.2, 200)
        ax.plot(x_line, a + b * x_line, color='#1565C0', linewidth=2,
                label=f'MT = {a:.1f} + {b:.1f} × ID')

        ax.set_xlabel(x_label, fontsize=12)
        ax.set_ylabel('Mean Movement Time (ms)', fontsize=12)
        ax.set_title(title, fontsize=13, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, linestyle='--', alpha=0.4)
        textstr = f'$R^2$ = {r_sq:.4f}   IP = 1/b = {1000.0/b:.1f} bits/s'
        ax.text(0.97, 0.05, textstr, transform=ax.transAxes, fontsize=10,
                ha='right', va='bottom',
                bbox=dict(boxstyle='round,pad=0.3', fc='wheat', alpha=0.6))
        plt.tight_layout()
        plt.savefig(filename, dpi=150)
        plt.close()
        print(f'Saved plot → {filename}')

    # ── (b) Nominal ID regression ─────────────────────────────────────────
    print('=' * 60)
    print('NOMINAL ID REGRESSION  (MT = a + b × ID)')
    print('=' * 60)

    unique_aw = sorted(set(zip(diams, dists)))  # 16 (A, W) combinations
    nominal_id_vals: List[float] = []
    nominal_mt_vals: List[float] = []
    aw_labels: List[str] = []

    for diam, dist in unique_aw:
        mask = (diams == diam) & (dists == dist)
        mean_mt = float(np.mean(mts[mask]))
        nid = ExperimentConfig.shannon_id(dist, diam)
        nominal_id_vals.append(nid)
        nominal_mt_vals.append(mean_mt)
        aw_labels.append(f'A={int(dist)}\nW={int(diam)}')

    nid_arr = np.array(nominal_id_vals)
    nmt_arr = np.array(nominal_mt_vals)
    b_nom, a_nom, rsq_nom, r_nom = linear_regression(nid_arr, nmt_arr)

    print(f'Regression equation:  MT = {a_nom:.2f} + {b_nom:.2f} × ID')
    print(f'R-squared:            {rsq_nom:.4f}')
    print(f'Pearson r:            {r_nom:.4f}')
    print(f'Intercept a:          {a_nom:.2f} ms')
    print(f'Slope b:              {b_nom:.2f} ms/bit')
    print(f'Throughput IP = 1/b:  {1000.0/b_nom:.2f} bits/s\n')

    make_regression_plot(
        nid_arr, nmt_arr, b_nom, a_nom, rsq_nom,
        x_label='Index of Difficulty — Nominal ID (bits)',
        title="Fitts' Law — Nominal ID Regression",
        filename='fitts_law_regression_nominal.png',
        point_labels=aw_labels,
    )

    # ── (c) Effective ID regression ───────────────────────────────────────
    print('=' * 60)
    print('EFFECTIVE ID REGRESSION  (MT = a + b × IDe)')
    print('=' * 60)

    # Pre-compute per-trial axis projections
    ang_rad = np.radians(ang_degs)
    unit_x = np.cos(ang_rad)
    unit_y = -np.sin(ang_rad)   # invert for screen y
    proj = (click_xs - tgt_xs) * unit_x + (click_ys - tgt_ys) * unit_y

    eff_id_vals: List[float] = []
    eff_mt_vals: List[float] = []
    we_labels: List[str] = []
    valid_aw: List[Tuple] = []

    for diam, dist in unique_aw:
        mask = (diams == diam) & (dists == dist)
        proj_cond = proj[mask]
        if len(proj_cond) < 2:
            continue
        sd_proj = float(np.std(proj_cond, ddof=1))
        if sd_proj <= 0:
            continue
        we = 4.133 * sd_proj
        ide = ExperimentConfig.shannon_id(dist, we)
        mean_mt = float(np.mean(mts[mask]))
        eff_id_vals.append(ide)
        eff_mt_vals.append(mean_mt)
        we_labels.append(f'A={int(dist)}\nW={int(diam)}')
        valid_aw.append((diam, dist))

    if eff_id_vals:
        eid_arr = np.array(eff_id_vals)
        emt_arr = np.array(eff_mt_vals)
        b_eff, a_eff, rsq_eff, r_eff = linear_regression(eid_arr, emt_arr)

        print(f'Regression equation:  MT = {a_eff:.2f} + {b_eff:.2f} × IDe')
        print(f'R-squared:            {rsq_eff:.4f}')
        print(f'Pearson r:            {r_eff:.4f}')
        print(f'Intercept a:          {a_eff:.2f} ms')
        print(f'Slope b:              {b_eff:.2f} ms/bit')
        print(f'Throughput IP = 1/b:  {1000.0/b_eff:.2f} bits/s\n')

        make_regression_plot(
            eid_arr, emt_arr, b_eff, a_eff, rsq_eff,
            x_label='Effective Index of Difficulty — IDe (bits)',
            title="Fitts' Law — Effective ID Regression (We-adjusted)",
            filename='fitts_law_regression_effective.png',
            point_labels=we_labels,
        )
    else:
        print('Insufficient data to compute effective ID regression.\n')

    # ── (d) Descriptive statistics ────────────────────────────────────────
    print('=' * 60)
    print('DESCRIPTIVE STATISTICS')
    print('=' * 60)

    print(f'\nAll trials  (N = {len(mts)}):')
    print(f'  Grand mean MT:  {np.mean(mts):.1f} ms')
    print(f'  SD MT:          {np.std(mts, ddof=1):.1f} ms')
    print(f'  Min MT:         {np.min(mts):.1f} ms')
    print(f'  Max MT:         {np.max(mts):.1f} ms')
    print(f'  Overall error rate: {np.mean(errs) * 100:.2f}%\n')

    print('Per-participant:')
    print(f'  {"ID":>4}  {"Mean MT (ms)":>14}  {"Error rate":>12}  {"N":>6}')
    print(f'  {"-"*4}  {"-"*14}  {"-"*12}  {"-"*6}')
    for pid_val in sorted(set(pids)):
        mask = pids == pid_val
        print(f'  {int(pid_val):>4}  {np.mean(mts[mask]):>14.1f}  '
              f'{np.mean(errs[mask]) * 100:>11.1f}%  {int(mask.sum()):>6}')

    print('\nBy direction:')
    for d_val in ['left', 'right']:
        mask = dirs_arr == d_val
        print(f'  {d_val:>5}: mean MT = {np.mean(mts[mask]):.1f} ms  '
              f'(N = {mask.sum()})')

    print('\nBy block number (learning curve):')
    print(f'  {"Block":>6}  {"Mean MT (ms)":>14}  {"Error rate":>12}  {"N":>6}')
    print(f'  {"-"*6}  {"-"*14}  {"-"*12}  {"-"*6}')
    for blk in range(1, NUM_BLOCKS + 1):
        mask = blocks == blk
        if mask.sum() == 0:
            continue
        print(f'  {blk:>6}  {np.mean(mts[mask]):>14.1f}  '
              f'{np.mean(errs[mask]) * 100:>11.1f}%  {int(mask.sum()):>6}')

    db.close()
    print('\nAnalysis complete.')


# =============================================================================
# ENTRY POINT
# =============================================================================

def main() -> None:
    """Parse command-line arguments and dispatch to the correct mode."""
    parser = argparse.ArgumentParser(
        description="Fitts' Law Testing Suite",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Modes:
  (no flags)   Launch the experiment GUI
  --export     Export SQLite data to CSV files in the current directory
  --analyze    Run statistical analysis (requires numpy and matplotlib)
        """,
    )
    parser.add_argument(
        '--export',
        action='store_true',
        help='Export all data to CSV files (participants.csv, trials.csv, summary_by_condition.csv)',
    )
    parser.add_argument(
        '--analyze',
        action='store_true',
        help='Run Fitts\' Law regression analysis and print descriptive statistics',
    )
    args = parser.parse_args()

    if args.export:
        export_data()
    elif args.analyze:
        run_analysis()
    else:
        app = FittsLawApp()
        app.run()


if __name__ == '__main__':
    main()


# =============================================================================
# README
# =============================================================================
#
# FITTS' LAW TESTING SUITE — Quick Reference
# ==========================================
#
# 1. RUN THE EXPERIMENT
# ---------------------
#     python fitts_law_app.py
#
#   - A near-fullscreen window opens (92% of screen dimensions, locked size).
#   - Complete the informed consent form and participant demographics.
#   - Read the on-screen instructions, then click "Begin Experiment".
#   - For each trial: click the black square at screen centre to start, then
#     click the red sphere as quickly and accurately as possible.
#   - 10 blocks × 32 trials = 320 trials per participant (~15-20 min).
#   - Rest screens appear between blocks with block-level statistics.
#   - A summary screen appears at completion.
#
# 2. EXPORT DATA TO CSV
# ----------------------
#     python fitts_law_app.py --export
#
#   Writes three CSV files to the current directory:
#   - participants.csv          : one row per participant (demographics, consent)
#   - trials.csv                : one row per trial (all 320 × N participants)
#   - summary_by_condition.csv  : aggregated per (participant, W, A, direction)
#                                 including effective width (We) and IDe
#
# 3. RUN STATISTICAL ANALYSIS
# ----------------------------
#     python fitts_law_app.py --analyze
#
#   Requires: pip install numpy matplotlib
#   - Loads only COMPLETED participants (all 10 blocks finished).
#   - Prints descriptive stats: grand mean MT, SD, error rate, per-participant
#     summary, learning curve by block, breakdown by direction.
#   - Runs linear regression MT = a + b×ID using both nominal and effective ID.
#   - Saves two scatter plots with regression lines:
#       fitts_law_regression_nominal.png   (nominal ID)
#       fitts_law_regression_effective.png (We-adjusted IDe)
#
# 4. DATABASE
# -----------
#   File: fitts_law_experiment.db  (SQLite3, in current working directory)
#   - Created automatically on first run; never overwritten.
#   - Accumulates data from all participants across sessions.
#   Tables:
#     participants  : demographics, consent, completed flag
#     trials        : one row per trial — all timing, coordinates, angle,
#                     path length, hit/miss, index of difficulty
#
# 5. CSV EXPORT FILES
# -------------------
#   participants.csv
#       participant_id, age, gender, handedness, has_disability,
#       disability_description, computer_usage, consent_given,
#       consent_timestamp, created_at, completed, completed_at
#
#   trials.csv
#       trial_id, participant_id, block_number, trial_number_in_block,
#       target_diameter, target_distance, direction, angle_degrees,
#       target_center_x, target_center_y, index_of_difficulty,
#       movement_time_ms, actual_distance_travelled, click_x, click_y,
#       is_error, timestamp
#
#   summary_by_condition.csv
#       participant_id, target_diameter, target_distance, direction,
#       index_of_difficulty, mean_movement_time_ms, median_movement_time_ms,
#       sd_movement_time_ms, mean_distance_travelled, error_rate, n_trials,
#       effective_width_we, effective_id
#
# DEPENDENCIES
# ------------
#   Experiment GUI   : Python 3.8+ standard library only
#                      (tkinter, sqlite3, time, math, random, csv, argparse,
#                       datetime, statistics, threading, io, struct, subprocess,
#                       tempfile, os, platform)
#   Analysis mode    : numpy, matplotlib  (pip install numpy matplotlib)
#
# DESIGN NOTES
# ------------
#   - Shannon formulation (MacKenzie 1992): ID = log2(A/W + 1)
#   - Dual RNG: task ORDER seeded with participant_id*100+block_number
#     for reproducibility; target ANGLES use an unseeded Random() instance.
#   - Movement time measured with time.perf_counter() for sub-millisecond
#     resolution; timer starts after canvas.update_idletasks() ensures the
#     sphere is visible before timing begins.
#   - Cursor path = sum of Euclidean segments between consecutive Motion events.
#   - Effective width We = 4.133 × SD of click offsets projected onto the
#     approach axis (cos θ, –sin θ), NOT raw x-coordinates.
#
