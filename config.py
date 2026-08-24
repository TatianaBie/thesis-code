"""Final simulation specification used in the thesis figures."""

from pathlib import Path


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
MAIN_FIGURES = FIGURES / "main"
APPENDIX_FIGURES = FIGURES / "appendix"
CONCEPTUAL_FIGURES = FIGURES / "conceptual"

REPETITIONS = 10_000
SEED = 1
ALPHA = 0.05
HORIZONS = (20, 50, 100)
MAX_HORIZON = max(HORIZONS)

EFFECTS = (-1, -0.5, -0.3, -0.2, -0.1, -0.05,
           0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1)
MAIN_EFFECTS = (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0)
MAIN_EFFECT_LABELS = ("0", "0.1", "0.2", "0.3", "0.5", "0.7", "1")

SCALE_PRECISIONS = (0.25, 0.5, 1, 2, 5, 10)
SAFE_DELTAS = (0.05, 0.1, 0.2, 0.5, 1)
UI_BURN_INS = (2, 10)
UI_NIG_BURN_IN = 20

TITLE_SIZE = 12
LABEL_SIZE = 12
TICK_SIZE = 12
LEGEND_SIZE = 12

PANEL_WIDTH = 7.2
PANEL_HEIGHT = 4.6

METHOD_COLORS = {
    "peeking": "#7f7f7f",
    "scale": "#2166ac",
    "universal": "#1a9850",
    "safe": "#c62828",
}

DISTRIBUTIONS = (
    {"name": "normal", "label": "Normal"},
    {"name": "student_t", "label": "Student t (df=3)", "df": 3.0},
    {
        "name": "centered_lognormal",
        "label": "Centered lognormal (shape=0.5)",
        "shape": 0.5,
    },
    {
        "name": "gamma",
        "label": "Centered gamma (shape=0.5)",
        "shape": 0.5,
    },
    {
        "name": "contaminated_normal",
        "label": "5% scale contamination",
        "probability": 0.05,
        "outlier_sd": 5.0,
    },
    {
        "name": "shifted_outlier_contamination",
        "label": "5% shifted outliers",
        "probability": 0.05,
        "shift": 5.0,
    },
)
