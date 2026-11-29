import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from lightgbm import LGBMClassifier

    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

from database_and_engine import CHECKPOINT_LATE_MIN
from ml_classifier import (
    CLINICAL_FEATURE_LABELS,
    FEATURE_COLUMNS,
    build_plain_english_why,
    explain_minute_prediction,
    forecast_regression_trajectory,
    prepare_training_cohort,
)

TOUCH_CHART_CONFIG = {
    "scrollZoom": True,
    "displayModeBar": True,
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "zoom2d"],
}
