import json
import logging
import os
from pathlib import Path

import joblib
import numpy as np
from catboost import CatBoostClassifier, Pool

logger = logging.getLogger(__name__)
CONTAINER_MODELS_DIR = Path("/app/models")
LOCAL_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR = CONTAINER_MODELS_DIR if CONTAINER_MODELS_DIR.exists() else LOCAL_MODELS_DIR


class Scorer:
    def __init__(self) -> None:
        # CPU-only inference
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

        self.mode = None
        self.meta = None
        self.models = {}
        self.cb_model = None
        self.cb_classifier = None

        hw1_meta = MODELS_DIR / "meta.json"
        hw1_catboost = MODELS_DIR / "catboost_42.joblib"
        lecture_catboost = MODELS_DIR / "my_catboost.cbm"

        if hw1_meta.exists():
            self.meta = json.loads(hw1_meta.read_text(encoding="utf-8"))
            seeds = self.meta.get("seeds", [42])
            ensemble_available = True
            for seed in seeds:
                lgb_path = MODELS_DIR / f"lgb_{seed}.joblib"
                cb_path = MODELS_DIR / f"catboost_{seed}.joblib"
                et_path = MODELS_DIR / f"et_{seed}.joblib"
                if not (lgb_path.exists() and cb_path.exists() and et_path.exists()):
                    ensemble_available = False
                    break

            if ensemble_available:
                self.mode = "hw1_ensemble"
                for seed in seeds:
                    self.models[seed] = {
                        "lgb": joblib.load(MODELS_DIR / f"lgb_{seed}.joblib"),
                        "cb": joblib.load(MODELS_DIR / f"catboost_{seed}.joblib"),
                        "et": joblib.load(MODELS_DIR / f"et_{seed}.joblib"),
                    }
                logger.info("Loaded HW1 ensemble models for seeds=%s", seeds)
            elif hw1_catboost.exists():
                # Безопасный fallback: если нет LGB/ET артефактов, используем CatBoost из ДЗ1.
                self.mode = "hw1_regressor"
                self.cb_model = joblib.load(hw1_catboost)
                logger.info("Loaded HW1 CatBoost-only fallback from %s", hw1_catboost)
        elif lecture_catboost.exists():
            self.mode = "lecture_classifier"
            self.cb_classifier = CatBoostClassifier()
            self.cb_classifier.load_model(str(lecture_catboost))
            logger.info("Loaded lecture CatBoost classifier from %s", lecture_catboost)
        else:
            msg = (
                "No model found. Expected either "
                "/app/models/catboost_42.joblib with /app/models/meta.json "
                "or /app/models/my_catboost.cbm"
            )
            raise FileNotFoundError(msg)

    def predict_score(self, x_lgb, x_cb) -> np.ndarray:
        if self.mode == "hw1_ensemble":
            w_lgb = float(self.meta["w_lgb"])
            w_cb = float(self.meta["w_cb"])
            w_et = float(self.meta["w_et"])
            seeds = self.meta["seeds"]

            pred_sum = np.zeros(len(x_lgb), dtype=float)
            for seed in seeds:
                m = self.models[seed]
                p_l = np.asarray(m["lgb"].predict(x_lgb), dtype=float)
                p_c = np.asarray(
                    m["cb"].predict(Pool(x_cb, cat_features=self.meta["cat_names"])),
                    dtype=float,
                )
                p_e = np.asarray(m["et"].predict(x_lgb), dtype=float)
                pred_sum += w_lgb * p_l + w_cb * p_c + w_et * p_e

            raw_pred = np.clip(pred_sum / len(seeds), 0.0, 500.0)
            return np.clip(raw_pred / 500.0, 0.0, 1.0)

        if self.mode == "hw1_regressor":
            raw_pred = self.cb_model.predict(Pool(x_cb, cat_features=self.meta["cat_names"]))
            return np.clip(np.asarray(raw_pred, dtype=float) / 500.0, 0.0, 1.0)

        if self.mode == "lecture_classifier":
            return self.cb_classifier.predict_proba(x_cb)[:, 1]

        raise RuntimeError(f"Unsupported scorer mode: {self.mode}")


_scorer: Scorer | None = None


def get_scorer() -> Scorer:
    global _scorer
    if _scorer is None:
        _scorer = Scorer()
    return _scorer


def make_pred(x_lgb, x_cb) -> np.ndarray:
    return get_scorer().predict_score(x_lgb, x_cb)
