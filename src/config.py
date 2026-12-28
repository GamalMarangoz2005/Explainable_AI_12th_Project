from pathlib import Path

RANDOM_SEED = 42
TEST_SIZE = 0.20
CV_SPLITS = 5

ROOT_DIR = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

PIPELINE_PATH = ARTIFACTS_DIR / "credit_risk_pipeline.joblib"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"
AUDIT_LOG_PATH = ARTIFACTS_DIR / "audit_log.jsonl"

# Immutable attributes must NEVER be altered in counterfactual recommendations
IMMUTABLE_FEATURES = {"age_years", "personal_status_sex", "foreign_worker"}

# Sensitive groups for fairness auditing
SENSITIVE_COLS = ["age_group", "sex_proxy"]