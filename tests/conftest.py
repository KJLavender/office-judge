import os
import tempfile

# office_judge.app builds its judge on import: keep the tests offline and away from real data
os.environ["OFFICE_JUDGE_DATA_DIR"] = tempfile.mkdtemp()
os.environ["OFFICE_JUDGE_PRIMARY"] = "demo"
os.environ["OFFICE_JUDGE_FALLBACK"] = os.environ["OFFICE_JUDGE_WRITER"] = "off"
for name in ("TYPESAFE_API_KEY", "TYPESAFE_BASE_URL", "TYPESAFE_DEFAULT_MODEL", "TYPESAFE_TIMEOUT"):
    os.environ.pop(name, None)
