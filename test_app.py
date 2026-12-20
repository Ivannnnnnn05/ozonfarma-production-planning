"""Проверки интерфейса и связи с обученной моделью: python test_app.py."""
from pathlib import Path
import json
import joblib
from streamlit.testing.v1 import AppTest

root = Path(__file__).resolve().parent
examples = json.loads((root / "examples.json").read_text(encoding="utf-8"))
threshold = joblib.load(root / "ozon_risk_model.joblib")["threshold_f1"]
at = AppTest.from_file(str(root / "app.py")).run(timeout=40)
assert not at.exception
for i, case in enumerate(examples):
    at.selectbox(key="example").set_value(case["label"]).run(timeout=40)
    at.button[0].click().run(timeout=40)
    assert not at.exception
    risk = float(at.metric[0].value.rstrip("%")) / 100
    if i == 0:
        assert risk >= threshold and at.warning
        assert not at.error
    elif i == 1:
        assert risk < threshold and len(at.success) == 2 and not at.error
    else:
        assert risk < threshold and any("Условия запуска не выполнены" in e.value for e in at.error)
    print(case["batch_id"], at.metric[0].value, "— проверка пройдена")
# Некорректная позиция в кампании должна быть отклонена без оценки.
at.number_input(key="campaign_size").set_value(1)
at.number_input(key="batch_in_campaign").set_value(2)
at.button[0].click().run(timeout=40)
assert not at.exception and not at.metric
assert any("Позиция в кампании" in e.value for e in at.error)
print("Некорректная позиция в кампании — отклонена.")
