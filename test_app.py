"""Проверки двух режимов, импорта, валидации, экспорта и неизменности прогнозов."""
from pathlib import Path
import json
from io import BytesIO
import joblib
import pandas as pd
import numpy as np
from streamlit.testing.v1 import AppTest
from app import read_schedule, validate_schedule, score_schedule, classify_schedule, safe_export, assess, REQUIRED
root = Path(__file__).resolve().parent
bundle=joblib.load(root/"ozon_risk_model.joblib")
threshold=bundle["threshold_f1"]
examples=json.loads((root/"examples.json").read_text())
for name, count in [("schedule_example.csv",1027),("schedule_template.xlsx",8)]:
    frame=read_schedule((root/name).read_bytes(),name)
    valid,errors=validate_schedule(frame)
    assert errors.empty and len(valid)==count
    scored=score_schedule(valid,bundle)
    assert np.allclose(scored.risk_pct.values, bundle["pipeline"].predict_proba(valid[bundle["features"]])[:,1]*100)
    for i in [0,len(valid)-1]:
        assert np.isclose(scored.iloc[i].risk_pct,assess(valid.iloc[i].to_dict(),bundle,threshold)["score"]*100)
    classified=classify_schedule(scored,threshold)
    assert classified.risk_pct.is_monotonic_decreasing
    assert len(pd.read_csv(BytesIO(safe_export(classified,"csv")),sep=";"))==count
    assert len(pd.read_excel(BytesIO(safe_export(classified,"xlsx"))))==count
    print(name, count, "— импорт, расчёт, экспорт, совпадение оценок OK")
    bad=frame.copy(); bad.loc[0,"start_day"]="999"; bad.loc[1,"batch_id"]=bad.loc[0,"batch_id"]
    assert validate_schedule(bad)[0] is None
    bad=frame.copy(); bad.loc[0,"planning_month"]="2025-11"
    assert validate_schedule(bad)[0] is None
    bad=frame.copy(); bad.loc[0,"raw_coverage_pct"]=""
    assert validate_schedule(bad)[0] is None
try:
    read_schedule(b"batch_id;planning_month\nA;2025-10","bad.csv")
    raise AssertionError("Missing columns not rejected")
except ValueError: pass
at=AppTest.from_file(str(root/"app.py")).run(timeout=60)
assert not at.exception
assert at.radio(key="work_mode").value=="Месячное расписание"
at.button(key="batch_run").click().run(timeout=60)
assert not at.exception
assert [m.value for m in at.metric]==["1027","359","170","566"]
at.multiselect(key="risk_filter").set_value(["Повышенный"]).run(timeout=60)
assert not at.exception and len(at.dataframe[0].value)==359
at.multiselect(key="site_filter").set_value(["Озон Фарм"]).run(timeout=60)
assert not at.exception and set(at.dataframe[0].value.site)=={"Озон Фарм"}
at.selectbox(key="sort_filter").set_value("Риск: по возрастанию").run(timeout=60)
assert at.dataframe[0].value.risk_pct.is_monotonic_increasing
at.radio(key="work_mode").set_value("Индивидуальный анализ серии").run(timeout=60)
for i,case in enumerate(examples):
    at.selectbox(key="example").set_value(case["label"]).run(timeout=60)
    at.button[0].click().run(timeout=60)
    assert not at.exception
    risk=float(at.metric[0].value.rstrip("%"))/100
    assert abs(risk-assess(case["values"],bundle,threshold)["score"])<0.0006
    if i==0: assert risk>=threshold and at.warning and not at.error
    elif i==1: assert risk<threshold and len(at.success)==2 and not at.error
    else: assert risk<threshold and any("Условия запуска не выполнены" in e.value for e in at.error)
    print(case["batch_id"],at.metric[0].value,"— индивидуальный анализ OK")
at.number_input(key="campaign_size").set_value(1)
at.number_input(key="batch_in_campaign").set_value(2)
at.button[0].click().run(timeout=60)
assert not at.exception and not at.metric and any("Позиция в кампании" in e.value for e in at.error)
print("Все проверки пройдены.")
