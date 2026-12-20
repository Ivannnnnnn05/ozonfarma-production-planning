from pathlib import Path
import math
import json
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
FIELD = {
    "site": "Производственная площадка",
    "dosage_form": "Лекарственная форма",
    "priority": "Приоритет серии",
    "start_day": "День месяца запуска",
    "campaign_size": "Серий в кампании",
    "batch_in_campaign": "Позиция в кампании",
    "batch_size_packs": "Размер серии, уп.",
    "available_machine_hours": "Доступный фонд, машино-ч",
    "planned_reserved_load_pct": "Зарезервированный фонд, %",
    "staff_availability_pct": "Доступность персонала, %",
    "planned_standard_hours": "Норма производства, ч",
    "planned_wash_hours": "Норма отмывки, ч",
    "planned_setup_hours": "Норма переналадки, ч",
    "buffer_hours": "Резерв времени серии, ч",
    "raw_coverage_pct": "Обеспеченность сырьём, %",
    "packaging_coverage_pct": "Обеспеченность упаковкой, %",
    "quality_pending_at_draft": "Статус качества на дату проекта",
    "readiness_margin_hours": "Запас до старта от ожидаемой готовности, ч",
    "maintenance_backlog_hours": "Объём отложенных технических работ, ч",
    "historical_downtime_event_pct": "История серий с простоями, %",
    "historical_resource_overrun_pct": "Отклонение длительности на ресурсе, %",
    "historical_product_overrun_pct": "Отклонение длительности по изделию, %",
    "historical_supplier_late_pct": "История просроченных поставок, %",
    "historical_quality_extra_hours": "История доп. времени контроля качества, ч",
    "queue_position": "Позиция в очереди ресурса",
    "prior3_buffer_mean": "Средний резерв предыдущих трёх серий, ч",
    "prior3_process_hours": "Сумма норм предыдущих трёх серий, ч",
}
# Limits are the modeled domain; avoid pretending the model supports all schedules.
NUM = {
    "start_day": (1, 29, 1),
    "campaign_size": (1, 8, 1),
    "batch_in_campaign": (1, 8, 1),
    "batch_size_packs": (4000, 160000, 500),
    "available_machine_hours": (600.0, 11000.0, 1.0),
    "planned_reserved_load_pct": (0.0, 100.0, 0.1),
    "staff_availability_pct": (80.0, 100.0, 0.1),
    "planned_standard_hours": (6.0, 54.0, 0.5),
    "planned_wash_hours": (0.5, 8.0, 0.5),
    "planned_setup_hours": (0.0, 3.0, 0.5),
    "buffer_hours": (0, 24, 1),
    "raw_coverage_pct": (65.0, 100.0, 0.1),
    "packaging_coverage_pct": (70.0, 100.0, 0.1),
    "readiness_margin_hours": (0.0, 850.0, 0.5),
    "maintenance_backlog_hours": (0.0, 60.0, 0.1),
    "historical_downtime_event_pct": (0.0, 100.0, 0.1),
    "historical_resource_overrun_pct": (-10.0, 35.0, 0.1),
    "historical_product_overrun_pct": (-10.0, 35.0, 0.1),
    "historical_supplier_late_pct": (0.0, 100.0, 0.1),
    "historical_quality_extra_hours": (0.0, 60.0, 0.1),
    "queue_position": (1, 40, 1),
    "prior3_buffer_mean": (0.0, 24.0, 0.1),
    "prior3_process_hours": (0.0, 186.0, 0.5),
}
CAT = {
    "site": ["Озон", "Озон Фарм"],
    "dosage_form": ["Таблетки", "Капсулы", "Мази и гели", "Стерильные растворы", "Нестерильные растворы"],
    "priority": ["Обычный", "Высокий"],
    "quality_pending_at_draft": [0, 1],
}
# Modalities of production in the dataset, not an actual equipment directory.
SITE_FORMS = {
    "Озон": ["Таблетки", "Капсулы", "Мази и гели", "Нестерильные растворы", "Стерильные растворы"],
    "Озон Фарм": ["Таблетки", "Капсулы", "Нестерильные растворы", "Стерильные растворы"],
}


def validate(values):
    errors = []
    for key, (lo, hi, _) in NUM.items():
        val = values.get(key)
        if not isinstance(val, (int, float)) or not math.isfinite(val) or not lo <= val <= hi:
            errors.append(f"{FIELD[key]}: допустимо от {lo} до {hi}.")
        elif isinstance(lo, int) and not float(val).is_integer():
            errors.append(f"{FIELD[key]}: введите целое число.")
    for key, choices in CAT.items():
        if values.get(key) not in choices:
            errors.append(f"{FIELD[key]}: недопустимое значение.")
    if errors:
        return errors
    if values["batch_in_campaign"] > values["campaign_size"]:
        errors.append("Позиция в кампании не может превышать количество серий.")
    if values["queue_position"]==1 and (values["prior3_buffer_mean"]!=0 or values["prior3_process_hours"]!=0):
        errors.append("У первой позиции очереди нет предшествующих серий.")
    if values["dosage_form"] not in SITE_FORMS[values["site"]]:
        errors.append("Выбранная лекарственная форма отсутствует на этой площадке в датасете.")
    return errors


def assess(values, bundle, threshold):
    errors = validate(values)
    if errors:
        raise ValueError("\n".join(errors))
    frame = pd.DataFrame([{k: values[k] for k in bundle["features"]}])
    score = float(bundle["pipeline"].predict_proba(frame)[0, 1])
    blockers = []
    if values["raw_coverage_pct"] < 100:
        blockers.append("Сырьё обеспечено не полностью")
    if values["packaging_coverage_pct"] < 100:
        blockers.append("Упаковка обеспечена не полностью")
    if values["quality_pending_at_draft"] == 1:
        blockers.append("Статус качества не подтверждён")
    flagged = score >= threshold
    return {"score": score, "threshold": threshold, "flagged": flagged,
            "blockers": blockers,
            "decision": ("Не допущена к запуску до подтверждения готовности" if blockers
                         else "Дополнительная проверка проекта расписания" if flagged
                         else "Стандартная проверка проекта расписания")}


@st.cache_resource
def load_bundle():
    # Only the trusted model supplied with this work is loaded.
    return joblib.load(ROOT / "ozon_risk_model.joblib")


def main():
    st.set_page_config(page_title="Контроль месячного расписания", page_icon="📋", layout="wide")
    st.markdown("""
    <style>
      .block-container {padding-top:2rem; padding-bottom:2.5rem; max-width:1370px;}
      [data-testid="stForm"] {border-color:#dbe3eb;}
      [data-testid="stMetricValue"] {font-size:2.3rem;}
      h1 {font-size:2rem !important; letter-spacing:-.04em;}
      h3 {font-size:1.04rem !important; padding-bottom:.1rem !important;}
    </style>
    """, unsafe_allow_html=True)
    st.title("Оценка риска нарушения срока производства")
    st.caption("ПАО «Озон Фармацевтика» · Календарно-ресурсное планирование на месяц · ПДО")
    
    try:
        bundle = load_bundle()
        examples = json.loads((ROOT / "examples.json").read_text(encoding="utf-8"))
        if set(bundle["features"]) != set(FIELD):
            raise ValueError("Набор признаков модели не соответствует интерфейсу")
    except (OSError, ValueError, ImportError) as e:
        st.error(f"Не удалось загрузить модель или примеры: {e}")
        st.stop()
    st.info(f"Демонстрационная модель: {bundle['model_name']}. Оценка риска не является разрешением на запуск и не заменяет утверждение расписания.")
    labels = [x["label"] for x in examples]
    def apply_example():
        item = examples[labels.index(st.session_state["example"])]
        for k, v in item["values"].items():
            st.session_state[k] = v
        st.session_state.pop("result", None)
        st.session_state.pop("input_error", None)
    if "example" not in st.session_state:
        st.session_state["example"] = labels[0]
        apply_example()
    st.selectbox("Заполнить параметры демонстрационной серии", labels, key="example", on_change=apply_example,
                 help="Примеры отобраны из тестовой части смоделированного набора данных; поля можно изменить.")
    st.caption("Пример заполняет форму. Внесите необходимые изменения и нажмите «Рассчитать риск».")
    left, right = st.columns([1.65, 1], gap="large")
    with left:
        with st.form("series"):
            st.subheader("Серия и производственная кампания")
            def widget(k):
                if k in CAT:
                    fmt = (lambda x: "Одобрено / подтверждено" if x == 0 else "Не подтверждено") if k == "quality_pending_at_draft" else str
                    return st.selectbox(FIELD[k], CAT[k], key=k, format_func=fmt)
                lo, hi, step = NUM[k]
                return st.number_input(FIELD[k], min_value=lo, max_value=hi, step=step, key=k,
                                       format="%.4f" if k == "planned_reserved_load_pct" else ("%.3f" if isinstance(lo,float) else "%d"))
            values = {}
            def pair(a, b):
                c1,c2=st.columns(2)
                with c1: values[a]=widget(a)
                with c2: values[b]=widget(b)
            pair("site", "dosage_form")
            pair("priority", "start_day")
            pair("campaign_size", "batch_in_campaign")
            values["batch_size_packs"]=widget("batch_size_packs")
            st.divider()
            st.subheader("Ресурсы и нормативы")
            pair("available_machine_hours", "planned_reserved_load_pct")
            pair("staff_availability_pct", "planned_standard_hours")
            pair("planned_wash_hours", "planned_setup_hours")
            values["buffer_hours"]=widget("buffer_hours")
            st.divider()
            st.subheader("Обеспеченность и качество")
            pair("raw_coverage_pct", "packaging_coverage_pct")
            pair("quality_pending_at_draft", "readiness_margin_hours")
            st.caption("Запас до старта — часы от ожидаемой готовности материалов и качества до планового запуска. Случаи ожидаемой готовности после старта не входят в область обучающих данных.")
            st.divider()
            st.subheader("История ресурсов, поставок и качества")
            pair("maintenance_backlog_hours", "historical_downtime_event_pct")
            pair("historical_resource_overrun_pct", "historical_product_overrun_pct")
            pair("historical_supplier_late_pct", "historical_quality_extra_hours")
            st.subheader("Предшествующие позиции расписания")
            pair("queue_position", "prior3_buffer_mean")
            values["prior3_process_hours"]=widget("prior3_process_hours")
            st.caption("Для первой позиции очереди оба показателя предыдущих серий равны нулю.")
            st.divider()
            threshold_f1 = float(bundle["threshold_f1"])
            modes = {"Оптимальный порог (F1)": threshold_f1, "Стандартный (0,50)": 0.5}
            mode = st.selectbox("Порог классификации", list(modes),
                                help="Порог F1 подобран на обучающих данных.")
            submitted=st.form_submit_button("Рассчитать риск", type="primary", use_container_width=True)
        if submitted:
            try:
                st.session_state["result"] = assess(values, bundle, modes[mode])
                st.session_state["result_mode"] = mode
                st.session_state.pop("input_error",None)
            except ValueError as ex:
                st.session_state["input_error"] = str(ex)
                st.session_state.pop("result",None)
    with right:
        st.subheader("Результат проверки")
        with st.container(border=True):
            if "input_error" in st.session_state:
                st.error(st.session_state["input_error"])
            elif "result" not in st.session_state:
                st.markdown("**Оценка ещё не рассчитана**")
                st.write("Заполните форму или выберите демонстрационную серию, затем выполните расчёт.")
            else:
                r=st.session_state["result"]
                st.metric("Оценка риска нарушения срока", f"{r['score']:.1%}")
                st.progress(r["score"])
                st.caption(f"Порог: {r['threshold']:.1%} · {st.session_state['result_mode']}")
                if r["flagged"]:
                    st.warning("Повышенный риск — требуется дополнительная проверка.")
                else:
                    st.success("Риск ниже выбранного порога.")
                st.divider()
                st.markdown("**Обязательные условия запуска**")
                if r["blockers"]:
                    st.error("Условия запуска не выполнены")
                    for blocker in r["blockers"]:
                        st.write("– "+blocker)
                else:
                    st.success("По введённым данным материалы и качество подтверждены.")
                st.markdown("**Решение для ПДО**")
                st.write(r["decision"]+".")
                if r["blockers"]:
                    st.write("Подтвердить обеспечение материалами и статус качества; до этого не разрешать запуск.")
                if r["flagged"]:
                    st.write("Перепроверить фонд времени, очередность кампаний, нормативы и резерв времени.")
                elif not r["blockers"]:
                    st.write("Проверить остальные регламентные ограничения перед утверждением.")
                st.caption("Результат последнего расчёта. После редактирования формы выполните расчёт повторно.")
        with st.container(border=True):
            st.markdown("**Как применяется модель**")
            st.write("1. Специалист ПДО уточняет проект расписания.")
            st.write("2. Проверяет готовность и оценки риска по сериям.")
            st.write("3. При необходимости корректирует проект и передаёт его начальнику ПДО на утверждение.")
        st.caption("Оценки обучены на смоделированной выборке 2025 года. Не являются калиброванными вероятностями и требуют проверки на фактических данных предприятия.")

if __name__ == "__main__":
    main()
