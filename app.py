from pathlib import Path
import math
from io import BytesIO
import hashlib
import re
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


# File format: identifiers plus exactly the original model input fields.
REQUIRED = ["batch_id", "planning_month"] + list(FIELD)
OPTIONAL = ["sku_code", "campaign_id", "planned_start", "planned_finish"]
MAX_ROWS = 5000
RESULT_FIELDS = ["risk_pct", "risk", "launch_gate", "blockers", "recommendation"]


def read_schedule(payload, filename):
    if len(payload) > 10 * 1024 * 1024:
        raise ValueError("Размер файла превышает 10 МБ.")
    if filename.lower().endswith(".csv"):
        for encoding in ("utf-8-sig", "cp1251"):
            try:
                frame = pd.read_csv(BytesIO(payload), sep=None, engine="python",
                                    encoding=encoding, dtype=str, keep_default_na=False)
                break
            except UnicodeDecodeError:
                continue
        else:
            raise ValueError("Не удалось определить кодировку CSV.")
    elif filename.lower().endswith(".xlsx"):
        with pd.ExcelFile(BytesIO(payload), engine="openpyxl") as book:
            sheet = "Расписание" if "Расписание" in book.sheet_names else book.sheet_names[0]
            frame = pd.read_excel(book, sheet_name=sheet, dtype=str, keep_default_na=False)
    else:
        raise ValueError("Допустимы только CSV и XLSX.")
    frame.columns = [str(c).strip() for c in frame.columns]
    missing = [c for c in REQUIRED if c not in frame.columns]
    if missing:
        raise ValueError("Отсутствуют обязательные столбцы: " + ", ".join(missing))
    if any(c in frame.columns for c in RESULT_FIELDS):
        raise ValueError("Загрузите исходное расписание, а не файл с результатами.")
    if not 1 <= len(frame) <= MAX_ROWS:
        raise ValueError(f"Допустимо от 1 до {MAX_ROWS} позиций.")
    return frame[[c for c in REQUIRED + OPTIONAL if c in frame]].copy()


def validate_schedule(frame):
    data = frame.copy()
    errors = []
    def add(i, reason):
        errors.append({"Строка файла": i + 2, "Серия": str(data.iloc[i]["batch_id"]), "Ошибка": reason})
    for c in data.columns:
        data[c] = data[c].astype(str).str.strip()
    ids = data["batch_id"]
    duplicate_ids = ids.duplicated(keep=False)
    for i in range(len(data)):
        row = data.iloc[i]
        if not ids.iloc[i] or len(ids.iloc[i]) > 120:
            add(i, "Требуется идентификатор серии (до 120 символов).")
        elif duplicate_ids.iloc[i]:
            add(i, "Идентификатор серии повторяется.")
        if not re.fullmatch(r"[0-9]{4}-(0[1-9]|1[0-2])", row["planning_month"]):
            add(i, "Месяц должен иметь формат ГГГГ-ММ.")
    if data["planning_month"].nunique() != 1:
        add(0, "В одном файле должно быть расписание одного месяца.")
    for key in NUM:
        data[key] = pd.to_numeric(data[key].str.replace(",", ".", regex=False), errors="coerce")
    data["quality_pending_at_draft"] = pd.to_numeric(data["quality_pending_at_draft"], errors="coerce")
    for i, values in enumerate(data[list(FIELD)].to_dict("records")):
        for reason in validate(values):
            add(i, reason)
    if errors:
        return None, pd.DataFrame(errors)
    for k, (lo, _, _) in NUM.items():
        if isinstance(lo, int):
            data[k] = data[k].astype(int)
    data["quality_pending_at_draft"] = data["quality_pending_at_draft"].astype(int)
    return data, pd.DataFrame()


def score_schedule(data, bundle):
    # Existing fitted Pipeline, in the original feature order. No fit or calibration.
    scores = bundle["pipeline"].predict_proba(data[bundle["features"]])[:, 1]
    result = data.copy()
    result["risk_pct"] = scores * 100
    reasons = []
    for row in result.to_dict("records"):
        items = []
        if row["raw_coverage_pct"] < 100:
            items.append("Сырьё обеспечено не полностью")
        if row["packaging_coverage_pct"] < 100:
            items.append("Упаковка обеспечена не полностью")
        if row["quality_pending_at_draft"] == 1:
            items.append("Статус качества не подтверждён")
        reasons.append("; ".join(items))
    result["blockers"] = reasons
    result["launch_gate"] = result["blockers"].map(lambda x: "Не выполнены" if x else "Выполнены по данным")
    return result


def classify_schedule(scored, threshold):
    result = scored.copy()
    result["risk"] = result["risk_pct"].map(lambda x: "Повышенный" if x >= threshold * 100 else "Ниже порога")
    result["recommendation"] = [
        "Не допускать до подтверждения готовности" if b else
        "Дополнительная проверка проекта" if r == "Повышенный" else "Стандартная проверка проекта"
        for b, r in zip(result["blockers"], result["risk"])
    ]
    return result.sort_values(["risk_pct", "batch_id"], ascending=[False, True])


def safe_export(frame, fmt):
    # Avoid spreadsheet formula injection from externally supplied strings.
    clean = frame.copy()
    for c in clean.select_dtypes(include=["object", "string"]).columns:
        clean[c] = clean[c].map(lambda v: "'" + v if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@")) else v)
    if fmt == "csv":
        return clean.to_csv(index=False, sep=";").encode("utf-8-sig")
    out = BytesIO()
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        clean.to_excel(writer, sheet_name="Результаты", index=False)
        sheet = writer.sheets["Результаты"]
        sheet.freeze_panes = "C2"
        sheet.auto_filter.ref = sheet.dimensions
        for cell in sheet[1]:
            from openpyxl.styles import Font, PatternFill
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="244463")
        for cells in sheet.columns:
            letter = cells[0].column_letter
            sheet.column_dimensions[letter].width = min(54, max(14, len(str(cells[0].value)) + 3))
    return out.getvalue()


def batch_page(bundle):
    st.subheader("Массовый анализ проекта расписания")
    st.caption("Одна строка — одна производственная серия; загрузите проект на один месяц. Риск и условия запуска оцениваются отдельно.")
    a, b = st.columns(2)
    with a:
        st.download_button("Шаблон Excel", (ROOT / "schedule_template.xlsx").read_bytes(),
                           "schedule_template.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    with b:
        st.download_button("Пример CSV (октябрь 2025)", (ROOT / "schedule_example.csv").read_bytes(),
                           "schedule_example.csv", "text/csv")
    source = st.radio("Источник расписания", ["Демонстрационное расписание", "Загрузить файл"], horizontal=True, key="batch_source")
    if source == "Демонстрационное расписание":
        payload = (ROOT / "schedule_example.csv").read_bytes()
        filename = "schedule_example.csv"
        st.caption("Смоделированные позиции октября 2025 года; не фактическая выгрузка предприятия.")
    else:
        st.caption("Публичная демонстрация: не загружайте конфиденциальные производственные данные.")
        upload = st.file_uploader("Расписание (XLSX или CSV, до 10 МБ)", type=["xlsx", "csv"])
        if upload is None:
            return
        payload, filename = upload.getvalue(), upload.name
    digest = hashlib.sha256(payload).hexdigest() + filename.lower()
    modes = {"Оптимальный порог (F1)": float(bundle["threshold_f1"]), "Стандартный (0,50)": .5}
    mode = st.selectbox("Порог классификации", list(modes), key="batch_threshold")
    if st.button("Рассчитать риски по расписанию", type="primary", key="batch_run"):
        st.session_state.pop("batch_scored", None)
        st.session_state.pop("batch_errors", None)
        st.session_state["batch_digest"] = digest
        try:
            frame = read_schedule(payload, filename)
            valid, errors = validate_schedule(frame)
            if valid is None:
                st.session_state["batch_errors"] = errors
            else:
                with st.spinner("Расчёт оценок риска..."):
                    st.session_state["batch_scored"] = score_schedule(valid, bundle)
        except Exception as e:
            st.session_state["batch_errors"] = str(e)
    if st.session_state.get("batch_digest") != digest:
        return
    if "batch_errors" in st.session_state:
        errors = st.session_state["batch_errors"]
        st.error("Файл не принят. Исправьте ошибки и повторите расчёт.")
        if isinstance(errors, pd.DataFrame):
            st.dataframe(errors, hide_index=True)
            st.download_button("Скачать список ошибок", safe_export(errors, "csv"), "schedule_errors.csv", "text/csv")
        else:
            st.write(errors)
        return
    if "batch_scored" not in st.session_state:
        return
    result = classify_schedule(st.session_state["batch_scored"], modes[mode])
    st.subheader("Результаты · " + str(result["planning_month"].iloc[0]))
    flagged = result["risk"].eq("Повышенный")
    blocked = result["launch_gate"].eq("Не выполнены")
    cols = st.columns(4)
    for col, label, value in zip(cols, ["Всего серий", "Повышенный риск", "Условия не выполнены", "Стандартная проверка"],
                                [len(result), flagged.sum(), blocked.sum(), (~flagged & ~blocked).sum()]):
        col.metric(label, str(value))
    st.caption("Группы риска и невыполненных условий могут пересекаться. Порог: " + f"{modes[mode]:.0%}.")
    c1, c2, c3, c4 = st.columns(4)
    sites = c1.multiselect("Площадка", sorted(result["site"].unique()), key="site_filter", placeholder="Все площадки")
    risks = c2.multiselect("Риск", ["Повышенный", "Ниже порога"], key="risk_filter", placeholder="Все уровни")
    gates = c3.multiselect("Условия запуска", ["Не выполнены", "Выполнены по данным"], key="gate_filter", placeholder="Все статусы")
    sort = c4.selectbox("Сортировка", ["Риск: по убыванию", "Риск: по возрастанию", "Сначала ограничения запуска"], key="sort_filter")
    query = st.text_input("Поиск по серии", key="series_search").strip()
    visible = result.copy()
    for col, vals in [("site", sites), ("risk", risks), ("launch_gate", gates)]:
        if vals:
            visible = visible[visible[col].isin(vals)]
    if query:
        visible = visible[visible["batch_id"].str.contains(query, case=False, regex=False)]
    if sort == "Риск: по возрастанию":
        visible = visible.sort_values(["risk_pct", "batch_id"])
    elif sort == "Сначала ограничения запуска":
        visible = visible.assign(_blocked=visible["blockers"].ne("")).sort_values(["_blocked", "risk_pct"], ascending=False).drop(columns="_blocked")
    st.caption(f"Показано {len(visible)} из {len(result)} серий.")
    display = ["batch_id", "site", "dosage_form", "risk_pct", "risk", "launch_gate", "blockers", "recommendation"]
    st.dataframe(visible[display], hide_index=True, height=355, column_config={
        "batch_id": "Серия", "site": "Площадка", "dosage_form": "Форма",
        "risk_pct": st.column_config.ProgressColumn("Оценка риска, %", min_value=0., max_value=100., format="%.1f"),
        "risk": "Риск", "launch_gate": "Условия запуска", "blockers": "Причины", "recommendation": "Действие ПДО"
    })
    scope = st.radio("Выгрузить", ["Все результаты", "После фильтрации"], horizontal=True, key="export_scope")
    export = result if scope == "Все результаты" else visible
    c1, c2 = st.columns(2)
    c1.download_button("Скачать результаты Excel", safe_export(export, "xlsx"), "schedule_results.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", disabled=export.empty)
    c2.download_button("Скачать результаты CSV", safe_export(export, "csv"), "schedule_results.csv", "text/csv", disabled=export.empty)
    st.caption("Оценки на смоделированных данных; не являются калиброванными вероятностями и не заменяют утверждение начальником ПДО.")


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
    st.title("Контроль месячного производственного расписания")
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
    mode = st.radio("Режим работы", ["Месячное расписание", "Индивидуальный анализ серии"], horizontal=True, key="work_mode")
    if mode == "Месячное расписание":
        batch_page(bundle)
    else:
        individual(bundle, examples)


def individual(bundle, examples):
    st.subheader("Оценка риска нарушения срока производства")
    labels = [x["label"] for x in examples]
    def apply_example():
        item = examples[labels.index(st.session_state["example"])]
        for k, v in item["values"].items():
            st.session_state[k] = v
        st.session_state.pop("result", None)
        st.session_state.pop("input_error", None)
    if "example" not in st.session_state or "site" not in st.session_state:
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
