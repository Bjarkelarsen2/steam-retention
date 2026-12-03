"""Streamlit-prototype: data-driven retention-beslutningsstøtte for en spiludgiver.

Arbejdsgang for community-teamet:
  1. Kø: reviewers sorteret efter forventet profit af at svare (ikke kun risiko).
  2. Sag: review, risiko, årsager, LLM-udkast til officiel developer response.
  3. Medarbejderen godkender, redigerer eller afviser. Alt logges som feedbackdata.

Kør:  streamlit run app.py
"""
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
from aspects import ASPECTS, aspect_label  # noqa: E402
from cost import expected_profit, max_profit, optimal_threshold, profit_curve, realized_profit  # noqa: E402
from llm import build_facts, edit_distance_words, generate_draft, grounding_check, llm_available  # noqa: E402

SCORED = os.path.join(ROOT, "models", "scored.parquet")
METRICS = os.path.join(ROOT, "models", "metrics.json")
KNOWN = os.path.join(ROOT, "data", "known_issues.json")
LOG = os.path.join(ROOT, "logs", "decisions.csv")
LOG_COLS = ["logged_at", "agent", "recommendationid", "app_name", "action", "reject_reason",
            "p_churn", "expected_profit", "zone", "draft_source", "draft", "final_text",
            "edit_distance", "seconds_on_case", "n_grounding_warnings"]

st.set_page_config(page_title="Steam retention · beslutningsstøtte", page_icon="🎮", layout="wide")


# ------------------------------------------------------------------ data
@st.cache_data(show_spinner=False)
def load_scored(mtime):
    return pd.read_parquet(SCORED)


@st.cache_data(show_spinner=False)
def load_metrics(mtime):
    with open(METRICS) as f:
        return json.load(f)


def load_known():
    try:
        with open(KNOWN) as f:
            return json.load(f)
    except Exception:
        return {}


def load_log():
    if os.path.exists(LOG):
        return pd.read_csv(LOG, dtype={"recommendationid": str})
    return pd.DataFrame(columns=LOG_COLS)


def append_log(entry):
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    pd.DataFrame([entry], columns=LOG_COLS).to_csv(LOG, mode="a", header=not os.path.exists(LOG), index=False)


def run_demo_pipeline():
    py = sys.executable
    for cmd in ([py, "make_demo_data.py"],
                [py, "build_dataset.py", "--snapshot", "data/raw/demo_snapshot.parquet"],
                [py, "train_model.py"]):
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        if r.returncode != 0:
            st.error(f"Fejl i {' '.join(cmd[1:])}:\n{r.stderr[-1500:]}")
            return False
    return True


if not (os.path.exists(SCORED) and os.path.exists(METRICS)):
    st.title("🎮 Steam retention · beslutningsstøtte")
    st.info("Der er ingen scorede data endnu. Kør pipelinen på rigtige data (se README), "
            "eller byg et syntetisk demo-datasæt for at prøve appen.")
    if st.button("Byg demo-data og træn model", type="primary"):
        with st.spinner("Genererer demo-data, bygger features og træner modeller ..."):
            if run_demo_pipeline():
                st.cache_data.clear()
                st.rerun()
    st.stop()

df_all = load_scored(os.path.getmtime(SCORED))
metrics = load_metrics(os.path.getmtime(METRICS))
known = load_known()
log = load_log()
is_demo = df_all["app_name"].astype(str).str.contains(r"\(DEMO\)").any()
model_name = metrics["model_name"]

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("⚙️ Indstillinger")
    st.session_state.setdefault("agent", "agent_1")
    agent = st.text_input("Medarbejder", key="agent")

    st.subheader("Cost-of-error")
    V = st.number_input("V · værdi af fastholdt spiller (DKK)", 0.0, 10000.0,
                        float(metrics["default_cost"]["V"]), 10.0,
                        help="Fx forventet fremtidigt forbrug på DLC/battle pass/mikrotransaktioner. Antagelse - lav følsomhedsanalyse.")
    gamma = st.slider("γ · sandsynlighed for at et svar virker", 0.0, 0.5,
                      float(metrics["default_cost"]["gamma"]), 0.01,
                      help="Kan ikke måles offline. Se 'Model & cost' for en observationel indikation.")
    c = st.number_input("c · omkostning pr. svar (DKK)", 0.0, 500.0, float(metrics["default_cost"]["c"]), 1.0,
                        help="Medarbejdertid + LLM-kald.")
    d = st.number_input("d · ekstra omk. ved unødigt svar (DKK)", 0.0, 500.0, float(metrics["default_cost"]["d"]), 1.0,
                        help="Falsk positiv: spildt tid + risiko for at et offentligt svar trækker negativ opmærksomhed.")
    t_star = optimal_threshold(V, gamma, c, d)
    st.metric("Optimal tærskel p*", f"{t_star:.2f}", help="Svar hvis p > (c+d)/(γV+d)")

    st.subheader("Human-in-the-loop")
    t_high = st.slider("Høj risiko → obligatorisk review over", 0.0, 1.0, 0.80, 0.05)
    margin = st.slider("Usikkerhedszone omkring p* (±)", 0.0, 0.2, 0.05, 0.01)
    vis_thr = st.number_input("Synlighed: obligatorisk review ved ≥ N 'helpful'-stemmer", 0, 100000, 20, 5)

    st.subheader("Udvalg")
    split_opt = st.selectbox("Datasæt", ["test (out-of-time)", "alle"], index=0,
                             help="Testsættet er de nyeste reviews, som modellen ikke har set - det simulerer den 'live' kø.")
    games = sorted(df_all["app_name"].astype(str).unique())
    sel_games = st.multiselect("Spil", games, default=games)
    only_neg = st.checkbox("Kun negative reviews", value=False)
    use_llm = st.toggle("Brug Claude til udkast", value=llm_available(), disabled=not llm_available(),
                        help="Kræver ANTHROPIC_API_KEY. Uden nøgle bruges skabelon-udkast.")

# ------------------------------------------------------------------ scoring
df = df_all if split_opt == "alle" else df_all[df_all["split"] == "test"]
df = df[df["app_name"].astype(str).isin(sel_games)].copy()
if only_neg:
    df = df[df["voted_up"] == 0]
df["ep"] = expected_profit(df["p_churn"], V, gamma, c, d)


def zone_of(r):
    if r["ep"] <= 0:
        return "0 · Ingen handling"
    flags = []
    if r["p_churn"] >= t_high:
        flags.append("høj risiko")
    if abs(r["p_churn"] - t_star) < margin:
        flags.append("usikker (tæt på p*)")
    if isinstance(r.get("sensitive_terms"), str) and r["sensitive_terms"]:
        flags.append("følsomt indhold")
    if (r.get("votes_up") or 0) >= vis_thr:
        flags.append("høj synlighed")
    if str(r.get("refunded")).lower() in ("true", "1", "1.0"):
        flags.append("refunderet")
    return "2 · Obligatorisk review" if flags else "1 · Hurtig godkendelse", flags


z = df.apply(zone_of, axis=1)
df["zone"] = [v if isinstance(v, str) else v[0] for v in z]
df["zone_flags"] = [[] if isinstance(v, str) else v[1] for v in z]
handled = set(log["recommendationid"].astype(str)) if len(log) else set()
df["status"] = np.where(df["recommendationid"].astype(str).isin(handled), "✅ behandlet", "⏳ åben")

# ------------------------------------------------------------------ header
st.title("🎮 Steam retention · beslutningsstøtte")
if is_demo:
    st.warning("**DEMO – syntetiske data.** Spil og reviews er opdigtede. Brug kun til at afprøve flowet; "
               "resultater til rapporten skal komme fra rigtige data (Steam API eller Kaggle 2021).")
st.caption(f"Model: {model_name} · design: {metrics['design'].get('design')} · "
           f"churn-andel (test): {metrics['churn_rate']['test']:.0%} · LLM: {'Claude' if use_llm else 'skabelon'}")

tab_q, tab_case, tab_model, tab_log, tab_about = st.tabs(
    ["📋 Kø", "🔍 Sag", "📈 Model & cost", "🧾 Log & KPI'er", "ℹ️ Om"])

# ------------------------------------------------------------------ KØ
with tab_q:
    queue = df[df["ep"] > 0].sort_values("ep", ascending=False)
    open_q = queue[queue["status"] == "⏳ åben"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Åbne sager med EP > 0", f"{len(open_q):,}".replace(",", "."))
    k2.metric("Samlet forventet profit (åbne)", f"{open_q['ep'].sum():,.0f} DKK".replace(",", "."))
    k3.metric("Andel i obligatorisk review", f"{(open_q['zone'].str.startswith('2')).mean():.0%}" if len(open_q) else "–")
    k4.metric("Behandlet i alt", f"{len(handled)}")

    c1, c2 = st.columns([1, 1])
    zone_filter = c1.multiselect("Zone", ["1 · Hurtig godkendelse", "2 · Obligatorisk review"],
                                 default=["1 · Hurtig godkendelse", "2 · Obligatorisk review"])
    show_handled = c2.checkbox("Vis også behandlede", value=False)
    view = queue[queue["zone"].isin(zone_filter)]
    if not show_handled:
        view = view[view["status"] == "⏳ åben"]
    view = view.head(500)

    table = pd.DataFrame({
        "ID": view["recommendationid"].astype(str),
        "Spil": view["app_name"],
        "Risiko p": view["p_churn"].round(2),
        "Forv. profit": view["ep"].round(1),
        "Zone": view["zone"],
        "Hovedårsag": view["reason_1"],
        "Anbefaler": np.where(view["voted_up"] == 1, "👍", "👎"),
        "Helpful": view["votes_up"],
        "Review": view["review"].astype(str).str.slice(0, 120),
        "Status": view["status"],
    })
    st.caption("Klik på en række for at åbne sagen under fanen **🔍 Sag**.")
    ev = st.dataframe(table, hide_index=True, width="stretch", height=520,
                      on_select="rerun", selection_mode="single-row",
                      column_config={"Risiko p": st.column_config.ProgressColumn("Risiko p", min_value=0, max_value=1, format="%.2f"),
                                     "Forv. profit": st.column_config.NumberColumn(format="%.1f DKK")})
    if ev and ev.selection and ev.selection.rows:
        new_id = table.iloc[ev.selection.rows[0]]["ID"]
        if st.session_state.get("selected_id") != new_id:
            st.session_state["selected_id"] = new_id
            st.session_state["case_start"] = time.time()
            st.session_state["case_nonce"] = st.session_state.get("case_nonce", 0) + 1
            st.session_state.pop("draft", None)
        st.success(f"Sag {new_id} valgt – gå til fanen **🔍 Sag**.")

# ------------------------------------------------------------------ SAG
with tab_case:
    ids = open_q["recommendationid"].astype(str).tolist()
    if not ids:
        st.info("Ingen åbne sager med positiv forventet profit med de nuværende indstillinger.")
    else:
        name_by_id = dict(zip(open_q["recommendationid"].astype(str), open_q["app_name"]))
        default = st.session_state.get("selected_id")
        idx = ids.index(default) if default in ids else 0
        sel = st.selectbox("Sag (sorteret efter forventet profit)", ids, index=idx,
                           key=f"case_select_{st.session_state.get('case_nonce', 0)}",
                           format_func=lambda i: f"{i} · {name_by_id.get(i, '')}")
        if sel != st.session_state.get("selected_id"):
            st.session_state["selected_id"] = sel
            st.session_state["case_start"] = time.time()
            st.session_state.pop("draft", None)
        st.session_state.setdefault("case_start", time.time())
        r = open_q[open_q["recommendationid"].astype(str) == sel].iloc[0]

        left, right = st.columns([3, 2])
        with left:
            st.subheader(f"{r['app_name']} · {'👍 anbefaler' if r['voted_up'] == 1 else '👎 anbefaler ikke'}")
            created = datetime.fromtimestamp(int(r["timestamp_created"]), timezone.utc).strftime("%d-%m-%Y")
            st.caption(f"Skrevet {created} · {r['author_playtime_at_review']/60:.1f} t spilletid ved review · "
                       f"{int(r['votes_up'] or 0)} helpful · "
                       f"{'købt på Steam' if r.get('steam_purchase', 1) == 1 else 'ikke købt på Steam'}"
                       f"{' · fik det gratis' if r.get('received_for_free', 0) == 1 else ''}")
            st.markdown(f"> {str(r['review'])[:3000]}")
            if isinstance(r.get("developer_response"), str) and r["developer_response"]:
                st.info(f"Eksisterende developer response: {r['developer_response']}")
            asp = [aspect_label(f"asp_{k}") for k in ASPECTS if r.get(f"asp_{k}", 0) == 1]
            st.write("**Emner i teksten:** " + (", ".join(asp) if asp else "ingen fundet"))
        with right:
            m1, m2 = st.columns(2)
            m1.metric("Churn-risiko p", f"{r['p_churn']:.2f}", f"p* = {t_star:.2f}", delta_color="off")
            m2.metric("Forventet profit", f"{r['ep']:.1f} DKK")
            if r["zone"].startswith("2"):
                st.error(f"**{r['zone']}** – {', '.join(r['zone_flags'])}")
            else:
                st.success(f"**{r['zone']}**")
            st.write("**Hvorfor høj risiko? (SHAP)**")
            rs = [(r[f"reason_{k}"], r[f"reason_{k}_w"]) for k in (1, 2, 3) if r[f"reason_{k}"]]
            if rs:
                fig = go.Figure(go.Bar(x=[w for _, w in rs][::-1], y=[n for n, _ in rs][::-1], orientation="h",
                                       marker_color="#c0504d"))
                fig.update_layout(height=170, margin=dict(l=0, r=10, t=5, b=5), xaxis_title="bidrag (log-odds)")
                st.plotly_chart(fig, width="stretch")
            else:
                st.caption("Ingen positive bidrag.")

        st.divider()
        st.subheader("✍️ Udkast til officiel developer response")
        issues_all = known.get(str(r["appid"]), [])
        detected = {k for k in ASPECTS if r.get(f"asp_{k}", 0) == 1}
        issues = [i for i in issues_all if i.get("aspect") in detected]
        if issues:
            st.caption("Matchende kendte problemer (fra known_issues.json): " + "; ".join(i["topic"] for i in issues))
        tone = st.text_input("Ekstra instruktion til udkastet (valgfri)", placeholder="fx 'kortere' eller 'nævn ikke matchmaking'")
        facts = build_facts(r.to_dict(), issues, known.get("support_channel", ""))
        if st.button("Generér udkast", type="primary") or "draft" not in st.session_state:
            with st.spinner("Skriver udkast ..."):
                text, source = generate_draft(facts, use_llm=use_llm, tone=tone)
            st.session_state["draft"], st.session_state["draft_source"] = text, source
            st.session_state["edit_box"] = text
        st.caption(f"Kilde: {st.session_state.get('draft_source')}")
        final = st.text_area("Redigér før godkendelse", key="edit_box", height=150)
        warns = grounding_check(final, facts)
        if warns:
            st.warning("**Faktatjek:**\n- " + "\n- ".join(warns))
        else:
            st.caption("✔️ Faktatjek: ingen advarsler.")

        b1, b2, b3 = st.columns([1, 1, 2])
        reject_reason = b3.selectbox("Begrundelse ved afvisning",
                                     ["", "Svar ikke nødvendigt", "Udkast for dårligt", "Følsom sag – eskaleret",
                                      "Faktuelt forkert", "Andet"])
        if r["zone"].startswith("2") and st.session_state.get("draft") == final:
            st.caption("Zone 2: læs udkastet grundigt - uændret godkendelse bliver logget.")

        def log_action(action):
            draft = st.session_state.get("draft", "")
            append_log({
                "logged_at": datetime.now().isoformat(timespec="seconds"), "agent": agent,
                "recommendationid": sel, "app_name": r["app_name"], "action": action,
                "reject_reason": reject_reason if action == "afvist" else "",
                "p_churn": round(float(r["p_churn"]), 4), "expected_profit": round(float(r["ep"]), 2),
                "zone": r["zone"], "draft_source": st.session_state.get("draft_source", ""),
                "draft": draft, "final_text": final if action != "afvist" else "",
                "edit_distance": round(edit_distance_words(draft, final), 3) if action != "afvist" else "",
                "seconds_on_case": round(time.time() - st.session_state.get("case_start", time.time()), 1),
                "n_grounding_warnings": len(warns),
            })
            st.session_state.pop("draft", None)
            st.session_state.pop("selected_id", None)
            st.session_state["case_nonce"] = st.session_state.get("case_nonce", 0) + 1
            st.session_state["case_start"] = time.time()

        if b1.button("✅ Godkend", width="stretch"):
            log_action("godkendt uændret" if final.strip() == st.session_state.get("draft", "").strip() else "godkendt redigeret")
            st.toast("Godkendt og logget. (Prototypen poster ikke på Steam.)")
            st.rerun()
        if b2.button("❌ Afvis", width="stretch"):
            if not reject_reason:
                st.error("Vælg en begrundelse for afvisningen.")
            else:
                log_action("afvist")
                st.toast("Afvist og logget.")
                st.rerun()

# ------------------------------------------------------------------ MODEL & COST
with tab_model:
    test = df_all[df_all["split"] == "test"]
    y, p, p_lr = test["churn"].values, test["p_churn"].values, test["p_churn_lr"].values

    st.subheader("Prædiktiv performance (out-of-time testsæt)")
    mt = pd.DataFrame(metrics["test_metrics"]).T.rename(columns={"auc": "ROC-AUC", "pr_auc": "PR-AUC",
                                                                  "brier": "Brier", "log_loss": "Log loss"})
    mp = {k: max_profit(y, v, V, gamma, c, d) for k, v in [("LR (baseline)", p_lr), (model_name, p)]}
    mt["Maks. profit (DKK)"] = [mp[k][0] for k in mt.index]
    mt["Andel kontaktet ved maks."] = [f"{mp[k][1]:.0%}" for k in mt.index]
    real = realized_profit(y, p > t_star, V, gamma, c, d)
    st.dataframe(mt.round(3), width="stretch")
    st.caption(f"Profit med jeres tærskel p* = {t_star:.2f} ({model_name}): **{real:,.0f} DKK** på {len(test)} test-reviews. "
               "Modelvalg bør ske på profit (EMPC-tankegang), ikke kun AUC.")

    g1, g2 = st.columns(2)
    with g1:
        fig = go.Figure()
        for name, pp in [(model_name, p), ("LR (baseline)", p_lr)]:
            fx, fy = profit_curve(y, pp, V, gamma, c, d)
            fig.add_trace(go.Scatter(x=fx, y=fy, name=name, mode="lines"))
        rnd = np.random.default_rng(0).random(len(y))
        fx, fy = profit_curve(y, rnd, V, gamma, c, d)
        fig.add_trace(go.Scatter(x=fx, y=fy, name="Tilfældig", mode="lines", line=dict(dash="dot")))
        fig.add_vline(x=(p > t_star).mean(), line_dash="dash", annotation_text="p*")
        fig.update_layout(title="Profitkurve", xaxis_title="Andel reviewers der svares", yaxis_title="Kumuleret profit (DKK)",
                          height=380, xaxis_tickformat=".0%", legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(fig, width="stretch")
    with g2:
        fig = go.Figure()
        for name, cb in metrics["calibration"].items():
            fig.add_trace(go.Scatter(x=cb["pred"], y=cb["obs"], mode="lines+markers", name=name))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfekt", line=dict(dash="dot", color="grey")))
        fig.update_layout(title="Kalibrering (isotonisk)", xaxis_title="Forudsagt p", yaxis_title="Observeret churn-andel",
                          height=380, legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(fig, width="stretch")

    g3, g4 = st.columns(2)
    with g3:
        imp = pd.Series(metrics["importance"]).head(12)[::-1]
        lab = [aspect_label(i) if i.startswith("asp_") else i for i in imp.index]
        fig = go.Figure(go.Bar(x=imp.values, y=lab, orientation="h"))
        fig.update_layout(title="Global betydning (gns. |SHAP|)", height=420, margin=dict(l=0))
        st.plotly_chart(fig, width="stretch")
    with g4:
        gammas = np.round(np.linspace(0.02, 0.30, 8), 2)
        Vs = np.round(np.linspace(max(V * 0.25, 10), V * 2.5 if V else 400, 8), 0)
        Z = [[max_profit(y, p, v, g, c, d)[0] for g in gammas] for v in Vs]
        fig = go.Figure(go.Heatmap(z=Z, x=gammas, y=Vs, colorscale="RdYlGn", zmid=0,
                                   colorbar=dict(title="DKK")))
        fig.update_layout(title="Følsomhed: maks. profit over γ og V", xaxis_title="γ", yaxis_title="V (DKK)", height=420)
        st.plotly_chart(fig, width="stretch")

    st.subheader("Observationel indikation af γ: hjælper et developer response?")
    dr = metrics.get("dev_response")
    if dr:
        st.write(f"Blandt {dr['n_negative']:,} negative reviews fik {dr['n_responded']:,} et developer response. "
                 f"Churn-andel uden svar: **{dr['churn_no_response']:.0%}**, med svar: **{dr['churn_response']:.0%}**. "
                 f"Forskel justeret for spilletids-kvartiler: **{(dr['diff_adjusted_playtime_quartiles'] or 0)*100:.1f} pct.-point**.")
        st.caption("Ikke kausalt: udviklere vælger selv hvem de svarer (selektion), og svaret kan komme efter at spilleren "
                   "allerede er stoppet. Brug det som et øvre/nedre bud på γ i følsomhedsanalysen, og beskriv et A/B-test-design.")
    else:
        st.caption("For få developer responses i data til en sammenligning.")

    with st.expander("Design og label-definition"):
        st.json(metrics["design"])

# ------------------------------------------------------------------ LOG
with tab_log:
    log = load_log()
    if log.empty:
        st.info("Ingen beslutninger logget endnu.")
    else:
        n = len(log)
        a = log["action"]
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Beslutninger", n)
        k2.metric("Godkendt uændret", f"{(a == 'godkendt uændret').mean():.0%}")
        k3.metric("Godkendt redigeret", f"{(a == 'godkendt redigeret').mean():.0%}")
        k4.metric("Afvist", f"{(a == 'afvist').mean():.0%}")
        ed = pd.to_numeric(log["edit_distance"], errors="coerce")
        k5.metric("Gns. edit distance", f"{ed.mean():.2f}" if ed.notna().any() else "–")
        s = pd.to_numeric(log["seconds_on_case"], errors="coerce")
        st.caption(f"Median tid pr. sag: {s.median():.0f} sek. · Edit distance er normaliseret på ordniveau (0 = uændret, 1 = helt omskrevet).")
        by_zone = log.groupby("zone")["action"].value_counts(normalize=True).unstack(fill_value=0).round(2)
        st.write("**Handling pr. zone**")
        st.dataframe(by_zone, width="stretch")
        st.dataframe(log.sort_values("logged_at", ascending=False), width="stretch", hide_index=True)
        st.download_button("Download log (CSV)", log.to_csv(index=False).encode("utf-8"), "decisions.csv", "text/csv")

    with st.expander("Redigér kendte problemer (known_issues.json)"):
        txt = st.text_area("JSON", json.dumps(known, indent=2, ensure_ascii=False), height=300)
        if st.button("Gem kendte problemer"):
            try:
                with open(KNOWN, "w") as f:
                    json.dump(json.loads(txt), f, indent=2, ensure_ascii=False)
                st.success("Gemt.")
            except json.JSONDecodeError as e:
                st.error(f"Ugyldig JSON: {e}")

# ------------------------------------------------------------------ OM
with tab_about:
    st.markdown(f"""
**Beslutningsproblem.** Hvilke Steam-reviewers skal community-teamet svare med en officiel developer response,
og hvad skal der stå? Et svar koster tid og er offentligt, så det skal prioriteres efter forventet værdi.

**Churn-proxy.** {metrics['design'].get('design')}: se *Design og label-definition* under Model & cost.
Spilletid efter review og `last_played` fra Steams API er en adfærdsbaseret proxy, ikke ægte opsigelse.

**Prioritering.** Kø sorteres efter forventet profit EP = p·γ·V − c − (1−p)·d. Tærsklen p* = (c+d)/(γV+d)
følger direkte af cost-parametrene i sidepanelet.

**Human-in-the-loop.** Zone 1 = hurtig godkendelse. Zone 2 = obligatorisk review ved høj risiko, usikkerhed
tæt på p*, følsomt indhold, høj synlighed eller refundering. Medarbejderen kan altid redigere (jf. Dietvorst et al. 2018).
Alle handlinger logges med edit distance og tidsforbrug som feedbackdata.

**Begrænsninger.** Prototypen poster ikke på Steam. Effekten af svar på fastholdelse kan ikke måles offline;
det kræver et A/B-test. Reviews er et selekteret udsnit af spillerne.
""")
