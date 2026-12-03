# Steam retention · beslutningsstøtte (TR2-prototype)

Streamlit-prototype til TR2 "Data-driven decision support for customer retention", Case B: **spiludgiver på Steam**.

**Beslutningsproblem:** Hvilke Steam-reviewers skal community-teamet svare med en *officiel developer response*, og hvad skal der stå? Et svar koster medarbejdertid. Det er også offentligt, så et dårligt svar kan skade. Derfor prioriteres sagerne efter forventet profit og ikke kun efter risiko. En LLM skriver udkastet, og et menneske godkender det.

```
Steam API / Kaggle 2021 ──► build_dataset.py ──► train_model.py ──► app.py (Streamlit)
   (fetch_reviews.py)       features + churn-     LR + LightGBM,       kø · sag · LLM-udkast ·
                            proxy, uden leakage    kalibrering, SHAP    godkend/redigér/afvis · log
```

## Kom i gang (5 min, demo-data)

```bash
pip install -r requirements.txt
streamlit run app.py          # tryk "Byg demo-data og træn model"
```

Demo-data er **syntetiske** (opdigtede spil, markeret "(DEMO)"). De er kun til at afprøve flowet og må ikke bruges til resultater i rapporten.

LLM-udkast med Claude (valgfrit):
```bash
export ANTHROPIC_API_KEY=sk-ant-...        # Windows: set ANTHROPIC_API_KEY=...
export LLM_MODEL=claude-sonnet-5-5         # valgfrit
```
Uden nøgle bruger appen skabelon-udkast, så den virker altid.

## Rigtige data

### Mulighed A – eget API-snapshot (anbefalet) + panel

```bash
# Uge 2: snapshot 1 (engelske reviews fra de sidste 180 dage)
python fetch_reviews.py --appids <appid1> <appid2> ... --start 2026-06-01 --end 2026-12-01 --out data/raw/snap1.parquet

# Uge 8-9: snapshot 2 med SAMME --start/--end
python fetch_reviews.py --appids <samme> --start 2026-06-01 --end 2026-12-01 --out data/raw/snap2.parquet

python build_dataset.py --snapshot data/raw/snap1.parquet --snapshot2 data/raw/snap2.parquet
python train_model.py
streamlit run app.py
```
Indtil snapshot 2 findes, kan I køre single-snapshot-designet på snap1 (udelad `--snapshot2`).

**Test API'et i uge 1.** Steam lukkede det gamle `store.steampowered.com/appreviews`-endpoint 22. okt. 2026. Scriptet bruger det nye `IUserReviewsService/GetAppReviews`. Ifølge Steamworks-dokumentationen er en nøgle valgfri, men en anden kilde siger, at nøglen er påkrævet. Prototypen er ikke kørt mod det live API herfra. Får I HTTP 401/403, så sæt `STEAM_API_KEY` (gratis Web API-nøgle på steamcommunity.com/dev/apikey) og prøv igen.

### Mulighed B – Kaggle "Steam Reviews 2021" (8 GB CSV)

```bash
python build_dataset.py --kaggle-csv steam_reviews.csv --apps <appid1> <appid2> --max-per-app 40000
python train_model.py
```
Filen læses i bidder og filtreres til de valgte spil og til engelsk. Snapshot-dato sættes til 23-01-2021.

### Valg af spil
Vælg 5–10 **live-service-spil** med løbende indtjening (DLC, battle pass, mikrotransaktioner), hvor fortsat spil faktisk er værdi. Til single-player-spil, der "bliver færdige", passer churn-begrebet dårligt. Vælg mindst ét spil, hvor udvikleren ofte svarer på reviews. Ellers er der for få developer responses til γ-analysen. Kun ca. 0,56 % af Steam-reviews får et svar, og de er koncentreret i få spil.

## Metodevalg (til rapporten)

**Churn-proxy, single-snapshot:** `churn = (ikke spillet i ≥ 60 dage ved snapshot) OG (< 2 timers spil efter reviewet)`. Kun reviews, der er ≥ 74 dage gamle, tages med (højrecensurering). Lav sensitivitetsanalyse med `--inactive-days 30/60/90` og `--min-post-hours`. Survival-kolonner (`surv_duration_days`, `surv_event`) ligger klar til Kaplan-Meier/Cox som supplement.

**Panel (stærkest):** Features måles ved snapshot 1, og outcome er spilletid mellem snapshot 1 og 2. Det giver et ægte fremadrettet outcome-vindue, og tilstanden ved T1 (recency, spil sidste 2 uger) må bruges som features.

**Leakage:** Felter målt efter reviewet (`playtime_forever`, `last_played`, `votes_up`, `developer_response`, `refunded` …) bruges aldrig som features i single-snapshot-designet (se `src/schema.py`). Split er temporalt: 60/20/20 = træning/kalibrering/test.

**Modeller:** Logistisk regression som baseline og LightGBM + TF-IDF-tekstscore (out-of-fold). Begge kalibreres isotonisk. "Main reasons" pr. reviewer er top-3 SHAP-bidrag.

**Tekst/aspekter:** `src/aspects.py` er en regelbaseret baseline med 10 aspekter: bugs, performance, servere, snyd, matchmaking, monetisering, indhold, opdateringer, toxic community og pris. Validér den mod ~300 håndlabelede reviews med 2+ labellere og kappa, og sammenlign evt. med LLM zero-shot på samme aspektliste.

**Cost-of-error:** `EP = p·γ·V − c − (1−p)·d`. Svar, hvis `p > (c+d)/(γV+d)`. Appen viser profitkurve, maks. profit pr. model (EMPC-tankegang) og en følsomhedsanalyse over γ og V. γ kan ikke måles offline. Appen viser en *observationel* sammenligning af churn med og uden developer response, justeret for spilletid. Den er ikke kausal på grund af selektion. Brug den som input til følsomhedsanalysen og beskriv et A/B-test som fremtidigt arbejde.

**Human-in-the-loop:** Zone 0 er ingen handling. Zone 1 er hurtig godkendelse. Zone 2 er obligatorisk review og bruges ved høj risiko, usikkerhed tæt på p*, følsomt indhold (refund, juridisk, ban …), høj synlighed (mange helpful-stemmer) eller refundering. Medarbejderen kan altid redigere (Dietvorst, Simmons & Massey 2018). Steam advarer selv om, at et developer response kan trække mere opmærksomhed end reviewet. Det er et argument for menneskelig godkendelse.

**LLM-guardrails:** Udkastet må kun bygge på fakta fra reviewet og `data/known_issues.json` (officiel status pr. spil). Prompten forbyder løfter, kompensation og opdigtede patch-detaljer. Et automatisk faktatjek fanger løfteord, tal der ikke findes i fakta, og omtale af AI/model.

**Feedbackdata:** `logs/decisions.csv` logger handling (godkendt uændret/redigeret/afvist), edit distance, tid pr. sag, zone og antal faktatjek-advarsler. Det giver proces-KPI'er til evalueringen og til en lille brugertest med medstuderende som "agenter".

## Filer

| Fil | Indhold |
|---|---|
| `app.py` | Streamlit-appen |
| `fetch_reviews.py` | Henter reviews fra Steams Web API til et snapshot |
| `build_dataset.py` | Features, churn-proxy (single/panel), Kaggle-loader |
| `train_model.py` | Modeller, kalibrering, SHAP, metrics |
| `make_demo_data.py` | Syntetiske demo-data |
| `src/aspects.py` | Aspekt-ordlister og følsomme ord |
| `src/cost.py` | Expected profit, tærskel, profitkurve |
| `src/llm.py` | Prompt, Claude-kald, skabelon-fallback, faktatjek, edit distance |
| `data/known_issues.json` | Officielle kendte problemer pr. spil (kan redigeres i appen) |

## Begrænsninger
- Proxyen måler inaktivitet i ét spil, ikke opsigelse af et abonnement. Reviewere er et selekteret udsnit af spillerne.
- Prototypen poster ikke på Steam. Effekten af svar på fastholdelse kræver et A/B-test.
- Rådata (Steam/Kaggle) må ikke lægges i et offentligt repo.
