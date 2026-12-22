"""A question-answering assistant that answers from the tool's own results.

It uses no outside AI service. Each question is matched to a topic, the numbers are

worked out from the loaded dataset, and every answer says where its numbers came from.

"""

import logging

import re

import unicodedata

from analysis import CLEAN_DIR, AnalysisError, age_group_growth, country_growth, load_clean

from eda import biggest_jumps, describe_by_year

from individuals_analysis import AGE_GROUPS, GROUPS, age_gap, group_growth, group_profile

from model_comparison import evaluate_models, forecast

from r_bridge import compare_python_and_r

from stats_analysis import age_group_tests, convergence, growth_outliers, growth_significance, trend_test

from target_markets import NON_EU, classify_countries, classify_demographics, recommendation

logger = logging.getLogger(__name__)

MAX_QUESTION = 500

FIRST_FORECAST_YEAR, LAST_FORECAST_YEAR = 2021, 2035

MODEL_NAMES = {"linear": "Linear Regression", "forest": "Random Forest"}

# ---------------------------------------------------------------- cached results

_CACHE = {"stamp": None, "items": {}}

def _stamp():

    """Changes whenever the cleaned data changes, so old answers are never reused."""

    if not CLEAN_DIR.exists():

        return ()

    return tuple(sorted((p.name, p.stat().st_mtime_ns) for p in CLEAN_DIR.glob("sheet_*_clean.csv")))

def _cached(key, make):

    stamp = _stamp()

    if _CACHE["stamp"] != stamp:

        _CACHE["stamp"], _CACHE["items"] = stamp, {}

    if key not in _CACHE["items"]:

        _CACHE["items"][key] = make()

    return _CACHE["items"][key]

def _all():

    return _cached("all", lambda: load_clean(1))

def _mobile():

    return _cached("mobile", lambda: load_clean(23))

def _groups_data():

    return _cached("groups", lambda: {name: load_clean(sheet) for name, sheet in GROUPS.items()})

def _markets():

    return _cached("markets", lambda: classify_countries(_all(), _mobile()))

def _demos():

    return _cached("demos", lambda: classify_demographics(_groups_data()))

def _models():

    return _cached("models", lambda: evaluate_models(_all()))

def _forecast(model, year):

    return _cached(("forecast", model, year), lambda: forecast(_mobile(), model, year))

def _age_tests():

    return _cached("age_tests", lambda: age_group_tests(2019, 2020))

def _wide(df):

    return df[~df["is_aggregate"]].pivot(index="geo", columns="year", values="value")

# ---------------------------------------------------------------- small helpers

def _norm(text):

    """Lower case, no accents, only letters, digits, hyphens and spaces."""

    text = unicodedata.normalize("NFKD", text.lower())

    text = "".join(ch for ch in text if not unicodedata.combining(ch))

    text = re.sub(r"[^a-z0-9- ]+", " ", text)

    return re.sub(r"\s+", " ", text).strip()

def _p(value):

    return "p < 0.001" if value < 0.001 else f"p = {value:.3f}"

def _top_n(question, default):

    found = re.search(r"\btop (\d{1,2})\b", question.lower())

    return max(1, min(int(found.group(1)), 10)) if found else default

def _join(items):

    items = list(items)

    if len(items) <= 1:

        return "".join(items)

    return ", ".join(items[:-1]) + " and " + items[-1]

def _present(value):

    """True for a real number (not None and not NaN)."""

    return value is not None and value == value

ALIASES = {"turkey": "T\u00fcrkiye", "turkiye": "T\u00fcrkiye", "czech republic": "Czechia", "uk": "United Kingdom",

           "britain": "United Kingdom", "great britain": "United Kingdom", "bosnia": "Bosnia and Herzegovina",

           "macedonia": "North Macedonia", "holland": "Netherlands"}

def _countries_in(norm):

    names = list(_wide(_all()).index)

    keys = {_norm(n): n for n in names}

    keys.update({a: c for a, c in ALIASES.items() if c in names})

    found = []

    for key in sorted(keys, key=len, reverse=True):

        if re.search(rf"\b{re.escape(key)}\b", norm) and keys[key] not in found:

            found.append(keys[key])

    return found

AGE_WORDS = {"Age 16-24": r"\b16\s*(?:-|to)\s*24\b|\byoungest\b|\byoung people\b|\byoung adults\b|\bteenagers\b",

             "Age 25-34": r"\b25\s*(?:-|to)\s*34\b", "Age 35-44": r"\b35\s*(?:-|to)\s*44\b",

             "Age 45-54": r"\b45\s*(?:-|to)\s*54\b",

             "Age 55-64": r"\b55\s*(?:-|to)\s*64\b|\boldest\b|\bolder people\b|\bolder adults\b|\belderly\b|\bseniors\b"}

OTHER_GROUP_WORDS = [

    ("Non-ICT professionals", r"\bnon[- ]?ict\b"),

    ("ICT professionals", r"\bict\b"),

    ("Employed (25-64)", r"\bemployed\b|\bemployees\b|\bworking people\b"),

    ("Household, internet but no broadband", r"\b(?:no|without) broadband\b"),

    ("Household with broadband", r"\bbroadband\b"),

    ("Mobile internet users", r"\bmobile (?:internet )?users\b|\bmobile internet\b"),

    ("All individuals", r"\ball individuals\b|\beveryone\b"),

]

def _groups_in(norm):

    found = []

    for name, pattern in AGE_WORDS.items():

        if re.search(pattern, norm):

            found.append(name)

    for name, pattern in OTHER_GROUP_WORDS:

        if re.search(pattern, norm):

            if name == "Household with broadband" and "Household, internet but no broadband" in found:

                continue

            if name == "ICT professionals" and "Non-ICT professionals" in found:

                continue

            found.append(name)

    return found

def _years_in(norm):

    return [int(y) for y in re.findall(r"\b(20\d\d)\b", norm)]

# ---------------------------------------------------------------- topic matching

INTENT_PATTERNS = {
    "recommend": [(r"\bshould\b.*\b(target|targeted|focus|market|prioriti[sz]e|approach|start|aim|go after|sell)", 5),
                  (r"\btarget(?:ed|ing)?\b", 4),
                  (r"\b(suggest|suggestion|recommend|recommendation|advice|advise|propose)\w*", 5),
                  (r"\bwhere (?:to|should)\b.*\b(market|sell|expand|invest|start)", 5),
                  (r"\b(best|top|first|priority) (?:market|target|country|countries|group|segment|customers?)\b", 3),
                  (r"\bwhat (?:should|can) (?:we|bcd|the company)\b", 4), (r"\bwho to target\b|\bwhom to target\b", 5)],

    "help": [(r"\b(help|hello|hi|hey)\b|what can you|what can i ask|how do i use|how does this work", 3),

             (r"\b(upload|buttons?|analy[sz]e|remove the data)\b", 2.5)],

    "dataset": [(r"\bdata ?set\b", 1.5), (r"\beurostat\b", 2), (r"\bwhat data\b", 2),

                (r"how many (countries|groups|sheets|years)", 3), (r"\b(which|what) years\b|\byears covered\b", 3),

                (r"\babout the data\b|\bwhat is in the data\b|\bdescribe the data\b", 3), (r"\bsource\b", 1)],

    "quality": [(r"\bmissing\b", 3), (r"\bflag(?:ged|s)?\b", 3), (r"\bquality\b", 3), (r"\breliab", 2),

                (r"\boutlier", 2), (r"\blimitation|\bcaveat|\bweakness|\bproblems?\b", 2), (r"\bgaps?\b", 1),

                (r"\btrust\b", 2), (r"how (good|accurate) is the data", 3)],

    "q1": [(r"\b(largest|biggest|greatest|highest|most) (increase|rise|growth|jump)\b", 3),

           (r"\b(grew|grown|grow) (the )?most\b", 3), (r"\bfastest[- ]growing\b", 3), (r"\bwhich country\b", 1),

           (r"2014 (?:to|and|-) ?2020|2014-2020", 1.5), (r"\btop \d+ countries\b", 2),

           (r"\bgrowth\b|\bgrowing\b", 1), (r"\bincrease\b", 1)],

    "q2": [(r"\bage (group|range|band|bracket)s?\b", 3), (r"\bwhich age\b", 3), (r"\bby age\b", 2),

           (r"2019 (?:to|and|-) ?2020|2019-2020", 1.5), (r"\b(older|younger|young|elderly|oldest|youngest)\b", 1)],

    "q3": [(r"\b(predict|prediction|predicted|forecast|projected|projection)\w*", 3), (r"\bin 20(?:2[1-9]|3\d)\b", 2),

           (r"\bwill\b", 1), (r"\bfuture\b", 1.5), (r"\bnext (year|years)\b", 1.5)],

    "models": [(r"\bwhich model\b|\bbest model\b|\bmodels?\b", 2.5), (r"\brandom forest\b|\blinear regression\b|\bregression\b", 2),

               (r"\br ?(?:2|squared)\b|\br-squared\b", 3), (r"\bmae\b|\brmse\b", 3), (r"\bhow accurate\b|\baccuracy\b", 1.5),

               (r"\bunseen\b|\btrain", 2)],

    "crosscheck": [(r"python (?:and|vs|against|with) r\b", 4), (r"\br (?:language|script|cross)", 3),

                   (r"\bcross[- ]?check", 3), (r"\bboth languages\b", 3)],

    "lagging": [(r"\blagg", 3), (r"\bbehind\b", 1.5), (r"\b(?:lowest|least|low) (?:use|usage|uptake)\b", 2.5),

                (r"\bwhere should\b|\bfocus\b|\btarget (?:market|countr)", 2.5), (r"\bmarkets?\b", 1),

                (r"\bopportunit", 1.5), (r"\bemerging\b", 1)],

    "target_groups": [(r"\bwhich groups?\b|\bwhich people\b|\bwho should\b|\bwhom\b", 3),

                      (r"\btarget (?:group|people|demograph|audience)", 3), (r"\bdemograph", 2),

                      (r"\bgroups? of people\b", 3), (r"\bwhich customers\b", 2)],

    "age_gap": [(r"\bgap between\b", 3), (r"\b(?:young|younger) and (?:old|older)\b", 3), (r"\bgeneration", 1.5),

                (r"\bdigital divide\b", 3)],

    "stats": [(r"\bsignifican", 3), (r"\bp[- ]?value\b", 3), (r"\bstatistic", 2),

              (r"\bmean\b|\bmedian\b|\baverage\b|\bstandard deviation\b|\bdistribution\b", 2),

              (r"\bcatch[- ]?up\b|\bconverg", 3), (r"\btrend\b", 2), (r"\bcorrelat", 2)],

    "cleaning": [(r"\bclean(?:ed|ing)?\b", 3), (r"\bpre-?process", 3), (r"\bprocess(?:ed|ing)? the data\b", 2)],

}

PRIORITY = ["recommend", "q2", "q3", "q1", "lagging", "target_groups", "models", "crosscheck", "age_gap", "stats", "quality",

            "dataset", "cleaning", "help"]

INTENTS = {k: [(re.compile(p), w) for p, w in v] for k, v in INTENT_PATTERNS.items()}

def _scores(norm):

    return {k: sum(w for rx, w in rules if rx.search(norm)) for k, rules in INTENTS.items()}

# ---------------------------------------------------------------- glossary

def _lagging_cut():

    return _markets().attrs["lagging_cutoff"]

def _median_answer():

    d = describe_by_year(_all())

    a, b = d.iloc[0], d.iloc[-1]

    return ("The mean is the average across countries and the median is the middle value when countries are put in order; the median is "

            "less affected by unusually high or low countries.\n"

            f"In this data, across countries: {int(d.index[0])} mean {a['mean']:.2f}% and median {a['median']:.2f}% ({int(a['countries'])} countries); "

            f"{int(d.index[-1])} mean {b['mean']:.2f}% and median {b['median']:.2f}% ({int(b['countries'])} countries).")

GLOSSARY = [

    (r"percentage points?", lambda: "A percentage point is the plain difference between two percentages. If use rises from "

     "20% to 25%, that is 5 percentage points, which is a 25% relative increase."),

    (r"\blagging\b|\blag\b", lambda: f"A country is 'lagging' if its internet storage use in 2020 is in the lowest third of "

     f"the countries with data, which here means {_lagging_cut()}% or lower. It is relative to the other countries, not a fixed standard."),

    (r"\bemerging\b", lambda: "'Emerging' means low use but fast growth: a lagging country (or group) whose growth since 2014 is "

     "above the median, so it is catching up."),

    (r"slower[- ]growing", lambda: "'Slower-growing' means low use and growth below the median. It still grew; it just grew less "

     "than the typical country or group."),

    (r"\bborderline\b", lambda: "'Borderline' means close to a cut-off, so a small change in the data could move the country or "

     "group into a different segment."),

    (r"\br ?(?:2|squared)\b|\br-squared\b", lambda: "R-squared (R2) shows how much of the variation in real values a model explains on years "

     "it was not trained on. 1 is perfect and 0 means no better than guessing the average."),

    (r"\bmae\b", lambda: "MAE (mean absolute error) is the average size of a model's mistakes, in percentage points. Smaller is better."),

    (r"\brmse\b", lambda: "RMSE (root mean squared error) is like MAE but it punishes large mistakes more. Smaller is better."),

    (r"\bflag(?:ged|s)?\b", lambda: "A flagged value carries a note from Eurostat: 'b' means a break in the time series, 'e' an estimate "

     "and 'u' a low-reliability value. The tool keeps the flag and never changes the value."),

    (r"\bbaseline\b", lambda: "'No 2014 baseline' means the country has no 2014 value, so its growth since 2014 cannot be worked out."),

    (r"\beu ?27\b", lambda: "EU27 is Eurostat's figure for the whole European Union (27 member states since 2020). It is a summary row, "

     "not an individual country."),

    (r"\bp[- ]?value\b", lambda: "A p-value is the chance of seeing a result at least this strong if there were really no effect. "

     "Below 0.05 is usually called statistically significant."),

    (r"\bmedian\b|\bmean\b", lambda: _median_answer()),

    (r"confidence interval", lambda: "A 95% confidence interval is the range in which the true average probably lies. A narrow range "

     "means the estimate is precise."),

    (r"\btier\b", lambda: "Countries are split into three tiers by 2020 use: lagging (lowest third), middle and leading (highest third)."),

]

DEFINITION_WORDS = re.compile(r"\b(what (?:is|are|does|do)|what s|define|meaning|explain|stand for|mean)\b")

def _glossary_answer(norm):

    if not DEFINITION_WORDS.search(norm):

        return None

    for pattern, make in GLOSSARY:

        if re.search(pattern, norm):

            return make()

    return None

# ---------------------------------------------------------------- answers

def _q1(q, ctx):
    res = country_growth(_all(), 2014, 2020)
    ranking, excluded = res["ranking"], res["excluded"]
    top = ranking.iloc[0]
    n = _top_n(q, 3)
    lines = [
        f"{i + 1}. {r['geo']}: +{r['increase']:.2f} points "
        f"({r['usage_2014']:.2f}% to {r['usage_2020']:.2f}%)"
        for i, (_, r) in enumerate(ranking.head(n).iterrows())
    ]
    text = (
        f"{top['geo']} had the largest increase: +{top['increase']:.2f} percentage points "
        f"({top['usage_2014']:.2f}% to {top['usage_2020']:.2f}%) from 2014 to 2020.\n"
        + "\n".join(lines)
    )
    for c in ctx["countries"]:
        row = ranking[ranking["geo"] == c]
        if not row.empty:
            r = row.iloc[0]
            text += f"\n{c}: +{r['increase']:.2f} points, ranked {int(row.index[0]) + 1} of {len(ranking)}."
        else:
            gone = next((e for e in excluded if e["country"] == c), None)
            if gone:
                text += f"\n{c} could not be compared: missing { _join(str(y) for y in gone['missing_years']) }."
    if excluded:
        text += f"\n{len(excluded)} countries could not be compared because 2014 or 2020 data is missing."
    jump = biggest_jumps(_all(), 1).iloc[0]
    if jump["geo"] == top["geo"]:
        text += f"\nPossible outlier: much of {top['geo']}'s increase occurred in {jump['period']} ({jump['change']:+.2f} points)."
    return text, ["Question 1: worksheet 1, all individuals, 2014–2020"]

def _q2(q, ctx):
    table = age_group_growth(2019, 2020)["table"]
    top = table.iloc[0]
    order = ", ".join(f"{r['age_group']} {r['eu27_increase']:+.2f}" for _, r in table.iterrows())
    text = (
        f"{top['age_group']} grew the most across the EU27: {top['eu27_increase']:+.2f} percentage points (2019–2020).\n"
        f"Full order: {order}."
    )
    tests = _age_tests()
    if tests["friedman_p"] > 0.05:
        text += f"\nThe Friedman test found no significant difference between age groups ({_p(tests['friedman_p'])}; {tests['n_countries']} countries)."
    else:
        text += f"\nThe Friedman test found a significant difference between age groups ({_p(tests['friedman_p'])})."
    return text, ["Question 2: age-group worksheets, 2019–2020", "Friedman test"]

def _q3(q, ctx):
    year = ctx["years"][0] if ctx["years"] else 2023
    if not FIRST_FORECAST_YEAR <= year <= LAST_FORECAST_YEAR:
        extra = (" Ask for an observed value instead if the year is 2014–2020." if 2014 <= year <= 2020 else "")
        return (f"Forecasts are available for {FIRST_FORECAST_YEAR}–{LAST_FORECAST_YEAR}; {year} is outside that range.{extra}", [])

    best_key = _models()["best"]
    other_key = "forest" if best_key == "linear" else "linear"
    best, other = _forecast(best_key, year), _forecast(other_key, year)
    first = best.iloc[0]
    text = (
        f"{year} forecast: {first['geo']} ranks first at {first['predicted']:.2f}% "
        f"({MODEL_NAMES[best_key]}). Next: "
        f"{best.iloc[1]['geo']} ({best.iloc[1]['predicted']:.2f}%) and "
        f"{best.iloc[2]['geo']} ({best.iloc[2]['predicted']:.2f}%)."
    )
    other_first = other.iloc[0]
    if other_first["geo"] == first["geo"]:
        text += f"\n{MODEL_NAMES[other_key]} agrees on the leading country."
    else:
        text += f"\n{MODEL_NAMES[other_key]} instead ranks {other_first['geo']} first; the models disagree."

    for c in ctx["countries"]:
        row = best[best["geo"] == c]
        if row.empty:
            text += f"\nNo forecast is available for {c}."
        else:
            r = row.iloc[0]
            text += f"\n{c}: rank {int(r['rank'])} of {len(best)}, {r['predicted']:.2f}% predicted."

    capped = int((best["raw_prediction"] > 100).sum())
    if capped:
        text += f"\n{capped} predictions above 100% were capped at 100%."
    lo, hi = int(best["points_used"].min()), int(best["points_used"].max())
    text += f"\nThese are estimates, not observed values; countries use only {lo}–{hi} years of mobile data."
    return text, [f"Forecast: worksheet 23, {year}", "Model choice: holdout test on worksheet 1"]

def _models_answer(q, ctx):
    res = _models()
    table = res["table"].set_index("key")
    best_key = res["best"]
    other_key = "forest" if best_key == "linear" else "linear"
    b, o = table.loc[best_key], table.loc[other_key]
    text = (
        f"{MODEL_NAMES[best_key]} performed better on unseen years (trained on 2014–2018; tested on 2019–2020).\n"
        f"R-squared: {b['R2']:.3f} vs {o['R2']:.3f}. "
        f"MAE: {b['MAE']:.2f} vs {o['MAE']:.2f} points. "
        f"RMSE: {b['RMSE']:.2f} vs {o['RMSE']:.2f} points. Lower errors and higher R-squared are better."
    )
    if best_key == "linear":
        text += "\nRandom Forest is limited to its training-value range; Linear Regression can continue the trend."
    return text, ["Model comparison: worksheet 1, holdout test"]

def _crosscheck(q, ctx):
    try:
        res = compare_python_and_r(_mobile(), 2023)
    except AnalysisError as exc:
        return f"Python/R cross-check is not available: {exc}", ["Python and R cross-check"]
    return (
        f"Yes. Python and R agree for {res['countries_compared']} countries; the largest difference is "
        f"{res['max_difference']:.4f} percentage points (rounding).",
        ["Python and R cross-check, worksheet 23"],
    )

def _country_line(c):
    markets = _markets().set_index("country")
    if c not in markets.index:
        series = _wide(_all()).loc[c].dropna()
        latest = f" Latest available value: {series.iloc[-1]:.2f}% in {int(series.index[-1])}." if len(series) else " No data is available."
        return f"{c}: there is no 2020 value.{latest}"

    r = markets.loc[c]
    eu_value = r["usage"] - r["gap_to_eu27"]
    rank = int((markets["usage"] >= r["usage"]).sum())
    gap = r["gap_to_eu27"]
    text = (
        f"{c} ({'EU member' if r['eu_member'] else 'not an EU member'}): {r['usage']:.2f}% use in 2020; "
        f"{abs(gap):.2f} points {'above' if gap >= 0 else 'below'} the EU27 average ({eu_value:.2f}%). "
        f"Ranked {rank} of {len(markets)}."
    )
    if _present(r["growth_2014_2020"]):
        text += f" Growth since 2014: +{r['growth_2014_2020']:.2f} points."
    else:
        text += " No 2014 baseline, so growth cannot be calculated."
    text += f" Segment: {r['segment']}" + (" (borderline)." if r["borderline"] else ".")
    return text

def _country_answer(q, ctx):

    countries = ctx["countries"]

    text = "\n".join(_country_line(c) for c in countries[:3])

    if len(countries) >= 2:

        m = _markets().set_index("country")

        a, b = countries[0], countries[1]

        if a in m.index and b in m.index:

            diff = m.loc[a, "usage"] - m.loc[b, "usage"]

            text += f"\nIn 2020, {a if diff >= 0 else b} used internet storage {abs(diff):.2f} points more than {b if diff >= 0 else a}."

    return text, ["Country profile: worksheets 1 and 23", "Target-market segments"]

def _value_lookup(q, ctx):

    year = next((y for y in ctx["years"] if 2014 <= y <= 2020), None)

    mobile = re.search(r"\bmobile\b", _norm(q)) is not None

    wide = _wide(_mobile() if mobile else _all())

    lines = []

    for c in ctx["countries"][:3]:

        v = wide.loc[c, year] if year in wide.columns else None

        lines.append(f"{c}: {v:.2f}% in {year}." if _present(v) else f"{c}: there is no {'mobile ' if mobile else ''}value for {year}.")

    kind = "mobile internet users" if mobile else "all individuals"

    return f"Share using internet storage ({kind}):\n" + "\n".join(lines), [f"Worksheet {23 if mobile else 1}"]

def _lagging(q, ctx):
    m = _markets()
    cut = m.attrs["lagging_cutoff"]
    lag = m[m["tier"] == "Lagging"]
    eu, non = lag[lag["eu_member"]], lag[~lag["eu_member"]]
    rec = recommendation(m, _demos())
    text = (
        f"{len(lag)} of {len(m)} countries are lagging (2020 use at or below {cut}%).\n"
        f"EU: {', '.join(f'{r.country} ({r.usage:.1f}%)' for r in eu.itertuples())}.\n"
        f"Outside the EU: {', '.join(f'{r.country} ({r.usage:.1f}%)' for r in non.itertuples()) or 'none'}."
    )
    if rec["emerging_countries"]:
        text += f"\nEmerging (low use but faster growth): {_join(rec['emerging_countries'])}."
    nb = [c for c in non["country"] if m.set_index("country").loc[c, "segment"] == "Lagging (no 2014 baseline)"]
    if nb:
        text += f"\nNo 2014 baseline: {_join(nb)}."
    if rec["lagging_on_both_measures"]:
        text += f"\nAlso lagging on mobile use: {len(rec['lagging_on_both_measures'])} countries."
    if rec["borderline_countries"]:
        text += f"\nNear a cut-off: {_join(rec['borderline_countries'])}."
    return text, ["Target-market analysis: worksheets 1 and 23"]

def _target_groups(q, ctx):
    d = _demos()
    rec = recommendation(_markets(), d)
    emerging = d[d["segment"].str.startswith("Emerging")].sort_values("usage")
    slower = d[d["segment"].str.startswith("Slower")]
    lines = [f"- {r.group}: {r.usage:.2f}% use; growth of {r.relative_growth_pct:.1f}% since 2014" for r in emerging.itertuples()]
    text = "Best target groups (low use, faster growth):\n" + ("\n".join(lines) if lines else "None identified.")
    if len(slower):
        text += f"\nLow use but slower growth: {_join(slower['group'])}."
    if rec["borderline_groups"]:
        text += f"\nNear a cut-off: {_join(rec['borderline_groups'])}."
    text += "\nGroups can overlap; do not add their totals together."
    return text, ["Group analysis: worksheets 1–23, EU27, 2014–2020"]

def _group_answer(q, ctx):
    data = _groups_data()
    prof = group_profile(2020, data).set_index("group")
    growth = group_growth(2014, 2020, data)["table"].set_index("group")
    demos = _demos().set_index("group")
    ages = age_group_growth(2019, 2020)["table"]
    lines = []
    for g in ctx["groups"][:3]:
        p = prof.loc[g]
        text = f"{g}: {p['eu27']:.2f}% use across the EU27 in 2020."
        if g in growth.index:
            gr = growth.loc[g]
            text += f" Since 2014: {gr['eu27_change_points']:+.2f} points ({gr['eu27_relative_growth_pct']:.1f}% growth)."
        if g in AGE_GROUPS and g in growth.index:
            by_relative = growth.loc[AGE_GROUPS, "eu27_relative_growth_pct"].sort_values(ascending=False)
            text += f" Age-group growth rank: {list(by_relative.index).index(g) + 1} of {len(AGE_GROUPS)}."
        label = g.replace("Age ", "")
        row = ages[ages["age_group"] == label]
        if not row.empty:
            text += f" 2019–2020 change: {row.iloc[0]['eu27_increase']:+.2f} points."
        if g in demos.index:
            text += f" Segment: {demos.loc[g, 'segment']}" + (" (borderline)." if demos.loc[g, "borderline"] else ".")
        lines.append(text)
    return "\n".join(lines), ["Group analysis: worksheets 1–23"]

def _age_gap(q, ctx):
    res = _cached("age_gap", lambda: age_gap(data=_groups_data()))
    series = res["series"]
    first, last = series.iloc[0], series.iloc[-1]
    gap_word = "widened" if last["gap_points"] > first["gap_points"] else "narrowed"
    ratio_word = "widened" if last["ratio"] > first["ratio"] else "narrowed"
    text = (
        f"The 16–24 vs 55–64 age gap {gap_word}: {first['gap_points']:.2f} points in {int(first['year'])} "
        f"to {last['gap_points']:.2f} in {int(last['year'])} (EU27).\n"
        f"The usage ratio {ratio_word} from {first['ratio']:.2f}x to {last['ratio']:.2f}x. "
        f"Across {res['countries']} countries, the average gap changed by {res['gap_change']:+.2f} points ({_p(res['gap_change_p'])})."
    )
    return text, ["Age-gap analysis: worksheets 3 and 11"]

def _stats(q, ctx):

    norm = _norm(q)

    df = _all()

    parts, sources = [], ["Statistics on worksheet 1 (all individuals)"]

    if re.search(r"signifi|p[- ]?value", norm) or not re.search(r"mean|median|average|standard deviation|distribution|catch|converg|trend|outlier|correlat", norm):

        g = growth_significance(df)

        parts.append(f"The rise from 2014 to 2020 is statistically significant. Across the {g['n_countries']} countries with both years, "

                     f"use rose by {g['mean_increase']:+.2f} points on average (95% confidence interval {g['ci95'][0]:.2f} to "

                     f"{g['ci95'][1]:.2f}; paired t-test {_p(g['t_p'])}).")

    if re.search(r"mean|median|average|standard deviation|distribution", norm):

        d = describe_by_year(df)

        a, b = d.iloc[0], d.iloc[-1]

        parts.append(f"Across countries, the mean was {a['mean']:.2f}% and the median {a['median']:.2f}% in {int(d.index[0])} "

                     f"({int(a['countries'])} countries). In {int(d.index[-1])} the mean was {b['mean']:.2f}% and the median "

                     f"{b['median']:.2f}% ({int(b['countries'])} countries, standard deviation {b['std']:.2f}).")

        if b["mean"] > b["median"]:

            parts.append("The mean is above the median, so a few high-use countries pull the average up.")

    if re.search(r"catch|converg|correlat", norm):

        c = convergence(df)

        verdict = "did not" if c["pearson_p"] > 0.05 else "did"

        parts.append(f"Countries that started with low use {verdict} grow faster: the correlation between 2014 use and the increase is "

                     f"{c['pearson_r']:.2f} ({_p(c['pearson_p'])}, {c['n']} countries).")

    if re.search(r"trend", norm):

        t = trend_test(df)

        parts.append(f"The EU27 average rose about {t['slope_per_year']:+.2f} points a year (R-squared {t['r_squared']:.3f}, {t['years']} years).")

    if re.search(r"outlier", norm):

        o = growth_outliers(df)

        names = ", ".join(f"{r.country} ({r.increase:+.2f})" for r in o["outliers"].itertuples())

        parts.append(f"Unusually large increases: {names or 'none'}. The upper limit is {o['upper_fence']:.2f} points and the typical (median) increase is {o['median']:.2f}.")

    return "\n".join(parts), sources

def _quality(q, ctx):
    df, mobile = _all(), _mobile()
    missing = int(df["value"].isna().sum())
    flagged, total = int(df["flag"].notna().sum()), len(df)
    years = sorted(int(y) for y in mobile.loc[mobile["value"].notna() & ~mobile["is_aggregate"], "year"].unique())
    per = mobile[~mobile["is_aggregate"] & mobile["value"].notna()].groupby("geo").size()
    few = int((per < 3).sum())
    excluded = len(country_growth(df)["excluded"])
    jump = biggest_jumps(df, 1).iloc[0]
    text = (
        f"{missing} of {total} values are missing; {flagged} are flagged by Eurostat. Missing values are never filled in.\n"
        f"Mobile data covers { _join(str(y) for y in years) }; {few} countries have only 2 data points, so forecasts are estimates.\n"
        f"{excluded} countries are excluded from 2014–2020 growth because a year is missing.\n"
        f"Largest one-year change: {jump['geo']} ({jump['period']}, {jump['change']:+.2f} points), a possible outlier.\n"
        "Percentages use all individuals, including people who are not online."
    )
    return text, ["Cleaning report and data coverage: worksheets 1 and 23"]

def _dataset(q, ctx):
    df = _all()
    countries = list(_wide(df).index)
    other = [c for c in countries if c in NON_EU]
    groups = [name for name, sheet in GROUPS.items() if (CLEAN_DIR / f"sheet_{sheet}_clean.csv").exists()]
    text = (
        f"Eurostat dataset isoc_cicci_use: internet-storage use by individuals. It covers {len(countries)} countries "
        f"({len(countries) - len(other)} EU members), {int(df['year'].min())} to {int(df['year'].max())}, "
        f"and {len(groups)} groups. Values are percentages of people in each country, year and group."
    )
    return text, ["Loaded dataset summary"]

def _cleaning(q, ctx):
    text = (
        "The tool cleans each worksheet before analysis:\n"
        "1. Finds the data table and skips titles and footnotes.\n"
        "2. Converts 'not available' to missing; values are never filled in.\n"
        "3. Keeps Eurostat quality flags.\n"
        "4. Marks EU/euro-area totals so they are not ranked as countries.\n"
        "5. Checks that percentages are between 0 and 100.\n"
        "6. Produces a report of rows, missing/flagged values and countries."
    )
    return text, ["Cleaning module"]

def _recommend(q, ctx):
    """Plain-language marketing suggestion built from the target-market tables."""
    norm = _norm(q)
    m, d = _markets(), _demos()
    rec = recommendation(m, d)
    wants_groups = bool(re.search(r"\b(age|group|groups|people|demograph\w*|audience|customers?|who)\b", norm))
    wants_countries = bool(re.search(r"\b(country|countries|market|markets|where|region)\b", norm))
    if not wants_groups and not wants_countries:
        wants_groups = wants_countries = True
    lag = m[m["tier"] == "Lagging"]
    eu_lag = lag[lag["eu_member"]].sort_values("usage")
    first = rec["emerging_countries"] or eu_lag["country"].head(1).tolist()
    nxt = [c for c in eu_lag["country"] if c not in first][:3]
    groups = d[d["segment"].str.startswith("Emerging")].sort_values("usage")
    gnames = [g.replace("Age ", "age ") for g in groups["group"].head(2)]
    parts = []
    if wants_countries and first:
        row = m.set_index("country").loc[first[0]]
        parts.append(f"start with {_join(first)}: low use ({row['usage']:.2f}% in 2020, below the {m.attrs['lagging_cutoff']}% cut-off) but fast growth")
    if wants_groups and gnames:
        parts.append(f"target {_join(gnames)}: low use but the fastest growth since 2014")
    text = (("Suggestion: " + "; then ".join(parts) + ".") if parts else "The data does not single out one clear target.")
    lines = [text]
    if wants_countries and nxt:
        lines.append(f"Next EU markets, lowest use first: {_join(nxt)}.")
    if wants_countries and rec["lagging_non_eu"]:
        lines.append(f"Outside the EU, {len(rec['lagging_non_eu'])} countries also lag ({_join(rec['lagging_non_eu'])}), but they have no 2014 baseline, so their growth is unknown.")
    if wants_groups and len(groups) > 2:
        lines.append(f"Other emerging groups: {_join(groups['group'].iloc[2:].tolist())}.")
    lines.append("This is a data-based suggestion, not a guarantee: 'lagging' means the lowest third of countries in 2020, and groups overlap.")
    return "\n".join(lines), ["Target-market analysis: worksheets 1–23"]


# ---------------------------------------------------------------- short answers
# Every answer is cut down to the direct answer unless the person asks for detail.
DETAIL_WORDS = re.compile(r"\b(more detail|more details|in detail|detailed|in depth|elaborate|tell me more|more info|explain more|break it down)\b")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
CLEANING_SHORT = ("Each worksheet is cleaned in six steps: the table is located, 'not available' becomes missing (never filled in), "
                  "Eurostat flags are kept, EU totals are marked, values are checked to be 0-100, and a report is produced.")


def _first_sentences(text, n=1):
    return " ".join(SENTENCE_END.split(text.strip())[:n])


def _concise(topic, text, q):
    """Return (short_text, has_more). Keeps the direct answer and the lines the person asked about."""
    lines = [ln for ln in text.split("\n") if ln.strip()]
    norm = _norm(q)
    names = (_countries_in(norm) + _groups_in(norm))
    if topic in ("help", "unknown", "no_data", "error", "crosscheck", "value"):
        return text, False
    if topic == "glossary":
        short = "\n".join([_first_sentences(lines[0], 1)] + [ln for ln in lines[1:] if ln.startswith("In this data")])
    elif topic == "cleaning":
        short = CLEANING_SHORT
    elif topic == "dataset":
        short = _first_sentences(text, 2)
    elif topic in ("country", "group"):
        short = "\n".join(_first_sentences(ln, 2) for ln in lines[:3])
    elif topic == "lagging":
        short = "\n".join(lines[:3])
    elif topic == "target_groups":
        short = "\n".join(ln for ln in lines if ln.startswith("Best target") or ln.startswith("- "))
    elif topic == "q3" and text.startswith("Forecasts are available"):
        short = text
    elif topic == "q3":
        short = "\n".join([_first_sentences(lines[0], 1)]
                           + [ln for ln in lines[1:] if any(ln.startswith(f"{c}:") for c in names) or "were capped at 100%" in ln])
    elif topic == "q1":
        keep = [lines[0]]
        if _top_n(q, 0):
            keep += [ln for ln in lines[1:] if re.match(r"\d+\. ", ln)]
        keep += [ln for ln in lines[1:] if any(ln.startswith(c) for c in names)]
        short = "\n".join(keep)
    else:  # recommend, q2, models, age_gap, stats, quality
        short = lines[0]
    return short, short.strip() != text.strip()


HELP_TEXT = ("I answer questions about this Eurostat dataset and dashboard. Ask about country growth, age groups, "
             "forecasts, models, target markets, statistics, data quality or definitions. "
             "Upload adds the data, Analyze opens the results, and Remove deletes the dataset.")

SUGGESTIONS = {
    "recommend": ["Which countries are lagging?", "Which groups should BCD target?", "Why is Romania a good target?"],

    "q1": ["Which age group grew the most?", "Is the rise statistically significant?", "How much data is missing?"],

    "q2": ["Is the difference between age groups significant?", "What is the gap between young and old?", "Which groups should BCD target?"],

    "q3": ["Which model is best?", "Do Python and R agree?", "Which countries are lagging?"],

    "models": ["Do Python and R agree?", "Who is predicted to lead in 2023?", "How much data is missing?"],

    "crosscheck": ["Which model is best?", "Who is predicted to lead in 2023?"],

    "lagging": ["Which groups should BCD target?", "How is Bulgaria doing?", "What does lagging mean?"],

    "target_groups": ["Which countries are lagging?", "Tell me about the 55-64 age group", "What is the gap between young and old?"],

    "country": ["Which countries are lagging?", "Who is predicted to lead in 2023?", "Which country had the largest increase?"],

    "group": ["Which groups should BCD target?", "Which age group grew the most?"],

    "age_gap": ["Which age group grew the most?", "Which groups should BCD target?"],

    "stats": ["Which country had the largest increase?", "How much data is missing?"],

    "quality": ["How was the data cleaned?", "Which model is best?"],

    "dataset": ["How was the data cleaned?", "How much data is missing?", "Which country had the largest increase?"],

    "cleaning": ["How much data is missing?", "What does flagged mean?"],

    "glossary": ["Which countries are lagging?", "Which model is best?"],

    "value": ["How is Bulgaria doing?", "Which country had the largest increase?"],

    "help": ["Which country had the largest increase?", "Which countries are lagging?", "Who is predicted to lead in 2023?"],

    "unknown": ["Which country had the largest increase?", "Which age group grew the most?", "Which countries are lagging?"],

}

OFF_TOPIC = re.compile(r"\b(capital|president|prime minister|population|weather|temperature|currency|language|flag|food|recipe|religion|king|queen|government|election|tourist|tourism|visa|football|gdp|economy|salary|price|news|joke|poem|song)\b")
DATA_CUE = re.compile(r"\b(use|usage|used|storage|cloud|internet|growth|grew|grow|increase|rank|ranking|forecast|predict\w*|percent|mobile|lagging|compare|data|dataset|rise|trend|target\w*|market|gap|average|mean|median)\b")


def _off_topic(norm):
    """True when the question mentions a country or group but asks about something outside the dataset."""
    return bool(OFF_TOPIC.search(norm)) and not DATA_CUE.search(norm)


def _route(q, norm):

    ctx = {"countries": _countries_in(norm), "groups": _groups_in(norm), "years": _years_in(norm)}

    definition = _glossary_answer(norm)

    if definition:

        return "glossary", definition, ["Glossary"]

    if _off_topic(norm):
        return "unknown", ("I can only answer questions about this dataset and the results in the dashboard, and I could not match "
                           "your question to one of them. Try one of the suggestions below, or ask 'What can you do?'."), []

    scores = _scores(norm)

    top = max(scores, key=lambda k: (scores[k], -PRIORITY.index(k)))

    best = top if scores[top] >= 2 else None

    topic = best

    if ctx["countries"]:

        if best in (None, "lagging"):

            data_years = [y for y in ctx["years"] if 2014 <= y <= 2020]

            topic = "value" if (data_years and best is None) else "country"

    elif ctx["groups"] and best in (None, "q2", "target_groups"):

        topic = "group"

    if topic is None:

        topic = "help" if re.fullmatch(r"(hi|hello|hey|help)", norm) else "unknown"

    handlers = {"recommend": _recommend, "q1": _q1, "q2": _q2, "q3": _q3, "models": _models_answer, "crosscheck": _crosscheck, "country": _country_answer,

                "value": _value_lookup, "lagging": _lagging, "target_groups": _target_groups, "group": _group_answer,

                "age_gap": _age_gap, "stats": _stats, "quality": _quality, "dataset": _dataset, "cleaning": _cleaning}

    if topic == "help":

        return "help", HELP_TEXT, []

    if topic == "unknown":

        return "unknown", ("I can only answer questions about this dataset and the results in the dashboard, and I could not match "

                           "your question to one of them. Try one of the suggestions below, or ask 'What can you do?'."), []

    text, sources = handlers[topic](q, ctx)

    return topic, text, sources

def _reply(topic, text, sources, has_more=False):
    return {"answer": text, "topic": topic, "sources": sources, "has_more": has_more,
            "suggestions": SUGGESTIONS.get(topic, SUGGESTIONS["unknown"])}

def answer_question(question: str) -> dict:
    """Answer one question from the loaded dataset. Short by default; add 'more detail' to the question for the full answer."""
    q = " ".join((question or "").split())[:MAX_QUESTION]
    detail = bool(DETAIL_WORDS.search(q.lower()))
    if detail:
        q = " ".join(DETAIL_WORDS.sub(" ", q.lower()).split()) or q
    try:
        _all()
    except AnalysisError:
        return _reply("no_data", "No dataset is loaded yet. Upload the Eurostat workbook first, then ask your question.", [])
    has_more = False
    try:
        topic, text, sources = _route(q, _norm(q))
        if not detail:
            text, has_more = _concise(topic, text, q)
    except AnalysisError as exc:
        topic, text, sources = "error", f"I could not work that out from the loaded data: {exc}", []
    except Exception:
        logger.exception("Chat failed for question %r", q[:100])
        topic, text, sources = "error", "Sorry, something went wrong while working that out. Please try another question.", []
    return _reply(topic, text, sources, has_more)
