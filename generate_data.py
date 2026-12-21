"""Generates SIMULATED CogniStream data. Run: python generate_data.py"""
import numpy as np, pandas as pd
r = np.random.default_rng(42)
days = pd.bdate_range("2026-09-01", periods=60)  # 60 working days
devs = pd.DataFrame({"developer_id": [f"DEV{i:02d}" for i in range(1, 31)],
    "role": r.choice(["Backend", "Frontend", "Full Stack", "DevOps", "Data"], 30),
    "experience_years": r.integers(1, 13, 30), "team": r.choice(["Alpha", "Beta", "Gamma"], 30)})
act, intr, com, rep = [], [], [], []
for d in devs.itertuples():
    skill = r.normal(0, 1)
    for day in days:
        start = day + pd.Timedelta(minutes=int(r.integers(540, 600)))
        end = start + pd.Timedelta(hours=8)
        meet = r.poisson(2 if day.dayofweek == 0 else 1)
        times = []
        for src, n, mean in (("Chat", r.poisson(6), 4), ("Email", r.poisson(3), 5), ("Meeting", meet, 35)):
            for _ in range(n):
                t = start + pd.Timedelta(seconds=int(r.integers(0, 28800)))
                dur = max(1, round(r.gamma(3, mean / 3), 1))
                times.append(t); intr.append((d.developer_id, t, src, dur))
        t, switches, n_events = start, 0, 0
        while t < end:
            near = sum(abs((t - x).total_seconds()) < 900 for x in times)
            app = r.choice(["IDE", "Terminal", "Browser", "Docs", "Chat"], p=np.array([55, 12, 18, 7, 8 + 8 * near]) / (100 + 8 * near))
            event = {"IDE": r.choice(["edit", "debug", "file_open"], p=[.65, .2, .15]), "Terminal": "command",
                     "Browser": "search", "Docs": "read", "Chat": "message"}[app]
            file = f"module_{r.integers(1, 25)}.py" if app == "IDE" else ""
            act.append((d.developer_id, t, event, file, app)); n_events += 1
            t += pd.Timedelta(minutes=float(max(1, r.exponential(12 / (1 + .5 * near)))))
        load = len(times) / 11 + .15 * meet - .1 * skill + r.normal(0, .2)
        effort = int(np.clip(round(1.5 + 1.4 * load + r.normal(0, .5)), 1, 5))
        focus = int(np.clip(round(5.6 - 1.7 * load + r.normal(0, .5)), 1, 5))
        rep.append((d.developer_id, day.date(), focus, effort))
        for _ in range(r.poisson(max(.5, 4 - 1.5 * load + .1 * d.experience_years))):
            when = start + pd.Timedelta(seconds=int(r.integers(1800, 28800)))
            fail = np.clip(.05 + .12 * load, .02, .6)
            com.append((d.developer_id, when, max(1, int(r.lognormal(3.5, .9))), "fail" if r.random() < fail else "pass"))
tables = {
 "developers": devs,
 "ide_activity": pd.DataFrame(act, columns=["developer_id", "timestamp", "event_type", "file_name", "app"]),
 "interruptions": pd.DataFrame(intr, columns=["developer_id", "timestamp", "source", "duration_min"]),
 "commits_builds": pd.DataFrame(com, columns=["developer_id", "timestamp", "lines_changed", "build_result"]),
 "self_reports": pd.DataFrame(rep, columns=["developer_id", "date", "focus_score", "mental_effort"])}
# deliberate quality problems, for cleaning practice
for name in ("ide_activity", "interruptions", "commits_builds"):
    t = tables[name]
    tables[name] = pd.concat([t, t.sample(frac=0, random_state=1)]).sort_values(["developer_id", "timestamp"]).reset_index(drop=True)
# about 5% nulls in every column except developer_id (at least one per column)
rn = np.random.default_rng(7)
for name, t in tables.items():
    t = t.astype({c: "Int64" for c in t.select_dtypes("integer").columns})
    for c in t.columns.drop("developer_id"):
        t.loc[rn.choice(len(t), max(1, round(.05 * len(t))), replace=False), c] = None
    tables[name] = t
# outliers (about 1% of each numeric column) and duplicates (about 3% of rows)
ro = np.random.default_rng(11)
bad = {("developers", "experience_years"): [45, 60, -2], ("interruptions", "duration_min"): [-10, 480, 999],
       ("commits_builds", "lines_changed"): [-50, 15000, 50000], ("self_reports", "focus_score"): [0, 9, 15],
       ("self_reports", "mental_effort"): [-1, 8, 20]}
log = []
for (name, col), values in bad.items():
    t = tables[name]
    idx = ro.choice(t.index[t[col].notna()], max(1, round(.01 * len(t))), replace=False)
    t.loc[idx, col] = ro.choice(values, len(idx))
    for i in idx:
        log.append((name, col, t.at[i, "developer_id"], t.at[i, col]))
pd.DataFrame(log, columns=["table", "column", "developer_id", "outlier_value"]).to_csv("injected_outliers.csv", index=False)
for name, t in tables.items():
    d = t.sample(n=max(2, round(.03 * len(t))), random_state=3)
    tables[name] = pd.concat([t, d]).sort_index(kind="stable").reset_index(drop=True)
for name, t in tables.items():
    t.to_csv(f"{name}.csv", index=False); print(name, t.shape, int(t.isna().sum().sum()), int(t.duplicated().sum()))
