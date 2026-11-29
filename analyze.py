import pandas as pd, numpy as np, sqlite3, json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
R = {}
df = pd.read_csv("Spacex.csv"); df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)
df["FlightNumber"] = df.index + 1; df["Year"] = df.Date.dt.year
df["Class"] = df.Landing_Outcome.str.startswith("Success").astype(int)
df["Site"] = df.Launch_Site.str.strip()
R["rows"] = len(df); R["overall"] = round(df.Class.mean(), 3)
R["outcomes"] = df.Landing_Outcome.value_counts().to_dict()
R["sites"] = df.Site.value_counts().to_dict()
R["orbits"] = df.Orbit.value_counts().to_dict()
sns.set_theme(style="whitegrid")
def sc(x, y, fn, title, xl, yl):
    plt.figure(figsize=(6.4, 5)); sns.scatterplot(data=df, x=x, y=y, hue="Class", palette={0: "#d62728", 1: "#2ca02c"}, s=60)
    plt.title(title); plt.xlabel(xl); plt.ylabel(yl); plt.tight_layout(); plt.savefig("fig/" + fn, dpi=130); plt.close()
sc("FlightNumber", "Site", "e1.png", "Flight Number vs Launch Site", "Flight Number", "Launch Site")
sc("PAYLOAD_MASS__KG_", "Site", "e2.png", "Payload Mass vs Launch Site", "Payload Mass (kg)", "Launch Site")
sc("FlightNumber", "Orbit", "e4.png", "Flight Number vs Orbit Type", "Flight Number", "Orbit")
sc("PAYLOAD_MASS__KG_", "Orbit", "e5.png", "Payload Mass vs Orbit Type", "Payload Mass (kg)", "Orbit")
o = df.groupby("Orbit").Class.mean().sort_values(ascending=False); R["orbit_rate"] = o.round(2).to_dict()
plt.figure(figsize=(6.4, 5)); o.plot(kind="bar", color="#1f6fb5"); plt.ylabel("Success Rate"); plt.title("Success Rate by Orbit Type"); plt.tight_layout(); plt.savefig("fig/e3.png", dpi=130); plt.close()
y = df.groupby("Year").Class.mean(); R["year_rate"] = y.round(2).to_dict()
plt.figure(figsize=(6.4, 5)); plt.plot(y.index, y.values, marker="o", color="#1f6fb5"); plt.xlabel("Year"); plt.ylabel("Success Rate"); plt.title("Yearly Landing Success Trend"); plt.tight_layout(); plt.savefig("fig/e6.png", dpi=130); plt.close()
R["site_rate"] = df.groupby("Site").Class.mean().round(2).to_dict()
con = sqlite3.connect(":memory:"); df.drop(columns=["FlightNumber", "Year", "Class", "Site"]).assign(Date=df.Date.dt.strftime("%Y-%m-%d")).to_sql("SPACEXTBL", con, index=False)
Q = [("SELECT DISTINCT Launch_Site FROM SPACEXTBL"),
 ("SELECT * FROM SPACEXTBL WHERE Launch_Site LIKE 'CCA%' LIMIT 5"),
 ("SELECT SUM(PAYLOAD_MASS__KG_) AS total_payload FROM SPACEXTBL WHERE Customer = 'NASA (CRS)'"),
 ("SELECT AVG(PAYLOAD_MASS__KG_) AS avg_payload FROM SPACEXTBL WHERE Booster_Version LIKE 'F9 v1.1%'"),
 ("SELECT MIN(Date) AS first_ground_pad_landing FROM SPACEXTBL WHERE Landing_Outcome = 'Success (ground pad)'"),
 ("SELECT DISTINCT Booster_Version FROM SPACEXTBL WHERE Landing_Outcome = 'Success (drone ship)' AND PAYLOAD_MASS__KG_ > 4000 AND PAYLOAD_MASS__KG_ < 6000"),
 ("SELECT Mission_Outcome, COUNT(*) AS total FROM SPACEXTBL GROUP BY Mission_Outcome"),
 ("SELECT Landing_Outcome, COUNT(*) AS total FROM SPACEXTBL WHERE Date BETWEEN '2010-06-04' AND '2017-03-20' GROUP BY Landing_Outcome ORDER BY total DESC")]
R["sql"] = []
for q in Q:
    r = pd.read_sql(q, con); R["sql"].append((q, r.to_string(index=False, max_colwidth=22)[:900]))
X = pd.get_dummies(df[["FlightNumber", "PAYLOAD_MASS__KG_", "Year", "Orbit", "Site"]].astype({"Orbit": str}), columns=["Orbit", "Site"], dtype=float)
Xtr, Xte, ytr, yte = train_test_split(X, df.Class, test_size=0.2, random_state=2)
sc_ = StandardScaler().fit(Xtr); Xtr_s, Xte_s = sc_.transform(Xtr), sc_.transform(Xte)
G = {"Logistic Regression": (LogisticRegression(max_iter=1000), {"C": [0.01, 0.1, 1], "penalty": ["l2"]}),
 "SVM": (SVC(), {"kernel": ["linear", "rbf", "sigmoid"], "C": [0.1, 1, 10], "gamma": [0.01, 0.1, 1]}),
 "Decision Tree": (DecisionTreeClassifier(random_state=2), {"criterion": ["gini", "entropy"], "max_depth": [2, 4, 6, 8], "min_samples_split": [2, 5, 10]}),
 "KNN": (KNeighborsClassifier(), {"n_neighbors": list(range(1, 11)), "p": [1, 2]})}
R["models"] = {}; best = (None, -1)
for n, (m, g) in G.items():
    gs = GridSearchCV(m, g, cv=10).fit(Xtr_s, ytr); t = gs.score(Xte_s, yte)
    R["models"][n] = {"cv": round(gs.best_score_, 4), "test": round(t, 4), "params": gs.best_params_}
    if t > best[1]: best = (n, t, gs)
R["best"] = best[0]; R["ntest"] = len(yte)
cm = confusion_matrix(yte, best[2].predict(Xte_s)); R["cm"] = cm.tolist()
ConfusionMatrixDisplay(cm, display_labels=["did not land", "landed"]).plot(cmap="Blues"); plt.title("Confusion Matrix: " + best[0]); plt.tight_layout(); plt.savefig("fig/cm.png", dpi=130); plt.close()
plt.figure(figsize=(6.4, 5)); names = list(R["models"]); v = [R["models"][k]["test"] for k in names]
plt.bar(names, v, color="#1f6fb5"); plt.ylim(0, 1); plt.ylabel("Test Accuracy"); plt.title("Model Accuracy Comparison")
for i, a in enumerate(v): plt.text(i, a + .02, f"{a:.3f}", ha="center")
plt.xticks(rotation=15); plt.tight_layout(); plt.savefig("fig/acc.png", dpi=130); plt.close()
d = pd.read_csv("spacex_launch_dash.csv"); d.columns = [c.strip() for c in d.columns]
ps = d[d["class"] == 1].groupby("Launch Site").size()
plt.figure(figsize=(6, 5)); plt.pie(ps, labels=ps.index, autopct="%1.1f%%"); plt.title("Total Successful Launches by Site"); plt.tight_layout(); plt.savefig("fig/d1.png", dpi=130); plt.close()
rt = d.groupby("Launch Site")["class"].mean(); bs = rt.idxmax(); R["dash_best"] = (bs, round(rt.max(), 3)); R["dash_rates"] = rt.round(3).to_dict(); R["dash_success"] = ps.to_dict()
c = d[d["Launch Site"] == bs]["class"].value_counts().sort_index()
plt.figure(figsize=(6, 5)); plt.pie(c, labels=["Failed (0)", "Success (1)"][:len(c)] if len(c) == 2 else ["Success (1)"], autopct="%1.1f%%", colors=["#d62728", "#2ca02c"][:len(c)]); plt.title("Success vs Failure at " + bs); plt.tight_layout(); plt.savefig("fig/d2.png", dpi=130); plt.close()
plt.figure(figsize=(6.4, 5)); sns.scatterplot(data=d, x="Payload Mass (kg)", y="class", hue="Booster Version Category", s=70); plt.title("Payload vs Launch Outcome (all sites, 0-10000 kg)"); plt.ylabel("class (1 = landed)"); plt.tight_layout(); plt.savefig("fig/d3.png", dpi=130); plt.close()
lo = d[d["Payload Mass (kg)"].between(0, 5000)]["class"].mean(); hi = d[d["Payload Mass (kg)"] > 5000]["class"].mean()
R["pay_low"], R["pay_high"] = round(lo, 3), round(hi, 3)
bv = d.groupby("Booster Version Category")["class"].mean().round(2).to_dict(); R["booster_rate"] = bv
json.dump(R, open("results.json", "w"), indent=1, default=str)
print(json.dumps({k: v for k, v in R.items() if k != "sql"}, indent=1, default=str))
