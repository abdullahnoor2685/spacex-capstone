import geopandas as gpd, pandas as pd, numpy as np, json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
world = gpd.read_file(gpd.datasets.get_path("naturalearth_lowres"))
d = pd.read_csv("spacex_launch_dash.csv")
S = {"CCAFS LC-40": (28.562302, -80.577356), "CCAFS SLC-40": (28.563197, -80.576820), "KSC LC-39A": (28.573255, -80.646895), "VAFB SLC-4E": (34.632834, -120.610746)}
def hav(a, b):
    la1, lo1, la2, lo2 = map(np.radians, [*a, *b]); h = np.sin((la2-la1)/2)**2 + np.cos(la1)*np.cos(la2)*np.sin((lo2-lo1)/2)**2
    return 6371 * 2 * np.arcsin(np.sqrt(h))
fig, ax = plt.subplots(figsize=(7, 5)); world.plot(ax=ax, color="#e8eef5", edgecolor="#888")
ax.set_xlim(-128, -66); ax.set_ylim(22, 50)
for n, (la, lo) in S.items():
    ax.scatter(lo, la, s=90, color="#d62728", zorder=3); ax.annotate(n, (lo, la), xytext=(6, 6), textcoords="offset points", fontsize=9)
ax.set_title("Launch Site Locations (Folium-style map view)"); plt.tight_layout(); plt.savefig("fig/m1.png", dpi=130); plt.close()
g = d.groupby("Launch Site")["class"].agg(["sum", "count"]); g["fail"] = g["count"] - g["sum"]
fig, ax = plt.subplots(figsize=(6.4, 5)); ax.bar(g.index, g["sum"], color="#2ca02c", label="Success"); ax.bar(g.index, g["fail"], bottom=g["sum"], color="#d62728", label="Failure")
for i, (n, r) in enumerate(g.iterrows()): ax.text(i, r["count"] + .3, f"{int(r['sum'])} / {int(r['count'])}", ha="center")
ax.set_ylabel("Launch records"); ax.set_title("Launch Records per Site (green = success, red = failure)"); ax.legend(); plt.xticks(rotation=15); plt.tight_layout(); plt.savefig("fig/m2.png", dpi=130); plt.close()
site = (28.562302, -80.577356)
P = {"Coastline": (28.56367, -80.57163), "Railway": (28.57205, -80.58527), "Highway": (28.56342, -80.57674), "City (Melbourne)": (28.10473, -80.64531)}
D = {k: round(float(hav(site, v)), 2) for k, v in P.items()}
fig, ax = plt.subplots(figsize=(6.4, 5)); ax.scatter(site[1], site[0], s=120, color="#d62728", zorder=3); ax.annotate("CCAFS LC-40", (site[1], site[0]), xytext=(-70, 8), textcoords="offset points")
for k, v in P.items():
    ax.plot([site[1], v[1]], [site[0], v[0]], color="#1f6fb5"); ax.scatter(v[1], v[0], color="#1f6fb5", zorder=3); ax.annotate(f"{k}: {D[k]} km", (v[1], v[0]), xytext=(6, -4), textcoords="offset points", fontsize=9)
ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude"); ax.set_title("Proximity Analysis: CCAFS LC-40"); plt.tight_layout(); plt.savefig("fig/m3.png", dpi=130); plt.close()
json.dump(D, open("dist.json", "w")); print(D, g.to_dict())
