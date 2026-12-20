"""Read existing tables only. No retraining, no writes."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

BASE = Path(__file__).resolve().parents[1] / "results"
MAIN = "replay_matched_rmpi"
T4 = 2.7764451051977987


def read(name):
    with (BASE / name).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def summarize():
    groups = defaultdict(lambda: defaultdict(dict))
    for name in ["holdout.csv", "rotation_control.csv", "local_response_control.csv"]:
        for row in read(name):
            series = [float(v) for k, v in row.items() if k.startswith("at_")]
            assert len(series) == 25 and abs(mean(series) - float(row["mean_curve"])) < 1e-8
            group = groups[row["scene"]][row["mode"]]
            assert row["seed"] not in group
            group[row["seed"]] = row
    for scene, methods in groups.items():
        main = methods[MAIN]
        print(scene, "mean end online accept negative no_signal kl motion energy  Δmean±t95 wins Δend±t95")
        for mode, seeds in methods.items():
            assert seeds.keys() == main.keys() and len(seeds) == 5
            assert all(seeds[s]["start"] == main[s]["start"] for s in seeds)
            cols = ["mean_curve", "end", "online_success", "accepted", "negative_first",
                    "no_signal", "kl_per_block", "mean_motion", "score_energy_ratio"]
            values = [mean(float(r[k]) for r in seeds.values()) for k in cols]
            def paired(key):
                gaps = [(float(main[s][key])-float(r[key]))*100 for s, r in seeds.items()]
                return (f"{mean(gaps):+.2f}±{T4*stdev(gaps)/5**.5:.2f}", sum(x>0 for x in gaps))
            print(f"{mode:30}", *(f"{v*100:.2f}" for v in values[:3]),
                  *(f"{v:.1f}" for v in values[3:6]), *(f"{v:.5f}" for v in values[6:]),
                  *paired("mean_curve"), *paired("end"))
        for s, v in main.items():
            print(s, *(f"{float(v[k])*100:.2f}" for k in ["start","mean_curve","end"]),
                  *[round(100*(float(v["mean_curve"])-float(methods[m][s]["mean_curve"])),2)
                    for m in ("score","replay_rmpi","replay_matched_random2","rotated","shared")])
    for path, metric in [("transfer.csv", "fresh"), ("visual_bandit.csv", "end"),
                         ("calibrated.csv", "end"), ("matched.csv", "end")]:
        out = defaultdict(list)
        for r in read(path):
            out[r["mode"]].append(float(r[metric]))
        print(path, {k:round(mean(v),5) for k,v in out.items()})


def equal_motion():
    groups = defaultdict(lambda: defaultdict(list))
    for row in read("equal_motion.csv") + read("es_control.csv"):
        groups[row["scene"]][(row["update"],row["law"])].append(row)
    for scene, arms in groups.items():
        print(scene, "start, old & eval RMS if changed, gain(pp), count & gain if changed, gain(pp) by seed")
        seed_means = {}
        for arm, rows in arms.items():
            def avg(key, data):
                return mean(float(r[key]) for r in data)
            updated = [r for r in rows if int(r["changed"])]
            if arm[1] == "whitened_es":
                print("ES exploration RMS", round(avg("exploration_mse",rows)**.5,6))
            byseed = [avg("gain", [r for r in rows if r["seed"] == s])*100
                      for s in sorted(set(r["seed"] for r in rows))]
            seed_means[arm] = byseed
            print(arm, round(avg("clean_start",rows),6), *(round(avg(k,updated),6) for k in ["old_rms","eval_rms"]),
                  round(mean(byseed),3), len(updated), round(avg("gain",updated)*100,3),
                  [round(v,3) for v in byseed])
        differences = [a-b-c+d for a,b,c,d in zip(
            seed_means["projected","matched"], seed_means["projected","iso"],
            seed_means["full","matched"], seed_means["full","iso"])]
        print("paired interaction in pp", round(mean(differences),3),
              round(T4 * stdev(differences)/5**.5,3))

if __name__ == "__main__":
    summarize()
    equal_motion()
