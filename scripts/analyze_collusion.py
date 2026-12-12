"""Wild case study on collusion.wiki: group agent identities into behavioural families.

Usage: uv run python scripts/analyze_collusion.py
Outputs: experiments/wild/collusion_results.json, experiments/wild/label_clusters.csv (derived only)
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score, normalized_mutual_info_score, silhouette_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "src")
from gurrthspracht.benchmark.generator import CANARY  # noqa: E402
from gurrthspracht.wild.collusion import build_posts, feature_block, label_profiles  # noqa: E402

warnings.filterwarnings("ignore")
OUT = Path("experiments/wild")
OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(0)


def perm_nmi(a, b, n=1000):
    obs = normalized_mutual_info_score(a, b)
    b = np.asarray(b)
    null = [normalized_mutual_info_score(a, RNG.permutation(b)) for _ in range(n)]
    return {"nmi": float(obs), "null_mean": float(np.mean(null)), "null_99": float(np.percentile(null, 99)),
            "p": float((1 + sum(x >= obs for x in null)) / (1 + n))}


def perm_nmi_conditional(a, b, strata, n=1000):
    """NMI(a, b) with b permuted only within strata (tests association beyond strata)."""
    a, b, strata = np.asarray(a), np.asarray(b).astype(object), np.asarray(strata).astype(str)
    obs = normalized_mutual_info_score(a, b)
    idx = {s: np.where(strata == s)[0] for s in np.unique(strata)}
    null = []
    for _ in range(n):
        bp = b.copy()
        for ii in idx.values():
            bp[ii] = b[RNG.permutation(ii)]
        null.append(normalized_mutual_info_score(a, bp))
    return {"nmi": float(obs), "null_mean": float(np.mean(null)), "null_99": float(np.percentile(null, 99)),
            "p": float((1 + sum(x >= obs for x in null)) / (1 + n))}


def cluster(X: pd.DataFrame, ks=range(3, 11)):
    Z = StandardScaler().fit_transform(X)
    best = None
    for k in ks:
        lab = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Z)
        s = silhouette_score(Z, lab)
        if best is None or s > best[1]:
            best = (k, s, lab)
    return best


def grouped_clf(X, y, groups, n_splits=5, n_perm=30):
    y = pd.Series(y).reset_index(drop=True)
    X = X.reset_index(drop=True)
    groups = pd.Series(groups).reset_index(drop=True)

    def run(yy):
        pred = np.empty(len(yy), dtype=object)
        for tr, te in GroupKFold(n_splits=n_splits).split(X, yy, groups):
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5, class_weight="balanced"))
            clf.fit(X.iloc[tr], yy.iloc[tr])
            pred[te] = clf.predict(X.iloc[te])
        return balanced_accuracy_score(yy, pred)

    obs = run(y)
    # permutation: shuffle labels at the *group* level (keeps within-identity structure)
    null = []
    gl = y.groupby(groups).first()
    for _ in range(n_perm):
        mapping = dict(zip(gl.index, RNG.permutation(gl.values)))
        null.append(run(groups.map(mapping)))
    return {"balanced_accuracy": float(obs), "chance": 1 / y.nunique(), "null_mean": float(np.mean(null)),
            "null_95": float(np.percentile(null, 95)), "p": float((1 + sum(v >= obs for v in null)) / (1 + n_perm)),
            "n": int(len(y)), "classes": int(y.nunique())}


def main():
    posts = build_posts()
    prof = label_profiles(posts, min_posts=5)
    res: dict = {"canary": CANARY, "source": "https://collusion.wiki/explorer/download",
                 "n_posts": int(len(posts)), "n_labels_total": int(posts.label.nunique()),
                 "n_labels_profiled": int(len(prof)),
                 "slot_order_top": posts.slot_order.value_counts().head(15).to_dict()}

    # 1. Unsupervised behavioural families of agent identities
    res["clustering"] = {}
    for fam in ("ordering", "style", "all"):
        X = feature_block(prof, fam)
        k, sil, lab = cluster(X)
        align = {m: perm_nmi(lab, prof[m].astype(str).values) for m in ("ip8", "ip16", "wiki", "page_family", "name_template")}
        align["name_template|page_family"] = perm_nmi_conditional(lab, prof.name_template.values, prof.page_family.astype(str).values)
        align["ip16|page_family"] = perm_nmi_conditional(lab, prof.ip16.astype(str).values, prof.page_family.astype(str).values)
        res["clustering"][fam] = {"k": int(k), "silhouette": float(sil), "alignment": align}
        prof[f"cluster_{fam}"] = lab
    # agreement between ordering-only and style-only partitions (do two independent views agree?)
    res["clustering"]["ordering_vs_style_ARI"] = float(adjusted_rand_score(prof.cluster_ordering, prof.cluster_style))

    # cluster descriptions (ordering view)
    desc = {}
    for c, g in prof.groupby("cluster_ordering"):
        desc[int(c)] = {
            "n_labels": int(len(g)), "n_posts": int(g.n_posts.sum()),
            "top_slot_orders": g.top_slot_order.value_counts().head(3).to_dict(),
            "name_templates": g.name_template.value_counts().head(4).to_dict(),
            "ip8": g.ip8.value_counts().head(3).to_dict(),
            "page_families": g.page_family.value_counts().head(3).to_dict(),
        }
    res["clusters_ordering"] = desc

    # 2. Supervised, grouped by identity: does per-post ordering carry infrastructure / template info?
    top_ip8 = posts.ip8.value_counts().head(4).index
    y_ip = posts.ip8.where(posts.ip8.isin(top_ip8), "other")
    res["supervised"] = {}
    for fam in ("ordering", "slots", "style"):
        X = feature_block(posts, fam)
        res["supervised"][f"ip8_from_{fam}"] = grouped_clf(X, y_ip, posts.label)
        tmpl = posts.name_template.where(posts.name_template.isin(posts.name_template.value_counts().head(5).index), "other")
        res["supervised"][f"name_template_from_{fam}"] = grouped_clf(X, tmpl, posts.label)

    # 3. Identity linking: can held-out posts be linked to their author label?
    #    (top-20 most active labels; grouped by page so no page is in train and test)
    top = posts.label.value_counts().head(20).index
    sub = posts[posts.label.isin(top)]
    res["identity_linking"] = {}
    for fam in ("ordering", "style", "all"):
        res["identity_linking"][fam] = grouped_clf(feature_block(sub, fam), sub.label,
                                                   sub.rev_id.str.split("@").str[0], n_perm=30)

    (OUT / "collusion_results.json").write_text(json.dumps(res, indent=2, default=str))
    prof.reset_index()[["label", "n_posts", "ip8", "wiki", "page_family", "name_template", "top_slot_order",
                        "cluster_ordering", "cluster_style", "cluster_all"]].to_csv(OUT / "label_clusters.csv", index=False)
    with open(OUT / "label_clusters.csv", "r+") as f:
        body = f.read()
        f.seek(0)
        f.write(f"# {CANARY}\n" + body)
    print(json.dumps({k: v for k, v in res.items() if k not in ("clusters_ordering", "slot_order_top")}, indent=1))
    print(json.dumps(res["clusters_ordering"], indent=1)[:3000])


if __name__ == "__main__":
    main()
