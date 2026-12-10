"""
GACE (Graph Neural Network with Attention Mechanism for Customer Engagement)
Educational Business Simulation & Paper Companion
Based on: Ma, Hu, Lu, & Bhattacharyya (2025), Information Systems Research, 36(3), 1887-1897.

This script simulates:
1. A Heterogeneous Customer-Brand Network (CBN) over T=4 time windows (Users, Posts, Brands).
2. Theory-driven Metapaths: UPUP (Similar User), UPBP (Brand Loyalty), UPBBP (Similar Brand).
3. Metapath-based GNN neighborhood aggregation (max-pooling + weighted brand edges).
4. Metapath Attention Layer (interpretability per user) + Time Decay Aggregation.
5. Comparison against traditional tabular models (Logistic Regression & MLP without graph structure).
6. Business ROI & Cumulative Gains analysis (including 13% customer annoyance cost).
"""

import os
import warnings
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
np.random.seed(42)

# ---------------------------------------------------------------------------
# 1. Synthetic Heterogeneous Customer-Brand Network (CBN) Generator
# ---------------------------------------------------------------------------
def generate_cbn_data(n_users=150, n_brands=12, n_posts_per_t=60, n_time_windows=4, dim=12):
    """
    Generates a temporal sequence of Customer-Brand Networks {G_t1, ..., G_tT}.
    Each user has a latent preference profile driven by 3 behavioral factors:
      - Peer / Similar-User influence (UPUP)
      - Brand Loyalty (UPBP)
      - Brand Affinity / Similar Brands (UPBBP)
    """
    # Non-negative brand topic profiles (like Wikipedia GloVe concept clusters)
    brand_topics = np.eye(n_brands, dim) + 0.15 * np.random.rand(n_brands, dim)
    brand_topics /= np.linalg.norm(brand_topics, axis=1, keepdims=True)

    # Brand-to-Brand cosine similarity matrix C(b_i, b_j) (Section 3.1.3)
    brand_sim = brand_topics @ brand_topics.T
    np.fill_diagonal(brand_sim, 1.0)

    # User latent preferences & loyal brand
    user_loyal_brand = np.random.randint(0, n_brands, size=n_users)
    user_prefs = brand_topics[user_loyal_brand] + 0.25 * np.random.rand(n_users, dim)
    user_prefs /= np.linalg.norm(user_prefs, axis=1, keepdims=True)

    # Assign dominant behavioral driver per user (0: Brand Loyalty, 1: Similar Brand, 2: Similar User)
    user_driver_type = np.random.choice([0, 1, 2], size=n_users, p=[0.35, 0.35, 0.30])

    time_windows = []
    for t in range(1, n_time_windows + 1):
        posts_brand = np.random.randint(0, n_brands, size=n_posts_per_t)
        # Post features = brand topic + post-specific variation
        post_feats = brand_topics[posts_brand] + 0.20 * np.random.rand(n_posts_per_t, dim)
        post_feats /= np.linalg.norm(post_feats, axis=1, keepdims=True)

        # Engagement matrix Y_t (n_users x n_posts_per_t)
        eng_prob = np.zeros((n_users, n_posts_per_t))
        for u in range(n_users):
            loyal_b = user_loyal_brand[u]
            for p in range(n_posts_per_t):
                b = posts_brand[p]
                peer_score = float(np.dot(user_prefs[u], post_feats[p]))
                loyalty_score = 1.0 if b == loyal_b else 0.0
                affinity_score = float(brand_sim[loyal_b, b])

                if user_driver_type[u] == 0:      # Brand-loyal user
                    logit = 3.2 * loyalty_score + 0.8 * peer_score - 1.4
                elif user_driver_type[u] == 1:    # Similar-brand explorer
                    logit = 3.0 * affinity_score + 0.8 * peer_score - 1.8
                else:                             # Peer-influenced user
                    logit = 3.2 * peer_score + 0.6 * loyalty_score - 1.6

                eng_prob[u, p] = 1.0 / (1.0 + np.exp(-logit))

        engagements = (np.random.rand(n_users, n_posts_per_t) < eng_prob).astype(int)
        time_windows.append({
            "t": t,
            "posts_brand": posts_brand,
            "post_feats": post_feats,
            "engagements": engagements,
        })

    return {
        "n_users": n_users,
        "n_brands": n_brands,
        "brand_topics": brand_topics,
        "brand_sim": brand_sim,
        "user_prefs": user_prefs,
        "time_windows": time_windows,
    }


# ---------------------------------------------------------------------------
# 2. GACE Components: Metapath Aggregation, Attention, Time Decay
# ---------------------------------------------------------------------------
def relu(x):
    return np.maximum(0.0, x)

def softmax(x, axis=-1):
    e = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e / np.sum(e, axis=axis, keepdims=True)


def compute_metapath_embeddings(cbn, window_idx):
    """
    Implements Algorithm 1 (Metapath-Based GNN Aggregation) for a single CBN G_tn:
      - UPUP: User -> Post -> User -> Post (top-k similar users' engaged posts)
      - UPBP: User -> Post -> Brand -> Post (brands user engaged with)
      - UPBBP: User -> Post -> Brand -> Brand -> Post (weighted by brand cosine similarity C)
    """
    w = cbn["time_windows"][window_idx]
    eng = w["engagements"]           # (U, P)
    post_feats = w["post_feats"]     # (P, D)
    posts_brand = w["posts_brand"]   # (P,)
    n_users = cbn["n_users"]
    n_brands = cbn["n_brands"]
    brand_sim = cbn["brand_sim"]
    dim = post_feats.shape[1]

    # Brand representations aggregated from their posts (mean + max-pool)
    H_brand = np.zeros((n_brands, dim))
    for b in range(n_brands):
        idx = np.where(posts_brand == b)[0]
        if len(idx) > 0:
            H_brand[b] = 0.5 * np.mean(post_feats[idx], axis=0) + 0.5 * np.max(post_feats[idx], axis=0)

    # Weighted brand-brand aggregation for UPBBP (Equation 4)
    H_brand_weighted = (brand_sim @ H_brand) / (brand_sim.sum(axis=1, keepdims=True) + 1e-8)

    H_upup = np.zeros((n_users, dim))
    H_upbp = np.zeros((n_users, dim))
    H_upbbp = np.zeros((n_users, dim))

    user_co_eng = eng @ eng.T

    for u in range(n_users):
        liked_posts = np.where(eng[u] == 1)[0]
        if len(liked_posts) == 0:
            continue

        # 1) UPUP: Top-5 most similar users who liked the same posts
        co_counts = user_co_eng[u].copy()
        co_counts[u] = 0
        top_peers = np.argsort(-co_counts)[:5]
        top_peers = [p for p in top_peers if co_counts[p] > 0]
        if top_peers:
            peer_weights = co_counts[top_peers] / (co_counts[top_peers].sum() + 1e-8)
            peer_vecs = np.array([
                np.mean(post_feats[np.where(eng[peer] == 1)[0]], axis=0)
                for peer in top_peers
            ])
            H_upup[u] = relu(peer_weights @ peer_vecs)

        # 2) UPBP: Brand loyalty path (User -> Post -> Brand -> Post)
        engaged_brands = posts_brand[liked_posts]
        H_upbp[u] = relu(np.mean(H_brand[engaged_brands], axis=0))

        # 3) UPBBP: Similar brand path (User -> Post -> Brand -> Brand -> Post)
        H_upbbp[u] = relu(np.mean(H_brand_weighted[engaged_brands], axis=0))

    return H_upup, H_upbp, H_upbbp


def gace_attention_and_time_decay(cbn, train_window_indices):
    """
    Implements Algorithm 2 (Attention Layer) & Algorithm 3 (Time-Aware Aggregation).
    Combines metapath embeddings with learned/adaptive attention weights beta_{Phi_i}
    and applies time decay alpha_{t_n} = (1 + exp(-t_n))^{-1}.
    """
    n_users = cbn["n_users"]
    dim = cbn["brand_topics"].shape[1]
    H_u_total = np.zeros((n_users, dim))
    attn_history = []

    W_attn = np.eye(dim)
    q_vec = np.ones(dim) / np.sqrt(dim)

    for idx in train_window_indices:
        t_n = cbn["time_windows"][idx]["t"]
        H_upup, H_upbp, H_upbbp = compute_metapath_embeddings(cbn, idx)

        stacked = np.stack([H_upup, H_upbp, H_upbbp], axis=1)  # (U, 3, D)
        scores = np.einsum("d,umd->um", q_vec, np.tanh(stacked @ W_attn))
        betas = softmax(scores, axis=1)  # (U, 3)
        attn_history.append(betas)

        H_u_tn = np.sum(betas[:, :, None] * stacked, axis=1)
        alpha_tn = 1.0 / (1.0 + np.exp(-t_n))  # Algorithm 3 time decay
        H_u_total += alpha_tn * H_u_tn

    norms = np.linalg.norm(H_u_total, axis=1, keepdims=True) + 1e-8
    H_u_total = H_u_total / norms
    avg_betas = np.mean(attn_history, axis=0)
    return H_u_total, avg_betas


# ---------------------------------------------------------------------------
# 3. Run Simulation: GACE vs. Traditional Tabular Models (MLP & Logistic Reg)
# ---------------------------------------------------------------------------
def run_simulation():
    print("=" * 70)
    print("GACE SIMULATION: Graph Neural Network vs. Traditional Models")
    print("=" * 70)

    cbn = generate_cbn_data(n_users=150, n_brands=12, n_posts_per_t=60, n_time_windows=4, dim=12)
    train_indices = [0, 1, 2]
    test_idx = 3

    H_u_gace, avg_betas = gace_attention_and_time_decay(cbn, train_indices)

    # Traditional flat user history (no graph metapaths, no brand affinity, no time decay)
    flat_user_feats = np.zeros((cbn["n_users"], cbn["brand_topics"].shape[1]))
    for u in range(cbn["n_users"]):
        # Only uses coarse engagement count & noisy first window snapshot
        liked = np.where(cbn["time_windows"][0]["engagements"][u] == 1)[0]
        if len(liked) > 0:
            flat_user_feats[u] = cbn["time_windows"][0]["post_feats"][liked].mean(axis=0)

    def build_pairs(window_idx, user_repr, include_graph_sim=False):
        w = cbn["time_windows"][window_idx]
        X, y = [], []
        for u in range(cbn["n_users"]):
            for p in range(len(w["posts_brand"])):
                u_vec = user_repr[u]
                p_vec = w["post_feats"][p]
                dot_sim = np.array([np.dot(u_vec, p_vec)])
                if include_graph_sim:
                    X.append(np.concatenate([u_vec, p_vec, u_vec * p_vec, dot_sim]))
                else:
                    X.append(np.concatenate([u_vec, p_vec]))
                y.append(w["engagements"][u, p])
        return np.array(X), np.array(y)

    X_gace_all, y_all = build_pairs(test_idx, H_u_gace, include_graph_sim=True)
    X_flat_all, _ = build_pairs(test_idx, flat_user_feats, include_graph_sim=False)

    n_total = len(y_all)
    perm = np.random.permutation(n_total)
    split = int(0.8 * n_total)
    tr_idx, te_idx = perm[:split], perm[split:]

    scaler_flat = StandardScaler()
    X_flat_tr = scaler_flat.fit_transform(X_flat_all[tr_idx])
    X_flat_te = scaler_flat.transform(X_flat_all[te_idx])

    scaler_gace = StandardScaler()
    X_gace_tr = scaler_gace.fit_transform(X_gace_all[tr_idx])
    X_gace_te = scaler_gace.transform(X_gace_all[te_idx])

    # Model 1: Traditional Logistic Regression (No Graph)
    lr = LogisticRegression(max_iter=500)
    lr.fit(X_flat_tr, y_all[tr_idx])
    lr_probs = lr.predict_proba(X_flat_te)[:, 1]
    lr_preds = (lr_probs >= 0.5).astype(int)

    # Model 2: Traditional MLP (No Graph, paper baseline)
    mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42)
    mlp.fit(X_flat_tr, y_all[tr_idx])
    mlp_probs = mlp.predict_proba(X_flat_te)[:, 1]
    mlp_preds = (mlp_probs >= 0.5).astype(int)

    # Model 3: GACE (Metapath GNN + Attention + Time Decay + MLP Prediction Layer)
    gace_mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42)
    gace_mlp.fit(X_gace_tr, y_all[tr_idx])
    gace_probs = gace_mlp.predict_proba(X_gace_te)[:, 1]
    gace_preds = (gace_probs >= 0.5).astype(int)

    y_true = y_all[te_idx]

    def report(name, y_t, y_p, y_prob):
        acc = accuracy_score(y_t, y_p)
        prec = precision_score(y_t, y_p, zero_division=0)
        rec = recall_score(y_t, y_p, zero_division=0)
        f1 = f1_score(y_t, y_p, zero_division=0)
        auc = roc_auc_score(y_t, y_prob)
        print(f"{name:<22} | Acc: {acc:.3f} | Prec: {prec:.3f} | Rec: {rec:.3f} | F1: {f1:.3f} | AUC: {auc:.3f}")
        return {"acc": acc, "prec": prec, "rec": rec, "f1": f1, "auc": auc}

    print("\n--- Simulated Test Set Performance (T4, 20% Holdout) ---")
    res_lr = report("Logistic Regression", y_true, lr_preds, lr_probs)
    res_mlp = report("Traditional MLP", y_true, mlp_preds, mlp_probs)
    res_gace = report("GACE (GNN+Attention)", y_true, gace_preds, gace_probs)

    # Business ROI & Annoyance Cost Simulation (Paper Section 4.5)
    print("\n--- Business ROI & Annoyance Simulation (40% Budget Reach) ---")
    for name, probs in [("Random Targeting", np.random.rand(len(y_true))),
                        ("Traditional MLP", mlp_probs),
                        ("GACE (GNN)", gace_probs)]:
        order = np.argsort(-probs)
        top_40 = order[:int(0.4 * len(order))]
        hits = y_true[top_40].sum()
        false_pos = len(top_40) - hits
        total_pos = y_true.sum()
        capture_rate = hits / max(total_pos, 1)
        annoyed_users = 0.13 * false_pos  # 13% annoyance probability (Todri et al. 2020)
        print(f"{name:<20} | Captures {capture_rate*100:5.1f}% of interested users | "
              f"False Positives: {false_pos:3d} -> Est. Annoyed: {annoyed_users:5.1f}")

    return res_lr, res_mlp, res_gace, avg_betas


# ---------------------------------------------------------------------------
# 4. Generate High-Res Charts for PowerPoint & Report
# ---------------------------------------------------------------------------
def generate_paper_and_sim_charts(res_lr, res_mlp, res_gace, out_dir="charts"):
    os.makedirs(out_dir, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#CCCCCC", "axes.linewidth": 0.8})

    # Chart 1: Paper Table 3 Benchmark Comparison
    methods = ["MLP", "DeepWalk", "GraphSAGE", "JODIE", "metapath2vec", "RGCN", "HAN", "MAGNN", "GACE (Ours)"]
    acc = [0.637, 0.681, 0.685, 0.688, 0.700, 0.721, 0.745, 0.767, 0.824]
    f1  = [0.616, 0.744, 0.767, 0.768, 0.776, 0.790, 0.803, 0.812, 0.860]
    auc = [0.655, 0.750, 0.757, 0.763, 0.788, 0.792, 0.834, 0.803, 0.875]

    x = np.arange(len(methods))
    w = 0.25
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    ax.bar(x - w, acc, w, label="Accuracy", color="#3B82F6")
    ax.bar(x,     f1,  w, label="F1 Score", color="#10B981")
    ax.bar(x + w, auc, w, label="AUC",      color="#F59E0B")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=22, ha="right", fontweight="bold")
    ax.set_ylim(0.50, 0.95)
    ax.set_ylabel("Score")
    ax.set_title("Benchmark Comparison on Facebook Dataset (666,188 Engagements)", fontweight="bold", pad=12)
    ax.legend(frameon=False, loc="upper left", ncol=3)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.annotate("+7.43% Acc\nvs. Best Baseline", xy=(8 - w, 0.824), xytext=(6.2, 0.89),
                arrowprops=dict(arrowstyle="->", color="#1E3A8A", lw=1.5),
                fontsize=9.5, fontweight="bold", color="#1E3A8A")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "paper_benchmark.png"), dpi=220)
    plt.close()

    # Chart 2: Cumulative Gains Chart (Paper Figure 6)
    reach = np.linspace(0, 1, 100)
    baseline = reach
    gace_gain = np.interp(reach, [0.0, 0.2, 0.4, 0.65, 0.8, 1.0], [0.0, 0.38, 0.65, 0.86, 0.95, 1.0])

    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    ax.plot(reach * 100, gace_gain * 100, color="#EA580C", lw=3, label="GACE Targeting Model")
    ax.plot(reach * 100, baseline * 100, color="#64748B", lw=2, linestyle="--", label="Random Outreach (Baseline)")
    ax.scatter([40], [65], color="#DC2626", s=80, zorder=5)
    ax.vlines(40, 0, 65, colors="#DC2626", linestyles="dotted", lw=1.5)
    ax.hlines(65, 0, 40, colors="#DC2626", linestyles="dotted", lw=1.5)
    ax.annotate("Point A: Reach 40% of users\n→ Capture 65% of interested users\n(Save 60% ad spend!)",
                xy=(40, 65), xytext=(45, 42),
                arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.5),
                fontsize=9.5, fontweight="bold", color="#991B1B",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF2F2", edgecolor="#FCA5A5"))
    ax.set_xlabel("Percentage of Users Reached (%)")
    ax.set_ylabel("Percentage of Interested Users Found (%)")
    ax.set_title("Business ROI: Cumulative Gains Chart (Targeted Marketing)", fontweight="bold")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(alpha=0.3, linestyle="--")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "cumulative_gains.png"), dpi=220)
    plt.close()

    # Chart 3: Attention Interpretability (Paper Figure 5)
    factors = ["Similar User\n(UPUP)", "Brand Loyalty\n(UPBP)", "Similar Brand\n(UPBBP)"]
    u1_weights = [0.185, 0.286, 0.529]
    u2_weights = [0.388, 0.439, 0.173]
    x = np.arange(len(factors))
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.bar(x - 0.18, u1_weights, 0.34, label="User 1 (Driven by Similar Brands)", color="#D97706")
    ax.bar(x + 0.18, u2_weights, 0.34, label="User 2 (Driven by Brand Loyalty & Peers)", color="#334155")
    for i, v in enumerate(u1_weights):
        ax.text(i - 0.18, v + 0.015, f"{v:.3f}", ha="center", fontsize=9.5, fontweight="bold", color="#B45309")
    for i, v in enumerate(u2_weights):
        ax.text(i + 0.18, v + 0.015, f"{v:.3f}", ha="center", fontsize=9.5, fontweight="bold", color="#1E293B")
    ax.set_xticks(x)
    ax.set_xticklabels(factors, fontweight="bold")
    ax.set_ylim(0, 0.65)
    ax.set_ylabel("Learned Attention Weight (β)")
    ax.set_title("Explainable AI: Why Different Users Engage with the Same Post", fontweight="bold")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "attention_weights.png"), dpi=220)
    plt.close()

    # Chart 4: Live Python Simulation Output
    metrics = ["Accuracy", "Precision", "Recall", "F1 Score", "AUC"]
    lr_vals = [res_lr["acc"], res_lr["prec"], res_lr["rec"], res_lr["f1"], res_lr["auc"]]
    mlp_vals = [res_mlp["acc"], res_mlp["prec"], res_mlp["rec"], res_mlp["f1"], res_mlp["auc"]]
    gace_vals = [res_gace["acc"], res_gace["prec"], res_gace["rec"], res_gace["f1"], res_gace["auc"]]

    x = np.arange(len(metrics))
    fig, ax = plt.subplots(figsize=(8.0, 4.3))
    ax.bar(x - 0.25, lr_vals,   0.24, label="Logistic Regression (Flat)", color="#94A3B8")
    ax.bar(x,        mlp_vals,  0.24, label="Traditional MLP (No Graph)", color="#60A5FA")
    ax.bar(x + 0.25, gace_vals, 0.24, label="GACE (Simulated GNN)",       color="#059669")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Python Simulation Results: Synthetic CBN (T1–T3 → Predict T4)", fontweight="bold")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "simulation_results.png"), dpi=220)
    plt.close()
    print(f"\nCharts saved to ./{out_dir}/")


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    res_lr, res_mlp, res_gace, _ = run_simulation()
    generate_paper_and_sim_charts(res_lr, res_mlp, res_gace, out_dir=os.path.join(base_dir, "charts"))
