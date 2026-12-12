"""PyTorch Yapay Sinir Ağı (ANN): 5 Tohumlu Mimari Ablasyonu, 1-SE Kuralı ve Optimizasyon."""

from __future__ import annotations

from dataclasses import dataclass
import copy
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.base import BaseEstimator, RegressorMixin
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import PLOTS_DIR, RANDOM_STATE, TABLES_DIR
from src.metrics import compute_regression_metrics
from src.preprocessing import PreprocessedData

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

ANN_SEEDS: list[int] = [42, 101, 202, 303, 404]


def _set_torch_seed(seed: int) -> None:
    """PyTorch, NumPy ve Python rastgelelik kaynaklarını deterministik sabitler."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def _get_activation(name: str) -> nn.Module:
    return {"ReLU": nn.ReLU(), "GELU": nn.GELU(), "SiLU": nn.SiLU()}[name]


class TabularMLP(nn.Module):
    """LayerNorm destekli çok katmanlı algılayıcı (MLP) regresyon ağı."""

    def __init__(
        self,
        in_features: int,
        hidden_dims: list[int],
        activation: str = "ReLU",
        dropout: float = 0.05,
        use_layernorm: bool = True,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev_dim = in_features
        for h in hidden_dims:
            layers.append(nn.Linear(prev_dim, h))
            if use_layernorm:
                layers.append(nn.LayerNorm(h))
            layers.append(_get_activation(activation))
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            prev_dim = h
        layers.append(nn.Linear(prev_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class PyTorchANNWrapper(BaseEstimator, RegressorMixin):
    """Sklearn ve SHAP uyumlu tahmin arayüzü sarmalayıcısı."""

    def __init__(self, model: TabularMLP | None = None) -> None:
        self.model = model
        if self.model is not None:
            self.model.eval()

    def fit(self, X: pd.DataFrame | np.ndarray, y: np.ndarray | None = None) -> "PyTorchANNWrapper":
        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        assert self.model is not None
        arr = (
            X.to_numpy(dtype=np.float32).copy()
            if isinstance(X, pd.DataFrame)
            else np.asarray(X, dtype=np.float32).copy()
        )
        with torch.no_grad():
            preds = self.model(torch.from_numpy(arr)).numpy()
        return preds.astype(float)


@dataclass
class ANNOptimizationResult:
    """5 tohumlu ANN 1-SE ablasyonu ve final optimizasyon sonuçları."""

    best_wrapper: PyTorchANNWrapper
    best_model: TabularMLP
    best_config: dict
    arch_ablation_df: pd.DataFrame
    hp_ablation_df: pd.DataFrame
    final_5seed_df: pd.DataFrame
    best_history: dict
    metrics_rows: list[dict]
    test_pred_seed42: np.ndarray
    test_pred_5seed_mean: np.ndarray


def _train_single_ann(
    pp: PreprocessedData,
    hidden_dims: list[int],
    seed: int = RANDOM_STATE,
    activation: str = "ReLU",
    dropout: float = 0.05,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-4,
    max_epochs: int = 160,
    patience: int = 20,
    batch_size: int = 128,
) -> tuple[TabularMLP, dict]:
    """Tek bir ANN konfigürasyonunu verilen tohumla Early Stopping kullanarak eğitir."""
    _set_torch_seed(seed)

    X_tr = torch.tensor(pp.X_train.to_numpy(dtype=np.float32).copy())
    y_tr = torch.tensor(pp.y_train.astype(np.float32).copy())
    X_va = torch.tensor(pp.X_val.to_numpy(dtype=np.float32).copy())
    y_va = torch.tensor(pp.y_val.astype(np.float32).copy())

    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=batch_size, shuffle=True, generator=gen)
    model = TabularMLP(
        in_features=pp.X_train.shape[1],
        hidden_dims=hidden_dims,
        activation=activation,
        dropout=dropout,
        use_layernorm=True,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=8)
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    wait = 0
    train_rmse_hist: list[float] = []
    val_rmse_hist: list[float] = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            tr_loss = float(criterion(model(X_tr), y_tr).item())
            va_loss = float(criterion(model(X_va), y_va).item())

        train_rmse_hist.append(float(np.sqrt(tr_loss)))
        val_rmse_hist.append(float(np.sqrt(va_loss)))
        scheduler.step(va_loss)

        if va_loss < best_val_loss - 1e-6:
            best_val_loss = va_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, {
        "n_params": sum(p.numel() for p in model.parameters()),
        "best_epoch": best_epoch,
        "train_rmse_hist": train_rmse_hist,
        "val_rmse_hist": val_rmse_hist,
    }


def run_ann_optimization(pp: PreprocessedData) -> ANNOptimizationResult:
    """5 tohumlu mimari ablasyonu (1-SE kuralı), hiperparametre taraması ve 5 tohumlu final eğitim."""
    n_feat = pp.X_train.shape[1]

    architectures = [
        ("S1_Tek_[8]", [8]),
        ("S2_Tek_[16]", [16]),
        ("S3_Tek_[32]", [32]),
        ("S4_Tek_[64]", [64]),
        ("S5_Tek_[128]", [128]),
        ("S6_Tek_[256]", [256]),
        ("D2_IkiKat_[32,16]", [32, 16]),
        ("D2_IkiKat_[64,32]", [64, 32]),
        ("D2_IkiKat_[128,64]", [128, 64]),
        ("D3_UcKat_[64,32,16]", [64, 32, 16]),
        ("D3_UcKat_[128,64,32]", [128, 64, 32]),
    ]

    arch_records = []
    for name, dims in architectures:
        tr_rmses, va_rmses, va_r2s, epochs = [], [], [], []
        n_params = 0
        for s in ANN_SEEDS:
            mdl, hist = _train_single_ann(pp, hidden_dims=dims, seed=s)
            n_params = hist["n_params"]
            epochs.append(hist["best_epoch"])
            w = PyTorchANNWrapper(mdl)
            tr_rmses.append(compute_regression_metrics(pp.y_train, w.predict(pp.X_train), n_feat)["RMSE"])
            vm = compute_regression_metrics(pp.y_val, w.predict(pp.X_val), n_feat)
            va_rmses.append(vm["RMSE"])
            va_r2s.append(vm["R2"])

        va_mean = float(np.mean(va_rmses))
        va_std = float(np.std(va_rmses, ddof=1))
        va_se = va_std / np.sqrt(len(ANN_SEEDS))
        arch_records.append({
            "Mimari": name,
            "Katmanlar": str(dims),
            "Toplam_Noron": sum(dims),
            "Parametre_Sayisi": n_params,
            "Ort_Best_Epoch": round(float(np.mean(epochs)), 1),
            "Train_RMSE_Mean": round(float(np.mean(tr_rmses)), 4),
            "Val_RMSE_Mean": round(va_mean, 4),
            "Val_RMSE_Std": round(va_std, 4),
            "Val_RMSE_SE": round(va_se, 4),
            "Val_R2_Mean": round(float(np.mean(va_r2s)), 4),
        })

    arch_df = pd.DataFrame(arch_records)
    # 1-SE Kuralı: en düşük Val_RMSE_Mean + onun 1 SE'si içindeki EN AZ parametreli mimari
    best_idx = int(arch_df["Val_RMSE_Mean"].idxmin())
    se_threshold = float(arch_df.loc[best_idx, "Val_RMSE_Mean"] + arch_df.loc[best_idx, "Val_RMSE_SE"])
    eligible = arch_df[arch_df["Val_RMSE_Mean"] <= se_threshold]
    chosen_row = eligible.sort_values("Parametre_Sayisi").iloc[0]
    chosen_arch_name = str(chosen_row["Mimari"])
    chosen_dims = eval(str(chosen_row["Katmanlar"]))  # noqa: S307
    arch_df["Secildi_1SE"] = arch_df["Mimari"] == chosen_arch_name
    arch_df.to_csv(TABLES_DIR / "ann_architecture_ablation.csv", index=False)

    # Aşama 2: Seçilen mimari üzerinde Aktivasyon, Dropout, LR ve Weight Decay ablasyonu (3 tohum)
    hp_seeds = [42, 101, 202]
    hp_grid = [
        ("ReLU", 0.0, 1.5e-3, 1e-5),
        ("ReLU", 0.05, 1.5e-3, 1e-4),
        ("ReLU", 0.1, 1.5e-3, 1e-3),
        ("GELU", 0.05, 1.5e-3, 1e-4),
        ("GELU", 0.1, 3.0e-3, 1e-3),
        ("SiLU", 0.05, 1.5e-3, 1e-4),
        ("SiLU", 0.1, 3.0e-3, 1e-3),
        ("SiLU", 0.2, 1.0e-3, 1e-2),
        ("SiLU", 0.2, 1.5e-3, 0.03),
        ("ReLU", 0.1, 1.5e-3, 0.03),
    ]

    hp_records = []
    for act, drop, lr, wd in hp_grid:
        tr_rmses, va_rmses, va_r2s, epochs = [], [], [], []
        for s in hp_seeds:
            mdl, hist = _train_single_ann(
                pp, hidden_dims=chosen_dims, seed=s, activation=act, dropout=drop, lr=lr, weight_decay=wd
            )
            w = PyTorchANNWrapper(mdl)
            tr_rmses.append(compute_regression_metrics(pp.y_train, w.predict(pp.X_train), n_feat)["RMSE"])
            vm = compute_regression_metrics(pp.y_val, w.predict(pp.X_val), n_feat)
            va_rmses.append(vm["RMSE"])
            va_r2s.append(vm["R2"])
            epochs.append(hist["best_epoch"])

        hp_records.append({
            "Mimari": chosen_arch_name,
            "Aktivasyon": act,
            "Dropout": drop,
            "LR": lr,
            "Weight_Decay": wd,
            "Ort_Best_Epoch": round(float(np.mean(epochs)), 1),
            "Train_RMSE_Mean": round(float(np.mean(tr_rmses)), 4),
            "Val_RMSE_Mean": round(float(np.mean(va_rmses)), 4),
            "Val_RMSE_Std": round(float(np.std(va_rmses, ddof=1)), 4),
            "Val_R2_Mean": round(float(np.mean(va_r2s)), 4),
        })

    hp_df = pd.DataFrame(hp_records).sort_values("Val_RMSE_Mean").reset_index(drop=True)
    # Beraberlik kuralı: en iyi iki aday arasında fark < 1e-4 ise daha yüksek düzenlileştirmeli (wd + dropout) olanı seç
    hp_selection_reason = "En dusuk 3-tohum ortalama Val_RMSE secildi."
    chosen_hp_idx = 0
    if len(hp_df) >= 2:
        diff_top2 = float(hp_df.loc[1, "Val_RMSE_Mean"] - hp_df.loc[0, "Val_RMSE_Mean"])
        if diff_top2 < 1e-4:
            reg0 = float(hp_df.loc[0, "Weight_Decay"]) + float(hp_df.loc[0, "Dropout"])
            reg1 = float(hp_df.loc[1, "Weight_Decay"]) + float(hp_df.loc[1, "Dropout"])
            if reg1 > reg0:
                chosen_hp_idx = 1
                hp_selection_reason = (
                    f"Ilk iki aday arasi fark ({diff_top2:.6f} < 1e-4) oldugundan daha yuksek "
                    f"duzenlilestirmeli (wd={hp_df.loc[1, 'Weight_Decay']}, dropout={hp_df.loc[1, 'Dropout']}) aday secildi."
                )
            else:
                hp_selection_reason = (
                    f"Ilk iki aday arasi fark ({diff_top2:.6f} < 1e-4); ilk aday zaten daha yuksek "
                    f"veya esit duzenlilestirmeye sahip oldugundan korundu."
                )

    hp_df["Secildi"] = False
    hp_df.loc[chosen_hp_idx, "Secildi"] = True
    hp_df["Secim_Gerekcesi"] = hp_selection_reason
    hp_df.to_csv(TABLES_DIR / "ann_hyperparam_ablation.csv", index=False)

    chosen_hp_row = hp_df.loc[chosen_hp_idx]
    act = str(chosen_hp_row["Aktivasyon"])
    drop = float(chosen_hp_row["Dropout"])
    lr = float(chosen_hp_row["LR"])
    wd = float(chosen_hp_row["Weight_Decay"])

    # Aşama 3: Final konfigürasyonu 5 tohumla eğitip her tohum için Train/Val/Test metriklerini hesapla
    seed_rows = []
    rep_model: TabularMLP | None = None
    rep_hist: dict = {}
    all_seed_test_preds: list[np.ndarray] = []

    for s in ANN_SEEDS:
        mdl, hist = _train_single_ann(
            pp, hidden_dims=chosen_dims, seed=s, activation=act, dropout=drop, lr=lr, weight_decay=wd
        )
        w = PyTorchANNWrapper(mdl)
        tr_m = compute_regression_metrics(pp.y_train, w.predict(pp.X_train), n_feat)
        va_m = compute_regression_metrics(pp.y_val, w.predict(pp.X_val), n_feat)
        te_pred = w.predict(pp.X_test)
        te_m = compute_regression_metrics(pp.y_test, te_pred, n_feat)
        all_seed_test_preds.append(te_pred)

        seed_rows.append({
            "Seed": s,
            "Best_Epoch": hist["best_epoch"],
            "Train_RMSE": round(tr_m["RMSE"], 4),
            "Train_MAE": round(tr_m["MAE"], 4),
            "Train_MAPE_pct": round(tr_m["MAPE_pct"], 4),
            "Train_R2": round(tr_m["R2"], 4),
            "Train_Adjusted_R2": round(tr_m["Adjusted_R2"], 4),
            "Val_RMSE": round(va_m["RMSE"], 4),
            "Val_MAE": round(va_m["MAE"], 4),
            "Val_MAPE_pct": round(va_m["MAPE_pct"], 4),
            "Val_R2": round(va_m["R2"], 4),
            "Val_Adjusted_R2": round(va_m["Adjusted_R2"], 4),
            "RMSE": round(te_m["RMSE"], 4),
            "MAE": round(te_m["MAE"], 4),
            "MAPE_pct": round(te_m["MAPE_pct"], 4),
            "R2": round(te_m["R2"], 4),
            "Adjusted_R2": round(te_m["Adjusted_R2"], 4),
        })
        if s == RANDOM_STATE:
            rep_model = mdl
            rep_hist = hist

    assert rep_model is not None
    final_5seed_df = pd.DataFrame(seed_rows)
    final_5seed_df.to_csv(TABLES_DIR / "ann_final_5seed.csv", index=False)

    rep_wrapper = PyTorchANNWrapper(rep_model)
    test_pred_seed42 = rep_wrapper.predict(pp.X_test)
    test_pred_5seed_mean = np.mean(np.vstack(all_seed_test_preds), axis=0)

    metrics_rows = []
    for split_name, X_s, y_s, prefix in [
        ("Train", pp.X_train, pp.y_train, "Train_"),
        ("Validation", pp.X_val, pp.y_val, "Val_"),
        ("Test", pp.X_test, pp.y_test, ""),
    ]:
        m42 = compute_regression_metrics(y_s, rep_wrapper.predict(X_s), n_feat)
        metrics_rows.append({
            "Model": "PyTorch_ANN_Opt_seed42",
            "Split": split_name,
            **m42,
            "RMSE_Std": float("nan"),
            "MAE_Std": float("nan"),
            "MAPE_Std": float("nan"),
            "R2_Std": float("nan"),
            "Adjusted_R2_Std": float("nan"),
        })
        metrics_rows.append({
            "Model": "PyTorch_ANN_Opt_5seed_Ort",
            "Split": split_name,
            "RMSE": float(final_5seed_df[f"{prefix}RMSE"].mean()),
            "MAE": float(final_5seed_df[f"{prefix}MAE"].mean()),
            "MAPE_pct": float(final_5seed_df[f"{prefix}MAPE_pct"].mean()),
            "R2": float(final_5seed_df[f"{prefix}R2"].mean()),
            "Adjusted_R2": float(final_5seed_df[f"{prefix}Adjusted_R2"].mean()),
            "RMSE_Std": float(final_5seed_df[f"{prefix}RMSE"].std(ddof=1)),
            "MAE_Std": float(final_5seed_df[f"{prefix}MAE"].std(ddof=1)),
            "MAPE_Std": float(final_5seed_df[f"{prefix}MAPE_pct"].std(ddof=1)),
            "R2_Std": float(final_5seed_df[f"{prefix}R2"].std(ddof=1)),
            "Adjusted_R2_Std": float(final_5seed_df[f"{prefix}Adjusted_R2"].std(ddof=1)),
        })

    best_cfg = {
        "architecture_name": chosen_arch_name,
        "hidden_dims": chosen_dims,
        "total_neurons": sum(chosen_dims),
        "n_params": int(chosen_row["Parametre_Sayisi"]),
        "selection_rule": "1-SE",
        "activation": act,
        "dropout": drop,
        "lr": lr,
        "weight_decay": wd,
        "hp_selection_reason": hp_selection_reason,
        "test_rmse_5seed_mean": round(float(final_5seed_df["RMSE"].mean()), 4),
        "test_rmse_5seed_std": round(float(final_5seed_df["RMSE"].std(ddof=1)), 4),
        "test_r2_5seed_mean": round(float(final_5seed_df["R2"].mean()), 4),
        "test_r2_5seed_std": round(float(final_5seed_df["R2"].std(ddof=1)), 4),
    }

    _plot_ann_ablation(arch_df, se_threshold, rep_hist, best_cfg)

    return ANNOptimizationResult(
        best_wrapper=rep_wrapper,
        best_model=rep_model,
        best_config=best_cfg,
        arch_ablation_df=arch_df,
        hp_ablation_df=hp_df,
        final_5seed_df=final_5seed_df,
        best_history=rep_hist,
        metrics_rows=metrics_rows,
        test_pred_seed42=test_pred_seed42,
        test_pred_5seed_mean=test_pred_5seed_mean,
    )


def _plot_ann_ablation(arch_df: pd.DataFrame, se_threshold: float, best_hist: dict, best_cfg: dict) -> None:
    """5 tohumlu 1-SE mimari ablasyonu ve yakınsama eğrisini çizer."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.8))

    x = np.arange(len(arch_df))
    axes[0].errorbar(
        x, arch_df["Val_RMSE_Mean"], yerr=arch_df["Val_RMSE_Std"],
        fmt="-s", capsize=4, linewidth=1.8, label="Val RMSE (5 Tohum Ort ± Std)",
    )
    axes[0].plot(x, arch_df["Train_RMSE_Mean"], "-o", linewidth=1.5, label="Train RMSE (5 Tohum Ort)")
    axes[0].axhline(se_threshold, color="green", linestyle=":", linewidth=1.4, label=f"1-SE Eşiği ({se_threshold:.4f})")
    sel_idx = int(arch_df.index[arch_df["Secildi_1SE"]].tolist()[0])
    axes[0].axvline(sel_idx, color="red", linestyle="--", label=f"1-SE Seçilen: {best_cfg['hidden_dims']}")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"{r['Katmanlar']}\n({r['Parametre_Sayisi']}p)" for _, r in arch_df.iterrows()], rotation=30, ha="right", fontsize=8)
    axes[0].set_title("5 Tohumlu YSA Mimari Ablasyonu ve 1-SE Kuralı", fontweight="bold")
    axes[0].set_ylabel("RMSE [mg/m³]")
    axes[0].legend(fontsize=8)

    epochs = np.arange(1, len(best_hist["train_rmse_hist"]) + 1)
    axes[1].plot(epochs, best_hist["train_rmse_hist"], label="Train RMSE", linewidth=1.8)
    axes[1].plot(epochs, best_hist["val_rmse_hist"], label="Validation RMSE", linewidth=1.8)
    axes[1].axvline(best_cfg["n_params"] * 0 + best_hist["best_epoch"], color="red", linestyle="--", label=f"Best Epoch={best_hist['best_epoch']}")
    axes[1].set_title(f"Final YSA Yakınsama: {best_cfg['hidden_dims']} | {best_cfg['activation']} | wd={best_cfg['weight_decay']}", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("RMSE [mg/m³]")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "07_ann_neuron_ablation.png", dpi=180, bbox_inches="tight")
    plt.close()
