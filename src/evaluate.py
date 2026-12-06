import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, ConfusionMatrixDisplay, confusion_matrix

from src import config
from src.config import DEVICE, OUTPUTS_DIR
from src.trainer import predict_concept_probs, make_loader, macro_f1_flat


@torch.no_grad()
def f_predict(model_f, C):
    model_f.eval()
    c_t = torch.tensor(C, dtype=torch.float32, device=DEVICE)
    probs = torch.sigmoid(model_f(c_t)).cpu().numpy().flatten()
    return (probs >= 0.5).astype(int)


def predict_binary_concepts(model_g, wavs, C, threshold, batch_size=16):
    loader = make_loader(wavs, C, batch_size)
    probs = predict_concept_probs(model_g, loader)
    return (probs >= threshold).astype(np.float32)


def _intervene(C_pred, C_true, groups):
    out = C_pred.copy()
    for g in groups:
        sl = slice(g * config.INTERVENTION_GROUP_SIZE, (g + 1) * config.INTERVENTION_GROUP_SIZE)
        out[:, sl] = C_true[:, sl]
    return out


def rank_intervention_groups(model_f, C_pred_val, C_true_val, y_val):
    n_groups = C_pred_val.shape[1] // config.INTERVENTION_GROUP_SIZE
    gains = []
    for g in range(n_groups):
        y_hat = f_predict(model_f, _intervene(C_pred_val, C_true_val, [g]))
        gains.append(f1_score(y_val, y_hat, average="macro", zero_division=0))
    return list(np.argsort(gains)[::-1])


def intervention_curve(model_f, C_pred, C_true, y_true, order):
    curve = []
    for k in range(len(order) + 1):
        y_hat = f_predict(model_f, _intervene(C_pred, C_true, order[:k]))
        curve.append(f1_score(y_true, y_hat, average="macro", zero_division=0))
    return curve


def evaluate_cbm(model_g, model_f, wavs_te, C_te, y_te, test_name, threshold,
                 order, batch_size=16, plot=True, tag="seed"):
    C_pred = predict_binary_concepts(model_g, wavs_te, C_te, threshold, batch_size)

    y_sem = f_predict(model_f, C_pred)   # sem intervenção (uso real)
    y_com = f_predict(model_f, C_te)     # intervenção total (pausas reais)

    f1_c = macro_f1_flat(C_te, C_pred)
    f1_pausa = f1_score(C_te.astype(int).flatten(), C_pred.astype(int).flatten(),
                        pos_label=1, zero_division=0)
    f1_sem = f1_score(y_te, y_sem, average="macro", zero_division=0)
    f1_com = f1_score(y_te, y_com, average="macro", zero_division=0)

    tn, fp, fn, tp = confusion_matrix(y_te, y_sem, labels=[0, 1]).ravel()
    sens = tp / max(tp + fn, 1)
    espec = tn / max(tn + fp, 1)

    curve = intervention_curve(model_f, C_pred, C_te, y_te, order)

    print(f"\n[{test_name}] n={len(y_te)} (Ctrl={int((y_te == 0).sum())}, Pct={int((y_te == 1).sum())})")
    print(f"  F1 Conceitos (macro)         : {f1_c:.4f}  | F1 classe Pausa: {f1_pausa:.4f}")
    print(f"  F1 Diagnóstico SEM Interv.   : {f1_sem:.4f}  (sens={sens:.3f}, espec={espec:.3f})")
    print(f"  F1 Diagnóstico COM Interv.   : {f1_com:.4f}")

    if plot:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
        labels = ["Controle (0)", "Paciente (1)"]
        ConfusionMatrixDisplay.from_predictions(y_te, y_sem, display_labels=labels, cmap="Blues", ax=axes[0])
        axes[0].set_title(f"{test_name}\nSEM Intervenção (F1={f1_sem:.3f})")
        ConfusionMatrixDisplay.from_predictions(y_te, y_com, display_labels=labels, cmap="Greens", ax=axes[1])
        axes[1].set_title(f"{test_name}\nCOM Intervenção (F1={f1_com:.3f})")
        plt.tight_layout()
        slug = test_name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        plt.savefig(OUTPUTS_DIR / f"cm_{slug}_{tag}.png", dpi=300)
        plt.close(fig)

    result = {
        "Teste": test_name,
        "n": len(y_te),
        "F1_Conceitos": f1_c,
        "F1_Pausa": f1_pausa,
        "F1_Sem_Int": f1_sem,
        "Sensibilidade": sens,
        "Especificidade": espec,
        "F1_Com_Int": f1_com,
    }
    return result, curve