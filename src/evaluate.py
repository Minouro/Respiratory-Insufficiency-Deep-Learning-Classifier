import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, ConfusionMatrixDisplay

from src.config import DEVICE, OUTPUTS_DIR
from src.dataset import WaveformDataset
from src.trainer import predict_concepts


def evaluate_cbm(model_g, model_f, wavs_te, C_te, y_te, test_name, batch_size=16):
    loader = DataLoader(WaveformDataset(wavs_te, C_te), batch_size=batch_size, shuffle=False)
    c_pred = predict_concepts(model_g, loader)

    model_f.eval()
    with torch.no_grad():
        c_pred_t = torch.tensor(c_pred, dtype=torch.float32, device=DEVICE)
        c_true_t = torch.tensor(C_te, dtype=torch.float32, device=DEVICE)

        y_sem = (torch.sigmoid(model_f(c_pred_t)).cpu().numpy().flatten() >= 0.5).astype(int)
        y_com = (torch.sigmoid(model_f(c_true_t)).cpu().numpy().flatten() >= 0.5).astype(int)

    f1_c = f1_score(C_te.flatten(), c_pred.astype(int).flatten(), average="macro")
    f1_sem = f1_score(y_te, y_sem, average="macro")
    f1_com = f1_score(y_te, y_com, average="macro")

    print(f"\n[{test_name}] n={len(y_te)} (Ctrl={sum(y_te==0)}, Pct={sum(y_te==1)})")
    print(f"  F1 Conceitos (Pausa/Locução) : {f1_c:.4f}")
    print(f"  F1 Diagnóstico SEM Interv.   : {f1_sem:.4f}")
    print(f"  F1 Diagnóstico COM Interv.   : {f1_com:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    labels = ["Controle (0)", "Paciente (1)"]

    ConfusionMatrixDisplay.from_predictions(y_te, y_sem, display_labels=labels, cmap="Blues", ax=axes[0])
    axes[0].set_title(f"{test_name}\nSEM Intervenção (F1={f1_sem:.3f})")

    ConfusionMatrixDisplay.from_predictions(y_te, y_com, display_labels=labels, cmap="Greens", ax=axes[1])
    axes[1].set_title(f"{test_name}\nCOM Intervenção (F1={f1_com:.3f})")

    plt.tight_layout()
    slug = test_name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    plt.savefig(OUTPUTS_DIR / f"cm_{slug}.png", dpi=300)
    plt.close(fig)

    return {
        "Teste": test_name,
        "F1_Conceitos": f1_c,
        "F1_Sem_Int": f1_sem,
        "F1_Com_Int": f1_com,
    }