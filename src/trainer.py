import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import f1_score
from tqdm.auto import tqdm

from src.config import DEVICE, CKPT_CNN14, CHECKPOINTS_DIR
from src.dataset import WaveformDataset
from src.models import PANNsCNN14, TaskMLP


def get_pos_weight(targets):
    neg = np.sum(targets == 0)
    pos = max(np.sum(targets == 1), 1)
    return torch.tensor([neg / pos], dtype=torch.float32, device=DEVICE)


def predict_concepts(model_g, loader):
    model_g.eval()
    preds = []
    with torch.no_grad():
        for bx, _ in loader:
            logits = model_g(bx.to(DEVICE))
            preds.append((torch.sigmoid(logits) >= 0.5).float().cpu().numpy())
    return np.vstack(preds)


def train_concept_model(wavs_tr, C_tr, wavs_val, C_val, epochs=30, batch_size=16, lr=1e-4):
    # Estágio 1: treina PANNs CNN14 para prever pausas/locuções g(x -> c).
    tr_loader = DataLoader(WaveformDataset(wavs_tr, C_tr), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(WaveformDataset(wavs_val, C_val), batch_size=batch_size, shuffle=False)

    model = PANNsCNN14(num_concepts=C_tr.shape[1], pretrained_path=CKPT_CNN14).to(DEVICE)
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    criterion = nn.BCEWithLogitsLoss(pos_weight=get_pos_weight(C_tr))

    best_f1 = -1.0
    save_path = CHECKPOINTS_DIR / "panns_g_best.pth"

    pbar = tqdm(range(epochs), desc="Estágio 1: PANNs g(x -> c)")
    for _ in pbar:
        model.train()
        for bx, bc in tr_loader:
            optimizer.zero_grad()
            loss = criterion(model(bx.to(DEVICE)), bc.to(DEVICE))
            loss.backward()
            optimizer.step()
        scheduler.step()

        val_preds = predict_concepts(model, val_loader).astype(int)
        val_f1 = f1_score(C_val.flatten(), val_preds.flatten(), average="macro")
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), save_path)

        pbar.set_postfix(val_f1=f"{val_f1:.4f}", best=f"{best_f1:.4f}")

    model.load_state_dict(torch.load(save_path, map_location=DEVICE, weights_only=True))
    return model


def train_task_model(C_tr, y_tr, C_val, y_val, epochs=30, batch_size=32, lr=5e-4):
    # Estágio 2: treina MLP-3 nas pausas/locuções reais f(c -> y).
    tr_ds = TensorDataset(
        torch.tensor(C_tr, dtype=torch.float32),
        torch.tensor(y_tr, dtype=torch.float32).unsqueeze(1),
    )
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)

    model = TaskMLP(num_concepts=C_tr.shape[1]).to(DEVICE)

    # CBM
    # "Network weights are optimized with Adam,
    # with beta parameters of 0.9 and 0.999".

    # PANNs
    # "an Adam [47] optimizer (...) is used for training."

    optimizer = optim.Adam(model.parameters(), lr=lr)

    # CBM
    # "which decays by a factor of 2 every 10 epochs."
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    # PANNs (Seção II-A2)
    # "A binary cross-entropy loss function $l$ is used to train a PANN"

    # CBM
    # "However, the binary cross-entropy loss used for each individual concept
    # prediction task is weighted by the ratio of class imbalance for that individual
    # concept (which is about 1: 9 on average) and normalized accordingly. This encourages
    # the model to learn to predict positive concept labels, which are more rare, instead
    # of mostly predicting negative labels."
    criterion = nn.BCEWithLogitsLoss(pos_weight=get_pos_weight(y_tr))

    C_val_t = torch.tensor(C_val, dtype=torch.float32, device=DEVICE)
    best_f1 = -1.0
    save_path = CHECKPOINTS_DIR / "mlp_f_best.pth"

    pbar = tqdm(range(epochs), desc="Estágio 2: MLP f(c -> y)")
    for _ in pbar:
        model.train()
        for bc, by in tr_loader:
            optimizer.zero_grad()
            loss = criterion(model(bc.to(DEVICE)), by.to(DEVICE))
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            probs = torch.sigmoid(model(C_val_t)).cpu().numpy().flatten()
            val_preds = (probs >= 0.5).astype(int)

        val_f1 = f1_score(y_val, val_preds, average="macro")
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), save_path)

        pbar.set_postfix(val_f1=f"{val_f1:.4f}", best=f"{best_f1:.4f}")

    model.load_state_dict(torch.load(save_path, map_location=DEVICE, weights_only=True))
    return model