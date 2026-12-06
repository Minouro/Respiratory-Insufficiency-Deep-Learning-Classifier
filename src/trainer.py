import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import f1_score
from tqdm.auto import tqdm

from src import config
from src.config import DEVICE, CKPT_CNN14, CHECKPOINTS_DIR
from src.dataset import WaveformDataset, pad_collate
from src.models import PANNsCNN14, TaskMLP


def get_scalar_pos_weight(targets):
    neg = np.sum(targets == 0)
    pos = max(np.sum(targets == 1), 1)
    return torch.tensor([neg / pos], dtype=torch.float32, device=DEVICE)


def get_concept_pos_weight(C):
    pos = np.maximum(C.sum(axis=0), 1.0)
    neg = np.maximum(C.shape[0] - C.sum(axis=0), 1.0)
    w = (neg / pos) ** config.CONCEPT_POS_WEIGHT_POWER
    w = np.clip(w, 1.0, config.POS_WEIGHT_MAX)
    return torch.tensor(w, dtype=torch.float32, device=DEVICE)


def macro_f1_flat(C_true, C_pred):
    return f1_score(C_true.astype(int).flatten(), C_pred.astype(int).flatten(),
                    average="macro", zero_division=0)


@torch.no_grad()
def predict_concept_probs(model_g, loader):
    model_g.eval()
    probs = []
    for bx, _, bl in loader:
        logits = model_g(bx.to(DEVICE), bl.to(DEVICE))
        probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.vstack(probs)


def make_loader(wavs, C, batch_size, shuffle=False, augment=False):
    return DataLoader(WaveformDataset(wavs, C, augment=augment),
                      batch_size=batch_size, shuffle=shuffle, collate_fn=pad_collate)


def tune_threshold(C_true, probs):
    best_t, best_f1 = config.CONCEPT_THRESHOLD, -1.0
    for t in config.THRESHOLD_GRID:
        f1 = macro_f1_flat(C_true, probs >= t)
        if f1 > best_f1:
            best_t, best_f1 = t, f1
    return best_t, best_f1


def train_concept_model(wavs_tr, C_tr, wavs_val, C_val, epochs=30, batch_size=16,
                        lr=1e-4, patience=8, tag="seed"):

    tr_loader = make_loader(wavs_tr, C_tr, batch_size, shuffle=True, augment=True)
    val_loader = make_loader(wavs_val, C_val, batch_size)

    model = PANNsCNN14(num_concepts=C_tr.shape[1], pretrained_path=CKPT_CNN14,
                       freeze_bn=config.FREEZE_BN_G,
                       freeze_blocks=config.FREEZE_EARLY_BLOCKS).to(DEVICE)

    optimizer = optim.Adam([
        {"params": model.backbone_parameters(), "lr": lr * config.BACKBONE_LR_FACTOR},
        {"params": model.head_parameters(), "lr": lr},
    ])
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    criterion = nn.BCEWithLogitsLoss(pos_weight=get_concept_pos_weight(C_tr))

    best_f1, best_thr, bad_epochs = -1.0, config.CONCEPT_THRESHOLD, 0
    save_path = CHECKPOINTS_DIR / f"panns_g_best_{tag}.pth"

    pbar = tqdm(range(epochs), desc=f"Estágio 1 [{tag}]: PANNs g(x -> c)")
    for _ in pbar:
        model.train()
        for bx, bc, bl in tr_loader:
            optimizer.zero_grad()
            loss = criterion(model(bx.to(DEVICE), bl.to(DEVICE)), bc.to(DEVICE))
            loss.backward()
            optimizer.step()
        scheduler.step()

        probs = predict_concept_probs(model, val_loader)
        thr, val_f1 = tune_threshold(C_val, probs)
        if val_f1 > best_f1:
            best_f1, best_thr, bad_epochs = val_f1, thr, 0
            torch.save(model.state_dict(), save_path)
        else:
            bad_epochs += 1

        pbar.set_postfix(val_f1=f"{val_f1:.4f}", best=f"{best_f1:.4f}", thr=f"{best_thr:.2f}")
        if bad_epochs >= patience:
            break

    model.load_state_dict(torch.load(save_path, map_location=DEVICE, weights_only=True))
    return model, best_thr


def train_task_model(C_tr, y_tr, C_val_true, y_val, C_val_pred=None,
                     epochs=60, batch_size=32, lr=5e-4, patience=15, tag="seed"):

    tr_ds = TensorDataset(
        torch.tensor(C_tr, dtype=torch.float32),
        torch.tensor(y_tr, dtype=torch.float32).unsqueeze(1),
    )
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)

    model = TaskMLP(num_concepts=C_tr.shape[1]).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    criterion = nn.BCEWithLogitsLoss(pos_weight=get_scalar_pos_weight(y_tr))

    C_sel = C_val_pred if C_val_pred is not None else C_val_true
    C_sel_t = torch.tensor(C_sel, dtype=torch.float32, device=DEVICE)

    best_f1, bad_epochs = -1.0, 0
    save_path = CHECKPOINTS_DIR / f"mlp_f_best_{tag}.pth"

    pbar = tqdm(range(epochs), desc=f"Estágio 2 [{tag}]: MLP f(c -> y)")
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
            probs = torch.sigmoid(model(C_sel_t)).cpu().numpy().flatten()
        val_f1 = f1_score(y_val, (probs >= 0.5).astype(int), average="macro", zero_division=0)

        if val_f1 > best_f1:
            best_f1, bad_epochs = val_f1, 0
            torch.save(model.state_dict(), save_path)
        else:
            bad_epochs += 1

        pbar.set_postfix(val_f1=f"{val_f1:.4f}", best=f"{best_f1:.4f}")
        if bad_epochs >= patience:
            break

    model.load_state_dict(torch.load(save_path, map_location=DEVICE, weights_only=True))
    return model