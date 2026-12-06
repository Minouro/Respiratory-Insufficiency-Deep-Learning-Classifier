import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from tqdm.auto import tqdm
from textgrid import TextGrid

from src.config import TARGET_SAMPLES, NUM_PARTS
from src.audio_processing import preprocess_audio, extract_pause_vector


def normalize_id(filename):
    name = Path(str(filename).strip()).stem
    return name.replace(".v4gs", "").replace("%", "_").replace(" ", "_").upper()


def read_csv(path):
    df = pd.read_csv(path, sep=",")
    if len(df.columns) == 1:
        df = pd.read_csv(path, sep=";")
    return df


def index_files(folder, extension):
    folder = Path(folder)
    if not folder.exists():
        print(f"AVISO: pasta não encontrada: {folder}")
        return {}

    files = {}
    ext = extension.lower()
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.suffix.lower() == ext:
            files[normalize_id(path.name)] = str(path)
    return files


def find_match(key, mapping):
    if key in mapping:
        return mapping[key]
    candidates = [v for c, v in mapping.items() if c.startswith(key) or key.startswith(c)]
    if len(candidates) == 1:
        return candidates[0]
    return None


def load_or_extract_dataset(df, audio_dir, tg_dir, col_id, col_label, label_map, title, cache_path):
    cache_path = Path(cache_path)
    if cache_path.exists():
        print(f"[{title}] Carregando cache: {cache_path}")
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    print(f"[{title}] Processando áudios e TextGrids...")
    tg_files = index_files(tg_dir, ".textgrid")
    audio_files = index_files(audio_dir, ".wav")

    id_col = col_id if col_id in df.columns else "strFilename"
    csv_rows = {}
    for _, row in df.iterrows():
        if pd.notna(row.get(id_col)):
            csv_rows[normalize_id(row[id_col])] = row

    samples = []
    n_no_match = 0
    for key, tg_path in tg_files.items():
        row = find_match(key, csv_rows)
        wav_path = find_match(key, audio_files)
        if row is None or wav_path is None:
            n_no_match += 1
            continue

        label_str = str(row.get(col_label)).strip().upper()
        if label_str in label_map:
            split_val = str(row["split"]) if "split" in row and pd.notna(row["split"]) else "trainval"
            samples.append((key, tg_path, wav_path, label_map[label_str], split_val))

    waveforms, pauses_list, labels, ids, splits = [], [], [], [], []
    n_err = n_short = 0

    for key, tg_path, wav_path, label, split_val in tqdm(samples, desc=title):
        try:
            tg = TextGrid.fromFile(tg_path)
            speech_intervals = [
                iv for iv in tg.getFirst(tg[0].name)
                if iv.mark.strip().upper() not in ("X", "", "PAUSA")
            ]
            if not speech_intervals:
                n_short += 1
                continue

            st = speech_intervals[0].minTime
            et = speech_intervals[-1].maxTime
            if (et - st) < 0.2:
                n_short += 1
                continue

            wav = preprocess_audio(wav_path, st, et)
            if wav is None:
                n_short += 1
                continue

            waveforms.append(wav)
            pauses_list.append(extract_pause_vector(tg, st, et, NUM_PARTS))
            labels.append(label)
            ids.append(key)
            splits.append(split_val)
        except Exception as e:
            n_err += 1
            print(f"  [{title}] erro em {key}: {type(e).__name__}: {e}")
            continue

    data = {
        "waveforms": waveforms,
        "concepts": np.array(pauses_list, dtype=np.float32),
        "labels": np.array(labels, dtype=np.int64),
        "ids": ids,
        "splits": splits,
    }

    with open(cache_path, "wb") as f:
        pickle.dump(data, f)

    print(
        f"[{title}] {len(waveforms)} áudios válidos | sem correspondência: {n_no_match} | "
        f"curtos/sem fala: {n_short} | erros: {n_err}"
    )
    print(f"[{title}] Cache salvo em {cache_path}\n")
    return data


class WaveformDataset(Dataset):

    def __init__(self, waveforms, concepts, target_len=TARGET_SAMPLES, augment=False):
        self.waveforms = waveforms
        self.concepts = concepts
        self.target_len = target_len
        self.augment = augment

    def __len__(self):
        return len(self.waveforms)

    def _augment(self, wav):
        if np.random.rand() < 0.5:
            gain_db = np.random.uniform(-6, 6)
            wav = wav * (10 ** (gain_db / 20))
        if np.random.rand() < 0.5:
            snr_db = np.random.uniform(15, 40)
            power = np.mean(wav ** 2) + 1e-12
            noise_power = power / (10 ** (snr_db / 10))
            wav = wav + np.random.randn(len(wav)).astype(np.float32) * np.sqrt(noise_power)
        return np.clip(wav, -1.0, 1.0).astype(np.float32)

    def __getitem__(self, idx):
        wav = self.waveforms[idx]
        length = len(wav)
        if self.augment:
            wav = self._augment(wav)
        return (
            torch.tensor(wav, dtype=torch.float32),
            torch.tensor(self.concepts[idx], dtype=torch.float32),
            torch.tensor(length, dtype=torch.long),
        )


def pad_collate(batch):
    wavs, concepts, lengths = zip(*batch)
    max_len = max(int(max(lengths)), 1024)
    padded = torch.zeros(len(wavs), max_len)
    for i, w in enumerate(wavs):
        padded[i, : len(w)] = w
    return padded, torch.stack(concepts), torch.stack(lengths)


def filter_asma_scenario(waveforms, concepts, labels, scenario):
    # (0=CTRL, 1=ASMA, 2=IR).
    if scenario == "SEM_ASMA":
        mask = np.isin(labels, [0, 2])
        y_bin = (labels[mask] == 2).astype(np.int64)
    elif scenario == "ASMA_PACIENTE":
        mask = np.isin(labels, [0, 1, 2])
        y_bin = np.isin(labels[mask], [1, 2]).astype(np.int64)
    elif scenario == "ASMA_CONTROLE":
        mask = np.isin(labels, [0, 1, 2])
        y_bin = (labels[mask] == 2).astype(np.int64)
    else:
        raise ValueError(f"Cenário inválido: {scenario}")

    selected_wavs = [w for w, keep in zip(waveforms, mask) if keep]
    return selected_wavs, concepts[mask], y_bin