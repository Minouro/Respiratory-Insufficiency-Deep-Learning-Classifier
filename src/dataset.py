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
    # Mapeia ID normalizado -> caminho completo para todos os arquivos com a extensão.
    folder = Path(folder)
    if not folder.exists():
        return {}

    files = {}
    ext = extension.lower()
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.suffix.lower() == ext:
            files[normalize_id(path.name)] = str(path)
    return files


def find_match(key, mapping):
    # Busca exata por ID; se não achar, tenta correspondência por prefixo.
    if key in mapping:
        return mapping[key]
    for candidate, value in mapping.items():
        if candidate.startswith(key) or key.startswith(candidate):
            return value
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
    for key, tg_path in tg_files.items():
        row = find_match(key, csv_rows)
        wav_path = find_match(key, audio_files)
        if row is None or wav_path is None:
            continue

        label_str = str(row.get(col_label)).strip().upper()
        if label_str in label_map:
            samples.append((tg_path, wav_path, label_map[label_str]))

    waveforms, pauses_list, labels = [], [], []

    for tg_path, wav_path, label in tqdm(samples, desc=title):
        try:
            tg = TextGrid.fromFile(tg_path)
            speech_intervals = [
                iv for iv in tg.getFirst(tg[0].name)
                if iv.mark.strip().upper() not in ("X", "", "PAUSA")
            ]
            if not speech_intervals:
                continue

            st = speech_intervals[0].minTime
            et = speech_intervals[-1].maxTime
            if (et - st) < 0.2:
                continue

            wav = preprocess_audio(wav_path, st, et)
            if wav is None:
                continue

            waveforms.append(wav)
            pauses_list.append(extract_pause_vector(tg, st, et, NUM_PARTS))
            labels.append(label)
        except Exception:
            continue

    data = {
        "waveforms": waveforms,
        "concepts": np.array(pauses_list, dtype=np.float32),
        "labels": np.array(labels, dtype=np.int64),
    }

    with open(cache_path, "wb") as f:
        pickle.dump(data, f)

    print(f"[{title}] Cache salvo em {cache_path} ({len(waveforms)} áudios)\n")
    return data


class WaveformDataset(Dataset):
    # Padroniza cada áudio para 10 segundos (320.000 amostras a 32 kHz).

    def __init__(self, waveforms, concepts, target_len=TARGET_SAMPLES):
        # "We pad the audio clips to 10 seconds with
        # silence if they are shorter than 10 seconds."
        self.waveforms = waveforms
        self.concepts = concepts
        self.target_len = target_len

    def __len__(self):
        return len(self.waveforms)

    def __getitem__(self, idx):
        wav = self.waveforms[idx]
        if len(wav) < self.target_len:
            wav = np.pad(wav, (0, self.target_len - len(wav)), mode="constant")
        else:
            wav = wav[: self.target_len]

        return torch.tensor(wav, dtype=torch.float32), torch.tensor(self.concepts[idx], dtype=torch.float32)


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