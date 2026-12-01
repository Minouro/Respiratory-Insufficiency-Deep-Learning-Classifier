import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src import config
from src.dataset import read_csv, load_or_extract_dataset, filter_asma_scenario
from src.models import download_cnn14
from src.trainer import train_concept_model, train_task_model
from src.evaluate import evaluate_cbm

warnings.filterwarnings("ignore")


def parse_asma_label(filename):
    name = str(filename).strip().upper()
    if name.startswith("ASMA"):
        return "ASMA"
    if name.startswith("CTRL"):
        return "CTRL"
    if name.startswith("IR"):
        return "IR"
    return "DESCONHECIDO"


def main():
    config.set_seed()
    print(f"Rodando PANNs CNN14 + CBM em: {config.DEVICE}")
    download_cnn14()

    # 1. Fase 1 (Treino + Validação)
    df_f1 = pd.concat([read_csv(p) for p in config.FASE1_CSVS], ignore_index=True)
    fase1 = load_or_extract_dataset(
        df=df_f1,
        audio_dir=config.FASE1_AUDIO_DIR,
        tg_dir=config.FASE1_TG_DIR,
        col_id="file_path",
        col_label="class",
        label_map={"0": 0, "0.0": 0, "CONTROLE": 0, "CTRL": 0, "1": 1, "1.0": 1, "PACIENTE": 1},
        title="Fase 1",
        cache_path=config.CACHE_FASE1,
    )

    # 2. Asma / IR (Teste)
    df_asma = read_csv(config.ASMA_CSV)
    df_asma["TIPO"] = df_asma["coleta_frase"].apply(parse_asma_label)
    asma = load_or_extract_dataset(
        df=df_asma,
        audio_dir=config.ASMA_AUDIO_DIR,
        tg_dir=config.ASMA_TG_DIR,
        col_id="coleta_frase",
        col_label="TIPO",
        label_map={"CTRL": 0, "ASMA": 1, "IR": 2},
        title="Asma / IR",
        cache_path=config.CACHE_ASMA,
    )

    # 3. Split 80/20 na Fase 1
    idx = np.arange(len(fase1["labels"]))
    idx_tr, idx_val = train_test_split(
        idx, test_size=config.VAL_SPLIT, stratify=fase1["labels"], random_state=config.SEED
    )

    wavs_tr = [fase1["waveforms"][i] for i in idx_tr]
    wavs_val = [fase1["waveforms"][i] for i in idx_val]
    C_tr, C_val = fase1["concepts"][idx_tr], fase1["concepts"][idx_val]
    y_tr, y_val = fase1["labels"][idx_tr], fase1["labels"][idx_val]

    # 4. Treinamento Independent CBM
    model_g = train_concept_model(
        wavs_tr, C_tr, wavs_val, C_val,
        epochs=config.EPOCHS_G, batch_size=config.BATCH_SIZE_G, lr=config.LR_G
    )
    model_f = train_task_model(
        C_tr, y_tr, C_val, y_val,
        epochs=config.EPOCHS_F, batch_size=config.BATCH_SIZE_F, lr=config.LR_F
    )

    # 5. Avaliação nos 3 cenários
    scenarios = [
        ("SEM_ASMA", "IR (Sem Asma)"),
        ("ASMA_PACIENTE", "IR (Asma como Pct)"),
        ("ASMA_CONTROLE", "IR (Asma como Ctrl)"),
    ]

    results = []
    for code, name in scenarios:
        wavs_te, C_te, y_te = filter_asma_scenario(
            asma["waveforms"], asma["concepts"], asma["labels"], code
        )
        res = evaluate_cbm(model_g, model_f, wavs_te, C_te, y_te, name, batch_size=config.BATCH_SIZE_G)
        results.append(res)

    df_res = pd.DataFrame(results)
    print("\n--- RESULTADOS FINAIS ---")
    print(df_res.to_string(index=False))

    out_csv = config.OUTPUTS_DIR / "resultados_panns_cbm.csv"
    df_res.to_csv(out_csv, index=False, sep=";")
    print(f"\nSalvo em {out_csv}")


if __name__ == "__main__":
    main()