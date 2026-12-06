import warnings
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

from src import config
from src.dataset import read_csv, load_or_extract_dataset, filter_asma_scenario
from src.models import download_cnn14
from src.trainer import train_concept_model, train_task_model
from src.evaluate import (evaluate_cbm, predict_binary_concepts, rank_intervention_groups)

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


def load_fase1_splits():
    frames = []
    for path in config.FASE1_CSVS:
        df = read_csv(path)
        df["split"] = "test" if "test" in path.lower() else "trainval"
        frames.append(df)
    df_f1 = pd.concat(frames, ignore_index=True)
    return df_f1


def run_seed(seed, fase1, asma, scenarios, first):
    config.set_seed(seed)
    tag = f"s{seed}"
    labels = fase1["labels"]

    splits = np.array(fase1["splits"])
    if config.USE_OFFICIAL_P1_TEST and (splits == "test").any():
        pool_idx = np.where(splits != "test")[0]
        test_idx = np.where(splits == "test")[0]
    else:
        pool_idx, test_idx = np.arange(len(labels)), np.array([], dtype=int)

    # Pool (train + eval) -> 80/20 estratificado para treino/validação.
    idx_tr, idx_val = train_test_split(
        pool_idx, test_size=config.VAL_SPLIT, stratify=labels[pool_idx], random_state=seed
    )

    pick = lambda idx: ([fase1["waveforms"][i] for i in idx], fase1["concepts"][idx], labels[idx])
    wavs_tr, C_tr, y_tr = pick(idx_tr)
    wavs_val, C_val, y_val = pick(idx_val)

    # Estágio 1: g(x -> c)
    model_g, thr = train_concept_model(
        wavs_tr, C_tr, wavs_val, C_val,
        epochs=config.EPOCHS_G, batch_size=config.BATCH_SIZE_G, lr=config.LR_G,
        patience=config.PATIENCE_G, tag=tag,
    )
    C_val_pred = predict_binary_concepts(model_g, wavs_val, C_val, thr, config.BATCH_SIZE_G)

    # Estágio 2: f(c -> y)
    model_f = train_task_model(
        C_tr, y_tr, C_val, y_val, C_val_pred=C_val_pred,
        epochs=config.EPOCHS_F, batch_size=config.BATCH_SIZE_F, lr=config.LR_F,
        patience=config.PATIENCE_F, tag=tag,
    )

    order = rank_intervention_groups(model_f, C_val_pred, C_val, y_val)

    rows, curves = [], []

    def run_eval(name, wavs, C, y):
        res, curve = evaluate_cbm(model_g, model_f, wavs, C, y, name, thr, order,
                                  batch_size=config.BATCH_SIZE_G, plot=first, tag=tag)
        res["Seed"] = seed
        res["Limiar"] = thr
        rows.append(res)
        for k, f1 in enumerate(curve):
            curves.append({"Teste": name, "Seed": seed, "Blocos_corrigidos": k, "F1": f1})

    if len(test_idx):
        wavs_te, C_te, y_te = pick(test_idx)
        run_eval("P1 (teste oficial)", wavs_te, C_te, y_te)

    for code, name in scenarios:
        wavs_te, C_te, y_te = filter_asma_scenario(
            asma["waveforms"], asma["concepts"], asma["labels"], code
        )
        run_eval(name, wavs_te, C_te, y_te)

    return rows, curves


def main():
    print(f"Rodando PANNs CNN14 + CBM em: {config.DEVICE}")
    download_cnn14()

    df_f1 = load_fase1_splits()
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

    scenarios = [
        ("SEM_ASMA", "IR (Sem Asma)"),
        ("ASMA_PACIENTE", "IR (Asma como Pct)"),
        ("ASMA_CONTROLE", "IR (Asma como Ctrl)"),
    ]

    all_rows, all_curves = [], []
    for i, seed in enumerate(config.SEEDS):
        print(f"\n===== Seed {seed} ({i + 1}/{len(config.SEEDS)}) =====")
        rows, curves = run_seed(seed, fase1, asma, scenarios, first=(i == 0))
        all_rows += rows
        all_curves += curves

    df_all = pd.DataFrame(all_rows)
    df_all.to_csv(config.OUTPUTS_DIR / "resultados_por_seed.csv", index=False, sep=";")

    metrics = ["F1_Conceitos", "F1_Pausa", "F1_Sem_Int", "Sensibilidade", "Especificidade", "F1_Com_Int"]
    summary = df_all.groupby("Teste", sort=False)[metrics].agg(["mean", "std"]).fillna(0.0)
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary = summary.reset_index()

    print(f"\n--- RESULTADOS FINAIS (média ± desvio em {len(config.SEEDS)} seeds) ---")
    for _, r in summary.iterrows():
        print(f"\n{r['Teste']}")
        for m in metrics:
            print(f"  {m:<15}: {r[m + '_mean']:.4f} ± {r[m + '_std']:.4f}")

    summary.to_csv(config.OUTPUTS_DIR / "resultados_panns_cbm.csv", index=False, sep=";")

    df_c = pd.DataFrame(all_curves)
    df_c.to_csv(config.OUTPUTS_DIR / "curva_intervencao.csv", index=False, sep=";")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, g in df_c.groupby("Teste", sort=False):
        m = g.groupby("Blocos_corrigidos")["F1"].agg(["mean", "std"])
        ax.errorbar(m.index, m["mean"], yerr=m["std"].fillna(0), marker="o", capsize=2, label=name)
    ax.set_xlabel(f"Blocos de {config.INTERVENTION_GROUP_SIZE}% da frase corrigidos (intervenção)")
    ax.set_ylabel("F1 macro do diagnóstico")
    ax.set_title("Intervenção parcial nas pausas")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "curva_intervencao.png" if False else config.OUTPUTS_DIR / "curva_intervencao.png", dpi=300)
    plt.close(fig)

    print(f"\nResultados salvos em {config.OUTPUTS_DIR}")


if __name__ == "__main__":
    main()