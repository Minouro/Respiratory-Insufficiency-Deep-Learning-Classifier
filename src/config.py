import random
from pathlib import Path
import numpy as np
import torch

SEED = 42
SEEDS = [42]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Pastas do projeto
ROOT_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT_DIR / "cache"
CHECKPOINTS_DIR = ROOT_DIR / "checkpoints"
OUTPUTS_DIR = ROOT_DIR / "outputs"

CACHE_DIR.mkdir(exist_ok=True)
CHECKPOINTS_DIR.mkdir(exist_ok=True)
OUTPUTS_DIR.mkdir(exist_ok=True)

# Parâmetros PANNs
SR_PANNS = 32000
# "we convert all audio clips to monophonic and resample them to 32 kHz"

DURATION_SEC = 10
# "We pad the audio clips to 10 seconds with silence if they are shorter than 10 seconds."

TARGET_SAMPLES = SR_PANNS * DURATION_SEC

# Resolução do vetor de pausas no tempo normalizado t in [0, 1] (artigo ENEGEP)
NUM_PARTS = 100

# Versão do pré-processamento: entra no nome do cache. Mude ao alterar qualquer
# parâmetro de audio_processing.py / extração de pausas, para invalidar caches antigos.
PREPROC_VERSION = "v3"

# Checkpoint PANNs CNN14 (https://github.com/qiuqiangkong/audioset_tagging_cnn)
URL_CNN14 = "https://zenodo.org/record/3987831/files/Cnn14_mAP%3D0.431.pth?download=1"
CKPT_CNN14 = CHECKPOINTS_DIR / "Cnn14_mAP=0.431.pth"

# Caminhos das bases
FASE1_CSVS = ["metadata_train.csv", "metadata_eval.csv", "metadata_test.csv"]
FASE1_AUDIO_DIR = "audios_fase_1"
FASE1_TG_DIR = "textgrids_fase_1_PYIN"
CACHE_FASE1 = CACHE_DIR / f"fase1_panns_{PREPROC_VERSION}.pkl"

ASMA_CSV = "df_asma_ir.csv"
ASMA_AUDIO_DIR = "audios_asma"
ASMA_TG_DIR = "textgrids_asma_atualizado"
CACHE_ASMA = CACHE_DIR / f"asma_panns_{PREPROC_VERSION}.pkl"

VAL_SPLIT = 0.2

# ---- Estágio 1: g(x -> c) ----
EPOCHS_G = 30
BATCH_SIZE_G = 8
LR_G = 1e-4

FREEZE_BN_G = True
FREEZE_EARLY_BLOCKS = 2
BACKBONE_LR_FACTOR = 0.1
PATIENCE_G = 8

# ---- Estágio 2: f(c -> y) ----
EPOCHS_F = 60
BATCH_SIZE_F = 32
LR_F = 5e-4
PATIENCE_F = 15

CONCEPT_THRESHOLD = 0.5
THRESHOLD_GRID = [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]

CONCEPT_POS_WEIGHT_POWER = 0.5
POS_WEIGHT_MAX = 20.0

USE_OFFICIAL_P1_TEST = True
INTERVENTION_GROUP_SIZE = 10


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)