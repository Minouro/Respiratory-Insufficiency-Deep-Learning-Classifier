import random
from pathlib import Path
import numpy as np
import torch

SEED = 42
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
# "we convert all audio clips to monophonic and
# resample them to 32 kHz" e "To begin with, we
# resample all audio recordings to 32 kHz, and
# convert them to monophonic to be consistent with
# the PANNs trained on AudioSet."

DURATION_SEC = 10
# "We pad the audio clips to 10 seconds with silence
# if they are shorter than 10 seconds."

TARGET_SAMPLES = SR_PANNS * DURATION_SEC

NUM_PARTS = 100
# "we simply resize one of the layers to match the number of concepts provided".

# Checkpoint PANNs CNN14
# Acesso em https://github.com/qiuqiangkong/audioset_tagging_cnn
URL_CNN14 = "https://zenodo.org/record/3987831/files/Cnn14_mAP%3D0.431.pth?download=1"
CKPT_CNN14 = CHECKPOINTS_DIR / "Cnn14_mAP=0.431.pth"
# "CNN14 system achieves an mAP of 0.431"
# "We adopt the CNN14 system for transfer learning to provide a fair
# comparison with other CNN based systems for audio pattern recognition."

# Caminhos das bases
FASE1_CSVS = ["metadata_train.csv", "metadata_eval.csv", "metadata_test.csv"]
FASE1_AUDIO_DIR = "audios_fase_1"
FASE1_TG_DIR = "AudiosPYIN/lote_01/textgrids_fase_1_PYIN"
CACHE_FASE1 = CACHE_DIR / "fase1_panns.pkl"

ASMA_CSV = "df_asma_ir.csv"
ASMA_AUDIO_DIR = "audios_asma"
ASMA_TG_DIR = "AudiosPYIN/lote_01/textgrids_asma_atualizado"
CACHE_ASMA = CACHE_DIR / "asma_panns.pkl"

VAL_SPLIT = 0.2
# "Since the original dataset only has train and test sets, we randomly
# split 20% of the data from the official train set to make a validation set."

EPOCHS_G = 30
# "The network is trained for 30 epochs with early stopping".

BATCH_SIZE_G = 16
# PANNs usa 32 em uma GPU Tesla V100 32GB
# CBM usa 8 no OAI e 64 no CUB

LR_G = 1e-4
# PANNs usa 0.001
# CBM usa [0.00005, 0.0005, 0.005]

EPOCHS_F = 30
BATCH_SIZE_F = 32
LR_F = 5e-4


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)