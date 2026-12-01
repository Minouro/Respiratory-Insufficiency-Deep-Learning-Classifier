import urllib.request
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchlibrosa.stft import Spectrogram, LogmelFilterBank

from src.config import SR_PANNS, URL_CNN14, CKPT_CNN14


def download_cnn14(ckpt_path=CKPT_CNN14, url=URL_CNN14):
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        print(f"Baixando pesos oficiais da PANNs CNN14 em {ckpt_path}...")
        urllib.request.urlretrieve(url, ckpt_path)
        print("Download concluído.")


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.bn2 = nn.BatchNorm2d(out_ch)

    def forward(self, x, pool_size=(2, 2)):
        x = F.relu_(self.bn1(self.conv1(x)))
        x = F.relu_(self.bn2(self.conv2(x)))
        if pool_size != (1, 1):
            x = F.avg_pool2d(x, kernel_size=pool_size)
        return x


class PANNsCNN14(nn.Module):
    # g(x -> c): PANNs CNN14 pré-treinada no AudioSet adaptada para 100 conceitos.

    def __init__(self, num_concepts=100, pretrained_path=CKPT_CNN14):
        super().__init__()
        # PANNs (Seção VI-A)
        # "STFT is applied on the waveforms with a Hamming window of size 1024 [33]
        # and a hop size of 320 samples. (...) we apply 64 mel filter banks to calculate
        # the log mel spectrogram. The lower and upper cut-off frequencies of the mel
        # banks are set to 50 Hz and 14 kHz (...) We use the torchlibrosa, a PyTorch
        # implementation of functions of librosa [46] to build log mel spectrogram
        # extraction into PANNs. (...) The extra one frame is caused by applying the
        # 'centre' argument when calculating STFT."
        # Parâmetros em https://github.com/qiuqiangkong/audioset_tagging_cnn
        self.spectrogram_extractor = Spectrogram(
            n_fft=1024, hop_length=320, win_length=1024,
            window="hann", center=True, pad_mode="reflect", freeze_parameters=True
        )
        self.logmel_extractor = LogmelFilterBank(
            sr=SR_PANNS, n_fft=1024, n_mels=64, fmin=50, fmax=14000,
            ref=1.0, amin=1e-10, top_db=None, freeze_parameters=True
        )

        # "The 10 and 14-layer CNNs consist of 4 and 6 convolutional layers [blocks],
        # respectively (...). Each convolutional block consists of 2 convolutional layers
        # with a kernel size of 3x3. Batch normalization [36] is applied between each
        # convolutional layer, and the ReLU nonlinearity [37] is used to speed up and
        # stabilize the training. We apply average pooling of size of 2x2 to each convolutional
        # block for downsampling"
        self.bn0 = nn.BatchNorm2d(64)
        self.conv_block1 = ConvBlock(1, 64)
        self.conv_block2 = ConvBlock(64, 128)
        self.conv_block3 = ConvBlock(128, 256)
        self.conv_block4 = ConvBlock(256, 512)
        self.conv_block5 = ConvBlock(512, 1024)
        self.conv_block6 = ConvBlock(1024, 2048)

        self.fc1 = nn.Linear(2048, 2048)
        self.fc_concepts = nn.Linear(2048, num_concepts)

        # PANNS (Seção V)
        # "A PANN is used for a new task, except the final fully-connected layer.
        # All parameters are initialized from the PANN, except the final fully-connected
        # layer which is randomly initialized. All parameters are fine-tuned on D_NewTask.

        if pretrained_path and Path(pretrained_path).exists():
            ckpt = torch.load(pretrained_path, map_location="cpu", weights_only=False)
            weights = ckpt["model"]
            weights.pop("fc_audioset.weight", None)
            weights.pop("fc_audioset.bias", None)
            self.load_state_dict(weights, strict=False)
            print("Pesos pré-treinados da PANNs CNN14 carregados.")

    def forward(self, waveform):
        x = self.spectrogram_extractor(waveform)
        x = self.logmel_extractor(x)

        x = self.bn0(x.transpose(1, 3)).transpose(1, 3)

        for block in [self.conv_block1, self.conv_block2, self.conv_block3, self.conv_block4, self.conv_block5]:
            x = block(x, pool_size=(2, 2))
            x = F.dropout(x, p=0.2, training=self.training)

        x = self.conv_block6(x, pool_size=(1, 1))
        x = F.dropout(x, p=0.2, training=self.training)

        # Global pooling (média na frequência + soma de max e média no tempo)

        # PANNs (Seção II-A2)
        # "Global pooling is applied after the last convolutional layer to summarize
        # the feature maps into a fixed-length vector. (...) To combine their advantages,
        # we sum the averaged and maximized vectors. (...) In this work, we add an extra
        # fully-connected layer to the fixed length vectors to extract embedding features".

        x = torch.mean(x, dim=3)
        x = torch.max(x, dim=2)[0] + torch.mean(x, dim=2)

        # "Dropout [38] is applied after each downsampling operation and
        # fully connected layers to prevent systems from overfitting."
        x = F.dropout(x, p=0.5, training=self.training)
        x = F.relu_(self.fc1(x))
        x = F.dropout(x, p=0.5, training=self.training)
        return self.fc_concepts(x)


class TaskMLP(nn.Module):
    # f(c -> y): MLP de 3 camadas (dimensão 50) do artigo CBM.
    # "Subsequently, there is a 3-layer MLP, with a dimensionality of 50 
    # for the first two layers,that is used to regress to the final KLG y.

    def __init__(self, num_concepts=100):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(num_concepts, 50),
            nn.ReLU(),
            nn.Linear(50, 50),
            nn.ReLU(),
            nn.Linear(50, 1),
        )

    def forward(self, c):
        return self.net(c)