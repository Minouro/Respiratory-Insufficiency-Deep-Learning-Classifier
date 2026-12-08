import urllib.request
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchlibrosa.stft import Spectrogram, LogmelFilterBank

from src.config import SR_PANNS, URL_CNN14, CKPT_CNN14, NUM_PARTS

 # "Our proposed CNN14: mAP 0.431, AUC 0.973, d-prime 2.732" — PANNs, Tabela IV, pág. 6
 # "We adopt the CNN14 system for transfer learning to provide a fair comparison with other
 # CNN based systems for audio pattern recognition." — PANNs, Seção VI-D, pág. 10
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

    HOP = 320
    TIME_POOL_FACTOR = 8

    def __init__(self, num_concepts=NUM_PARTS, pretrained_path=CKPT_CNN14, freeze_bn=True, freeze_blocks=0):
        super().__init__()
        self.num_concepts = num_concepts
        self.freeze_bn = freeze_bn
        self.freeze_blocks = freeze_blocks

        # "CNNs adopted for audio tagging [3] [20] often use log mel
        # spectrograms as input [3] [20]. Short time Fourier transforms (STFTs)
        # are applied to time-domain waveforms to calculate spectrograms.
        # Then, mel filter banks are applied to the spectrograms, followed by a
        # logarithmic operation to extract log mel spectrograms [3] [20]."

        self.spectrogram_extractor = Spectrogram(
            n_fft=1024, hop_length=self.HOP, win_length=1024,
            window="hann", center=True, pad_mode="reflect", freeze_parameters=True
        )
        self.logmel_extractor = LogmelFilterBank(
            sr=SR_PANNS, n_fft=1024, n_mels=64, fmin=50, fmax=14000,
            ref=1.0, amin=1e-10, top_db=None, freeze_parameters=True
        )

        # "The 10 and 14-layer CNNs consist of 4 and 6 convolutional layers [blocks],
        # respectively, inspired by the VGG-like CNNs [35]. Each convolutional block consists of
        # 2 convolutional layers with a kernel size of 3 x 3. Batch normalization [36] is
        # applied between each convolutional layer, and the ReLU nonlinearity [37] is used to
        # speed up and stabilize the training. We apply average pooling of size of 2 x 2
        # to each convolutional block for downsampling, as 2 x 2 average pooling has been
        # shown to outperform 2 x 2 max pooling [33]."
        self.bn0 = nn.BatchNorm2d(64)
        self.conv_block1 = ConvBlock(1, 64)
        self.conv_block2 = ConvBlock(64, 128)
        self.conv_block3 = ConvBlock(128, 256)
        self.conv_block4 = ConvBlock(256, 512)
        self.conv_block5 = ConvBlock(512, 1024)
        self.conv_block6 = ConvBlock(1024, 2048)


        # "In this work, we add an extra fully-connected layer to the fixed
        # length vectors to extract embedding features which can further increase
        # their representation ability. (...) Dropout [38] is applied after each
        # downsampling operation and fully connected layers to prevent systems from overfitting."
        self.fc1 = nn.Linear(2048, 2048)
        self.fc_concepts = nn.Linear(2048, 1)

        if pretrained_path and Path(pretrained_path).exists():
            ckpt = torch.load(pretrained_path, map_location="cpu", weights_only=False)
            weights = ckpt["model"]
            weights.pop("fc_audioset.weight", None)
            weights.pop("fc_audioset.bias", None)
            missing, unexpected = self.load_state_dict(weights, strict=False)
            expected_missing = {"fc_concepts.weight", "fc_concepts.bias"}
            bad_missing = set(missing) - expected_missing
            if bad_missing or unexpected:
                raise RuntimeError(
                    f"Checkpoint PANNs incompatível. Faltando: {sorted(bad_missing)} | "
                    f"Inesperadas: {sorted(unexpected)}"
                )
            print("Pesos pré-treinados da PANNs CNN14 carregados.")
        else:
            print("AVISO: checkpoint PANNs não encontrado; treinando do zero.")

        if freeze_blocks > 0:
            # "layers fine-tuned"
            # Congelar camadas evita sobreajuste quando a base nova tem poucos exemplos por classe.
            blocks = [self.conv_block1, self.conv_block2, self.conv_block3,
                      self.conv_block4, self.conv_block5, self.conv_block6]
            for p in self.bn0.parameters():
                p.requires_grad = False
            for blk in blocks[:freeze_blocks]:
                for p in blk.parameters():
                    p.requires_grad = False

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_bn and mode:
            for m in self.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        return self

    def head_parameters(self):
        return list(self.fc_concepts.parameters())

    def backbone_parameters(self):
        head_ids = {id(p) for p in self.head_parameters()}
        return [p for p in self.parameters() if p.requires_grad and id(p) not in head_ids]

    def _valid_frames(self, lengths, t_out):
        frames_in = 1 + lengths // self.HOP
        valid = frames_in // self.TIME_POOL_FACTOR
        return valid.clamp(min=1, max=t_out)

    def forward(self, waveform, lengths=None):
        if lengths is None:
            lengths = torch.full((waveform.shape[0],), waveform.shape[1],
                                 dtype=torch.long, device=waveform.device)

        x = self.spectrogram_extractor(waveform)
        x = self.logmel_extractor(x)

        x = self.bn0(x.transpose(1, 3)).transpose(1, 3)

        pools = [(2, 2), (2, 2), (2, 2), (1, 2), (1, 2)]
        blocks = [self.conv_block1, self.conv_block2, self.conv_block3,
                  self.conv_block4, self.conv_block5]
        for i, (block, pool) in enumerate(zip(blocks, pools)):
            if i < self.freeze_blocks:
                with torch.no_grad():
                    x = block(x, pool_size=pool)
            else:
                x = block(x, pool_size=pool)
            x = F.dropout(x, p=0.2, training=self.training)

        x = self.conv_block6(x, pool_size=(1, 1))
        x = F.dropout(x, p=0.2, training=self.training)

        x = torch.mean(x, dim=3).transpose(1, 2)

        x = F.dropout(x, p=0.5, training=self.training)
        x = F.relu_(self.fc1(x))
        x = F.dropout(x, p=0.5, training=self.training)
        frame_logits = self.fc_concepts(x).squeeze(-1)

        valid = self._valid_frames(lengths, frame_logits.shape[1])
        out = []
        for b in range(frame_logits.shape[0]):
            seq = frame_logits[b, : valid[b]].view(1, 1, -1)
            if seq.shape[-1] == 1:
                seq = seq.expand(1, 1, 2)
            out.append(F.interpolate(seq, size=self.num_concepts, mode="linear",
                                     align_corners=False))
        return torch.cat(out, dim=0).squeeze(1)


class TaskMLP(nn.Module):
    # f(c -> y): MLP de 3 camadas (dimensão 50 nas duas primeiras) do artigo CBM.

    # "Subsequently, there is a 3-layer MLP, with a dimensionality of 50 for the
    # first two layers, that is used to regress to the final KLG y."

    # "we learn g, which goes from x -> c by fine-tuning a pretrained
    # ResNet-18 model (He et al., 2016), and we learn f, which goes from c -> y by
    # training a small 3-layer multi-layer perceptron."
    def __init__(self, num_concepts=NUM_PARTS, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(num_concepts, 50),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(50, 50),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(50, 1),
        )

    def forward(self, c):
        return self.net(c)