# DEAMDataFeatureExtraction: Windows installation and configuration

## Get the repository

Open PowerShell in a parent folder of your choice. If the repository is private, use an authorized GitHub sign-in. For an existing clone, open that folder instead.

```powershell
git clone https://github.com/MhmdMahir/DEAMDataFeatureExtraction.git
cd DEAMDataFeatureExtraction
git switch main
```

Install Git and a Python interpreter compatible with the current selected PyTorch/Transformers releases (Python 3.11 is a suggested starting point, not a verified project pin). Install [Python](https://www.python.org/downloads/) and use the [PyTorch installer](https://pytorch.org/get-started/locally/) for CPU or appropriate CUDA binaries. NVIDIA GPU is optional; CUDA availability depends on drivers and wheel compatibility. For Windows PowerShell at root:
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install scikit-learn
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```
The requirements list torch, torchaudio, transformers, librosa, soundfile, numpy, pandas and tqdm. Exact versions are not locked; record the successfully resolved environment rather than claiming reproducibility.

Acquire DEAM audio from an authorized dataset source if not already present. Store numeric-named MP3/WAV/FLAC files under data/deam/mp3/ (e.g. 2.mp3); run from root unless a command says otherwise. The initial model load downloads Music2Vec files; ensure sufficient storage and internet. Do not overwrite existing feature files until backed up.

---
Source reviewed: `438e26ac70bb` on `main`. Instructions checked against tracked files; installations, live services and tests were not executed for this documentation change.
