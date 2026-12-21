# DEAMDataFeatureExtraction: Usage, testing, troubleshooting and recovery

## Smoke then full run
Single-file script uses a relative path from scripts/:
```powershell
cd scripts
..\.venv\Scripts\python.exe test_music2vec.py
cd ..
```
Expect sample rate, device and embedding information ending in SUCCESS. Run only after verifying the input song.
```powershell
.\.venv\Scripts\python.exe scripts/extract_music2vec.py
.\.venv\Scripts\python.exe scripts/read_embeddings.py
.\.venv\Scripts\python.exe scripts/npy_to_json.py
```
Expect features/music2vec_embeddings.npy with ids and embeddings, 768 columns; PCA prints original/reduced shapes, song count, dimension 13 and explained variance. The README describes 1,795 songs, but actual row count depends on input and successful extractions. Check matching IDs, finite values, original/reduced row counts and at least 13 valid samples. NumPy loads allow_pickle=True; only load trusted locally generated files. PCA should be fitted only on training data for a downstream held-out evaluation to avoid leakage.

| Error | Fix |
|---|---|
| Input not found | Use correct working directory and numeric input audio names |
| No sklearn | Install scikit-learn in the same venv |
| CUDA OOM | Try CPU environment or a smaller test subset; check GPU memory |
| Download/load fails | Check network/model cache and compatible package versions |
| NPY missing | Run extraction first; committed JSON does not replace NPY |

Back up original dataset metadata, feature JSON/NPY, source commit, model revision and pip freeze output. Do not commit environment folders or redistribute copyrighted audio without permission. To reproduce on a new laptop, reinstall captured package versions, restore permitted data and repeat smoke checks. Deployment means distributing permitted derived features, not hosting an API.

---
Source reviewed: `438e26ac70bb` on `main`. Instructions checked against tracked files; installations, live services and tests were not executed for this documentation change.
