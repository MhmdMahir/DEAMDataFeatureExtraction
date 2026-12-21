# DEAMDataFeatureExtraction: Project overview and architecture

This offline data-science pipeline converts DEAM music into reusable vectors for an emotion-aware recommendation system. Audio is resampled to 16 kHz, passed through m-a-p/music2vec-v1, temporally pooled and layer-averaged to 768 features, then PCA reduces to 13 dimensions. These are audio features, not emotion labels; join song IDs to valence/arousal annotations separately. Reinforcement learning is a downstream use, not trained by these scripts.

| Path | Purpose |
|---|---|
| data/deam/mp3/ | Numeric song-ID audio input (check your downloaded dataset) |
| data/metadata.json | Metadata |
| scripts/test_music2vec.py | Smoke test on song 2 |
| scripts/extract_music2vec.py | Bulk extraction with automatic CUDA/CPU selection |
| scripts/read_embeddings.py | Inspect generated NumPy data |
| scripts/npy_to_json.py | PCA and JSON export |
| features/music2vec_embeddings.json | Existing 768D feature export |
| features/music2vec_embeddings_13.json | Existing compact feature export |

The .npy output needed for PCA is not tracked in this snapshot; generate it before running PCA. No server, database or API is needed, but model downloads need network access. Requirements are unpinned, and scikit-learn is imported by the PCA script but missing from requirements.txt.

---
Source reviewed: `438e26ac70bb` on `main`. Instructions checked against tracked files; installations, live services and tests were not executed for this documentation change.
