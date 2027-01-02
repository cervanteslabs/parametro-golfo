# Rebuild the 128-expert model with phrase retrieval and a trained gate

The 90% final and 10% previous snapshot blend scored **0.939522 weighted BPB** on all 600 Minigolfo v1.2 documents. This is a local score, pending any independent verification. The model extends [Pablosc528's joint-memory checkpoint](https://huggingface.co/Pablosc528/minigolfo-moe128-memoria-conjunta-s101/tree/b5e20944bd8478e69000e213cde74d63394693f4) with a frozen index of previously seen training phrases. See NOTICE for attribution.

This archive contains code, tokenizer, model configuration, index layout, exact file hashes and scores. The builder downloads the pinned public neural weights and the official first shard. It uses the 75% snapshot to build an extra neural shard, reconstructs the second safetensors file from those training rows and checks all files against the hashes from the official scoring run. The 483 gate parameters are in the configuration, with separate values where needed. No model training or exam download is needed. Each export is self-contained after reconstruction.

Use Python 3.12 with a CUDA build of PyTorch and a 24 GiB GPU. The final checkpoint is about 12.5 GB. Allow 30 GB of free storage including the download cache for the final model. To verify the package without downloading anything, run the first line from the extracted directory.

~~~bash
python rebuild.py --verify-only
python -m pip install transformers==4.57.6 huggingface_hub==0.36.2 pyarrow==27.0.0 numpy==2.3.5 safetensors
python rebuild.py --cut ck_100
~~~

The CPU option uses a stable host sort and needs substantial RAM. It has not been benchmarked. Do not mix model files from other versions. The program refuses to reuse mismatching files. The model path is models/ck_100. Load the reviewed local Python model with Transformers 4.57.6, trust_remote_code=True and FP32. Keep context length 1,000, EOS prefix 1 and batch size two on a 4090 for the official evaluation.

The model checks up to 96 candidates per four-token bucket and verifies each match against the original tokens. It favors the longest matches up to 32 tokens. The readout trusts previously observed text more when it had low predicted probability under the base model. The blend shares the index and count tables, which matched across snapshots. It needs two neural evaluations. Its competition status is unconfirmed. A trained gate adjusts that weight and calibrates the prediction using uncertainty and previous token appearances. A token pair receives a penalty if the merge rules suggest a conflict and the checkpoint has never observed it on training rows. The candidate continuation comes only from the indexed training data. No exam updates, cross-window memory or external retrieval service are used.
