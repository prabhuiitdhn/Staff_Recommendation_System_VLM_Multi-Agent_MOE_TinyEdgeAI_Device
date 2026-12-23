# models/ - paste the model files here

You can paste your whole `SmolVLM-256M-Instruct` folder (with its `onnx/` subfolder) and `yolox_tiny.onnx`.
`.gitignore` keeps every other variant and `model.safetensors` out of git, so only the files below are committed.

```
models/
  detector/
    yolox_tiny.onnx                                   (19 MB)
  vlm/SmolVLM-256M-Instruct/
    config.json  generation_config.json  preprocessor_config.json  processor_config.json
    chat_template.json  added_tokens.json  special_tokens_map.json
    tokenizer.json  tokenizer_config.json  vocab.json  merges.txt
    onnx/
      vision_encoder.onnx                             (357 MB)
      embed_tokens_int8.onnx                          (27 MB)
      decoder_model_merged_q4.onnx                    (83 MB)
```

How it is found: `configs/default.yaml` `vlm.models_dir` is tried first (your own folder); if it does not contain
`vlm/SmolVLM-256M-Instruct`, this `models/` folder is used. Override with env `TRAVEL_RECO_MODELS_DIR`.

Large files use Git LFS (`.gitattributes`): run `git lfs install` once, then `git add`, `git commit`, `git push` as usual.
GitHub rejects normal files over 100 MB. Free LFS quota is 1 GB storage and 1 GB bandwidth per month,
so each full clone uses about 0.5 GB of it.

Licences: SmolVLM-256M-Instruct (Hugging Face TB) and YOLOX (Megvii) are Apache-2.0 as far as I know; verify both and keep their
licence/attribution notes next to the files before you redistribute them.
