By default the checkpoints are read from `../Mixture_of_Weights/checkpoints/`, i.e. `/workspace/Mixture_of_Weights/checkpoints/` on the server, where they are already downloaded; nothing needs to go in this folder. To use this folder instead, pass `--ckpt-root checkpoints`.

To recover a missing file, checkpoints can be downloaded from [task_vectors_checkpoints](https://drive.google.com/drive/folders/1u_Tva6x0p6oxu5Eo0ZZsf-520Cc_3MKw).

`lw_adamergingpp.pth` is only needed for `--static authors_ckpt`; it is in the Mixture_of_Weights authors' [adamerging checkpoints](https://drive.google.com/drive/folders/1H12euUqRuOiN-cuGJLXgJMzk_PAPvG2j?usp=sharing).

Layout under `--ckpt-root`:

```
│checkpoints/
├──ViT-B-32/
│  ├── zeroshot.pt
│  ├── head_Cars.pt
│  ├── head_DTD.pt
│  ├── ......
│  ├── lw_adamergingpp.pth      (optional)
│  ├── Cars/
│  │   ├── finetuned.pt
│  ├── DTD/
│  │   ├── finetuned.pt
│  ├── ......
├──ViT-L-14/
│  ├── (same layout)
```

A missing `head_<Task>.pt` is built from the CLIP text encoder on first use, as in Mixture_of_Weights.
