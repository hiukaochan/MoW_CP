## Hugging Face cache (default, `--data-source hf`)

The test sets are read from the Hugging Face datasets cache of Mixture_of_Weights. By default that is `../Mixture_of_Weights/data/huggingface/datasets`; set `--hf-root` to use another location. The cache is the one `load_dataset(repo, config, split='test', cache_dir=...)` writes:

| Task | Repository | Config | Test samples |
|---|---|---|---|
| SUN397 | `tanganke/sun397` | default | 19850 |
| Cars | `tanganke/stanford_cars` | default | 8041 |
| RESISC45 | `tanganke/resisc45` | default | 6300 |
| EuroSAT | `tanganke/eurosat` | default | 2700 |
| SVHN | `ufldl-stanford/svhn` | `cropped_digits` | 26032 |
| GTSRB | `tanganke/gtsrb` | default | 12630 |
| MNIST | `ylecun/mnist` | `mnist` | 10000 |
| DTD | `tanganke/dtd` | default | 1880 |

```
│<hf-root>/
├──tanganke___sun397/default/0.0.0/<hash>/sun397-test-000NN-of-00014.arrow
├──ufldl-stanford___svhn/cropped_digits/0.0.0/<hash>/svhn-test.arrow
├──......
```

`src/hf_data.py` memory-maps the `*-test*.arrow` files and only needs read access. A test set whose size differs from the table stops the run.

## Image folders (`--data-source folders`)

The link for downloading datasets can be found in [AdaMerging](https://github.com/EnnengYang/AdaMerging).

Place datasets here as follows:
```
│data/
├──dtd/
│  ├── test/
│  │   ├── banded
│  │   ├── blotchy
│  │   ├── ......
│  ├── ......
├──EuroSAT_splits/
│  ├── test/
│  │   ├── AnnualCrop
│  │   ├── Forest
│  │   ├── ......
│  ├── ......
```
