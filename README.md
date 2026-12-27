# SculptLoRA: LoRA-based Continual Learning

This is a standalone implementation of SculptLoRA. The package contains only the SculptLoRA learner and its model
components: it does not import another algorithm's learner or model.



## Environment

We recommend Python 3.10 with a CUDA-enabled PyTorch installation.

```bash
conda create -n sculptlora python=3.10 -y
conda activate sculptlora
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The model uses a pretrained ViT-B/16 backbone by default. Ensure that the
pretrained checkpoint can be downloaded or set `pretrained_path` in the
configuration.

## Dataset preparation

Set `data_path` in the selected file under [`exps/sculptlora/`](./exps/sculptlora/).

- **CIFAR-100**: downloaded automatically by the data loader.
- **ImageNet-R / ImageNet-A / CUB-200**: prepare the folder datasets following
  the [PILOT toolbox](https://github.com/sun-hailong/LAMDA-PILOT) layout.
- **DomainNet**: provide the prepared dataset root configured in
  [`domainnet.json`](./exps/sculptlora/domainnet.json).

The ImageNet configurations in this package use the local paths from the
original project. Update them when running on another machine.

## Training

Run commands from this package root. `--device` is the CUDA device index and
`--seed` accepts one or more seeds.

### ImageNet-R (20 Tasks)

```bash
python main.py --device 0 --config ./exps/sculptlora/imgr20.json --seed 1993 --eval_interval 1
```

### ImageNet-R (10 Tasks)

```bash
python main.py --device 0 --config ./exps/sculptlora/imgr10.json --seed 1993 --eval_interval 1
```

### ImageNet-R (5 Tasks)

```bash
python main.py --device 0 --config ./exps/sculptlora/imgr5.json --seed 1993 --eval_interval 1
```

### ImageNet-A (10/20 Tasks)

```bash
python main.py --device 0 --config ./exps/sculptlora/imga10.json --seed 1993 --eval_interval 1
python main.py --device 0 --config ./exps/sculptlora/imga20.json --seed 1993 --eval_interval 1
```

### CUB-200 and CIFAR-100

```bash
python main.py --device 0 --config ./exps/sculptlora/cub10.json --seed 1993 --eval_interval 1
python main.py --device 0 --config ./exps/sculptlora/cifar10.json --seed 1993 --eval_interval 1
```

## Important options

The JSON configuration is the source of truth; command-line options override
matching fields.

- `use_pc`: enable polynomial compensation.
- `pc_level`: polynomial compensation order.
- `use_main_protect`: enable protected-subspace preservation.
- `main_protect_strength`: protection strength `α`.
- `main_protect_rank`: protected-subspace dimension `K`.
- `sculptlora_init`: enable the SculptLoRA initialization recipe.
- `use_visual_prototypes` and `prototype_alpha`: prototype fusion controls.
- `ca`: enable classifier alignment.


```bash
python main.py --device 0 --config ./exps/sculptlora/imgr20.json \
  --seed 1993 --eval_interval 1
```

Edit `main_protect_strength` and `main_protect_rank` in the JSON when running
the sensitivity sweep.

## Code structure

| File | Description |
| --- | --- |
| [`methods/sculptlora.py`](./methods/sculptlora.py) | Complete incremental learner and evaluation lifecycle |
| [`models/decomposed_sculptlora.py`](./models/decomposed_sculptlora.py) | LoRA factors, initialization, PC mapping, task switching, and merging |
| [`models/network_sculptlora.py`](./models/network_sculptlora.py) | ViT backbone and task-specific classifiers |
| [`models/ffn_sculptlora.py`](./models/ffn_sculptlora.py) | SculptLoRA FFN adaptation |
| [`utils/sculptlora_protection.py`](./utils/sculptlora_protection.py) | Protected-subspace construction and protection penalties |
| [`utils/data_manager.py`](./utils/data_manager.py) | Dataset and incremental-task construction |
| [`exps/sculptlora/`](./exps/sculptlora/) | Ready-to-run dataset/task configurations |
| [`main.py`](./main.py) | Command-line entry point |
| [`trainer.py`](./trainer.py) | Training orchestration and logging |

## Validation

The package has been checked with Python compilation and a model smoke test:

```bash
python -m py_compile main.py trainer.py methods/*.py models/*.py utils/*.py
```

The smoke test successfully registers `SculptLoRA` and instantiates its
`MANet` network without importing another algorithm implementation.

## Citation and acknowledgements

This implementation follows the continual-learning project layout used by
[LoDA](https://github.com/HHHLF/LoDA_ICML2026) and the organization of the
referenced [mLoRA repository](https://github.com/junkangLiu0/mLoRA).
