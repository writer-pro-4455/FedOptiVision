# Data Directory

This directory holds dataset CSV index files and preprocessing scripts.
Raw image files must be downloaded separately from their official sources.

## Datasets Used in FedOptiVision

| Dataset   | Modality | Disease(s)                     | Official Source |
|-----------|----------|--------------------------------|-----------------|
| EyePACS   | Fundus   | Diabetic Retinopathy (grades 0–4) | https://www.kaggle.com/c/diabetic-retinopathy-detection |
| APTOS 2019 | Fundus  | Diabetic Retinopathy (grades 0–4) | https://www.kaggle.com/c/aptos2019-blindness-detection |
| OCT2017   | OCT      | AMD, DME, CNV, Normal          | https://data.mendeley.com/datasets/rscbjbr9sj/3 |
| RFMiD     | Fundus   | 45 retinal conditions          | https://ieee-dataport.org/open-access/retinal-fundus-multi-disease-image-dataset-rfmid |
| RIM-ONE   | Fundus   | Glaucoma vs. Normal            | https://rimone.retinaanalysis.org/ |

## Directory Structure After Download

```
data/
├── eyepacs/
│   ├── train/          ← raw fundus images
│   └── eyepacs_train.csv
├── aptos/
│   ├── train_images/
│   └── train.csv
├── oct2017/
│   ├── train/
│   │   ├── CNV/
│   │   ├── DME/
│   │   ├── DRUSEN/
│   │   └── NORMAL/
│   └── test/
├── rfmid/
│   ├── Training_Set/
│   └── RFMiD_Training_Labels.csv
└── rimone/
    ├── Glaucoma/
    └── Normal/
```

## CSV Format

All datasets are indexed via a CSV with the following columns:

```
image_path,diabetic_retinopathy,amd,glaucoma,cataract,retinal_vein_occlusion,
myelinated_nerve_fiber,normal,choroidal_neovascularization
```

Preprocessing scripts to generate these CSVs:

```bash
python scripts/prepare_eyepacs.py   --data_root data/eyepacs/
python scripts/prepare_aptos.py     --data_root data/aptos/
python scripts/prepare_oct2017.py   --data_root data/oct2017/
python scripts/prepare_rfmid.py     --data_root data/rfmid/
python scripts/prepare_rimone.py    --data_root data/rimone/
```

## Federated Node Split

Run the following to partition datasets across 10 federated nodes
using the non-IID heterogeneous split described in Section 4.1:

```bash
python scripts/create_federated_split.py \
    --data_root data/ \
    --num_nodes 10 \
    --split_strategy noniid_dirichlet \
    --alpha 0.5 \
    --output_dir data/federated_splits/
```

This produces per-node CSV files:
```
data/federated_splits/
├── node_0_train.csv
├── node_0_val.csv
├── node_1_train.csv
...
└── node_9_val.csv
```
