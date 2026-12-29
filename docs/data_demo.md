## Data
You need to follow directory structure of the `data` as below.
```
${ROOT} 
|-- data  
|   |-- base_data
|   |-- hand_models
```
* Download `base_data` from [HuggingFace](https://huggingface.co/datasets/dqj5182/haco-data/blob/main/demo/data/base_data.tar.gz) by running:
```
bash scripts/download_demo_base_data.sh
```

This also downloads the [GNM](https://github.com/google/GNM), [Anny](https://github.com/naver/anny), [MHR](https://github.com/facebookresearch/MHR), and [SOMA](https://github.com/NVlabs/SOMA-X) hand models from [Hugging Face](https://huggingface.co/datasets/dqj5182/haco-data/tree/main/demo/data/hand_models) to `data/hand_models`.