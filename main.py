import datasets
import transformers
import torch

from datasets import load_dataset

reviews = load_dataset(
    'cornell-movie-review-data/rotten_tomatoes',
    cache_dir="./datasets"
)

DatasetDic({
    train: Dataset({
        features: ['text', 'label'],
        num_rows: 8530
    }),
    validation: Dataset({
        features: ['text', 'label'],
        num_rows: 1066
    }),
    test: Dataset({
        features: ['text', 'label'],
        num_rows: 1066
    })
})

