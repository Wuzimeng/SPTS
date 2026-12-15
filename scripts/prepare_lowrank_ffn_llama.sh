MODEL=Llama-3.1-8B-Instruct
DIR=./data
DATASET=qasper

echo "Running model: $MODEL, dataset: $DATASET"
ASCEND_RT_VISIBLE_DEVICES=0=0 python calibrate_saliency_llama_qwen.py --model $MODEL --dataset $DATASET --output_dir $DIR
echo "Finished collecting saliency"
python prune_intermediate_dim.py --dir $DIR --model $MODEL --dataset $DATASET --rank 512
