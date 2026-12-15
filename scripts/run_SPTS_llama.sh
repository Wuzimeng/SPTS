MODEL=Llama-3.1-8B-Instruct

DATASETS=qasper,multifieldqa_en,hotpotqa,2wikimqa,musique,gov_report,qmsum,multi_news,vcsum,trec,triviaqa,samsum,lsht,passage_count,passage_retrieval_en,lcc,repobench-p

rm -r pred/

LOG_ROOT=./logs/pred_SPTS
TS=$(date +"%Y%m%d_%H%M%S")
LOG_DIR="${LOG_ROOT}/${TS}"
mkdir -p "$LOG_DIR"
SCRIPT_LOG="${LOG_DIR}/script.log"
exec > >(tee -a "$SCRIPT_LOG") 2>&1

for d in $(echo $DATASETS | tr ',' '\n'); do
	echo "Running dataset: $d"
	CUDA_VISIBLE_DEVICES=0 python pred.py --model $MODEL --dataset $d \
	--static_prune_layers 13 18 23 28 \
	--static_lengths 8 6 3 1 \
    --mha_layers 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 \
    --skipmha_retain_length 9 9 9 9 7 7 7 7 7 4 4 4 4 4 2 2 2 2 2 \
	--ffn_layers 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 \
	--skipffn_retain_length 9 9 9 9 7 7 7 7 7 4 4 4 4 4 2 2 2 2 2 \
	--low_rank --rank 192 --intermid_file ./data/Llama-3.1-8B-Instruct/reduced_interdim_512.json \
    --use_attn --attn_layers 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 \

    python eval.py --model $MODEL  2>&1 | tee -a "$LOG_DIR/eval_all.log"
done

# After running predictions for all datasets, run evaluation once (optional)
echo "After running predictions for all datasets, run evaluation once (optional)"
python eval.py --model $MODEL --report_detail