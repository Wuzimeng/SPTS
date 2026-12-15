MODEL=openPangu-Embedded-1B-V1.1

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
	ASCEND_RT_VISIBLE_DEVICES=0 python pred.py --model $MODEL --dataset $d 

    python eval.py --model $MODEL  2>&1 | tee -a "$LOG_DIR/eval_all.log"
done

# After running predictions for all datasets, run evaluation once (optional)
echo "After running predictions for all datasets, run evaluation once (optional)"
python eval.py --model $MODEL --report_detail