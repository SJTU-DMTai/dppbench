SOURCE_ROOT="/mnt/sdb/jiaqinyi/dppbench/output/exps1_10_30/exp1_1_cost_effectiveness"
TRANSFER_ROOT="/mnt/sdb/jiaqinyi/dppbench/output/exps1_10_30/model_transfer_11_27"
DATA_ROOT="/mnt/sdb/dengjiale/dppbench/data"

TASKS="berka,bike_sharing,citibike_jc_hourly,default_credit,fraud_detection,nyc_taxi_hourly,polish_bankruptcy,movielens,elliptic_bitcoin,beijing_air_quality,home_credit,amazon_beauty,kuairec"
BASELINES="Random,AlphaClean,SAGA,AutoPrep,Learn2Clean,DiffPrep,DAGPipe"

export TMPDIR="/mnt/sdb/jiaqinyi/dppbench/tmp_model_transfer"
mkdir -p "$TMPDIR"
export TMP="$TMPDIR"
export TEMP="$TMPDIR"

for seed in 42 43 44; do
  python scripts/evaluate_model_transfer.py \
    --source_root "$SOURCE_ROOT" \
    --pipeline_template '{source_root}/seed_{seed}/{baseline}/{task}_{source_model}/best_pipeline.yaml' \
    --data_names "$TASKS" \
    --baselines "$BASELINES" \
    --models recommended \
    --seed "$seed" \
    --data_dir "$DATA_ROOT" \
    --output_dir "$TRANSFER_ROOT" \
    --gpu_id 1 \
    --final_hpo \
    --resume \
    --skip_source_model || exit 1
done