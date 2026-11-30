set -e
# export CUDA_VISIBLE_DEVICES=0,1,2,3
# export HF_HUB_OFFLINE=1

evaluate_model() {
    for task in coqa winogrande mmlu triviaqa xquad_en; do
        for steps in 4 8 16; do
            python scripts/evaluate.py --model "$1" --task "$task" --steps "$steps"
        done
    done
}

# vanilla model
evaluate_model 'models/Ouro-1.4B'
evaluate_model 'models/Ouro-2.6B'

# RLD model
evaluate_model 'Danielement321/RLD-Ouro-1.4B'
evaluate_model 'Danielement321/RLD-Ouro-2.6B'
