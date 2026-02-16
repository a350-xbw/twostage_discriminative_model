#!/bin/bash

CUDA_VISIBLE_DEVICES='5' python -m open_universe.bin.enhance \
    --model exp/sb_causal/u2025_noncausal_batchsize8/checkpoints/step-00300000_pesq-2.8210.ckpt \
    --device cuda \
    --n-steps 1 \
    --initial-T 0.1 \
    --warm-start 0 \
    /beegfs/work_fast/data/shared/urgent2025_challenge/nonblindtestset/noisy_16k_soxi  \
    exp/sb_causal/u2025_noncausal_batchsize8/nonblindtest_inputnonorm_cond+score1steps_step-00300000
