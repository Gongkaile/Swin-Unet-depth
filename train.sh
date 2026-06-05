#!/bin/bash
CFG='configs/swin_tiny_patch4_window8_256_custom.yaml'
DATA_DIR='./dataset'
OUT_DIR='./model_out/custom'
IMG_SIZE=256
LEARNING_RATE=0.01
BATCH_SIZE=8
EPOCH_TIME=150

echo "start train model"
python train.py --dataset custom --cfg $CFG --root_path $DATA_DIR --max_epochs $EPOCH_TIME --output_dir $OUT_DIR --img_size $IMG_SIZE --base_lr $LEARNING_RATE --batch_size $BATCH_SIZE
