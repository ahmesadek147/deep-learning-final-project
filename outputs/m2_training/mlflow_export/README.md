# Milestone 2 MLflow export

Read-only export of the MLflow databases in CUB_Team_Models on Drive.

## colorization: 3 run(s)

| run | status | start_time | encoder_trainable | lr_decoder | lr_encoder | seconds | train_l1 | val_l1 | val_mae | val_psnr |
|---|---|---|---|---|---|---|---|---|---|---|
| smoke | FINISHED | 2026-12-07 19:25:05.850000+00:00 | 0.0 | 0.001 | 0.0 | 1.6 | 0.1811 | 0.131 | 0.065 | 21.6634 |
| unet_effb0_frozen | FINISHED | 2026-12-07 19:26:09.058000+00:00 | 0.0 | 0.0001 | 0.0 | 86.3 | 0.0666 | 0.0773 | 0.0452 | 24.3635 |
| unet_effb0_finetune | FINISHED | 2026-12-07 20:02:57.700000+00:00 | 1.0 | 0.0001 | 0.0 | 90.3 | 0.0592 | 0.0754 | 0.0442 | 24.7036 |

## captioning: 3 run(s)

| run | status | start_time | final_val_beam3_bleu1 | final_val_beam3_bleu2 | final_val_beam3_bleu3 | final_val_beam3_bleu4 | final_val_beam3_cider | final_val_beam3_distinct | final_val_beam3_rouge_l | final_val_chosen_bleu1 | final_val_chosen_bleu2 | final_val_chosen_bleu3 | final_val_chosen_bleu4 | final_val_chosen_cider | final_val_chosen_distinct | final_val_chosen_mean_words | final_val_chosen_rouge_l | final_val_chosen_seconds | final_val_greedy_bleu1 | final_val_greedy_bleu2 | final_val_greedy_bleu3 | final_val_greedy_bleu4 | final_val_greedy_cider | final_val_greedy_distinct | final_val_greedy_rouge_l | lr | scst_seconds | scst_train_loss | scst_train_reward | scst_val_bleu1 | scst_val_bleu2 | scst_val_bleu3 | scst_val_bleu4 | scst_val_cider | scst_val_distinct | scst_val_rouge_l | seconds | train_loss | val_bleu1 | val_bleu2 | val_bleu3 | val_bleu4 | val_cider | val_distinct | val_loss | val_rouge_l |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| smoke | FINISHED | 2026-12-14 14:31:58.339000+00:00 | 0.0889 | 0.0624 | 0.0248 | 0.0067 |  |  | 0.1135 |  |  |  |  |  |  |  |  |  | 0.0877 | 0.0611 | 0.0213 | 0.006 |  |  | 0.1117 | 0.001 |  |  |  |  |  |  |  |  |  |  | 0.3 | 7.5268 | 0.0877 | 0.0611 | 0.0213 | 0.006 |  |  | 7.4065 | 0.1117 |
| lstm_attn_effb0 | FINISHED | 2026-12-14 14:32:38.737000+00:00 | 0.9207 | 0.8421 | 0.7607 | 0.681 |  |  | 0.7544 |  |  |  |  |  |  |  |  |  | 0.9077 | 0.7993 | 0.6846 | 0.5748 |  |  | 0.6673 | 0.0002 |  |  |  |  |  |  |  |  |  |  | 12.5 | 2.3892 | 0.912 | 0.795 | 0.6683 | 0.5471 |  |  | 2.7771 | 0.6359 |
| lstm_attn_effb0_cider | FINISHED | 2026-12-15 23:05:49.817000+00:00 | 0.9212 | 0.848 | 0.7721 | 0.6981 | 0.8368 | 0.0775 | 0.7655 | 0.9213 | 0.8481 | 0.7722 | 0.6984 | 0.8373 | 0.0775 | 12.0333 | 0.7656 | 5.8 | 0.9211 | 0.8478 | 0.7718 | 0.6978 | 0.8349 | 0.0792 | 0.7651 | 0.0002 | 21.7 | -0.0074 | 0.9098 | 0.9212 | 0.8479 | 0.7717 | 0.6971 | 0.8343 | 0.0867 | 0.7657 | 51.4 | 2.4579 | 0.9195 | 0.8319 | 0.743 | 0.6603 | 0.7357 | 0.2 | 2.9275 | 0.7435 |
