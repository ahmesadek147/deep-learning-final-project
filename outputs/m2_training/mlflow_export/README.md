# Milestone 2 MLflow export

Read-only export of the MLflow databases in CUB_Team_Models on Drive.

## colorization: 3 run(s)

| run | status | start_time | encoder_trainable | lr_decoder | lr_encoder | seconds | train_l1 | val_l1 | val_mae | val_psnr |
|---|---|---|---|---|---|---|---|---|---|---|
| smoke | FINISHED | 2026-12-07 19:25:05.850000+00:00 | 0.0 | 0.001 | 0.0 | 1.6 | 0.1811 | 0.131 | 0.065 | 21.6634 |
| unet_effb0_frozen | FINISHED | 2026-12-07 19:26:09.058000+00:00 | 0.0 | 0.0001 | 0.0 | 86.3 | 0.0666 | 0.0773 | 0.0452 | 24.3635 |
| unet_effb0_finetune | FINISHED | 2026-12-07 20:02:57.700000+00:00 | 1.0 | 0.0001 | 0.0 | 90.3 | 0.0592 | 0.0754 | 0.0442 | 24.7036 |

## captioning: 2 run(s)

| run | status | start_time | final_val_beam3_bleu1 | final_val_beam3_bleu2 | final_val_beam3_bleu3 | final_val_beam3_bleu4 | final_val_beam3_rouge_l | final_val_greedy_bleu1 | final_val_greedy_bleu2 | final_val_greedy_bleu3 | final_val_greedy_bleu4 | final_val_greedy_rouge_l | lr | seconds | train_loss | val_bleu1 | val_bleu2 | val_bleu3 | val_bleu4 | val_loss | val_rouge_l |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| smoke | FINISHED | 2026-12-14 14:31:58.339000+00:00 | 0.0889 | 0.0624 | 0.0248 | 0.0067 | 0.1135 | 0.0877 | 0.0611 | 0.0213 | 0.006 | 0.1117 | 0.001 | 0.3 | 7.5268 | 0.0877 | 0.0611 | 0.0213 | 0.006 | 7.4065 | 0.1117 |
| lstm_attn_effb0 | FINISHED | 2026-12-14 14:32:38.737000+00:00 | 0.9207 | 0.8421 | 0.7607 | 0.681 | 0.7544 | 0.9077 | 0.7993 | 0.6846 | 0.5748 | 0.6673 | 0.0002 | 12.5 | 2.3892 | 0.912 | 0.795 | 0.6683 | 0.5471 | 2.7771 | 0.6359 |
