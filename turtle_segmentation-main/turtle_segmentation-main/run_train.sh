# deeplabv3: unstable validation loss after epoch 15, it starts to increase
# python train_model.py --image_folder /home/kemove/datasets/9517_proj/turtles-data/image_folder --model_selection deeplabv3\
# --batch_size 64 --lr 0.1 --lr_gamma 0.1 --lr_step 10 --weight_decay 0.0005 \
# --momentum 0.9 --epochs 100 --save_model_path results/result_model_parameters/deeplabv3.pth \
# --plot_path results/result_plots/deeplabv3.jpg > results/result_output/deeplabv3 --log_dir results/runs/deeplabv3


# deeplabv3_1: try increasing learning rate -> stable loss on validation, while weaker performance on IoU
# python train_model.py --image_folder /home/kemove/datasets/9517_proj/turtles-data/image_folder --model_selection deeplabv3\
# --batch_size 64 --lr 0.5 --lr_gamma 0.1 --lr_step 10 --weight_decay 0.0005 \
# --momentum 0.9 --epochs 100 --save_model_path results/result_model_parameters/deeplabv3_1.pth \
# --plot_path results/result_plots/deeplabv3_1.jpg > results/result_output/deeplabv3_1 --log_dir results/runs/deeplabv3_1


# deeplabv3_2: try small learning rate
# python train_model.py --image_folder /home/kemove/datasets/9517_proj/turtles-data/image_folder --model_selection deeplabv3\
# --batch_size 64 --lr 0.01 --lr_gamma 0.1 --lr_step 10 --weight_decay 0.0005 \
# --momentum 0.9 --epochs 100 --save_model_path results/result_model_parameters/deeplabv3_2.pth \
# --plot_path results/result_plots/deeplabv3_2.jpg > results/result_output/deeplabv3_2 --log_dir results/runs/deeplabv3_2



# bigger learning rate can help validation loss converge better, though the training loss does not converge better
# therefore we will try to keep the big learning rate while reduce it with a more moderate schedule




# fcn_1
# python train_model.py --image_folder /home/kemove/datasets/9517_proj/turtles-data/image_folder --model_selection fcn \
# --batch_size 64 --lr 0.1 --lr_gamma 0.1 --lr_step 10 --weight_decay 0.0005 \
# --momentum 0.9 --epochs 100 --save_model_path results/result_model_parameters/fcn_1.pth \
# --plot_path results/result_plots/fcn_1.jpg > results/result_output/fcn_1 --log_dir results/runs/fcn_1

# fcn_2 -> learning rate too high
# python train_model.py --image_folder /home/kemove/datasets/9517_proj/turtles-data/image_folder --model_selection fcn \
# --batch_size 64 --lr 0.5 --lr_gamma 0.1 --lr_step 10 --weight_decay 0.0005 \
# --momentum 0.9 --epochs 100 --save_model_path results/result_model_parameters/fcn_2.pth \
# --plot_path results/result_plots/fcn_2.jpg > results/result_output/fcn_2 --log_dir results/runs/fcn_2

# fcn_3
python train_model.py --image_folder /home/kemove/datasets/9517_proj/turtles-data/image_folder --model_selection fcn \
--batch_size 64 --lr 0.01 --lr_gamma 0.1 --lr_step 10 --weight_decay 0.0005 \
--momentum 0.9 --epochs 100 --save_model_path results/result_model_parameters/fcn_3.pth \
--plot_path results/result_plots/fcn_3.jpg > results/result_output/fcn_3 --log_dir results/runs/fcn_3