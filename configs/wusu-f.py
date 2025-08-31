
device = 'cuda:1'

prefix_dir = '/mnt/raid/Datesets/RSdata/multi-temporal-dataset/temp/wusu/'
task = 'Seg'

train_path_file = '/mnt/raid/Datesets/RSdata/multi-temporal-dataset/temp/wusu//train.txt'
train_bs = 1
train_nw = 1

val_path_file = '/mnt/raid/Datesets/RSdata/multi-temporal-dataset/temp/wusu/train.txt'
val_bs = 1
val_nw = 1


model_name = 'segnet'
in_c = 1
num_classes = 13
is_resume = False
ckpt_path = ''
branchs = 3
embed_dim = 64

optimizer_name = 'AdamW'
lr = 1e-5
weight_decay = 0.
momentum = None


criterion = 'seg'
loss_weight = None
warm_up = True
scheduler_name = None
data_name = 'WUSU-HS'

shape=[[128,128],[64,64],[32,32],[16,16]]

min_val_mean_loss = 99999.
start_epoch = 0
epochs = 500
warm_epochs = 30

