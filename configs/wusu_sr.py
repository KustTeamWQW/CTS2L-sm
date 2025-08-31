
device = 'cuda:0'

prefix_dir = '/mnt/raid/Datesets/RSdata/multi-temporal-dataset/temp/wusu/'
task = 'SR'

train_path_file = '/mnt/raid/Datesets/RSdata/multi-temporal-dataset/temp/wusu/train.txt'
train_bs = 1
train_nw = 1

model_name = 'srnet'
in_c = 1
is_resume = False
ckpt_path = ''
branchs = 3
embed_dim = 64

optimizer_name = 'AdamW'
lr = 5e-5
weight_decay = 0.
momentum = None


warm_up = True
scheduler_name = None
data_name = 'wusu-label'

shape=[512,512]

min_val_mean_loss = 99999.
start_epoch = 0
epochs = 500
warm_epochs = 100

