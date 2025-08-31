
device = 'cuda:0'

prefix_dir = '/mnt/raid/Datesets/RSdata/multi-temporal-dataset/WUSU-JA/'
task = 'Seg'

train_path_file = '/mnt/raid/Datesets/RSdata/multi-temporal-dataset/WUSU-JA/test.txt'
train_bs = 4
train_nw = 4

val_path_file = '/mnt/raid/Datesets/RSdata/multi-temporal-dataset/WUSU-JA/test.txt'
val_bs = 2
val_nw = 2


model_name = 'segnet'
in_c = 4
num_classes = 13
is_resume = False
ckpt_path = ''
branchs = 2
embed_dim = 64
band = 4

optimizer_name = 'AdamW'
lr = 5e-5
weight_decay = 0.
momentum = None


criterion = 'seg'
loss_weight = None
warm_up = True
scheduler_name = None
data_name = 'WUSU-HS'

shape=[[64,64],[32,32],[16,16],[8,8]]

min_val_mean_loss = 99999.
start_epoch = 0
epochs = 500
warm_epochs = 100

