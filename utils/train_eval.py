import torch
from tqdm import tqdm


class ConfusionMatrix(object):
    def __init__(self, num_classes):
        self.num_classes = num_classes
        self.mat = None

    def update(self, a, b):
        n = self.num_classes
        if self.mat is None:
            # 创建混淆矩阵
            self.mat = torch.zeros((n, n), dtype=torch.int64, device=a.device)
        with torch.no_grad():
            # 寻找GT中为目标的像素索引
            k = (a >= 0) & (a < n) # 这个是去掉类似255这种填充的
            # 统计像素真实类别a[k]被预测成类别b[k]的个数(这里的做法很巧妙)
            inds = n * a[k].to(torch.int64) + b[k] # 视频里讲展平后便于计算混淆矩阵
            self.mat += torch.bincount(inds, minlength=n**2).reshape(n, n) # 统计直方图reshape即可得到混淆矩阵
    
    def conpute(self):
        h = self.mat.float()
        acc = torch.diag(h).sum() / h.sum()
        precision = torch.diag(h) / h.sum(1) # 计算每个类别的准确率
        recall = torch.diag(h) / h.sum(0) # 计算每个类别的召回率
        iou = torch.diag(h) / (h.sum(1) + h.sum(0) - torch.diag(h))
        f1_score = 2 * (precision * recall) / (precision + recall)

        row_sum, col_sum = h.sum(0), h.sum(1)
        pc = torch.sum(torch.tensor([ row_sum[i]*col_sum[i] for i in range(h.shape[0]) ])) / (h.sum()**2)
        kappa = (h.diag().sum()/h.sum()-pc)/(1-pc)
        
        return {
            'acc':round(acc.item()*100, 2),
            'precision':['{:.2f}'.format(i) for i in (precision * 100).tolist()],
            'iou':['{:.2f}'.format(i) for i in (iou * 100).tolist()],
            'f1_score':['{:.2f}'.format(i) for i in (f1_score * 100).tolist()],
            'kappa':round(kappa.item()*100, 2)
        }  

def evaluate(model, data_loader, num_classes, device, epoch):
    model.eval()
    confmat = ConfusionMatrix(num_classes=num_classes)
    data_loader = tqdm(data_loader, position=0)
    data_loader.desc = "[epoch {} val]".format(epoch)
    
    with torch.no_grad():
        for data in data_loader:
            pred = model(data, device)
            label = model.get_label(data)
            confmat.update(label.flatten(), pred.argmax(1).flatten())
            
    return confmat.conpute()


def val_one_epoch(model, criterion, data_loader, num_classes, device, epoch):
    model.eval()
    confmat = ConfusionMatrix(num_classes=num_classes)
    data_loader = tqdm(data_loader, position=0)
    mean_loss = torch.zeros(1).to(device)
    
    with torch.no_grad():
        for step, data in enumerate(data_loader):
            pred = model(data, device)
            label = model.get_label(data, device)
            loss = criterion(pred, label)
            # for i in range(len(pred)):
            #     confmat.update(label[i].flatten(), pred[i].argmax(1).flatten())
            confmat.update(label.flatten(), pred.argmax(1).flatten())

            mean_loss = (mean_loss * step + loss.detach()) / (step + 1)
            data_loader.desc = "[epoch {} val] mean loss {}".format(epoch, round(mean_loss.item(), 3))

    return mean_loss, confmat.conpute()


def train_one_epoch(model, criterion, optimizer, scheduler, data_loader, device, epoch):
    model.train()
    data_loader = tqdm(data_loader, position=0)
    mean_loss = torch.zeros(1).to(device)
    optimizer.zero_grad()
    
    for step, data in enumerate(data_loader):
        pred = model(data, device)
        label = model.get_label(data, device)
        loss = criterion(pred, label)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        mean_loss = (mean_loss * step + loss.detach()) / (step + 1)
        data_loader.desc = "[epoch {} train] mean loss {}".format(epoch, round(mean_loss.item(), 3))
        if scheduler: # warm up
            scheduler.step() 
    # if scheduler:
        # scheduler.step()

    return mean_loss


def mim_train_one_epoch(model, optimizer, scheduler, data_loader, device, epoch, scaler=None):
    model.train()
    data_loader = tqdm(data_loader, position=0)
    mean_loss = torch.zeros(1).to(device)
    optimizer.zero_grad()
    
    for step, datas in enumerate(data_loader):
        loss = model(datas, device)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        mean_loss = (mean_loss * step + loss.detach()) / (step + 1)
        data_loader.desc = "[epoch {} train] mean loss {}".format(epoch, round(mean_loss.item(), 3))
        if scheduler: # warm up
            scheduler.step() 
    # if scheduler:
        # scheduler.step()
    return mean_loss

def create_lr_scheduler(optimizer,
                        num_step: int,
                        epochs: int,
                        warmup=True,
                        warmup_epochs=1,
                        warmup_factor=1e-3):
    assert num_step > 0 and epochs > 0
    if warmup is False:
        warmup_epochs = 0

    def f(x):
        """
        根据step数返回一个学习率倍率因子，
        注意在训练开始之前，pytorch会提前调用一次lr_scheduler.step()方法
        """
        if warmup is True and x <= (warmup_epochs * num_step):
            alpha = float(x) / (warmup_epochs * num_step)
            # warmup过程中lr倍率因子从warmup_factor -> 1
            return warmup_factor * (1 - alpha) + alpha
        else:
            # warmup后lr倍率因子从1 -> 0
            # 参考deeplab_v2: Learning rate policy
            return (1 - (x - warmup_epochs * num_step) / ((epochs - warmup_epochs) * num_step)) ** 0.9

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=f)



def get_optimizer(name, parameters, lr, weight_decay=0.0, momentum=None):
    if name == 'SGD':
        optimizer = torch.optim.SGD(parameters, lr=lr, weight_decay=weight_decay, momentum=momentum)
    elif name == 'Adam':
        optimizer = torch.optim.Adam(parameters, lr=lr, weight_decay=weight_decay)
    elif name == 'AdamW':
        optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay)

    return optimizer


def get_criterion(name, weight=None, config=None):
    # if weight is not None:
    #     weight = torch.Tensor(json.loads(weight)).to(device)

    # if name == 'CE':
    #     criterion = torch.nn.CrossEntropyLoss(weight=weight)
    if name == 'mim':
        pass
    elif name == 'seg':
        def criterion(pred, label):
            # loss = torch.zeros(1).to(pred[0].device)
            # for i in range(len(pred)):
            #     loss += torch.nn.functional.cross_entropy(pred[i], label[i])
            # return loss
            return torch.nn.functional.cross_entropy(pred, label, weight=torch.tensor(weight).to(config.device))

    return criterion

def get_model(name, in_c, num_classes, pretrain=False, path=None, config=None):
    model = None
    if name == 'segnet':
        from models.mynet import SegNet
        model = SegNet(in_c=in_c, branchs=config.branchs, embed_dim=config.embed_dim, out_c=num_classes, shape=config.shape)
        weights_path = ''
    if name == 'srnet':
        from models.srnet import SRNet
        model = SRNet(in_c=in_c, branchs=config.branchs, embed_dim=config.embed_dim, shape=config.shape)
        weights_path = ''

    if pretrain:
        if path:
            weights_path = path
        pretrain_weights = torch.load(weights_path, map_location=torch.device('cpu'))
        model_weight = model.state_dict()
        updated_dict = {k: v for k, v in pretrain_weights.items() if k in model_weight}
        model.load_state_dict(updated_dict, strict=False)
        print(updated_dict)
        # model.load_state_dict(pretrain_weights, strict=True)

    return model


